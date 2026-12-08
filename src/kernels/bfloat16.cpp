#include "kernels/bfloat16.h"

#include "engine/cpu.h"
#include "kernels/cpu/cpu_ops.h"
#include "ncnn/moe/option.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

const char* bfloat16_dot_kernel_name() noexcept
{
    return cpu_backend_caps().bfloat16_dot_name;
}

float bfloat16_dot(const uint16_t* weights, const float* input, uint32_t count) noexcept
{
    return cpu_micro_ops().bfloat16_dot(weights, input, count);
}

void float_to_bfloat16_array(uint16_t* output,
                             const float* input,
                             uint32_t count) noexcept
{
    cpu_micro_ops().float_to_bfloat16_array(output, input, count);
}

Bf16Status f32_to_bf16_checked(uint16_t* dst,
                               const float* src,
                               size_t n) noexcept
{
    return cpu_micro_ops().f32_to_bf16_checked(dst, src, n);
}

static Bf16Status cvt_f32_bytes_slice(uint16_t* dst,
                                      const uint8_t* src,
                                      size_t n) noexcept
{
    if (n == 0)
        return Bf16Status::Ok;
    if (reinterpret_cast<uintptr_t>(src) % alignof(float) == 0)
        return cpu_micro_ops().f32_to_bf16_checked(dst, reinterpret_cast<const float*>(src), n);

    alignas(64) std::array<float, 1024> tmp = {};
    size_t off = 0;
    while (off < n)
    {
        const size_t chunk = std::min(tmp.size(), n - off);
        std::memcpy(tmp.data(), src + off * sizeof(float), chunk * sizeof(float));
        const Bf16Status st = cpu_micro_ops().f32_to_bf16_checked(dst + off, tmp.data(), chunk);
        if (st != Bf16Status::Ok)
            return st;
        off += chunk;
    }
    return Bf16Status::Ok;
}

Bf16Status f32_bytes_to_bf16_checked(uint16_t* dst,
                                     const uint8_t* src,
                                     size_t n,
                                     bool parallel) noexcept
{
    if (n == 0)
        return Bf16Status::Ok;
#if defined(_OPENMP)
    constexpr size_t k_chunk = 16384;
    if (parallel && n >= 65536 && omp_in_parallel() == 0)
    {
        const size_t nchunks = (n + k_chunk - 1) / k_chunk;
        const int team = std::min(static_cast<int>(nchunks),
                                  std::max(1, static_cast<int>(cpu_openmp_thread_limit())));
        if (team > 1)
        {
            std::atomic<uint8_t> err{0};
            const int64_t total = static_cast<int64_t>(nchunks);
#pragma omp parallel for schedule(static) num_threads(team)
            for (int64_t c = 0; c < total; ++c)
            {
                if (err.load(std::memory_order_relaxed) != 0)
                    continue;
                const size_t off = static_cast<size_t>(c) * k_chunk;
                const size_t chunk = std::min(k_chunk, n - off);
                const Bf16Status st = cvt_f32_bytes_slice(dst + off, src + off * sizeof(float), chunk);
                if (st != Bf16Status::Ok)
                {
                    uint8_t expected = 0;
                    err.compare_exchange_strong(expected, static_cast<uint8_t>(st),
                                                std::memory_order_relaxed);
                }
            }
            return static_cast<Bf16Status>(err.load(std::memory_order_relaxed));
        }
    }
#else
    (void)parallel;
#endif
    return cvt_f32_bytes_slice(dst, src, n);
}

float bfloat16_pair_dot(const uint16_t* left,
                        const uint16_t* right,
                        uint32_t count) noexcept
{
    return cpu_micro_ops().bfloat16_pair_dot(left, right, count);
}

void bfloat16_scaled_add(float* output, const uint16_t* input, float scale, uint32_t count) noexcept
{
    cpu_micro_ops().bfloat16_scaled_add(output, input, scale, count);
}

void pv_bf16(float* output,
             const uint16_t* values0,
             size_t value_stride,
             const float* weights0,
             uint32_t count0,
             const uint16_t* values1,
             const float* weights1,
             uint32_t count1,
             uint32_t columns) noexcept
{
    cpu_micro_ops().pv_bf16(output, values0, value_stride, weights0, count0, values1, weights1, count1, columns);
}

const char* bfloat16_batched_linear_kernel_name(uint64_t optimization_flags) noexcept
{
    if (!has_flag(optimization_flags, OptimizationCpuBfloat16Batched)
        || !cpu_backend_caps().bf16_fast_dp)
    {
        return "unavailable";
    }
    return "x86-avx512-bf16-dpbf16-1x4+4x4";
}

bool forward_linear_bf16(const uint16_t* weights,
                         const float* input,
                         size_t input_stride,
                         size_t token_count,
                         uint32_t output_columns,
                         uint32_t input_columns,
                         float* output,
                         size_t output_stride,
                         int thread_count,
                         uint64_t optimization_flags)
{
    if (!weights || !input || !output || token_count == 0
        || output_columns < 4 || output_columns % 4 != 0
        || input_columns == 0 || input_columns % 32 != 0
        || input_stride < input_columns || output_stride < output_columns)
    {
        return false;
    }
    if (token_count > std::numeric_limits<size_t>::max() - 3)
        return false;
    const size_t padded_token_count = (token_count + 3) & ~size_t{3};
    if (padded_token_count > std::numeric_limits<size_t>::max() / input_columns)
        return false;

    if (!has_flag(optimization_flags, OptimizationCpuBfloat16Batched)
        || !cpu_backend_caps().bf16_fast_dp)
    {
        return false;
    }
    if (token_count > std::numeric_limits<uint64_t>::max() / output_columns / input_columns)
        return false;
    const uint64_t operation_count = static_cast<uint64_t>(token_count) * output_columns * input_columns;
    if (output_columns < 128 || operation_count < 1024 * 1024)
        return false;

    const CpuMacroOps& macro_ops = cpu_macro_ops();
    const int team_size = thread_count > 1 ? thread_count : 1;
    if (token_count == 1 && macro_ops.bfloat16_single_token_linear != nullptr)
    {
        macro_ops.bfloat16_single_token_linear(weights, input, output_columns, input_columns, output, team_size);
        return true;
    }
    if (macro_ops.bfloat16_batched_linear != nullptr)
    {
        static thread_local std::vector<uint16_t> packed_input;
        macro_ops.bfloat16_batched_linear(weights, input, input_stride, token_count, output_columns,
                                          input_columns, output, output_stride, team_size, packed_input);
        return true;
    }
    return false;
}

} // namespace moe
} // namespace ncnn
