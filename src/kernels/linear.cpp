#include "ops.h"

#include "backends/dispatch.h"
#include "ncnn/moe/platform.h"
#include "ops_internal.h"
#include "vector.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if defined(__has_include)
#if __has_include(<vecLib/cblas_new.h>) && !defined(ACCELERATE_NEW_LAPACK)
#define ACCELERATE_NEW_LAPACK
#define NCNN_MOE_UNDEFINE_ACCELERATE_NEW_LAPACK
#endif
#endif
#include <Accelerate/Accelerate.h>
#if defined(NCNN_MOE_UNDEFINE_ACCELERATE_NEW_LAPACK)
#undef ACCELERATE_NEW_LAPACK
#undef NCNN_MOE_UNDEFINE_ACCELERATE_NEW_LAPACK
#endif
#endif

namespace ncnn {
namespace moe {

bool float32_linear_gemm_tile_into(const TensorData& matrix,
                                   const ActivationBuffer& input,
                                   ActivationBuffer& output,
                                   int team_size)
{
    // Single-token decode uses 1x8 weight tiling once shapes are non-trivial.
    if (input.rows() == 0 || matrix.shape[0] < 2 || matrix.shape[1] < 16)
        return false;
    if (input.rows() == 1 && (matrix.shape[0] < 8 || matrix.shape[1] < 64))
        return false;
    const uint32_t output_columns = matrix.shape[0];
    const uint32_t input_columns = matrix.shape[1];
    const uint32_t output_tile = output_columns >= 8 ? 8 : 4;
    const uint32_t output_groups = (output_columns + output_tile - 1) / output_tile;
    const uint32_t token_groups = static_cast<uint32_t>((input.rows() + 3) / 4);
    const int64_t tile_count = static_cast<int64_t>(output_groups) * token_groups;
    const Span<const float> weights = matrix.float32_values();
    if (output_tile == 8)
    {
#pragma omp parallel for num_threads(team_size) if (team_size > 1)
        for (int64_t tile = 0; tile < tile_count; ++tile)
        {
            const uint32_t output_group = static_cast<uint32_t>(tile % output_groups);
            const uint32_t token_group = static_cast<uint32_t>(tile / output_groups);
            const uint32_t first_output = output_group * 8;
            const uint32_t first_token = token_group * 4;
            const uint32_t valid_outputs = std::min(8u, output_columns - first_output);
            const uint32_t valid_tokens = std::min<uint32_t>(4, static_cast<uint32_t>(input.rows()) - first_token);
            float_gemm_4x8(weights.data() + static_cast<size_t>(first_output) * input_columns,
                           input_columns,
                           input.row(first_token),
                           input.columns(),
                           input_columns,
                           valid_outputs,
                           valid_tokens,
                           output.row(first_token) + first_output,
                           output.columns());
        }
        return true;
    }
#pragma omp parallel for num_threads(team_size) if (team_size > 1)
    for (int64_t tile = 0; tile < tile_count; ++tile)
    {
        const uint32_t output_group = static_cast<uint32_t>(tile % output_groups);
        const uint32_t token_group = static_cast<uint32_t>(tile / output_groups);
        const uint32_t first_output = output_group * 4;
        const uint32_t first_token = token_group * 4;
        const uint32_t valid_outputs = std::min(4u, output_columns - first_output);
        const uint32_t valid_tokens = std::min<uint32_t>(4, static_cast<uint32_t>(input.rows()) - first_token);
        float_gemm_4x4(weights.data() + static_cast<size_t>(first_output) * input_columns,
                       input_columns,
                       input.row(first_token),
                       input.columns(),
                       input_columns,
                       valid_outputs,
                       valid_tokens,
                       output.row(first_token) + first_output,
                       output.columns());
    }
    return true;
}

#if defined(__APPLE__)
// Decode one panel per worker. Gate and up occupy alternating weight rows
// and write to separate outputs. All other projections use consecutive rows.
bool gemm_blas(const TensorData& w, const ActivationBuffer& x, ActivationBuffer& y,
               int threads, uint32_t first, uint32_t count, ActivationBuffer* up)
{
#if TARGET_OS_OSX && defined(__MAC_15_0)
    const uint32_t k = x.columns();
    if (x.rows() < 16 || k < 32 || count < 16 || x.rows() > INT_MAX
        || k > INT_MAX || y.columns() > INT_MAX)
        return false;

    if (__builtin_available(macOS 15.0, *))
    {
        const bool bf16 = w.dtype == DType::BFloat16;
        const bool mx = w.dtype == DType::MxFp4;
        const uint32_t block = bf16 ? 1 : (mx ? 32 : qnk_block_size(w.dtype));
        if (!block || k % block)
            return false;
        const uint32_t bytes = bf16 || mx ? 0 : qnk_block_bytes(w.dtype);
        const uint16_t* bf = bf16 ? w.bfloat16_values().data() : nullptr;
        const uint8_t* raw = bytes ? w.qnk_values().data() : nullptr;
        const uint32_t step = up ? 2 : 1;
        if (mx)
        {
            const size_t stride = static_cast<size_t>(step) * (k / block);
            if (!mxfp4_fits_fp32(w.mxfp4_scales.data() + first * stride, count * stride))
                return false;
        }
        const uint32_t panel = count >= static_cast<uint32_t>(threads) * 128u ? 128 : 64;
        const int groups = static_cast<int>((count + panel - 1) / panel);
        const int team = std::min(threads, groups);
        int failed = 0;
#pragma omp parallel num_threads(team) if (team > 1) reduction(| : failed)
        {
            const BLAS_THREADING mode = BLASGetThreading();
            const bool ready = BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0;
            alignas(64) float tile[128 * 512];
#pragma omp for schedule(static) nowait
            for (int g = 0; g < groups; ++g)
            {
                if (!ready)
                    continue;
                const uint32_t start = first + g * panel;
                const uint32_t n = std::min(panel, count - g * panel);
                for (uint32_t part = 0; part < step; ++part)
                {
                    float* out = (part ? up : &y)->row(0) + start;
                    for (uint32_t j = 0; j < k; j += 512)
                    {
                        const uint32_t len = std::min(512u, k - j);
                        const size_t offset = (static_cast<size_t>(start) * step + part) * k + j;
                        if (bf16)
                        {
                            for (uint32_t r = 0; r < n; ++r)
                            {
                                const uint16_t* src = bf + offset + static_cast<size_t>(r) * k;
                                for (uint32_t c = 0; c < len; ++c)
                                    tile[r * len + c] = bfloat16_to_float(src[c]);
                            }
                        }
                        else if (mx)
                        {
                            for (uint32_t r = 0; r < n; ++r)
                            {
                                const size_t base = offset + static_cast<size_t>(r) * step * k;
                                for (uint32_t c = 0; c < len; c += 32)
                                    mxfp4_dequantize_block(w.mxfp4_blocks.data() + (base + c) / 2,
                                                           w.mxfp4_scales[(base + c) / 32], tile + r * len + c);
                            }
                        }
                        else
                        {
                            for (uint32_t r = 0; r < n; ++r)
                            {
                                const uint8_t* src = raw + (offset + static_cast<size_t>(r) * k) / block * bytes;
                                for (uint32_t c = 0; c < len; c += block, src += bytes)
                                    qnk_dequantize_block(w.dtype, src, tile + r * len + c);
                            }
                        }
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    static_cast<int>(x.rows()), n, len, 1.f, x.row(0) + j, k,
                                    tile, len, j ? 1.f : 0.f, out, y.columns());
                    }
                }
            }
            failed = !ready || BLASSetThreading(mode) != 0;
        }
        return !failed;
    }
#endif
    return false;
}
#endif

bool bfloat16_linear_gemm_tile_into(const TensorData& matrix,
                                    const ActivationBuffer& input,
                                    ActivationBuffer& output,
                                    int team_size)
{
    // Keep large decode streaming; reuse inputs across larger ARM64 output tiles.
    size_t max_elements = team_size == 1 && matrix.shape[1] <= 1024
                              ? 2u * 1024u * 1024u
                              : 512u * 1024u;
#if defined(__aarch64__) || defined(_M_ARM64)
    if (matrix.shape[1] <= 1024)
        max_elements = 4u * 1024u * 1024u;
#endif
    if (input.rows() == 0 || matrix.shape[0] < 2 || matrix.shape[1] < 16
        || (input.rows() == 1 && matrix.element_count() > max_elements))
        return false;
    const uint32_t output_columns = matrix.shape[0];
    const uint32_t input_columns = matrix.shape[1];
    const uint32_t output_tile = std::min(8u, output_columns);
    const uint32_t output_groups = (output_columns + output_tile - 1) / output_tile;
    const uint32_t token_groups = static_cast<uint32_t>((input.rows() + 3) / 4);
    const int64_t tile_count = static_cast<int64_t>(output_groups) * token_groups;
    const Span<const uint16_t> weights = matrix.bfloat16_values();
    // Expand each small weight tile once and reuse it across the token batch.
    if (input.rows() >= 8
        && output_tile == 8
        && output_groups >= std::max(8u, static_cast<uint32_t>(team_size) * 2u))
    {
#if defined(__APPLE__)
        if (input.rows() >= 32 && output_columns >= 256
            && gemm_blas(matrix, input, output, team_size, 0, output_columns))
            return true;
#endif
        const uint32_t block_k = std::min(input_columns, 2048u);
#pragma omp parallel for num_threads(team_size) if (team_size > 1) schedule(static)
        for (int64_t g = 0; g < output_groups; ++g)
        {
            const uint32_t first_output = static_cast<uint32_t>(g) * output_tile;
            const uint32_t valid_outputs = std::min(output_tile, output_columns - first_output);
            alignas(64) float packed[8 * 2048];
            for (uint32_t first_k = 0; first_k < input_columns; first_k += std::min(block_k, input_columns - first_k))
            {
                const uint32_t valid_k = std::min(block_k, input_columns - first_k);
                for (uint32_t r = 0; r < valid_outputs; ++r)
                {
                    const uint16_t* src = weights.data() + static_cast<size_t>(first_output + r) * input_columns + first_k;
                    for (uint32_t c = 0; c < valid_k; ++c)
                        packed[r * valid_k + c] = bfloat16_to_float(src[c]);
                }
                for (uint32_t token_group = 0; token_group < token_groups; ++token_group)
                {
                    const uint32_t first_token = token_group * 4;
                    const uint32_t valid_tokens = std::min<uint32_t>(4,
                                                                     static_cast<uint32_t>(input.rows()) - first_token);
                    alignas(64) float partial_output[4 * 8];
                    float* const block_output = first_k == 0
                                                    ? output.row(first_token) + first_output
                                                    : partial_output;
                    const size_t block_output_stride = first_k == 0 ? output.columns() : 8;
                    float_gemm_4x8(packed,
                                   valid_k,
                                   input.row(first_token) + first_k,
                                   input.columns(),
                                   valid_k,
                                   valid_outputs,
                                   valid_tokens,
                                   block_output,
                                   block_output_stride);
                    if (first_k != 0)
                    {
                        for (uint32_t token = 0; token < valid_tokens; ++token)
                        {
                            float* const output_row = output.row(first_token + token) + first_output;
                            const float* const partial_row = partial_output + static_cast<size_t>(token) * 8;
                            for (uint32_t output_column = 0; output_column < valid_outputs; ++output_column)
                                output_row[output_column] += partial_row[output_column];
                        }
                    }
                }
            }
        }
        return true;
    }

#pragma omp parallel for num_threads(team_size) if (team_size > 1)
    for (int64_t tile = 0; tile < tile_count; ++tile)
    {
        const uint32_t output_group = static_cast<uint32_t>(tile % output_groups);
        const uint32_t token_group = static_cast<uint32_t>(tile / output_groups);
        const uint32_t first_output = output_group * output_tile;
        const uint32_t first_token = token_group * 4;
        const uint32_t valid_outputs = std::min(output_tile, output_columns - first_output);
        const uint32_t valid_tokens = std::min<uint32_t>(4, static_cast<uint32_t>(input.rows()) - first_token);
        bfloat16_gemm_4x8(weights.data() + static_cast<size_t>(first_output) * input_columns,
                          input_columns,
                          input.row(first_token),
                          input.columns(),
                          input_columns,
                          valid_outputs,
                          valid_tokens,
                          output.row(first_token) + first_output,
                          output.columns());
    }
    return true;
}

void forward_linear(const TensorData& matrix, const TensorData& bias, const ActivationBuffer& input, ActivationBuffer& output, uint64_t optimization_flags, const CompiledOperator* op, ExecutionBackend backend, ActivationBuffer* quantized_input_scratch)
{
    assert(matrix.shape.size() == 2);
    const uint32_t output_columns = matrix.shape[0];
    assert(input.columns() == matrix.shape[1]);
    assert(bias.shape.size() == 1 && bias.shape[0] == output_columns);
    if (input.rows() == 0)
    {
        output.reset(0, output_columns, false);
        return;
    }
    if (dispatch_vulkan_linear(op, input, output, backend))
        return;
    forward_linear(matrix, input, output, optimization_flags, op, ExecutionBackend::Cpu, quantized_input_scratch);
    add_bias_inplace(output, bias);
}

ActivationBuffer forward_linear(const TensorData& matrix, const TensorData& bias, const ActivationBuffer& input, uint64_t optimization_flags, const CompiledOperator* op, ExecutionBackend backend)
{
    ActivationBuffer output;
    forward_linear(matrix, bias, input, output, optimization_flags, op, backend);
    return output;
}

} // namespace moe
} // namespace ncnn
