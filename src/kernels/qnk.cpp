#include "qnk.h"

#include "ncnn/moe/option.h"
#include "ncnn/moe/runtime.h"

#include "activationbuffer.h"
#include "bfloat16.h"
#include "kernels/cpu/cpu_macro_ops.h"
#include "kernels/cpu/cpu_ops.h"
#include "ops.h"
#include "vector.h"
#include "ncnn/moe/compat.h"
#include "ncnn/moe/platform.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

// Scratch buffers reused across per-thread Q8 activation packing passes.
struct Q8PackScratch
{
    std::vector<int8_t> pack;
    std::vector<float> scales;
};

bool qnk_has_q8k(DType dtype) noexcept
{
    return dtype == DType::Q2K || dtype == DType::Q3K
           || dtype == DType::Q4K || dtype == DType::Q5K
           || dtype == DType::Q6K || dtype == DType::Q8K
           || dtype == DType::IQ4XS
           || dtype == DType::IQ2XXS || dtype == DType::IQ2XS || dtype == DType::IQ2S
           || dtype == DType::IQ3XXS || dtype == DType::IQ3S;
}

bool qnk_q8_0_activation_dtype(DType dtype) noexcept
{
    return dtype == DType::Q8_0 || dtype == DType::Q4_0 || dtype == DType::Q4_1
           || dtype == DType::Q5_0 || dtype == DType::Q5_1 || dtype == DType::IQ4NL
           || dtype == DType::NvFp4;
}

bool qnk_q8_enabled(uint64_t optimization_flags) noexcept
{
    return has_flag(optimization_flags, OptimizationCpuInt8Activation);
}

bool qnk_q8_act(const DType* dtypes, size_t count, bool allow_kquant) noexcept
{
    if (dtypes == nullptr || count == 0)
        return false;
    const bool allow_k = allow_kquant && cpu_micro_ops().qnk_q8k_row != nullptr;
    for (size_t index = 0; index < count; ++index)
    {
        const DType dtype = dtypes[index];
        if (qnk_q8_0_activation_dtype(dtype))
            continue;
        if (allow_k && qnk_has_q8k(dtype))
            continue;
        return false;
    }
    return true;
}

static inline const uint8_t* qnk_row0(const uint8_t* raw,
                                      const QnKPack* pack,
                                      size_t row,
                                      uint32_t block_count,
                                      size_t block_bytes,
                                      size_t& stride) noexcept
{
    stride = pack ? block_bytes * 8 : block_bytes;
    return pack ? qnk_packed_block(*pack, row, 0)
                : raw + row * static_cast<size_t>(block_count) * block_bytes;
}

// Non-owning view of a quantized activation row owned by QnkQ8Input (either the
// caller's shared input or the thread-local scratch).
struct QnkQ8Row
{
    const int8_t* codes = nullptr;
    const float* scales = nullptr;
    const int32_t* sums = nullptr;
};

// Q8_K int8 GEMM for one native K-quant matrix. Each output row dot walks the
// 292-byte activation blocks of one token; the activation quantization is
// shared by every output row and by the paired projection, so it is performed
// once per forward_linear call instead of once per row. `packed` selects the
// 8-row-interleaved layout, whose row stride is eight blocks.
static void qnk_q8k_gemm(const uint8_t* raw,
                         const QnKPack* packed,
                         DType dtype,
                         size_t rows,
                         uint32_t columns,
                         const uint8_t* q8_blocks,
                         size_t token_count,
                         float* output,
                         size_t output_stride) noexcept
{
    if (q8_blocks == nullptr || rows == 0 || token_count == 0)
        return;
    const uint32_t block_count = columns / qnk_block_elements;
    if (block_count == 0)
        return;
    const size_t block_bytes = qnk_block_bytes(dtype);
    const size_t q8_row_bytes = static_cast<size_t>(block_count) * qnk_block_bytes(DType::Q8K);
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    // The batched kernel unpacks one weight block per row and feeds up to four
    // token activation rows through it; Q8_K weight dots keep the per-token
    // kernel because their integer dot has no shared weight unpack.
    const bool use_multi = token_count > 1 && dtype != DType::Q8K
                           && micro_ops.qnk_q8k_row_multi != nullptr;
    int team_size = 1;
#if defined(_OPENMP)
    const uint64_t operations = static_cast<uint64_t>(rows) * columns * token_count;
    team_size = static_cast<int>(std::min<size_t>(rows, static_cast<size_t>(cpu_linear_team_size(operations, dtype))));
#endif
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
    for (int64_t row_index = 0; row_index < static_cast<int64_t>(rows); ++row_index)
    {
        const size_t row = static_cast<size_t>(row_index);
        size_t encoded_stride = 0;
        const uint8_t* first_block = qnk_row0(raw, packed, row, block_count, block_bytes, encoded_stride);
        if (use_multi)
        {
            for (size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const size_t batch = std::min<size_t>(4, token_count - first_token);
                const uint8_t* q8_rows[4] = {};
                for (size_t index = 0; index < batch; ++index)
                    q8_rows[index] = q8_blocks + (first_token + index) * q8_row_bytes;
                micro_ops.qnk_q8k_row_multi(dtype, first_block, encoded_stride, block_count,
                                            q8_rows, qnk_block_bytes(DType::Q8K), batch,
                                            output + first_token * output_stride + row,
                                            output_stride);
            }
            continue;
        }
        for (size_t token = 0; token < token_count; ++token)
        {
            output[token * output_stride + row] = micro_ops.qnk_q8k_row(dtype, first_block, encoded_stride, block_count,
                                                                        q8_blocks + token * q8_row_bytes);
        }
    }
}

// Q8_0 int8 GEMM for one native 32-value matrix (or NVFP4, whose 64-value
// blocks consume two Q8_0 activation blocks). Mirrors qnk_q8k_gemm: one
// quantized activation row feeds every output row, and the token-batched
// kernels unpack one weight block for up to four activation rows.
static void qnk_q8_gemm(const uint8_t* raw,
                        const QnKPack* packed,
                        DType dtype,
                        size_t rows,
                        uint32_t columns,
                        const int8_t* codes,
                        const float* scales,
                        const int32_t* sums,
                        size_t token_count,
                        float* output,
                        size_t output_stride) noexcept
{
    if (codes == nullptr || scales == nullptr || sums == nullptr || rows == 0 || token_count == 0)
        return;
    const uint32_t block_size = qnk_block_size(dtype);
    const uint32_t block_count = columns / block_size;
    if (block_count == 0)
        return;
    const size_t block_bytes = qnk_block_bytes(dtype);
    const size_t code_row_bytes = static_cast<size_t>(columns);
    const size_t scale_row_entries = static_cast<size_t>(columns / 32);
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    const bool use_multi = token_count > 1 && micro_ops.qnk_q8_row_multi != nullptr;
    int team_size = 1;
#if defined(_OPENMP)
    const uint64_t operations = static_cast<uint64_t>(rows) * columns * token_count;
    team_size = static_cast<int>(std::min<size_t>(rows, static_cast<size_t>(cpu_linear_team_size(operations, dtype))));
#endif
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
    for (int64_t row_index = 0; row_index < static_cast<int64_t>(rows); ++row_index)
    {
        const size_t row = static_cast<size_t>(row_index);
        size_t encoded_stride = 0;
        const uint8_t* first_block = qnk_row0(raw, packed, row, block_count, block_bytes, encoded_stride);
        if (use_multi)
        {
            for (size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const size_t batch = std::min<size_t>(4, token_count - first_token);
                const int8_t* code_rows[4] = {};
                for (size_t index = 0; index < batch; ++index)
                    code_rows[index] = codes + (first_token + index) * code_row_bytes;
                micro_ops.qnk_q8_row_multi(dtype, first_block, encoded_stride, block_count, code_rows,
                                           scales + first_token * scale_row_entries,
                                           sums + first_token * scale_row_entries, batch,
                                           output + first_token * output_stride + row, output_stride);
            }
            continue;
        }
        for (size_t token = 0; token < token_count; ++token)
        {
            output[token * output_stride + row] = micro_ops.qnk_q8_row(dtype, first_block, encoded_stride, block_count,
                                                                       codes + token * code_row_bytes,
                                                                       scales + token * scale_row_entries,
                                                                       sums + token * scale_row_entries);
        }
    }
}

// One 8-row output tile of a native QnK matrix against a routed token batch.
// The caller's token rows are already collected contiguously; each 256-value
// weight block is decoded once and fed to the 4x8 float GEMM for every token
// group, so the decode cost is amortized over the whole routed batch. Shared by
// the whole-matrix loops in qnk_gemm and qnk_packed_gemm.
static void qnk_gemm_tile(const uint8_t* raw,
                          const QnKPack* packed,
                          DType dtype,
                          uint32_t columns,
                          size_t first_row,
                          uint32_t output_count,
                          const float* input,
                          size_t input_stride,
                          size_t token_count,
                          float* output,
                          size_t output_stride) noexcept
{
    const uint32_t block_size = qnk_block_size(dtype);
    const uint32_t block_count = columns / block_size;
    const size_t block_bytes = qnk_block_bytes(dtype);
    alignas(16) float decoded[8 * qnk_block_elements];
    for (uint32_t block = 0; block < block_count; ++block)
    {
        for (uint32_t row = 0; row < output_count; ++row)
        {
            const size_t weight_row = first_row + row;
            const uint8_t* encoded = packed
                                         ? qnk_packed_block(*packed, weight_row, block)
                                         : raw + ((weight_row * block_count + block) * block_bytes);
            qnk_dequantize_block(dtype, encoded, decoded + static_cast<size_t>(row) * block_size);
        }
        if (block == 0)
        {
            for (size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const uint32_t input_count = static_cast<uint32_t>(std::min<size_t>(4, token_count - first_token));
                const float* input_tile = input + first_token * input_stride + static_cast<size_t>(block) * block_size;
                float* destination = output + first_token * output_stride + first_row;
                float_gemm_4x8(decoded, block_size, input_tile, input_stride, block_size,
                               output_count, input_count, destination, output_stride);
            }
        }
        else
        {
            for (size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const uint32_t input_count = static_cast<uint32_t>(std::min<size_t>(4, token_count - first_token));
                const float* input_tile = input + first_token * input_stride + static_cast<size_t>(block) * block_size;
                float partial[4 * 8];
                float_gemm_4x8(decoded, block_size, input_tile, input_stride, block_size,
                               output_count, input_count, partial, 8);
                for (uint32_t token = 0; token < input_count; ++token)
                {
                    float* token_output = output + (first_token + token) * output_stride + first_row;
                    const float* values = partial + token * 8;
                    for (uint32_t row = 0; row < output_count; ++row)
                        token_output[row] += values[row];
                }
            }
        }
    }
}

template<bool paired>
static void qnk_gemm(const uint8_t* raw,
                     const QnKPack* packed,
                     DType dtype,
                     size_t rows,
                     uint32_t columns,
                     const float* input,
                     size_t input_stride,
                     size_t token_count,
                     float* output,
                     size_t output_stride,
                     const TensorData* matrix2 = nullptr,
                     const QnKPack* packed2 = nullptr,
                     ActivationBuffer* output2 = nullptr,
                     const QnkQ8Row* q8 = nullptr,
                     const uint8_t* raw2_override = nullptr) noexcept
{
    assert(!q8 || token_count == 1);
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    const CpuBackendCaps& caps = cpu_backend_caps();
    const uint32_t block_size = qnk_block_size(dtype);
    const uint32_t block_count = columns / block_size;
    const size_t block_bytes = qnk_block_bytes(dtype);
    size_t rows2 = 0;
    const uint8_t* raw2 = nullptr;
    float* output2_data = nullptr;
    size_t output_stride2 = 0;
    if (paired)
    {
        assert(matrix2->dtype == dtype);
        rows2 = matrix2->shape[0];
        raw2 = raw2_override != nullptr ? raw2_override : matrix2->qnk_values().data();
        output2_data = output2->row(0);
        output_stride2 = output2->columns();
    }

    const bool use_simd_block32 = block_size == 32
                                  && ((caps.active_isa_flags & (CpuIsaX86Avx2Fma | CpuIsaX86Avx512)) != 0)
                                  && micro_ops.qnk_dot_row != nullptr;
    const bool is_arm_single = (caps.active_isa_flags & CpuIsaArmNeon) != 0 && token_count == 1;
    const auto dot = [&](const uint8_t* data, const QnKPack* pack, float* result, size_t stride, size_t row) {
        if (is_arm_single)
        {
            static_cast<void>(stride);
            float sum = 0.0f;
            for (uint32_t block = 0; block < block_count; ++block)
            {
                const uint8_t* encoded = pack
                                             ? qnk_packed_block(*pack, row, block)
                                             : data + ((row * static_cast<size_t>(block_count) + block) * block_bytes);
                sum += qnk_dot_block(dtype,
                                     encoded,
                                     input + static_cast<size_t>(block) * block_size);
            }
            result[row] = sum;
            return;
        }
        if (use_simd_block32)
        {
            size_t encoded_stride = 0;
            const uint8_t* first = qnk_row0(data, pack, row, block_count, block_bytes, encoded_stride);
            for (size_t token = 0; token < token_count; ++token)
            {
                result[token * stride + row] = micro_ops.qnk_dot_row(dtype,
                                                                     first,
                                                                     encoded_stride,
                                                                     block_count,
                                                                     input + token * input_stride);
            }
            return;
        }
        for (size_t token = 0; token < token_count; ++token)
        {
            const float* token_input = input + token * input_stride;
            float sum = 0.0f;
            for (uint32_t block = 0; block < block_count; ++block)
            {
                const uint8_t* encoded = pack
                                             ? qnk_packed_block(*pack, row, block)
                                             : data + ((row * static_cast<size_t>(block_count) + block) * block_bytes);
                sum += qnk_dot_block(dtype,
                                     encoded,
                                     token_input + static_cast<size_t>(block) * block_size);
            }
            result[token * stride + row] = sum;
        }
    };
    const auto row_q8 = [&](const uint8_t* data, const QnKPack* pack, float* result, size_t row) {
        size_t encoded_stride = 0;
        const uint8_t* first = qnk_row0(data, pack, row, block_count, block_bytes, encoded_stride);
        result[row] = micro_ops.qnk_q8_row(dtype, first, encoded_stride, block_count,
                                           q8->codes, q8->scales, q8->sums);
    };

    if (token_count == 1)
    {
        if (q8)
        {
#if defined(_OPENMP)
            const uint64_t q8_operation_count = static_cast<uint64_t>(rows + rows2) * columns;
            const int q8_team_size = static_cast<int>(std::min<size_t>(rows + rows2,
                                                                       static_cast<size_t>(cpu_linear_team_size(q8_operation_count, dtype))));
            if (q8_team_size > 1)
            {
                if (paired)
                {
#pragma omp parallel num_threads(q8_team_size)
                    {
#pragma omp for schedule(static) nowait
                        for (int64_t row = 0; row < static_cast<int64_t>(rows); ++row)
                            row_q8(raw, packed, output, static_cast<size_t>(row));
#pragma omp for schedule(static) nowait
                        for (int64_t row = 0; row < static_cast<int64_t>(rows2); ++row)
                            row_q8(raw2, packed2, output2_data, static_cast<size_t>(row));
                    }
                }
                else
                {
#pragma omp parallel for schedule(static) num_threads(q8_team_size)
                    for (int64_t row = 0; row < static_cast<int64_t>(rows); ++row)
                        row_q8(raw, packed, output, static_cast<size_t>(row));
                }
                return;
            }
#endif
            for (size_t row = 0; row < rows; ++row)
                row_q8(raw, packed, output, row);
            if (paired)
                for (size_t row = 0; row < rows2; ++row)
                    row_q8(raw2, packed2, output2_data, row);
            return;
        }
#if defined(_OPENMP)
        const uint64_t operation_count = static_cast<uint64_t>(rows + rows2) * columns;
        const int team_size = static_cast<int>(std::min<size_t>(rows + rows2, static_cast<size_t>(cpu_linear_team_size(operation_count, dtype))));
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
#endif
        for (int64_t index = 0; index < static_cast<int64_t>(rows + rows2); ++index)
        {
            if (static_cast<size_t>(index) < rows)
                dot(raw, packed, output, output_stride, static_cast<size_t>(index));
            else if (paired)
                dot(raw2, packed2, output2_data, output_stride2, static_cast<size_t>(index) - rows);
        }
        return;
    }

    // Prefill decodes one 8-row weight tile per block and reuses it across four
    // tokens, matching the GPU kernel's token tile instead of re-decoding the
    // same block for every token.
    const size_t first_tiles = (rows + 7) / 8;
    const size_t tile_count = first_tiles + (rows2 + 7) / 8;
#if defined(_OPENMP)
    const uint64_t operation_count = static_cast<uint64_t>(rows + rows2) * columns * token_count;
    const int team_size = static_cast<int>(std::min<size_t>(tile_count, static_cast<size_t>(cpu_linear_team_size(operation_count, dtype))));
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
#endif
    for (int64_t tile = 0; tile < static_cast<int64_t>(tile_count); ++tile)
    {
        size_t first_row = static_cast<size_t>(tile) * 8;
        size_t tile_rows = rows;
        const uint8_t* tile_raw = raw;
        const QnKPack* tile_packed = packed;
        float* tile_output = output;
        size_t tile_stride = output_stride;
        if (paired)
        {
            if (static_cast<size_t>(tile) >= first_tiles)
            {
                first_row = (static_cast<size_t>(tile) - first_tiles) * 8;
                tile_rows = rows2;
                tile_raw = raw2;
                tile_packed = packed2;
                tile_output = output2_data;
                tile_stride = output_stride2;
            }
        }
        const uint32_t output_count = static_cast<uint32_t>(std::min<size_t>(8, tile_rows - first_row));
        qnk_gemm_tile(tile_raw, tile_packed, dtype, columns, first_row, output_count,
                      input, input_stride, token_count, tile_output, tile_stride);
    }
}

enum QnKNeed : uint32_t
{
    QnKNeedNative = 1u,
    QnKNeedQ8 = 2u,
    QnKNeedRepack = 4u
};

enum QnKRepackLayout : uint32_t
{
    kRepackRowsPerBlock = 8,
    kRepackRowsPerTile = 16,
    kRepackQ4kBlockBytes = 1152,
    kRepackQ5kBlockBytes = 1408,
    kRepackQ6kBlockBytes = 1680,
    kRepackQ8kx4Doffset = 0,
    kRepackQ8kx4ValuesOffset = 16,
    kRepackQ8kx4BsumsOffset = 1040,
    kRepackQ8kx4BlockElements = 256
};

static inline uint32_t repack_block_bytes(DType dtype) noexcept
{
    switch (dtype)
    {
    case DType::Q4K: return kRepackQ4kBlockBytes;
    case DType::Q5K: return kRepackQ5kBlockBytes;
    case DType::Q6K: return kRepackQ6kBlockBytes;
    default: return 0;
    }
}

static void pack_repack_k4_scales(const uint8_t* const* rows, uint8_t* scales) noexcept
{
    uint8_t s[8];
    uint8_t m[8];
    for (uint32_t group = 0; group < 4; ++group)
    {
        for (uint32_t row = 0; row < 8; ++row)
        {
            s[row] = rows[row][4 + group] & 63u;
            m[row] = rows[row][8 + group] & 63u;
        }
        uint8_t* group_scales = scales + group * 12;
        group_scales[0] = static_cast<uint8_t>((s[0] & 63) + ((s[4] & 48) << 2));
        group_scales[1] = static_cast<uint8_t>((s[1] & 63) + ((s[5] & 48) << 2));
        group_scales[2] = static_cast<uint8_t>((s[2] & 63) + ((s[6] & 48) << 2));
        group_scales[3] = static_cast<uint8_t>((s[3] & 63) + ((s[7] & 48) << 2));
        group_scales[4] = static_cast<uint8_t>((m[0] & 63) + ((m[4] & 48) << 2));
        group_scales[5] = static_cast<uint8_t>((m[1] & 63) + ((m[5] & 48) << 2));
        group_scales[6] = static_cast<uint8_t>((m[2] & 63) + ((m[6] & 48) << 2));
        group_scales[7] = static_cast<uint8_t>((m[3] & 63) + ((m[7] & 48) << 2));
        group_scales[8] = static_cast<uint8_t>((s[4] & 15) + ((m[4] & 15) << 4));
        group_scales[9] = static_cast<uint8_t>((s[5] & 15) + ((m[5] & 15) << 4));
        group_scales[10] = static_cast<uint8_t>((s[6] & 15) + ((m[6] & 15) << 4));
        group_scales[11] = static_cast<uint8_t>((s[7] & 15) + ((m[7] & 15) << 4));
    }
    for (uint32_t group = 0; group < 4; ++group)
    {
        for (uint32_t row = 0; row < 8; ++row)
        {
            s[row] = static_cast<uint8_t>(((rows[row][4 + group] & 192) >> 2) | (rows[row][12 + group] & 15));
            m[row] = static_cast<uint8_t>(((rows[row][8 + group] & 192) >> 2) | ((rows[row][12 + group] & 240) >> 4));
        }
        uint8_t* group_scales = scales + group * 12 + 48;
        group_scales[0] = static_cast<uint8_t>((s[0] & 63) + ((s[4] & 48) << 2));
        group_scales[1] = static_cast<uint8_t>((s[1] & 63) + ((s[5] & 48) << 2));
        group_scales[2] = static_cast<uint8_t>((s[2] & 63) + ((s[6] & 48) << 2));
        group_scales[3] = static_cast<uint8_t>((s[3] & 63) + ((s[7] & 48) << 2));
        group_scales[4] = static_cast<uint8_t>((m[0] & 63) + ((m[4] & 48) << 2));
        group_scales[5] = static_cast<uint8_t>((m[1] & 63) + ((m[5] & 48) << 2));
        group_scales[6] = static_cast<uint8_t>((m[2] & 63) + ((m[6] & 48) << 2));
        group_scales[7] = static_cast<uint8_t>((m[3] & 63) + ((m[7] & 48) << 2));
        group_scales[8] = static_cast<uint8_t>((s[4] & 15) + ((m[4] & 15) << 4));
        group_scales[9] = static_cast<uint8_t>((s[5] & 15) + ((m[5] & 15) << 4));
        group_scales[10] = static_cast<uint8_t>((s[6] & 15) + ((m[6] & 15) << 4));
        group_scales[11] = static_cast<uint8_t>((s[7] & 15) + ((m[7] & 15) << 4));
    }
}

static void repack_q4k_block(const uint8_t* const* rows, uint8_t* output) noexcept
{
    uint8_t* d = output;
    uint8_t* dmin = output + 16;
    uint8_t* scales = output + 32;
    uint8_t* qs = output + 128;
    for (uint32_t row = 0; row < kRepackRowsPerBlock; ++row)
    {
        const uint8_t* source = rows[row];
        std::memcpy(d + row * 2, source, 2);
        std::memcpy(dmin + row * 2, source + 2, 2);
        for (uint32_t chunk = 0; chunk < 16; ++chunk)
            std::memcpy(qs + chunk * 64 + row * 8, source + 16 + chunk * 8, 8);
    }
    pack_repack_k4_scales(rows, scales);
}

static void repack_q5k_block(const uint8_t* const* rows, uint8_t* output) noexcept
{
    uint8_t* d = output;
    uint8_t* dmin = output + 16;
    uint8_t* scales = output + 32;
    uint8_t* qh = output + 128;
    uint8_t* qs = output + 384;
    for (uint32_t row = 0; row < kRepackRowsPerBlock; ++row)
    {
        const uint8_t* source = rows[row];
        std::memcpy(d + row * 2, source, 2);
        std::memcpy(dmin + row * 2, source + 2, 2);
        for (uint32_t chunk = 0; chunk < 4; ++chunk)
            std::memcpy(qh + chunk * 64 + row * 8, source + 16 + chunk * 8, 8);
        for (uint32_t chunk = 0; chunk < 16; ++chunk)
            std::memcpy(qs + chunk * 64 + row * 8, source + 48 + chunk * 8, 8);
    }
    pack_repack_k4_scales(rows, scales);
}

static void repack_q6k_block(const uint8_t* const* rows, uint8_t* output) noexcept
{
    uint8_t* d = output;
    uint8_t* scales = output + 16;
    uint8_t* ql = output + 144;
    uint8_t* qh = output + 1168;
    for (uint32_t row = 0; row < kRepackRowsPerBlock; ++row)
    {
        const uint8_t* source = rows[row];
        std::memcpy(d + row * 2, source + 208, 2);
        for (uint32_t group = 0; group < 16; ++group)
            scales[group * 8 + row] = source[192 + group];
        for (uint32_t chunk = 0; chunk < 16; ++chunk)
            std::memcpy(ql + chunk * 64 + row * 8, source + chunk * 8, 8);
        for (uint32_t chunk = 0; chunk < 8; ++chunk)
            std::memcpy(qh + chunk * 64 + row * 8, source + 128 + chunk * 8, 8);
    }
}

static void repack_build_block(DType dtype, const uint8_t* const* rows, uint8_t* output) noexcept
{
    switch (dtype)
    {
    case DType::Q4K: repack_q4k_block(rows, output); break;
    case DType::Q5K: repack_q5k_block(rows, output); break;
    case DType::Q6K: repack_q6k_block(rows, output); break;
    default: std::memset(output, 0, repack_block_bytes(dtype)); break;
    }
}

// K-quant -> Q8_0 blocks for the int8-activation dots.
static bool build_q8_compat(const uint8_t* raw,
                            DType dtype,
                            size_t rows,
                            uint32_t columns,
                            std::vector<uint8_t>& output)
{
    const uint32_t block_size = qnk_block_size(dtype);
    const uint32_t source_blocks = block_size == 0 ? 0 : columns / block_size;
    const uint32_t target_blocks = columns / 32;
    const size_t source_bytes = qnk_block_bytes(dtype);
    if (block_size < 32 || source_bytes == 0 || target_blocks == 0 || columns % block_size != 0)
        return false;
    output.resize(rows * static_cast<size_t>(target_blocks) * 34);
    alignas(64) float decoded[256];
    for (size_t row = 0; row < rows; ++row)
        for (uint32_t block = 0; block < source_blocks; ++block)
        {
            const uint8_t* source = raw
                                    + (row * static_cast<size_t>(source_blocks) + block) * source_bytes;
            qnk_dequantize_block(dtype, source, decoded);
            for (uint32_t sub = 0; sub < block_size / 32; ++sub)
            {
                const float* values = decoded + sub * 32;
                float maximum = 0.0f;
                for (uint32_t index = 0; index < 32; ++index)
                    maximum = std::max(maximum, std::fabs(values[index]));
                const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
                uint8_t* destination = output.data()
                                       + (row * static_cast<size_t>(target_blocks)
                                          + block * (block_size / 32) + sub)
                                             * 34;
                const uint16_t half = float_to_f16(scale);
                std::memcpy(destination, &half, sizeof(half));
                const float inverse = 1.0f / scale;
                for (uint32_t index = 0; index < 32; ++index)
                {
                    const float scaled = std::max(-127.0f, std::min(127.0f, values[index] * inverse));
                    destination[2 + index] = static_cast<uint8_t>(static_cast<int8_t>(std::lround(scaled)));
                }
            }
        }
    return true;
}

// Q8_0 4-row x 4-token repack for the 4x8 GEMM.
static bool build_q8_pack(const uint8_t* raw,
                          size_t rows,
                          uint32_t columns,
                          std::vector<uint8_t>& output)
{
    if (raw == nullptr || rows == 0 || rows % 4 != 0 || columns % 32 != 0)
        return false;
    const uint32_t block_count = columns / 32;
    const size_t tile_count = rows / 4;
    output.resize(tile_count * block_count * 144);
    for (size_t tile = 0; tile < tile_count; ++tile)
        for (uint32_t block = 0; block < block_count; ++block)
        {
            uint8_t* destination = output.data() + (tile * block_count + block) * 144;
            for (uint32_t row = 0; row < 4; ++row)
            {
                const uint8_t* source = raw
                                        + ((tile * 4 + row) * static_cast<size_t>(block_count) + block) * 34;
                std::memcpy(destination + row * 2, source, 2);
            }
            for (uint32_t index = 0; index < 16; ++index)
            {
                const uint32_t row = index % 4;
                const uint32_t chunk = index / 4;
                const uint8_t* source = raw
                                        + ((tile * 4 + row) * static_cast<size_t>(block_count) + block) * 34 + 2
                                        + chunk * 8;
                std::memcpy(destination + 16 + index * 8, source, 8);
            }
        }
    return true;
}

static bool qnk_pack_satisfied(const QnKPack* pack,
                               DType dtype,
                               size_t rows,
                               uint32_t columns,
                               uint32_t need) noexcept
{
    if (!pack || !pack->valid_shape(dtype, rows, columns))
        return false;
    if ((need & QnKNeedNative) != 0 && !pack->valid())
        return false;
    if ((need & QnKNeedQ8) != 0 && pack->q8_compat.empty() && pack->q8_pack.empty())
        return false;
    if ((need & QnKNeedRepack) != 0 && pack->repack.empty())
        return false;
    return true;
}

static bool fill_qnk_pack(const TensorData& matrix,
                          const Span<const uint8_t>& raw,
                          const QnKPack* cached,
                          bool shape_ok,
                          size_t rows,
                          uint32_t columns,
                          uint32_t need,
                          QnKPack* packed)
{
    const bool want_native = (need & QnKNeedNative) != 0 || (shape_ok && cached->valid());
    const bool want_q8 = (need & QnKNeedQ8) != 0
                         || (shape_ok && (!cached->q8_compat.empty() || !cached->q8_pack.empty()));
    const bool want_repack = (need & QnKNeedRepack) != 0 || (shape_ok && !cached->repack.empty());
    const bool copy_native = shape_ok && cached->valid();
    const bool copy_q8_compat = shape_ok && !cached->q8_compat.empty();
    const bool copy_q8_pack = shape_ok && !cached->q8_pack.empty();
    const bool copy_repack = shape_ok && !cached->repack.empty();

    if (copy_native)
    {
        packed->dtype = cached->dtype;
        packed->rows = cached->rows;
        packed->columns = cached->columns;
        packed->block_count = cached->block_count;
        packed->storage = cached->storage;
    }
    else if (want_native)
    {
        if (!qnk_pack_weights(raw.data(), raw.size(), matrix.dtype, rows, columns, *packed))
            return false;
    }
    else
    {
        packed->dtype = matrix.dtype;
        packed->rows = rows;
        packed->columns = columns;
        packed->block_count = columns / qnk_block_size(matrix.dtype);
    }
    if (copy_q8_compat)
        packed->q8_compat = cached->q8_compat;
    if (copy_q8_pack)
        packed->q8_pack = cached->q8_pack;
    if (want_q8 && !copy_q8_compat && !copy_q8_pack)
    {
        if (qnk_block_size(matrix.dtype) == 32)
        {
            if (matrix.dtype != DType::Q8_0
                || !build_q8_pack(raw.data(), rows, columns, packed->q8_pack))
                return false;
        }
        else if (!build_q8_compat(raw.data(), matrix.dtype, rows, columns, packed->q8_compat))
        {
            return false;
        }
    }
    if (copy_repack)
        packed->repack = cached->repack;
    else if (want_repack && !qnk_repack_weights(raw.data(), raw.size(), matrix.dtype, rows, columns, packed->repack))
        return false;
    return true;
}

static const QnKPack* get_qnk_packed_weights(const TensorData& matrix,
                                             CpuQnkSidecar* sidecar,
                                             QnKPack* fallback_storage,
                                             size_t rows,
                                             uint32_t columns,
                                             uint32_t need) noexcept
{
    static Mutex build_locks[64];
    const Span<const uint8_t> raw = matrix.qnk_values();
    if (raw.empty())
        return 0;

    if (sidecar != 0)
    {
        const QnKPack* fast = static_cast<const QnKPack*>(sidecar->active.load());
        if (qnk_pack_satisfied(fast, matrix.dtype, rows, columns, need))
            return fast;
    }
    else
    {
        if (fallback_storage == 0)
            return 0;
        fallback_storage->clear();
        try
        {
            if (!fill_qnk_pack(matrix, raw, 0, false, rows, columns, need, fallback_storage))
                return 0;
            return fallback_storage;
        }
        catch (...)
        {
            return 0;
        }
    }

    const uintptr_t storage_key = reinterpret_cast<uintptr_t>(raw.data());
    Mutex& build_mutex = build_locks[(storage_key >> 6) & 63u];
    build_mutex.lock();
    QnKPack* packed = 0;
    try
    {
        const QnKPack* cached = static_cast<const QnKPack*>(sidecar->active.load());
        const bool shape_ok = cached && cached->valid_shape(matrix.dtype, rows, columns);
        if (qnk_pack_satisfied(cached, matrix.dtype, rows, columns, need))
        {
            build_mutex.unlock();
            return cached;
        }

        packed = new QnKPack();
        if (!fill_qnk_pack(matrix, raw, cached, shape_ok, rows, columns, need, packed))
        {
            delete packed;
            build_mutex.unlock();
            return 0;
        }
        if (cached != 0)
            sidecar->retired.push_back(cached);
        sidecar->active.store(packed);
        build_mutex.unlock();
        return packed;
    }
    catch (...)
    {
        delete packed;
        build_mutex.unlock();
        return 0;
    }
}

struct Q8Payload
{
    const QnKPack* pack;
    const std::vector<uint8_t>* data;

    Q8Payload()
        : pack(0), data(0)
    {
    }

    NCNN_MOE_NODISCARD bool valid() const noexcept
    {
        return data != 0 && !data->empty();
    }
};

static Q8Payload q8_payload(const TensorData& matrix,
                            CpuQnkSidecar* sidecar,
                            QnKPack* fallback_storage,
                            size_t rows,
                            uint32_t columns)
{
    Q8Payload payload;
    payload.pack = get_qnk_packed_weights(matrix, sidecar, fallback_storage, rows, columns, QnKNeedQ8);
    if (!payload.pack)
        return payload;
    payload.data = !payload.pack->q8_compat.empty() ? &payload.pack->q8_compat : &payload.pack->q8_pack;
    return payload;
}

bool qnk_pack_weights(const uint8_t* raw,
                      size_t raw_bytes,
                      DType dtype,
                      size_t rows,
                      uint32_t columns,
                      QnKPack& output) noexcept
{
    const uint64_t expected = qnk_storage_bytes(dtype, rows, columns);
    const uint64_t packed_bytes = qnk_packed_storage_bytes(dtype, rows, columns);
    if (!raw || expected == 0 || expected != raw_bytes || packed_bytes == 0
        || packed_bytes > std::numeric_limits<size_t>::max())
        return false;
    const uint32_t block_count = columns / qnk_block_size(dtype);
    const size_t tile_count = (rows + 7) / 8;
    const size_t block_bytes = qnk_block_bytes(dtype);
    QnKPack packed;
    packed.dtype = dtype;
    packed.rows = rows;
    packed.columns = columns;
    packed.block_count = block_count;
    packed.storage.resize(static_cast<size_t>(packed_bytes), 0);
    for (size_t tile = 0; tile < tile_count; ++tile)
    {
        for (uint32_t block = 0; block < block_count; ++block)
        {
            for (uint32_t lane = 0; lane < 8; ++lane)
            {
                const size_t row = tile * 8 + lane;
                uint8_t* destination = packed.storage.data()
                                       + (((tile * block_count + block) * 8 + lane) * block_bytes);
                if (row < rows)
                {
                    const uint8_t* source = raw
                                            + ((row * static_cast<size_t>(block_count) + block) * block_bytes);
                    std::memcpy(destination, source, block_bytes);
                }
            }
        }
    }
    output = std::move(packed);
    return true;
}

bool qnk_repack_dtype_supported(DType dtype) noexcept
{
    return repack_block_bytes(dtype) != 0;
}

uint64_t qnk_repack_storage_bytes(DType dtype, size_t rows, uint32_t columns) noexcept
{
    const uint64_t block_bytes = repack_block_bytes(dtype);
    if (block_bytes == 0 || rows == 0 || columns == 0 || columns % qnk_block_elements != 0)
        return 0;
    const uint64_t tile_count = ((rows + 15) / 16) * 2;
    const uint64_t block_count = columns / qnk_block_elements;
    return tile_count * block_count * block_bytes;
}

bool qnk_repack_weights(const uint8_t* raw,
                        size_t raw_bytes,
                        DType dtype,
                        size_t rows,
                        uint32_t columns,
                        std::vector<uint8_t>& output) noexcept
{
    const uint64_t expected = qnk_storage_bytes(dtype, rows, columns);
    const uint64_t repack_bytes = qnk_repack_storage_bytes(dtype, rows, columns);
    if (raw == nullptr || expected == 0 || expected != raw_bytes || repack_bytes == 0
        || repack_bytes > std::numeric_limits<size_t>::max()
        || !qnk_repack_dtype_supported(dtype))
    {
        return false;
    }
    const uint32_t block_count = columns / qnk_block_elements;
    const uint32_t native_bytes = static_cast<uint32_t>(qnk_block_bytes(dtype));
    const uint32_t repack_bytes_per_block = repack_block_bytes(dtype);
    const size_t tile_count = (rows + 15) / 16;
    try
    {
        output.assign(static_cast<size_t>(repack_bytes), 0);
    }
    catch (...)
    {
        return false;
    }
    alignas(64) uint8_t zero_block[256] = {};
    for (size_t tile = 0; tile < tile_count; ++tile)
    {
        for (size_t half = 0; half < 2; ++half)
        {
            const size_t first_row = tile * 16 + half * 8;
            for (uint32_t block = 0; block < block_count; ++block)
            {
                const uint8_t* row_blocks[8] = {};
                for (size_t lane = 0; lane < 8; ++lane)
                {
                    const size_t row = first_row + lane;
                    row_blocks[lane] = row < rows
                                           ? raw + (row * block_count + block) * native_bytes
                                           : zero_block;
                }
                uint8_t* destination = output.data()
                                       + ((tile * 2 + half) * block_count + block) * repack_bytes_per_block;
                repack_build_block(dtype, row_blocks, destination);
            }
        }
    }
    return true;
}

static void qnk_repack_q8k_x4_pack(const uint8_t* const rows[4],
                                   uint32_t block_count,
                                   uint8_t* output) noexcept
{
    for (uint32_t block = 0; block < block_count; ++block)
    {
        uint8_t* destination = output + static_cast<size_t>(block) * qnk_q8k_x4_block_bytes;
        for (size_t token = 0; token < 4; ++token)
        {
            const uint8_t* row = rows[token] + static_cast<size_t>(block) * qnk_block_bytes(DType::Q8K);
            std::memcpy(destination + kRepackQ8kx4Doffset + token * 4, row, 4);
            const int8_t* codes = reinterpret_cast<const int8_t*>(row + 4);
            for (uint32_t group = 0; group < kRepackQ8kx4BlockElements / 4; ++group)
            {
                std::memcpy(destination + kRepackQ8kx4ValuesOffset + group * 16 + token * 4,
                            codes + group * 4, 4);
            }
            std::memcpy(destination + kRepackQ8kx4BsumsOffset + token * 32, row + 260, 32);
        }
    }
}

static void qnk_q8k_repack_gemm(const QnKPack& repack,
                                DType dtype,
                                size_t rows,
                                uint32_t columns,
                                const QnkQ8Input& quantized,
                                float* output,
                                size_t output_stride) noexcept
{
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    if (!repack.valid_repack() || micro_ops.qnk_repack_tile16x4 == nullptr
        || quantized.k_x4.empty() || quantized.k_x4_groups == 0
        || output == nullptr || rows == 0 || columns == 0
        || columns % qnk_block_elements != 0)
    {
        return;
    }
    const uint32_t block_count = columns / qnk_block_elements;
    const uint32_t block_bytes = repack_block_bytes(dtype);
    const size_t tile_stride = static_cast<size_t>(block_count) * block_bytes;
    const size_t group_stride = static_cast<size_t>(block_count) * qnk_q8k_x4_block_bytes;
    const size_t tile_count = (rows + kRepackRowsPerTile - 1) / kRepackRowsPerTile;
    const size_t token_count = quantized.rows;
    const size_t groups = (token_count + 3) / 4;
    int team_size = 1;
#if defined(_OPENMP)
    const uint64_t operations = static_cast<uint64_t>(rows) * columns * token_count;
    team_size = static_cast<int>(std::min<size_t>(tile_count,
                                                  static_cast<size_t>(cpu_linear_team_size(operations, dtype))));
#endif
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
    for (int64_t tile_index = 0; tile_index < static_cast<int64_t>(tile_count); ++tile_index)
    {
        const size_t row0 = static_cast<size_t>(tile_index) * kRepackRowsPerTile;
        const uint32_t valid_rows = static_cast<uint32_t>(std::min<size_t>(kRepackRowsPerTile, rows - row0));
        const uint8_t* weights = repack.repack.data() + static_cast<size_t>(tile_index) * 2 * tile_stride;
        for (size_t group = 0; group < groups; ++group)
        {
            const uint32_t valid_tokens = static_cast<uint32_t>(std::min<size_t>(4, token_count - group * 4));
            micro_ops.qnk_repack_tile16x4(dtype, weights, block_bytes, tile_stride, block_count,
                                          quantized.k_x4.data() + group * group_stride,
                                          valid_tokens, valid_rows,
                                          output + group * 4 * output_stride + row0, output_stride);
        }
    }
}

static bool qnk_linear_impl(std::initializer_list<const TensorData*> matrices,
                            const ActivationBuffer& input,
                            std::initializer_list<ActivationBuffer*> outputs,
                            bool use_packed_weights,
                            Span<CpuQnkSidecar* const> sidecars,
                            bool use_q8_activations,
                            QnkQ8Input* q8_input)
{
    const size_t matrix_count = matrices.size();
    const TensorData* const* weights = matrices.begin();
    ActivationBuffer* const* results = outputs.begin();
    bool convert_activations = input.dtype() == DType::BFloat16;
    for (size_t index = 0; index < matrix_count; ++index)
        convert_activations = convert_activations || results[index]->dtype() == DType::BFloat16;
    if (convert_activations)
    {
        ActivationBuffer prepared;
        const ActivationBuffer* float_input = &input;
        if (input.dtype() == DType::BFloat16)
        {
            prepared.reset(input.rows(), input.columns(), false);
            for (size_t row = 0; row < input.rows(); ++row)
            {
                const auto source = input.row_bytes(row);
                for (uint32_t column = 0; column < input.columns(); ++column)
                {
                    uint16_t value;
                    std::memcpy(&value, source.data() + column * sizeof(value), sizeof(value));
                    prepared.row(row)[column] = bfloat16_to_float(value);
                }
            }
            float_input = &prepared;
        }
        std::array<ActivationBuffer, 2> projected;
        const bool success = matrix_count == 1
                                 ? qnk_linear_impl({weights[0]}, *float_input, {&projected[0]}, use_packed_weights, sidecars, use_q8_activations, q8_input)
                                 : qnk_linear_impl({weights[0], weights[1]}, *float_input, {&projected[0], &projected[1]}, use_packed_weights, sidecars, use_q8_activations, q8_input);
        if (!success)
            return false;
        for (size_t index = 0; index < matrix_count; ++index)
        {
            ActivationBuffer& destination = *results[index];
            if (destination.dtype() == DType::Float32)
            {
                destination.swap(projected[index]);
            }
            else
            {
                destination.reset(projected[index].rows(), projected[index].columns(), false);
                for (size_t row = 0; row < destination.rows(); ++row)
                {
                    const float* source = projected[index].row(row);
                    auto bytes = destination.mutable_row_bytes(row);
                    for (uint32_t column = 0; column < destination.columns(); ++column)
                    {
                        const uint16_t value = float_to_bfloat16(source[column]);
                        std::memcpy(bytes.data() + column * sizeof(value), &value, sizeof(value));
                    }
                }
            }
        }
        return true;
    }

    if (matrix_count == 0 || matrix_count > 2)
        return false;
    if (matrix_count == 2 && weights[0]->dtype != weights[1]->dtype)
        return false;

    const DType dtype = weights[0]->dtype;
    const uint32_t columns = weights[0]->shape[1];
    for (size_t i = 0; i < matrix_count; ++i)
        results[i]->reset(input.rows(), static_cast<uint32_t>(weights[i]->shape[0]), false);
    if (input.rows() == 0)
        return true;

    const CpuBackendCaps& caps = cpu_backend_caps();
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    const CpuMacroOps& ops = cpu_macro_ops();

    static thread_local QnkQ8Input q8_scratch;
    static thread_local Q8PackScratch q8_pack_scratch;

    const auto q8_row = [&]() {
        const QnkQ8Input& act = (q8_input != nullptr && q8_input->columns == columns
                                 && qnk_q8_input_matches(*q8_input, input))
                                    ? *q8_input
                                    : (qnk_quantize_input(input, q8_scratch), q8_scratch);
        if (act.rows != input.rows() || act.columns != columns)
            return QnkQ8Row{};
        return QnkQ8Row{act.codes.data(), act.scales.data(), act.sums.data()};
    };
    const auto q8k_get = [&]() -> const uint8_t* {
        if (!use_q8_activations || micro_ops.qnk_q8k_row == nullptr
            || !qnk_has_q8k(dtype) || columns % qnk_block_elements != 0)
            return nullptr;
        // Multi-token Q4K/Q5K/Q6K requires batched VNNI kernel to beat float tile GEMM.
        if (input.rows() > 1 && (dtype == DType::Q4K || dtype == DType::Q5K || dtype == DType::Q6K)
            && micro_ops.qnk_q8k_row_multi == nullptr)
            return nullptr;
        if (q8_input != nullptr && q8_input->columns == columns && qnk_q8k_input_matches(*q8_input, input))
            return q8_input->k_blocks.data();
        qnk_quantize_input(input, q8_scratch, true);
        if (q8_scratch.rows != input.rows() || q8_scratch.columns != columns || q8_scratch.k_blocks.empty())
            return nullptr;
        return q8_scratch.k_blocks.data();
    };
    const auto q8k_x4_get = [&]() -> const QnkQ8Input* {
        if (q8_input != nullptr && q8_input->columns == columns && qnk_q8k_x4_input_matches(*q8_input, input))
            return q8_input;
        qnk_quantize_input_kx4(input, q8_scratch);
        if (q8_scratch.rows != input.rows() || q8_scratch.columns != columns || q8_scratch.k_x4.empty())
            return nullptr;
        return &q8_scratch;
    };
    QnKPack fallback_packs[2];
    QnKPack q8_fallback_packs[2];
    const auto matrix_sidecar = [&](size_t i) -> CpuQnkSidecar* {
        return i < sidecars.size() ? sidecars[i] : 0;
    };
    const auto acquire_native_packs = [&](const QnKPack*(&packs)[2]) -> bool {
        if (!use_packed_weights)
            return true;
        for (size_t i = 0; i < matrix_count; ++i)
        {
            packs[i] = get_qnk_packed_weights(*weights[i], matrix_sidecar(i), &fallback_packs[i], weights[i]->shape[0], columns, QnKNeedNative);
            if (!packs[i])
                return false;
        }
        return true;
    };

    if (use_q8_activations && input.rows() >= 4
        && micro_ops.qnk_repack_tile16x4 != nullptr
        && qnk_repack_dtype_supported(dtype)
        && matrix_sidecar(0) != nullptr
        && (matrix_count == 1 || matrix_sidecar(1) != nullptr))
    {
        const QnKPack* repacks[2] = {0, 0};
        bool ok = true;
        for (size_t i = 0; i < matrix_count; ++i)
        {
            repacks[i] = get_qnk_packed_weights(*weights[i], matrix_sidecar(i), &fallback_packs[i], weights[i]->shape[0], columns, QnKNeedRepack);
            ok = ok && repacks[i] && repacks[i]->valid_repack();
        }
        if (ok)
        {
            if (const QnkQ8Input* x4 = q8k_x4_get())
            {
                for (size_t i = 0; i < matrix_count; ++i)
                {
                    qnk_q8k_repack_gemm(*repacks[i], dtype, weights[i]->shape[0], columns, *x4,
                                        results[i]->row(0), results[i]->columns());
                }
                return true;
            }
        }
    }

    if (const uint8_t* q8k = q8k_get())
    {
        const QnKPack* packs[2] = {0, 0};
        if (acquire_native_packs(packs))
        {
            for (size_t i = 0; i < matrix_count; ++i)
            {
                qnk_q8k_gemm(use_packed_weights ? nullptr : weights[i]->qnk_values().data(),
                             packs[i], dtype, weights[i]->shape[0], columns, q8k, input.rows(),
                             results[i]->row(0), results[i]->columns());
            }
            return true;
        }
    }

    if (use_q8_activations && micro_ops.qnk_q8_row != nullptr
        && qnk_q8_0_activation_dtype(dtype)
        && (caps.active_isa_flags & (CpuIsaX86Avx2Fma | CpuIsaX86Avx512)) != 0
        && columns % 32 == 0)
    {
        const QnKPack* packs[2] = {0, 0};
        if (acquire_native_packs(packs))
        {
            const QnkQ8Row view = q8_row();
            if (view.codes != nullptr)
            {
                for (size_t i = 0; i < matrix_count; ++i)
                {
                    qnk_q8_gemm(use_packed_weights ? nullptr : weights[i]->qnk_values().data(),
                                packs[i], dtype, weights[i]->shape[0], columns,
                                view.codes, view.scales, view.sums, input.rows(),
                                results[i]->row(0), results[i]->columns());
                }
                return true;
            }
        }
    }

    const bool q8_dtype = dtype == DType::Q4_0 || dtype == DType::Q4_1
                          || dtype == DType::Q5_0 || dtype == DType::Q5_1
                          || dtype == DType::Q8_0 || dtype == DType::IQ4NL;
    const bool has_arm_q8_prefill = caps.qnk_q8_supported
                                    && ops.qnk_prefill_q8_0 != nullptr
                                    && ops.qnk_prefill_q8_0_rows8 != nullptr
                                    && ops.qnk_prefill_q8 != nullptr
                                    && ops.qnk_prefill_q8_rows8 != nullptr;

    if (use_q8_activations && input.rows() > 1 && is_qnk_dtype(dtype)
        && qnk_block_size(dtype) != 32 && has_arm_q8_prefill)
    {
        Q8Payload fallbacks[2];
        bool ok = true;
        for (size_t i = 0; i < matrix_count; ++i)
        {
            fallbacks[i] = q8_payload(*weights[i], matrix_sidecar(i), &q8_fallback_packs[i], weights[i]->shape[0], columns);
            ok = ok && fallbacks[i].valid();
        }
        if (ok)
        {
            const QnkQ8Row view = q8_row();
            if (view.codes != nullptr)
            {
                bool all_rows8 = true;
                for (size_t i = 0; i < matrix_count; ++i)
                    all_rows8 = all_rows8 && (weights[i]->shape[0] % 8 == 0);
                for (size_t i = 0; i < matrix_count; ++i)
                {
                    if (all_rows8)
                    {
                        ops.qnk_prefill_q8_0_rows8(fallbacks[i].data->data(), weights[i]->shape[0], columns,
                                                   view.codes, view.scales, input.rows(),
                                                   results[i]->row(0), results[i]->columns());
                    }
                    else
                    {
                        ops.qnk_prefill_q8_0(fallbacks[i].data->data(), weights[i]->shape[0], columns,
                                             view.codes, view.scales, input.rows(),
                                             results[i]->row(0), results[i]->columns());
                    }
                }
                return true;
            }
        }
    }

    if (use_q8_activations && input.rows() > 1 && q8_dtype && has_arm_q8_prefill)
    {
        bool rows_div4 = true;
        for (size_t i = 0; i < matrix_count; ++i)
            rows_div4 = rows_div4 && (weights[i]->shape[0] % 4 == 0);
        if (dtype == DType::Q8_0 && rows_div4 && input.rows() % 4 == 0
            && caps.qnk_i8mm_supported
            && micro_ops.qnk_q8_quant_pack4 != nullptr
            && ops.qnk_prefill_q8_0_gemm8 != nullptr
            && ops.qnk_prefill_q8_0_gemm4 != nullptr
            && (matrix_count == 1 || ops.qnk_prefill_q8_0_gemm16 != nullptr))
        {
            Q8Payload weight_packs[2];
            bool ok = true;
            for (size_t i = 0; i < matrix_count; ++i)
            {
                weight_packs[i] = q8_payload(*weights[i], matrix_sidecar(i), &q8_fallback_packs[i], weights[i]->shape[0], columns);
                ok = ok && weight_packs[i].valid();
            }
            if (ok)
            {
                Q8PackScratch& scratch = q8_pack_scratch;
                scratch.pack.resize(input.rows() * static_cast<std::size_t>(columns));
                scratch.scales.resize(input.rows() * static_cast<std::size_t>(columns / 32));
                micro_ops.qnk_q8_quant_pack4(input.row(0), input.rows(), columns,
                                             scratch.pack.data(), scratch.scales.data());
                const uint8_t* act_pack = reinterpret_cast<const uint8_t*>(scratch.pack.data());
                const float* act_scales = scratch.scales.data();
                for (size_t i = 0; i < matrix_count; ++i)
                {
                    if (matrix_count > 1 && input.rows() % 16 == 0)
                    {
                        ops.qnk_prefill_q8_0_gemm16(weight_packs[i].data->data(), weights[i]->shape[0], columns,
                                                    act_pack, act_scales, input.rows(),
                                                    results[i]->row(0), results[i]->columns());
                    }
                    else if (input.rows() % 8 == 0)
                    {
                        ops.qnk_prefill_q8_0_gemm8(weight_packs[i].data->data(), weights[i]->shape[0], columns,
                                                   act_pack, act_scales, input.rows(),
                                                   results[i]->row(0), results[i]->columns());
                    }
                    else
                    {
                        ops.qnk_prefill_q8_0_gemm4(weight_packs[i].data->data(), weights[i]->shape[0], columns,
                                                   act_pack, act_scales, input.rows(),
                                                   results[i]->row(0), results[i]->columns());
                    }
                }
                return true;
            }
        }
        const QnkQ8Row view = q8_row();
        if (view.codes != nullptr)
        {
            bool all_rows8 = true;
            for (size_t i = 0; i < matrix_count; ++i)
                all_rows8 = all_rows8 && (weights[i]->shape[0] % 8 == 0);
            for (size_t i = 0; i < matrix_count; ++i)
            {
                const uint8_t* wraw = weights[i]->qnk_values().data();
                const size_t wrows = weights[i]->shape[0];
                if (dtype == DType::Q8_0)
                {
                    if (all_rows8)
                    {
                        ops.qnk_prefill_q8_0_rows8(wraw, wrows, columns, view.codes, view.scales, input.rows(),
                                                   results[i]->row(0), results[i]->columns());
                    }
                    else
                    {
                        ops.qnk_prefill_q8_0(wraw, wrows, columns, view.codes, view.scales, input.rows(),
                                             results[i]->row(0), results[i]->columns());
                    }
                }
                else if (all_rows8)
                {
                    ops.qnk_prefill_q8_rows8(dtype, wraw, wrows, columns, view.codes, view.scales, view.sums,
                                             input.rows(), results[i]->row(0), results[i]->columns());
                }
                else
                {
                    ops.qnk_prefill_q8(dtype, wraw, wrows, columns, view.codes, view.scales, view.sums,
                                       input.rows(), results[i]->row(0), results[i]->columns());
                }
            }
            return true;
        }
    }

    if ((caps.active_isa_flags & CpuIsaArmNeon) != 0
        && use_q8_activations && input.rows() == 1 && is_qnk_dtype(dtype)
        && qnk_block_size(dtype) != 32 && caps.qnk_q8_supported)
    {
        Q8Payload fallbacks[2];
        bool ok = true;
        for (size_t i = 0; i < matrix_count; ++i)
        {
            fallbacks[i] = q8_payload(*weights[i], matrix_sidecar(i), &q8_fallback_packs[i], weights[i]->shape[0], columns);
            ok = ok && fallbacks[i].valid();
        }
        if (ok)
        {
            const QnkQ8Row q8 = q8_row();
            if (q8.codes != nullptr)
            {
                if (matrix_count == 1)
                {
                    qnk_gemm<false>(fallbacks[0].data->data(), nullptr, DType::Q8_0, weights[0]->shape[0], columns,
                                    input.row(0), columns, 1, results[0]->row(0), results[0]->columns(),
                                    nullptr, nullptr, nullptr, &q8);
                }
                else
                {
                    qnk_gemm<true>(fallbacks[0].data->data(), nullptr, DType::Q8_0, weights[0]->shape[0], columns,
                                   input.row(0), columns, 1, results[0]->row(0), results[0]->columns(),
                                   weights[1], nullptr, results[1], &q8, fallbacks[1].data->data());
                }
                return true;
            }
        }
    }

    QnkQ8Row q8;
    bool q8_enabled = use_q8_activations && input.rows() == 1
                      && qnk_block_size(dtype) == 32 && q8_dtype && caps.qnk_q8_supported;
    if (q8_enabled)
    {
        q8 = q8_row();
        q8_enabled = q8.codes != nullptr;
    }

    const QnKPack* packs[2] = {0, 0};
    if (!acquire_native_packs(packs))
        return false;

    const uint8_t* raw0 = use_packed_weights ? nullptr : weights[0]->qnk_values().data();
    if (matrix_count == 1)
    {
        qnk_gemm<false>(raw0, packs[0], dtype, weights[0]->shape[0], columns,
                        input.row(0), columns, input.rows(), results[0]->row(0), results[0]->columns(),
                        nullptr, nullptr, nullptr, q8_enabled ? &q8 : nullptr);
    }
    else
    {
        qnk_gemm<true>(use_packed_weights ? weights[0]->qnk_values().data() : raw0,
                       packs[0], dtype, weights[0]->shape[0], columns,
                       input.row(0), columns, input.rows(), results[0]->row(0), results[0]->columns(),
                       weights[1], packs[1], results[1], q8_enabled ? &q8 : nullptr);
    }
    return true;
}

bool forward_linear_qnk(std::initializer_list<const TensorData*> matrices,
                        const ActivationBuffer& input,
                        std::initializer_list<ActivationBuffer*> outputs,
                        bool use_packed_weights,
                        Span<CpuQnkSidecar* const> sidecars,
                        bool use_q8_activations,
                        QnkQ8Input* q8_input)
{
    return qnk_linear_impl(matrices, input, outputs, use_packed_weights, sidecars, use_q8_activations, q8_input);
}

void qnk_quantize_input(const ActivationBuffer& input, QnkQ8Input& quantized, bool k_blocks) noexcept
{
    quantized.source = nullptr;
    quantized.rows = 0;
    quantized.columns = 0;
    const CpuBackendCaps& caps = cpu_backend_caps();
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    if ((k_blocks ? (micro_ops.qnk_q8k_quantize == nullptr || micro_ops.qnk_q8k_row == nullptr)
                  : (!caps.qnk_q8_supported || micro_ops.qnk_q8_quant == nullptr))
        || input.dtype() != DType::Float32 || input.rows() == 0 || input.columns() == 0
        || input.columns() % (k_blocks ? qnk_block_elements : 32) != 0)
    {
        return;
    }
    try
    {
#if defined(_OPENMP)
        const int team_size = omp_in_parallel() != 0
                                  ? 1
                                  : static_cast<int>(std::min<size_t>(input.rows(), static_cast<size_t>(cpu_linear_num_threads())));
#else
        const int team_size = 1;
#endif
        if (k_blocks)
        {
            const uint32_t block_count = input.columns() / qnk_block_elements;
            const size_t block_bytes = qnk_block_bytes(DType::Q8K);
            quantized.k_blocks.resize(input.rows() * static_cast<size_t>(block_count) * block_bytes);
            uint8_t* blocks = quantized.k_blocks.data();
            const size_t row_bytes = static_cast<size_t>(block_count) * block_bytes;
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
            for (int64_t token_index = 0; token_index < static_cast<int64_t>(input.rows()); ++token_index)
            {
                const auto token = static_cast<std::size_t>(token_index);
                micro_ops.qnk_q8k_quantize(input.row(token),
                                           blocks + token * row_bytes,
                                           input.columns());
            }
        }
        else
        {
            const uint32_t block_count = input.columns() / 32;
            quantized.codes.resize(input.rows() * input.columns());
            quantized.scales.resize(input.rows() * block_count);
            quantized.sums.resize(input.rows() * block_count);
            int8_t* codes = quantized.codes.data();
            float* scales = quantized.scales.data();
            int32_t* sums = quantized.sums.data();
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
            for (int64_t token_index = 0; token_index < static_cast<int64_t>(input.rows()); ++token_index)
            {
                const auto token = static_cast<std::size_t>(token_index);
                int8_t* token_codes = codes + token * static_cast<std::size_t>(input.columns());
                float* token_scales = scales + token * static_cast<std::size_t>(block_count);
                int32_t* token_sums = sums + token * static_cast<std::size_t>(block_count);
                micro_ops.qnk_q8_quant(input.row(token), token_codes, token_scales, token_sums, input.columns());
            }
        }
        quantized.source = input.row(0);
        quantized.rows = input.rows();
        quantized.columns = input.columns();
    }
    catch (...)
    {
        quantized.source = nullptr;
        quantized.rows = 0;
        quantized.columns = 0;
    }
}

void qnk_quantize_input_kx4(const ActivationBuffer& input, QnkQ8Input& quantized) noexcept
{
    quantized.source = nullptr;
    quantized.rows = 0;
    quantized.columns = 0;
    quantized.k_x4.clear();
    quantized.k_x4_groups = 0;
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    if (micro_ops.qnk_repack_tile16x4 == nullptr || micro_ops.qnk_q8k_quantize == nullptr
        || input.dtype() != DType::Float32 || input.rows() == 0 || input.columns() == 0
        || input.columns() % qnk_block_elements != 0)
    {
        return;
    }
    try
    {
        const uint32_t block_count = input.columns() / qnk_block_elements;
        const size_t block_bytes = qnk_block_bytes(DType::Q8K);
        const size_t row_bytes = static_cast<size_t>(block_count) * block_bytes;
        const size_t groups = (input.rows() + 3) / 4;
        quantized.k_x4.resize(groups * block_count * qnk_q8k_x4_block_bytes);
        uint8_t* output = quantized.k_x4.data();
#if defined(_OPENMP)
        const int team_size = omp_in_parallel() != 0
                                  ? 1
                                  : static_cast<int>(std::min<size_t>(groups, static_cast<size_t>(cpu_linear_num_threads())));
#else
        const int team_size = 1;
#endif
        static thread_local std::vector<uint8_t> scratch;
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
        for (int64_t group_index = 0; group_index < static_cast<int64_t>(groups); ++group_index)
        {
            const auto group = static_cast<size_t>(group_index);
            scratch.resize(4 * row_bytes);
            const uint8_t* rows[4] = {};
            for (size_t token = 0; token < 4; ++token)
            {
                const size_t index = group * 4 + token;
                uint8_t* dst = scratch.data() + token * row_bytes;
                if (index < input.rows())
                    micro_ops.qnk_q8k_quantize(input.row(index), dst, input.columns());
                else
                    std::memset(dst, 0, row_bytes);
                rows[token] = dst;
            }
            qnk_repack_q8k_x4_pack(rows, block_count,
                                   output + group * block_count * qnk_q8k_x4_block_bytes);
        }
        quantized.source = input.row(0);
        quantized.rows = input.rows();
        quantized.columns = input.columns();
        quantized.k_x4_groups = groups;
    }
    catch (...)
    {
        quantized.source = nullptr;
        quantized.rows = 0;
        quantized.columns = 0;
        quantized.k_x4.clear();
        quantized.k_x4_groups = 0;
    }
}

} // namespace moe
} // namespace ncnn
