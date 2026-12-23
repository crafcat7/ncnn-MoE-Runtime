#include "qnk.h"

#include "ncnn/moe/option.h"
#include "ncnn/moe/runtime.h"

#include "activationbuffer.h"
#include "bfloat16.h"
#include "kernels/cpu/cpu_macro_ops.h"
#include "kernels/cpu/cpu_ops.h"
#include "ops.h"
#include "ops_internal.h"
#include "vector.h"
#include "ncnn/moe/compat.h"
#include "ncnn/moe/platform.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

// One projection group owns the quantized input until all its workers finish.
struct Q8Input
{
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<int32_t> sums;
    std::vector<uint8_t> blocks;
    std::vector<uint8_t> pack4;
};

static bool qnk_has_q8k(DType dtype, bool arm) noexcept
{
    if (!arm && (dtype == DType::Q2K || dtype == DType::Q3K || dtype == DType::Q8K || dtype == DType::IQ4XS))
        return true;
    return dtype == DType::Q4K || dtype == DType::Q5K || dtype == DType::Q6K
           || dtype == DType::IQ2XXS || dtype == DType::IQ2XS || dtype == DType::IQ2S
           || dtype == DType::IQ3XXS || dtype == DType::IQ3S;
}

static bool qnk_has_q8(DType dtype) noexcept
{
    return dtype == DType::Q8_0 || dtype == DType::Q4_0 || dtype == DType::Q4_1
           || dtype == DType::Q5_0 || dtype == DType::Q5_1 || dtype == DType::IQ4NL
           || dtype == DType::NvFp4;
}

// A packed matrix interleaves blocks from eight consecutive output rows.
static inline const uint8_t* qnk_row(const uint8_t* raw, const uint8_t* pack, size_t row,
                                     size_t blocks, size_t bytes) noexcept
{
    if (pack)
        return pack + ((row / 8) * blocks * 8 + row % 8) * bytes;
    return raw + row * blocks * bytes;
}

// The caller shares one OpenMP team across independent projections.
static void qnk_q8k_gemm(const uint8_t* raw,
                         const uint8_t* packed,
                         DType dtype,
                         size_t rows,
                         uint32_t columns,
                         const uint8_t* q8_blocks,
                         size_t token_count,
                         float* output,
                         size_t output_stride) noexcept
{
    const uint32_t block_count = columns / qnk_block_elements;
    const size_t block_bytes = qnk_block_bytes(dtype);
    const size_t q8_bytes = qnk_block_bytes(DType::Q8K);
    const size_t q8_row_bytes = block_count * q8_bytes;
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    const size_t encoded_stride = packed ? 8 * block_bytes : block_bytes;
    // Q8_K weights have no unpacking cost to share across tokens.
    const bool use_multi = token_count > 1 && dtype != DType::Q8K
                           && micro_ops.qnk_q8k_row_multi != nullptr;
#pragma omp for schedule(static) nowait
    for (int64_t row_index = 0; row_index < static_cast<int64_t>(rows); ++row_index)
    {
        const size_t row = static_cast<size_t>(row_index);
        const uint8_t* first_block = qnk_row(raw, packed, row, block_count, block_bytes);
        if (use_multi)
        {
            for (size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const size_t batch = std::min<size_t>(4, token_count - first_token);
                const uint8_t* q8_rows[4] = {};
                for (size_t index = 0; index < batch; ++index)
                    q8_rows[index] = q8_blocks + (first_token + index) * q8_row_bytes;
                micro_ops.qnk_q8k_row_multi(dtype, first_block, encoded_stride, block_count,
                                            q8_rows, q8_bytes, batch,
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

static void qnk_q8_gemm(const uint8_t* raw,
                        const uint8_t* packed,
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
    const uint32_t block_size = qnk_block_size(dtype);
    const uint32_t block_count = columns / block_size;
    const size_t block_bytes = qnk_block_bytes(dtype);
    const size_t code_row_bytes = static_cast<size_t>(columns);
    const size_t scale_row_entries = static_cast<size_t>(columns / 32);
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    if (!packed && dtype == DType::Q8_0 && micro_ops.q8_0_gemm)
    {
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < static_cast<int64_t>(rows); i += 8)
        {
            const size_t row = static_cast<size_t>(i);
            micro_ops.q8_0_gemm(raw + row * block_count * block_bytes, std::min<size_t>(8, rows - row),
                                columns, codes, scales, token_count, output + row, output_stride);
        }
        return;
    }
    const size_t encoded_stride = packed ? 8 * block_bytes : block_bytes;
    const bool use_multi = token_count > 1 && micro_ops.qnk_q8_row_multi != nullptr;
#pragma omp for schedule(static) nowait
    for (int64_t row_index = 0; row_index < static_cast<int64_t>(rows); ++row_index)
    {
        const size_t row = static_cast<size_t>(row_index);
        const uint8_t* first_block = qnk_row(raw, packed, row, block_count, block_bytes);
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

static void qnk_gemm(const uint8_t* raw, const uint8_t* packed, DType dtype,
                     size_t rows, uint32_t cols, const float* input, size_t tokens,
                     float* output) noexcept
{
    const uint32_t size = qnk_block_size(dtype);
    const uint32_t blocks = cols / size;
    const size_t bytes = qnk_block_bytes(dtype);
    const size_t stride = packed ? 8 * bytes : bytes;
    if (tokens == 1)
    {
        const auto dot = size == 32 ? cpu_micro_ops().qnk_dot_row : nullptr;
        if (dot)
        {
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < static_cast<int64_t>(rows); ++i)
                output[i] = dot(dtype, qnk_row(raw, packed, i, blocks, bytes), stride, blocks, input);
            return;
        }
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < static_cast<int64_t>(rows); ++i)
        {
            const uint8_t* w = qnk_row(raw, packed, i, blocks, bytes);
            float sum = 0.0f;
            for (uint32_t b = 0; b < blocks; ++b)
                sum += qnk_dot_block(dtype, w + b * stride, input + b * size);
            output[i] = sum;
        }
        return;
    }

    // Decode each block once for all four-token groups in this tile.
    const size_t step = packed ? bytes : blocks * bytes;
    const uint8_t* weights = packed ? packed : raw;
    const auto gemm = cpu_micro_ops().float_gemm_4x8;
#pragma omp for schedule(static) nowait
    for (int64_t i = 0; i < static_cast<int64_t>(rows); i += 8)
    {
        const size_t row = static_cast<size_t>(i);
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(8, rows - row));
        const uint8_t* w = weights + row * blocks * bytes;
        alignas(16) float tile[8 * qnk_block_elements];
        for (uint32_t b = 0; b < blocks; ++b)
        {
            for (uint32_t r = 0; r < n; ++r)
                qnk_dequantize_block(dtype, w + b * stride + r * step, tile + r * size);
            const float* x = input + b * size;
            float* dst = output + row;
            if (!b)
            {
                for (size_t t = 0; t < tokens; t += 4)
                {
                    const uint32_t m = static_cast<uint32_t>(std::min<size_t>(4, tokens - t));
                    gemm(tile, size, x + t * cols, cols, size, n, m, dst + t * rows, rows);
                }
                continue;
            }
            for (size_t t = 0; t < tokens; t += 4)
            {
                const uint32_t m = static_cast<uint32_t>(std::min<size_t>(4, tokens - t));
                float tmp[4 * 8];
                gemm(tile, size, x + t * cols, cols, size, n, m, tmp, 8);
                for (uint32_t j = 0; j < m; ++j)
                {
                    float* y = dst + (t + j) * rows;
                    for (uint32_t r = 0; r < n; ++r)
                        y[r] += tmp[j * 8 + r];
                }
            }
        }
    }
}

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

// Convert NVFP4 blocks for the ARM Q8 dot product.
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

static bool qnk_pack_weights(const uint8_t* raw, DType dtype, size_t rows,
                             uint32_t columns, std::vector<uint8_t>& output)
{
    const uint64_t bytes = qnk_packed_storage_bytes(dtype, rows, columns);
    if (!bytes || bytes > output.max_size())
        return false;
    const uint32_t block_count = columns / qnk_block_size(dtype);
    const size_t tile_count = (rows + 7) / 8;
    const size_t block_bytes = qnk_block_bytes(dtype);
    output.resize(static_cast<size_t>(bytes));
    for (size_t tile = 0; tile < tile_count; ++tile)
    {
        for (uint32_t block = 0; block < block_count; ++block)
        {
            for (uint32_t lane = 0; lane < 8; ++lane)
            {
                const size_t row = tile * 8 + lane;
                uint8_t* destination = output.data()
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
    return true;
}

static bool qnk_repack_weights(const uint8_t* raw, DType dtype, size_t rows,
                               uint32_t columns, std::vector<uint8_t>& output)
{
    const uint32_t block_count = columns / qnk_block_elements;
    const uint32_t native_bytes = static_cast<uint32_t>(qnk_block_bytes(dtype));
    const uint32_t repack_bytes_per_block = repack_block_bytes(dtype);
    const size_t tile_count = rows / 16 + (rows % 16 != 0);
    const uint64_t tile_bytes = 2ull * block_count * repack_bytes_per_block;
    if (!tile_bytes || tile_count > output.max_size() / tile_bytes)
        return false;
    output.resize(static_cast<size_t>(tile_count * tile_bytes));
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

// Each immutable weight has at most one native and one ISA-specific layout.
struct QnKPack final : CpuPack
{
    std::vector<uint8_t> data;
    DType dtype;
    uint32_t rows;
    uint32_t cols;
};

static const uint8_t* qnk_pack(const TensorData& w, AtomicPtr& slot, bool native)
{
    const uint32_t rows = w.shape[0];
    const uint32_t cols = w.shape[1];
    const QnKPack* pack = static_cast<const QnKPack*>(static_cast<const CpuPack*>(slot.load()));
    if (!pack)
    {
        // Serialize first use only. Never replace a layout that other sessions read.
        static Mutex locks[64];
        const uint8_t* src = w.qnk_values().data();
        Mutex& lock = locks[(reinterpret_cast<uintptr_t>(src) >> 6) & 63u];
        lock.lock();
        pack = static_cast<const QnKPack*>(static_cast<const CpuPack*>(slot.load()));
        if (!pack)
        {
            try
            {
                std::unique_ptr<QnKPack> next(new QnKPack);
                next->dtype = w.dtype;
                next->rows = rows;
                next->cols = cols;
                bool ok;
                if (native)
                    ok = qnk_pack_weights(src, w.dtype, rows, cols, next->data);
                else if (w.dtype == DType::Q8_0)
                    ok = build_q8_pack(src, rows, cols, next->data);
                else if (w.dtype == DType::NvFp4)
                    ok = build_q8_compat(src, w.dtype, rows, cols, next->data);
                else
                    ok = qnk_repack_weights(src, w.dtype, rows, cols, next->data);
                if (ok)
                {
                    pack = next.get();
                    slot.store(static_cast<CpuPack*>(next.release()));
                }
            }
            catch (...)
            {
                lock.unlock();
                return nullptr;
            }
        }
        lock.unlock();
    }
    if (!pack || pack->dtype != w.dtype || pack->rows != rows || pack->cols != cols)
        return nullptr;
    return pack->data.data();
}

static const uint32_t kQ8Kx4Bytes = 1168;

static void pack_q8k_x4(const uint8_t* const rows[4],
                        uint32_t block_count,
                        uint8_t* output) noexcept
{
    const size_t bytes = qnk_block_bytes(DType::Q8K);
    for (uint32_t block = 0; block < block_count; ++block)
    {
        uint8_t* destination = output + static_cast<size_t>(block) * kQ8Kx4Bytes;
        for (size_t token = 0; token < 4; ++token)
        {
            const uint8_t* row = rows[token] + block * bytes;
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

static void qnk_q8k_repack_gemm(const uint8_t* repack,
                                DType dtype,
                                size_t rows,
                                uint32_t columns,
                                const uint8_t* input,
                                size_t token_count,
                                float* output,
                                size_t output_stride) noexcept
{
    const CpuMicroOps& micro_ops = cpu_micro_ops();
    const uint32_t block_count = columns / qnk_block_elements;
    const uint32_t block_bytes = repack_block_bytes(dtype);
    const size_t tile_stride = static_cast<size_t>(block_count) * block_bytes;
    const size_t group_stride = static_cast<size_t>(block_count) * kQ8Kx4Bytes;
    const size_t tile_count = (rows + kRepackRowsPerTile - 1) / kRepackRowsPerTile;
    const size_t groups = (token_count + 3) / 4;
#pragma omp for schedule(static) nowait
    for (int64_t tile_index = 0; tile_index < static_cast<int64_t>(tile_count); ++tile_index)
    {
        const size_t row0 = static_cast<size_t>(tile_index) * kRepackRowsPerTile;
        const uint32_t valid_rows = static_cast<uint32_t>(std::min<size_t>(kRepackRowsPerTile, rows - row0));
        const uint8_t* weights = repack + static_cast<size_t>(tile_index) * 2 * tile_stride;
        for (size_t group = 0; group < groups; ++group)
        {
            const uint32_t valid_tokens = static_cast<uint32_t>(std::min<size_t>(4, token_count - group * 4));
            micro_ops.qnk_repack_tile16x4(dtype, weights, block_bytes, tile_stride, block_count,
                                          input + group * group_stride,
                                          valid_tokens, valid_rows,
                                          output + group * 4 * output_stride + row0, output_stride);
        }
    }
}

static void quantize_q8(const ActivationBuffer& input, Q8Input& q8, bool k, bool pack4)
{
    const CpuMicroOps& ops = cpu_micro_ops();
    const size_t rows = input.rows();
    const uint32_t cols = input.columns();
    const uint32_t blocks = cols / (k ? qnk_block_elements : 32);
    const size_t groups = pack4 ? (rows + 3) / 4 : rows;
    int threads = 1;
#if defined(_OPENMP)
    if (groups > 1 && !omp_in_parallel())
        threads = static_cast<int>(std::min<size_t>(groups, cpu_linear_num_threads()));
#endif
    if (!k)
    {
        if (q8.codes.size() < rows * cols)
            q8.codes.resize(rows * cols);
        if (q8.scales.size() < rows * blocks)
            q8.scales.resize(rows * blocks);
        if (q8.sums.size() < rows * blocks)
            q8.sums.resize(rows * blocks);
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
        for (int64_t i = 0; i < static_cast<int64_t>(rows); ++i)
        {
            const size_t r = static_cast<size_t>(i);
            ops.qnk_q8_quant(input.row(r), q8.codes.data() + r * cols, q8.scales.data() + r * blocks,
                             q8.sums.data() + r * blocks, cols);
        }
        return;
    }

    const size_t stride = blocks * qnk_block_bytes(DType::Q8K);
    if (!pack4)
    {
        if (q8.blocks.size() < rows * stride)
            q8.blocks.resize(rows * stride);
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
        for (int64_t i = 0; i < static_cast<int64_t>(rows); ++i)
            ops.qnk_q8k_quantize(input.row(i), q8.blocks.data() + i * stride, cols);
        return;
    }

    // Each worker reuses four rows. Only the last group may need padding.
    if (q8.blocks.size() < threads * 4 * stride)
        q8.blocks.resize(threads * 4 * stride);
    if (q8.pack4.size() < groups * blocks * kQ8Kx4Bytes)
        q8.pack4.resize(groups * blocks * kQ8Kx4Bytes);
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int64_t i = 0; i < static_cast<int64_t>(groups); ++i)
    {
        uint8_t* tmp = q8.blocks.data();
#if defined(_OPENMP)
        tmp += omp_get_thread_num() * 4 * stride;
#endif
        const size_t first = static_cast<size_t>(i) * 4;
        const size_t count = std::min<size_t>(4, rows - first);
        for (size_t t = 0; t < count; ++t)
            ops.qnk_q8k_quantize(input.row(first + t), tmp + t * stride, cols);
        if (count < 4)
            std::memset(tmp + count * stride, 0, (4 - count) * stride);
        const uint8_t* src[4] = {tmp, tmp + stride, tmp + 2 * stride, tmp + 3 * stride};
        pack_q8k_x4(src, blocks, q8.pack4.data() + i * blocks * kQ8Kx4Bytes);
    }
}

bool forward_linear_qnk(std::initializer_list<const TensorData*> matrices,
                        const ActivationBuffer& input,
                        std::initializer_list<ActivationBuffer*> outputs,
                        uint64_t flags,
                        std::initializer_list<const CompiledOperator*> owners)
{
    const size_t count = matrices.size();
    const TensorData* const* weights = matrices.begin();
    ActivationBuffer* const* results = outputs.begin();
    if (!count || count > 4 || outputs.size() != count || (owners.size() && owners.size() != count))
        return false;

    const DType dtype = weights[0]->dtype;
    const uint32_t cols = input.columns();
    const size_t tokens = input.rows();
    const uint8_t* raw[4] = {};
    size_t rows = 0;
    for (size_t i = 0; i < count; ++i)
    {
        const TensorData& w = *weights[i];
        const Span<const uint8_t> data = w.qnk_values();
        if (w.dtype != dtype || w.shape.size() != 2 || w.shape[1] != cols
            || !qnk_shape_supported(dtype, w.shape[0], cols)
            || data.size() != qnk_storage_bytes(dtype, w.shape[0], cols))
            return false;
        raw[i] = data.data();
        rows += w.shape[0];
    }

    float* out[4] = {};
    size_t width[4] = {};
    for (size_t i = 0; i < count; ++i)
    {
        width[i] = weights[i]->shape[0];
        results[i]->reset(tokens, weights[i]->shape[0], false);
        if (tokens)
            out[i] = results[i]->row(0);
    }
    if (!tokens)
        return true;

    const CpuBackendCaps& caps = cpu_backend_caps();
    const CpuMicroOps& micro = cpu_micro_ops();
    const CpuMacroOps& ops = cpu_macro_ops();
    const bool int8 = has_flag(flags, OptimizationCpuInt8Activation);
    const bool arm = (caps.active_isa_flags & CpuIsaArmNeon) != 0;
    const bool k = int8 && micro.qnk_q8k_row && micro.qnk_q8k_quantize
                   && (!arm || tokens == 1) && qnk_has_q8k(dtype, arm);
    const bool q8 = int8 && caps.qnk_q8_supported && micro.qnk_q8_quant
                    && micro.qnk_q8_row && qnk_has_q8(dtype);
#if defined(__APPLE__)
    if (!q8 && !k && tokens >= 16)
    {
        const int team = cpu_linear_team_size(rows * cols * tokens, dtype);
        size_t i = 0;
        for (; i < count; ++i)
            if (!gemm_blas(*weights[i], input, *results[i], team, 0, weights[i]->shape[0]))
                break;
        if (i == count)
            return true;
    }
#endif
    const bool compat = q8 && arm && qnk_block_size(dtype) != 32;
    const bool i8mm = q8 && dtype == DType::Q8_0 && caps.qnk_i8mm_supported
                      && tokens % 4 == 0 && micro.qnk_q8_quant_pack4
                      && ops.qnk_prefill_q8_0_gemm4 && ops.qnk_prefill_q8_0_gemm8;
    const bool tiled = k && repack_block_bytes(dtype) != 0;
    const uint8_t* packs[4] = {};
    const auto acquire = [&](bool native) {
        if (!owners.size())
            return false;
        for (size_t i = 0; i < count; ++i)
        {
            const CpuOperatorArtifacts* art = cpu_artifacts(owners.begin()[i]);
            if (!art || !art->allows_cpu_pack() || (!native && i8mm && width[i] % 4))
                return false;
            packs[i] = qnk_pack(*weights[i], native ? art->qnk_native : art->qnk_int8, native);
            if (!packs[i])
                return false;
        }
        return true;
    };

    static thread_local Q8Input scratch;
    Q8Input& act = scratch;
    if (i8mm && acquire(false))
    {
        act.codes.resize(tokens * cols);
        act.scales.resize(tokens * (cols / 32));
        micro.qnk_q8_quant_pack4(input.row(0), tokens, cols, act.codes.data(), act.scales.data());
        const uint8_t* codes = reinterpret_cast<const uint8_t*>(act.codes.data());
        auto gemm = tokens % 8 == 0 ? ops.qnk_prefill_q8_0_gemm8 : ops.qnk_prefill_q8_0_gemm4;
        if (count > 1 && tokens % 16 == 0 && ops.qnk_prefill_q8_0_gemm16)
            gemm = ops.qnk_prefill_q8_0_gemm16;
        for (size_t i = 0; i < count; ++i)
            gemm(packs[i], width[i], cols, codes, act.scales.data(), tokens, out[i], width[i]);
        return true;
    }

    const bool pack4 = tiled && tokens >= 4 && micro.qnk_repack_tile16x4 && acquire(false);
    const bool use_k = k && (!tiled || pack4 || tokens == 1 || micro.qnk_q8k_row_multi);
    std::vector<uint8_t> tmp[4];
    if (compat)
    {
        if (!acquire(false))
        {
            for (size_t i = 0; i < count; ++i)
            {
                if (!build_q8_compat(raw[i], dtype, width[i], cols, tmp[i]))
                    return false;
                packs[i] = tmp[i].data();
            }
        }
        std::copy_n(packs, count, raw);
    }
    const DType type = compat ? DType::Q8_0 : dtype;
    if (q8 && tokens > 1 && ops.qnk_prefill_q8)
    {
        quantize_q8(input, act, false, false);
        for (size_t i = 0; i < count; ++i)
        {
            ops.qnk_prefill_q8(type, raw[i], width[i], cols, act.codes.data(), act.scales.data(),
                               act.sums.data(), tokens, out[i], width[i]);
        }
        return true;
    }

    if (!pack4 && (compat || !has_flag(flags, OptimizationCpuPackedWeights) || !acquire(true)))
        std::fill_n(packs, count, nullptr);
    if (use_k || q8)
        quantize_q8(input, act, use_k, pack4);

    const int threads = cpu_linear_team_size(rows * cols * static_cast<uint64_t>(tokens), dtype);
#pragma omp parallel num_threads(threads) if (threads > 1)
    {
        for (size_t i = 0; i < count; ++i)
        {
            if (pack4)
                qnk_q8k_repack_gemm(packs[i], dtype, width[i], cols, act.pack4.data(), tokens, out[i], width[i]);
            else if (use_k)
                qnk_q8k_gemm(raw[i], packs[i], dtype, width[i], cols, act.blocks.data(), tokens, out[i], width[i]);
            else if (q8)
                qnk_q8_gemm(raw[i], packs[i], type, width[i], cols, act.codes.data(), act.scales.data(),
                            act.sums.data(), tokens, out[i], width[i]);
            else
                qnk_gemm(raw[i], packs[i], dtype, width[i], cols, input.row(0), tokens, out[i]);
        }
    }
    return true;
}

} // namespace moe
} // namespace ncnn
