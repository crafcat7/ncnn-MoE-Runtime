#include "kernels/mxfp4.h"

#include "kernels/cpu/cpu_ops.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace ncnn {
namespace moe {

static bool gguf_mxfp4_overlap(const uint8_t* first,
                               size_t first_size,
                               const uint8_t* second,
                               size_t second_size) noexcept
{
    const uintptr_t first_address = reinterpret_cast<uintptr_t>(first);
    const uintptr_t second_address = reinterpret_cast<uintptr_t>(second);
    return first_address <= second_address ? second_address - first_address < first_size
                                           : first_address - second_address < second_size;
}

bool unpack_gguf_mxfp4_rows(Span<const uint8_t> source,
                            size_t blocks_per_row,
                            size_t block_row_stride,
                            size_t scale_row_stride,
                            Span<uint8_t> blocks,
                            Span<uint8_t> scales) noexcept
{
    if (source.empty() || source.size() % 17 != 0 || blocks_per_row == 0
        || source.size() / 17 % blocks_per_row != 0)
        return false;
    const size_t rows = source.size() / 17 / blocks_per_row;
    const size_t block_row_bytes = blocks_per_row * 16;
    if (block_row_stride < block_row_bytes || scale_row_stride < blocks_per_row
        || blocks.size() < block_row_bytes || scales.size() < blocks_per_row
        || rows - 1 > (blocks.size() - block_row_bytes) / block_row_stride
        || rows - 1 > (scales.size() - blocks_per_row) / scale_row_stride
        || gguf_mxfp4_overlap(source.data(), source.size(), blocks.data(), blocks.size())
        || gguf_mxfp4_overlap(source.data(), source.size(), scales.data(), scales.size())
        || gguf_mxfp4_overlap(blocks.data(), blocks.size(), scales.data(), scales.size()))
        return false;
    if (blocks_per_row == 1)
    {
        for (size_t row = 0; row < rows; ++row)
        {
            const uint8_t* input = source.data() + row * 17;
            const uint8_t* codes = input + 1;
            uint8_t* output = blocks.data() + row * block_row_stride;
            scales[row * scale_row_stride] = input[0];
            for (size_t pair = 0; pair < 8; ++pair)
            {
                const uint8_t first = codes[pair * 2];
                const uint8_t second = codes[pair * 2 + 1];
                output[pair] = static_cast<uint8_t>((first & 15u) | ((second & 15u) << 4));
                output[pair + 8] = static_cast<uint8_t>((first >> 4) | (second & 240u));
            }
        }
        return true;
    }
    cpu_micro_ops().unpack_gguf_mxfp4_rows(source.data(), blocks.data(), scales.data(), rows,
                                           blocks_per_row, block_row_stride, scale_row_stride);
    return true;
}

bool unpack_gguf_mxfp4(Span<const uint8_t> source,
                       Span<uint8_t> blocks,
                       Span<uint8_t> scales) noexcept
{
    if (source.empty() || source.size() % 17 != 0
        || scales.size() != source.size() / 17 || blocks.size() != scales.size() * 16)
        return false;
    return unpack_gguf_mxfp4_rows(source, scales.size(), blocks.size(), scales.size(), blocks, scales);
}

bool pack_gguf_mxfp4(Span<const uint8_t> blocks,
                     Span<const uint8_t> scales,
                     Span<uint8_t> destination) noexcept
{
    if (scales.empty() || scales.size() > std::numeric_limits<size_t>::max() / 17
        || blocks.size() != scales.size() * 16 || destination.size() != scales.size() * 17
        || gguf_mxfp4_overlap(blocks.data(), blocks.size(), scales.data(), scales.size())
        || gguf_mxfp4_overlap(blocks.data(), blocks.size(), destination.data(), destination.size())
        || gguf_mxfp4_overlap(scales.data(), scales.size(), destination.data(), destination.size()))
        return false;

    for (size_t block = 0; block < scales.size(); ++block)
    {
        const uint8_t* packed = blocks.data() + block * 16;
        uint8_t* encoded = destination.data() + block * 17;
        encoded[0] = scales[block];
        for (size_t pair = 0; pair < 8; ++pair)
        {
            encoded[1 + pair * 2] = static_cast<uint8_t>((packed[pair] & 15u)
                                                         | ((packed[pair + 8] & 15u) << 4));
            encoded[2 + pair * 2] = static_cast<uint8_t>((packed[pair] >> 4)
                                                         | (packed[pair + 8] & 240u));
        }
    }
    return true;
}

void mxfp4_dequantize_block(const uint8_t* packed, uint8_t scale, float* output) noexcept
{
    if (!packed || !output)
        return;
    const uint32_t scale_bits = scale < 2 ? (UINT32_C(0x00200000) << scale)
                                          : (static_cast<uint32_t>(scale - 1) << 23);
    float block_scale = 0.0f;
    std::memcpy(&block_scale, &scale_bits, sizeof(block_scale));
#if defined(__aarch64__) || defined(_M_ARM64)
    // Doubled E2M1 values have a zero low byte in binary16. Look up the high
    // bytes in pairs and widen before scaling to preserve the E8M0 range.
    static const uint8_t high[16] = {0, 0x3c, 0x40, 0x42, 0x44, 0x46, 0x48, 0x4a,
                                     0x80, 0xbc, 0xc0, 0xc2, 0xc4, 0xc6, 0xc8, 0xca};
    const uint8x16_t bytes = vld1q_u8(packed);
    const uint8x16x2_t codes = vzipq_u8(vandq_u8(bytes, vdupq_n_u8(15)), vshrq_n_u8(bytes, 4));
    for (uint32_t i = 0; i < 2; ++i)
    {
        const uint8x16_t v = vqtbl1q_u8(vld1q_u8(high), codes.val[i]);
        const float16x8_t lo = vreinterpretq_f16_u16(vshlq_n_u16(vmovl_u8(vget_low_u8(v)), 8));
        const float16x8_t hi = vreinterpretq_f16_u16(vshlq_n_u16(vmovl_u8(vget_high_u8(v)), 8));
        vst1q_f32(output + i * 16, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(lo)), block_scale));
        vst1q_f32(output + i * 16 + 4, vmulq_n_f32(vcvt_f32_f16(vget_high_f16(lo)), block_scale));
        vst1q_f32(output + i * 16 + 8, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(hi)), block_scale));
        vst1q_f32(output + i * 16 + 12, vmulq_n_f32(vcvt_f32_f16(vget_high_f16(hi)), block_scale));
    }
#else
    static const float doubled_e2m1[16] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
                                           -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};
    for (uint32_t index = 0; index < 16; ++index)
    {
        const uint8_t byte = packed[index];
        output[index * 2] = doubled_e2m1[byte & 0x0fu] * block_scale;
        output[index * 2 + 1] = doubled_e2m1[byte >> 4] * block_scale;
    }
#endif
}

void Mxfp4Q8Batch::reset(size_t row_count, uint32_t column_count)
{
    columns = column_count;
    const size_t block_count = (static_cast<size_t>(column_count) + 31) / 32;
    if (values.size() < row_count * column_count)
        values.resize(row_count * column_count);
    if (scales.size() < row_count * block_count)
        scales.resize(row_count * block_count);
}

void mxfp4_q8_quantize_batch(const float* source, size_t input_stride, size_t rows, uint32_t columns, Mxfp4Q8Batch& output) noexcept
{
    output.reset(rows, columns);
    const auto quantize = cpu_micro_ops().mxfp4_q8_quantize;
    const size_t blocks = (static_cast<size_t>(columns) + 31) / 32;
    for (size_t i = 0; i < rows; ++i)
        quantize(source + i * input_stride, output.row(i), output.scales.data() + i * blocks, columns);
}

float mxfp4_q8_dot(const uint8_t* packed,
                   const uint8_t* scales,
                   uint32_t block_count,
                   const int8_t* input,
                   const float* input_scales) noexcept
{
    return cpu_micro_ops().mxfp4_q8_dot(packed, scales, block_count, input, input_scales);
}

void mxfp4_q8_gemm_row(const uint8_t* packed,
                       const uint8_t* scales,
                       uint32_t block_count,
                       const int8_t* input,
                       size_t input_stride,
                       const float* input_scales,
                       size_t scale_stride,
                       size_t token_count,
                       float* output,
                       size_t output_stride) noexcept
{
    cpu_macro_ops().mxfp4_q8_gemm_row(packed, scales, block_count, input, input_stride, input_scales, scale_stride, token_count, output, output_stride);
}

void mxfp4_q8_matmul_rows2(const uint8_t* first_packed,
                           const uint8_t* first_scales,
                           const uint8_t* second_packed,
                           const uint8_t* second_scales,
                           uint32_t block_count,
                           const int8_t* input,
                           size_t input_stride,
                           const float* input_scales,
                           size_t scale_stride,
                           size_t token_count,
                           float* first_output,
                           size_t first_output_stride,
                           float* second_output,
                           size_t second_output_stride) noexcept
{
    cpu_macro_ops().mxfp4_q8_matmul_rows2(first_packed, first_scales, second_packed, second_scales, block_count,
                                          input, input_stride, input_scales, scale_stride, token_count,
                                          first_output, first_output_stride, second_output, second_output_stride);
}

void mxfp4_q8_matmul_row_pairs(const uint8_t* packed,
                               const uint8_t* scales,
                               uint32_t block_count,
                               uint32_t row_pair_count,
                               const int8_t* input,
                               size_t input_stride,
                               const float* input_scales,
                               size_t scale_stride,
                               size_t token_count,
                               float* first_output,
                               size_t first_pair_stride,
                               size_t first_token_stride,
                               float* second_output,
                               size_t second_pair_stride,
                               size_t second_token_stride) noexcept
{
    cpu_macro_ops().mxfp4_q8_matmul_row_pairs(packed, scales, block_count, row_pair_count,
                                              input, input_stride, input_scales, scale_stride, token_count,
                                              first_output, first_pair_stride, first_token_stride,
                                              second_output, second_pair_stride, second_token_stride);
}

static uint32_t mxfp4_q8_packed_tile_rows(size_t row_count) noexcept
{
    const MxFp4KernelKind kind = cpu_backend_caps().mxfp4_kind;
    if (row_count >= 8 && (kind == MxFp4KernelKind::X86Avx2 || kind == MxFp4KernelKind::X86Avx512))
        return 8;
    return 4;
}

uint64_t mxfp4_q8_packed_storage_bytes(size_t row_count,
                                       uint32_t block_count,
                                       uint32_t tile_rows) noexcept
{
    if (row_count == 0 || block_count == 0)
        return 0;
    if (tile_rows == 0)
        tile_rows = mxfp4_q8_packed_tile_rows(row_count);
    if ((tile_rows != 4 && tile_rows != 8)
        || row_count > std::numeric_limits<size_t>::max() - (tile_rows - 1))
    {
        return 0;
    }
    const uint64_t group_count = (row_count + tile_rows - 1) / tile_rows;
    const uint64_t bytes_per_block = static_cast<uint64_t>(tile_rows) * 17;
    if (group_count > std::numeric_limits<uint64_t>::max() / block_count
        || group_count * block_count > std::numeric_limits<uint64_t>::max() / bytes_per_block)
    {
        return 0;
    }
    return group_count * block_count * bytes_per_block;
}

bool mxfp4_q8_ready() noexcept
{
    return cpu_backend_caps().mxfp4_q8_ready;
}

static bool mxfp4_q8_pack_weights(const uint8_t* packed, const uint8_t* scales,
                                  uint32_t block_count, size_t row_count, Mxfp4Q8PackedMatrix& output) noexcept
{
    const uint32_t tile_rows = mxfp4_q8_packed_tile_rows(row_count);
    const uint64_t storage_bytes = mxfp4_q8_packed_storage_bytes(row_count, block_count, tile_rows);
    if (!packed || !scales || !storage_bytes || storage_bytes > output.storage.max_size())
        return false;

    const size_t group_count = (row_count + tile_rows - 1) / tile_rows;
    const size_t block_bytes = static_cast<size_t>(tile_rows) * 17;
    const size_t group_stride = static_cast<size_t>(block_count) * block_bytes;
    try
    {
        output.storage.assign(static_cast<size_t>(storage_bytes), 0);
    }
    catch (...)
    {
        return false;
    }
    output.rows = row_count;
    output.block_count = block_count;
    output.tile_rows = tile_rows;

    const uint32_t chunk_bytes = tile_rows;
    const uint32_t chunk_count = 16 / chunk_bytes;
    const size_t source_row_bytes = static_cast<size_t>(block_count) * 16;
    for (size_t group = 0; group < group_count; ++group)
    {
        for (uint32_t block = 0; block < block_count; ++block)
        {
            uint8_t* destination = output.storage.data() + group * group_stride + static_cast<size_t>(block) * block_bytes;
            for (uint32_t row = 0; row < tile_rows; ++row)
            {
                const size_t source_row = group * tile_rows + row;
                if (source_row >= row_count)
                    continue;
                destination[row] = scales[source_row * block_count + block];
                const uint8_t* source = packed + source_row * source_row_bytes + static_cast<size_t>(block) * 16;
                for (uint32_t chunk = 0; chunk < chunk_count; ++chunk)
                {
                    std::memcpy(destination + tile_rows + (static_cast<size_t>(chunk) * tile_rows + row) * chunk_bytes,
                                source + chunk * chunk_bytes, chunk_bytes);
                }
            }
        }
    }
    return true;
}

const Mxfp4Q8PackedMatrix* mxfp4_pack(const TensorData& matrix, const CompiledOperator* op)
{
    const CpuOperatorArtifacts* art = cpu_artifacts(op);
    if (!art || !art->allows_cpu_pack() || matrix.shape[0] < 4 || matrix.shape[1] % 32)
        return nullptr;

    const uint32_t rows = matrix.shape[0];
    const uint32_t blocks = matrix.shape[1] / 32;
    AtomicPtr& slot = art->mxfp4_q8_packed;
    const Mxfp4Q8PackedMatrix* pack = static_cast<const Mxfp4Q8PackedMatrix*>(slot.load());
    if (!pack)
    {
        static Mutex locks[64];
        const uint8_t* src = matrix.mxfp4_blocks.data();
        Mutex& lock = locks[(reinterpret_cast<uintptr_t>(src) >> 6) & 63u];
        lock.lock();
        pack = static_cast<const Mxfp4Q8PackedMatrix*>(slot.load());
        if (!pack)
        {
            std::unique_ptr<Mxfp4Q8PackedMatrix> next(new (std::nothrow) Mxfp4Q8PackedMatrix);
            if (next && mxfp4_q8_pack_weights(src, matrix.mxfp4_scales.data(), blocks, rows, *next))
            {
                pack = next.get();
                slot.store(next.release());
            }
        }
        lock.unlock();
    }
    return pack && pack->rows == rows && pack->block_count == blocks ? pack : nullptr;
}

void mxfp4_q8_packed_gemv(const Mxfp4Q8PackedMatrix& weights,
                          const int8_t* input,
                          const float* input_scales,
                          float* output) noexcept
{
    if (!input || !input_scales || !output || !weights.valid())
        return;
    cpu_macro_ops().mxfp4_q8_packed_gemm(weights.storage.data(),
                                         static_cast<uint32_t>(weights.rows),
                                         weights.block_count,
                                         weights.tile_rows,
                                         input,
                                         0,
                                         input_scales,
                                         0,
                                         1,
                                         output,
                                         weights.rows);
}

void mxfp4_q8_packed_gemm(const Mxfp4Q8PackedMatrix& weights,
                          const int8_t* input,
                          size_t input_stride,
                          const float* input_scales,
                          size_t scale_stride,
                          size_t token_count,
                          float* output,
                          size_t output_stride) noexcept
{
    if (!input || !input_scales || !output || !weights.valid())
        return;
    if (token_count == 1)
    {
        mxfp4_q8_packed_gemv(weights, input, input_scales, output);
        return;
    }
    cpu_macro_ops().mxfp4_q8_packed_gemm(weights.storage.data(),
                                         static_cast<uint32_t>(weights.rows),
                                         weights.block_count,
                                         weights.tile_rows,
                                         input,
                                         input_stride,
                                         input_scales,
                                         scale_stride,
                                         token_count,
                                         output,
                                         output_stride);
}

MxFp4KernelKind mxfp4_kernel_kind() noexcept
{
    return cpu_backend_caps().mxfp4_kind;
}

uint32_t mxfp4_decode_row_pair_group_size() noexcept
{
    return cpu_backend_caps().mxfp4_decode_pair_group;
}

float mxfp4_dot(const uint8_t* packed, const uint8_t* scales, uint32_t block_count, const float* input) noexcept
{
    return cpu_micro_ops().mxfp4_dot(packed, scales, block_count, input);
}

void mxfp4_gemm_row(const uint8_t* packed,
                    const uint8_t* scales,
                    uint32_t block_count,
                    const float* input,
                    size_t input_stride,
                    size_t token_count,
                    float* output,
                    size_t output_stride) noexcept
{
    cpu_macro_ops().mxfp4_gemm_row(packed, scales, block_count, input, input_stride, token_count, output, output_stride);
}

void mxfp4_matmul_rows2(const uint8_t* first_packed,
                        const uint8_t* first_scales,
                        const uint8_t* second_packed,
                        const uint8_t* second_scales,
                        uint32_t block_count,
                        const float* input,
                        size_t input_stride,
                        size_t token_count,
                        float* first_output,
                        size_t first_output_stride,
                        float* second_output,
                        size_t second_output_stride) noexcept
{
    cpu_macro_ops().mxfp4_matmul_rows2(first_packed, first_scales, second_packed, second_scales, block_count,
                                       input, input_stride, token_count, first_output, first_output_stride,
                                       second_output, second_output_stride);
}

void mxfp4_matmul_row_pairs(const uint8_t* packed,
                            const uint8_t* scales,
                            uint32_t block_count,
                            uint32_t row_pair_count,
                            const float* input,
                            size_t input_stride,
                            size_t token_count,
                            float* first_output,
                            size_t first_pair_stride,
                            size_t first_token_stride,
                            float* second_output,
                            size_t second_pair_stride,
                            size_t second_token_stride) noexcept
{
    cpu_macro_ops().mxfp4_matmul_row_pairs(packed, scales, block_count, row_pair_count, input, input_stride,
                                           token_count, first_output, first_pair_stride, first_token_stride,
                                           second_output, second_pair_stride, second_token_stride);
}

} // namespace moe
} // namespace ncnn
