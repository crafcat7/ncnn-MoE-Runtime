#include "ops.h"

#include "int4.h"
#include "mxfp4.h"
#include "ops_internal.h"
#include "qnk.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ncnn {
namespace moe {

void forward_embedding_row(const TensorData& embedding, uint32_t row_index, float* destination)
{
    assert(embedding.shape.size() == 2);
    const uint32_t hidden_size = embedding.shape[1];
    if (row_index >= embedding.shape[0])
        throw std::runtime_error("embedding token ID is out of range");
    if (embedding.dtype == DType::Int4)
    {
        if (!int4_dequantize_row(embedding, row_index, destination))
            throw std::runtime_error("invalid INT4 embedding layout");
        return;
    }
    if (embedding.dtype == DType::MxFp4)
    {
        const uint64_t rows = embedding.shape[0];
        const uint64_t block_count = hidden_size / 32 + (hidden_size % 32 != 0);
        if (hidden_size == 0 || hidden_size % 32 != 0 || block_count == 0
            || rows > std::numeric_limits<uint64_t>::max() / block_count)
            throw std::runtime_error("invalid MXFP4 embedding shape");
        const uint64_t row_blocks = block_count;
        const uint64_t total_blocks = rows * row_blocks;
        if (total_blocks > std::numeric_limits<size_t>::max() / 16
            || embedding.mxfp4_blocks.size() != total_blocks * 16
            || embedding.mxfp4_scales.size() != total_blocks)
            throw std::runtime_error("invalid MXFP4 embedding layout");
        const bool remap = !embedding.input_column_indices.empty();
        if (remap && !check_input_columns(embedding))
            throw std::runtime_error("invalid MXFP4 embedding column mapping");
        const size_t row_offset = static_cast<size_t>(row_index) * static_cast<size_t>(row_blocks);
        std::array<float, 32> decoded;
        for (uint32_t block = 0; block < block_count; ++block)
        {
            const size_t block_index = row_offset + block;
            float* output = remap ? decoded.data() : destination + static_cast<size_t>(block) * 32;
            mxfp4_dequantize_block(embedding.mxfp4_blocks.data() + block_index * 16,
                                   embedding.mxfp4_scales[block_index], output);
            if (remap)
            {
                const uint32_t column = block * 32;
                for (uint32_t lane = 0; lane < 32; ++lane)
                {
                    const uint32_t mapped_column = embedding.input_column_indices[column + lane];
                    destination[mapped_column] = decoded[lane];
                }
            }
        }
        return;
    }
    if (is_qnk_dtype(embedding.dtype))
    {
        const bool remap = !embedding.input_column_indices.empty();
        const uint64_t row_bytes = qnk_storage_bytes(embedding.dtype, 1, hidden_size);
        if ((remap && embedding.input_column_indices.size() != hidden_size)
            || !qnk_shape_supported(embedding.dtype, embedding.shape[0], hidden_size)
            || embedding.qnk_values().size() != row_bytes * embedding.shape[0])
            throw std::runtime_error("invalid quantized embedding layout");
        const uint8_t* row = embedding.qnk_values().data() + static_cast<size_t>(row_index) * row_bytes;
        std::array<float, qnk_block_elements> decoded;
        const uint32_t block_size = qnk_block_size(embedding.dtype);
        const size_t block_bytes = qnk_block_bytes(embedding.dtype);
        for (uint32_t column = 0; column < hidden_size; column += block_size, row += block_bytes)
        {
            float* block = remap ? decoded.data() : destination + column;
            qnk_dequantize_block(embedding.dtype, row, block);
            if (remap)
            {
                for (uint32_t lane = 0; lane < block_size; ++lane)
                    destination[embedding.input_column_indices[column + lane]] = block[lane];
            }
        }
        return;
    }
    const size_t offset = static_cast<size_t>(row_index) * hidden_size;
    if (embedding.dtype == DType::Float32)
    {
        std::copy_n(embedding.float32_values().data() + offset, hidden_size, destination);
        return;
    }
    if (embedding.dtype == DType::BFloat16)
    {
        const uint16_t* src = embedding.bfloat16_values().data() + offset;
        for (uint32_t i = 0; i < hidden_size; ++i)
            destination[i] = bfloat16_to_float(src[i]);
        return;
    }
    if (embedding.dtype == DType::Int8)
    {
        const int8_t* src = embedding.int8_values().data() + offset;
        const float scale = embedding.quantization_scales[row_index];
        for (uint32_t i = 0; i < hidden_size; ++i)
            destination[i] = src[i] * scale;
        return;
    }
    if (embedding.dtype != DType::Float8E4M3)
        throw std::runtime_error("unsupported embedding dtype");
    const uint8_t* src = embedding.float8_values().data() + offset;
    const size_t blocks = hidden_size / 128 + (hidden_size % 128 != 0);
    const float* scales = embedding.quantization_scales.data() + (row_index / embedding.float8_scale_row_size) * blocks;
    for (uint32_t i = 0; i < hidden_size; ++i)
        destination[i] = float8_e4m3_to_float(src[i]) * scales[i / 128];
}

void forward_embedding(const TensorData& embedding, Span<const int32_t> input_ids, ActivationBuffer& output, float scale)
{
    assert(embedding.shape.size() == 2);
    output.reset(input_ids.size(), embedding.shape[1], false);
    const size_t rows = input_ids.size();
    const uint64_t row_count = embedding.shape[0];
    if (rows == 0)
        return;
    for (size_t token_index = 0; token_index < rows; ++token_index)
    {
        const int32_t token = input_ids[token_index];
        if (token < 0 || static_cast<uint64_t>(token) >= row_count)
            throw std::runtime_error("embedding token ID is out of range");
    }
    // Resolve the storage layout and dtype once outside the parallel region:
    // a malformed table must fail cleanly instead of terminating inside OpenMP.
    forward_embedding_row(embedding, static_cast<uint32_t>(input_ids[0]), output.row(0));
    if (scale != 1.0f)
        for (uint32_t column = 0; column < embedding.shape[1]; ++column)
            output.row(0)[column] *= scale;
    if (rows == 1)
        return;
    const uint32_t columns = embedding.shape[1];
    // Only the plain float/bf16 tables and the native QnK block decoders are
    // guaranteed not to raise from a row decode; the first row has already
    // validated the layout, so the remaining QnK rows only index valid blocks.
    // Other quantized tables keep the serial loop so a corrupt row reports a
    // normal error instead of terminating inside the parallel region.
    const bool parallel_safe = embedding.dtype == DType::Float32 || embedding.dtype == DType::BFloat16
                               || is_qnk_dtype(embedding.dtype);
    // A long prompt can still be too small to wake an OpenMP team.
    const uint64_t work = static_cast<uint64_t>(rows - 1) * columns;
    const int threads = parallel_safe ? static_cast<int>(std::min<size_t>(rows - 1, cpu_linear_team_size(work, embedding.dtype))) : 1;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
#endif
    for (int64_t token_index = 1; token_index < static_cast<int64_t>(rows); ++token_index)
    {
        float* row = output.row(static_cast<size_t>(token_index));
        forward_embedding_row(embedding, static_cast<uint32_t>(input_ids[static_cast<size_t>(token_index)]), row);
        if (scale != 1.0f)
            for (uint32_t column = 0; column < columns; ++column)
                row[column] *= scale;
    }
}

} // namespace moe
} // namespace ncnn
