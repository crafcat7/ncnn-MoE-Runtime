#ifndef NCNN_MOE_VULKAN_QNK_LAYOUT_H
#define NCNN_MOE_VULKAN_QNK_LAYOUT_H

#include "kernels/qnk.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <limits>

namespace ncnn {
namespace moe {

// Dense and grouped projections share one shader and its pipeline cache.
extern const Span<const char> qnk_gemm;

// Each of the 16 K pairs has two padding words per operand.
inline uint32_t qnk_prefill_shared_bytes(uint32_t token_tile, uint32_t words) noexcept
{
    return ((64u + token_tile) * words + 4u) * 16u * sizeof(uint32_t);
}

inline int qnk_prefill_type(DType dtype)
{
    switch (dtype)
    {
    case DType::Q4K: return 0;
    case DType::Q5K: return 1;
    case DType::Q6K: return 2;
    case DType::IQ4XS: return 3;
    default: return -1;
    }
}

// Standalone projections expand these codes to Q8_0. Expert weights may
// retain their native layout, so dispatch must use the actual storage type.
inline DType qnk_storage_type(DType dtype) noexcept
{
    return dtype == DType::Q4_0 || dtype == DType::Q5_0 || dtype == DType::IQ4NL
               ? DType::Q8_0
               : dtype;
}

// Unpack codes once without rounding weights or retaining a second GPU copy.
inline bool qnk_unpack_q8(const TensorData& matrix, TensorData& prepared)
{
    const DType dtype = qnk_storage_type(matrix.dtype);
    if (dtype == matrix.dtype || matrix.shape.size() != 2
        || !matrix.quantization_scales.empty() || matrix.quantization_group_size != 0
        || !matrix.quantization_zero_points.empty() || !matrix.quantization_group_indices.empty())
    {
        return false;
    }

    const auto raw = matrix.qnk_values();
    const uint64_t packed_size = qnk_storage_bytes(dtype, matrix.shape[0], matrix.shape[1]);
    if (packed_size == 0 || packed_size > static_cast<uint64_t>(std::numeric_limits<int>::max())
        || raw.size() != qnk_storage_bytes(matrix.dtype, matrix.shape[0], matrix.shape[1]))
    {
        return false;
    }

    prepared.dtype = dtype;
    prepared.shape = matrix.shape;
    prepared.input_column_indices = matrix.input_column_indices;
    prepared.quantized_data.resize(static_cast<size_t>(packed_size));

    const size_t block_bytes = qnk_block_bytes(matrix.dtype);
    std::array<uint8_t, 22> unit_block{}; // Q5_0 is the largest source block.
    std::array<float, qnk_block_elements> codes;
    for (size_t source = 0, destination = 0; source < raw.size(); source += block_bytes, destination += 34)
    {
        std::copy_n(raw.data() + source, block_bytes, unit_block.data());
        unit_block[0] = 0;
        unit_block[1] = 0x3c; // FP16 1.0 preserves the integer codes.
        qnk_dequantize_block(matrix.dtype, unit_block.data(), codes.data());
        uint8_t* output = prepared.quantized_data.data() + destination;
        std::copy_n(raw.data() + source, 2, output);
        for (size_t index = 0; index < 32; ++index)
            output[2 + index] = static_cast<uint8_t>(static_cast<int8_t>(codes[index]));
    }
    return true;
}

// The decoder scatters one eight-column lane at a time. Other valid
// permutations use the scalar projection, which gathers each column.
inline uint32_t qnk_decode_type(const TensorData& weight) noexcept
{
    const DType type = weight.dtype;
    if (type != DType::Q4K && type != DType::Q5K && type != DType::Q6K && type != DType::Q8_0)
        return 0;

    const std::vector<uint32_t>& map = weight.input_column_indices;
    if (map.size() % 8)
        return 0;
    for (size_t i = 0; i < map.size(); i += 8)
    {
        if (map[i] % 8)
            return 0;
        for (size_t j = 1; j < 8; ++j)
        {
            if (map[i + j] != map[i] + j)
                return 0;
        }
    }
    return qnk_shader_type(type);
}

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_VULKAN_QNK_LAYOUT_H
