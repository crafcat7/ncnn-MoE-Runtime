#ifndef NCNN_MOE_FLOAT8_H
#define NCNN_MOE_FLOAT8_H

#include "ncnn/moe/platform.h"
#include <cstddef>
#include <cstdint>

namespace ncnn {
namespace moe {

NCNN_MOE_NODISCARD float float8_e4m3_to_float(uint8_t value) noexcept;
NCNN_MOE_NODISCARD uint8_t float_to_float8_e4m3(float value) noexcept;
NCNN_MOE_NODISCARD float float8_e4m3_block_dot(const uint8_t* weights, const float* scales, const float* input, uint32_t count, uint32_t block_size) noexcept;
void float8_e4m3_block_dot_rows4(const uint8_t* weights, uint32_t weight_row_stride, const float* scales, const float* input, uint32_t count, uint32_t block_size,
                                 uint32_t row_count, float* output) noexcept;
NCNN_MOE_NODISCARD float float8_e4m3_quantized_input_dot(const uint8_t* weights, const float* scales, const float* input, uint32_t count,
                                                         uint32_t block_size, uint64_t optimization_flags) noexcept;
void float8_e4m3_quantized_input_dot_rows(const uint8_t* weights, uint32_t weight_row_stride, const float* scales, const float* input, uint32_t count,
                                          uint32_t block_size, uint32_t row_count, float* output, uint64_t optimization_flags) noexcept;
void float8_e4m3_quantized_input_dot_rows_batch(const uint8_t* weights,
                                                uint32_t weight_row_stride,
                                                const float* scales,
                                                const float* input,
                                                size_t input_stride,
                                                uint32_t count,
                                                uint32_t block_size,
                                                uint32_t row_count,
                                                size_t output_stride,
                                                size_t token_count,
                                                float* output,
                                                uint64_t optimization_flags) noexcept;
NCNN_MOE_NODISCARD const char* float8_kernel_name() noexcept;
NCNN_MOE_NODISCARD const char* float8_linear_kernel_name(uint64_t optimization_flags) noexcept;
NCNN_MOE_NODISCARD uint32_t float8_linear_row_group_size(uint64_t optimization_flags) noexcept;
void quantize_float8_e4m3_inplace(float* values, uint32_t count, uint32_t block_size, bool power_of_two_scale, uint64_t optimization_flags) noexcept;
void quantize_float8_e4m3(const float* source, float* values, uint32_t count,
                          uint32_t block_size, bool power_of_two_scale, uint64_t optimization_flags) noexcept;
void quantize_float4_e2m1_inplace(float* values, uint32_t count, uint32_t block_size) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_FLOAT8_H
