#ifndef NCNN_MOE_VECTOR_H
#define NCNN_MOE_VECTOR_H

#include "ncnn/moe/platform.h"
#include <cstddef>
#include <cstdint>

namespace ncnn {
namespace moe {

float float_dot(const float* left, const float* right, uint32_t count) noexcept;
size_t float_argmax(const float* values, size_t count) noexcept;
// Computes token_count input rows by output_count output rows, internally
// tiling into 4x4 or 4x8 register blocks for small-batch GEMM dispatch.
void float_gemm_4x4(const float* weights,
                    size_t weight_stride,
                    const float* input,
                    size_t input_stride,
                    uint32_t input_columns,
                    uint32_t output_count,
                    uint32_t token_count,
                    float* output,
                    size_t output_stride) noexcept;
void float_gemm_4x8(const float* weights,
                    size_t weight_stride,
                    const float* input,
                    size_t input_stride,
                    uint32_t input_columns,
                    uint32_t output_count,
                    uint32_t token_count,
                    float* output,
                    size_t output_stride) noexcept;
void bfloat16_gemm_4x8(const uint16_t* weights,
                       size_t weight_stride,
                       const float* input,
                       size_t input_stride,
                       uint32_t input_columns,
                       uint32_t output_count,
                       uint32_t token_count,
                       float* output,
                       size_t output_stride) noexcept;
// FP16 flash math: FP16 QK/PV products and accumulation; conversions saturate.
NCNN_MOE_NODISCARD float f16_to_f32(uint16_t value) noexcept;
NCNN_MOE_NODISCARD uint16_t float_to_f16(float value) noexcept;
void f32_to_f16(uint16_t* output, const float* input, size_t count) noexcept;
void bf16_to_f16(uint16_t* output, const uint16_t* input, size_t count) noexcept;
void f16_gemm_4x8(const uint16_t* weights,
                  size_t weight_stride,
                  const uint16_t* input,
                  size_t input_stride,
                  uint32_t input_columns,
                  uint32_t output_count,
                  uint32_t token_count,
                  float* output,
                  size_t output_stride) noexcept;
void f16_pv(float* output,
            const uint16_t* values,
            size_t value_stride,
            const uint16_t* weights,
            uint32_t count,
            uint32_t columns) noexcept;
// Two query rows share one FP16 V tile; output is row-major, 2 x columns.
void f16_pv4(float* output,
             const uint16_t* values,
             size_t value_stride,
             const float* weights0,
             const float* weights1,
             const float* weights2,
             const float* weights3,
             uint32_t count,
             uint32_t columns) noexcept;
// Scale in place and return the maximum; used by the flash mask.
float f32_scale_max(float* values, float scale, uint32_t count) noexcept;
void float_exp_inplace(float* values, uint32_t count) noexcept;
// Exp((scores - maximum)) in one pass and return the sum.
float f32_softmax(float* values, uint32_t count, float maximum) noexcept;
// Row-wise softmax over [rows, cols] row-major FP32 data, in place.
void softmax_inplace(float* v, uint32_t rows, uint32_t cols) noexcept;
NCNN_MOE_NODISCARD bool float_exp_simd_available() noexcept;
void float_silu_inplace(float* values, uint32_t count) noexcept;
float int8_float_dot(const int8_t* left, const float* right, uint32_t count) noexcept;
void float_l2_scale_inplace(float* values, float epsilon, uint32_t count) noexcept;
void float_rms_scale_inplace(float* values, float epsilon, uint32_t count) noexcept;
void float_rms_norm(float* output, const float* input, const float* weight,
                    float epsilon, float weight_offset, uint32_t count) noexcept;
void float_layer_norm(float* output, const float* input, const float* weight,
                      const float* bias, float epsilon, uint32_t count) noexcept;
void bfloat16_layer_norm(float* output, const float* input, const uint16_t* weight,
                         const uint16_t* bias, float epsilon, uint32_t count) noexcept;
void bfloat16_rms_norm(float* output, const float* input, const uint16_t* weight,
                       float epsilon, float weight_offset, uint32_t count) noexcept;
void float_rope_inplace(float* values, const float* cosine, const float* sine,
                        uint32_t dimension) noexcept;
void float_scale_inplace(float* values, float scale, uint32_t count) noexcept;
void float_scaled_add(float* output, const float* input, float scale, uint32_t count) noexcept;
void float_scale_add(float* output, float output_scale, const float* input, float input_scale, uint32_t count) noexcept;
void pv_f32(float* output,
            const float* values0,
            size_t value_stride,
            const float* weights0,
            uint32_t count0,
            const float* values1,
            const float* weights1,
            uint32_t count1,
            uint32_t columns) noexcept;
void float_weighted_scale(float* output, const float* input, const float* weight,
                          float scale, float weight_offset, uint32_t count) noexcept;
void bfloat16_weighted_scale(float* output, const float* input, const uint16_t* weight,
                             float scale, float weight_offset, uint32_t count) noexcept;
void float_sigmoid_mul(float* output, const float* gate, const float* input, uint32_t count) noexcept;
void float_silu_mul(float* output, const float* gate, const float* up,
                    float sigmoid_scale, float up_offset, uint32_t count) noexcept;
void float_hc_pre_4(float* output, const float* input,
                    float scale0, float scale1, float scale2, float scale3,
                    uint32_t hidden_size) noexcept;
void float_hc_post_4(float* output, const float* branch, const float* residual,
                     const float* post, const float* combine,
                     uint32_t hidden_size) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_VECTOR_H
