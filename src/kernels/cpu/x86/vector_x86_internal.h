#ifndef NCNN_MOE_KERNELS_CPU_X86_VECTOR_X86_INTERNAL_H
#define NCNN_MOE_KERNELS_CPU_X86_VECTOR_X86_INTERNAL_H

#include <cstddef>
#include <cstdint>

namespace ncnn {
namespace moe {

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)

float avx2_float_dot(const float* left, const float* right, uint32_t count) noexcept;
float avx512_float_dot(const float* left, const float* right, uint32_t count) noexcept;
size_t avx2_float_argmax(const float* values, size_t count) noexcept;
size_t avx512_float_argmax(const float* values, size_t count) noexcept;

void avx2_float_gemm_4x4(const float* weights,
                         size_t weight_stride,
                         const float* input,
                         size_t input_stride,
                         uint32_t input_columns,
                         uint32_t output_count,
                         uint32_t token_count,
                         float* output,
                         size_t output_stride) noexcept;
void avx512_float_gemm_4x4(const float* weights,
                           size_t weight_stride,
                           const float* input,
                           size_t input_stride,
                           uint32_t input_columns,
                           uint32_t output_count,
                           uint32_t token_count,
                           float* output,
                           size_t output_stride) noexcept;
void avx2_float_gemm_4x8(const float* weights,
                         size_t weight_stride,
                         const float* input,
                         size_t input_stride,
                         uint32_t input_columns,
                         uint32_t output_count,
                         uint32_t token_count,
                         float* output,
                         size_t output_stride) noexcept;
void avx512_float_gemm_4x8(const float* weights,
                           size_t weight_stride,
                           const float* input,
                           size_t input_stride,
                           uint32_t input_columns,
                           uint32_t output_count,
                           uint32_t token_count,
                           float* output,
                           size_t output_stride) noexcept;
void avx2_bfloat16_gemm_4x8(const uint16_t* weights,
                            size_t weight_stride,
                            const float* input,
                            size_t input_stride,
                            uint32_t input_columns,
                            uint32_t output_count,
                            uint32_t token_count,
                            float* output,
                            size_t output_stride) noexcept;
void avx512_bfloat16_gemm_4x8(const uint16_t* weights,
                              size_t weight_stride,
                              const float* input,
                              size_t input_stride,
                              uint32_t input_columns,
                              uint32_t output_count,
                              uint32_t token_count,
                              float* output,
                              size_t output_stride) noexcept;

void avx2_float_exp_inplace(float* values, uint32_t count) noexcept;
void avx512_float_exp_inplace(float* values, uint32_t count) noexcept;
float avx2_f32_scale_max(float* values, float scale, uint32_t count) noexcept;
float avx512_f32_scale_max(float* values, float scale, uint32_t count) noexcept;
float avx2_f32_softmax(float* values, uint32_t count, float maximum) noexcept;
float avx512_f32_softmax(float* values, uint32_t count, float maximum) noexcept;
void avx2_float_silu_inplace(float* values, uint32_t count) noexcept;
void avx512_float_silu_inplace(float* values, uint32_t count) noexcept;
void avx2_float_l2_scale_inplace(float* values, float epsilon, uint32_t count) noexcept;
void avx512_float_l2_scale_inplace(float* values, float epsilon, uint32_t count) noexcept;
void avx2_float_rms_scale_inplace(float* values, float epsilon, uint32_t count) noexcept;
void avx512_float_rms_scale_inplace(float* values, float epsilon, uint32_t count) noexcept;
void avx2_float_rms_norm(float* output, const float* input, const float* weight,
                         float epsilon, float weight_offset, uint32_t count) noexcept;
void avx512_float_rms_norm(float* output, const float* input, const float* weight,
                           float epsilon, float weight_offset, uint32_t count) noexcept;
void avx2_float_layer_norm(float* output, const float* input, const float* weight,
                           const float* bias, float epsilon, uint32_t count) noexcept;
void avx512_float_layer_norm(float* output, const float* input, const float* weight,
                             const float* bias, float epsilon, uint32_t count) noexcept;
void avx2_bfloat16_layer_norm(float* output, const float* input, const uint16_t* weight,
                              const uint16_t* bias, float epsilon, uint32_t count) noexcept;
void avx512_bfloat16_layer_norm(float* output, const float* input, const uint16_t* weight,
                                const uint16_t* bias, float epsilon, uint32_t count) noexcept;
void avx2_bfloat16_rms_norm(float* output, const float* input, const uint16_t* weight,
                            float epsilon, float weight_offset, uint32_t count) noexcept;
void avx512_bfloat16_rms_norm(float* output, const float* input, const uint16_t* weight,
                              float epsilon, float weight_offset, uint32_t count) noexcept;
void avx2_float_rope_inplace(float* values, const float* cosine, const float* sine,
                             uint32_t dimension) noexcept;
void avx512_float_rope_inplace(float* values, const float* cosine, const float* sine,
                               uint32_t dimension) noexcept;
float avx2_int8_float_dot(const int8_t* left, const float* right, uint32_t count) noexcept;
float avx512_int8_float_dot(const int8_t* left, const float* right, uint32_t count) noexcept;
void avx2_float_scale_inplace(float* values, float scale, uint32_t count) noexcept;
void avx512_float_scale_inplace(float* values, float scale, uint32_t count) noexcept;
void avx2_float_scaled_add(float* output, const float* input, float scale, uint32_t count) noexcept;
void avx512_float_scaled_add(float* output, const float* input, float scale, uint32_t count) noexcept;
void avx2_float_scale_add(float* output, float output_scale, const float* input, float input_scale, uint32_t count) noexcept;
void avx512_float_scale_add(float* output, float output_scale, const float* input, float input_scale, uint32_t count) noexcept;
void avx2_float_scale_inplace_and_scaled_add(float* values,
                                             float value_scale,
                                             float* output,
                                             float output_scale,
                                             uint32_t count) noexcept;
void avx2_float_scaled_add_and_accumulate(float* values,
                                          const float* input,
                                          float input_scale,
                                          float* output,
                                          float output_scale,
                                          uint32_t count) noexcept;
void avx512_float_scale_inplace_and_scaled_add(float* values,
                                               float value_scale,
                                               float* output,
                                               float output_scale,
                                               uint32_t count) noexcept;
void avx512_float_scaled_add_and_accumulate(float* values,
                                            const float* input,
                                            float input_scale,
                                            float* output,
                                            float output_scale,
                                            uint32_t count) noexcept;
void avx512_gdn_step(float* state,
                     const float* key,
                     const float* query,
                     const float* value,
                     uint32_t key_dim,
                     uint32_t value_dim,
                     float decay,
                     float beta,
                     float scale,
                     float* memory,
                     float* delta,
                     float* output) noexcept;
void avx512_gdn_conv4(float* state,
                      float* values,
                      size_t value_stride,
                      size_t first,
                      size_t row_count,
                      uint32_t begin,
                      uint32_t end,
                      uint32_t columns,
                      const float* taps) noexcept;
void avx512_pv_f32(float* output,
                   const float* values0,
                   size_t value_stride,
                   const float* weights0,
                   uint32_t count0,
                   const float* values1,
                   const float* weights1,
                   uint32_t count1,
                   uint32_t columns) noexcept;
void avx2_float_weighted_scale(float* output, const float* input, const float* weight, float scale, float weight_offset, uint32_t count) noexcept;
void avx512_float_weighted_scale(float* output, const float* input, const float* weight, float scale, float weight_offset, uint32_t count) noexcept;
void avx2_bfloat16_weighted_scale(float* output, const float* input, const uint16_t* weight, float scale, float weight_offset, uint32_t count) noexcept;
void avx512_bfloat16_weighted_scale(float* output, const float* input, const uint16_t* weight, float scale, float weight_offset, uint32_t count) noexcept;
void avx2_float_sigmoid_mul(float* output, const float* gate, const float* input, uint32_t count) noexcept;
void avx512_float_sigmoid_mul(float* output, const float* gate, const float* input, uint32_t count) noexcept;
void avx2_float_silu_mul(float* output, const float* gate, const float* up,
                         float sigmoid_scale, float up_offset, uint32_t count) noexcept;
void avx512_float_silu_mul(float* output, const float* gate, const float* up,
                           float sigmoid_scale, float up_offset, uint32_t count) noexcept;
void avx2_float_hc_pre_4(float* output, const float* input,
                         float scale0, float scale1, float scale2, float scale3,
                         uint32_t hidden_size) noexcept;
void avx512_float_hc_pre_4(float* output, const float* input,
                           float scale0, float scale1, float scale2, float scale3,
                           uint32_t hidden_size) noexcept;
void avx2_float_hc_post_4(float* output, const float* branch, const float* residual,
                          const float* post, const float* combine,
                          uint32_t hidden_size) noexcept;
void avx512_float_hc_post_4(float* output, const float* branch, const float* residual,
                            const float* post, const float* combine,
                            uint32_t hidden_size) noexcept;

#endif // x86

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_KERNELS_CPU_X86_VECTOR_X86_INTERNAL_H
