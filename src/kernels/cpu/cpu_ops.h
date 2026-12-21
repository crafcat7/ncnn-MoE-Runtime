#ifndef NCNN_MOE_KERNELS_CPU_OPS_H
#define NCNN_MOE_KERNELS_CPU_OPS_H

// Macro operators live in cpu_macro_ops.h and cpu/ncnn/ncnn_macro.h.
#include "kernels/bfloat16.h"
#include "kernels/cpu/cpu_macro_ops.h"
#include "kernels/cpu/cpu_caps.h"
#include "ncnn/moe/types.h"

#include <cstddef>
#include <cstdint>

namespace ncnn {
namespace moe {

struct CpuMicroOps
{
    float (*float_dot)(const float* left, const float* right, uint32_t count) noexcept = nullptr;
    size_t (*float_argmax)(const float* values, size_t count) noexcept = nullptr;

    void (*float_gemm_4x4)(const float* weights,
                           size_t weight_stride,
                           const float* input,
                           size_t input_stride,
                           uint32_t input_columns,
                           uint32_t output_count,
                           uint32_t token_count,
                           float* output,
                           size_t output_stride) noexcept = nullptr;
    void (*float_gemm_4x8)(const float* weights,
                           size_t weight_stride,
                           const float* input,
                           size_t input_stride,
                           uint32_t input_columns,
                           uint32_t output_count,
                           uint32_t token_count,
                           float* output,
                           size_t output_stride) noexcept = nullptr;
    void (*bfloat16_gemm_4x8)(const uint16_t* weights,
                              size_t weight_stride,
                              const float* input,
                              size_t input_stride,
                              uint32_t input_columns,
                              uint32_t output_count,
                              uint32_t token_count,
                              float* output,
                              size_t output_stride) noexcept = nullptr;

    void (*f32_to_f16)(uint16_t* output, const float* input, size_t count) noexcept = nullptr;
    void (*bf16_to_f16)(uint16_t* output, const uint16_t* input, size_t count) noexcept = nullptr;
    void (*f16_gemm_4x8)(const uint16_t* weights,
                         size_t weight_stride,
                         const uint16_t* input,
                         size_t input_stride,
                         uint32_t input_columns,
                         uint32_t output_count,
                         uint32_t token_count,
                         float* output,
                         size_t output_stride) noexcept = nullptr;
    void (*f16_pv)(float* output,
                   const uint16_t* values,
                   size_t value_stride,
                   const uint16_t* weights,
                   uint32_t count,
                   uint32_t columns) noexcept = nullptr;
    void (*f16_pv4)(float* output,
                    const uint16_t* values,
                    size_t value_stride,
                    const float* weights0,
                    const float* weights1,
                    const float* weights2,
                    const float* weights3,
                    uint32_t count,
                    uint32_t columns) noexcept = nullptr;

    float (*f32_scale_max)(float* values, float scale, uint32_t count) noexcept = nullptr;
    float (*f32_softmax)(float* values, uint32_t count, float maximum) noexcept = nullptr;
    void (*float_exp_inplace)(float* values, uint32_t count) noexcept = nullptr;
    void (*float_silu_inplace)(float* values, uint32_t count) noexcept = nullptr;

    float (*int8_float_dot)(const int8_t* left, const float* right, uint32_t count) noexcept = nullptr;
    void (*float_l2_scale_inplace)(float* values, float epsilon, uint32_t count) noexcept = nullptr;
    void (*float_rms_scale_inplace)(float* values, float epsilon, uint32_t count) noexcept = nullptr;
    void (*float_rms_norm)(float* output,
                           const float* input,
                           const float* weight,
                           float epsilon,
                           float weight_offset,
                           uint32_t count) noexcept = nullptr;
    void (*float_layer_norm)(float* output,
                             const float* input,
                             const float* weight,
                             const float* bias,
                             float epsilon,
                             uint32_t count) noexcept = nullptr;
    void (*bfloat16_layer_norm)(float* output,
                                const float* input,
                                const uint16_t* weight,
                                const uint16_t* bias,
                                float epsilon,
                                uint32_t count) noexcept = nullptr;
    void (*bfloat16_rms_norm)(float* output,
                              const float* input,
                              const uint16_t* weight,
                              float epsilon,
                              float weight_offset,
                              uint32_t count) noexcept = nullptr;

    void (*float_rope_inplace)(float* values,
                               const float* cosine,
                               const float* sine,
                               uint32_t dimension) noexcept = nullptr;
    void (*float_scale_inplace)(float* values, float scale, uint32_t count) noexcept = nullptr;
    void (*float_scaled_add)(float* output, const float* input, float scale, uint32_t count) noexcept = nullptr;
    void (*float_scale_add)(float* output,
                            float output_scale,
                            const float* input,
                            float input_scale,
                            uint32_t count) noexcept = nullptr;
    void (*scale_add)(float* values,
                      float value_scale,
                      float* output,
                      float output_scale,
                      uint32_t count) noexcept = nullptr;
    void (*scaled_acc)(float* values,
                       const float* input,
                       float input_scale,
                       float* output,
                       float output_scale,
                       uint32_t count) noexcept = nullptr;

    void (*gdn_step)(float* state,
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
                     float* output) noexcept = nullptr;
    void (*gdn_conv4)(float* state,
                      float* values,
                      size_t value_stride,
                      size_t first,
                      size_t row_count,
                      uint32_t begin,
                      uint32_t end,
                      uint32_t columns,
                      const float* taps) noexcept = nullptr;
    void (*pv_f32)(float* output,
                   const float* values0,
                   size_t value_stride,
                   const float* weights0,
                   uint32_t count0,
                   const float* values1,
                   const float* weights1,
                   uint32_t count1,
                   uint32_t columns) noexcept = nullptr;

    void (*float_weighted_scale)(float* output,
                                 const float* input,
                                 const float* weight,
                                 float scale,
                                 float weight_offset,
                                 uint32_t count) noexcept = nullptr;
    void (*bfloat16_weighted_scale)(float* output,
                                    const float* input,
                                    const uint16_t* weight,
                                    float scale,
                                    float weight_offset,
                                    uint32_t count) noexcept = nullptr;
    void (*float_sigmoid_mul)(float* output,
                              const float* gate,
                              const float* input,
                              uint32_t count) noexcept = nullptr;
    void (*float_silu_mul)(float* output,
                           const float* gate,
                           const float* up,
                           float sigmoid_scale,
                           float up_offset,
                           uint32_t count) noexcept = nullptr;
    void (*float_hc_pre_4)(float* output,
                           const float* input,
                           float scale0,
                           float scale1,
                           float scale2,
                           float scale3,
                           uint32_t hidden_size) noexcept = nullptr;
    void (*float_hc_post_4)(float* output,
                            const float* branch,
                            const float* residual,
                            const float* post,
                            const float* combine,
                            uint32_t hidden_size) noexcept = nullptr;

    // BFloat16 kernels
    float (*bfloat16_dot)(const uint16_t* weights, const float* input, uint32_t count) noexcept = nullptr;
    void (*float_to_bfloat16_array)(uint16_t* output, const float* input, uint32_t count) noexcept = nullptr;
    Bf16Status (*f32_to_bf16_checked)(uint16_t* dst,
                                      const float* src,
                                      size_t n) noexcept = nullptr;
    float (*bfloat16_pair_dot)(const uint16_t* left, const uint16_t* right, uint32_t count) noexcept = nullptr;
    void (*bfloat16_scaled_add)(float* output, const uint16_t* input, float scale, uint32_t count) noexcept = nullptr;
    void (*pv_bf16)(float* output,
                    const uint16_t* values0,
                    size_t value_stride,
                    const float* weights0,
                    uint32_t count0,
                    const uint16_t* values1,
                    const float* weights1,
                    uint32_t count1,
                    uint32_t columns) noexcept = nullptr;

    // Float8 kernels
    float (*float8_e4m3_block_dot)(const uint8_t* weights,
                                   const float* scales,
                                   const float* input,
                                   uint32_t count,
                                   uint32_t block_size) noexcept = nullptr;
    void (*float8_e4m3_block_dot_rows4)(const uint8_t* weights,
                                        uint32_t weight_row_stride,
                                        const float* scales,
                                        const float* input,
                                        uint32_t count,
                                        uint32_t block_size,
                                        uint32_t row_count,
                                        float* output) noexcept = nullptr;
    float (*bfloat16_float8_e4m3_block_dot)(const uint8_t* weights,
                                            const float* scales,
                                            const float* input,
                                            uint32_t count,
                                            uint32_t block_size) noexcept = nullptr;
    void (*bfloat16_float8_e4m3_block_dot_rows)(const uint8_t* weights,
                                                uint32_t weight_row_stride,
                                                const float* scales,
                                                const float* input,
                                                uint32_t count,
                                                uint32_t block_size,
                                                uint32_t row_count,
                                                float* output) noexcept = nullptr;
    void (*quantize_float8_e4m3)(const float* source,
                                 float* values,
                                 uint32_t count,
                                 uint32_t block_size,
                                 bool power_of_two_scale) noexcept = nullptr;

    // MXFP4 kernels
    void (*unpack_gguf_mxfp4_rows)(const uint8_t* source,
                                   uint8_t* blocks,
                                   uint8_t* scales,
                                   size_t rows,
                                   size_t blocks_per_row,
                                   size_t block_row_stride,
                                   size_t scale_row_stride) noexcept = nullptr;
    float (*mxfp4_dot)(const uint8_t* packed,
                       const uint8_t* scales,
                       uint32_t block_count,
                       const float* input) noexcept = nullptr;
    float (*mxfp4_q8_dot)(const uint8_t* packed,
                          const uint8_t* scales,
                          uint32_t block_count,
                          const int8_t* input,
                          const float* input_scales) noexcept = nullptr;
    void (*mxfp4_q8_quantize)(const float* source,
                              int8_t* values,
                              float* scales,
                              uint32_t columns) noexcept = nullptr;

    // QnK kernels
    void (*qnk_dequantize_block_32)(DType dtype, const uint8_t* block, float* output) noexcept = nullptr;
    // Native 256-value blocks (Q2_K..Q8_K) decoded with SIMD. Returns false
    // when the dtype is not handled so the caller can use the scalar decoder.
    bool (*qnk_dequantize_block_256)(DType dtype, const uint8_t* block, float* output) noexcept = nullptr;
    float (*qnk_dot_block)(DType dtype, const uint8_t* block, const float* input) noexcept = nullptr;
    float (*qnk_dot_row)(DType dtype,
                         const uint8_t* weights,
                         size_t block_stride,
                         uint32_t block_count,
                         const float* input) noexcept = nullptr;
    void (*qnk_q8k_quantize)(const float* source, uint8_t* output, uint32_t columns) noexcept = nullptr;
    void (*qnk_q8_quant)(const float* source,
                         int8_t* values,
                         float* scales,
                         int32_t* sums,
                         uint32_t columns) noexcept = nullptr;
    void (*q8_0_gemm)(const uint8_t* weights, size_t rows, uint32_t cols,
                      const int8_t* codes, const float* scales, size_t tokens,
                      float* output, size_t stride) noexcept = nullptr;
    float (*qnk_q8_row)(DType dtype,
                        const uint8_t* weights,
                        size_t block_stride,
                        uint32_t block_count,
                        const int8_t* input,
                        const float* input_scales,
                        const int32_t* input_sums) noexcept = nullptr;
    // Token-batched Q8_0 activation dot for the native 32-value formats and
    // NVFP4: one weight block unpack feeds up to four activation rows.
    // `input_scales`/`input_sums` are [token_count][block_count] row-major.
    void (*qnk_q8_row_multi)(DType dtype,
                             const uint8_t* weights,
                             size_t block_stride,
                             uint32_t block_count,
                             const int8_t* const* input_rows,
                             const float* input_scales,
                             const int32_t* input_sums,
                             size_t token_count,
                             float* output,
                             size_t output_stride) noexcept = nullptr;
    // Q8_K activation dot for native 256-value K-quant weights. `q8_blocks`
    // points at one row of encoded block_q8_K blocks (d + int8 qs + int16
    // bsums, 292 bytes per 256 values). Returns 0 when the dtype is not
    // handled so the caller can fall back to the float activation path.
    float (*qnk_q8k_row)(DType dtype,
                         const uint8_t* weights,
                         size_t block_stride,
                         uint32_t block_count,
                         const uint8_t* q8_blocks) noexcept = nullptr;
    // Token-batched variant: one weight block unpack feeds up to four Q8_K
    // activation rows, writing token_count results at output_stride apart.
    // q8_rows[token] points at the first block of that token's activation row;
    // q8_block_stride is the distance between two consecutive 292-byte blocks
    // (NOT the distance between token rows). Null on targets without a batched
    // kernel; the caller then uses qnk_q8k_row per token.
    void (*qnk_q8k_row_multi)(DType dtype,
                              const uint8_t* weights,
                              size_t block_stride,
                              uint32_t block_count,
                              const uint8_t* const* q8_rows,
                              size_t q8_block_stride,
                              size_t token_count,
                              float* output,
                              size_t output_stride) noexcept = nullptr;
    void (*qnk_q8_quant_pack4)(const float* source,
                               size_t tokens,
                               uint32_t columns,
                               int8_t* pack,
                               float* scales) noexcept = nullptr;
    // x8-repacked K-quant prefill tile: 16 output rows (two 8-row interleaved
    // blocks) against up to four Q8_Kx4 activation rows. `weights` points at
    // the first 8-row block, the second block is `tile_stride` bytes away and
    // consecutive K blocks are `block_stride` apart. The final 16-row tile may
    // hold fewer rows (valid_rows) and the final token group fewer rows
    // (valid_tokens); the kernel masks those stores. Null on targets without
    // an AVX2 (or better) repacked kernel.
    void (*qnk_repack_tile16x4)(DType dtype,
                                const uint8_t* weights,
                                size_t block_stride,
                                size_t tile_stride,
                                uint32_t block_count,
                                const uint8_t* q8k_x4,
                                uint32_t valid_tokens,
                                uint32_t valid_rows,
                                float* output,
                                size_t output_stride) noexcept = nullptr;
};

NCNN_MOE_NODISCARD const CpuMicroOps& cpu_micro_ops() noexcept;

void register_scalar_micro_ops(CpuMicroOps& ops, CpuBackendCaps& caps) noexcept;
void register_x86_micro_ops(CpuMicroOps& ops, CpuBackendCaps& caps, uint64_t enabled_isa) noexcept;
void register_arm_micro_ops(CpuMicroOps& ops, CpuBackendCaps& caps, uint64_t enabled_isa) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_KERNELS_CPU_OPS_H
