#ifndef NCNN_MOE_OPS_INTERNAL_H
#define NCNN_MOE_OPS_INTERNAL_H

#include "activationbuffer.h"
#include "bfloat16.h"
#include "float8.h"
#include "qnk.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <cassert>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

struct Mxfp4Task;
struct Mxfp4Scratch;
struct CpuQnkSidecar;
struct Mxfp4Q8PackedMatrix;
struct AtomicPtr;
struct LayerCache;

// Causal depthwise convolution over cached [tap][channel] state, shared by the
// Gated DeltaNet and Mamba2 recurrent mixers. prepare_conv_taps materializes the
// immutable filter once per forward call; conv_rows then runs the token rows
// without restructuring it.
void prepare_conv_taps(const TensorData& weight,
                       uint32_t kernel_size,
                       uint32_t columns,
                       LayerCache& cache);
void conv_rows(uint32_t kernel_size,
               const float* bias,
               LayerCache& cache,
               float* values,
               size_t value_stride,
               size_t first,
               size_t row_count,
               uint32_t columns);

inline bool dense_host_storage_available(const TensorData& tensor) noexcept
{
    if (tensor.dtype == DType::Float32)
        return tensor.float32_values().size() == tensor.element_count();
    if (tensor.dtype == DType::BFloat16)
        return tensor.bfloat16_values().size() == tensor.element_count();
    if (tensor.dtype == DType::Float8E4M3)
        return tensor.float8_values().size() == tensor.element_count()
               && !tensor.quantization_scales.empty();
    if (is_qnk_dtype(tensor.dtype))
        return tensor.shape.size() == 2
               && qnk_storage_bytes(tensor.dtype, tensor.shape[0], tensor.shape[1]) != 0
               && tensor.qnk_values().size() == qnk_storage_bytes(tensor.dtype, tensor.shape[0], tensor.shape[1]);
    return true;
}

inline void require_dense_host_storage(const TensorData& tensor,
                                       const char* role)
{
    if (!dense_host_storage_available(tensor))
    {
        throw std::runtime_error(std::string("Vulkan ") + role
                                 + " execution failed after its host storage was released");
    }
}

inline float tensor_value(const TensorData& tensor, size_t index)
{
    if (tensor.dtype == DType::Float32)
        return tensor.float32_values()[index];
    if (tensor.dtype == DType::BFloat16)
        return bfloat16_to_float(tensor.bfloat16_values()[index]);
    if (tensor.dtype == DType::Float8E4M3)
        return float8_e4m3_to_float(tensor.float8_values()[index]);
    assert(false && "tensor_value only supports float32 and bfloat16");
    return 0.0f;
}

inline bool allow_openmp_parallel_region() noexcept
{
#if defined(_OPENMP)
    return omp_in_parallel() == 0;
#else
    return false;
#endif
}

bool float32_linear_gemm_tile_into(const TensorData& matrix,
                                   const ActivationBuffer& input,
                                   ActivationBuffer& output,
                                   int team_size);
bool bfloat16_linear_gemm_tile_into(const TensorData& matrix,
                                    const ActivationBuffer& input,
                                    ActivationBuffer& output,
                                    int team_size);

float exact_scaled_silu(float value, float sigmoid_scale) noexcept;
float expert_activation(float value,
                        ExpertActivation activation,
                        float limit,
                        uint64_t optimization_flags) noexcept;
void prepare_quantized_float8_input(ActivationBuffer& scratch,
                                    const ActivationBuffer& input,
                                    uint64_t optimization_flags);
bool cpu_float8_fused_projections_enabled(uint64_t optimization_flags) noexcept;
void float8_linear_group_into(const TensorData& matrix,
                              const ActivationBuffer& quantized_input,
                              ActivationBuffer& output,
                              uint32_t first_output_column,
                              uint32_t group_size,
                              uint32_t input_blocks,
                              uint32_t block_size,
                              uint64_t optimization_flags);
uint32_t float8_linear_row_group_size_for_shape(const TensorData& matrix,
                                                size_t token_count,
                                                uint64_t optimization_flags) noexcept;
void float8_linear_quantized_into(const TensorData& matrix,
                                  const ActivationBuffer& quantized_input,
                                  ActivationBuffer& output,
                                  uint64_t optimization_flags);

bool cpu_mxfp4_q8_enabled(uint64_t optimization_flags) noexcept;
const Mxfp4Q8PackedMatrix*
get_mxfp4_q8_packed_weights(const TensorData& matrix,
                            AtomicPtr* sidecar,
                            Mxfp4Q8PackedMatrix* fallback_storage,
                            uint32_t block_count,
                            size_t row_count);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_OPS_INTERNAL_H
