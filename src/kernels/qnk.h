#ifndef NCNN_MOE_QNK_H
#define NCNN_MOE_QNK_H

#include "activationbuffer.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace ncnn {
namespace moe {

struct CompiledOperator;

// Qn_K uses 256-value blocks; Q8_K is the activation format for its dot products.
// This is also the maximum scratch size. Native row strides use qnk_block_size.
static const uint32_t qnk_block_elements = 256;

NCNN_MOE_NODISCARD inline bool qnk_uses_iq_grid(DType dtype) noexcept
{
    return dtype == DType::IQ2XXS || dtype == DType::IQ2XS || dtype == DType::IQ2S
           || dtype == DType::IQ3XXS || dtype == DType::IQ3S || dtype == DType::IQ1S
           || dtype == DType::IQ1M;
}

NCNN_MOE_NODISCARD uint32_t qnk_block_size(DType dtype) noexcept;
NCNN_MOE_NODISCARD size_t qnk_block_bytes(DType dtype) noexcept;
// Native decode slot shared by qnk_projection.comp, the Expert bank shaders and
// the host-offload shaders. One table keeps the three pipelines on the same
// weight-type ABI.
NCNN_MOE_NODISCARD uint32_t qnk_shader_type(DType dtype) noexcept;
// Raw block storage includes GGUF MXFP4. Qn_K packing excludes it.
NCNN_MOE_NODISCARD uint64_t block_storage_bytes(DType dtype, uint64_t rows, uint32_t columns) noexcept;
NCNN_MOE_NODISCARD uint64_t qnk_storage_bytes(DType dtype, size_t rows, uint32_t columns) noexcept;
NCNN_MOE_NODISCARD uint64_t qnk_packed_storage_bytes(DType dtype, size_t rows, uint32_t columns) noexcept;
NCNN_MOE_NODISCARD bool qnk_shape_supported(DType dtype, size_t rows, uint32_t columns) noexcept;

void qnk_dequantize_block(DType dtype, const uint8_t* block, float* output) noexcept;

NCNN_MOE_NODISCARD float qnk_dot_block(DType dtype,
                                       const uint8_t* block,
                                       const float* input) noexcept;

NCNN_MOE_NODISCARD bool forward_linear_qnk(std::initializer_list<const TensorData*> matrices,
                                           const ActivationBuffer& input,
                                           std::initializer_list<ActivationBuffer*> outputs,
                                           uint64_t flags,
                                           std::initializer_list<const CompiledOperator*> ops);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_QNK_H
