#ifndef NCNN_MOE_DENSEOPERATOR_H
#define NCNN_MOE_DENSEOPERATOR_H

#include "kernels/activationbuffer.h"
#include "ncnn/moe/platform.h"

#include <cstdint>
#include <vector>

namespace ncnn {
class VkMat;
class VkCompute;
class Option;
union vk_constant_type;
} // namespace ncnn

namespace ncnn {
namespace moe {

// Backend-neutral dense projection. CPU kernels use the host forward path;
// Vulkan callers use the default record path implemented by dense backends.
// Multi-projection fused paths (forward_chain / forward_parallel /
// forward_rms_norm_chain) stay backend-specific: callers keep the typed
// operator for those and use this interface only for single projections.
class DenseOperator
{
public:
    virtual ~DenseOperator()
    {
    }

    NCNN_MOE_NODISCARD virtual bool valid() const noexcept = 0;
    NCNN_MOE_NODISCARD virtual DType dtype() const noexcept = 0;
    NCNN_MOE_NODISCARD virtual bool forward(const ActivationBuffer& input,
                                            ActivationBuffer& output) const = 0;
    NCNN_MOE_NODISCARD virtual bool record(const ncnn::VkMat& input,
                                           ncnn::VkMat& output,
                                           ncnn::VkCompute& command,
                                           const ncnn::Option& opt,
                                           std::vector<ncnn::VkMat>& float8_workspace) const
    {
        (void)input;
        (void)output;
        (void)command;
        (void)opt;
        (void)float8_workspace;
        return false;
    }
    NCNN_MOE_NODISCARD virtual bool record_slice(const ncnn::VkMat& input,
                                                 ncnn::VkMat& output,
                                                 ncnn::VkCompute& command,
                                                 uint32_t output_column_offset,
                                                 uint32_t output_stride,
                                                 std::vector<ncnn::VkMat>& float8_workspace,
                                                 std::vector<ncnn::VkMat>& bindings,
                                                 std::vector<ncnn::vk_constant_type>& constants) const
    {
        (void)input;
        (void)output;
        (void)command;
        (void)output_column_offset;
        (void)output_stride;
        (void)float8_workspace;
        (void)bindings;
        (void)constants;
        return false;
    }
    NCNN_MOE_NODISCARD virtual uint32_t input_columns() const noexcept = 0;
    NCNN_MOE_NODISCARD virtual uint32_t output_columns() const noexcept = 0;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_DENSEOPERATOR_H
