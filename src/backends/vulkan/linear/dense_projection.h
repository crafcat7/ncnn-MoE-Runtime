#ifndef NCNN_MOE_LINEAR_DENSE_PROJECTION_H
#define NCNN_MOE_LINEAR_DENSE_PROJECTION_H

#include "backends/vulkan/linear/bf16.h"
#include "backends/vulkan/linear/core.h"
#include "backends/vulkan/linear/float8.h"
#include "backends/vulkan/linear/qnk.h"
#include "graph/denseoperator.h"
#include "ncnn/moe/platform.h"

#include <cstdint>
#include <memory>
#include <vector>

#if NCNN_MOE_WITH_VULKAN
#include <command.h>
#include <mat.h>
#include <option.h>
#endif

namespace ncnn {
namespace moe {

struct CompiledOperator;
class CompiledOperatorTable;

#if NCNN_MOE_WITH_VULKAN
// Backend-neutral dense projection dispatch. A CompiledOperator may hold any
// one of the four dense backends; these helpers keep the selection in one
// place instead of repeating it at every projection call site.
NCNN_MOE_NODISCARD std::shared_ptr<VulkanContext> dense_context(const CompiledOperator& op) noexcept;
NCNN_MOE_NODISCARD const ncnn::Option* dense_option(const CompiledOperator& op) noexcept;
NCNN_MOE_NODISCARD uint32_t dense_input_columns(const CompiledOperator& op) noexcept;
NCNN_MOE_NODISCARD uint32_t dense_output_columns(const CompiledOperator& op) noexcept;
NCNN_MOE_NODISCARD bool record_dense(const CompiledOperator& op,
                                     const ncnn::VkMat& input,
                                     ncnn::VkMat& output,
                                     ncnn::VkCompute& command,
                                     const ncnn::Option& opt,
                                     std::vector<ncnn::VkMat>& float8_workspace);

// Binds one DenseOperator per prepared dense entry so ordinary execution no
// longer probes the CompiledOperator member union.
void bind_dense(CompiledOperator& op);
void bind_dense_operators(CompiledOperatorTable& table);
#endif

// One architecture-specific dense projection whose storage dtype is resolved
// while the model is prepared: blockwise FP8 runs the FP8 macro operator, and
// every other native dense dtype (Qn_K blocks, BF16, F32, INT4) runs the Qn_K
// projection operator, which supports all of them. The CPU fallback (`Linear`)
// is carried in the same view so callers do not probe backend members. A
// segmentation head may also reference an already prepared BF16 variant. Mixed
// families are therefore just a set of independently selected projections, not
// a separate execution mode. This view is the intended DenseOperator surface.
class DenseProjection : public DenseOperator
{
public:
    std::shared_ptr<Float8Linear_vulkan> float8;
    std::shared_ptr<QnkLinear_vulkan> qnk;
    std::shared_ptr<Bfloat16Linear_vulkan> bfloat16;
    std::shared_ptr<Linear> linear;

    NCNN_MOE_NODISCARD bool valid() const noexcept override;
    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input,
                                    ActivationBuffer& output) const override;
    NCNN_MOE_NODISCARD DType dtype() const noexcept override;
    NCNN_MOE_NODISCARD uint32_t input_columns() const noexcept override;
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept override;

#if NCNN_MOE_WITH_VULKAN
    // Selects the dense backend already bound in a compiled operator. The
    // returned view keeps the operators alive without changing ownership.
    NCNN_MOE_NODISCARD static DenseProjection from_operator(const CompiledOperator& op);

    NCNN_MOE_NODISCARD static DenseProjection create(const TensorData& matrix,
                                                     const TensorData* bias,
                                                     uint32_t vulkan_device_index,
                                                     const VulkanRuntimePtr& vulkan_runtime,
                                                     uint64_t optimization_flags);
    NCNN_MOE_NODISCARD uint32_t dispatches() const noexcept;
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const;
    // Records one projection into an empty output buffer. float8_workspace
    // retains the per-recording quantized activation until the fence.
    NCNN_MOE_NODISCARD bool record(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& command,
                                   std::vector<ncnn::VkMat>& float8_workspace) const;
    NCNN_MOE_NODISCARD bool record(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& command, const ncnn::Option& opt,
                                   std::vector<ncnn::VkMat>& float8_workspace) const override;
    // Allocates the output for backends whose recorder requires a sized
    // destination (Qn_K), then records. Other backends ignore the allocator.
    NCNN_MOE_NODISCARD bool record(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& command, const ncnn::Option& opt,
                                   ncnn::VkAllocator* output_allocator,
                                   std::vector<ncnn::VkMat>& float8_workspace) const;
    // Records one column slice of a preallocated fused output buffer. Only the
    // FP8 and Qn_K projection operators expose column offsets.
    NCNN_MOE_NODISCARD bool record_slice(const ncnn::VkMat& input, ncnn::VkMat& output,
                                         ncnn::VkCompute& command,
                                         uint32_t output_column_offset, uint32_t output_stride,
                                         std::vector<ncnn::VkMat>& float8_workspace,
                                         std::vector<ncnn::VkMat>& bindings,
                                         std::vector<ncnn::vk_constant_type>& constants) const override;
#endif
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LINEAR_DENSE_PROJECTION_H
