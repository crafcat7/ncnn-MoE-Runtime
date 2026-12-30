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
NCNN_MOE_NODISCARD std::shared_ptr<VulkanContext> dense_context(const CompiledOperator& op) noexcept;
NCNN_MOE_NODISCARD const ncnn::Option* dense_option(const CompiledOperator& op) noexcept;
NCNN_MOE_NODISCARD uint32_t dense_input_columns(const CompiledOperator& op) noexcept;
NCNN_MOE_NODISCARD uint32_t dense_output_columns(const CompiledOperator& op) noexcept;
void bind_dense(CompiledOperator& op);
void bind_dense_operators(CompiledOperatorTable& table);
#endif

// The compiled weight type selects the projection backend at model setup.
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
    NCNN_MOE_NODISCARD bool record(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& command, const ncnn::Option* opt = nullptr) const;
    // Records one column slice of a preallocated fused output buffer. Only the
    // FP8 and Qn_K projection operators expose column offsets.
    NCNN_MOE_NODISCARD bool record_slice(const ncnn::VkMat& input, ncnn::VkMat& output,
                                         ncnn::VkCompute& command,
                                         uint32_t offset) const;
#endif
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LINEAR_DENSE_PROJECTION_H
