#ifndef NCNN_MOE_ROUTER_VULKAN_H
#define NCNN_MOE_ROUTER_VULKAN_H

#include "graph/router.h"
#include "backends/vulkan/core/context.h"
#include "ncnn/moe/platform.h"

#include <memory>

namespace ncnn {
namespace moe {

struct VkWorkspace;

struct RouterWorkspace_vulkan
{
#if NCNN_MOE_WITH_VULKAN
    // Keep the allocator owner before its buffers; retain through submission.
    std::shared_ptr<VulkanContext> context;
    ncnn::VkMat projected;
    ncnn::VkMat logits;
    ncnn::VkMat selection_bias;
    ncnn::VkMat selection_bias_staging;
    ncnn::VkMat explicit_ids;
    ncnn::VkMat explicit_ids_staging;
    ncnn::VkMat selected;
    ncnn::VkMat shared_gate_logits;

    void clear() noexcept
    {
        projected.release();
        logits.release();
        selection_bias.release();
        selection_bias_staging.release();
        explicit_ids.release();
        explicit_ids_staging.release();
        selected.release();
        shared_gate_logits.release();
        context.reset();
    }
#endif
};

class Router_vulkan
{
public:
    ~Router_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<Router_vulkan>
    create(const TensorData& weight, const TensorData* bias,
           const TensorData* selection_bias, uint32_t device_index,
           const VulkanRuntimePtr& runtime, uint64_t optimization_flags,
           const TensorData* shared_gate_weight = nullptr);

    NCNN_MOE_NODISCARD static uint32_t selected_columns(uint32_t top_k) noexcept
    {
        return top_k > 0 && top_k <= 64 ? top_k * 2 + 1 : 0;
    }

#if NCNN_MOE_WITH_VULKAN
    // Read K ids, K weights and the status word from each completed staging row.
    NCNN_MOE_NODISCARD static Result<void>
    decode_selected(const ncnn::VkMat& staging,
                    const ExpertDispatchOptions& options,
                    ExpertDispatchPlan& result);

    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
    // Input is unpacked FP32 and already normalized. The caller owns the
    // context command lock and keeps workspace alive until submission ends.
    // A mapped output receives the route table directly for host dispatch.
    NCNN_MOE_NODISCARD bool record(const ncnn::VkMat& input,
                                   const ExpertDispatchOptions& options,
                                   RouterWorkspace_vulkan& workspace,
                                   ncnn::VkCompute& cmd, VkWorkspace* scratch = nullptr,
                                   const ncnn::VkMat* mapped = nullptr) const;
#endif

private:
    class Implementation;
    Router_vulkan();
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_ROUTER_VULKAN_H
