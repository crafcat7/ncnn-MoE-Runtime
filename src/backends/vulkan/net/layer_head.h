#ifndef NCNN_MOE_NET_LAYER_HEAD_H
#define NCNN_MOE_NET_LAYER_HEAD_H

#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/platform.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
class VkMat;
class VkCompute;
class Option;

namespace moe {

class VulkanContext;
class LatentLayer_vulkan;
struct TensorData;
struct CompiledOperator;
struct HyperConnectionWorkspace_vulkan;

class LayerHead_vulkan
{
public:
    ~LayerHead_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<LayerHead_vulkan> create(const TensorData& function,
                                                                       const TensorData& scale,
                                                                       const TensorData& base,
                                                                       const TensorData& norm_weight,
                                                                       const CompiledOperator& lm_head,
                                                                       uint32_t multiplier,
                                                                       float norm_epsilon,
                                                                       float hyper_epsilon,
                                                                       uint32_t vulkan_device_index,
                                                                       const VulkanRuntimePtr& vulkan_runtime,
                                                                       uint64_t optimization_flags);
#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;

    // Caller holds the context lock and retains operands until completion.
    NCNN_MOE_NODISCARD bool record_logits(const ncnn::VkMat& normalized,
                                          ncnn::VkMat& logits,
                                          std::vector<ncnn::VkMat>& temporaries,
                                          ncnn::VkCompute& cmd) const;
    NCNN_MOE_NODISCARD bool record_hidden(const ncnn::VkMat& input,
                                          ncnn::VkMat& normalized,
                                          HyperConnectionWorkspace_vulkan& hc_workspace,
                                          std::vector<ncnn::VkMat>& temporaries,
                                          ncnn::VkCompute& cmd) const;
#endif

private:
    friend class LatentLayer_vulkan;

    NCNN_MOE_NODISCARD uint32_t int4_ops(bool include_logits) const noexcept;

    class Implementation;

    LayerHead_vulkan();
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_NET_LAYER_HEAD_H
