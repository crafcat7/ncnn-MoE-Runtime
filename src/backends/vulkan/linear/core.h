#ifndef NCNN_MOE_LINEAR_CORE_H
#define NCNN_MOE_LINEAR_CORE_H

#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/vulkan.h"
#include "kernels/activationbuffer.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
class Mat;
class VkAllocator;
class VkCompute;
class VkMat;
class Option;
union vk_constant_type;

namespace moe {

class VulkanContext;
class VkWeightBatch;
class GatedDeltaNet_vulkan;
class SharedFfn_vulkan;

// Recorded work is counted by the command owner only after successful completion.
struct FfnRecordStatistics_vulkan
{
    uint64_t dispatches = 0;
    uint64_t int4_dispatches = 0;
    uint64_t shared_expert_swiglu_fusions = 0;
};

class Linear
{
public:
    ~Linear();

    NCNN_MOE_NODISCARD static std::shared_ptr<Linear> create(const TensorData& matrix, const TensorData* bias,
                                                             uint32_t vulkan_device_index,
                                                             const VulkanRuntimePtr& vulkan_runtime,
                                                             uint64_t optimization_flags, bool router = false);
    NCNN_MOE_NODISCARD static std::shared_ptr<Linear> create_fused(const std::vector<const TensorData*>& matrices,
                                                                   const std::vector<const TensorData*>& biases,
                                                                   uint32_t vulkan_device_index,
                                                                   const VulkanRuntimePtr& vulkan_runtime,
                                                                   uint64_t optimization_flags);
    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;

    // Records a device projection; caller holds context lock and retains operands until completion.
    NCNN_MOE_NODISCARD int forward(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& cmd, const ncnn::Option& opt) const;

    // Backend metadata used by the shared dense-projection dispatch.
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
    NCNN_MOE_NODISCARD DType dtype() const noexcept;
    NCNN_MOE_NODISCARD uint32_t input_columns() const noexcept;
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept;

private:
    friend class CommandGraph_vulkan;
    friend class Attention_vulkan;
    friend class Mamba2_vulkan;
    friend class Router_vulkan;
    friend class LatentAttention_vulkan;
    friend class LayerHead_vulkan;
    friend class GpuSegment_vulkan;
    friend class GpuSegmentContinuation_vulkan;

    class Implementation;

    Linear();
    std::unique_ptr<Implementation> d;
};

class CommandGraph_vulkan
{
public:
    ~CommandGraph_vulkan();

    CommandGraph_vulkan(CommandGraph_vulkan&&) noexcept;
    CommandGraph_vulkan& operator=(CommandGraph_vulkan&&) noexcept;

    // Creates a graph using seed's Vulkan context; returns null on CPU-only operators.
    NCNN_MOE_NODISCARD static std::unique_ptr<CommandGraph_vulkan> create(const Linear& seed);

    NCNN_MOE_NODISCARD bool upload(const ActivationBuffer& input, DeviceTensor_vulkan& output);
    NCNN_MOE_NODISCARD bool linear(const Linear& op, const DeviceTensor_vulkan& input, DeviceTensor_vulkan& output);
    NCNN_MOE_NODISCARD bool download(const DeviceTensor_vulkan& input, ActivationBuffer& output);
    NCNN_MOE_NODISCARD bool submit();
    NCNN_MOE_NODISCARD bool wait();

private:
    CommandGraph_vulkan(const CommandGraph_vulkan&);
    CommandGraph_vulkan& operator=(const CommandGraph_vulkan&);

    class Implementation;
    std::unique_ptr<Implementation> d;

    explicit CommandGraph_vulkan(std::unique_ptr<Implementation> implementation);
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LINEAR_CORE_H
