#ifndef NCNN_MOE_EXPERT_FFN_REGION_H
#define NCNN_MOE_EXPERT_FFN_REGION_H

#include "backends/vulkan/vulkan.h"
#include "graph/router.h"
#include "kernels/activationbuffer.h"
#include "ncnn/moe/compat.h"

#include <memory>

#if NCNN_MOE_WITH_VULKAN
#include <mat.h>
#endif

namespace ncnn {
class Option;
class VkCompute;

namespace moe {

class VulkanContext;
class MoeCombine_vulkan;
class DeviceTensor_vulkan;

class GpuSegmentContinuation_vulkan;

// Coordinates one routed FFN wave group across expert batches, combining
// results in canonical expert order on completion.
class ResidentFfnRegion_vulkan
{
public:
    ResidentFfnRegion_vulkan();
    ~ResidentFfnRegion_vulkan();

    NCNN_MOE_NODISCARD bool begin(const ActivationBuffer& host, const std::shared_ptr<const DeviceTensor_vulkan>& device,
                                  size_t expert_count, uint32_t output_columns);
    // A continuation consumes the aggregate in the same command.
    NCNN_MOE_NODISCARD bool finish(ActivationBuffer& host, std::shared_ptr<const DeviceTensor_vulkan>& device);
    NCNN_MOE_NODISCARD size_t rows() const noexcept;
    NCNN_MOE_NODISCARD uint32_t columns() const noexcept;
    NCNN_MOE_NODISCARD bool set_continuation(std::shared_ptr<GpuSegmentContinuation_vulkan> continuation);

#if NCNN_MOE_WITH_VULKAN
    struct Output
    {
        size_t index;
        ncnn::VkMat value;
        Span<const ExpertRoute> routes;
    };

    // Call outside command_mutex because pipeline creation acquires it.
    NCNN_MOE_NODISCARD bool bind_context(const std::shared_ptr<VulkanContext>& context,
                                         const std::shared_ptr<MoeCombine_vulkan>& combiner);
    NCNN_MOE_NODISCARD bool record_input(ncnn::VkMat& input, ncnn::VkCompute& command,
                                         const ncnn::Option& option, bool& uploaded);
    // Submit this wave once. Its last command includes the continuation.
    // ExpertState owns the route spans until all waves finish.
    NCNN_MOE_NODISCARD bool submit(Span<const Output> outputs, ncnn::VkCompute& command,
                                   const ncnn::Option& option, bool& downloaded);
    void abort_wave() noexcept;
#endif

private:
    class Implementation;
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_EXPERT_FFN_REGION_H
