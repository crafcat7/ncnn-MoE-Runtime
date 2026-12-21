#ifndef NCNN_MOE_MOECOMBINE_VULKAN_H
#define NCNN_MOE_MOECOMBINE_VULKAN_H

#include "kernels/activationbuffer.h"
#include "graph/router.h"
#include "ncnn/moe/compat.h"
#include <memory>
#include <vector>

#if NCNN_MOE_WITH_VULKAN
#include <mat.h>
#endif

namespace ncnn {
class VkCompute;
namespace moe {
class DeviceTensor_vulkan;
class VulkanContext;

// Inputs are borrowed until combine() or prepare() returns.
struct MoeCombineInput_vulkan
{
    MoeCombineInput_vulkan(const ActivationBuffer* cpu = nullptr, const DeviceTensor_vulkan* gpu = nullptr,
                           Span<const ExpertRoute> rows = {})
        : host(cpu), device(gpu), routes(rows)
    {
    }

    const ActivationBuffer* host;
    const DeviceTensor_vulkan* device;
    Span<const ExpertRoute> routes;
};

#if NCNN_MOE_WITH_VULKAN
struct MoeCombineDeviceInput_vulkan
{
    const ncnn::VkMat* value;
    Span<const ExpertRoute> routes;
};

// The workspace owns these inputs until the command retires. Only host
// results and routes need copies. Device results retain their original views.
class MoeCombinePending_vulkan
{
public:
    MoeCombinePending_vulkan();
    ~MoeCombinePending_vulkan();

    NCNN_MOE_NODISCARD bool prepare(Span<const MoeCombineInput_vulkan> inputs,
                                    size_t rows, uint32_t columns, const ActivationBuffer* shared_host,
                                    std::shared_ptr<const DeviceTensor_vulkan> shared_device);
    NCNN_MOE_NODISCARD bool empty() const noexcept;
    void reset();

private:
    friend class MoeCombine_vulkan;
    class Implementation;
    std::unique_ptr<Implementation> d;
};
#endif

class MoeCombine_vulkan
{
public:
    ~MoeCombine_vulkan();
    NCNN_MOE_NODISCARD static std::shared_ptr<MoeCombine_vulkan> create(std::shared_ptr<VulkanContext> context);
    NCNN_MOE_NODISCARD bool combine(Span<const MoeCombineInput_vulkan> inputs,
                                    size_t rows, uint32_t columns,
                                    const ActivationBuffer* shared_host,
                                    std::shared_ptr<const DeviceTensor_vulkan> shared_device,
                                    std::shared_ptr<DeviceTensor_vulkan>& output) const;
#if NCNN_MOE_WITH_VULKAN
    // Caller holds the context command mutex and retains pending/storage until wait.
    // Clear storage under that same mutex after completion or command reset;
    // the shared allocator's fastFree is not independently synchronized.
    NCNN_MOE_NODISCARD bool record(const MoeCombinePending_vulkan& pending, ncnn::VkMat& output,
                                   ncnn::VkCompute& command, std::vector<ncnn::VkMat>& storage,
                                   uint64_t& uploads) const;
    // Raw results may have been recorded earlier in this same command. They
    // are private operands, not published completed DeviceTensors.
    // Routes are indexed by token with stable CSR insertion; input order and
    // repeated routes' order are preserved in the floating-point reduction.
    NCNN_MOE_NODISCARD bool record_device_inputs(Span<const MoeCombineDeviceInput_vulkan> inputs,
                                                 size_t rows, uint32_t columns, ncnn::VkMat& output,
                                                 ncnn::VkCompute& command, std::vector<ncnn::VkMat>& storage,
                                                 const ncnn::VkMat* shared = nullptr,
                                                 uint64_t* recorded_dispatches = nullptr) const;
#endif
    // Inputs and their route spans must be in the CPU executor's canonical order.
    // Publication is atomic: false leaves output unchanged.
    NCNN_MOE_NODISCARD static bool forward(Span<const MoeCombineInput_vulkan> inputs,
                                           size_t rows, uint32_t columns,
                                           const ActivationBuffer* shared_host,
                                           std::shared_ptr<const DeviceTensor_vulkan> shared_device,
                                           std::shared_ptr<DeviceTensor_vulkan>& output);
    NCNN_MOE_NODISCARD static bool materialize(const DeviceTensor_vulkan& input, ActivationBuffer& output);

private:
#if NCNN_MOE_WITH_VULKAN

    NCNN_MOE_NODISCARD bool record_inputs(Span<const MoeCombineInput_vulkan> inputs,
                                          size_t rows, uint32_t columns, const ActivationBuffer* shared_host,
                                          const std::shared_ptr<const DeviceTensor_vulkan>& shared_device,
                                          ncnn::VkMat& output, ncnn::VkCompute& command,
                                          std::vector<ncnn::VkMat>& storage, uint64_t& uploads) const;
#endif
    class Implementation;
    MoeCombine_vulkan();
    MoeCombine_vulkan(const MoeCombine_vulkan&);
    MoeCombine_vulkan& operator=(const MoeCombine_vulkan&);
    std::unique_ptr<Implementation> d;
};
} // namespace moe
} // namespace ncnn
#endif // NCNN_MOE_MOECOMBINE_VULKAN_H
