#ifndef NCNN_MOE_BACKENDS_VULKAN_CORE_TENSOR_H
#define NCNN_MOE_BACKENDS_VULKAN_CORE_TENSOR_H

#include "backends/vulkan/core/context.h"
#include "kernels/activationbuffer.h"
#include "ncnn/moe/platform.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

#if NCNN_MOE_WITH_VULKAN
struct CommandGraphState_vulkan
{
    size_t storage_variant = 0;
    bool submitted = false;
    bool completed = false;
    bool failed = false;
};
#endif

// Device-resident 2D activation tensor handle. Stays in Vulkan storage until
// materialized to CPU or consumed by another GPU command.
class DeviceTensor_vulkan
{
public:
    DeviceTensor_vulkan() = default;

    // Retain the same storage and completion state for a deferred command.
    explicit DeviceTensor_vulkan(const DeviceTensor_vulkan&) = default;
#if NCNN_MOE_WITH_VULKAN
    DeviceTensor_vulkan(DeviceTensor_vulkan&&) noexcept;
    DeviceTensor_vulkan& operator=(DeviceTensor_vulkan&&) noexcept;
#else
    DeviceTensor_vulkan(DeviceTensor_vulkan&&) noexcept = default;
    DeviceTensor_vulkan& operator=(DeviceTensor_vulkan&&) noexcept = default;
#endif

    void reset() noexcept
    {
#if NCNN_MOE_WITH_VULKAN
        mat.release();
        owner.reset();
        graph.reset();
        h = w = 0;
#endif
    }

    NCNN_MOE_NODISCARD bool empty() const noexcept;
    NCNN_MOE_NODISCARD size_t rows() const noexcept;
    NCNN_MOE_NODISCARD uint32_t columns() const noexcept;

#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD bool assign_completed(const ncnn::VkMat& val, std::shared_ptr<VulkanContext> ctx);
    void assign_pending(const ncnn::VkMat& val, size_t rows, uint32_t cols,
                        std::shared_ptr<VulkanContext> ctx,
                        std::shared_ptr<CommandGraphState_vulkan> state);

    NCNN_MOE_NODISCARD const ncnn::VkMat* value() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::VkMat& raw_value() const noexcept;
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const std::shared_ptr<CommandGraphState_vulkan>& graph_state() const noexcept;
    NCNN_MOE_NODISCARD bool readable_from(const std::shared_ptr<CommandGraphState_vulkan>& target,
                                          size_t storage_variant) const noexcept;

    // Re-arms a completed import; caller holds context()->command_mutex().
    void prepare_read() const noexcept;

    // Downloads a completed FP32 device tensor to CPU in one staging submission.
    NCNN_MOE_NODISCARD bool materialize(ActivationBuffer& output) const;
#endif

private:
    DeviceTensor_vulkan& operator=(const DeviceTensor_vulkan&);

#if NCNN_MOE_WITH_VULKAN
    // Release the view before its allocator. A null graph denotes a completed tensor.
    std::shared_ptr<VulkanContext> owner;
    std::shared_ptr<CommandGraphState_vulkan> graph;
    ncnn::VkMat mat;
    size_t h = 0;
    uint32_t w = 0;
#endif
};

#if NCNN_MOE_WITH_VULKAN

// One owner per resident batch or gated recording slot. All private views
// and the last command referencing them must retire before this owner.
struct VkWorkspace
{
    // Fixed operands of a resident chain. General SDPA may borrow
    // the unused Attended slice for its conversion pair within the same interval.
    enum Slot : uint32_t
    {
        InputNorm,
        Fused,
        Conv,
        Query,
        Key,
        Value,
        Gate,
        Attended,
        SdpaHeads,
        TokenMajor,
        Unpacked,
        RowScale,
        Branch,
        Residual,
        FfnNorm,
        FfnGate,
        FfnUp,
        FfnActivation,
        Result,
        Sum,
        HeadNorm,
        Logits,
        DenseSlotCount,
        // The gated chain binds one layer at a time, with its own headers.
        RouterLogits = DenseSlotCount,
        Routes,
        SharedGate,
        ExpertIntermediate,
        ExpertOutputs,
        QsaIndex,
        RotatedQuery,
        RotatedKey,
        PleKeyNorm,
        PleGated,
        MoeSlotCount
    };

    struct Slice
    {
        size_t offset = 0;
        size_t bytes = 0;
        size_t segment_offset = 0;
        uint32_t first = 0, last = 0;
        int w = 0, h = 0, c = 0;
        uint8_t elemsize = sizeof(float);
        uint8_t elempack = 1;
        bool reused = false;
        uint8_t segment = 0;
        ncnn::VkBufferMemory binding{};
    };

    void clear() noexcept
    {
        range.release();
        sdpa.release();
        segments.clear();
        slices = layer = nullptr;
        usage = {};
    }

    NCNN_MOE_NODISCARD ncnn::VkMat view(Slot slot, size_t required_bytes = 0);

    void set_layer(size_t index) noexcept
    {
        layer = slices + index * DenseSlotCount;
    }

    VkWorkspaceUsage usage;

private:
    friend class Attention_vulkan;
    friend struct VkWorkspacePlan;
    ncnn::VkMat range;
    // A binding has a fixed row count. Share the causal mask for prefill or
    // the split buffer for decode until all commands in the batch retire.
    ncnn::VkMat sdpa;
    std::vector<ncnn::VkMat> segments;
    Slice* slices = nullptr;
    Slice* layer = nullptr;
};

// Ordered asynchronous submissions on one leased compute queue.
// Caller holds ctx.command_mutex() and retains all operands until reset().
class VkComputeBatch
{
public:
    explicit VkComputeBatch(VulkanContext& ctx);
    ~VkComputeBatch();

    NCNN_MOE_NODISCARD ncnn::VkCompute* next();
    NCNN_MOE_NODISCARD int submit();
    NCNN_MOE_NODISCARD int reset() noexcept;

private:
    VulkanContext& context;
    VkQueue queue = VK_NULL_HANDLE;
    ncnn::VkCompute* pending = nullptr;
    size_t submitted = 0;
};

// Two transactional host-visible output slots per workspace. Published
// ActivationBuffers lease their slot via shared_ptr; only unleased slots reuse.
class VkHostOutput
{
public:
    VkHostOutput() = default;
    VkHostOutput& operator=(VkHostOutput&&) noexcept = default;

    NCNN_MOE_NODISCARD bool prepare(const std::shared_ptr<VulkanContext>& ctx,
                                    size_t rows, uint32_t cols, uint64_t slot_limit,
                                    ncnn::VkMat& dst, ActivationBuffer& pending);
    NCNN_MOE_NODISCARD uint64_t allocated_bytes() const noexcept;
    NCNN_MOE_NODISCARD uint32_t borrowed_slots() const noexcept;

private:
    VkHostOutput(const VkHostOutput&);
    VkHostOutput& operator=(const VkHostOutput&);

    struct Storage;
    std::array<std::shared_ptr<Storage>, 2> slots;
};

#endif // NCNN_MOE_WITH_VULKAN

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_BACKENDS_VULKAN_CORE_TENSOR_H
