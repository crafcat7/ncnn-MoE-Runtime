#include "backends/vulkan/core/tensor.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <new>
#include <utility>

namespace ncnn {
namespace moe {

// --- DeviceTensor_vulkan -----------------------------------------------------

DeviceTensor_vulkan::DeviceTensor_vulkan(DeviceTensor_vulkan&& other) noexcept
{
    *this = std::move(other);
}

DeviceTensor_vulkan& DeviceTensor_vulkan::operator=(DeviceTensor_vulkan&& other) noexcept
{
    if (this != &other)
    {
        mat = other.mat;
        other.mat.release();
        owner = std::move(other.owner);
        graph = std::move(other.graph);
        h = other.h;
        w = other.w;
        other.h = other.w = 0;
    }
    return *this;
}

bool DeviceTensor_vulkan::empty() const noexcept
{
    return mat.empty();
}

size_t DeviceTensor_vulkan::rows() const noexcept
{
    return h;
}

uint32_t DeviceTensor_vulkan::columns() const noexcept
{
    return w;
}

bool DeviceTensor_vulkan::assign_completed(const ncnn::VkMat& val, std::shared_ptr<VulkanContext> ctx)
{
    if (!ctx || val.empty() || (val.dims != 1 && val.dims != 2)
        || val.elempack != 1 || val.elemsize != sizeof(float))
    {
        reset();
        return false;
    }

    mat = val;
    owner = std::move(ctx);
    graph.reset();
    h = val.dims == 1 ? 1 : static_cast<size_t>(val.h);
    w = static_cast<uint32_t>(val.w);
    return true;
}

void DeviceTensor_vulkan::assign_pending(const ncnn::VkMat& val, size_t rows, uint32_t cols,
                                         std::shared_ptr<VulkanContext> ctx,
                                         std::shared_ptr<CommandGraphState_vulkan> state)
{
    mat = val;
    owner = std::move(ctx);
    graph = std::move(state);
    h = rows;
    w = cols;
}

const ncnn::VkMat* DeviceTensor_vulkan::value() const noexcept
{
    return (!graph || (graph->completed && !graph->failed)) && !mat.empty() ? &mat : nullptr;
}

const ncnn::VkMat& DeviceTensor_vulkan::raw_value() const noexcept
{
    return mat;
}

const std::shared_ptr<VulkanContext>& DeviceTensor_vulkan::context() const noexcept
{
    return owner;
}

const std::shared_ptr<CommandGraphState_vulkan>& DeviceTensor_vulkan::graph_state() const noexcept
{
    return graph;
}

bool DeviceTensor_vulkan::readable_from(const std::shared_ptr<CommandGraphState_vulkan>& target,
                                        size_t storage_variant) const noexcept
{
    if (mat.empty())
        return false;
    if (!graph)
        return storage_variant == 0;
    return !graph->failed && graph->storage_variant == storage_variant
           && (graph == target || (graph->submitted && graph->completed));
}

void DeviceTensor_vulkan::prepare_read() const noexcept
{
    const ncnn::VkMat* completed = value();
    if (completed)
        rearm_read(*completed);
}

bool DeviceTensor_vulkan::materialize(ActivationBuffer& output) const
{
    const ncnn::VkMat* src = value();
    if (!src || !owner)
        return false;

    const auto& ctx = owner;
    VkTransferLease lease = ctx->acquire_transfer_slot();
    VkTransferSlot& slot = lease.slot();

    const DType dst_dtype = output.dtype();
    const size_t elem_size = output.element_size();
    if (!prepare_staging_batch(slot.download, h, w, slot.staging_allocator, elem_size))
        return false;

    const ncnn::Option opt = make_vk_opt(*ctx);
    Mutex& cmd_mutex = ctx->command_mutex();
    cmd_mutex.lock();
    try
    {
        if (slot.command_used && slot.command->reset() != 0)
        {
            cmd_mutex.unlock();
            return false;
        }
        slot.command_used = true;

        prepare_read();
        if (!record_staging_download(*src, h, w, slot.download,
                                     *slot.command, ctx->device(), opt, dst_dtype))
        {
            (void)slot.command->reset();
            cmd_mutex.unlock();
            return false;
        }

        if (submit_wait(*slot.command, ctx->device()) != 0)
        {
            cmd_mutex.unlock();
            return false;
        }
    }
    catch (...)
    {
        cmd_mutex.unlock();
        throw;
    }
    cmd_mutex.unlock();

    output.reset(h, w, false);
    if (!copy_staging_to_cpu_batch(slot.download, output))
        return false;

    VulkanRuntimeState& stats = ctx->runtime_state();
    ++stats.compute_submissions;
    ++stats.batch_downloads;
    return true;
}

// --- VkComputeBatch ----------------------------------------------------------

VkComputeBatch::VkComputeBatch(VulkanContext& ctx)
    : context(ctx)
{
    queue = context.device()->acquire_queue(context.device()->info.compute_queue_family_index());
}

VkComputeBatch::~VkComputeBatch()
{
    if (submitted || pending)
        (void)reset();
    context.drain_retired();
    if (queue)
        context.device()->reclaim_queue(context.device()->info.compute_queue_family_index(), queue);
}

ncnn::VkCompute* VkComputeBatch::next()
{
    if (!queue || pending) return nullptr;
    auto& commands = context.ordered_commands;
    if (submitted == commands.size())
        commands.push_back(std::unique_ptr<ncnn::VkCompute>(new ncnn::VkCompute(context.device())));
    pending = commands[submitted].get();
    return pending;
}

int VkComputeBatch::submit()
{
    if (!pending) return -1;
    auto* previous = submitted ? context.ordered_commands[submitted - 1].get() : nullptr;
    const int res = pending->submit(queue, previous);
    if (res != 0) return res;
    pending = nullptr;
    ++submitted;
    return 0;
}

int VkComputeBatch::reset() noexcept
{
    // Only the last successful submission can contain a host download.
    auto& commands = context.ordered_commands;
    int result = submitted ? wait_cmd(*commands[submitted - 1], context.device(), queue) : 0;
    size_t count = submitted + (pending != nullptr);
    submitted = 0;
    pending = nullptr;

    while (count && !result)
        result = commands[--count]->reset();

    // Destroy the tail before its predecessors if the device was lost.
    if (result)
        while (!commands.empty()) commands.pop_back();
    return result;
}

// --- VkHostOutput ------------------------------------------------------------

struct VkHostOutput::Storage final : ncnn::VkWeightStagingAllocator
{
    explicit Storage(const std::shared_ptr<VulkanContext>& ctx)
        : ncnn::VkWeightStagingAllocator(ctx->device()), context(ctx)
    {
    }

    using ncnn::VkWeightStagingAllocator::fastMalloc;

    ncnn::VkBufferMemory* fastMalloc(size_t size) override
    {
        // A large prompt slot can later hold a single row of logits.
        return allocate_staging(size, vkdev->info.type() == 0 ? 0 : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }

    std::shared_ptr<VulkanContext> context;
    ncnn::VkMat buffer;
};

bool VkHostOutput::prepare(const std::shared_ptr<VulkanContext>& ctx,
                           size_t rows, uint32_t cols, uint64_t slot_limit,
                           ncnn::VkMat& dst, ActivationBuffer& pending)
{
    if (!ctx || rows == 0 || cols == 0 || rows > static_cast<size_t>(INT_MAX)
        || cols > static_cast<uint32_t>(INT_MAX)
        || rows > (std::numeric_limits<size_t>::max() - 63) / sizeof(float) / cols)
    {
        return false;
    }

    const size_t bytes = rows * static_cast<size_t>(cols) * sizeof(float);
    if (align_up(bytes, 64) > slot_limit)
        return false;

    std::shared_ptr<Storage>* available = nullptr;
    for (auto& slot : slots)
    {
        if (slot.use_count() > 1)
            continue;
        if (slot && slot->context == ctx && slot->buffer.data->capacity >= bytes)
        {
            available = &slot;
            break;
        }
        if (!available)
            available = &slot;
    }
    if (!available)
        return false;

    auto& slot = *available;
    if (!slot || slot->context != ctx || slot->buffer.data->capacity < bytes)
    {
        auto next = slot && slot->context == ctx ? slot : std::make_shared<Storage>(ctx);
        ncnn::VkMat buffer;
        if (!prepare_staging_batch(buffer, rows, cols, next.get()) || buffer.data->capacity > slot_limit)
            return false;
        next->buffer = buffer;
        slot = std::move(next);

        // Keep a one-row destination beside the published logits. A larger
        // all-token request grows only the free slot.
        if (!slots[1])
        {
            try
            {
                auto spare = std::make_shared<Storage>(ctx);
                if (prepare_staging_batch(spare->buffer, 1, cols, spare.get()))
                    slots[1] = std::move(spare);
            }
            catch (const std::bad_alloc&)
            {
                // The current request fits. Retry the spare when it is needed.
            }
        }
    }

    dst = slot->buffer;
    dst.w = static_cast<int>(cols);
    dst.h = static_cast<int>(rows);
    dst.cstep = rows * static_cast<size_t>(cols);
#if NCNN_BATCH
    dst.nstep = dst.cstep;
#endif
    pending.assign_external(rows, cols, DType::Float32,
                            {static_cast<uint8_t*>(dst.mapped_ptr()), dst.data->capacity}, slot);
    return true;
}

uint64_t VkHostOutput::allocated_bytes() const noexcept
{
    uint64_t total = 0;
    for (const auto& slot : slots)
        if (slot)
            total += slot->buffer.data->capacity;
    return total;
}

uint32_t VkHostOutput::borrowed_slots() const noexcept
{
    uint32_t count = 0;
    for (const auto& slot : slots)
        if (slot.use_count() > 1)
            ++count;
    return count;
}

ncnn::VkMat VkWorkspace::view(Slot slot, size_t required_bytes)
{
    auto& slice = layer[slot];
    if (!slice.bytes || required_bytes > slice.bytes) return {};
    auto& binding = slice.binding;
    const bool split = !range.data;
    const auto& buffer = split ? segments[slice.segment] : range;
    binding = *buffer.data;
    binding.offset += split ? slice.segment_offset : slice.offset;
    binding.capacity = slice.bytes;
    binding.refcount = 0;
    // Alternate offsets have different predecessors. Conservatively seed
    // every segmented view, even when bound before the previous producer.
    if (slice.reused || split)
    {
        binding.access_flags = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        binding.stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
    if (slot == RowScale)
        return ncnn::VkMat(slice.w, &binding, slice.elemsize, buffer.allocator);
    if (slice.c)
        return ncnn::VkMat(slice.w, slice.h, slice.c, &binding, slice.elemsize, slice.elempack, buffer.allocator);
    return ncnn::VkMat(slice.w, slice.h, &binding, slice.elemsize, slice.elempack, buffer.allocator);
}

} // namespace moe
} // namespace ncnn
