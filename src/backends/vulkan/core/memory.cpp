#include "backends/vulkan/core/memory.h"

#include <algorithm>
#include <limits>
#include <new>

namespace ncnn {
namespace moe {

static constexpr size_t k_small_max = 256 * 1024;
static constexpr size_t k_small_slab = 4 * 1024 * 1024;

VkWeightAllocator::VkWeightAllocator(const ncnn::VulkanDevice* device, size_t _block_size,
                                     uint64_t physical_limit_bytes)
    : ncnn::VkBlobAllocator(device, _block_size),
      block_size(_block_size),
      alignment(std::max<size_t>(4, device->info.buffer_offset_alignment())),
      physical_limit(physical_limit_bytes)
{
    // Force explicit staging even on UMA so host writes never race compute reads.
    mappable = false;
    coherent = false;
}

VkWeightAllocator::~VkWeightAllocator()
{
    clear();
}

ncnn::VkBufferMemory* VkWeightAllocator::fastMalloc(size_t size)
{
    if (size == 0 || size > std::numeric_limits<size_t>::max() - alignment + 1)
        return nullptr;

    const size_t aligned = ((size + alignment - 1) / alignment) * alignment;
    mutex.lock();
    try
    {
        const auto take_range = [&](Block& block, std::list<Range>::iterator range) {
            std::unique_ptr<Allocation> alloc;
            if (spare_allocations)
            {
                alloc.reset(spare_allocations);
                spare_allocations = spare_allocations->next;
                --spare_alloc_count;
            }
            else
            {
                alloc = std::unique_ptr<Allocation>(new Allocation());
            }

            alloc->buffer = block.buffer;
            alloc->offset = range->offset;
            alloc->capacity = aligned;
            alloc->memory = block.memory;
            alloc->mapped_ptr = nullptr;
            alloc->memory_type_index = buffer_memory_type_index;
            alloc->access_flags = 0;
            alloc->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            alloc->refcount = 0;
            alloc->next = nullptr;

            if (range->size == aligned)
            {
                block.used.splice(block.used.end(), block.free, range);
                alloc->range = range;
            }
            else
            {
                // Acquire the list node before mutating free ranges for strong exception safety.
                if (!spare_ranges.empty())
                {
                    auto reused = spare_ranges.begin();
                    *reused = {range->offset, aligned};
                    block.used.splice(block.used.end(), spare_ranges, reused);
                }
                else
                {
                    block.used.push_back({range->offset, aligned});
                }

                alloc->range = std::prev(block.used.end());
                range->offset += aligned;
                range->size -= aligned;
            }

            alloc->block = &block;
            alloc->range->allocation = alloc.get();
            ++live_allocations;
            peak_live_allocations = std::max(peak_live_allocations, live_allocations);

            return static_cast<ncnn::VkBufferMemory*>(alloc.release());
        };

        const bool use_classes = !retain_free_blocks && block_size > k_small_max * 4;
        const bool want_small = use_classes && aligned <= k_small_max;

        // Best-fit hole selection within matching size class minimizes external fragmentation.
        Block* best_blk = nullptr;
        std::list<Range>::iterator best_it;

        for (const auto& block : blocks)
        {
            if (use_classes && block->small != want_small)
                continue;
            for (auto it = block->free.begin(); it != block->free.end(); ++it)
            {
                if (it->size >= aligned
                    && (!best_blk
                        || it->size < best_it->size
                        || (it->size == best_it->size && it->offset < best_it->offset)))
                {
                    best_blk = block.get();
                    best_it = it;
                }
            }
        }

        if (best_blk)
        {
            ncnn::VkBufferMemory* result = take_range(*best_blk, best_it);
            mutex.unlock();
            return result;
        }

        if (!allow_physical_growth)
        {
            if (limit_rejections != std::numeric_limits<uint64_t>::max())
                ++limit_rejections;
            mutex.unlock();
            return nullptr;
        }

        size_t cap = std::max(block_size, aligned);
        if (want_small)
            cap = std::min(block_size, std::max(k_small_slab, aligned));
        else if (!retain_free_blocks && aligned < block_size)
            cap = (block_size / aligned) * aligned;

        if (physical_limit != 0 && (cap > physical_limit || allocated_bytes > physical_limit - cap))
        {
            (void)reclaim_empty_locked();
            const uint64_t rem = physical_limit > allocated_bytes ? physical_limit - allocated_bytes : 0;
            if (!retain_free_blocks && cap > aligned && rem >= aligned)
            {
                const size_t step = want_small ? std::max<size_t>(alignment, 64 * 1024) : aligned;
                cap = std::max(aligned, static_cast<size_t>((rem / step) * step));
            }
        }

        const uint32_t families[] = {
            vkdev->info.compute_queue_family_index(),
            vkdev->info.transfer_queue_family_index()};
        const bool concurrent = families[0] != families[1];

        auto try_alloc_block = [&](size_t target_cap, VkBuffer& out_buf, VkDeviceMemory& out_mem, VkDeviceSize& out_size) {
            VkBufferCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            info.size = target_cap;
            info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            info.sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
            info.queueFamilyIndexCount = concurrent ? 2 : 0;
            info.pQueueFamilyIndices = concurrent ? families : nullptr;
            if (vkCreateBuffer(vkdev->vkdevice(), &info, nullptr, &out_buf) != VK_SUCCESS)
                return false;

            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(vkdev->vkdevice(), out_buf, &req);
            if ((physical_limit != 0 && (req.size > physical_limit || allocated_bytes > physical_limit - req.size))
                || req.size > std::numeric_limits<uint64_t>::max() - allocated_bytes)
            {
                vkDestroyBuffer(vkdev->vkdevice(), out_buf, nullptr);
                out_buf = VK_NULL_HANDLE;
                return false;
            }
            if (buffer_memory_type_index == UINT32_MAX)
                buffer_memory_type_index = vkdev->find_memory_index(req.memoryTypeBits,
                                                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                                    0,
                                                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            out_mem = allocate_memory(req.size, buffer_memory_type_index);
            if (out_mem == VK_NULL_HANDLE)
            {
                (void)reclaim_empty_locked();
                out_mem = allocate_memory(req.size, buffer_memory_type_index);
            }
            if (out_mem == VK_NULL_HANDLE || vkBindBufferMemory(vkdev->vkdevice(), out_buf, out_mem, 0) != VK_SUCCESS)
            {
                vkDestroyBuffer(vkdev->vkdevice(), out_buf, nullptr);
                if (out_mem != VK_NULL_HANDLE)
                    vkFreeMemory(vkdev->vkdevice(), out_mem, nullptr);
                out_buf = VK_NULL_HANDLE;
                out_mem = VK_NULL_HANDLE;
                return false;
            }
            out_size = req.size;
            return true;
        };

        auto block = std::unique_ptr<Block>(new Block());
        block->capacity = cap;
        block->small = want_small;
        if (!try_alloc_block(cap, block->buffer, block->memory, block->memory_size))
        {
            if (retain_free_blocks || cap <= aligned
                || !try_alloc_block(aligned, block->buffer, block->memory, block->memory_size))
            {
                if (limit_rejections != std::numeric_limits<uint64_t>::max())
                    ++limit_rejections;
                mutex.unlock();
                return nullptr;
            }
            block->capacity = aligned;
        }

        try
        {
            block->free.push_back({0, block->capacity});
            blocks.push_back(std::move(block));
            allocated_bytes += blocks.back()->memory_size;
        }
        catch (...)
        {
            if (block)
            {
                vkDestroyBuffer(vkdev->vkdevice(), block->buffer, nullptr);
                vkFreeMemory(vkdev->vkdevice(), block->memory, nullptr);
            }
            throw;
        }

        ncnn::VkBufferMemory* result = take_range(*blocks.back(), blocks.back()->free.begin());
        mutex.unlock();
        return result;
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
}

void VkWeightAllocator::fastFree(ncnn::VkBufferMemory* buffer)
{
    if (!buffer)
        return;

    mutex.lock();
    auto* alloc = static_cast<Allocation*>(buffer);
    Block* block = alloc->block;

    if (!block)
    {
        // Disarmed by clear(); destroy the detached header safely.
        delete alloc;
        mutex.unlock();
        return;
    }

    auto next = block->free.begin();
    while (next != block->free.end() && next->offset < buffer->offset)
        ++next;

    auto cur = alloc->range;
    block->free.splice(next, block->used, cur);
    cur->allocation = nullptr;
    alloc->block = nullptr;
    alloc->range = {};
    --live_allocations;

    const size_t spare_cap = retain_free_blocks
                                 ? peak_live_allocations
                                 : std::min<size_t>(std::max<size_t>(peak_live_allocations, 64), 4096);
    if (cur != block->free.begin())
    {
        auto prev = std::prev(cur);
        if (prev->offset + prev->size == cur->offset)
        {
            prev->size += cur->size;
            if (spare_ranges.size() < spare_cap)
            {
                cur->allocation = nullptr;
                spare_ranges.splice(spare_ranges.end(), block->free, cur);
            }
            else
            {
                block->free.erase(cur);
            }
            cur = prev;
        }
    }

    next = std::next(cur);
    if (next != block->free.end() && cur->offset + cur->size == next->offset)
    {
        cur->size += next->size;
        if (spare_ranges.size() < spare_cap)
        {
            next->allocation = nullptr;
            spare_ranges.splice(spare_ranges.end(), block->free, next);
        }
        else
        {
            block->free.erase(next);
        }
    }

    if (retain_free_blocks || spare_alloc_count < spare_cap)
    {
        alloc->next = spare_allocations;
        spare_allocations = alloc;
        ++spare_alloc_count;
    }
    else
    {
        delete alloc;
    }

    if (retain_free_blocks)
    {
        mutex.unlock();
        return;
    }

    if (block->used.empty())
    {
        size_t self_idx = blocks.size();
        bool another_free = false;
        for (size_t i = 0; i < blocks.size(); ++i)
        {
            const Block* other = blocks[i].get();
            if (other == block)
                self_idx = i;
            else if (other->small == block->small && other->used.empty())
                another_free = true;
        }

        // Retain at most one warm block per size class; drop oversized or redundant blocks.
        const size_t max_warm = block->small ? std::min<size_t>(block_size, k_small_slab) : block_size;
        if (self_idx < blocks.size() && (block->capacity > max_warm || another_free))
        {
            vkDestroyBuffer(vkdev->vkdevice(), block->buffer, nullptr);
            vkFreeMemory(vkdev->vkdevice(), block->memory, nullptr);
            allocated_bytes -= block->memory_size;
            blocks.erase(blocks.begin() + static_cast<std::ptrdiff_t>(self_idx));
        }
    }
    mutex.unlock();
}

ncnn::VkImageMemory* VkWeightAllocator::fastMalloc(int, int, int, size_t, int)
{
    return nullptr;
}

void VkWeightAllocator::fastFree(ncnn::VkImageMemory*)
{
}

void VkWeightAllocator::clear()
{
    mutex.lock();

    for (const auto& block : blocks)
    {
        for (const auto& range : block->used)
        {
            range.allocation->block = nullptr;
            range.allocation->range = {};
        }

        vkDestroyBuffer(vkdev->vkdevice(), block->buffer, nullptr);
        vkFreeMemory(vkdev->vkdevice(), block->memory, nullptr);
    }

    blocks.clear();

    while (spare_allocations)
    {
        Allocation* next = spare_allocations->next;
        delete spare_allocations;
        spare_allocations = next;
    }

    spare_ranges.clear();
    spare_alloc_count = 0;
    live_allocations = 0;
    peak_live_allocations = 0;
    allocated_bytes = 0;
    mutex.unlock();
}

uint64_t VkWeightAllocator::physical_bytes() const
{
    mutex.lock();
    const uint64_t result = allocated_bytes;
    mutex.unlock();
    return result;
}

uint64_t VkWeightAllocator::physical_limit_rejections() const
{
    mutex.lock();
    const uint64_t result = limit_rejections;
    mutex.unlock();
    return result;
}

void VkWeightAllocator::set_graph_mode(bool allow_growth)
{
    mutex.lock();
    retain_free_blocks = true;
    allow_physical_growth = allow_growth;
    mutex.unlock();
}

void VkWeightAllocator::trim_free_blocks(uint64_t min_keep_bytes)
{
    mutex.lock();

    const Block* kept = nullptr;
    for (const auto& block : blocks)
    {
        if (block->used.empty() && block->capacity >= min_keep_bytes
            && (!kept || block->capacity < kept->capacity))
        {
            kept = block.get();
        }
    }
    (void)reclaim_empty_locked(kept);
    mutex.unlock();
}

uint64_t VkWeightAllocator::reclaim_empty_locked(const Block* keep)
{
    uint64_t freed = 0;
    for (auto it = blocks.begin(); it != blocks.end();)
    {
        if (!(*it)->used.empty() || it->get() == keep)
        {
            ++it;
            continue;
        }
        vkDestroyBuffer(vkdev->vkdevice(), (*it)->buffer, nullptr);
        vkFreeMemory(vkdev->vkdevice(), (*it)->memory, nullptr);
        allocated_bytes -= (*it)->memory_size;
        freed += (*it)->memory_size;
        it = blocks.erase(it);
    }
    return freed;
}

uint64_t VkWeightAllocator::reclaim_empty()
{
    mutex.lock();
    const uint64_t freed = reclaim_empty_locked();
    mutex.unlock();
    return freed;
}

// --- VkGraphAllocator --------------------------------------------------------

VkGraphAllocator::VkGraphAllocator(const ncnn::VulkanDevice* device)
    : ncnn::VkAllocator(device),
      pool(std::unique_ptr<VkWeightAllocator>(new VkWeightAllocator(device, 64 * 1024)))
{
    mappable = false;
    coherent = false;
    cached = false;
    pool->set_graph_mode(true);
}

VkGraphAllocator::~VkGraphAllocator() = default;

ncnn::VkBufferMemory* VkGraphAllocator::fastMalloc(size_t size)
{
    mutex.lock();
    ncnn::VkBufferMemory* buffer = nullptr;
    try
    {
        buffer = pool->fastMalloc(size);
        buffer_memory_type_index = pool->buffer_memory_type_index;
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
    return buffer;
}

void VkGraphAllocator::fastFree(ncnn::VkBufferMemory* buffer)
{
    pool->fastFree(buffer);
}

ncnn::VkImageMemory* VkGraphAllocator::fastMalloc(int, int, int, size_t, int)
{
    return nullptr;
}

void VkGraphAllocator::fastFree(ncnn::VkImageMemory*)
{
}

void VkGraphAllocator::clear()
{
    mutex.lock();
    pool->clear();
    preparation_physical_size = 0;
    reserved_compute_size = 0;
    // Keep a previously sealed arena sealed until an explicit re-reservation.
    pool->set_graph_mode(!reserved);
    mutex.unlock();
}

bool VkGraphAllocator::reserve(uint64_t bytes)
{
    mutex.lock();

    if (reserved && bytes <= reserved_compute_size)
    {
        mutex.unlock();
        return true;
    }

    if (!reserved)
        preparation_physical_size = pool->physical_bytes();

    reserved_compute_size = 0;
    pool->trim_free_blocks(bytes);
    preparation_physical_size = std::min(preparation_physical_size, pool->physical_bytes());
    pool->set_graph_mode(true);

    ncnn::VkBufferMemory* warm = nullptr;
    try
    {
        if (bytes != 0)
            warm = pool->fastMalloc(static_cast<size_t>(bytes));
        if (warm)
            pool->fastFree(warm);
    }
    catch (...)
    {
        pool->set_graph_mode(false);
        mutex.unlock();
        return false;
    }

    pool->set_graph_mode(false);
    if (bytes != 0 && !warm)
    {
        mutex.unlock();
        return false;
    }

    reserved_compute_size = bytes;
    reserved = true;
    buffer_memory_type_index = pool->buffer_memory_type_index;
    mutex.unlock();
    return true;
}

VulkanGraphArenaSize VkGraphAllocator::physical_size() const
{
    mutex.lock();
    const uint64_t total = pool->physical_bytes();
    const VulkanGraphArenaSize result = {reserved ? preparation_physical_size : total, total};
    mutex.unlock();
    return result;
}

bool VkGraphAllocator::sealed() const
{
    mutex.lock();
    const bool result = reserved;
    mutex.unlock();
    return result;
}

// --- VkStagingAllocator ------------------------------------------------------

VkStagingAllocator::VkStagingAllocator(const ncnn::VulkanDevice* device, uint64_t _cache_limit)
    : ncnn::VkStagingAllocator(device),
      cache_limit(_cache_limit)
{
}

ncnn::VkBufferMemory* VkStagingAllocator::fastMalloc(size_t size)
{
    ncnn::VkBufferMemory* buffer = ncnn::VkStagingAllocator::fastMalloc(size);
    if (!buffer)
        throw std::bad_alloc();

    for (size_t i = 0; i < cached_count; ++i)
    {
        if (cached_buffers[i].buffer != buffer)
            continue;

        cached_size -= cached_buffers[i].allocation_size;
        cached_buffers[i] = cached_buffers[--cached_count];
        cached_buffers[cached_count] = CachedBuffer{};
        return buffer;
    }

    return buffer;
}

void VkStagingAllocator::fastFree(ncnn::VkBufferMemory* buffer)
{
    if (!buffer)
        return;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(vkdev->vkdevice(), buffer->buffer, &req);
    const uint64_t alloc_size = req.size;

    if (cached_count == cached_buffers.size() || alloc_size > cache_limit - cached_size)
        clear();

    try
    {
        ncnn::VkStagingAllocator::fastFree(buffer);
    }
    catch (...)
    {
        // Safe fallback when ncnn's std::list insertion throws during noexcept teardown.
        if (buffer->mapped_ptr)
            vkUnmapMemory(vkdev->vkdevice(), buffer->memory);
        vkDestroyBuffer(vkdev->vkdevice(), buffer->buffer, nullptr);
        vkFreeMemory(vkdev->vkdevice(), buffer->memory, nullptr);
        delete buffer;
        return;
    }

    if (alloc_size > cache_limit)
    {
        clear();
        return;
    }

    cached_buffers[cached_count++] = {buffer, alloc_size};
    cached_size += alloc_size;
}

void VkStagingAllocator::clear()
{
    ncnn::VkStagingAllocator::clear();
    cached_buffers.fill(CachedBuffer{});
    cached_count = 0;
    cached_size = 0;
}

} // namespace moe
} // namespace ncnn
