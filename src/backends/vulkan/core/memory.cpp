#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/pageindex.h"

#include <algorithm>
#include <limits>
#include <new>

namespace ncnn {
namespace moe {

static const size_t k_small_max = 256 * 1024;
static const size_t k_small_slab = 4 * 1024 * 1024;

static bool create_pool_buffer(const ncnn::VulkanDevice* vkdev, size_t target_cap, VkBuffer& out_buf)
{
    const uint32_t families[] = {
        vkdev->info.compute_queue_family_index(),
        vkdev->info.transfer_queue_family_index()};
    const bool concurrent = families[0] != families[1];

    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = target_cap;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    info.queueFamilyIndexCount = concurrent ? 2 : 0;
    info.pQueueFamilyIndices = concurrent ? families : nullptr;
    return vkCreateBuffer(vkdev->vkdevice(), &info, nullptr, &out_buf) == VK_SUCCESS;
}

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
    return allocate(size, *this, false);
}

ncnn::VkBufferMemory* VkWeightAllocator::allocate(size_t size, ncnn::VkAllocator& owner, bool from_end, bool* deferred)
{
    mutex.lock();
    ncnn::VkBufferMemory* result;
    try
    {
        result = allocate_buffer_locked(size, from_end, false, deferred);
        owner.buffer_memory_type_index = buffer_memory_type_index;
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
    return result;
}

ncnn::VkBufferMemory* VkWeightAllocator::allocate_buffer_locked(size_t size, bool from_end, bool whole_block,
                                                                bool* deferred)
{
    if (size == 0 || size > std::numeric_limits<size_t>::max() - alignment + 1)
        return nullptr;

    // Vulkan storage-buffer offset alignment is a power of two.
    const size_t aligned = (size + alignment - 1) & ~(alignment - 1);
    const bool use_index = page_index && !allow_physical_growth;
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

        // Acquire host bookkeeping before splitting. The page index and
        // the reusable allocation header must either both commit or neither.
        alloc->span_id = 0;
        size_t alloc_size = aligned;
        if (use_index)
        {
            alloc->span_id = page_index->allocate(aligned, from_end);
            if (!alloc->span_id)
            {
                alloc->next = spare_allocations;
                spare_allocations = alloc.release();
                ++spare_alloc_count;
                return static_cast<ncnn::VkBufferMemory*>(nullptr);
            }
            alloc_size = page_index->size(alloc->span_id);
            alloc->padding = static_cast<uint32_t>(alloc_size - aligned);
            padding_bytes += alloc->padding;
            peak_padding_bytes = std::max(peak_padding_bytes, padding_bytes);
            alloc->offset = page_index->offset(alloc->span_id);
            alloc->prev = nullptr;
            alloc->next = block.active;
            if (block.active) block.active->prev = alloc.get();
            block.active = alloc.get();
        }
        else if (range->size == aligned)
        {
            alloc->offset = range->offset;
            block.used.splice(block.used.end(), block.free, range);
            alloc->range = range;
            range->allocation = alloc.get();
        }
        else
        {
            alloc->offset = range->offset;
            // Acquire the list node before mutating free ranges for strong exception safety.
            if (!spare_ranges.empty())
            {
                auto reused = spare_ranges.begin();
                *reused = {alloc->offset, alloc_size};
                block.used.splice(block.used.end(), spare_ranges, reused);
            }
            else
            {
                block.used.push_back({alloc->offset, alloc_size});
            }

            alloc->range = std::prev(block.used.end());
            alloc->range->allocation = alloc.get();
            range->offset += aligned;
            range->size -= aligned;
        }

        alloc->buffer = block.buffer;
        // Shader ranges and readbacks must not include page padding.
        alloc->capacity = aligned;
        alloc->memory = block.memory;
        alloc->mapped_ptr = nullptr;
        alloc->memory_type_index = buffer_memory_type_index;
        alloc->access_flags = 0;
        alloc->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        alloc->refcount = 0;
        alloc->block = &block;
        live_bytes += alloc_size;
        // Graph preparation and the synthetic reserve() allocation are
        // outside execution. Count ordinary pools and sealed graphs only.
        if (!retain_free_blocks || !allow_physical_growth)
        {
            peak_live_bytes = std::max(peak_live_bytes, live_bytes);
            ++suballocations;
        }

        return static_cast<ncnn::VkBufferMemory*>(alloc.release());
    };

    if (use_index)
    {
        auto* result = take_range(*compute_block, compute_block->free.end());
        if (!result && limit_rejections != UINT64_MAX) ++limit_rejections;
        return result;
    }

    const bool use_classes = !retain_free_blocks && block_size > k_small_max * 4;
    const bool want_small = use_classes && aligned <= k_small_max;

    // Weight, KV and graph preparation allocations keep their existing policy.
    Block* best_blk = nullptr;
    std::list<Range>::iterator best_it;

    for (const auto& block : blocks)
    {
        if (block->retired || (use_classes && block->small != want_small))
            continue;
        if (whole_block && !block->idle()) continue;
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

    if (best_blk) return take_range(*best_blk, best_it);

    if (!allow_physical_growth)
    {
        if (limit_rejections != UINT64_MAX) ++limit_rejections;
        return nullptr;
    }

    // After a device allocation failed, try one matching eviction before
    // growing the same pool again. A retry always permits physical growth.
    if (deferred && allocated_bytes >= failed_at)
    {
        failed_at = UINT64_MAX;
        *deferred = true;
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
        // A graph needs the whole block. Other pools can retry at the aligned
        // request size, but neither can fit below that minimum.
        if (rem < (retain_free_blocks ? cap : aligned))
        {
            if (limit_rejections != UINT64_MAX) ++limit_rejections;
            return nullptr;
        }
        if (!retain_free_blocks && cap > aligned)
        {
            const size_t step = want_small ? std::max<size_t>(alignment, 64 * 1024) : aligned;
            cap = std::max(aligned, static_cast<size_t>((rem / step) * step));
        }
    }

    // Only query the heap when a bounded pool needs a new slab. Leave
    // room for KV growth and still try the requested size on a stale budget.
    if (physical_limit && !retain_free_blocks && cap > aligned && vkdev->info.support_VK_EXT_memory_budget())
    {
        const uint32_t budget = vkdev->get_heap_budget();
        const uint32_t used = vkdev->get_heap_usage();
        const uint64_t free_bytes = static_cast<uint64_t>(budget - std::min(budget, used)) << 20;
        if (used && free_bytes < 2 * static_cast<uint64_t>(cap))
        {
            if (deferred && free_bytes < aligned)
            {
                *deferred = true;
                return nullptr;
            }
            cap = std::max(aligned, static_cast<size_t>(free_bytes / 2 / aligned) * aligned);
        }
    }

    auto try_alloc_block = [&](size_t target_cap, VkBuffer& out_buf, VkDeviceMemory& out_mem, VkDeviceSize& out_size) {
        if (!create_pool_buffer(vkdev, target_cap, out_buf))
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
        if (out_mem == VK_NULL_HANDLE && reclaim_empty_locked())
            out_mem = allocate_memory(req.size, buffer_memory_type_index);
        if (out_mem == VK_NULL_HANDLE && target_cap == aligned && physical_limit && !retain_free_blocks)
            failed_at = allocated_bytes;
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
            return nullptr;
        }
        block->capacity = aligned;
    }

    try
    {
        block->free.push_back({0, block->capacity});
        block->index = blocks.size();
        blocks.push_back(std::move(block));
        allocated_bytes += blocks.back()->memory_size;
        peak_physical_bytes = std::max(peak_physical_bytes, allocated_bytes);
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

    return take_range(*blocks.back(), blocks.back()->free.begin());
}

void VkWeightAllocator::fastFree(ncnn::VkBufferMemory* buffer)
{
    mutex.lock();
    free_buffer_locked(buffer);
    mutex.unlock();
}

void VkWeightAllocator::free_buffer_locked(ncnn::VkBufferMemory* buffer)
{
    if (!buffer) return;
    auto* alloc = static_cast<Allocation*>(buffer);
    Block* block = alloc->block;

    if (!block)
    {
        // Disarmed by clear(); destroy the detached header safely.
        delete alloc;
        return;
    }

    const size_t spare_cap = retain_free_blocks ? SIZE_MAX : 4096;
    if (alloc->span_id)
    {
        // A retired block has no index and can only drain. A late fence or
        // readback must never return its span to the new generation.
        if (!block->retired) page_index->release(alloc->span_id);
        live_bytes -= alloc->capacity + alloc->padding;
        padding_bytes -= alloc->padding;
        if (alloc->prev)
            alloc->prev->next = alloc->next;
        else
            block->active = alloc->next;
        if (alloc->next) alloc->next->prev = alloc->prev;
    }
    else
    {
        auto cur = alloc->range;
        live_bytes -= cur->size;
        auto next = block->free.begin();
        while (next != block->free.end() && next->offset < buffer->offset) ++next;
        block->free.splice(next, block->used, cur);
        cur->allocation = nullptr;
        const auto merge = [&](std::list<Range>::iterator left, std::list<Range>::iterator right) {
            if (left->offset + left->size != right->offset) return;
            left->size += right->size;
            if (spare_ranges.size() < spare_cap)
                spare_ranges.splice(spare_ranges.end(), block->free, right);
            else
                block->free.erase(right);
        };
        if (next != block->free.end()) merge(cur, next);
        if (cur != block->free.begin()) merge(std::prev(cur), cur);
    }
    alloc->block = nullptr;
    alloc->range = {};

    if (spare_alloc_count < spare_cap)
    {
        alloc->next = spare_allocations;
        spare_allocations = alloc;
        ++spare_alloc_count;
    }
    else
    {
        delete alloc;
    }

    if (block->idle())
    {
        if (block->retired)
            release_block_locked(block);
        else if (!retain_free_blocks)
        {
            // Retain at most one warm block per size class.
            const size_t max_warm = block->small ? std::min<size_t>(block_size, k_small_slab) : block_size;
            if (block->capacity > max_warm || std::any_of(blocks.begin(), blocks.end(), [&](const std::unique_ptr<Block>& other) {
                    return other.get() != block && other->small == block->small && other->idle();
                }))
                release_block_locked(block);
        }
    }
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
        for (auto* alloc = block->active; alloc; alloc = alloc->next)
            alloc->block = nullptr;
        for (const auto& range : block->used)
        {
            range.allocation->block = nullptr;
            range.allocation->range = {};
        }

        vkDestroyBuffer(vkdev->vkdevice(), block->buffer, nullptr);
        vkFreeMemory(vkdev->vkdevice(), block->memory, nullptr);
    }

    blocks.clear();
    page_index.reset();
    compute_block = nullptr;
    reserved_bytes = padding_bytes = peak_padding_bytes = 0;

    while (spare_allocations)
    {
        Allocation* next = spare_allocations->next;
        delete spare_allocations;
        spare_allocations = next;
    }

    spare_ranges.clear();
    spare_alloc_count = 0;
    live_bytes = peak_live_bytes = suballocations = 0;
    allocated_bytes = peak_physical_bytes = reclaimed_bytes = 0;
    failed_at = UINT64_MAX;
    mutex.unlock();
}

uint64_t VkWeightAllocator::physical_bytes() const
{
    mutex.lock();
    const uint64_t result = allocated_bytes;
    mutex.unlock();
    return result;
}

VkPoolUsage VkWeightAllocator::usage() const
{
    VkPoolUsage result;
    mutex.lock();
    result.physical_bytes = allocated_bytes;
    result.reserved_compute_bytes = reserved_bytes;
    result.live_bytes = live_bytes;
    result.peak_live_bytes = std::max(live_bytes, peak_live_bytes);
    result.suballocations = suballocations;
    result.peak_physical_bytes = peak_physical_bytes;
    result.reclaimed_bytes = reclaimed_bytes;
    if (page_index)
    {
        result.page_bytes = std::max<uint64_t>(graph_page_size, alignment);
        result.page_index_bytes = page_index->metadata_size();
        result.page_padding_bytes = padding_bytes;
        result.peak_page_padding_bytes = peak_padding_bytes;
        page_index->get_free_size(result.free_bytes, result.largest_free_bytes);
    }
    for (const auto& block : blocks)
    {
        if (retain_free_blocks && !block->compute)
            result.preparation_bytes += block->memory_size;
        if (block->retired)
        {
            result.retired_bytes += block->memory_size;
            continue;
        }
        // Preparation holes cannot serve sealed graph requests.
        if (page_index && !allow_physical_growth) continue;
        for (const auto& range : block->free)
        {
            result.largest_free_bytes = std::max<uint64_t>(result.largest_free_bytes, range.size);
            result.free_bytes += range.size;
        }
    }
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
    if (!allow_growth)
        peak_live_bytes = std::max(peak_live_bytes, live_bytes);
    mutex.unlock();
}

const VkWeightAllocator::Block* VkWeightAllocator::find_free_block(uint64_t bytes) const
{
    const Block* kept = nullptr;
    for (const auto& block : blocks)
        if (block->idle() && block->capacity >= bytes && (!kept || block->capacity < kept->capacity))
            kept = block.get();
    return kept;
}

bool VkWeightAllocator::get_graph_growth(uint64_t bytes, VkGraphGrowth& growth) const
{
    if (bytes > SIZE_MAX - alignment + 1)
        return false;
    const size_t aligned = (static_cast<size_t>(bytes) + alignment - 1) & ~(alignment - 1);
    growth.current_bytes = allocated_bytes;
    const Block* keep = find_free_block(aligned);
    const bool fits = keep || !bytes;
    for (const auto& block : blocks)
    {
        if (block->idle() && block.get() != keep)
            continue;
        growth.required_bytes += block->memory_size;
        if (!block->compute && !block->idle())
            growth.preparation_bytes += block->memory_size;
    }
    if (fits)
        return true;

    // Query the same buffer description as fastMalloc, without allocating memory.
    VkBuffer probe = VK_NULL_HANDLE;
    if (!create_pool_buffer(vkdev, std::max(block_size, aligned), probe))
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(vkdev->vkdevice(), probe, &req);
    vkDestroyBuffer(vkdev->vkdevice(), probe, nullptr);
    if (req.size > UINT64_MAX - growth.required_bytes)
        return false;
    growth.new_block_bytes = req.size;
    growth.required_bytes += req.size;
    return true;
}

// The graph mutex protects the private pool. Admission only needs the
// backing blocks, so leave the page and free range walks to usage().
uint64_t VkWeightAllocator::preparation_bytes() const
{
    uint64_t bytes = 0;
    for (const auto& block : blocks)
        if (!block->compute) bytes += block->memory_size;
    return bytes;
}

void VkWeightAllocator::set_compute_block(ncnn::VkBufferMemory* buffer)
{
    // The buffer pins an otherwise empty block. Build the index
    // before publishing it so host allocation failure is recoverable.
    Block* active = static_cast<Allocation*>(buffer)->block;
    // A reused preparation buffer can end in a partial page.
    const size_t page = std::max<size_t>(graph_page_size, alignment);
    std::unique_ptr<VkPageIndex> index(new VkPageIndex(active->capacity / page * page, alignment));
    active->compute = true;
    compute_block = active;
    page_index.swap(index);
    for (const auto& block : blocks)
        if (block->compute && block.get() != active)
            block->retired = true;
    (void)reclaim_empty_locked(active);
}

void VkWeightAllocator::release_block_locked(Block* block)
{
    if (block == compute_block)
    {
        page_index.reset();
        compute_block = nullptr;
    }
    vkDestroyBuffer(vkdev->vkdevice(), block->buffer, nullptr);
    vkFreeMemory(vkdev->vkdevice(), block->memory, nullptr);
    if (block->compute)
        reclaimed_bytes = saturating_add_u64(reclaimed_bytes, block->memory_size);
    allocated_bytes -= block->memory_size;
    if (allocated_bytes < failed_at)
        failed_at = UINT64_MAX;

    // Headers refer to stable Block addresses. The last reader of an old
    // generation can unlink it without searching or shifting the others.
    const size_t index = block->index;
    if (index + 1 != blocks.size())
    {
        blocks[index] = std::move(blocks.back());
        blocks[index]->index = index;
    }
    blocks.pop_back();
}

uint64_t VkWeightAllocator::reclaim_empty_locked(const Block* keep)
{
    uint64_t freed = 0;
    for (size_t i = 0; i < blocks.size();)
    {
        Block* block = blocks[i].get();
        if (!block->idle() || block == keep)
        {
            ++i;
            continue;
        }
        freed += block->memory_size;
        release_block_locked(block);
    }
    return freed;
}

size_t VkWeightAllocator::block_count(VkBuffer buffer) const
{
    size_t count = 0;
    mutex.lock();
    for (const auto& block : blocks)
    {
        if (block->buffer != buffer)
            continue;
        count = block->used.size();
        break;
    }
    mutex.unlock();
    return count;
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
      pool(device, 64 * 1024),
      state(*this)
{
    mappable = false;
    coherent = false;
    cached = false;
    pool.set_graph_mode(true);
}

VkGraphAllocator::StateAllocator::StateAllocator(VkGraphAllocator& owner)
    : ncnn::VkAllocator(owner.vkdev), graph(owner)
{
    mappable = coherent = cached = false;
}

ncnn::VkBufferMemory* VkGraphAllocator::StateAllocator::fastMalloc(size_t size)
{
    return graph.pool.allocate(size, *this, true);
}

ncnn::VkBufferMemory* VkGraphAllocator::fastMalloc(size_t size)
{
    return pool.allocate(size, *this, false);
}

void VkGraphAllocator::fastFree(ncnn::VkBufferMemory* buffer)
{
    pool.fastFree(buffer);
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
    pool.clear();
}

bool VkGraphAllocator::get_growth(uint64_t bytes, VkGraphGrowth& result) const
{
    bytes = align_page_size(bytes, pool.alignment);
    if (bytes >= SIZE_MAX) return false;
    pool.mutex.lock();
    result = {};
    result.reserved_bytes = pool.reserved_bytes;
    bool ok = true;
    if (!pool.allow_physical_growth && bytes <= pool.reserved_bytes)
    {
        result.required_bytes = result.current_bytes = pool.allocated_bytes;
        result.preparation_bytes = pool.preparation_bytes();
    }
    else
        ok = pool.get_graph_growth(bytes, result);
    pool.mutex.unlock();
    return ok;
}

bool VkGraphAllocator::reserve(uint64_t bytes, uint64_t limit, uint64_t* committed)
{
    bytes = align_page_size(bytes, pool.alignment);
    if (bytes >= SIZE_MAX || bytes > limit) return false;
    pool.mutex.lock();
    if (pool.allow_physical_growth || bytes > pool.reserved_bytes)
    {
        pool.reserved_bytes = 0;
        pool.physical_limit = limit;
        pool.reclaim_empty_locked(pool.find_free_block(bytes));
        pool.allow_physical_growth = true;
        ncnn::VkBufferMemory* buffer = nullptr;
        bool ok = !bytes;
        try
        {
            if (bytes)
                buffer = pool.allocate_buffer_locked(static_cast<size_t>(bytes), false, true);
            if (buffer)
            {
                pool.set_compute_block(buffer);
                ok = true;
            }
        }
        catch (...)
        {
            // The page index can fail to grow after the buffer was acquired.
            ok = false;
        }
        if (buffer) pool.free_buffer_locked(buffer);
        pool.allow_physical_growth = false;
        if (!ok)
        {
            pool.mutex.unlock();
            return false;
        }
        pool.peak_live_bytes = std::max(pool.peak_live_bytes, pool.live_bytes);
        pool.reserved_bytes = bytes;
        buffer_memory_type_index = pool.buffer_memory_type_index;
    }
    const bool fits = pool.allocated_bytes <= limit;
    if (fits && committed)
        *committed = std::max(bytes, pool.allocated_bytes - pool.preparation_bytes());
    pool.mutex.unlock();
    return fits;
}

VkPoolUsage VkGraphAllocator::usage() const
{
    return pool.usage();
}

bool VkGraphAllocator::can_fit(size_t bytes) const
{
    pool.mutex.lock();
    const bool fits = pool.page_index && pool.page_index->find_best_fit(bytes);
    pool.mutex.unlock();
    return fits;
}

bool VkGraphAllocator::sealed() const
{
    pool.mutex.lock();
    const bool result = !pool.allow_physical_growth;
    pool.mutex.unlock();
    return result;
}

// --- VkStagingAllocator ------------------------------------------------------

VkStagingAllocator::VkStagingAllocator(const ncnn::VulkanDevice* device, uint64_t _cache_limit)
    : ncnn::VkWeightStagingAllocator(device),
      cache_limit(_cache_limit)
{
}

VkStagingAllocator::~VkStagingAllocator()
{
    clear();
}

ncnn::VkBufferMemory* VkStagingAllocator::fastMalloc(size_t size)
{
    // Match ncnn's default 0.75 size ratio without a second free list.
    for (size_t i = 0; i < cached_count; ++i)
    {
        const CachedBuffer& slot = cached_buffers[i];
        ncnn::VkBufferMemory* buffer = slot.buffer;
        const size_t capacity = buffer->capacity;
        if (capacity < size || (static_cast<uint64_t>(capacity) * 3 >> 2) > size)
            continue;

        cached_size -= slot.allocation_size;
        cached_buffers[i] = cached_buffers[--cached_count];
        return buffer;
    }

    ncnn::VkBufferMemory* buffer = ncnn::VkWeightStagingAllocator::fastMalloc(size);
    if (!buffer)
        throw std::bad_alloc();
    return buffer;
}

void VkStagingAllocator::fastFree(ncnn::VkBufferMemory* buffer)
{
    if (!buffer)
        return;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(vkdev->vkdevice(), buffer->buffer, &req);
    if (cached_count == cached_buffers.size() || req.size > cache_limit - cached_size)
        clear();

    if (req.size > cache_limit)
    {
        ncnn::VkWeightStagingAllocator::fastFree(buffer);
        return;
    }

    cached_buffers[cached_count++] = {buffer, req.size};
    cached_size += req.size;
}

void VkStagingAllocator::clear()
{
    while (cached_count)
        ncnn::VkWeightStagingAllocator::fastFree(cached_buffers[--cached_count].buffer);
    cached_size = 0;
}

} // namespace moe
} // namespace ncnn
