#include "backends/vulkan/core/kv_alloc.h"

#if NCNN_MOE_WITH_VULKAN
#include "backends/vulkan/core/memory.h"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace ncnn {
namespace moe {

VkKvAllocator::VkKvAllocator(const ncnn::VulkanDevice* device, size_t block_size)
    : ncnn::VkAllocator(device),
      pool(std::unique_ptr<VkWeightAllocator>(new VkWeightAllocator(device, block_size)))
{
    // Keep device-local KV storage unmapped so decode never streams over BAR.
    mappable = false;
    coherent = false;
    cached = false;
}

VkKvAllocator::~VkKvAllocator()
{
}

ncnn::VkBufferMemory* VkKvAllocator::fastMalloc(size_t size)
{
    ncnn::VkBufferMemory* ptr = pool->fastMalloc(size);
    if (!ptr && size > 0)
    {
        const uint64_t need = std::max<uint64_t>(size, static_cast<uint64_t>(16) * 1024 * 1024);
        if (reclaim(need) > 0)
            ptr = pool->fastMalloc(size);
    }
    if (ptr && buffer_memory_type_index == UINT32_MAX)
        buffer_memory_type_index = pool->buffer_memory_type_index;
    return ptr;
}

void VkKvAllocator::fastFree(ncnn::VkBufferMemory* buffer)
{
    pool->fastFree(buffer);
}

ncnn::VkImageMemory* VkKvAllocator::fastMalloc(int, int, int, size_t, int)
{
    return nullptr;
}

void VkKvAllocator::fastFree(ncnn::VkImageMemory*)
{
}

void VkKvAllocator::clear()
{
    pool->clear();
}

VkPoolUsage VkKvAllocator::usage() const
{
    return pool->usage();
}

uint64_t VkKvAllocator::add_reclaimer(ReclaimFunc fn, void* userdata)
{
    if (!fn)
        return 0;
    lock.lock();
    uint64_t id = 0;
    try
    {
        id = next_id++;
        Reclaimer entry;
        entry.id = id;
        entry.fn = fn;
        entry.userdata = userdata;
        reclaimers.push_back(entry);
    }
    catch (...)
    {
        lock.unlock();
        throw;
    }
    lock.unlock();
    return id;
}

void VkKvAllocator::remove_reclaimer(uint64_t id) noexcept
{
    if (id == 0)
        return;
    lock.lock();
    size_t write = 0;
    for (size_t read = 0; read < reclaimers.size(); ++read)
    {
        if (reclaimers[read].id != id)
            reclaimers[write++] = reclaimers[read];
    }
    reclaimers.resize(write);
    while (active != 0)
        cv.wait(lock);
    lock.unlock();
}

uint64_t VkKvAllocator::reclaim(uint64_t target) noexcept
{
    uint64_t freed = pool ? pool->reclaim_empty() : 0;
    if (target != 0 && freed >= target)
        return freed;

    // Avoid heap allocation on the common path of <= 8 registered pools.
    Reclaimer local[8];
    size_t local_n = 0;
    std::vector<Reclaimer> extra;
    lock.lock();
    if (reclaimers.empty())
    {
        lock.unlock();
        return freed;
    }
    try
    {
        ++active;
        if (reclaimers.size() <= 8)
        {
            for (size_t i = 0; i < reclaimers.size(); ++i)
                local[local_n++] = reclaimers[i];
        }
        else
        {
            extra.reserve(reclaimers.size());
            for (size_t i = 0; i < reclaimers.size(); ++i)
                extra.push_back(reclaimers[i]);
        }
    }
    catch (...)
    {
        --active;
        if (active == 0)
            cv.broadcast();
        lock.unlock();
        return freed;
    }
    lock.unlock();

    const Reclaimer* fns = extra.empty() ? local : &extra[0];
    const size_t n = extra.empty() ? local_n : extra.size();
    for (size_t i = 0; i < n; ++i)
    {
        if (target != 0 && freed >= target)
            break;
        const uint64_t rem = target != 0 ? target - freed : 0;
        try
        {
            freed += fns[i].fn(rem, fns[i].userdata);
        }
        catch (...)
        {
        }
    }

    lock.lock();
    --active;
    if (active == 0)
        cv.broadcast();
    lock.unlock();
    return freed;
}

} // namespace moe
} // namespace ncnn
#endif // NCNN_MOE_WITH_VULKAN
