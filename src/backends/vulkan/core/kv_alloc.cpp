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

VkKvAllocator::~VkKvAllocator() = default;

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

uint64_t VkKvAllocator::add_reclaimer(ReclaimFn fn)
{
    if (!fn)
        return 0;
    lock.lock();
    uint64_t id = 0;
    try
    {
        id = next_id++;
        reclaimers.push_back({id, std::move(fn)});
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
    std::unique_lock<std::mutex> guard(lock);
    reclaimers.erase(std::remove_if(reclaimers.begin(), reclaimers.end(),
                                    [id](const Reclaimer& entry) { return entry.id == id; }),
                     reclaimers.end());
    cv.wait(guard, [this]() { return active == 0; });
}

uint64_t VkKvAllocator::reclaim(uint64_t target) noexcept
{
    uint64_t freed = pool ? pool->reclaim_empty() : 0;
    if (target != 0 && freed >= target)
        return freed;

    // Avoid heap allocation on the common path of <= 8 registered pools.
    std::array<ReclaimFn, 8> local;
    size_t local_n = 0;
    std::vector<ReclaimFn> extra;
    lock.lock();
    if (reclaimers.empty())
    {
        lock.unlock();
        return freed;
    }
    try
    {
        ++active;
        if (reclaimers.size() <= local.size())
        {
            for (const Reclaimer& entry : reclaimers)
                local[local_n++] = entry.fn;
        }
        else
        {
            extra.reserve(reclaimers.size());
            for (const Reclaimer& entry : reclaimers)
                extra.push_back(entry.fn);
        }
    }
    catch (...)
    {
        --active;
        if (active == 0)
            cv.notify_all();
        lock.unlock();
        return freed;
    }
    lock.unlock();

    const ReclaimFn* fns = extra.empty() ? local.data() : extra.data();
    const size_t n = extra.empty() ? local_n : extra.size();
    for (size_t i = 0; i < n; ++i)
    {
        if (target != 0 && freed >= target)
            break;
        const uint64_t rem = target != 0 ? target - freed : 0;
        try
        {
            freed += fns[i](rem);
        }
        catch (...)
        {
        }
    }

    lock.lock();
    --active;
    if (active == 0)
        cv.notify_all();
    lock.unlock();
    return freed;
}

} // namespace moe
} // namespace ncnn
#endif // NCNN_MOE_WITH_VULKAN
