#ifndef NCNN_MOE_BACKENDS_VULKAN_CORE_KV_ALLOC_H
#define NCNN_MOE_BACKENDS_VULKAN_CORE_KV_ALLOC_H

#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/platform.h"

#if NCNN_MOE_WITH_VULKAN
#include <allocator.h>
#include <gpu.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace ncnn {
namespace moe {

class VkWeightAllocator;

// Device-local allocator for KV rings and persistent CM2 scratch with
// cooperative VRAM reclamation on allocation failure.
class VkKvAllocator final : public ncnn::VkAllocator
{
public:
    using ReclaimFn = std::function<uint64_t(uint64_t target)>;

    explicit VkKvAllocator(const ncnn::VulkanDevice* device,
                           size_t block_size = 4 * 1024 * 1024);
    ~VkKvAllocator() override;

    using ncnn::VkAllocator::fastFree;
    using ncnn::VkAllocator::fastMalloc;

    ncnn::VkBufferMemory* fastMalloc(size_t size) override;
    void fastFree(ncnn::VkBufferMemory* buffer) override;
    ncnn::VkImageMemory* fastMalloc(int, int, int, size_t, int) override;
    void fastFree(ncnn::VkImageMemory*) override;
    void clear() override;

    NCNN_MOE_NODISCARD uint64_t add_reclaimer(ReclaimFn fn);
    void remove_reclaimer(uint64_t id) noexcept;
    uint64_t reclaim(uint64_t target) noexcept;

private:
    struct Reclaimer
    {
        uint64_t id = 0;
        ReclaimFn fn;
    };

    std::unique_ptr<VkWeightAllocator> pool;
    std::mutex lock;
    std::condition_variable cv;
    uint64_t next_id = 1;
    size_t active = 0;
    std::vector<Reclaimer> reclaimers;
};

} // namespace moe
} // namespace ncnn
#endif // NCNN_MOE_WITH_VULKAN

#endif // NCNN_MOE_BACKENDS_VULKAN_CORE_KV_ALLOC_H
