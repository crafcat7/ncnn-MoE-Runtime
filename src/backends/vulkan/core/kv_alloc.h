#ifndef NCNN_MOE_BACKENDS_VULKAN_CORE_KV_ALLOC_H
#define NCNN_MOE_BACKENDS_VULKAN_CORE_KV_ALLOC_H

#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/platform.h"

#if NCNN_MOE_WITH_VULKAN
#include <allocator.h>
#include <gpu.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

class VkWeightAllocator;

// Device-local allocator for KV rings and persistent CM2 scratch with
// cooperative VRAM reclamation on allocation failure.
class VkKvAllocator final : public ncnn::VkAllocator
{
public:
    typedef uint64_t (*ReclaimFunc)(uint64_t target, void* userdata);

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

    NCNN_MOE_NODISCARD uint64_t add_reclaimer(ReclaimFunc fn, void* userdata);
    void remove_reclaimer(uint64_t id) noexcept;
    uint64_t reclaim(uint64_t target) noexcept;
    NCNN_MOE_NODISCARD VkPoolUsage usage() const;

private:
    struct Reclaimer
    {
        uint64_t id;
        ReclaimFunc fn;
        void* userdata;
    };

    std::unique_ptr<VkWeightAllocator> pool;
    Mutex lock;
    ConditionVariable cv;
    uint64_t next_id = 1;
    size_t active = 0;
    std::vector<Reclaimer> reclaimers;
};

} // namespace moe
} // namespace ncnn
#endif // NCNN_MOE_WITH_VULKAN

#endif // NCNN_MOE_BACKENDS_VULKAN_CORE_KV_ALLOC_H
