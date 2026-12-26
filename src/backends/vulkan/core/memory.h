#ifndef NCNN_MOE_BACKENDS_VULKAN_CORE_MEMORY_H
#define NCNN_MOE_BACKENDS_VULKAN_CORE_MEMORY_H

#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/platform.h"

#include <algorithm>
#include <cstdint>

#if NCNN_MOE_WITH_VULKAN
#include <allocator.h>
#include <gpu.h>

#include <array>
#include <cstddef>
#include <list>
#include <memory>
#include <vector>
#endif

namespace ncnn {
namespace moe {

// Logical allocation granularity. Host mappings and file requests each
// have their own alignment. Never expose an adjacent slice as I/O padding.
constexpr uint64_t graph_page_size = 4096;

inline uint64_t align_page_size(uint64_t bytes, uint64_t alignment) noexcept
{
    const uint64_t mask = std::max(graph_page_size, alignment) - 1;
    return bytes > UINT64_MAX - mask ? UINT64_MAX : (bytes + mask) & ~mask;
}

// Small buffers share a page at device granularity.
inline uint64_t align_graph_size(uint64_t bytes, uint64_t alignment) noexcept
{
    if (bytes >= graph_page_size) return align_page_size(bytes, alignment);
    if (!alignment) return bytes;
    return (bytes + alignment - 1) & ~(alignment - 1);
}

#if NCNN_MOE_WITH_VULKAN
class VkPageIndex;

// The old empty blocks can be dropped before allocating the new contiguous range.
// All other blocks, including previous generations, count towards the peak.
struct VkGraphGrowth
{
    uint64_t current_bytes = 0;
    uint64_t required_bytes = 0;
    uint64_t new_block_bytes = 0; // Driver requirement before crediting empty blocks.
    uint64_t preparation_bytes = 0;
    uint64_t reserved_bytes = 0;
};

// Device-local buffer pool shared concurrently by transfer and compute queues.
// Uses its own mutex and never depends on the foreground command mutex.
class VkWeightAllocator : public ncnn::VkBlobAllocator
{
public:
    VkWeightAllocator(const ncnn::VulkanDevice* device, size_t block_size,
                      uint64_t physical_limit_bytes = 0);
    ~VkWeightAllocator() override;

    using ncnn::VkBlobAllocator::fastFree;
    using ncnn::VkBlobAllocator::fastMalloc;

    ncnn::VkBufferMemory* fastMalloc(size_t size) override;
    void fastFree(ncnn::VkBufferMemory* buffer) override;
    ncnn::VkImageMemory* fastMalloc(int, int, int, size_t, int) override;
    void fastFree(ncnn::VkImageMemory*) override;
    void clear() override;

    NCNN_MOE_NODISCARD uint64_t physical_bytes() const;
    NCNN_MOE_NODISCARD VkPoolUsage usage() const;
    NCNN_MOE_NODISCARD uint64_t physical_limit_rejections() const;

    void set_graph_mode(bool allow_growth);
    uint64_t reclaim_empty();

protected:
    NCNN_MOE_NODISCARD size_t block_count(VkBuffer buffer) const;

    // An expert admission can trade one eviction for a new slab under pressure.
    ncnn::VkBufferMemory* allocate(size_t size, ncnn::VkAllocator& owner, bool from_end, bool* deferred = nullptr);

private:
    friend class VkGraphAllocator;

    bool get_graph_growth(uint64_t bytes, VkGraphGrowth& growth) const;
    uint64_t preparation_bytes() const;
    void set_compute_block(ncnn::VkBufferMemory* buffer);

    // Graph scratch, state and growth use this pool's mutex.
    ncnn::VkBufferMemory* allocate_buffer_locked(size_t size, bool from_end, bool whole_block = false,
                                                 bool* deferred = nullptr);
    void free_buffer_locked(ncnn::VkBufferMemory* buffer);
    struct Allocation;

    struct Range
    {
        size_t offset;
        size_t size;
        Allocation* allocation;
    };

    struct Block
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        size_t capacity = 0;
        size_t index = 0;
        VkDeviceSize memory_size = 0;
        bool small = false;
        bool compute = false;
        bool retired = false;
        std::list<Range> free;
        std::list<Range> used;
        // Indexed allocations already own a span. Link their headers
        // directly for clear() and the last retired-block release.
        Allocation* active = nullptr;
        bool idle() const noexcept
        { return !active && used.empty(); }
    };

    const Block* find_free_block(uint64_t bytes) const;
    void release_block_locked(Block* block);
    uint64_t reclaim_empty_locked(const Block* keep = nullptr);

    struct Allocation : ncnn::VkBufferMemory
    {
        Block* block = nullptr;
        std::list<Range>::iterator range;
        Allocation* next = nullptr;
        Allocation* prev = nullptr;
        uint32_t span_id = 0;
        uint32_t padding = 0;
    };

    const size_t block_size;
    const size_t alignment;
    uint64_t physical_limit;
    uint64_t reclaimed_bytes = 0;
    uint64_t peak_physical_bytes = 0;

    uint64_t allocated_bytes = 0;
    uint64_t live_bytes = 0;
    uint64_t peak_live_bytes = 0;
    uint64_t suballocations = 0;
    uint64_t limit_rejections = 0;
    uint64_t failed_at = UINT64_MAX;
    bool retain_free_blocks = false;
    bool allow_physical_growth = true;

    mutable Mutex mutex;
    std::vector<std::unique_ptr<Block>> blocks;

    // Only the current sealed compute block accepts indexed allocations.
    uint64_t reserved_bytes = 0;
    Block* compute_block = nullptr;
    std::unique_ptr<VkPageIndex> page_index;
    uint64_t padding_bytes = 0, peak_padding_bytes = 0;

    // Reuse graph headers up to the high-water mark. Limit other pools to 4096.
    Allocation* spare_allocations = nullptr;
    std::list<Range> spare_ranges;
    size_t spare_alloc_count = 0;
};

// Stable per-context device-local arena. Grows during preparation, then seals
// after reserve() warms a single contiguous compute peak.
class VkGraphAllocator final : public ncnn::VkAllocator
{
public:
    explicit VkGraphAllocator(const ncnn::VulkanDevice* device);

    ncnn::VkBufferMemory* fastMalloc(size_t size) override;
    void fastFree(ncnn::VkBufferMemory* buffer) override;
    ncnn::VkImageMemory* fastMalloc(int, int, int, size_t, int) override;
    void fastFree(ncnn::VkImageMemory*) override;
    void clear() override;

    NCNN_MOE_NODISCARD bool get_growth(uint64_t bytes, VkGraphGrowth& result) const;
    // Return the committed compute bytes under the same lock as the reservation.
    NCNN_MOE_NODISCARD bool reserve(uint64_t bytes, uint64_t limit = UINT64_MAX, uint64_t* committed = nullptr);
    NCNN_MOE_NODISCARD VkPoolUsage usage() const;
    NCNN_MOE_NODISCARD bool sealed() const;
    NCNN_MOE_NODISCARD bool can_fit(size_t bytes) const;
    NCNN_MOE_NODISCARD ncnn::VkAllocator* state_allocator() noexcept
    { return &state; }

private:
    // A second entry to the same sealed pool. Long-lived state grows down
    // from the high end of a hole, scratch grows up from its low end.
    class StateAllocator final : public ncnn::VkAllocator
    {
    public:
        explicit StateAllocator(VkGraphAllocator& graph);
        ncnn::VkBufferMemory* fastMalloc(size_t size) override;
        void fastFree(ncnn::VkBufferMemory* buffer) override
        { graph.fastFree(buffer); }
        ncnn::VkImageMemory* fastMalloc(int, int, int, size_t, int) override
        { return nullptr; }
        void fastFree(ncnn::VkImageMemory*) override
        {
        }

    private:
        VkGraphAllocator& graph;
    };

    VkWeightAllocator pool;
    StateAllocator state;
};

// Bounded host-visible staging cache for serialized weight admissions.
// Throws std::bad_alloc on OOM so callers never dereference a null mapped_ptr.
class VkStagingAllocator final : public ncnn::VkWeightStagingAllocator
{
public:
    VkStagingAllocator(const ncnn::VulkanDevice* device, uint64_t cache_limit);
    ~VkStagingAllocator() override;

    using ncnn::VkWeightStagingAllocator::fastFree;
    using ncnn::VkWeightStagingAllocator::fastMalloc;

    ncnn::VkBufferMemory* fastMalloc(size_t size) override;
    void fastFree(ncnn::VkBufferMemory* buffer) override;
    void clear() override;

private:
    struct CachedBuffer
    {
        ncnn::VkBufferMemory* buffer;
        uint64_t allocation_size;
    };

    const uint64_t cache_limit;
    std::array<CachedBuffer, 32> cached_buffers{};
    size_t cached_count = 0;
    uint64_t cached_size = 0;
};

#endif // NCNN_MOE_WITH_VULKAN

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_BACKENDS_VULKAN_CORE_MEMORY_H
