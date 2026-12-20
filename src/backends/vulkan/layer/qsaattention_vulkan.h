#ifndef NCNN_MOE_QSAATTENTION_VULKAN_H
#define NCNN_MOE_QSAATTENTION_VULKAN_H

#include "graph/layerplan.h"
#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/compat.h"

#if NCNN_MOE_WITH_VULKAN
#include <mat.h>
namespace ncnn {
class VkCompute;
class Option;
} // namespace ncnn
#endif

#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

class WeightStore;
class VulkanContext;
struct LayerCache;
struct QsaSnapshotLayout;
struct VkWorkspace;

// Device-authoritative QSA state. Odd-width KV rows use FP32 words.
// QSA raw keys are rounded to BF16 before block averaging.
class QsaCache_vulkan
{
public:
#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD static std::shared_ptr<QsaCache_vulkan> create(const std::shared_ptr<VulkanContext>& context,
                                                                      const AttentionBlockPlan& plan, uint64_t tokens);
    // Complete the raw transfer before the caller releases session ownership.
    NCNN_MOE_NODISCARD bool download(const QsaSnapshotLayout& layout, uint8_t* dst) const;
    std::shared_ptr<VulkanContext> context;
    ncnn::VkMat keys;
    ncnn::VkMat values;
    ncnn::VkMat index_raw;
    ncnn::VkMat pooled_keys;
    uint32_t capacity = 0;
    uint32_t columns = 0;
    uint32_t compression_ratio = 0;
    uint32_t pooled_blocks = 0;
    DType dtype = DType::Float32;
#endif
    NCNN_MOE_NODISCARD uint64_t allocated_bytes() const noexcept;
    void rollback(uint32_t target_tokens) noexcept;
};

class QsaAttentionWork_vulkan
{
public:
    QsaAttentionWork_vulkan() = default;
    QsaAttentionWork_vulkan(QsaAttentionWork_vulkan&&) = default;
    NCNN_MOE_NODISCARD bool commit();
#if NCNN_MOE_WITH_VULKAN
    // A split prefill can release scratch after the attention fence.
    void release_scratch() noexcept
    { storage.clear(); }
#endif
    void reset() noexcept;

private:
    friend class QsaAttention_vulkan;
#if NCNN_MOE_WITH_VULKAN
    // Deferred Decode can publish before its wait. Keep both owners until reset.
    LayerCache* target = nullptr;
    std::shared_ptr<QsaCache_vulkan> original;
    std::shared_ptr<QsaCache_vulkan> grown;
    std::vector<ncnn::VkMat> storage;
    uint64_t start_position = 0;
    uint64_t dispatches = 0;
    uint32_t previous_tokens = 0;
    uint32_t rows = 0;
    uint32_t pooled_blocks = 0;
#endif
};

class QsaAttention_vulkan
{
public:
    ~QsaAttention_vulkan();
    NCNN_MOE_NODISCARD static std::shared_ptr<QsaAttention_vulkan> create(const WeightStore& weights,
                                                                          const AttentionBlockPlan& plan,
                                                                          uint32_t device_index,
                                                                          const VulkanRuntimePtr& runtime,
                                                                          uint64_t optimization_flags);
    // Shape-only query for independent FP32 record buffers, in allocation
    // order. Rows are included; context_tokens is a capacity upper bound.
    // Persistent cache storage and the logical output are excluded.
    NCNN_MOE_NODISCARD static std::vector<uint64_t> scratch_elements(const AttentionBlockPlan& plan,
                                                                     uint32_t hidden_size,
                                                                     uint32_t rows,
                                                                     uint32_t context_tokens, bool packed = false);
#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
    NCNN_MOE_NODISCARD uint32_t fused_columns() const noexcept;
    NCNN_MOE_NODISCARD bool uses_paired_cache() const noexcept;
    // Caller owns the context command lock and retains work until fence wait.
    // Input/output are row-major FP32 device activations. No CPU fallback or
    // implicit cache promotion is performed. Transactions and sliding QSA are
    // rejected because the established QSA contract retains the full prefix.
    NCNN_MOE_NODISCARD bool record_forward(const ncnn::VkMat& input,
                                           LayerCache& cache,
                                           uint64_t position_offset,
                                           ncnn::VkMat& output,
                                           ncnn::VkCompute& command,
                                           QsaAttentionWork_vulkan& work,
                                           Span<const int64_t> mrope_positions = {},
                                           VkWorkspace* scratch = nullptr) const;
#endif

private:
    QsaAttention_vulkan();
    class Implementation;
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif
