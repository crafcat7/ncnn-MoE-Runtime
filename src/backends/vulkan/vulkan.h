#ifndef NCNN_MOE_VULKAN_H
#define NCNN_MOE_VULKAN_H

#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

inline uint64_t saturating_add_u64(uint64_t left, uint64_t right) noexcept
{
    return right > std::numeric_limits<uint64_t>::max() - left
               ? std::numeric_limits<uint64_t>::max()
               : left + right;
}

inline uint64_t saturating_multiply_u64(uint64_t left, uint64_t right) noexcept
{
    return left != 0 && right > std::numeric_limits<uint64_t>::max() / left
               ? std::numeric_limits<uint64_t>::max()
               : left * right;
}

// Opaque ownership token for one model/runtime Vulkan resource domain.
class VulkanRuntime;
typedef std::shared_ptr<VulkanRuntime> VulkanRuntimePtr;

// Last fixed workspace recording. A zero bound size indicates fallback.
struct VkWorkspaceUsage
{
    uint64_t planned_bytes = 0;
    uint64_t bound_bytes = 0;
    uint32_t fallback_fences = 0;
    uint64_t sdpa_reused_bytes = 0;
    uint32_t segments = 0;
    // Gated MoE records one layer per slot. Track simultaneous backing
    // separately from the largest single-layer layout.
    uint32_t moe_layers = 0;
    uint32_t moe_fallbacks = 0;
    uint64_t moe_peak_bytes = 0;
};

// One device-local pool. Suballocations are aligned ranges, not driver allocations.
struct VkPoolUsage
{
    uint64_t physical_bytes = 0;
    uint64_t preparation_bytes = 0;
    uint64_t reserved_compute_bytes = 0;
    uint64_t live_bytes = 0;
    uint64_t peak_live_bytes = 0;
    uint64_t largest_free_bytes = 0;
    uint64_t free_bytes = 0; // Non-retired ranges, excluding driver allocation padding.
    uint64_t suballocations = 0;
    uint64_t retired_bytes = 0;   // Still in physical_bytes, unavailable for placement.
    uint64_t reclaimed_bytes = 0; // Cumulative obsolete compute backing returned.
    uint64_t peak_physical_bytes = 0;
    uint64_t page_bytes = 0;
    uint64_t page_index_bytes = 0; // Host metadata for the active compute block.
    uint64_t page_padding_bytes = 0;
    uint64_t peak_page_padding_bytes = 0;
};

struct VulkanStatistics
{
    uint64_t dispatches = 0;
    uint64_t int4_dispatches = 0;
    uint64_t attention_blocks = 0;
    uint64_t compute_submissions = 0;
    uint64_t batch_uploads = 0;
    uint64_t batch_downloads = 0;
    uint64_t weight_upload_bytes = 0;
    uint64_t weight_transfer_submissions = 0;
    uint64_t resident_graph_submissions = 0;
    uint64_t attention_qkv_rope_fusions = 0;
    uint64_t attention_device_rope_fusions = 0;
    uint64_t attention_qkv_ring_fusions = 0;
    uint64_t attention_decode_sdpa_fusions = 0;
    uint64_t attention_cpu_fallbacks = 0;
    uint64_t shared_expert_swiglu_fusions = 0;
    uint64_t recurrent_fusions = 0;
    uint64_t recurrent_submissions = 0;
    uint64_t kv_ring_appends = 0;
    uint64_t kv_ring_resizes = 0;
    uint64_t kv_ring_wrapped_views = 0;
};

NCNN_MOE_NODISCARD uint32_t get_gpu_count() noexcept;
NCNN_MOE_NODISCARD uint32_t get_default_gpu_index() noexcept;
NCNN_MOE_NODISCARD std::vector<GpuInfo> get_gpu_infos();
NCNN_MOE_NODISCARD uint64_t get_vulkan_dispatches(const VulkanRuntimePtr& runtime) noexcept;
NCNN_MOE_NODISCARD VulkanStatistics get_vulkan_statistics(const VulkanRuntimePtr& runtime) noexcept;
NCNN_MOE_NODISCARD VulkanRuntimePtr create_vulkan_runtime();

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_VULKAN_H
