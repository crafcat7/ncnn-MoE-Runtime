#ifndef NCNN_MOE_MEMORYPLAN_H
#define NCNN_MOE_MEMORYPLAN_H

#include "ncnn/moe/option.h"
#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/result.h"
#include "resourceplan.h"
#include "graphmemory.h"

#include <cstdint>
#include <map>
#include <vector>

namespace ncnn {
namespace moe {

// Ordinary prefill produces at most one logits row. Full projections and
// execution that bypasses resident segments need their own admission.
enum class PrefillMode
{
    LastLogits,
    AllLogits,
    Unpacked
};

struct WorkspaceBudget
{
    uint32_t device_index = 0;
    uint32_t peak_rows = 0;
    uint32_t logits_rows = 0;
    // One resident device. The normal path uses fixed + dynamic together.
    // The layer-at-a-time fallback needs no fixed allocation.
    uint64_t fixed_bytes = 0;
    uint64_t dynamic_bytes = 0;
    uint64_t fallback_bytes = 0;
};

struct GraphMemoryRequest
{
    uint32_t device_index;
    GpuResourceRequest size;
};

// Only the planner writes these arrays. A published budget never borrows
// them, so growth can reuse their capacity while readers inspect the old plan.
struct GraphMemoryScratch
{
    std::vector<GraphMemoryBuffer> buffers;
    std::vector<GraphMemoryAllocation> allocations;
    std::vector<uint64_t> attention;
    std::vector<GraphMemoryRequest> requests;
};

struct ModelGraphMemoryPlan
{
    WorkspaceBudget packed;
    uint32_t prefill_rows = 0;
    uint32_t sequence_count = 1;
    uint32_t context_tokens = 0;
    // Additional context covered by the same arena for a single row only.
    uint32_t decode_tokens = 0;
    // Host-visible final logits have their own per-workspace double buffer.
    // These bounds are independent of device-local activation arena peaks.
    uint64_t host_output_slot_size = 0;
    uint64_t host_output_workspace_size = 0;
    GraphMemoryPlan prefill;
    // Empty when a single sequence shares the one-row prefill layout.
    GraphMemoryPlan decode;
    std::vector<GraphMemoryDevice> session_state;
    // Per-session bytes already included in session_state but backed by the KV pool.
    std::map<uint32_t, uint64_t> kv_state;

    // Per-session demand by device, shared by admission and diagnostics.
    void requests(uint32_t sessions, std::vector<GraphMemoryRequest>& out) const;
};

struct ModelMemoryPlan
{
    ExpertMemoryMode requested_mode = ExpertMemoryMode::Auto;
    ExpertMemoryMode selected_mode = ExpertMemoryMode::Eager;
    // Static Expert placement resolved from LoadOption::expert_host_layers. Main
    // layers below expert_host_layers keep their routed Experts on the host;
    // only the remaining layers feed the GPU Expert cache and resident plans.
    uint32_t expert_host_layers = 0;
    uint32_t expert_gpu_layers = 0;
    uint64_t physical_memory_size = 0;
    uint64_t host_memory_budget = 0;
    uint64_t estimated_dense_size = 0;
    uint64_t estimated_mapped_dense_size = 0;
    uint64_t estimated_vulkan_dense_host_release_size = 0;
    uint64_t estimated_expert_size = 0;
    uint64_t estimated_gpu_expert_size = 0;
    uint64_t estimated_host_expert_size = 0;
    uint64_t estimated_cpu_packed_expert_size = 0;
    uint64_t estimated_expert_resident_size = 0;
    uint64_t expert_pair_size = 0;
    uint64_t expert_pair_resident_size = 0;
    uint64_t minimum_active_expert_size = 0;
    uint64_t expert_cache_size = 0;
    uint64_t available_memory_size = 0;
    std::vector<GpuResourcePlan> gpu_devices;
};

struct LoadOption;
struct MappedExpert;

// Capacity of one contiguous FP32 output slot, including host-buffer padding.
// Shared by graph planning and standalone Vulkan graph execution clients.
NCNN_MOE_NODISCARD Result<uint64_t> plan_host_output_slot_size(uint64_t rows, uint32_t columns);

// The loader normalizes the descriptor against mapped weights before planning.
// Only reclaimable host copies of Vulkan weights count toward cache capacity.
NCNN_MOE_NODISCARD Result<ModelMemoryPlan> plan_model_memory(const MoeModelDescriptor& descriptor, const LoadOption& opt, uint64_t physical_memory_size,
                                                             bool use_vulkan_dense = false,
                                                             uint64_t available_memory_size = 0,
                                                             const WeightMapping* weights = nullptr,
                                                             bool use_vulkan_attention = false, Span<MappedExpert> experts = {});

// Settle the initial cache credit after optional Vulkan operators are created.
NCNN_MOE_NODISCARD Result<void> finalize_model_memory_plan(ModelMemoryPlan& plan, const LoadOption& opt,
                                                           uint64_t released_dense_host_size);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MEMORYPLAN_H
