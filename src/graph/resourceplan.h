#ifndef NCNN_MOE_RESOURCEPLAN_H
#define NCNN_MOE_RESOURCEPLAN_H

#include "ncnn/moe/platform.h"
#include <cstdint>

namespace ncnn {
namespace moe {

struct GpuResourceSnapshot
{
    uint32_t device_index;
    uint64_t heap_budget;
    uint64_t heap_usage;
};

struct GpuResourceRequest
{
    uint64_t persistent_size;
    uint64_t session_state_size;
    uint64_t workspace_size;

    // Sessions share weights but need separate state and workspace.
    NCNN_MOE_NODISCARD bool get_execution_size(uint32_t num_sessions, uint64_t& size) const noexcept;
};

struct GpuExecutionBudget
{
    uint64_t total;
    uint64_t additional;
};

struct GpuResourcePlan
{
    GpuResourcePlan(GpuResourceSnapshot initial, uint32_t num_sessions, uint64_t cache_reserve = 0) noexcept;

    // The initial heap limits the full plan. The live heap limits new allocations.
    NCNN_MOE_NODISCARD bool get_budget(GpuResourceSnapshot live, uint64_t persistent_size,
                                       uint64_t pending_cache, GpuExecutionBudget& budget) const noexcept;
    NCNN_MOE_NODISCARD bool check_budget(GpuResourceSnapshot live, GpuResourceRequest request) const noexcept;
    void commit(GpuResourceRequest request) noexcept;

    NCNN_MOE_NODISCARD uint64_t execution_size() const noexcept;
    NCNN_MOE_NODISCARD uint64_t cache_capacity(GpuResourceSnapshot live, uint64_t entry_size,
                                               uint64_t total_size = UINT64_MAX) const noexcept;

    GpuResourceSnapshot initial;
    uint32_t num_sessions;
    uint64_t expert_cache_reserve;
    GpuResourceRequest reserved{};
    // Live heap usage already includes the allocated graph and state buffers.
    uint64_t allocated_execution_size = 0;
    // Direct compilation can limit growth relative to the initial heap usage.
    uint64_t usage_baseline = 0;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_RESOURCEPLAN_H
