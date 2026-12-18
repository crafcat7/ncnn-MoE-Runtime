#include "resourceplan.h"

#include <algorithm>

namespace ncnn {
namespace moe {

static uint64_t add_size(uint64_t a, uint64_t b) noexcept
{
    return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

static GpuResourceRequest combine_requests(GpuResourceRequest a, GpuResourceRequest b) noexcept
{
    return {add_size(a.persistent_size, b.persistent_size),
            add_size(a.session_state_size, b.session_state_size),
            std::max(a.workspace_size, b.workspace_size)};
}

bool GpuResourceRequest::get_execution_size(uint32_t num_sessions, uint64_t& size) const noexcept
{
    if (!num_sessions || session_state_size > UINT64_MAX - workspace_size)
        return false;

    const uint64_t session_size = session_state_size + workspace_size;
    if (session_size > UINT64_MAX / num_sessions)
        return false;

    size = session_size * num_sessions;
    return true;
}

GpuResourcePlan::GpuResourcePlan(GpuResourceSnapshot initial, uint32_t num_sessions, uint64_t cache_reserve) noexcept
    : initial(initial), num_sessions(std::max(1u, num_sessions)), expert_cache_reserve(cache_reserve)
{
}

uint64_t GpuResourcePlan::execution_size() const noexcept
{
    uint64_t size = 0;
    return reserved.get_execution_size(num_sessions, size) ? size : UINT64_MAX;
}

static uint64_t remaining(uint64_t budget, uint64_t used) noexcept
{
    return budget > used ? budget - used : 0;
}

bool GpuResourcePlan::get_budget(GpuResourceSnapshot live, uint64_t persistent_size,
                                 uint64_t pending_cache, GpuExecutionBudget& budget) const noexcept
{
    const uint64_t limit = std::min(initial.heap_budget, remaining(live.heap_budget, usage_baseline));
    const uint64_t usage = remaining(live.heap_usage, usage_baseline);
    if (initial.device_index != live.device_index || !limit || !num_sessions
        || initial.heap_usage > limit || usage > limit)
        return false;

    uint64_t total = limit - initial.heap_usage;
    uint64_t additional = limit - usage;
    if (reserved.persistent_size > total || persistent_size > total - reserved.persistent_size
        || persistent_size > additional)
        return false;

    total -= reserved.persistent_size + persistent_size;
    additional -= persistent_size;
    if (expert_cache_reserve > total || pending_cache > additional)
        return false;

    budget = {total - expert_cache_reserve, additional - pending_cache};
    return true;
}

bool GpuResourcePlan::check_budget(GpuResourceSnapshot live, GpuResourceRequest request) const noexcept
{
    GpuExecutionBudget budget;
    uint64_t size = 0;
    if (!get_budget(live, request.persistent_size, expert_cache_reserve, budget)
        || request.session_state_size > UINT64_MAX - reserved.session_state_size
        || !combine_requests(reserved, request).get_execution_size(num_sessions, size))
        return false;

    size = std::max(size, allocated_execution_size);
    return size <= budget.total && size - allocated_execution_size <= budget.additional;
}

void GpuResourcePlan::commit(GpuResourceRequest request) noexcept
{
    reserved = combine_requests(reserved, request);
}

uint64_t GpuResourcePlan::cache_capacity(GpuResourceSnapshot live, uint64_t entry_size, uint64_t total_size) const noexcept
{
    // Include the cache reservation in the capacity available after loading.
    GpuResourcePlan plan = *this;
    plan.expert_cache_reserve = 0;
    GpuExecutionBudget budget;
    if (!entry_size || !plan.get_budget(live, 0, 0, budget))
        return 0;

    const uint64_t size = std::max(execution_size(), allocated_execution_size);
    const uint64_t capacity = std::min({remaining(budget.total, size),
                                        remaining(budget.additional, size - allocated_execution_size), total_size});
    return capacity - capacity % entry_size;
}

} // namespace moe
} // namespace ncnn
