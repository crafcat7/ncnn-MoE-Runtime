#include "graphmemory.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <string>
#include <utility>

namespace ncnn {
namespace moe {

struct FreeRange
{
    uint64_t offset;
    uint64_t size;
};

static bool graph_memory_align(uint64_t offset, uint64_t alignment, uint64_t& aligned) noexcept
{
    const uint64_t mask = alignment - 1;
    if (offset > UINT64_MAX - mask) return false;
    aligned = (offset + mask) & ~mask;
    return true;
}

// Only live, nonempty allocations reach this point. At most the two
// neighbours of the returned interval can touch it.
static void graph_memory_free(std::vector<FreeRange>& holes, uint64_t offset, uint64_t size)
{
    auto next = std::lower_bound(holes.begin(), holes.end(), offset, [](const FreeRange& hole, uint64_t pos) {
        return hole.offset < pos;
    });
    const bool right = next != holes.end() && offset + size == next->offset;
    if (next != holes.begin() && next[-1].offset + next[-1].size == offset)
    {
        auto& left = next[-1];
        left.size += size;
        if (right)
        {
            left.size += next->size;
            holes.erase(next);
        }
    }
    else if (right)
    {
        next->offset = offset;
        next->size += size;
    }
    else
        holes.insert(next, {offset, size});
}

static Result<uint64_t> graph_memory_allocate(std::vector<FreeRange>& holes, uint64_t& peak,
                                              const GraphMemoryBuffer& buffer)
{
    auto best = holes.end();
    uint64_t offset = 0;
    for (auto it = holes.begin(); it != holes.end(); ++it)
    {
        // Holes are address ordered. Keep the lower address on a size tie.
        if (it->size < buffer.size || (best != holes.end() && it->size >= best->size)) continue;
        uint64_t aligned = 0;
        if (!graph_memory_align(it->offset, buffer.alignment, aligned)
            || aligned - it->offset > it->size - buffer.size)
            continue;
        best = it;
        offset = aligned;
        if (it->size == buffer.size) break;
    }
    if (best != holes.end())
    {
        const uint64_t end = offset + buffer.size;
        const uint64_t rest = best->offset + best->size - end;
        if (offset != best->offset)
        {
            best->size = offset - best->offset;
            if (rest) holes.insert(best + 1, {end, rest});
        }
        else if (rest)
            *best = {end, rest};
        else
            holes.erase(best);
        return offset;
    }

    // A free tail can grow in place even when no existing hole fits.
    uint64_t begin = peak;
    if (!holes.empty() && holes.back().offset + holes.back().size == peak)
    {
        begin = holes.back().offset;
        holes.pop_back();
    }
    if (!graph_memory_align(begin, buffer.alignment, offset) || buffer.size > UINT64_MAX - offset)
    {
        return Error{ErrorCode::InvalidArgument,
                     "graph memory offset overflow for buffer " + std::to_string(buffer.id)
                         + " on device " + std::to_string(buffer.device_index)};
    }
    if (offset > begin) holes.push_back({begin, offset - begin});
    peak = offset + buffer.size;
    return offset;
}

Result<GraphMemoryPlan> plan_graph_memory(Span<const GraphMemoryBuffer> buffers,
                                          Span<const GraphMemorySubmission> submissions)
{
    GraphMemoryPlan plan;
    auto& allocations = plan.allocations;
    allocations.resize(buffers.size());
    std::vector<size_t> order(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i)
    {
        const auto& buffer = buffers[i];
        if (buffer.first_node > buffer.last_node)
            return Error{ErrorCode::InvalidArgument, "graph memory lifetime ends before it begins for buffer " + std::to_string(buffer.id)};
        if (buffer.alignment == 0 || (buffer.alignment & (buffer.alignment - 1)) != 0)
            return Error{ErrorCode::InvalidArgument, "graph memory alignment must be a nonzero power of two for buffer " + std::to_string(buffer.id)};
        order[i] = i;
        allocations[i] = {buffer.id, buffer.device_index, 0, buffer.size, buffer.first_node, buffer.last_node};
    }

    const auto key = [&](size_t i) { return std::make_pair(buffers[i].device_index, buffers[i].id); };
    const auto by_id = [&](size_t a, size_t b) { return key(a) < key(b); };
    if (!std::is_sorted(order.begin(), order.end(), by_id))
        std::sort(order.begin(), order.end(), by_id);
    for (size_t i = 1; i < order.size(); ++i)
    {
        const auto id = key(order[i]);
        if (id == key(order[i - 1]))
            return Error{ErrorCode::InvalidArgument, "duplicate graph memory buffer " + std::to_string(id.second) + " on device " + std::to_string(id.first)};
    }

    if (!submissions.empty())
    {
        for (const auto& range : submissions)
            if (range.first_node > range.last_node)
                return Error{ErrorCode::InvalidArgument, "graph memory submission ends before it begins on device " + std::to_string(range.device_index)};
        const auto before = [](const GraphMemorySubmission& a, const GraphMemorySubmission& b) {
            return a.device_index != b.device_index ? a.device_index < b.device_index : a.first_node < b.first_node;
        };
        std::vector<GraphMemorySubmission> sorted;
        if (!std::is_sorted(submissions.begin(), submissions.end(), before))
        {
            sorted.assign(submissions.begin(), submissions.end());
            std::sort(sorted.begin(), sorted.end(), before);
            submissions = sorted;
        }
        for (size_t i = 1; i < submissions.size(); ++i)
            if (submissions[i].device_index == submissions[i - 1].device_index && submissions[i].first_node <= submissions[i - 1].last_node)
                return Error{ErrorCode::InvalidArgument, "graph memory submission ranges overlap on device " + std::to_string(submissions[i].device_index)};

        // Only the last submission starting at or before last use can extend it.
        for (auto& allocation : allocations)
        {
            const GraphMemorySubmission last = {allocation.device_index, allocation.last_node, 0};
            auto next = std::upper_bound(submissions.begin(), submissions.end(), last, before);
            if (next != submissions.begin() && next[-1].device_index == last.device_index)
                allocation.last_node = std::max(allocation.last_node, next[-1].last_node);
        }
    }

    std::sort(order.begin(), order.end(), [&](size_t left, size_t right) {
        const auto& a = buffers[left];
        const auto& b = buffers[right];
        if (a.device_index != b.device_index) return a.device_index < b.device_index;
        if (a.first_node != b.first_node) return a.first_node < b.first_node;
        return a.id < b.id;
    });

    // Each placement consumes one index and adds at most one live buffer.
    // The expiry heap fits in the consumed prefix of order.
    const auto later = [&](size_t left, size_t right) {
        const auto& a = allocations[left];
        const auto& b = allocations[right];
        return a.last_node != b.last_node ? a.last_node > b.last_node : a.offset > b.offset;
    };
    std::vector<FreeRange> holes;
    holes.reserve(std::min<size_t>(8, buffers.size()));
    for (size_t i = 0; i < order.size();)
    {
        const uint32_t device = buffers[order[i]].device_index;
        uint64_t peak = 0;
        size_t live = 0;
        holes.clear();
        do
        {
            const size_t index = order[i++];
            const auto& buffer = buffers[index];
            if (!buffer.size) continue;
            while (live && allocations[order[0]].last_node < buffer.first_node)
            {
                std::pop_heap(order.begin(), order.begin() + live, later);
                const auto& expired = allocations[order[--live]];
                graph_memory_free(holes, expired.offset, expired.size);
            }
            auto offset = graph_memory_allocate(holes, peak, buffer);
            if (!offset) return offset.error();
            allocations[index].offset = offset.value();
            order[live++] = index;
            std::push_heap(order.begin(), order.begin() + live, later);
        } while (i < order.size() && buffers[order[i]].device_index == device);
        plan.devices.push_back({device, peak});
    }
    return plan;
}

} // namespace moe
} // namespace ncnn
