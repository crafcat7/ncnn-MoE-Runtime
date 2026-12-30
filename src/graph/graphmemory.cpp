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

struct GraphMemoryArena
{
    // Large graphs often have only a handful of disjoint gaps.
    FreeRange local[32];
    std::vector<FreeRange> storage;
    FreeRange* holes = local;
    FreeRange* last = local;
    FreeRange* limit = local + sizeof(local) / sizeof(local[0]);
    uint64_t peak = 0;

    void insert(FreeRange* pos, FreeRange range);
    void release(uint64_t offset, uint64_t size);
    Result<uint64_t> allocate(const GraphMemoryBuffer& buffer);
};

static bool graph_memory_align(uint64_t offset, uint64_t alignment, uint64_t& aligned) noexcept
{
    const uint64_t mask = alignment - 1;
    if (offset > UINT64_MAX - mask) return false;
    aligned = (offset + mask) & ~mask;
    return true;
}

void GraphMemoryArena::insert(FreeRange* pos, FreeRange range)
{
    if (last == limit)
    {
        const size_t size = last - holes;
        const size_t index = pos - holes;
        const bool spill = storage.empty();
        storage.resize(size * 2);
        if (spill) std::copy(local, local + size, storage.begin());
        holes = storage.data();
        last = holes + size;
        limit = holes + storage.size();
        pos = holes + index;
    }
    std::copy_backward(pos, last, last + 1);
    *pos = range;
    ++last;
}

// Only the two neighbors of a returned interval can touch it.
void GraphMemoryArena::release(uint64_t offset, uint64_t size)
{
    auto next = std::lower_bound(holes, last, offset, [](const FreeRange& hole, uint64_t pos) {
        return hole.offset < pos;
    });
    const bool right = next != last && offset + size == next->offset;
    if (next != holes && next[-1].offset + next[-1].size == offset)
    {
        auto& left = next[-1];
        left.size += size;
        if (right)
        {
            left.size += next->size;
            last = std::copy(next + 1, last, next);
        }
    }
    else if (right)
    {
        next->offset = offset;
        next->size += size;
    }
    else
        insert(next, {offset, size});
}

Result<uint64_t> GraphMemoryArena::allocate(const GraphMemoryBuffer& buffer)
{
    auto best = last;
    uint64_t offset = 0;
    for (auto it = holes; it != last; ++it)
    {
        // Holes are address ordered. Keep the lower address on a size tie.
        if (it->size < buffer.size || (best != last && it->size >= best->size)) continue;
        uint64_t aligned = 0;
        if (!graph_memory_align(it->offset, buffer.alignment, aligned)
            || aligned - it->offset > it->size - buffer.size)
            continue;
        best = it;
        offset = aligned;
        if (it->size == buffer.size) break;
    }
    if (best != last)
    {
        const uint64_t end = offset + buffer.size;
        const uint64_t rest = best->offset + best->size - end;
        if (offset != best->offset)
        {
            best->size = offset - best->offset;
            if (rest) insert(best + 1, {end, rest});
        }
        else if (rest)
            *best = {end, rest};
        else
            last = std::copy(best + 1, last, best);
        return offset;
    }

    // A free tail can grow in place even when no existing hole fits.
    uint64_t begin = peak;
    if (last != holes && last[-1].offset + last[-1].size == peak)
        begin = (--last)->offset;
    if (!graph_memory_align(begin, buffer.alignment, offset) || buffer.size > UINT64_MAX - offset)
    {
        return Error{ErrorCode::InvalidArgument,
                     "graph memory offset overflow for buffer " + std::to_string(buffer.id)
                         + " on device " + std::to_string(buffer.device_index)};
    }
    if (offset > begin) insert(last, {begin, offset - begin});
    peak = offset + buffer.size;
    return offset;
}

Result<void> GraphMemoryPlan::create(Span<const GraphMemoryBuffer> buffers,
                                     Span<const GraphMemorySubmission> submissions)
{
    devices.clear();
    allocations.resize(buffers.size());
    // Small graphs keep both the sort order and the expiry heap on the stack.
    size_t local[64];
    std::vector<size_t> storage;
    if (buffers.size() > sizeof(local) / sizeof(local[0]))
        storage.resize(buffers.size());
    Span<size_t> order(storage.empty() ? local : storage.data(), buffers.size());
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
    // IDs already break ties within a device. Most graphs declare buffers
    // in first-use order and need no second sort.
    bool ordered = true;
    for (size_t i = 1; i < order.size(); ++i)
    {
        const auto& a = buffers[order[i - 1]];
        const auto& b = buffers[order[i]];
        if (a.device_index != b.device_index) continue;
        if (a.id == b.id)
            return Error{ErrorCode::InvalidArgument, "duplicate graph memory buffer " + std::to_string(b.id) + " on device " + std::to_string(b.device_index)};
        ordered &= a.first_node <= b.first_node;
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

    if (!ordered)
    {
        std::sort(order.begin(), order.end(), [&](size_t left, size_t right) {
            const auto& a = buffers[left];
            const auto& b = buffers[right];
            if (a.device_index != b.device_index) return a.device_index < b.device_index;
            if (a.first_node != b.first_node) return a.first_node < b.first_node;
            return a.id < b.id;
        });
    }

    // Each placement consumes one index and adds at most one live buffer.
    // The expiry heap fits in the consumed prefix of order.
    const auto later = [&](size_t left, size_t right) {
        const auto& a = allocations[left];
        const auto& b = allocations[right];
        return a.last_node != b.last_node ? a.last_node > b.last_node : a.offset > b.offset;
    };
    GraphMemoryArena arena;
    for (size_t i = 0; i < order.size();)
    {
        const uint32_t device = buffers[order[i]].device_index;
        arena.peak = 0;
        arena.last = arena.holes;
        size_t live = 0;
        do
        {
            const size_t index = order[i++];
            const auto& buffer = buffers[index];
            if (!buffer.size) continue;
            while (live && allocations[order[0]].last_node < buffer.first_node)
            {
                std::pop_heap(order.begin(), order.begin() + live, later);
                const auto& expired = allocations[order[--live]];
                arena.release(expired.offset, expired.size);
            }
            auto offset = arena.allocate(buffer);
            if (!offset) return offset.error();
            allocations[index].offset = offset.value();
            order[live++] = index;
            std::push_heap(order.begin(), order.begin() + live, later);
        } while (i < order.size() && buffers[order[i]].device_index == device);
        devices.push_back({device, arena.peak});
    }
    return {};
}

} // namespace moe
} // namespace ncnn
