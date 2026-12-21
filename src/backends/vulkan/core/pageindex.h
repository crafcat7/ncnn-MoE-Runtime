#ifndef NCNN_MOE_BACKENDS_VULKAN_CORE_PAGEINDEX_H
#define NCNN_MOE_BACKENDS_VULKAN_CORE_PAGEINDEX_H

#include "backends/vulkan/core/memory.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ncnn {
namespace moe {

// Free ranges in a sealed compute block. Length bins cover device-aligned fractions
// of one page, then exact whole-page counts. A set bit means that length
// is available as one contiguous span. Zero is the null span index.
class VkPageIndex
{
public:
    VkPageIndex(size_t bytes, size_t alignment)
        : capacity(bytes), page_size(std::max<size_t>(graph_page_size, alignment)), alignment(alignment)
    {
        if (!alignment || (alignment & (alignment - 1)) || !bytes || bytes % page_size || bytes / page_size > UINT32_MAX - page_size / alignment)
            throw std::invalid_argument("invalid Vulkan graph page capacity");
        size_t count = bytes / page_size + page_size / alignment - 1;
        bin_heads.resize(count);
        for (auto& level : bitmap)
        {
            count = 1 + (count - 1) / 32;
            level.resize(count);
            if (count == 1) break;
        }
        spans.reserve(16);
        spans.resize(2);
        spans[1].size = bytes;
        insert(1);
    }

    // Query the same holes as allocate() without changing any links.
    uint32_t find_best_fit(size_t size, bool from_end = false) const noexcept
    {
        if (!size || size > capacity) return 0;
        if (!num_indexed && !num_holes)
            return spans[tail].size >= size ? tail : 0;
        // Use a packed fragment before opening another page. Large state
        // prefers the tail even if a smaller scratch range fits.
        uint32_t id = num_indexed ? find_span(bin_index(size)) : 0;
        // Compare the two inline holes with the best indexed length.
        for (uint32_t i = 0; i < num_holes; ++i)
        {
            const uint32_t candidate = holes[i];
            const size_t length = spans[candidate].size;
            if (length >= size && (!id || length <= spans[id].size)) id = candidate;
        }
        if (tail && spans[tail].size >= size
            && (!id || spans[tail].size < spans[id].size || (from_end && spans[id].size >= page_size)))
            id = tail;
        return id;
    }

    uint32_t allocate(size_t bytes, bool from_end = false)
    {
        const uint32_t id = find_best_fit(bytes, from_end);
        if (!id) return 0;
        const size_t size = static_cast<size_t>(align_graph_size(bytes, alignment));
        // A small allocation may first need a whole page of its own.
        const bool pack = size < page_size && spans[id].size > page_size;
        const bool cut = spans[id].size > size;
        if (spans.size() + 2 > spans.capacity())
        {
            // Reserve before unlinking. Each split reuses a spare span first.
            size_t slots = spans.capacity() - spans.size();
            if (spare) slots += spans[spare].next ? 2 : 1;
            if (slots < static_cast<size_t>(pack) + cut)
            {
                if (spans.size() > UINT32_MAX - 2) return 0;
                spans.reserve(spans.size() * 2);
            }
        }
        remove(id);
        if (pack) split(id, page_size, from_end);
        if (cut) split(id, size, from_end);
        return id;
    }

    void release(uint32_t id) noexcept
    {
        // At most two neighbours within the page, then two whole runs.
        if (spans[id].size < page_size) merge(id, false);
        if (spans[id].size >= page_size) merge(id, true);
        insert(id);
    }

    size_t offset(uint32_t id) const noexcept
    { return spans[id].offset; }
    size_t size(uint32_t id) const noexcept
    { return spans[id].size; }
    size_t metadata_size() const noexcept
    {
        size_t bytes = sizeof(*this) + bin_heads.capacity() * sizeof(uint32_t) + spans.capacity() * sizeof(Span);
        for (const auto& level : bitmap) bytes += level.capacity() * sizeof(uint32_t);
        return bytes;
    }

    // Only idle snapshots walk the physical order.
    void get_free_size(uint64_t& available, uint64_t& largest) const noexcept
    {
        for (uint32_t id = first; id; id = spans[id].right)
        {
            const auto& span = spans[id];
            if (span.prev == busy) continue;
            available += span.size;
            largest = std::max<uint64_t>(largest, span.size);
        }
    }

private:
    static constexpr uint32_t busy = UINT32_MAX;
    struct Span
    {
        size_t offset = 0, size = 0;
        uint32_t left = 0, right = 0;   // Physical neighbours, including live spans.
        uint32_t prev = busy, next = 0; // Intrusive bin links.
    };

    uint32_t bin_index(size_t size) const noexcept
    {
        // Round requests up to the first eligible length, including partial pages.
        return static_cast<uint32_t>(size < page_size ? (size - 1) / alignment : page_size / alignment - 1 + (size - 1) / page_size);
    }

    // A 32-bit bin number needs at most seven bitmap levels. Ascend
    // past empty suffixes and descend once to the smallest eligible bin.
    uint32_t find_span(uint32_t key) const noexcept
    {
        for (size_t level = 0; level < bitmap.size(); ++level)
        {
            const auto& words = bitmap[level];
            const uint32_t i = key / 32;
            if (i >= words.size()) break;
            const uint32_t mask = words[i] & (UINT32_MAX << (key % 32));
            if (!mask)
            {
                key = i + 1;
                continue;
            }
            key = i * 32 + countr_zero_u32(mask);
            while (level)
                key = key * 32 + countr_zero_u32(bitmap[--level][key]);
            return bin_heads[key];
        }
        return 0;
    }

    void toggle_bin(uint32_t key) noexcept
    {
        for (auto& level : bitmap)
        {
            auto& word = level[key / 32];
            const uint32_t before = word;
            word ^= uint32_t(1) << (key % 32);
            if ((before && word) || level.size() == 1) break;
            key /= 32;
        }
    }

    void insert(uint32_t id) noexcept
    {
        // Keep the common contiguous tail as one separate candidate.
        // Splitting and rejoining it then needs no bitmap updates.
        spans[id].prev = 0;
        if (spans[id].size >= page_size && (!tail || spans[id].offset > spans[tail].offset))
        {
            std::swap(tail, id);
            if (!id) return;
        }
        // Most compute blocks have at most two other free spans.
        // Keep these out of the bitmap even when a third one spills.
        if (num_holes < holes.size())
        {
            holes[num_holes++] = id;
            return;
        }
        ++num_indexed;
        auto& span = spans[id];
        const auto key = bin_index(span.size);
        auto& head = bin_heads[key];
        span.next = head;
        if (head)
            spans[head].prev = id;
        else
            toggle_bin(key);
        head = id;
    }

    void remove(uint32_t id) noexcept
    {
        auto& span = spans[id];
        if (id == tail)
        {
            tail = 0;
            span.prev = busy;
            return;
        }
        for (uint32_t i = 0; i < num_holes; ++i)
        {
            if (holes[i] != id) continue;
            holes[i] = holes[--num_holes];
            span.prev = busy;
            return;
        }
        --num_indexed;
        if (span.next) spans[span.next].prev = span.prev;
        if (span.prev)
            spans[span.prev].next = span.next;
        else
        {
            const auto key = bin_index(span.size);
            bin_heads[key] = span.next;
            if (!span.next) toggle_bin(key);
        }
        span.prev = busy;
    }

    void split(uint32_t id, size_t keep, bool from_end)
    {
        uint32_t rest = spare;
        if (rest)
            spare = spans[rest].next;
        else
        {
            rest = static_cast<uint32_t>(spans.size());
            spans.emplace_back();
        }
        auto& a = spans[id];
        auto& b = spans[rest];
        b.size = a.size - keep;
        a.size = keep;
        if (from_end)
        {
            b.offset = a.offset;
            a.offset += b.size;
            b.left = a.left;
            b.right = id;
            if (a.left)
                spans[a.left].right = rest;
            else
                first = rest;
            a.left = rest;
        }
        else
        {
            b.offset = a.offset + keep;
            b.left = id;
            b.right = a.right;
            if (a.right) spans[a.right].left = rest;
            a.right = rest;
        }
        insert(rest);
    }

    void merge(uint32_t id, bool whole_pages) noexcept
    {
        auto& span = spans[id];
        const auto can_merge = [&](uint32_t other) {
            if (!other || spans[other].prev == busy) return false;
            if (whole_pages) return spans[other].size >= page_size;
            return (span.offset ^ spans[other].offset) < page_size;
        };
        for (const auto other : {span.left, span.right})
        {
            if (!can_merge(other)) continue;
            remove(other);
            auto& neighbour = spans[other];
            if (other == span.left)
            {
                span.offset = neighbour.offset;
                span.left = neighbour.left;
                if (span.left)
                    spans[span.left].right = id;
                else
                    first = id;
            }
            else
            {
                span.right = neighbour.right;
                if (span.right) spans[span.right].left = id;
            }
            span.size += neighbour.size;
            neighbour.next = spare;
            spare = other;
        }
    }

    const size_t capacity;
    const size_t page_size;
    const size_t alignment;
    std::array<std::vector<uint32_t>, 7> bitmap;
    std::vector<uint32_t> bin_heads;
    std::vector<Span> spans;
    std::array<uint32_t, 2> holes{};
    uint32_t first = 1;
    uint32_t spare = 0;
    uint32_t tail = 0;
    uint32_t num_indexed = 0;
    uint32_t num_holes = 0;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_BACKENDS_VULKAN_CORE_PAGEINDEX_H
