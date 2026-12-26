#include "qsalayout.h"

#include "graph/layerplan.h"

#include <algorithm>
#include <climits>

namespace ncnn {
namespace moe {

uint32_t QsaCacheLayout::capacity_for(uint64_t tokens) noexcept
{
    uint32_t capacity = 16;
    while (capacity < tokens)
    {
        if (capacity > INT_MAX / 2)
            return 0;
        capacity *= 2;
    }
    // QSA uses linear offsets. Split each doubling into at most four steps
    // to avoid doubling the cache on the first decode row of a long prompt.
    if (capacity > 2048)
    {
        const uint32_t step = std::max(1024u, capacity / 8);
        capacity = (static_cast<uint32_t>(tokens) + step - 1) / step * step;
    }
    return capacity;
}

bool QsaCacheLayout::init(const AttentionBlockPlan& plan, uint64_t tokens, uint32_t max_range) noexcept
{
    const uint64_t columns = static_cast<uint64_t>(plan.kv_head_count) * plan.head_dimension;
    if (!columns || columns > INT_MAX || !plan.index_head_dimension || plan.index_head_dimension > INT_MAX
        || !plan.compression_ratio || (plan.kv_cache_dtype != DType::BFloat16 && plan.kv_cache_dtype != DType::Float32))
        return false;

    const uint32_t capacity = capacity_for(tokens);
    if (!capacity)
        return false;
    const auto matrix = [&](uint32_t width) {
        const bool packed = plan.kv_cache_dtype == DType::BFloat16 && width % 2 == 0;
        return Matrix{width, packed ? width / 2 : width, capacity};
    };
    const uint32_t index = plan.index_head_dimension;
    const QsaCacheLayout result = {
        matrix(static_cast<uint32_t>(columns)),
        matrix(index),
        {index, index, std::max(1u, capacity / plan.compression_ratio)},
        plan.compression_ratio};
    // VkMat dimensions are signed ints. Their product in bytes fits uint64_t.
    if (result.kv.bytes() > max_range || result.index_raw.bytes() > max_range || result.pooled_keys.bytes() > max_range)
        return false;
    *this = result;
    return true;
}

bool QsaSnapshotLayout::init(const QsaCacheLayout& cache, uint64_t tokens, uint32_t pooled_blocks, uint64_t alignment) noexcept
{
    if (!alignment || !cache.compression_ratio || tokens > cache.kv.rows || tokens > cache.index_raw.rows
        || pooled_blocks > tokens / cache.compression_ratio || pooled_blocks > cache.pooled_keys.rows)
        return false;
    QsaSnapshotLayout result{};
    const auto append = [&](Range& range, const QsaCacheLayout::Matrix& matrix, uint64_t rows) {
        const uint64_t offset = result.padded_bytes;
        if (rows && matrix.row_bytes() > (UINT64_MAX - offset) / rows)
            return false;
        range = {offset, matrix.row_bytes() * rows};
        const uint64_t end = offset + range.bytes;
        const uint64_t remainder = end % alignment;
        const uint64_t padding = remainder ? alignment - remainder : 0;
        if (padding > UINT64_MAX - end)
            return false;
        result.padded_bytes = end + padding;
        return true;
    };
    if (!append(result.keys, cache.kv, tokens) || !append(result.values, cache.kv, tokens)
        || !append(result.index_raw, cache.index_raw, tokens) || !append(result.pooled_keys, cache.pooled_keys, pooled_blocks))
        return false;
    *this = result;
    return true;
}

} // namespace moe
} // namespace ncnn
