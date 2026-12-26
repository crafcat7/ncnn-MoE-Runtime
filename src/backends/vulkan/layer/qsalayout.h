#ifndef NCNN_MOE_QSALAYOUT_H
#define NCNN_MOE_QSALAYOUT_H

#include "ncnn/moe/platform.h"

#include <cstdint>

namespace ncnn {
namespace moe {

struct AttentionBlockPlan;

struct QsaCacheLayout
{
    NCNN_MOE_NODISCARD static uint32_t capacity_for(uint64_t tokens) noexcept;
    NCNN_MOE_NODISCARD bool init(const AttentionBlockPlan& plan, uint64_t tokens, uint32_t max_range = UINT32_MAX) noexcept;

    // QSA shaders bind independent arrays of 32-bit words. A BF16 pair fits
    // in one word only when the entire row has an even number of columns.
    struct Matrix
    {
        uint32_t columns;
        uint32_t words_per_row;
        uint32_t rows;

        NCNN_MOE_NODISCARD uint64_t row_bytes() const noexcept
        { return static_cast<uint64_t>(words_per_row) * sizeof(uint32_t); }

        // VkMat::create(w, h, 4, ...) rounds cstep once at the end of the
        // matrix. Individual rows and snapshot data remain contiguous.
        NCNN_MOE_NODISCARD uint64_t bytes() const noexcept
        { return (row_bytes() * rows + 15) / 16 * 16; }
    };

    Matrix kv; // K and V each use this shape.
    Matrix index_raw;
    Matrix pooled_keys;
    uint32_t compression_ratio;

    NCNN_MOE_NODISCARD uint64_t bytes() const noexcept
    { return 2 * kv.bytes() + index_raw.bytes() + pooled_keys.bytes(); }
};

struct QsaSnapshotLayout
{
    // Pooling is lazy. Copy only the blocks already materialized.
    NCNN_MOE_NODISCARD bool init(const QsaCacheLayout& cache, uint64_t tokens, uint32_t pooled_blocks,
                                 uint64_t alignment) noexcept;

    // Relative byte ranges in a snapshot payload. The owner supplies an aligned
    // base and encodes metadata explicitly. Never serialize native structs or VkMat.
    struct Range
    {
        uint64_t offset;
        uint64_t bytes;
    };

    Range keys;
    Range values;
    Range index_raw;
    Range pooled_keys;
    uint64_t padded_bytes;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_QSALAYOUT_H
