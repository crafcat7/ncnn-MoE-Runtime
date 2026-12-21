#ifndef NCNN_MOE_STATECACHE_H
#define NCNN_MOE_STATECACHE_H

#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

class AttentionCache_vulkan;
class RecurrentState_vulkan;
class LatentCache_vulkan;
class QsaCache_vulkan;
class PleState_vulkan;

struct LatentVectorUndo
{
    size_t original_size = 0;
    size_t offset = 0;
    std::vector<float> values;
};

struct LatentCacheUndo
{
    uint64_t latent_token_count = 0;
    size_t latent_compressed_size = 0;
    size_t latent_index_compressed_size = 0;
    bool compressed = false;
    bool indexed = false;
    bool previous = false;
    LatentVectorUndo latent_window;
    LatentVectorUndo compressor_pending_values;
    LatentVectorUndo compressor_pending_scores;
    LatentVectorUndo compressor_previous_values;
    LatentVectorUndo compressor_previous_scores;
    LatentVectorUndo index_compressor_pending_values;
    LatentVectorUndo index_compressor_pending_scores;
    LatentVectorUndo index_compressor_previous_values;
    LatentVectorUndo index_compressor_previous_scores;
};

// Only MLA layers keep compression history and verification undo rows.
struct LatentCache
{
    std::vector<float> window;
    std::vector<float> compressed;
    std::vector<float> index_compressed;
    std::vector<float> pending_values;
    std::vector<float> pending_scores;
    std::vector<float> previous_values;
    std::vector<float> previous_scores;
    std::vector<float> index_pending_values;
    std::vector<float> index_pending_scores;
    std::vector<float> index_previous_values;
    std::vector<float> index_previous_scores;
    std::vector<LatentCacheUndo> undo;
    size_t recorded = 0;

    uint64_t allocated_bytes() const noexcept;
};

// Gated DeltaNet and Mamba2 store the convolution prefix and recurrent
// matrix in a single allocation. Only this mutable part needs rollback.
struct RecurrentSnapshot
{
    std::vector<float> data;
    size_t convolution_size = 0;
};

struct RecurrentCache
{
    RecurrentSnapshot state;
    std::vector<float> taps;
    std::vector<RecurrentSnapshot> rows;
};

struct QsaSnapshot
{
    size_t block_keys_size = 0;
    std::vector<uint16_t> index_key_tail;
    bool valid = false;
};

struct PleSnapshot
{
    std::vector<int32_t> token_history;
    std::vector<float> convolution_state;
    uint32_t first_slot = 0;
};

struct QsaCache
{
    std::vector<float> block_keys;
    std::vector<uint16_t> index_key_tail;
    std::vector<QsaSnapshot> rows;
};

struct PleCache
{
    std::vector<float> convolution;
    std::vector<PleSnapshot> rows;
    uint32_t first_slot = 0;
};

// Ordinary KV rollback only changes the logical range. Special caches own
// their snapshots. Row zero precedes verification, row i accepts i tokens.
struct LayerCacheTransaction
{
    uint64_t initial_start_position = 0;
    uint64_t initial_token_count = 0;
    uint64_t initial_first_slot = 0;
    uint64_t initial_recurrent_tokens = 0;
    size_t expected_rows = 0;
    size_t recorded_rows = 0;
    size_t ple_done = 0;
    bool active = false;
    bool had_ple_device = false;
    // Batch verification window (MTP): the target rows run as one batched
    // forward while the recurrent mixer leaves its state untouched, and the
    // committed prefix is replayed later.  Only the logical counters and the
    // PLE snapshots participate in the transaction in this mode.
    bool window = false;
};

struct LayerCache
{
    LayerCache() = default;
    LayerCache(LayerCache&&) noexcept = default;
    LayerCache& operator=(LayerCache&&) noexcept = default;
    LayerCache(const LayerCache& other);
    LayerCache& operator=(const LayerCache& other);

    // Host KV uses one typed allocation. The value plane follows the key
    // plane at capacity_tokens * columns, including unused ring slots.
    std::vector<float> keys;
    // Unused BF16 slots stay untouched until the first write.
    std::unique_ptr<uint16_t[]> bf16;
    std::shared_ptr<AttentionCache_vulkan> vulkan_attention_cache;
    uint64_t start_position = 0;
    uint64_t token_count = 0;
    uint64_t first_slot = 0;
    uint64_t capacity_tokens = 0;
    uint64_t reserved_tokens = 0;
    uint32_t columns = 0;
    // A nonzero width stores BF16 rows in separate rings per KV head.
    uint32_t head_width = 0;
    DType dtype = DType::Float32;
    bool vulkan_attention_promotion_disabled = false;
    bool vulkan_attention_state_unknown = false;
    bool latent_cache = false;
    bool latent_active = false;

    // Device execution can populate these handles without a host mirror.
    uint64_t device_allocated_size = 0;
    uint64_t recurrent_tokens = 0;
    uint64_t latent_token_count = 0;
    std::shared_ptr<RecurrentState_vulkan> recurrent_device_state;
    std::shared_ptr<LatentCache_vulkan> latent_device_state;
    std::shared_ptr<QsaCache_vulkan> qsa_device_state;
    std::shared_ptr<PleState_vulkan> ple_device_state;
    std::vector<int32_t> ple_token_history;

    std::unique_ptr<LatentCache> mla;
    std::unique_ptr<RecurrentCache> recurrent;
    std::unique_ptr<QsaCache> qsa;
    std::unique_ptr<PleCache> ple;
    LayerCacheTransaction transaction;

    NCNN_MOE_NODISCARD uint64_t allocated_bytes() const noexcept;
    NCNN_MOE_NODISCARD uint64_t logical_bytes() const noexcept;
};

// Recurrent mixer window support: true while the verification window holds the
// batch rows without advancing the live conv/recurrent state.
NCNN_MOE_NODISCARD Result<void> begin_state_cache_transaction(Span<LayerCache> caches,
                                                              size_t expected_rows,
                                                              bool window = false);

// Resizes the recurrent mixer state to the planned geometry, resetting it when
// the shape changes.
void reset_recurrent_cache(LayerCache& cache,
                           size_t convolution_elements,
                           size_t state_elements);

void record_standard_cache_transaction_rows(LayerCache& cache,
                                            size_t rows);

void record_recurrent_cache_row(LayerCache& cache);

void record_ple_cache_row(LayerCache& cache);

// Verification window PLE row: records the host token history and the device
// slot after one window row so a partial commit can restore the PLE history to
// the accepted prefix.  `first_slot` is the ring slot after the row's write.
void record_ple_window_row(LayerCache& cache,
                           Span<const int32_t> history_after_row,
                           uint32_t first_slot);

// Verification window commit: `committed_rows` accepted rows out of the window.
// The caller first replays the committed prefix through the recurrent mixer, then
// publishes the logical cache counters here.  finish_state_cache_transaction
// with committed_rows == 0 remains the abort path.
NCNN_MOE_NODISCARD Result<void> finish_state_cache_window_transaction(Span<LayerCache> caches,
                                                                      size_t committed_rows);

NCNN_MOE_NODISCARD Result<void> finish_state_cache_transaction(Span<LayerCache> caches,
                                                               size_t committed_rows);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_STATECACHE_H
