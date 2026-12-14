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
    bool captured = false;
};

struct LatentCacheUndo
{
    uint64_t latent_token_count = 0;
    size_t latent_compressed_size = 0;
    size_t latent_index_compressed_size = 0;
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

struct RecurrentSnapshot
{
    std::vector<float> recurrent_convolution;
    std::vector<float> recurrent_state;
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
    bool valid = false;
};

// Session transactions record reversible KV, DeltaNet, QSA, PLE, and latent state.
struct LayerCacheTransaction
{
    RecurrentSnapshot initial;
    std::vector<RecurrentSnapshot> rows;
    QsaSnapshot initial_qsa;
    std::vector<QsaSnapshot> qsa_rows;
    PleSnapshot initial_ple;
    std::vector<PleSnapshot> ple_rows;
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
    std::vector<LatentCacheUndo> latent_undo;
    bool latent_active = false;

    NCNN_MOE_NODISCARD uint64_t allocated_bytes() const noexcept
    {
        const auto snapshot_bytes = [](const RecurrentSnapshot& snapshot) {
            return static_cast<uint64_t>(snapshot.recurrent_convolution.capacity()
                                         + snapshot.recurrent_state.capacity())
                   * sizeof(float);
        };
        const auto qsa_bytes = [](const QsaSnapshot& snapshot) {
            return static_cast<uint64_t>(snapshot.index_key_tail.capacity()) * sizeof(uint16_t);
        };
        const auto ple_bytes = [](const PleSnapshot& snapshot) {
            return static_cast<uint64_t>(snapshot.token_history.capacity()) * sizeof(int32_t)
                   + static_cast<uint64_t>(snapshot.convolution_state.capacity()) * sizeof(float);
        };
        const auto undo_bytes = [](const LatentCacheUndo& undo) {
            return static_cast<uint64_t>(undo.latent_window.values.capacity()
                                         + undo.compressor_pending_values.values.capacity()
                                         + undo.compressor_pending_scores.values.capacity()
                                         + undo.compressor_previous_values.values.capacity()
                                         + undo.compressor_previous_scores.values.capacity()
                                         + undo.index_compressor_pending_values.values.capacity()
                                         + undo.index_compressor_pending_scores.values.capacity()
                                         + undo.index_compressor_previous_values.values.capacity()
                                         + undo.index_compressor_previous_scores.values.capacity())
                   * sizeof(float);
        };

        uint64_t bytes = snapshot_bytes(initial) + qsa_bytes(initial_qsa) + ple_bytes(initial_ple)
                         + static_cast<uint64_t>(rows.capacity()) * sizeof(RecurrentSnapshot)
                         + static_cast<uint64_t>(qsa_rows.capacity()) * sizeof(QsaSnapshot)
                         + static_cast<uint64_t>(ple_rows.capacity()) * sizeof(PleSnapshot);
        for (const RecurrentSnapshot& row : rows)
            bytes += snapshot_bytes(row);
        for (const QsaSnapshot& row : qsa_rows)
            bytes += qsa_bytes(row);
        for (const PleSnapshot& row : ple_rows)
            bytes += ple_bytes(row);
        bytes += static_cast<uint64_t>(latent_undo.capacity()) * sizeof(LatentCacheUndo);
        for (const LatentCacheUndo& undo : latent_undo)
            bytes += undo_bytes(undo);
        return bytes;
    }
};

struct LayerCache
{
    // KV cache.
    std::vector<float> keys;
    std::vector<float> values;
    std::vector<uint16_t> bfloat16_keys;
    std::vector<uint16_t> bfloat16_values;
    std::shared_ptr<AttentionCache_vulkan> vulkan_attention_cache;
    uint64_t start_position = 0;
    uint64_t token_count = 0;
    uint64_t first_slot = 0;
    uint64_t capacity_tokens = 0;
    // Planned context rows; the first contiguous allocation reserves this many.
    uint64_t reserved_tokens = 0;
    uint32_t columns = 0;
    DType dtype = DType::Float32;
    bool vulkan_attention_promotion_disabled = false;
    bool vulkan_attention_state_unknown = false;

    // Recurrent mixer state (Gated DeltaNet or Mamba2).
    std::vector<float> recurrent_convolution;
    std::vector<float> recurrent_conv_taps;
    std::vector<float> recurrent_state;
    std::shared_ptr<RecurrentState_vulkan> recurrent_device_state;
    uint64_t recurrent_tokens = 0;
    uint64_t device_allocated_size = 0;

    // MLA compression and index state.
    std::vector<float> latent_window;
    std::vector<float> latent_compressed;
    std::vector<float> latent_index_compressed;
    std::vector<float> compressor_pending_values;
    std::vector<float> compressor_pending_scores;
    std::vector<float> compressor_previous_values;
    std::vector<float> compressor_previous_scores;
    std::vector<float> index_compressor_pending_values;
    std::vector<float> index_compressor_pending_scores;
    std::vector<float> index_compressor_previous_values;
    std::vector<float> index_compressor_previous_scores;
    std::vector<uint32_t> latent_selected_indices;
    std::vector<float> latent_attention_logits;
    std::vector<float> latent_rope_cosines;
    std::vector<float> latent_rope_sines;
    uint64_t latent_token_count = 0;
    std::shared_ptr<LatentCache_vulkan> latent_device_state;
    bool latent_cache = false;

    LayerCacheTransaction transaction;

    std::vector<uint32_t> predicted_expert_ids;
    uint32_t router_target_top_k = 0;
    uint32_t router_prefetch_width = 0;
    uint64_t router_decisions = 0;
    uint64_t router_last_adjustment = 0;
    // Full QSA blocks keep their normalized, RoPE'd representatives; only an
    // incomplete final block retains raw BF16 keys.
    std::vector<float> qsa_block_keys;
    std::vector<uint16_t> qsa_index_key_tail;
    std::shared_ptr<QsaCache_vulkan> qsa_device_state;
    std::shared_ptr<PleState_vulkan> ple_device_state;
    std::vector<int32_t> ple_token_history;
    std::vector<float> ple_convolution_state;
    // Physical row of the oldest token in ple_convolution_state.
    uint32_t ple_first_slot = 0;

    NCNN_MOE_NODISCARD uint64_t allocated_bytes() const noexcept
    {
        return static_cast<uint64_t>(keys.capacity() + values.capacity()
                                     + recurrent_convolution.capacity() + recurrent_conv_taps.capacity()
                                     + recurrent_state.capacity()
                                     + latent_window.capacity() + latent_compressed.capacity() + latent_index_compressed.capacity()
                                     + compressor_pending_values.capacity() + compressor_pending_scores.capacity()
                                     + compressor_previous_values.capacity() + compressor_previous_scores.capacity()
                                     + index_compressor_pending_values.capacity() + index_compressor_pending_scores.capacity()
                                     + index_compressor_previous_values.capacity() + index_compressor_previous_scores.capacity()
                                     + latent_attention_logits.capacity()
                                     + latent_rope_cosines.capacity() + latent_rope_sines.capacity())
                   * sizeof(float)
               + static_cast<uint64_t>(bfloat16_keys.capacity() + bfloat16_values.capacity()) * sizeof(uint16_t)
               + static_cast<uint64_t>(latent_selected_indices.capacity()) * sizeof(uint32_t)
               + static_cast<uint64_t>(predicted_expert_ids.capacity()) * sizeof(uint32_t)
               + static_cast<uint64_t>(qsa_block_keys.capacity()) * sizeof(float)
               + static_cast<uint64_t>(qsa_index_key_tail.capacity()) * sizeof(uint16_t)
               + static_cast<uint64_t>(ple_token_history.capacity()) * sizeof(int32_t)
               + static_cast<uint64_t>(ple_convolution_state.capacity()) * sizeof(float)
               + transaction.allocated_bytes()
               + device_allocated_size;
    }

    NCNN_MOE_NODISCARD uint64_t logical_bytes() const noexcept
    {
        const uint64_t auxiliary_size = static_cast<uint64_t>(qsa_block_keys.size()) * sizeof(float)
                                        + static_cast<uint64_t>(qsa_index_key_tail.size()) * sizeof(uint16_t)
                                        + static_cast<uint64_t>(ple_token_history.size()) * sizeof(int32_t)
                                        + static_cast<uint64_t>(ple_convolution_state.size()) * sizeof(float);
        if (latent_cache)
        {
            const uint64_t window_tokens = std::min(latent_token_count, capacity_tokens);
            return (window_tokens * columns + latent_compressed.size() + latent_index_compressed.size()) * sizeof(float)
                   + auxiliary_size;
        }
        if (!recurrent_convolution.empty() || !recurrent_state.empty())
        {
            return static_cast<uint64_t>(recurrent_convolution.size() + recurrent_state.size()) * sizeof(float)
                   + auxiliary_size;
        }
        if (recurrent_device_state || qsa_device_state || ple_device_state)
        {
            return device_allocated_size + auxiliary_size;
        }
        const uint64_t element_size = dtype == DType::BFloat16 ? sizeof(uint16_t) : sizeof(float);
        return token_count * columns * element_size * 2 + auxiliary_size;
    }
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
