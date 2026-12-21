#include "statecache.h"

#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/net/residual_layer.h"
#include "ncnn/moe/compat.h"

#include <stdexcept>

namespace ncnn {
namespace moe {

// CPU copies must roll back independently. Device handles retain the
// original backend ownership rules.
LayerCache::LayerCache(const LayerCache& other)
    : keys(other.keys),
      vulkan_attention_cache(other.vulkan_attention_cache),
      start_position(other.start_position),
      token_count(other.token_count),
      first_slot(other.first_slot),
      capacity_tokens(other.capacity_tokens),
      reserved_tokens(other.reserved_tokens),
      columns(other.columns),
      head_width(other.head_width),
      dtype(other.dtype),
      vulkan_attention_promotion_disabled(other.vulkan_attention_promotion_disabled),
      vulkan_attention_state_unknown(other.vulkan_attention_state_unknown),
      latent_cache(other.latent_cache),
      latent_active(other.latent_active),
      device_allocated_size(other.device_allocated_size),
      recurrent_tokens(other.recurrent_tokens),
      latent_token_count(other.latent_token_count),
      recurrent_device_state(other.recurrent_device_state),
      latent_device_state(other.latent_device_state),
      qsa_device_state(other.qsa_device_state),
      ple_device_state(other.ple_device_state),
      ple_token_history(other.ple_token_history),
      mla(other.mla ? new LatentCache(*other.mla) : nullptr),
      recurrent(other.recurrent ? new RecurrentCache(*other.recurrent) : nullptr),
      qsa(other.qsa ? new QsaCache(*other.qsa) : nullptr),
      ple(other.ple ? new PleCache(*other.ple) : nullptr),
      transaction(other.transaction)
{
    if (other.bf16)
    {
        const size_t count = 2 * static_cast<size_t>(capacity_tokens) * columns;
        bf16.reset(new uint16_t[count]);
        // Snapshots preserve the ring offset and skip unwritten slots.
        const size_t width = head_width ? head_width : columns;
        const size_t stride = static_cast<size_t>(capacity_tokens) * width;
        const size_t offset = static_cast<size_t>(first_slot) * width;
        const size_t size = static_cast<size_t>(token_count) * width;
        const size_t first = std::min(size, stride - offset);
        for (size_t i = 0; size && i < count; i += stride)
        {
            std::copy_n(other.bf16.get() + i + offset, first, bf16.get() + i + offset);
            std::copy_n(other.bf16.get() + i, size - first, bf16.get() + i);
        }
    }
}

LayerCache& LayerCache::operator=(const LayerCache& other)
{
    if (this != &other)
        *this = LayerCache(other);
    return *this;
}

uint64_t LatentCache::allocated_bytes() const noexcept
{
    uint64_t bytes = (window.capacity() + compressed.capacity() + index_compressed.capacity()
                      + pending_values.capacity() + pending_scores.capacity()
                      + previous_values.capacity() + previous_scores.capacity()
                      + index_pending_values.capacity() + index_pending_scores.capacity()
                      + index_previous_values.capacity() + index_previous_scores.capacity())
                     * sizeof(float);
    bytes += undo.capacity() * sizeof(LatentCacheUndo);
    for (const LatentCacheUndo& row : undo)
        bytes += (row.latent_window.values.capacity() + row.compressor_pending_values.values.capacity()
                  + row.compressor_pending_scores.values.capacity() + row.compressor_previous_values.values.capacity()
                  + row.compressor_previous_scores.values.capacity() + row.index_compressor_pending_values.values.capacity()
                  + row.index_compressor_pending_scores.values.capacity() + row.index_compressor_previous_values.values.capacity()
                  + row.index_compressor_previous_scores.values.capacity())
                 * sizeof(float);
    return bytes;
}

uint64_t LayerCache::allocated_bytes() const noexcept
{
    uint64_t bytes = device_allocated_size + keys.capacity() * sizeof(float)
                     + ple_token_history.capacity() * sizeof(int32_t);
    if (bf16)
        bytes += 2 * capacity_tokens * columns * sizeof(uint16_t);
    if (mla)
        bytes += sizeof(LatentCache) + mla->allocated_bytes();
    if (recurrent)
    {
        bytes += sizeof(RecurrentCache) + recurrent->rows.capacity() * sizeof(RecurrentSnapshot)
                 + (recurrent->taps.capacity() + recurrent->state.data.capacity()) * sizeof(float);
        for (const RecurrentSnapshot& row : recurrent->rows)
            bytes += row.data.capacity() * sizeof(float);
    }
    if (qsa)
    {
        bytes += sizeof(QsaCache) + qsa->rows.capacity() * sizeof(QsaSnapshot)
                 + qsa->block_keys.capacity() * sizeof(float) + qsa->index_key_tail.capacity() * sizeof(uint16_t);
        for (const QsaSnapshot& row : qsa->rows)
            bytes += row.index_key_tail.capacity() * sizeof(uint16_t);
    }
    if (ple)
    {
        bytes += sizeof(PleCache) + ple->rows.capacity() * sizeof(PleSnapshot) + ple->convolution.capacity() * sizeof(float);
        for (const PleSnapshot& row : ple->rows)
            bytes += row.token_history.capacity() * sizeof(int32_t) + row.convolution_state.capacity() * sizeof(float);
    }
    return bytes;
}

uint64_t LayerCache::logical_bytes() const noexcept
{
    uint64_t extra = ple_token_history.size() * sizeof(int32_t);
    if (ple)
        extra += ple->convolution.size() * sizeof(float);
    if (qsa)
        extra += qsa->block_keys.size() * sizeof(float) + qsa->index_key_tail.size() * sizeof(uint16_t);
    if (latent_cache)
    {
        const uint64_t compressed = mla ? mla->compressed.size() + mla->index_compressed.size() : 0;
        return (std::min(latent_token_count, capacity_tokens) * columns + compressed) * sizeof(float) + extra;
    }
    if (recurrent && !recurrent->state.data.empty())
        return recurrent->state.data.size() * sizeof(float) + extra;
    if (recurrent_device_state || qsa_device_state || ple_device_state)
        return device_allocated_size + extra;
    const uint64_t element_size = dtype == DType::BFloat16 ? sizeof(uint16_t) : sizeof(float);
    return token_count * columns * element_size * 2 + extra;
}

static void refresh_gdn_size(LayerCache& cache) noexcept
{
    cache.device_allocated_size = cache.recurrent_device_state ? cache.recurrent_device_state->allocated_bytes() : 0;
    if (cache.qsa_device_state)
        cache.device_allocated_size += cache.qsa_device_state->allocated_bytes();
    if (cache.ple_device_state)
        cache.device_allocated_size += cache.ple_device_state->allocated_bytes();
}

static void rollback_qsa_cache(LayerCache& cache, size_t committed_rows, bool allow_host_rows)
{
    LayerCacheTransaction& transaction = cache.transaction;
    cache.start_position = transaction.initial_start_position;
    cache.first_slot = transaction.initial_first_slot;
    cache.token_count = transaction.initial_token_count + committed_rows;
    if (cache.qsa_device_state)
    {
        if (transaction.initial_token_count == 0 && committed_rows == 0)
            cache.qsa_device_state.reset();
        else
            cache.qsa_device_state->rollback(static_cast<uint32_t>(transaction.initial_token_count + committed_rows));
        return;
    }
    if (!cache.qsa || !allow_host_rows || (committed_rows && committed_rows == transaction.recorded_rows))
        return;
    if (cache.qsa->rows.empty())
    {
        cache.qsa->block_keys.clear();
        cache.qsa->index_key_tail.clear();
        return;
    }
    QsaSnapshot& snapshot = cache.qsa->rows[committed_rows];
    cache.qsa->block_keys.resize(std::min(cache.qsa->block_keys.size(), snapshot.block_keys_size));
    cache.qsa->index_key_tail.swap(snapshot.index_key_tail);
}

static void restore_ple_snapshot(LayerCache& cache, size_t committed_rows)
{
    LayerCacheTransaction& transaction = cache.transaction;
    if (!cache.ple || (committed_rows && committed_rows >= transaction.ple_done))
        return;
    if (cache.ple->rows.empty())
    {
        cache.ple_token_history.clear();
        cache.ple->first_slot = 0;
        if (!cache.ple_device_state)
            cache.ple->convolution.clear();
        return;
    }
    PleSnapshot& snapshot = cache.ple->rows[committed_rows];
    cache.ple_token_history.swap(snapshot.token_history);
    cache.ple->first_slot = snapshot.first_slot;
    if (!cache.ple_device_state)
        cache.ple->convolution.swap(snapshot.convolution_state);
}

Result<void> begin_state_cache_transaction(Span<LayerCache> caches,
                                           size_t expected_rows,
                                           bool window)
{
    for (const LayerCache& cache : caches)
    {
        if (cache.transaction.active)
        {
            return Error{
                ErrorCode::InternalError,
                "state cache transaction is already active"};
        }
        if (window)
        {
            // The batch verification window leaves device recurrent state alone
            // and replays the accepted prefix through the Vulkan mixer; a host
            // mirror means this cache runs on the CPU fallback, which has no
            // window replay path.
            if (!cache.recurrent_device_state
                && cache.recurrent)
            {
                return Error{
                    ErrorCode::UnsupportedModel,
                    "state cache verification window requires Vulkan recurrent state"};
            }
            if (!cache.qsa_device_state
                && cache.qsa)
            {
                return Error{
                    ErrorCode::UnsupportedModel,
                    "state cache verification window requires Vulkan QSA state"};
            }
            // Only position-addressed QSA caches can be logically rolled back to
            // the accepted prefix; ring/cached layouts need their own replay.
            if (cache.vulkan_attention_cache || cache.latent_cache
                || cache.latent_device_state)
            {
                return Error{
                    ErrorCode::UnsupportedModel,
                    "state cache verification window does not support this attention cache layout"};
            }
            continue;
        }
        if (!cache.recurrent_device_state
            && !cache.recurrent
            && cache.first_slot != 0)
        {
            return Error{
                ErrorCode::UnsupportedModel,
                "state cache transaction does not support a sliding KV ring"};
        }
        if (cache.vulkan_attention_cache && cache.token_count == 0)
        {
            return Error{
                ErrorCode::InternalError,
                "Vulkan KV cache is authoritative for an empty state cache"};
        }
    }

    // Roll back device transactions started before any failing cache without heap allocs.
    const auto abort_device_transactions = [&](size_t started_count) noexcept {
        for (size_t idx = 0; idx < started_count; ++idx)
        {
            LayerCache& cleanup_cache = caches[idx];
            if (!window && cleanup_cache.recurrent_device_state)
                cleanup_cache.recurrent_device_state->complete_transaction();
            if (cleanup_cache.ple_device_state)
                cleanup_cache.ple_device_state->complete_transaction();
            if (cleanup_cache.recurrent_device_state || cleanup_cache.ple_device_state || cleanup_cache.qsa_device_state)
                refresh_gdn_size(cleanup_cache);
        }
    };
    for (size_t idx = 0; idx < caches.size(); ++idx)
    {
        LayerCache& cache = caches[idx];
        if (!window && cache.recurrent_device_state)
        {
            if (!cache.recurrent_device_state->begin_transaction(expected_rows))
            {
                abort_device_transactions(idx);
                return Error{
                    ErrorCode::InternalError,
                    "failed to begin Vulkan Gated DeltaNet transaction"};
            }
            refresh_gdn_size(cache);
        }
        if (cache.ple_device_state)
        {
            if (!cache.ple_device_state->begin_transaction(expected_rows))
            {
                if (!window && cache.recurrent_device_state)
                    cache.recurrent_device_state->complete_transaction();
                abort_device_transactions(idx);
                return Error{
                    ErrorCode::InternalError,
                    "failed to begin Vulkan PLE transaction"};
            }
            refresh_gdn_size(cache);
        }
    }

    try
    {
        for (LayerCache& cache : caches)
        {
            LayerCacheTransaction& transaction = cache.transaction;
            transaction.initial_start_position = cache.start_position;
            transaction.initial_token_count = cache.token_count;
            transaction.initial_first_slot = cache.first_slot;
            transaction.initial_recurrent_tokens = cache.recurrent_tokens;
            transaction.expected_rows = expected_rows;
            transaction.recorded_rows = 0;
            transaction.ple_done = 0;
            transaction.window = window;
            const size_t rows = std::max<size_t>(expected_rows, 1);
            if (cache.recurrent && !window)
            {
                cache.recurrent->rows.resize(rows);
                cache.recurrent->rows[0] = cache.recurrent->state;
            }
            if (cache.qsa && !window && !cache.qsa_device_state)
            {
                QsaCache& qsa = *cache.qsa;
                qsa.rows.resize(rows);
                for (QsaSnapshot& snapshot : qsa.rows)
                    snapshot.valid = false;
                qsa.rows[0].block_keys_size = qsa.block_keys.size();
                qsa.rows[0].index_key_tail = qsa.index_key_tail;
            }
            transaction.had_ple_device = static_cast<bool>(cache.ple_device_state);
            if (cache.ple)
            {
                cache.ple->rows.resize(rows);
                PleSnapshot& initial = cache.ple->rows[0];
                initial.token_history = cache.ple_token_history;
                initial.convolution_state = cache.ple->convolution;
                initial.first_slot = cache.ple->first_slot;
            }
            transaction.active = true;
        }
    }
    catch (...)
    {
        for (LayerCache& cache : caches)
            cache.transaction = {};
        abort_device_transactions(caches.size());
        return Error{
            ErrorCode::InternalError,
            "failed to allocate state cache transaction snapshots"};
    }
    return {};
}

void reset_recurrent_cache(LayerCache& cache,
                           size_t convolution_elements,
                           size_t state_elements)
{
    if (!cache.recurrent)
        cache.recurrent.reset(new RecurrentCache);
    RecurrentSnapshot& state = cache.recurrent->state;
    if (state.convolution_size == convolution_elements && state.data.size() - state.convolution_size == state_elements)
        return;
    if (convolution_elements > state.data.max_size() || state_elements > state.data.max_size() - convolution_elements)
        throw std::length_error("recurrent cache is too large");
    state.data.assign(convolution_elements + state_elements, 0.f);
    state.convolution_size = convolution_elements;
    cache.recurrent_tokens = 0;
}

void record_standard_cache_transaction_rows(LayerCache& cache,
                                            size_t rows)
{
    LayerCacheTransaction& transaction = cache.transaction;
    if (!transaction.active)
        return;
    transaction.recorded_rows += rows;
    if (rows == 1
        && !cache.qsa_device_state
        && cache.qsa
        && transaction.recorded_rows < transaction.expected_rows)
    {
        const size_t index = transaction.recorded_rows;
        if (cache.qsa->rows.size() <= index)
            cache.qsa->rows.resize(transaction.expected_rows);
        cache.qsa->rows[index].block_keys_size = cache.qsa->block_keys.size();
        cache.qsa->rows[index].index_key_tail = cache.qsa->index_key_tail;
        cache.qsa->rows[index].valid = true;
    }
}

void record_ple_cache_row(LayerCache& cache)
{
    LayerCacheTransaction& transaction = cache.transaction;
    if (!transaction.active)
        return;
    ++transaction.ple_done;
    if (transaction.ple_done < transaction.expected_rows)
    {
        const size_t index = transaction.ple_done;
        if (cache.ple->rows.size() <= index)
            cache.ple->rows.resize(transaction.expected_rows);
        PleSnapshot& snapshot = cache.ple->rows[index];
        snapshot.token_history = cache.ple_token_history;
        if (!cache.ple_device_state)
            snapshot.convolution_state = cache.ple->convolution;
        snapshot.first_slot = cache.ple->first_slot;
    }
}

void record_ple_window_row(LayerCache& cache,
                           Span<const int32_t> history_after_row,
                           uint32_t first_slot)
{
    LayerCacheTransaction& transaction = cache.transaction;
    if (!transaction.active || !transaction.window)
        return;
    ++transaction.ple_done;
    if (transaction.ple_done < transaction.expected_rows)
    {
        const size_t index = transaction.ple_done;
        if (cache.ple->rows.size() <= index)
            cache.ple->rows.resize(transaction.expected_rows);
        PleSnapshot& snapshot = cache.ple->rows[index];
        snapshot.token_history.assign(history_after_row.begin(), history_after_row.end());
        snapshot.first_slot = first_slot;
    }
}

void record_recurrent_cache_row(LayerCache& cache)
{
    LayerCacheTransaction& transaction = cache.transaction;
    if (!transaction.active)
        return;
    ++transaction.recorded_rows;
    if (transaction.recorded_rows < transaction.expected_rows
        && cache.recurrent && !cache.recurrent_device_state)
    {
        const size_t index = transaction.recorded_rows;
        if (cache.recurrent->rows.size() <= index)
            cache.recurrent->rows.resize(transaction.expected_rows);
        cache.recurrent->rows[index] = cache.recurrent->state;
    }
}

static Result<void> finish_transaction_impl(Span<LayerCache> caches,
                                            size_t committed_rows,
                                            bool window_mode)
{
    for (const LayerCache& cache : caches)
    {
        const LayerCacheTransaction& transaction = cache.transaction;
        if (!transaction.active)
            continue;
        if (window_mode)
        {
            if (!transaction.window || committed_rows > transaction.expected_rows)
            {
                return Error{
                    ErrorCode::InternalError,
                    "state cache verification window count is inconsistent"};
            }
            continue;
        }
        if (transaction.window && committed_rows != 0)
        {
            return Error{
                ErrorCode::InternalError,
                "state cache verification window requires the window commit path"};
        }
        if (committed_rows > transaction.recorded_rows
            || (committed_rows != 0 && transaction.recorded_rows != transaction.expected_rows))
        {
            return Error{
                ErrorCode::InternalError,
                "state cache transaction row count is inconsistent"};
        }
        if (cache.recurrent
            && committed_rows != transaction.recorded_rows
            && committed_rows > 0
            && cache.recurrent->rows.size() <= committed_rows)
        {
            return Error{
                ErrorCode::InternalError,
                "state cache transaction is missing a committed row"};
        }
        if (!cache.qsa_device_state
            && cache.qsa
            && committed_rows != transaction.recorded_rows
            && committed_rows > 0
            && (cache.qsa->rows.size() <= committed_rows
                || !cache.qsa->rows[committed_rows].valid))
        {
            return Error{
                ErrorCode::InternalError,
                "state cache QSA transaction is missing a committed row"};
        }
        if (cache.ple_device_state || (cache.ple && !cache.ple->convolution.empty()))
        {
            if (committed_rows > transaction.ple_done
                || (committed_rows != 0 && transaction.ple_done != transaction.expected_rows))
            {
                return Error{
                    ErrorCode::InternalError,
                    "state cache PLE transaction row count is inconsistent"};
            }
            if (!cache.ple_device_state
                && committed_rows != transaction.ple_done
                && committed_rows > 0
                && cache.ple->rows.size() <= committed_rows)
            {
                return Error{
                    ErrorCode::InternalError,
                    "state cache PLE transaction is missing a committed row"};
            }
        }
        if (!cache.recurrent_device_state
            && !cache.recurrent
            && (cache.first_slot != 0 || transaction.initial_first_slot != 0))
        {
            return Error{
                ErrorCode::UnsupportedModel,
                "state cache transaction does not support a sliding KV ring"};
        }
    }

    for (LayerCache& cache : caches)
    {
        LayerCacheTransaction& transaction = cache.transaction;
        if (!transaction.active)
            continue;
        if (!window_mode && cache.recurrent_device_state
            && cache.recurrent_device_state->has_active_transaction()
            && !cache.recurrent_device_state->prepare_transaction_finish(committed_rows,
                                                                         transaction.recorded_rows))
        {
            return Error{
                ErrorCode::InternalError,
                "failed to restore Vulkan Gated DeltaNet transaction"};
        }
        if (cache.ple_device_state
            && !cache.ple_device_state->prepare_transaction_finish(committed_rows,
                                                                   transaction.ple_done))
        {
            return Error{
                ErrorCode::InternalError,
                window_mode
                    ? "failed to restore Vulkan PLE verification window"
                    : "failed to restore Vulkan PLE transaction"};
        }
    }

    for (LayerCache& cache : caches)
    {
        if (!cache.transaction.active)
            continue;
        if (!window_mode && cache.recurrent_device_state)
            cache.recurrent_device_state->complete_transaction();
        if (cache.ple_device_state)
        {
            cache.ple_device_state->complete_transaction();
            if (committed_rows == 0 && !cache.transaction.had_ple_device)
                cache.ple_device_state.reset();
        }
    }

    for (LayerCache& cache : caches)
    {
        LayerCacheTransaction& transaction = cache.transaction;
        if (!transaction.active)
            continue;
        if (cache.recurrent_device_state || cache.recurrent)
        {
            if (!window_mode && !cache.recurrent_device_state
                && (!committed_rows || committed_rows < transaction.recorded_rows))
            {
                auto& rows = cache.recurrent->rows;
                if (rows.empty() || rows[committed_rows].data.empty())
                    cache.recurrent.reset();
                else
                    std::swap(cache.recurrent->state, rows[committed_rows]);
            }
            cache.recurrent_tokens = transaction.initial_recurrent_tokens + committed_rows;
        }
        else
        {
            rollback_qsa_cache(cache, committed_rows, !window_mode);
            if (!window_mode
                && transaction.initial_token_count == 0
                && committed_rows == 0
                && cache.vulkan_attention_cache)
            {
                cache.vulkan_attention_cache.reset();
                cache.capacity_tokens = 0;
                cache.device_allocated_size = 0;
                cache.vulkan_attention_state_unknown = false;
            }
        }
        restore_ple_snapshot(cache, committed_rows);
        if (cache.recurrent_device_state || cache.qsa_device_state || cache.ple_device_state)
            refresh_gdn_size(cache);
        transaction = {};
    }
    return {};
}

Result<void> finish_state_cache_transaction(Span<LayerCache> caches,
                                            size_t committed_rows)
{
    return finish_transaction_impl(caches, committed_rows, false);
}

Result<void> finish_state_cache_window_transaction(Span<LayerCache> caches,
                                                   size_t committed_rows)
{
    return finish_transaction_impl(caches, committed_rows, true);
}

} // namespace moe
} // namespace ncnn
