#include "statecache.h"

#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/net/residual_layer.h"
#include "ncnn/moe/compat.h"

namespace ncnn {
namespace moe {

static void refresh_gdn_size(LayerCache& cache) noexcept
{
    cache.device_allocated_size = cache.recurrent_device_state ? cache.recurrent_device_state->allocated_bytes() : 0;
    if (cache.qsa_device_state)
        cache.device_allocated_size += cache.qsa_device_state->allocated_bytes();
    if (cache.ple_device_state)
        cache.device_allocated_size += cache.ple_device_state->allocated_bytes();
}

static void capture_gdn(const LayerCache& cache,
                        RecurrentSnapshot& snapshot)
{
    snapshot.recurrent_convolution = cache.recurrent_convolution;
    snapshot.recurrent_state = cache.recurrent_state;
}

static void restore_gdn(LayerCache& cache,
                        RecurrentSnapshot& snapshot) noexcept
{
    cache.recurrent_convolution.swap(snapshot.recurrent_convolution);
    cache.recurrent_state.swap(snapshot.recurrent_state);
}

static void clear_transaction(LayerCacheTransaction& transaction) noexcept
{
    transaction.active = false;
    transaction.window = false;
    transaction.expected_rows = 0;
    transaction.recorded_rows = 0;
    transaction.ple_done = 0;
    transaction.initial.recurrent_convolution.clear();
    transaction.initial.recurrent_state.clear();
    transaction.rows.clear();
    transaction.initial_qsa = {};
    transaction.qsa_rows.clear();
    transaction.initial_ple = {};
    transaction.ple_rows.clear();
    transaction.had_ple_device = false;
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
    if (!allow_host_rows)
        return;
    if (committed_rows == 0)
    {
        cache.qsa_block_keys.resize(std::min(cache.qsa_block_keys.size(), transaction.initial_qsa.block_keys_size));
        cache.qsa_index_key_tail = std::move(transaction.initial_qsa.index_key_tail);
    }
    else if (committed_rows < transaction.recorded_rows)
    {
        QsaSnapshot& snapshot = transaction.qsa_rows[committed_rows - 1];
        cache.qsa_block_keys.resize(std::min(cache.qsa_block_keys.size(), snapshot.block_keys_size));
        cache.qsa_index_key_tail = std::move(snapshot.index_key_tail);
    }
}

static void restore_ple_snapshot(LayerCache& cache, size_t committed_rows)
{
    LayerCacheTransaction& transaction = cache.transaction;
    if (committed_rows == 0 && transaction.initial_ple.valid)
    {
        cache.ple_token_history = std::move(transaction.initial_ple.token_history);
        cache.ple_first_slot = transaction.initial_ple.first_slot;
        if (!cache.ple_device_state)
            cache.ple_convolution_state = std::move(transaction.initial_ple.convolution_state);
    }
    else if (committed_rows < transaction.ple_done && committed_rows > 0)
    {
        PleSnapshot& snapshot = transaction.ple_rows[committed_rows - 1];
        cache.ple_token_history = std::move(snapshot.token_history);
        cache.ple_first_slot = snapshot.first_slot;
        if (!cache.ple_device_state)
            cache.ple_convolution_state = std::move(snapshot.convolution_state);
    }
}

static bool has_gated_delta_state(const LayerCache& cache) noexcept
{
    const LayerCacheTransaction& transaction = cache.transaction;
    return cache.recurrent_device_state
           || !transaction.initial.recurrent_convolution.empty()
           || !transaction.initial.recurrent_state.empty()
           || !cache.recurrent_convolution.empty()
           || !cache.recurrent_state.empty();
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
                && (!cache.recurrent_convolution.empty()
                    || !cache.recurrent_state.empty()))
            {
                return Error{
                    ErrorCode::UnsupportedModel,
                    "state cache verification window requires Vulkan recurrent state"};
            }
            if (!cache.qsa_device_state
                && (!cache.qsa_block_keys.empty()
                    || !cache.qsa_index_key_tail.empty()))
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
            && cache.recurrent_convolution.empty()
            && cache.recurrent_state.empty()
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
            transaction.initial.recurrent_convolution.clear();
            transaction.initial.recurrent_state.clear();
            transaction.rows.clear();
            if (!window
                && (!cache.recurrent_convolution.empty()
                    || !cache.recurrent_state.empty()))
            {
                capture_gdn(cache,
                            transaction.initial);
                transaction.rows.resize(expected_rows > 0 ? expected_rows - 1 : 0);
            }
            transaction.initial_qsa.block_keys_size = cache.qsa_block_keys.size();
            transaction.initial_qsa.index_key_tail = cache.qsa_index_key_tail;
            transaction.initial_qsa.valid = true;
            transaction.qsa_rows.clear();
            if (!window)
                transaction.qsa_rows.resize(expected_rows > 0 ? expected_rows - 1 : 0);
            transaction.initial_ple.token_history = cache.ple_token_history;
            transaction.initial_ple.convolution_state = cache.ple_convolution_state;
            transaction.initial_ple.first_slot = cache.ple_first_slot;
            transaction.initial_ple.valid = true;
            transaction.had_ple_device = static_cast<bool>(cache.ple_device_state);
            transaction.ple_rows.clear();
            transaction.ple_rows.resize(expected_rows > 0 ? expected_rows - 1 : 0);
            transaction.active = true;
        }
    }
    catch (...)
    {
        for (LayerCache& cache : caches)
            clear_transaction(cache.transaction);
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
    if (cache.recurrent_convolution.size() == convolution_elements
        && cache.recurrent_state.size() == state_elements)
        return;
    cache.recurrent_convolution.assign(convolution_elements, 0.0f);
    cache.recurrent_state.assign(state_elements, 0.0f);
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
        && (!cache.qsa_block_keys.empty() || !cache.qsa_index_key_tail.empty())
        && transaction.recorded_rows < transaction.expected_rows)
    {
        const size_t index = transaction.recorded_rows - 1;
        if (transaction.qsa_rows.size() <= index)
            transaction.qsa_rows.resize(index + 1);
        transaction.qsa_rows[index].block_keys_size = cache.qsa_block_keys.size();
        transaction.qsa_rows[index].index_key_tail = cache.qsa_index_key_tail;
        transaction.qsa_rows[index].valid = true;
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
        const size_t index = transaction.ple_done - 1;
        if (transaction.ple_rows.size() <= index)
            transaction.ple_rows.resize(index + 1);
        PleSnapshot& snapshot = transaction.ple_rows[index];
        snapshot.token_history = cache.ple_token_history;
        if (!cache.ple_device_state)
            snapshot.convolution_state = cache.ple_convolution_state;
        snapshot.first_slot = cache.ple_first_slot;
        snapshot.valid = true;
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
        const size_t index = transaction.ple_done - 1;
        if (transaction.ple_rows.size() <= index)
            transaction.ple_rows.resize(index + 1);
        PleSnapshot& snapshot = transaction.ple_rows[index];
        snapshot.token_history.assign(history_after_row.begin(), history_after_row.end());
        snapshot.first_slot = first_slot;
        snapshot.valid = true;
    }
}

void record_recurrent_cache_row(LayerCache& cache)
{
    LayerCacheTransaction& transaction = cache.transaction;
    if (!transaction.active)
        return;
    ++transaction.recorded_rows;
    if (transaction.recorded_rows < transaction.expected_rows
        && !cache.recurrent_device_state)
    {
        const size_t index = transaction.recorded_rows - 1;
        if (transaction.rows.size() <= index)
            transaction.rows.resize(index + 1);
        capture_gdn(cache, transaction.rows[index]);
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
        if ((!cache.recurrent_convolution.empty() || !cache.recurrent_state.empty())
            && committed_rows != transaction.recorded_rows
            && committed_rows > 0
            && transaction.rows.size() < committed_rows)
        {
            return Error{
                ErrorCode::InternalError,
                "state cache transaction is missing a committed row"};
        }
        if (!cache.qsa_device_state
            && (!cache.qsa_block_keys.empty() || !cache.qsa_index_key_tail.empty()
                || transaction.initial_qsa.block_keys_size != 0
                || !transaction.initial_qsa.index_key_tail.empty())
            && committed_rows != transaction.recorded_rows
            && committed_rows > 0
            && (transaction.qsa_rows.size() < committed_rows
                || !transaction.qsa_rows[committed_rows - 1].valid))
        {
            return Error{
                ErrorCode::InternalError,
                "state cache QSA transaction is missing a committed row"};
        }
        if (cache.ple_device_state || !transaction.initial_ple.convolution_state.empty()
            || !cache.ple_convolution_state.empty())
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
                && (transaction.ple_rows.size() < committed_rows
                    || !transaction.ple_rows[committed_rows - 1].valid))
            {
                return Error{
                    ErrorCode::InternalError,
                    "state cache PLE transaction is missing a committed row"};
            }
        }
        if (!cache.recurrent_device_state
            && cache.recurrent_convolution.empty()
            && cache.recurrent_state.empty()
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
        if (has_gated_delta_state(cache))
        {
            if (!window_mode && !cache.recurrent_device_state)
            {
                if (committed_rows == 0)
                    restore_gdn(cache, transaction.initial);
                else if (committed_rows < transaction.recorded_rows)
                    restore_gdn(cache, transaction.rows[committed_rows - 1]);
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
        clear_transaction(transaction);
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
