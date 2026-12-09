#include "statecache.h"

#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/net/residual_layer.h"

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

Result<void> begin_state_cache_transaction(std::span<LayerCache> caches,
                                           size_t expected_rows)
{
    for (const LayerCache& cache : caches)
    {
        if (cache.transaction.active)
        {
            return Error{
                ErrorCode::InternalError,
                "state cache transaction is already active"};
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

    std::vector<RecurrentState_vulkan*> device_transactions;
    std::vector<PleState_vulkan*> ple_transactions;
    try
    {
        device_transactions.reserve(caches.size());
        ple_transactions.reserve(caches.size());
    }
    catch (...)
    {
        return Error{
            ErrorCode::InternalError,
            "failed to reserve state cache transaction metadata"};
    }
    const auto abort_device_transactions = [&]() noexcept {
        for (RecurrentState_vulkan* state : device_transactions)
            state->complete_transaction();
        for (PleState_vulkan* state : ple_transactions)
            state->complete_transaction();
        for (LayerCache& cleanup_cache : caches)
        {
            if (cleanup_cache.recurrent_device_state || cleanup_cache.ple_device_state || cleanup_cache.qsa_device_state)
                refresh_gdn_size(cleanup_cache);
        }
    };
    for (LayerCache& cache : caches)
    {
        if (cache.recurrent_device_state)
        {
            if (!cache.recurrent_device_state->begin_transaction(expected_rows))
            {
                abort_device_transactions();
                return Error{
                    ErrorCode::InternalError,
                    "failed to begin Vulkan Gated DeltaNet transaction"};
            }
            device_transactions.push_back(cache.recurrent_device_state.get());
            refresh_gdn_size(cache);
        }
        if (cache.ple_device_state)
        {
            if (!cache.ple_device_state->begin_transaction(expected_rows))
            {
                abort_device_transactions();
                return Error{
                    ErrorCode::InternalError,
                    "failed to begin Vulkan PLE transaction"};
            }
            ple_transactions.push_back(cache.ple_device_state.get());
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
            transaction.initial.recurrent_convolution.clear();
            transaction.initial.recurrent_state.clear();
            transaction.rows.clear();
            if (!cache.recurrent_convolution.empty()
                || !cache.recurrent_state.empty())
            {
                capture_gdn(cache,
                            transaction.initial);
                transaction.rows.resize(expected_rows > 0 ? expected_rows - 1 : 0);
            }
            transaction.initial_qsa.block_keys_size = cache.qsa_block_keys.size();
            transaction.initial_qsa.index_key_tail = cache.qsa_index_key_tail;
            transaction.initial_qsa.valid = true;
            transaction.qsa_rows.clear();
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
        {
            LayerCacheTransaction& transaction = cache.transaction;
            transaction.active = false;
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
        abort_device_transactions();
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

Result<void> finish_state_cache_transaction(std::span<LayerCache> caches,
                                            size_t committed_rows)
{
    for (const LayerCache& cache : caches)
    {
        const LayerCacheTransaction& transaction = cache.transaction;
        if (!transaction.active)
            continue;
        if (committed_rows > transaction.recorded_rows
            || (committed_rows != 0
                && transaction.recorded_rows
                       != transaction.expected_rows))
        {
            return Error{
                ErrorCode::InternalError,
                "state cache transaction row count is inconsistent"};
        }
        if ((!cache.recurrent_convolution.empty()
             || !cache.recurrent_state.empty())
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
            && (cache.first_slot != 0
                || transaction.initial_first_slot != 0))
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
        if (cache.recurrent_device_state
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
                "failed to restore Vulkan PLE transaction"};
        }
    }

    for (LayerCache& cache : caches)
    {
        if (!cache.transaction.active)
            continue;
        if (cache.recurrent_device_state)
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

        const bool gated_delta = cache.recurrent_device_state
                                 || !transaction.initial.recurrent_convolution.empty()
                                 || !transaction.initial.recurrent_state.empty()
                                 || !cache.recurrent_convolution.empty()
                                 || !cache.recurrent_state.empty();
        if (gated_delta)
        {
            if (committed_rows == 0)
            {
                if (!cache.recurrent_device_state)
                    restore_gdn(cache, transaction.initial);
            }
            else if (committed_rows < transaction.recorded_rows)
            {
                if (!cache.recurrent_device_state)
                {
                    restore_gdn(cache,
                                transaction.rows[committed_rows - 1]);
                }
            }
            cache.recurrent_tokens = transaction.initial_recurrent_tokens
                                     + committed_rows;
        }
        else
        {
            cache.start_position = transaction.initial_start_position;
            cache.first_slot = transaction.initial_first_slot;
            cache.token_count = transaction.initial_token_count + committed_rows;
            if (cache.qsa_device_state)
            {
                if (transaction.initial_token_count == 0 && committed_rows == 0)
                    cache.qsa_device_state.reset();
                else
                    cache.qsa_device_state->rollback(static_cast<uint32_t>(transaction.initial_token_count + committed_rows));
            }
            else if (committed_rows == 0)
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
            if (transaction.initial_token_count == 0
                && committed_rows == 0
                && cache.vulkan_attention_cache)
            {
                cache.vulkan_attention_cache.reset();
                cache.capacity_tokens = 0;
                cache.device_allocated_size = 0;
                cache.vulkan_attention_state_unknown = false;
            }
        }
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
        if (cache.recurrent_device_state || cache.qsa_device_state || cache.ple_device_state)
        {
            refresh_gdn_size(cache);
        }
        transaction.active = false;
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
    return {};
}

} // namespace moe
} // namespace ncnn
