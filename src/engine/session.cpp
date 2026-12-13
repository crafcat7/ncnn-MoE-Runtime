#include "ncnn/moe/session.h"

#include "executor.h"
#include "graphresources.h"
#include "sessionstate.h"
#include "expertbackend.h"
#include "storage/expertcache.h"
#include "graph/compiledmodel.h"
#include "kernels/fastmath.h"
#include "kernels/latentattention.h"
#include "kernels/statecache.h"
#include "kernels/vector.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

[[nodiscard]] static Result<void> validate_sampling_options(const SamplingOptions& opt);

[[nodiscard]] static Result<float> sampling_distribution_into(std::span<const float> logits,
                                                              const SamplingOptions& opt,
                                                              std::vector<SampledToken>& candidates,
                                                              std::vector<int32_t>& token_ids,
                                                              std::vector<float>& exp_values);

[[nodiscard]] static float candidate_probability(std::span<const SampledToken> candidates,
                                                 int32_t token_id) noexcept;

[[nodiscard]] static Result<SampledToken> sample_residual_distribution(std::span<const SampledToken> target,
                                                                       std::span<const SampledToken> draft,
                                                                       size_t vocabulary_size,
                                                                       std::vector<float>& residual,
                                                                       std::mt19937_64& random_generator);

static constexpr const char* token_id_error_message = "token id is outside the model vocabulary";
static constexpr const char* execution_failure_error_message = "session is unavailable after an execution failure; reset is required";

[[nodiscard]] static Result<void> validate_token_ids(const MoeModelDescriptor& descriptor,
                                                     std::span<const int32_t> input_ids)
{
    for (int32_t token_id : input_ids)
    {
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= descriptor.vocabulary_size)
            return Error{ErrorCode::InvalidArgument, token_id_error_message};
    }
    return {};
}

[[nodiscard]] static Result<void> validate_execution_state(const SessionState& state)
{
    if (state.execution_failed)
        return Error{ErrorCode::InternalError, execution_failure_error_message};
    return {};
}

uint32_t Session::context_limit(const MoeModelDescriptor& descriptor) noexcept
{
    if (descriptor.layers.empty())
        return 0;
    const AttentionDescriptor& attention = descriptor.layers.front().attention;
    return attention.kind == AttentionKind::None ? 0 : attention.max_context_length;
}

Session::Session(ModelPtr _model, const SessionOptions& opt)
    : model(std::move(_model)),
      state(new SessionState),
      random_generator(opt.sampling_seed),
      prefill_chunk_size(opt.prefill_chunk_size),
      use_speculative_context(opt.use_speculative_context)
{
    state->use_speculative_context = use_speculative_context;
}

Session::~Session() = default;

static uint64_t counter_delta(uint64_t current, uint64_t baseline) noexcept
{
    return current >= baseline ? current - baseline : 0;
}

static RuntimeMetricCounters metric_counters(const SessionStatistics& stats,
                                             const RuntimeMetricCounters* baseline)
{
    const RuntimeMetricCounters empty;
    const RuntimeMetricCounters& start = baseline == nullptr ? empty : *baseline;
    RuntimeMetricCounters result;
    result.prefill_tokens = counter_delta(stats.prefill_tokens, start.prefill_tokens);
    result.decode_tokens = counter_delta(stats.decode_tokens, start.decode_tokens);
    result.expert_assignments = counter_delta(stats.expert_assignments, start.expert_assignments);
    result.expert_batches = counter_delta(stats.expert_batches, start.expert_batches);
    result.expert_cpu_batches = counter_delta(stats.expert_cpu_batches, start.expert_cpu_batches);
    result.expert_cpu_routes = counter_delta(stats.expert_cpu_routes, start.expert_cpu_routes);
    result.expert_gpu_routes = counter_delta(stats.expert_gpu_routes, start.expert_gpu_routes);
    result.expert_cpu_fallbacks = counter_delta(stats.expert_cpu_fallbacks, start.expert_cpu_fallbacks);
    result.speculative_proposals = counter_delta(stats.speculative_proposals, start.speculative_proposals);
    result.speculative_draft_tokens = counter_delta(stats.speculative_draft_tokens, start.speculative_draft_tokens);
    result.speculative_accepted_tokens = counter_delta(stats.speculative_accepted_tokens, start.speculative_accepted_tokens);
    result.expert_cache_hits = counter_delta(stats.expert_cache_hits, start.expert_cache_hits);
    result.expert_cache_misses = counter_delta(stats.expert_cache_misses, start.expert_cache_misses);
    result.expert_io_bytes = counter_delta(stats.expert_cache_bytes_read, start.expert_io_bytes);
    result.expert_cache_resident_size = stats.expert_cache_resident_size;
    result.expert_gpu_cache_hits = counter_delta(stats.expert_gpu_cache_hits, start.expert_gpu_cache_hits);
    result.expert_gpu_cache_misses = counter_delta(stats.expert_gpu_cache_misses, start.expert_gpu_cache_misses);
    result.expert_gpu_cache_stores = counter_delta(stats.expert_gpu_cache_stores, start.expert_gpu_cache_stores);
    result.expert_gpu_cache_evictions = counter_delta(stats.expert_gpu_cache_evictions, start.expert_gpu_cache_evictions);
    result.expert_gpu_cache_resident_size = stats.expert_gpu_cache_resident_size;
    result.expert_gpu_cache_pending_size = stats.expert_gpu_cache_pending_size;
    result.expert_gpu_executions = counter_delta(stats.expert_gpu_executions, start.expert_gpu_executions);
    result.expert_gpu_execution_failures = counter_delta(stats.expert_gpu_execution_failures, start.expert_gpu_execution_failures);
    result.gpu_submit_count = counter_delta(stats.vulkan_compute_submissions, start.gpu_submit_count);
    result.vulkan_linear_dispatches = counter_delta(stats.vulkan_linear_dispatches, start.vulkan_linear_dispatches);
    result.vulkan_int4_dispatches = counter_delta(stats.vulkan_int4_dispatches, start.vulkan_int4_dispatches);
    result.vulkan_attention_blocks = counter_delta(stats.vulkan_attention_blocks, start.vulkan_attention_blocks);
    result.vulkan_batch_uploads = counter_delta(stats.vulkan_batch_uploads, start.vulkan_batch_uploads);
    result.vulkan_batch_downloads = counter_delta(stats.vulkan_batch_downloads, start.vulkan_batch_downloads);
    result.vulkan_attention_qkv_rope_fusions = counter_delta(stats.vulkan_attention_qkv_rope_fusions,
                                                             start.vulkan_attention_qkv_rope_fusions);
    result.vulkan_attention_device_rope_fusions = counter_delta(stats.vulkan_attention_device_rope_fusions,
                                                                start.vulkan_attention_device_rope_fusions);
    result.vulkan_attention_qkv_ring_fusions = counter_delta(stats.vulkan_attention_qkv_ring_fusions,
                                                             start.vulkan_attention_qkv_ring_fusions);
    result.vulkan_attention_cpu_fallbacks = counter_delta(stats.vulkan_attention_cpu_fallbacks,
                                                          start.vulkan_attention_cpu_fallbacks);
    result.vulkan_recurrent_submissions = counter_delta(stats.vulkan_recurrent_submissions,
                                                        start.vulkan_recurrent_submissions);
    result.kv_cache_logical_size = stats.kv_cache_logical_size;
    result.kv_cache_allocated_size = stats.kv_cache_allocated_size;
    return result;
}

static void apply_cache_stats(SessionStatistics& stats, const ExpertCacheStatistics& cache)
{
    stats.expert_cache_hits = cache.hits;
    stats.expert_cache_misses = cache.misses;
    stats.expert_cache_bytes_read = cache.bytes_read;
    stats.expert_cache_resident_size = cache.resident_size;
}

static void apply_backend_stats(SessionStatistics& stats, const ExpertBackendStatistics& backend)
{
    stats.expert_gpu_cache_hits = backend.hits;
    stats.expert_gpu_cache_misses = backend.misses;
    stats.expert_gpu_cache_stores = backend.stores;
    stats.expert_gpu_cache_evictions = backend.evictions;
    stats.expert_gpu_cache_resident_size = backend.resident_size;
    stats.expert_gpu_cache_pending_size = backend.pending_size;
    stats.expert_gpu_executions = backend.executions;
    stats.expert_gpu_execution_failures = backend.execution_failures;
}

SessionStatistics Session::snapshot_stats() const
{
    SessionStatistics result = stats;
    const CompiledModel& compiled = model_compiled(*model);
    if (compiled.expert_cache)
        apply_cache_stats(result, compiled.expert_cache->statistics());
    if (compiled.expert_backend)
        apply_backend_stats(result, compiled.expert_backend->statistics());
    return result;
}

SessionStatistics Session::statistics() const
{
    const std::lock_guard<std::mutex> lock(mutex);
    return snapshot_stats();
}

void Session::commit_execution(uint64_t prefill_tokens, uint64_t decode_tokens)
{
    stats = stats_scratch;
    stats.prefill_tokens += prefill_tokens;
    stats.decode_tokens += decode_tokens;
    token_count += prefill_tokens + decode_tokens;
    uint64_t kv_cache_logical_size = 0;
    uint64_t kv_cache_allocated_size = 0;
    for (const LayerCache& layer : state->layers)
    {
        kv_cache_logical_size += layer.logical_bytes();
        kv_cache_allocated_size += layer.allocated_bytes();
    }
    stats.kv_cache_logical_size = kv_cache_logical_size;
    stats.kv_cache_allocated_size = kv_cache_allocated_size;
    state->execution_failed = false;
}

Result<void> Session::prefill_unlocked(std::span<const int32_t> input_ids, const MultimodalPrefill* multimodal)
{
    auto valid_state = validate_execution_state(*state);
    if (!valid_state)
        return valid_state.error();
    if (input_ids.empty())
        return Error{ErrorCode::InvalidArgument, "prefill requires at least one token"};
    if (input_ids.size() > std::numeric_limits<uint32_t>::max())
        return Error{ErrorCode::InvalidArgument, "prefill token count exceeds uint32 range"};
    const uint32_t max_context_length = context_limit(model->descriptor());
    if (max_context_length > 0 && input_ids.size() > max_context_length - std::min<uint64_t>(token_count, max_context_length))
        return Error{ErrorCode::InvalidArgument, "prefill exceeds the model context length"};
    auto valid_tokens = validate_token_ids(model->descriptor(), input_ids);
    if (!valid_tokens)
        return valid_tokens.error();

    const uint32_t hidden_size = model->descriptor().hidden_size;
    if (multimodal != nullptr)
    {
        for (const MultimodalEmbeddingSpan& span : multimodal->embedding_spans)
        {
            if (span.values.size() % hidden_size != 0)
                return Error{ErrorCode::InvalidArgument, "multimodal embeddings do not match the hidden size"};
            const size_t rows = span.values.size() / hidden_size;
            if (rows != 0
                && (span.row_begin >= input_ids.size()
                    || rows > input_ids.size() - span.row_begin))
            {
                return Error{ErrorCode::InvalidArgument, "multimodal embedding rows are outside the prompt"};
            }
        }
        if (!multimodal->mrope_positions.empty()
            && multimodal->mrope_positions.size() != input_ids.size() * 3)
        {
            return Error{ErrorCode::InvalidArgument, "mRoPE positions do not cover the prompt"};
        }
        state->use_speculative_context = false;
    }

    const CompiledModel& compiled = model_compiled(*model);
    state->planned_context = std::max<uint64_t>(state->planned_context, token_count + input_ids.size());
    state->execution_failed = true;
    stats_scratch = stats;
    SessionStatistics& updated_statistics = stats_scratch;
    size_t processed_tokens = 0;
    // Device workspaces and resident graph resources are planned for
    // default_prefill_rows; never run a larger default prefill chunk than the
    // plan anticipates on Vulkan sessions. An explicit chunk size still wins.
    size_t chunk_cap = prefill_chunk_size;
    if (chunk_cap == 0 && !compiled.memory_plan.gpu_devices.empty())
        chunk_cap = default_prefill_rows;
    while (processed_tokens < input_ids.size())
    {
        const size_t remaining_tokens = input_ids.size() - processed_tokens;
        size_t chunk_size = chunk_cap == 0 ? remaining_tokens
                                           : std::min<size_t>(remaining_tokens, chunk_cap);
        if (compiled.graph_resources && !compiled.memory_plan.gpu_devices.empty())
        {
            auto admitted = admit_prefill_chunk(compiled, chunk_size, state->planned_context);
            if (!admitted)
                return admitted.error();
            if (admitted.value() < chunk_size)
            {
                chunk_size = admitted.value();
                chunk_cap = chunk_size;
            }
        }
        const std::span<const int32_t> chunk = input_ids.subspan(processed_tokens, chunk_size);
        std::vector<EmbeddingOverride> overrides;
        if (multimodal != nullptr)
        {
            const size_t chunk_begin = processed_tokens;
            const size_t chunk_end = processed_tokens + chunk_size;
            for (const MultimodalEmbeddingSpan& span : multimodal->embedding_spans)
            {
                const size_t span_rows = span.values.size() / hidden_size;
                if (span_rows == 0)
                    continue;
                const size_t span_begin = span.row_begin;
                const size_t span_end = span_begin + span_rows;
                if (span_begin >= chunk_end || span_end <= chunk_begin)
                    continue;
                const size_t begin = std::max(span_begin, chunk_begin);
                const size_t end = std::min(span_end, chunk_end);
                EmbeddingOverride override;
                override.row_begin = begin - chunk_begin;
                override.modality = span.modality;
                override.values = span.values.subspan((begin - span_begin) * hidden_size,
                                                      (end - begin) * hidden_size);
                overrides.push_back(override);
            }
        }
        std::span<const int64_t> chunk_positions;
        if (multimodal != nullptr && !multimodal->mrope_positions.empty())
        {
            chunk_positions = multimodal->mrope_positions.subspan(processed_tokens * 3,
                                                                  chunk_size * 3);
        }
        const LogitsOutput logits_output = processed_tokens + chunk_size == input_ids.size()
                                               ? LogitsOutput::Last
                                               : LogitsOutput::None;
        auto executed = forward_model(compiled,
                                      chunk,
                                      updated_statistics,
                                      *state,
                                      token_count + processed_tokens,
                                      logits_output,
                                      overrides,
                                      chunk_positions);
        if (!executed)
            return executed.error();
        auto speculative_context = update_speculative_context(compiled,
                                                              updated_statistics,
                                                              *state);
        if (!speculative_context)
            return speculative_context.error();
        if (logits_output == LogitsOutput::Last)
        {
            if (state->logits.rows() != 1
                || state->logits.columns() != model->descriptor().vocabulary_size)
                return Error{ErrorCode::InternalError, "final prefill chunk produced an invalid logits row count"};
        }
        else if (state->logits.rows() != 0)
        {
            return Error{ErrorCode::InternalError, "intermediate prefill chunk produced unexpected logits"};
        }
        processed_tokens += chunk_size;
    }

    if (multimodal != nullptr && !multimodal->mrope_positions.empty())
    {
        int64_t maximum = multimodal->mrope_positions[0];
        for (const int64_t position : multimodal->mrope_positions)
            maximum = std::max(maximum, position);
        mrope_active = true;
        mrope_next_position = maximum + 1;
    }
    commit_execution(input_ids.size(), 0);

    return {};
}

Result<PrefillResult> Session::prefill(std::span<const int32_t> input_ids, const MultimodalPrefill* multimodal)
{
    const std::lock_guard<std::mutex> lock(mutex);
    try
    {
        PrefillResult result;
        // Reserve the public result before execution arms the failure marker.
        result.logits.reserve(model->descriptor().vocabulary_size);
        auto executed = prefill_unlocked(input_ids, multimodal);
        if (!executed)
            return executed.error();
        const std::span<const float> logits = state->logits.values();
        result.logits.assign(logits.begin(), logits.end());
        result.processed_tokens = static_cast<uint32_t>(input_ids.size());
        metrics_valid = false;
        return result;
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        return Error{ErrorCode::InternalError, "prefill failed"};
    }
}

Result<void> Session::decode_unlocked(int32_t input_id)
{
    auto valid_state = validate_execution_state(*state);
    if (!valid_state)
        return valid_state.error();
    const uint32_t max_context_length = context_limit(model->descriptor());
    if (max_context_length > 0 && token_count >= max_context_length)
        return Error{ErrorCode::InvalidArgument, "decode exceeds the model context length"};
    const std::array<int32_t, 1> input = {input_id};
    auto valid_tokens = validate_token_ids(model->descriptor(), input);
    if (!valid_tokens)
        return valid_tokens.error();
    const CompiledModel& compiled = model_compiled(*model);
    state->execution_failed = true;
    stats_scratch = stats;
    SessionStatistics& updated_statistics = stats_scratch;
    std::array<int64_t, 3> decode_position{};
    std::span<const int64_t> decode_positions;
    if (mrope_active)
    {
        decode_position = {mrope_next_position, mrope_next_position, mrope_next_position};
        decode_positions = decode_position;
    }
    auto executed = forward_model(compiled, input, updated_statistics, *state, token_count,
                                  LogitsOutput::All,
                                  std::span<const EmbeddingOverride>{},
                                  decode_positions);
    if (!executed)
        return executed.error();
    if (state->logits.rows() != 1
        || state->logits.columns() != model->descriptor().vocabulary_size)
    {
        return Error{ErrorCode::InternalError, "decode produced an invalid logits row"};
    }
    auto speculative_context = update_speculative_context(compiled,
                                                          updated_statistics,
                                                          *state);
    if (!speculative_context)
        return speculative_context.error();

    commit_execution(0, 1);
    if (mrope_active)
        ++mrope_next_position;

    return {};
}

Result<DecodeResult> Session::decode(int32_t input_id)
{
    const std::lock_guard<std::mutex> lock(mutex);
    try
    {
        DecodeResult result;
        // Reserve the public result before execution arms the failure marker.
        result.logits.reserve(model->descriptor().vocabulary_size);
        auto executed = decode_unlocked(input_id);
        if (!executed)
            return executed.error();
        const std::span<const float> logits = state->logits.values();
        result.logits.assign(logits.begin(), logits.end());
        result.sequence_length = token_count;
        metrics_valid = false;
        return result;
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        return Error{ErrorCode::InternalError, "decode failed"};
    }
}

Result<void> Session::reset()
{
    const std::lock_guard<std::mutex> lock(mutex);
    try
    {
        // Allocate before touching the live state so a failed reset leaves the
        // session usable instead of half-cleared.
        std::unique_ptr<SessionState> next(new SessionState);
        token_count = 0;
        mrope_active = false;
        mrope_next_position = 0;
        stats = {};
        stats_scratch = {};
        if (!generation_active)
        {
            next->expert_scratch.expert_workspaces = std::move(state->expert_scratch.expert_workspaces);
            next->attention_scratch = std::move(state->attention_scratch);
            next->attention_scratch.latent_row_contexts.clear();
            next->attention_scratch.latent_projected_compressed_counts.clear();
            next->attention_scratch.latent_caches.clear();
            next->hidden.swap(state->hidden);
            next->hidden.clear();
            next->final_norm.swap(state->final_norm);
            next->final_norm.clear();
            next->logits.swap(state->logits);
            next->logits.clear();
            next->lm_head_input.swap(state->lm_head_input);
            next->lm_head_input.clear();
        }
        state = std::move(next);
        state->use_speculative_context = use_speculative_context;
        metrics_base = {};
        metrics_valid = false;
        generation_active = false;
        generation_input_tokens = 0;
        generation_output_tokens = 0;
        generation_elapsed_microseconds = 0;
        generation_start_time = {};
        generation_first_token_time = {};
        return {};
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        return Error{ErrorCode::InternalError, "session reset failed"};
    }
}

static bool contains_token(const std::vector<int32_t>& tokens, int32_t token)
{
    return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

Result<GenerationResult> Session::generate(std::span<const int32_t> input_ids, const GenerationOptions& opt, TokenStreamCallback on_token, TokenTextDecoder decode_text, const MultimodalPrefill* multimodal)
{
    std::unique_lock<std::mutex> lock(mutex);
    auto valid_state = validate_execution_state(*state);
    if (!valid_state)
        return valid_state.error();
    if (opt.max_new_tokens == 0)
        return Error{ErrorCode::InvalidArgument, "max_new_tokens must be non-zero"};
    if (!std::isfinite(opt.speculative_confidence_threshold)
        || opt.speculative_confidence_threshold < 0.0f
        || opt.speculative_confidence_threshold > 1.0f)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "speculative_confidence_threshold must be in the range [0, 1]"};
    }
    auto valid_sampling = validate_sampling_options(opt.sampling);
    if (!valid_sampling)
        return valid_sampling.error();

    const CompiledModel& compiled = model_compiled(*model);
    // Keep device-weight admission out of the foreground generation path.
    const ScopedExpertBackendForeground expert_backend_foreground(compiled.expert_backend);

    try
    {
        begin_generation(input_ids.size());
        auto ret = generate_unlocked(input_ids, opt, on_token, decode_text, lock, multimodal);
        finish_generation();
        return ret;
    }
    catch (const std::exception& error)
    {
        if (!lock.owns_lock())
            lock.lock();
        finish_generation();
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        if (!lock.owns_lock())
            lock.lock();
        finish_generation();
        return Error{ErrorCode::InternalError, "generation failed"};
    }
}

Result<bool> Session::emit_token(StreamToken& token, const TokenStreamCallback& on_token, const TokenTextDecoder& decode_text, std::unique_lock<std::mutex>& lock)
{
    const uint64_t expected_token_count = token_count;
    if (generation_output_tokens == 0)
        generation_first_token_time = std::chrono::steady_clock::now();
    ++generation_output_tokens;

    bool continue_generation = true;
    lock.unlock();
    try
    {
        if (decode_text)
            token.text = decode_text(token.token_id);
        continue_generation = !on_token || on_token(token);
    }
    catch (...)
    {
        lock.lock();
        throw;
    }
    lock.lock();
    if (token_count != expected_token_count)
        return Error{ErrorCode::InvalidArgument, "generation callback modified the Session"};
    return continue_generation;
}

Result<GenerationResult> Session::generate_unlocked(std::span<const int32_t> input_ids, const GenerationOptions& opt, const TokenStreamCallback& on_token, const TokenTextDecoder& decode_text, std::unique_lock<std::mutex>& lock, const MultimodalPrefill* multimodal)
{
    const CompiledModel& compiled = model_compiled(*model);
    const bool use_speculative = use_speculative_context
                                 && opt.use_speculative
                                 && compiled.speculative.enabled();
    if (use_speculative
        && !state->use_speculative_context
        && token_count != 0)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "cannot enable speculative context after non-speculative decoding"};
    }
    state->use_speculative_context = use_speculative && multimodal == nullptr;
    auto prefill_result = prefill_unlocked(input_ids, multimodal);
    if (!prefill_result)
        return prefill_result.error();

    if (use_speculative && multimodal == nullptr)
        return generate_speculative(opt, on_token, decode_text, lock);

    GenerationResult result;
    result.tokens.reserve(opt.max_new_tokens);
    for (uint32_t index = 0; index < opt.max_new_tokens; ++index)
    {
        auto sampled = sample_unlocked(state->logits.values(), opt.sampling);
        if (!sampled)
            return sampled.error();

        StreamToken token;
        token.index = index;
        token.token_id = sampled.value().token_id;
        token.probability = sampled.value().probability;
        token.is_stop_token = contains_token(opt.stop_tokens, token.token_id);

        auto callback = emit_token(token, on_token, decode_text, lock);
        if (!callback)
            return callback.error();
        result.tokens.push_back(std::move(token));
        if (!callback.value())
        {
            result.stopped_by_callback = true;
            break;
        }
        if (result.tokens.back().is_stop_token)
        {
            result.stopped_by_stop_token = true;
            break;
        }
        if (index + 1 == opt.max_new_tokens)
            break;

        auto decoded = decode_unlocked(token.token_id);
        if (!decoded)
            return decoded.error();
    }
    return result;
}

Result<GenerationResult> Session::generate_speculative(const GenerationOptions& opt, const TokenStreamCallback& on_token, const TokenTextDecoder& decode_text, std::unique_lock<std::mutex>& lock)
{
    const CompiledModel& compiled = model_compiled(*model);
    GenerationResult result;
    result.tokens.reserve(opt.max_new_tokens);
    const bool use_mtp = compiled.speculative.kind
                         == SpeculativeModelKind::Mtp;
    const auto begin_cache =
        [use_mtp](std::span<LayerCache> caches,
                  size_t expected_rows,
                  bool window = false) -> Result<void> {
        if (use_mtp)
        {
            return begin_state_cache_transaction(caches,
                                                 expected_rows,
                                                 window);
        }
        begin_latent_cache_transaction(caches);
        return {};
    };
    const auto finish_cache =
        [this, use_mtp](std::span<LayerCache> caches,
                        size_t committed_rows) -> Result<void> {
        const bool previous_execution_failure = state->execution_failed;
        state->execution_failed = true;
        auto finished = use_mtp
                            ? finish_state_cache_transaction(caches,
                                                             committed_rows)
                            : finish_latent_cache_transaction(caches,
                                                              committed_rows);
        if (finished)
            state->execution_failed = previous_execution_failure;
        return finished;
    };
    // Once the accepted-prefix replay starts, a thrown allocation can leave the
    // recurrent state half advanced; keep the session failed instead of aborting
    // the window transaction into counters that no longer match the state.
    bool verify_window_replay_started = false;
    try
    {
        auto initial = sample_unlocked(state->logits.values(), opt.sampling);
        if (!initial)
            return initial.error();
        StreamToken initial_token;
        initial_token.index = 0;
        initial_token.token_id = initial.value().token_id;
        initial_token.probability = initial.value().probability;
        initial_token.is_stop_token = contains_token(opt.stop_tokens, initial_token.token_id);
        auto callback = emit_token(initial_token, on_token, decode_text, lock);
        if (!callback)
            return callback.error();
        result.tokens.push_back(std::move(initial_token));
        if (!callback.value())
        {
            result.stopped_by_callback = true;
            return result;
        }
        if (result.tokens.back().is_stop_token)
        {
            result.stopped_by_stop_token = true;
            return result;
        }

        std::vector<int32_t> verify_input_ids;
        std::vector<float> accepted_probabilities;
        std::vector<SampledToken> output_tokens;
        SpeculativeProposal proposal;
        bool speculative_active = true;
        // The MTP verification rows run as one batched target forward when the
        // model uses the continuous gated residual chain: the recurrent mixer
        // keeps its window prefix while the window runs, and the accepted prefix
        // is replayed before the logical cache counters advance.
        bool window_verify = use_mtp && compiled.gated_residual_chain;
        if (window_verify)
        {
            // A PLE without a convolution ring has no per-row state to restore,
            // and the window PLE replay path assumes a ring.
            for (const CompiledLayerPlan& layer : compiled.net.layer_plans)
            {
                if (layer.ple.enabled() && layer.ple.convolution_kernel_size <= 1)
                {
                    window_verify = false;
                    break;
                }
            }
        }
        const uint32_t mtp_hidden_columns = compiled.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual
                                                ? compiled.descriptor.hidden_size * compiled.descriptor.hyper_connection_multiplier
                                                : compiled.descriptor.hidden_size;
        // MTP drafting costs a full draft layer per proposal; stop paying for it
        // when the draft keeps being rejected.
        size_t consecutive_rejected_proposals = 0;
        while (result.tokens.size() < opt.max_new_tokens)
        {
            verify_input_ids.clear();
            accepted_probabilities.clear();
            output_tokens.clear();
            const int32_t anchor = result.tokens.back().token_id;
            const size_t remaining = opt.max_new_tokens - result.tokens.size();
            if (remaining == 1 || !speculative_active)
            {
                proposal = {};
                auto decoded = decode_unlocked(anchor);
                if (!decoded)
                    return decoded.error();
                auto sampled = sample_unlocked(state->logits.values(), opt.sampling);
                if (!sampled)
                    return sampled.error();
                StreamToken token;
                token.index = static_cast<uint32_t>(result.tokens.size());
                token.token_id = sampled.value().token_id;
                token.probability = sampled.value().probability;
                token.is_stop_token = contains_token(opt.stop_tokens, token.token_id);
                auto callback = emit_token(token, on_token, decode_text, lock);
                if (!callback)
                    return callback.error();
                result.tokens.push_back(std::move(token));
                if (!callback.value())
                {
                    result.stopped_by_callback = true;
                    break;
                }
                if (result.tokens.back().is_stop_token)
                {
                    result.stopped_by_stop_token = true;
                    break;
                }
                continue;
            }
            auto draft_transaction = begin_cache(state->speculative_layers,
                                                 compiled.speculative.block_size);
            if (!draft_transaction)
                return draft_transaction.error();
            auto proposed = propose_speculative(compiled,
                                                anchor,
                                                stats,
                                                *state,
                                                token_count,
                                                proposal,
                                                [this, &opt](std::span<const float> draft_logits)
                                                    -> Result<int32_t> {
                                                    auto sampled = sample_unlocked(draft_logits,
                                                                                   opt.sampling);
                                                    if (!sampled)
                                                        return sampled.error();
                                                    return sampled.value().token_id;
                                                });
            auto discarded_draft_cache = finish_cache(state->speculative_layers,
                                                      proposed
                                                          ? proposal.committed_context_rows
                                                          : 0);
            if (!discarded_draft_cache)
                return discarded_draft_cache.error();
            if (!proposed)
                return proposed.error();
            size_t draft_count = std::min(proposal.token_ids.size(),
                                          remaining - 1);
            if (opt.speculative_max_draft_tokens != 0)
            {
                draft_count = std::min(draft_count,
                                       static_cast<size_t>(opt.speculative_max_draft_tokens));
            }
            if (opt.speculative_confidence_threshold > 0.0f
                && !proposal.confidence_logits.empty())
            {
                draft_count = std::min(draft_count,
                                       proposal.confidence_logits.size());
                for (size_t index = 0; index < draft_count; ++index)
                {
                    const float confidence = 1.0f
                                             / (1.0f
                                                + float_approximate_exp(-proposal.confidence_logits[index]));
                    if (confidence
                        < opt.speculative_confidence_threshold)
                    {
                        draft_count = index;
                        break;
                    }
                }
            }
            if (draft_count == 0)
            {
                speculative_active = false;
                continue;
            }
            verify_input_ids.reserve(draft_count + 1);
            verify_input_ids.push_back(anchor);
            verify_input_ids.insert(verify_input_ids.end(),
                                    proposal.token_ids.begin(),
                                    proposal.token_ids.begin() + draft_count);

            stats_scratch = stats;
            auto target_transaction = begin_cache(state->layers,
                                                  verify_input_ids.size(),
                                                  window_verify);
            if (!target_transaction && window_verify)
            {
                auto transaction_error = target_transaction.error();
                // A cache layout without device recurrent state cannot run the
                // verification window; the sequential transaction stays available.
                if (transaction_error.code != ErrorCode::UnsupportedModel)
                    return transaction_error;
                window_verify = false;
                target_transaction = begin_cache(state->layers,
                                                 verify_input_ids.size(),
                                                 false);
            }
            if (!target_transaction)
                return target_transaction.error();
            std::vector<ActivationBuffer> sequential_logits;
            auto forward = [&]() -> Result<void> {
                if (use_mtp && !window_verify)
                {
                    // Transaction rollback only holds per-row recurrent snapshots,
                    // so the CPU fallback keeps one target forward per row.
                    if (sequential_logits.size() < draft_count)
                        sequential_logits.resize(draft_count);
                    ActivationBuffer hidden(verify_input_ids.size(),
                                            mtp_hidden_columns);
                    for (size_t index = 0;
                         index < verify_input_ids.size();
                         ++index)
                    {
                        const std::span<const int32_t> input(&verify_input_ids[index],
                                                             1);
                        auto executed = forward_model(compiled,
                                                      input,
                                                      stats_scratch,
                                                      *state,
                                                      token_count + index,
                                                      LogitsOutput::All);
                        if (!executed)
                            return executed.error();
                        if (state->logits.rows() != 1
                            || state->logits.columns() != compiled.descriptor.vocabulary_size
                            || state->speculative_main_hidden.rows() != 1
                            || state->speculative_main_hidden.columns() != mtp_hidden_columns)
                        {
                            return Error{
                                ErrorCode::InternalError,
                                "sequential MTP verification produced invalid rows"};
                        }
                        std::copy_n(state->speculative_main_hidden.row(0),
                                    mtp_hidden_columns,
                                    hidden.row(index));
                        // Keep the last row in the Session and retain earlier rows without copying.
                        if (index < draft_count)
                            sequential_logits[index].swap(state->logits);
                    }
                    state->speculative_main_hidden = std::move(hidden);
                    state->speculative_main_hidden_position = token_count;
                    return {};
                }

                auto executed = forward_model(compiled,
                                              verify_input_ids,
                                              stats_scratch,
                                              *state,
                                              token_count,
                                              LogitsOutput::All);
                if (!executed)
                    return executed.error();
                if (state->logits.rows() != verify_input_ids.size()
                    || state->logits.columns() != compiled.descriptor.vocabulary_size)
                {
                    return Error{
                        ErrorCode::InternalError,
                        "speculative verification produced invalid logits rows"};
                }
                if (use_mtp
                    && (state->speculative_main_hidden.rows() != verify_input_ids.size()
                        || state->speculative_main_hidden.columns() != mtp_hidden_columns))
                {
                    return Error{
                        ErrorCode::InternalError,
                        "speculative verification did not capture one hidden row per target row"};
                }
                return {};
            };
            auto verified = forward();
            if (!verified)
            {
                auto rolled_back = finish_cache(state->layers,
                                                0);
                if (!rolled_back)
                    return rolled_back.error();
                return verified.error();
            }
            const auto target_row_at = [&](size_t row) -> std::span<const float> {
                if (use_mtp && !window_verify)
                    return sequential_logits[row].values();
                return std::span<const float>(state->logits.row(row),
                                              state->logits.columns());
            };
            // Verification rows are consumed before callbacks can reuse state.logits.
            size_t accepted = 0;
            accepted_probabilities.reserve(draft_count);
            while (accepted < draft_count)
            {
                if (opt.sampling.temperature == 0.0f)
                {
                    auto target_token = sample_unlocked(target_row_at(accepted), opt.sampling);
                    if (!target_token)
                    {
                        auto rolled_back = finish_cache(state->layers,
                                                        0);
                        if (!rolled_back)
                            return rolled_back.error();
                        return target_token.error();
                    }
                    if (target_token.value().token_id
                        != proposal.token_ids[accepted])
                    {
                        break;
                    }
                    accepted_probabilities.push_back(1.0f);
                }
                else
                {
                    auto target_distribution = sampling_distribution_into(target_row_at(accepted),
                                                                          opt.sampling,
                                                                          sampling_candidates[0],
                                                                          sampling_token_ids,
                                                                          sampling_residual);
                    auto draft_distribution = sampling_distribution_into(proposal.logits[accepted].values(),
                                                                         opt.sampling,
                                                                         sampling_candidates[1],
                                                                         sampling_token_ids,
                                                                         sampling_residual);
                    if (!target_distribution || !draft_distribution)
                    {
                        auto rolled_back = finish_cache(state->layers,
                                                        0);
                        if (!rolled_back)
                            return rolled_back.error();
                        return !target_distribution
                                   ? target_distribution.error()
                                   : draft_distribution.error();
                    }
                    const float target_normalizer = target_distribution.value();
                    for (SampledToken& candidate : sampling_candidates[0])
                        candidate.probability /= target_normalizer;
                    const float draft_normalizer = draft_distribution.value();
                    for (SampledToken& candidate : sampling_candidates[1])
                        candidate.probability /= draft_normalizer;
                    const int32_t token_id = proposal.token_ids[accepted];
                    const float target_probability = candidate_probability(sampling_candidates[0],
                                                                           token_id);
                    const float draft_probability = candidate_probability(sampling_candidates[1],
                                                                          token_id);
                    if (draft_probability <= 0.0f)
                    {
                        auto rolled_back = finish_cache(state->layers,
                                                        0);
                        if (!rolled_back)
                            return rolled_back.error();
                        return Error{
                            ErrorCode::InternalError,
                            "sampled draft token has zero probability"};
                    }
                    const float acceptance_probability = std::min(1.0f,
                                                                  target_probability / draft_probability);
                    std::uniform_real_distribution<float> distribution(0.0f,
                                                                       1.0f);
                    if (distribution(random_generator)
                        >= acceptance_probability)
                    {
                        break;
                    }
                    accepted_probabilities.push_back(target_probability);
                }
                ++accepted;
            }
            if (accepted == 0 && !use_mtp)
            {
                auto rolled_back = finish_cache(state->layers,
                                                0);
                if (!rolled_back)
                    return rolled_back.error();
                commit_execution(0, 0);
                speculative_active = false;
                continue;
            }
            if (use_mtp)
            {
                consecutive_rejected_proposals = accepted == 0 ? consecutive_rejected_proposals + 1 : 0;
                if (consecutive_rejected_proposals >= 2)
                {
                    speculative_active = false;
                    consecutive_rejected_proposals = 0;
                }
            }
            auto next = [&]() -> Result<SampledToken> {
                if (accepted < draft_count
                    && opt.sampling.temperature > 0.0f)
                {
                    return sample_residual_distribution(sampling_candidates[0],
                                                        sampling_candidates[1],
                                                        compiled.descriptor.vocabulary_size,
                                                        sampling_residual,
                                                        random_generator);
                }
                std::span<const float> target_row;
                if (use_mtp && !window_verify)
                {
                    target_row = accepted < draft_count
                                     ? sequential_logits[accepted].values()
                                     : state->logits.values();
                }
                else
                {
                    target_row = std::span<const float>(state->logits.row(accepted),
                                                        state->logits.columns());
                }
                return sample_unlocked(target_row, opt.sampling);
            }();
            if (!next)
            {
                auto rolled_back = finish_cache(state->layers,
                                                0);
                if (!rolled_back)
                    return rolled_back.error();
                return next.error();
            }

            output_tokens.reserve(accepted + 1);
            for (size_t index = 0; index < accepted; ++index)
            {
                output_tokens.push_back({proposal.token_ids[index],
                                         accepted_probabilities[index]});
            }
            output_tokens.push_back(next.value());
            size_t emitted = 0;
            bool continue_generation = true;
            for (const SampledToken& sampled : output_tokens)
            {
                StreamToken token;
                token.index = static_cast<uint32_t>(result.tokens.size());
                token.token_id = sampled.token_id;
                token.probability = sampled.probability;
                token.is_stop_token = contains_token(opt.stop_tokens, token.token_id);
                auto callback = emit_token(token, on_token, decode_text, lock);
                if (!callback)
                {
                    auto rolled_back = finish_cache(state->layers, 0);
                    if (!rolled_back)
                        return rolled_back.error();
                    return callback.error();
                }
                result.tokens.push_back(std::move(token));
                ++emitted;
                if (!callback.value())
                {
                    result.stopped_by_callback = true;
                    continue_generation = false;
                    break;
                }
                if (result.tokens.back().is_stop_token)
                {
                    result.stopped_by_stop_token = true;
                    continue_generation = false;
                    break;
                }
                if (result.tokens.size() == opt.max_new_tokens)
                {
                    continue_generation = false;
                    break;
                }
            }

            if (use_mtp && window_verify)
            {
                const bool previous_execution_failure = state->execution_failed;
                state->execution_failed = true;
                verify_window_replay_started = true;
                VulkanStatistics replay_before;
                if (compiled.vulkan_runtime)
                    replay_before = get_vulkan_statistics(compiled.vulkan_runtime);
                auto replayed = replay_speculative_verify_rows(compiled, *state, emitted);
                if (!replayed)
                    return replayed.error();
                auto committed = finish_state_cache_window_transaction(state->layers,
                                                                       emitted);
                if (!committed)
                    return committed.error();
                verify_window_replay_started = false;
                if (compiled.vulkan_runtime)
                {
                    record_vulkan_delta(stats_scratch,
                                        replay_before,
                                        get_vulkan_statistics(compiled.vulkan_runtime));
                }
                state->execution_failed = previous_execution_failure;
            }
            else
            {
                state->execution_failed = true;
                auto committed = finish_cache(state->layers,
                                              emitted);
                if (!committed)
                {
                    return committed.error();
                }
            }
            state->speculative_main_hidden.reset(emitted,
                                                 state->speculative_main_hidden.columns(),
                                                 false);
            if (use_mtp)
            {
                state->speculative_direct_alignment_ids.resize(emitted);
                for (size_t index = 0; index < emitted; ++index)
                {
                    state->speculative_direct_alignment_ids[index] = output_tokens[index].token_id;
                }
            }
            auto speculative_context = update_speculative_context(compiled,
                                                                  stats_scratch,
                                                                  *state);
            if (!speculative_context)
                return speculative_context.error();
            stats_scratch.speculative_accepted_tokens += emitted > 0 ? emitted - 1 : 0;
            commit_execution(0, emitted);
            if (!continue_generation)
                break;
        }
        return result;
    }
    catch (...)
    {
        // A thrown callback or allocation must not leave either cache transaction active.
        auto target = finish_cache(state->layers, 0);
        auto draft = finish_cache(state->speculative_layers, 0);
        if (verify_window_replay_started)
            state->execution_failed = true;
        if (!target)
            return target.error();
        if (!draft)
            return draft.error();
        throw;
    }
}

static Result<void> validate_sampling_options(const SamplingOptions& opt)
{
    if (!std::isfinite(opt.temperature) || opt.temperature < 0.0f)
        return Error{ErrorCode::InvalidArgument, "temperature must be finite and non-negative"};
    if (!std::isfinite(opt.top_p) || opt.top_p <= 0.0f || opt.top_p > 1.0f)
        return Error{ErrorCode::InvalidArgument, "top_p must be in the range (0, 1]"};
    if (!std::isfinite(opt.min_p) || opt.min_p < 0.0f || opt.min_p > 1.0f)
        return Error{ErrorCode::InvalidArgument, "min_p must be in the range [0, 1]"};
    return {};
}

// Top-p truncation starts from a bounded candidate set that doubles while the
// unselected tokens could still carry top_p mass; flat distributions fall back to
// the full vocabulary. Ranked ids exist only for a strict subset or for ordering,
// so selection is one logits scan and its softmax maximum comes from that set.
static Result<float> sampling_distribution_into(std::span<const float> logits,
                                                const SamplingOptions& opt,
                                                std::vector<SampledToken>& candidates,
                                                std::vector<int32_t>& token_ids,
                                                std::vector<float>& exp_values)
{
    candidates.clear();

    const auto logit_order = [logits](int32_t left, int32_t right) {
        const bool left_finite = std::isfinite(logits[left]);
        const bool right_finite = std::isfinite(logits[right]);
        if (left_finite != right_finite)
            return left_finite;
        if (!left_finite)
            return left < right;
        if (logits[left] == logits[right])
            return left < right;
        return logits[left] > logits[right];
    };

    const bool has_top_k = opt.top_k > 0 && opt.top_k < logits.size();
    const bool needs_order = opt.top_p < 1.0f;
    size_t keep = logits.size();
    if (has_top_k)
        keep = opt.top_k;
    else if (needs_order)
        keep = std::min(logits.size(), size_t{64});
    const bool indexed = needs_order || keep < logits.size();
    const auto id_at = [&](size_t index) {
        return indexed ? token_ids[index] : static_cast<int32_t>(index);
    };

    float maximum_logit = -std::numeric_limits<float>::infinity();
    if (!indexed)
    {
        for (float logit : logits)
        {
            if (std::isfinite(logit))
                maximum_logit = std::max(maximum_logit, logit);
        }
    }

    float normalizer = 0.0f;
    for (;;)
    {
        if (indexed)
        {
            token_ids.resize(keep);
            std::iota(token_ids.begin(), token_ids.end(), 0);
            if (keep < logits.size())
            {
                std::make_heap(token_ids.begin(), token_ids.end(), logit_order);
                for (size_t token_id = keep; token_id < logits.size(); ++token_id)
                {
                    const int32_t candidate = static_cast<int32_t>(token_id);
                    if (logit_order(candidate, token_ids.front()))
                    {
                        std::pop_heap(token_ids.begin(), token_ids.end(), logit_order);
                        token_ids.back() = candidate;
                        std::push_heap(token_ids.begin(), token_ids.end(), logit_order);
                    }
                }
            }
            if (needs_order)
                std::sort(token_ids.begin(), token_ids.end(), logit_order);
            // The best finite logit always survives selection, so the softmax
            // maximum does not need a separate full-vocabulary scan.
            maximum_logit = -std::numeric_limits<float>::infinity();
            for (const int32_t token_id : token_ids)
            {
                const float logit = logits[token_id];
                if (std::isfinite(logit))
                    maximum_logit = std::max(maximum_logit, logit);
            }
        }
        if (!std::isfinite(maximum_logit))
            return Error{ErrorCode::InvalidArgument, "sampling requires at least one finite logit"};

        const size_t token_count = indexed ? keep : logits.size();
        const float maximum = maximum_logit / opt.temperature;
        exp_values.resize(token_count);
        for (size_t token_index = 0; token_index < token_count; ++token_index)
        {
            const int32_t token_id = id_at(token_index);
            const float logit = logits[token_id];
            exp_values[token_index] = std::isfinite(logit)
                                          ? logit / opt.temperature - maximum
                                          : 0.0f;
        }
        const size_t max_exp_count = static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 16u);
        for (size_t offset = 0; offset < exp_values.size();)
        {
            const size_t count = std::min(exp_values.size() - offset, max_exp_count);
            // Leave room for the 16-wide kernel's index + width checks.
            float_exp_inplace(exp_values.data() + offset, static_cast<uint32_t>(count));
            offset += count;
        }

        candidates.reserve(token_count);
        normalizer = 0.0f;
        for (size_t token_index = 0; token_index < token_count; ++token_index)
        {
            const int32_t token_id = id_at(token_index);
            if (!std::isfinite(logits[token_id]))
                continue;
            const float probability = exp_values[token_index];
            candidates.push_back(SampledToken{token_id, probability});
            normalizer += probability;
        }
        if (candidates.empty() || !std::isfinite(normalizer) || normalizer <= 0.0f)
            return Error{ErrorCode::InvalidArgument, "sampling distribution is invalid"};

        if (!needs_order || has_top_k || keep >= logits.size())
            break;
        // Unselected tokens are bounded by the weakest selected logit, so their
        // total mass cannot exceed (V - K) * exp(worst - best). Grow the set
        // only when that bound could still contain top_p mass.
        const float tail = static_cast<float>(logits.size() - keep) * candidates.back().probability;
        if (tail <= (1.0f - opt.top_p) * normalizer)
            break;
        keep = std::min(logits.size(), keep * 2);
    }

    for (SampledToken& candidate : candidates)
        candidate.probability /= normalizer;

    if (opt.min_p > 0.0f)
    {
        float maximum_probability = 0.0f;
        for (const SampledToken& candidate : candidates)
            maximum_probability = std::max(maximum_probability, candidate.probability);
        const float threshold = maximum_probability * opt.min_p;
        size_t kept = 0;
        for (const SampledToken& candidate : candidates)
        {
            if (candidate.probability >= threshold)
                candidates[kept++] = candidate;
        }
        candidates.resize(kept);
    }

    if (opt.top_p < 1.0f)
    {
        float cumulative_probability = 0.0f;
        size_t top_p_count = 0;
        for (const SampledToken& candidate : candidates)
        {
            cumulative_probability += candidate.probability;
            ++top_p_count;
            if (cumulative_probability >= opt.top_p)
                break;
        }
        candidates.resize(top_p_count);
    }

    normalizer = 0.0f;
    for (const SampledToken& candidate : candidates)
        normalizer += candidate.probability;
    if (!std::isfinite(normalizer) || normalizer <= 0.0f)
        return Error{ErrorCode::InvalidArgument, "sampling distribution is invalid"};
    return normalizer;
}

static float candidate_probability(std::span<const SampledToken> candidates,
                                   int32_t token_id) noexcept
{
    for (const SampledToken& candidate : candidates)
    {
        if (candidate.token_id == token_id)
            return candidate.probability;
    }
    return 0.0f;
}

static Result<SampledToken> sample_residual_distribution(std::span<const SampledToken> target,
                                                         std::span<const SampledToken> draft,
                                                         size_t vocabulary_size,
                                                         std::vector<float>& residual,
                                                         std::mt19937_64& random_generator)
{
    residual.assign(vocabulary_size, 0.0f);
    for (const SampledToken& candidate : target)
        residual[candidate.token_id] = candidate.probability;
    for (const SampledToken& candidate : draft)
    {
        residual[candidate.token_id] = std::max(0.0f,
                                                residual[candidate.token_id] - candidate.probability);
    }
    float normalizer = std::accumulate(residual.begin(),
                                       residual.end(),
                                       0.0f);
    if (!std::isfinite(normalizer) || normalizer <= 0.0f)
    {
        return Error{
            ErrorCode::InternalError,
            "speculative residual distribution is empty"};
    }
    std::uniform_real_distribution<float> distribution(0.0f,
                                                       normalizer);
    const float sample_value = distribution(random_generator);
    float cumulative = 0.0f;
    for (size_t token_id = 0; token_id < residual.size(); ++token_id)
    {
        cumulative += residual[token_id];
        if (sample_value < cumulative)
        {
            return SampledToken{
                static_cast<int32_t>(token_id),
                residual[token_id] / normalizer};
        }
    }
    for (size_t token_id = residual.size(); token_id != 0; --token_id)
    {
        if (residual[token_id - 1] > 0.0f)
        {
            return SampledToken{
                static_cast<int32_t>(token_id - 1),
                residual[token_id - 1] / normalizer};
        }
    }
    return Error{
        ErrorCode::InternalError,
        "speculative residual sampling failed"};
}

Result<SampledToken> Session::sample_unlocked(std::span<const float> logits,
                                              const SamplingOptions& opt)
{
    if (logits.empty())
    {
        return Error{ErrorCode::InvalidArgument, "cannot sample empty logits"};
    }
    auto valid_options = validate_sampling_options(opt);
    if (!valid_options)
        return valid_options.error();
    if (opt.temperature == 0.0f)
    {
        const size_t selected_token = float_argmax(logits.data(), logits.size());
        if (selected_token == logits.size())
        {
            return Error{ErrorCode::InvalidArgument, "sampling requires at least one finite logit"};
        }
        if (selected_token > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            return Error{ErrorCode::InvalidArgument, "sampling requires at least one finite logit"};
        return SampledToken{static_cast<int32_t>(selected_token), 1.0f};
    }
    auto distribution_result = sampling_distribution_into(logits,
                                                          opt,
                                                          sampling_candidates[0],
                                                          sampling_token_ids,
                                                          sampling_residual);
    if (!distribution_result)
        return distribution_result.error();
    const float normalizer = distribution_result.value();
    const std::vector<SampledToken>& candidates = sampling_candidates[0];

    if (candidates.size() == 1)
        return SampledToken{candidates.front().token_id, 1.0f};

    std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
    const float sample_value = distribution(random_generator);
    float cumulative_probability = 0.0f;
    for (const SampledToken& candidate : candidates)
    {
        const float probability = candidate.probability / normalizer;
        cumulative_probability += probability;
        if (sample_value < cumulative_probability)
            return SampledToken{candidate.token_id, probability};
    }
    const SampledToken& final_candidate = candidates.back();
    return SampledToken{final_candidate.token_id,
                        final_candidate.probability / normalizer};
}

Result<SampledToken> Session::sample(std::span<const float> logits, const SamplingOptions& opt)
{
    const std::lock_guard<std::mutex> lock(mutex);
    try
    {
        return sample_unlocked(logits, opt);
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        return Error{ErrorCode::InternalError, "sampling failed"};
    }
}

void Session::begin_generation(uint64_t input_tokens)
{
    generation_active = true;
    generation_input_tokens = input_tokens;
    generation_output_tokens = 0;
    generation_elapsed_microseconds = 0;
    generation_start_time = std::chrono::steady_clock::now();
    generation_first_token_time = {};
    metrics_base = metric_counters(snapshot_stats(), nullptr);
    metrics_valid = true;
}

void Session::finish_generation() noexcept
{
    if (!generation_active)
        return;
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - generation_start_time);
    generation_elapsed_microseconds = static_cast<uint64_t>(elapsed.count());
    generation_active = false;
}

SessionMetrics Session::metrics() const
{
    const std::lock_guard<std::mutex> lock(mutex);
    SessionMetrics result;
    const SessionStatistics current = snapshot_stats();
    result.cumulative = metric_counters(current, nullptr);
    const RuntimeMetricCounters& baseline = metrics_valid ? metrics_base : result.cumulative;
    result.generation = metric_counters(current, &baseline);
    result.gpu_available = uses_vulkan(model->hybrid_mode());
    result.timing.active = generation_active;
    result.timing.input_tokens = generation_input_tokens;
    result.timing.output_tokens = generation_output_tokens;

    uint64_t elapsed_microseconds = generation_elapsed_microseconds;
    if (generation_active)
    {
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - generation_start_time);
        elapsed_microseconds = static_cast<uint64_t>(elapsed.count());
    }
    result.timing.elapsed_microseconds = elapsed_microseconds;

    uint64_t ttft_microseconds = 0;
    if (generation_output_tokens != 0)
    {
        const auto ttft = std::chrono::duration_cast<std::chrono::microseconds>(generation_first_token_time - generation_start_time);
        ttft_microseconds = static_cast<uint64_t>(ttft.count());
        result.timing.prompt_elapsed_microseconds = ttft_microseconds;
        result.timing.ttft_microseconds = ttft_microseconds;
        if (generation_input_tokens != 0 && ttft_microseconds != 0)
        {
            result.timing.prompt_tokens_per_second = static_cast<double>(generation_input_tokens) * 1000000.0
                                                     / static_cast<double>(ttft_microseconds);
        }
    }

    if (generation_output_tokens != 0 && elapsed_microseconds >= ttft_microseconds)
    {
        const uint64_t decode_elapsed_microseconds = elapsed_microseconds - ttft_microseconds;
        result.timing.generation_elapsed_microseconds = decode_elapsed_microseconds;
        if (generation_output_tokens > 1 && decode_elapsed_microseconds != 0)
        {
            const uint64_t decode_tokens = generation_output_tokens - 1;
            result.timing.tpot_microseconds = static_cast<double>(decode_elapsed_microseconds) / static_cast<double>(decode_tokens);
            result.timing.generation_tokens_per_second = static_cast<double>(decode_tokens) * 1000000.0 / static_cast<double>(decode_elapsed_microseconds);
            result.timing.decode_tokens_per_second = result.timing.generation_tokens_per_second;
        }
    }
    return result;
}

} // namespace moe
} // namespace ncnn
