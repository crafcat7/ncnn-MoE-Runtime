#include "ncnn/moe/session.h"

#include "executor.h"
#include "expertbackend.h"
#include "graph/compiledmodel.h"
#include "graphresources.h"
#include "kernels/fastmath.h"
#include "kernels/latentattention.h"
#include "kernels/statecache.h"
#include "kernels/vector.h"
#include "ncnn/moe/compat.h"
#include "session_private.h"
#include "sessionstate.h"
#include "storage/expertcache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

struct SpeculativeDraftSamplerContext
{
    SessionPrivate* session;
    const SamplingOptions* sampling;
};

static const char* const token_id_error_message = "token id is outside the model vocabulary";
static const char* const execution_failure_error_message = "session is unavailable after an execution failure; reset is required";

static void copy_session_error(char* dst, size_t capacity, const char* src)
{
    if (!dst || capacity == 0)
        return;
    if (!src)
    {
        dst[0] = '\0';
        return;
    }
    size_t len = std::strlen(src);
    if (len >= capacity)
        len = capacity - 1;
    std::memcpy(dst, src, len);
    dst[len] = '\0';
}

static int error_to_status_code(ErrorCode code)
{
    switch (code)
    {
    case ErrorCode::InvalidArgument:
        return NCNN_MOE_ERR_INVALID_ARG;
    case ErrorCode::IoError:
        return NCNN_MOE_ERR_IO;
    case ErrorCode::InvalidModel:
        return NCNN_MOE_ERR_INVALID_MODEL;
    case ErrorCode::UnsupportedModel:
        return NCNN_MOE_ERR_UNSUPPORTED;
    case ErrorCode::InternalError:
    default:
        return NCNN_MOE_ERR_INTERNAL;
    }
}

static ErrorCode status_code_to_error_code(int status)
{
    switch (status)
    {
    case NCNN_MOE_ERR_INVALID_ARG:
        return ErrorCode::InvalidArgument;
    case NCNN_MOE_ERR_IO:
        return ErrorCode::IoError;
    case NCNN_MOE_ERR_INVALID_MODEL:
        return ErrorCode::InvalidModel;
    case NCNN_MOE_ERR_UNSUPPORTED:
        return ErrorCode::UnsupportedModel;
    default:
        return ErrorCode::InternalError;
    }
}

static Result<void> validate_token_ids(const MoeModelDescriptor& descriptor,
                                       const int32_t* input_ids,
                                       size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        const int32_t token_id = input_ids[i];
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= descriptor.vocabulary_size)
            return Error{ErrorCode::InvalidArgument, token_id_error_message};
    }
    return Result<void>();
}

static Result<void> validate_execution_state(const SessionState& state)
{
    if (state.execution_failed)
        return Error{ErrorCode::InternalError, execution_failure_error_message};
    return Result<void>();
}

static uint64_t counter_delta(uint64_t current, uint64_t baseline) noexcept
{
    return current >= baseline ? current - baseline : 0;
}

static RuntimeMetricCounters metric_counters(const SessionStatistics& stats,
                                             const RuntimeMetricCounters* baseline)
{
    const RuntimeMetricCounters empty;
    const RuntimeMetricCounters& start = baseline == 0 ? empty : *baseline;
    RuntimeMetricCounters result;
    result.prefill_tokens = counter_delta(stats.prefill_tokens, start.prefill_tokens);
    result.decode_tokens = counter_delta(stats.decode_tokens, start.decode_tokens);
    result.expert_assignments = counter_delta(stats.expert_assignments, start.expert_assignments);
    result.expert_batches = counter_delta(stats.expert_batches, start.expert_batches);
    result.expert_cpu_batches = counter_delta(stats.expert_cpu_batches, start.expert_cpu_batches);
    result.expert_cpu_routes = counter_delta(stats.expert_cpu_routes, start.expert_cpu_routes);
    result.expert_gpu_routes = counter_delta(stats.expert_gpu_routes, start.expert_gpu_routes);
    result.expert_cpu_fallbacks = counter_delta(stats.expert_cpu_fallbacks, start.expert_cpu_fallbacks);
    result.expert_host_layer_microseconds = counter_delta(stats.expert_host_layer_microseconds,
                                                          start.expert_host_layer_microseconds);
    result.expert_device_layer_microseconds = counter_delta(stats.expert_device_layer_microseconds,
                                                            start.expert_device_layer_microseconds);
    result.attention_microseconds = counter_delta(stats.attention_microseconds, start.attention_microseconds);
    result.gated_delta_microseconds = counter_delta(stats.gated_delta_microseconds, start.gated_delta_microseconds);
    result.attention_dispatches = counter_delta(stats.attention_dispatches, start.attention_dispatches);
    result.gated_delta_dispatches = counter_delta(stats.gated_delta_dispatches, start.gated_delta_dispatches);
    result.expert_dispatches = counter_delta(stats.expert_dispatches, start.expert_dispatches);
    result.other_dispatches = counter_delta(stats.other_dispatches, start.other_dispatches);
    result.router_microseconds = counter_delta(stats.router_microseconds, start.router_microseconds);
    result.dense_ffn_microseconds = counter_delta(stats.dense_ffn_microseconds, start.dense_ffn_microseconds);
    result.combine_microseconds = counter_delta(stats.combine_microseconds, start.combine_microseconds);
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

static bool contains_token(const std::vector<int32_t>& tokens, int32_t token)
{
    return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

static Result<void> begin_speculative_cache(bool use_mtp,
                                            Span<LayerCache> caches,
                                            size_t expected_rows,
                                            bool window)
{
    if (use_mtp)
        return begin_state_cache_transaction(caches, expected_rows, window);
    begin_latent_cache_transaction(caches);
    return Result<void>();
}

static Result<void> finish_speculative_cache(SessionState& state,
                                             bool use_mtp,
                                             Span<LayerCache> caches,
                                             size_t committed_rows)
{
    const bool previous_execution_failure = state.execution_failed;
    state.execution_failed = true;
    Result<void> finished = use_mtp
                                ? finish_state_cache_transaction(caches, committed_rows)
                                : finish_latent_cache_transaction(caches, committed_rows);
    if (finished)
        state.execution_failed = previous_execution_failure;
    return finished;
}

static Result<int32_t> sample_speculative_draft_token(const float* logits, size_t vocab_size, void* userdata)
{
    SpeculativeDraftSamplerContext* ctx = static_cast<SpeculativeDraftSamplerContext*>(userdata);
    Result<SampledToken> sampled = ctx->session->sample_unlocked(logits, vocab_size, *ctx->sampling);
    if (!sampled)
        return sampled.error();
    return sampled.value().token_id;
}

static Result<void> forward_speculative_verify(const CompiledModel& compiled,
                                               SessionState& state,
                                               SessionStatistics& stats_scratch,
                                               uint64_t token_count,
                                               const std::vector<int32_t>& verify_input_ids,
                                               size_t draft_count,
                                               bool use_mtp,
                                               bool window_verify,
                                               uint32_t mtp_hidden_columns,
                                               std::vector<ActivationBuffer>& sequential_logits)
{
    if (use_mtp && !window_verify)
    {
        if (sequential_logits.size() < draft_count)
            sequential_logits.resize(draft_count);
        ActivationBuffer hidden(verify_input_ids.size(), mtp_hidden_columns);
        for (size_t index = 0; index < verify_input_ids.size(); ++index)
        {
            const Span<const int32_t> input(&verify_input_ids[index], 1);
            Result<void> executed = forward_model(compiled,
                                                  input,
                                                  stats_scratch,
                                                  state,
                                                  token_count + index,
                                                  LogitsOutput::All);
            if (!executed)
                return executed.error();
            if (state.logits.rows() != 1
                || state.logits.columns() != compiled.descriptor.vocabulary_size
                || state.speculative_main_hidden.rows() != 1
                || state.speculative_main_hidden.columns() != mtp_hidden_columns)
            {
                return Error{ErrorCode::InternalError, "sequential MTP verification produced invalid rows"};
            }
            std::copy_n(state.speculative_main_hidden.row(0), mtp_hidden_columns, hidden.row(index));
            if (index < draft_count)
                sequential_logits[index].swap(state.logits);
        }
        state.speculative_main_hidden = std::move(hidden);
        state.speculative_main_hidden_position = token_count;
        return Result<void>();
    }

    Result<void> executed = forward_model(compiled,
                                          verify_input_ids,
                                          stats_scratch,
                                          state,
                                          token_count,
                                          LogitsOutput::All);
    if (!executed)
        return executed.error();
    if (state.logits.rows() != verify_input_ids.size()
        || state.logits.columns() != compiled.descriptor.vocabulary_size)
    {
        return Error{ErrorCode::InternalError, "speculative verification produced invalid logits rows"};
    }
    if (use_mtp
        && (state.speculative_main_hidden.rows() != verify_input_ids.size()
            || state.speculative_main_hidden.columns() != mtp_hidden_columns))
    {
        return Error{ErrorCode::InternalError, "speculative verification did not capture one hidden row per target row"};
    }
    return Result<void>();
}

static Span<const float> target_logits_row_at(const SessionState& state,
                                              const std::vector<ActivationBuffer>& sequential_logits,
                                              bool use_mtp,
                                              bool window_verify,
                                              size_t row)
{
    if (use_mtp && !window_verify)
        return sequential_logits[row].values();
    return Span<const float>(state.logits.row(row), state.logits.columns());
}

static Result<SampledToken> select_next_speculative_token(SessionPrivate& session,
                                                          const CompiledModel& compiled,
                                                          const GenerationOptions& opt,
                                                          const std::vector<ActivationBuffer>& sequential_logits,
                                                          size_t accepted,
                                                          size_t draft_count,
                                                          bool use_mtp,
                                                          bool window_verify)
{
    if (accepted < draft_count && opt.sampling.temperature > 0.0f)
    {
        SampledToken residual_token;
        const int residual_rc = session.sampler.sample_residual(session.speculative_target_candidates.data(),
                                                                session.speculative_target_candidates.size(),
                                                                session.speculative_draft_candidates.data(),
                                                                session.speculative_draft_candidates.size(),
                                                                compiled.descriptor.vocabulary_size,
                                                                &residual_token);
        if (residual_rc != NCNN_MOE_OK)
            return Error{status_code_to_error_code(residual_rc), session.sampler.last_error()};
        return residual_token;
    }
    Span<const float> target_row;
    if (use_mtp && !window_verify)
    {
        target_row = accepted < draft_count
                         ? sequential_logits[accepted].values()
                         : session.state->logits.values();
    }
    else
    {
        target_row = Span<const float>(session.state->logits.row(accepted), session.state->logits.columns());
    }
    return session.sample_unlocked(target_row.data(), target_row.size(), opt.sampling);
}

SessionPrivate::SessionPrivate()
    : token_count(0),
      state(0),
      prefill_chunk_size(SessionOptions().prefill_chunk_size),
      use_speculative_context(true),
      mrope_active(false),
      mrope_next_position(0),
      metrics_valid(false)
{
    atomic_token_count.init(0);
    busy.init(0);
    generation_active.init(0);
    generation_input_tokens.init(0);
    generation_output_tokens.init(0);
    generation_start_us.init(0);
    generation_first_token_us.init(0);
    generation_elapsed_us.init(0);
    error_message[0] = '\0';
}

SessionPrivate::~SessionPrivate()
{
    clear();
}

void SessionPrivate::init(std::shared_ptr<const CompiledModel> _compiled, const SessionOptions& opt)
{
    clear();
    compiled = std::move(_compiled);
    state = new SessionState;
    prefill_chunk_size = opt.prefill_chunk_size;
    use_speculative_context = opt.use_speculative_context;
    state->use_speculative_context = use_speculative_context;
    sampler.init(opt.sampling_seed);
    error_message[0] = '\0';
}

void SessionPrivate::clear()
{
    delete state;
    state = 0;
    compiled.reset();
    token_count = 0;
    atomic_token_count.store(0);
    stats_mutex.lock();
    stats = SessionStatistics();
    stats_scratch = SessionStatistics();
    metrics_base = RuntimeMetricCounters();
    metrics_valid = false;
    stats_mutex.unlock();
    sampler.clear();
    prefill_chunk_size = SessionOptions().prefill_chunk_size;
    use_speculative_context = true;
    mrope_active = false;
    mrope_next_position = 0;
    generation_active.store(0);
    generation_input_tokens.store(0);
    generation_output_tokens.store(0);
    generation_start_us.store(0);
    generation_first_token_us.store(0);
    generation_elapsed_us.store(0);
    speculative_target_candidates.clear();
    speculative_draft_candidates.clear();
    error_message[0] = '\0';
}

bool SessionPrivate::try_acquire_busy()
{
    int32_t expected = 0;
    return busy.compare_exchange(&expected, 1);
}

void SessionPrivate::release_busy()
{
    busy.store(0);
}

void SessionPrivate::set_error(const char* message)
{
    copy_session_error(error_message, sizeof(error_message), message);
}

const float* SessionPrivate::logits_ptr() const
{
    if (!state || state->logits.rows() == 0 || state->logits.columns() == 0)
        return 0;
    return state->logits.row(0);
}

size_t SessionPrivate::logits_count() const
{
    if (!state || state->logits.rows() == 0 || state->logits.columns() == 0)
        return 0;
    return state->logits.rows() * static_cast<size_t>(state->logits.columns());
}

uint32_t SessionPrivate::context_limit(const MoeModelDescriptor& descriptor) noexcept
{
    if (descriptor.layers.empty())
        return 0;
    const AttentionDescriptor& attention = descriptor.layers.front().attention;
    return attention.kind == AttentionKind::None ? 0 : attention.max_context_length;
}

SessionStatistics SessionPrivate::snapshot_stats() const
{
    stats_mutex.lock();
    SessionStatistics result = stats;
    stats_mutex.unlock();
    if (compiled && compiled->expert_cache)
        apply_cache_stats(result, compiled->expert_cache->statistics());
    if (compiled && compiled->expert_backend)
        apply_backend_stats(result, compiled->expert_backend->statistics());
    return result;
}

void SessionPrivate::commit_execution(uint64_t prefill_tokens, uint64_t decode_tokens)
{
    stats_scratch.prefill_tokens += prefill_tokens;
    stats_scratch.decode_tokens += decode_tokens;
    token_count += prefill_tokens + decode_tokens;
    atomic_token_count.store(token_count);
    uint64_t kv_cache_logical_size = 0;
    uint64_t kv_cache_allocated_size = 0;
    for (size_t i = 0; i < state->layers.size(); ++i)
    {
        kv_cache_logical_size += state->layers[i].logical_bytes();
        kv_cache_allocated_size += state->layers[i].allocated_bytes();
    }
    stats_scratch.kv_cache_logical_size = kv_cache_logical_size;
    stats_scratch.kv_cache_allocated_size = kv_cache_allocated_size;
    stats_mutex.lock();
    stats = stats_scratch;
    stats_mutex.unlock();
    state->execution_failed = false;
}

Result<void> SessionPrivate::prefill_unlocked(const int32_t* input_ids,
                                              size_t count,
                                              const MultimodalPrefill* multimodal,
                                              int compute_logits)
{
    Result<void> valid_state = validate_execution_state(*state);
    if (!valid_state)
        return valid_state.error();
    if (!input_ids || count == 0)
        return Error{ErrorCode::InvalidArgument, "prefill requires at least one token"};
    if (count > std::numeric_limits<uint32_t>::max())
        return Error{ErrorCode::InvalidArgument, "prefill token count exceeds uint32 range"};
    const uint32_t max_context_length = context_limit(compiled->descriptor);
    if (max_context_length > 0 && count > max_context_length - std::min<uint64_t>(token_count, max_context_length))
        return Error{ErrorCode::InvalidArgument, "prefill exceeds the model context length"};
    Result<void> valid_tokens = validate_token_ids(compiled->descriptor, input_ids, count);
    if (!valid_tokens)
        return valid_tokens.error();

    const uint32_t hidden_size = compiled->descriptor.hidden_size;
    if (multimodal != 0)
    {
        if (multimodal->embedding_span_count > 0 && !multimodal->embedding_spans)
            return Error{ErrorCode::InvalidArgument, "multimodal embedding spans pointer is null"};
        if (multimodal->mrope_position_count > 0 && !multimodal->mrope_positions)
            return Error{ErrorCode::InvalidArgument, "mRoPE positions pointer is null"};
        for (size_t i = 0; i < multimodal->embedding_span_count; ++i)
        {
            const MultimodalEmbeddingSpan& span = multimodal->embedding_spans[i];
            if (span.value_count > 0 && !span.values)
                return Error{ErrorCode::InvalidArgument, "multimodal embedding values pointer is null"};
            if (span.value_count % hidden_size != 0)
                return Error{ErrorCode::InvalidArgument, "multimodal embeddings do not match the hidden size"};
            const size_t rows = span.value_count / hidden_size;
            if (rows != 0 && (span.row_begin >= count || rows > count - span.row_begin))
                return Error{ErrorCode::InvalidArgument, "multimodal embedding rows are outside the prompt"};
        }
        if (multimodal->mrope_position_count != 0 && multimodal->mrope_position_count != count * 3)
            return Error{ErrorCode::InvalidArgument, "mRoPE positions do not cover the prompt"};
        state->use_speculative_context = false;
    }

    const CompiledModel& model = *compiled;
    state->planned_context = std::max<uint64_t>(state->planned_context, token_count + count);
    state->execution_failed = true;
    stats_scratch = stats;
    SessionStatistics& updated_statistics = stats_scratch;
    size_t processed_tokens = 0;
    size_t chunk_cap = prefill_chunk_size;
    if (chunk_cap == 0 && !model.memory_plan.gpu_devices.empty())
        chunk_cap = SessionOptions().prefill_chunk_size;

    while (processed_tokens < count)
    {
        const size_t remaining_tokens = count - processed_tokens;
        size_t chunk_size = chunk_cap == 0 ? remaining_tokens : std::min<size_t>(remaining_tokens, chunk_cap);
        if (model.graph_resources && !model.memory_plan.gpu_devices.empty())
        {
            Result<size_t> admitted = admit_prefill_chunk(model, chunk_size, state->planned_context);
            if (!admitted)
                return admitted.error();
            if (admitted.value() < chunk_size)
            {
                chunk_size = admitted.value();
                chunk_cap = chunk_size;
            }
        }
        const Span<const int32_t> chunk(input_ids + processed_tokens, chunk_size);
        std::vector<EmbeddingOverride> overrides;
        if (multimodal != 0)
        {
            const size_t chunk_begin = processed_tokens;
            const size_t chunk_end = processed_tokens + chunk_size;
            for (size_t i = 0; i < multimodal->embedding_span_count; ++i)
            {
                const MultimodalEmbeddingSpan& span = multimodal->embedding_spans[i];
                const size_t span_rows = span.value_count / hidden_size;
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
                override.values = Span<const float>(span.values + (begin - span_begin) * hidden_size,
                                                    (end - begin) * hidden_size);
                overrides.push_back(override);
            }
        }
        Span<const int64_t> chunk_positions;
        if (multimodal != 0 && multimodal->mrope_position_count != 0)
        {
            chunk_positions = Span<const int64_t>(multimodal->mrope_positions + processed_tokens * 3,
                                                  chunk_size * 3);
        }
        const LogitsOutput logits_output = (compute_logits && processed_tokens + chunk_size == count)
                                               ? LogitsOutput::Last
                                               : LogitsOutput::None;
        Result<void> executed = forward_model(model,
                                              chunk,
                                              updated_statistics,
                                              *state,
                                              token_count + processed_tokens,
                                              logits_output,
                                              overrides,
                                              chunk_positions);
        if (!executed)
            return executed.error();
        Result<void> speculative_context = update_speculative_context(model, updated_statistics, *state);
        if (!speculative_context)
            return speculative_context.error();
        if (logits_output == LogitsOutput::Last)
        {
            if (state->logits.rows() != 1 || state->logits.columns() != model.descriptor.vocabulary_size)
                return Error{ErrorCode::InternalError, "final prefill chunk produced an invalid logits row count"};
        }
        else if (state->logits.rows() != 0)
        {
            return Error{ErrorCode::InternalError, "intermediate prefill chunk produced unexpected logits"};
        }
        processed_tokens += chunk_size;
    }

    if (multimodal != 0 && multimodal->mrope_position_count != 0)
    {
        int64_t maximum = multimodal->mrope_positions[0];
        for (size_t i = 1; i < multimodal->mrope_position_count; ++i)
            maximum = std::max(maximum, multimodal->mrope_positions[i]);
        mrope_active = true;
        mrope_next_position = maximum + 1;
    }
    commit_execution(count, 0);

    return Result<void>();
}

Result<void> SessionPrivate::decode_unlocked(int32_t input_id, int compute_logits)
{
    Result<void> valid_state = validate_execution_state(*state);
    if (!valid_state)
        return valid_state.error();
    const uint32_t max_context_length = context_limit(compiled->descriptor);
    if (max_context_length > 0 && token_count >= max_context_length)
        return Error{ErrorCode::InvalidArgument, "decode exceeds the model context length"};
    const std::array<int32_t, 1> input = {input_id};
    Result<void> valid_tokens = validate_token_ids(compiled->descriptor, input.data(), input.size());
    if (!valid_tokens)
        return valid_tokens.error();

    const CompiledModel& model = *compiled;
    state->execution_failed = true;
    stats_scratch = stats;
    SessionStatistics& updated_statistics = stats_scratch;
    std::array<int64_t, 3> decode_position = {0, 0, 0};
    Span<const int64_t> decode_positions;
    if (mrope_active)
    {
        decode_position[0] = mrope_next_position;
        decode_position[1] = mrope_next_position;
        decode_position[2] = mrope_next_position;
        decode_positions = decode_position;
    }
    const LogitsOutput logits_output = compute_logits ? LogitsOutput::All : LogitsOutput::None;
    Result<void> executed = forward_model(model,
                                          input,
                                          updated_statistics,
                                          *state,
                                          token_count,
                                          logits_output,
                                          Span<const EmbeddingOverride>(),
                                          decode_positions);
    if (!executed)
        return executed.error();
    if (compute_logits)
    {
        if (state->logits.rows() != 1 || state->logits.columns() != model.descriptor.vocabulary_size)
            return Error{ErrorCode::InternalError, "decode produced an invalid logits row"};
    }
    else if (state->logits.rows() != 0)
    {
        return Error{ErrorCode::InternalError, "decode produced unexpected logits"};
    }
    Result<void> speculative_context = update_speculative_context(model, updated_statistics, *state);
    if (!speculative_context)
        return speculative_context.error();

    commit_execution(0, 1);
    if (mrope_active)
        ++mrope_next_position;

    return Result<void>();
}

int SessionPrivate::reset_unlocked()
{
    try
    {
        // allocate next state before dropping live state
        SessionState* next = new SessionState;
        token_count = 0;
        atomic_token_count.store(0);
        mrope_active = false;
        mrope_next_position = 0;
        if (generation_active.load() == 0)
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
        delete state;
        state = next;
        state->use_speculative_context = use_speculative_context;
        stats_mutex.lock();
        stats = SessionStatistics();
        stats_scratch = SessionStatistics();
        metrics_base = RuntimeMetricCounters();
        metrics_valid = false;
        stats_mutex.unlock();
        generation_active.store(0);
        generation_input_tokens.store(0);
        generation_output_tokens.store(0);
        generation_start_us.store(0);
        generation_first_token_us.store(0);
        generation_elapsed_us.store(0);
        error_message[0] = '\0';
        return NCNN_MOE_OK;
    }
    catch (const std::exception& error)
    {
        set_error(error.what());
        return NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("session reset failed");
        return NCNN_MOE_ERR_INTERNAL;
    }
}

Result<bool> SessionPrivate::emit_token(StreamToken& token,
                                        TokenStreamFunc on_token,
                                        void* on_token_userdata,
                                        TokenTextDecodeFunc decode_text,
                                        void* decode_text_userdata)
{
    if (generation_output_tokens.load() == 0)
        generation_first_token_us.store(monotonic_time_us());
    generation_output_tokens.fetch_add(1);

    if (decode_text)
    {
        const int rc = decode_text(token.token_id, &token.text, decode_text_userdata);
        if (rc != NCNN_MOE_OK)
            return Error{status_code_to_error_code(rc), "token text decode callback failed"};
    }
    if (on_token && on_token(&token, on_token_userdata) == 0)
        return false;
    return true;
}

Result<SampledToken> SessionPrivate::sample_unlocked(const float* logits, size_t vocab_size, const SamplingOptions& opt)
{
    SampledToken selected;
    const int status = sampler.sample(logits, vocab_size, opt, &selected);
    if (status != NCNN_MOE_OK)
        return Error{status_code_to_error_code(status), sampler.last_error()};
    return selected;
}

Result<void> SessionPrivate::generate_unlocked(const int32_t* input_ids,
                                               size_t count,
                                               const GenerationOptions& opt,
                                               GenerationResult* out_result,
                                               TokenStreamFunc on_token,
                                               void* on_token_userdata,
                                               TokenTextDecodeFunc decode_text,
                                               void* decode_text_userdata,
                                               const MultimodalPrefill* multimodal)
{
    const CompiledModel& model = *compiled;
    const bool use_speculative = use_speculative_context
                                 && opt.use_speculative
                                 && model.speculative.enabled();
    if (use_speculative && !state->use_speculative_context && token_count != 0)
        return Error{ErrorCode::InvalidArgument, "cannot enable speculative context after non-speculative decoding"};

    state->use_speculative_context = use_speculative && multimodal == 0;
    Result<void> prefill_result = prefill_unlocked(input_ids, count, multimodal, 1);
    if (!prefill_result)
        return prefill_result.error();

    if (use_speculative && multimodal == 0)
    {
        return generate_speculative(opt,
                                    out_result,
                                    on_token,
                                    on_token_userdata,
                                    decode_text,
                                    decode_text_userdata);
    }

    out_result->tokens.clear();
    out_result->tokens.reserve(opt.max_new_tokens);
    out_result->stopped_by_stop_token = false;
    out_result->stopped_by_callback = false;

    for (uint32_t index = 0; index < opt.max_new_tokens; ++index)
    {
        const Span<const float> logits_span = state->logits.values();
        Result<SampledToken> sampled = sample_unlocked(logits_span.data(), logits_span.size(), opt.sampling);
        if (!sampled)
            return sampled.error();

        StreamToken token;
        token.index = index;
        token.token_id = sampled.value().token_id;
        token.probability = sampled.value().probability;
        token.is_stop_token = contains_token(opt.stop_tokens, token.token_id);

        Result<bool> callback = emit_token(token, on_token, on_token_userdata, decode_text, decode_text_userdata);
        if (!callback)
            return callback.error();
        out_result->tokens.push_back(std::move(token));
        if (!callback.value())
        {
            out_result->stopped_by_callback = true;
            break;
        }
        if (out_result->tokens.back().is_stop_token)
        {
            out_result->stopped_by_stop_token = true;
            break;
        }
        if (index + 1 == opt.max_new_tokens)
            break;

        Result<void> decoded = decode_unlocked(out_result->tokens.back().token_id, 1);
        if (!decoded)
            return decoded.error();
    }
    return Result<void>();
}

Result<void> SessionPrivate::generate_speculative(const GenerationOptions& opt,
                                                  GenerationResult* out_result,
                                                  TokenStreamFunc on_token,
                                                  void* on_token_userdata,
                                                  TokenTextDecodeFunc decode_text,
                                                  void* decode_text_userdata)
{
    const CompiledModel& model = *compiled;
    out_result->tokens.clear();
    out_result->tokens.reserve(opt.max_new_tokens);
    out_result->stopped_by_stop_token = false;
    out_result->stopped_by_callback = false;

    const bool use_mtp = model.speculative.kind == SpeculativeModelKind::Mtp;
    bool verify_window_replay_started = false;
    try
    {
        const Span<const float> init_logits = state->logits.values();
        Result<SampledToken> initial = sample_unlocked(init_logits.data(), init_logits.size(), opt.sampling);
        if (!initial)
            return initial.error();

        StreamToken initial_token;
        initial_token.index = 0;
        initial_token.token_id = initial.value().token_id;
        initial_token.probability = initial.value().probability;
        initial_token.is_stop_token = contains_token(opt.stop_tokens, initial_token.token_id);
        Result<bool> callback = emit_token(initial_token, on_token, on_token_userdata, decode_text, decode_text_userdata);
        if (!callback)
            return callback.error();
        out_result->tokens.push_back(std::move(initial_token));
        if (!callback.value())
        {
            out_result->stopped_by_callback = true;
            return Result<void>();
        }
        if (out_result->tokens.back().is_stop_token)
        {
            out_result->stopped_by_stop_token = true;
            return Result<void>();
        }

        std::vector<int32_t> verify_input_ids;
        std::vector<float> accepted_probabilities;
        std::vector<SampledToken> output_tokens;
        SpeculativeProposal proposal;
        bool speculative_active = true;
        bool window_verify = use_mtp && model.gated_residual_chain;
        if (window_verify)
        {
            for (size_t i = 0; i < model.net.layer_plans.size(); ++i)
            {
                const CompiledLayerPlan& layer = model.net.layer_plans[i];
                if (layer.ple.enabled() && layer.ple.convolution_kernel_size <= 1)
                {
                    window_verify = false;
                    break;
                }
            }
        }
        const uint32_t mtp_hidden_columns = model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual
                                                ? model.descriptor.hidden_size * model.descriptor.hyper_connection_multiplier
                                                : model.descriptor.hidden_size;
        size_t consecutive_rejected_proposals = 0;
        SpeculativeDraftSamplerContext sampler_ctx;
        sampler_ctx.session = this;
        sampler_ctx.sampling = &opt.sampling;

        while (out_result->tokens.size() < opt.max_new_tokens)
        {
            verify_input_ids.clear();
            accepted_probabilities.clear();
            output_tokens.clear();
            const int32_t anchor = out_result->tokens.back().token_id;
            const size_t remaining = opt.max_new_tokens - out_result->tokens.size();
            if (remaining == 1 || !speculative_active)
            {
                proposal = SpeculativeProposal();
                Result<void> decoded = decode_unlocked(anchor, 1);
                if (!decoded)
                    return decoded.error();
                const Span<const float> step_logits = state->logits.values();
                Result<SampledToken> sampled = sample_unlocked(step_logits.data(), step_logits.size(), opt.sampling);
                if (!sampled)
                    return sampled.error();
                StreamToken token;
                token.index = static_cast<uint32_t>(out_result->tokens.size());
                token.token_id = sampled.value().token_id;
                token.probability = sampled.value().probability;
                token.is_stop_token = contains_token(opt.stop_tokens, token.token_id);
                Result<bool> step_cb = emit_token(token, on_token, on_token_userdata, decode_text, decode_text_userdata);
                if (!step_cb)
                    return step_cb.error();
                out_result->tokens.push_back(std::move(token));
                if (!step_cb.value())
                {
                    out_result->stopped_by_callback = true;
                    break;
                }
                if (out_result->tokens.back().is_stop_token)
                {
                    out_result->stopped_by_stop_token = true;
                    break;
                }
                continue;
            }

            Result<void> draft_transaction = begin_speculative_cache(use_mtp,
                                                                     state->speculative_layers,
                                                                     model.speculative.block_size,
                                                                     false);
            if (!draft_transaction)
                return draft_transaction.error();
            Result<void> proposed = propose_speculative(model,
                                                        anchor,
                                                        stats,
                                                        *state,
                                                        token_count,
                                                        proposal,
                                                        &sample_speculative_draft_token,
                                                        &sampler_ctx);
            Result<void> discarded_draft_cache = finish_speculative_cache(*state,
                                                                          use_mtp,
                                                                          state->speculative_layers,
                                                                          proposed ? proposal.committed_context_rows : 0);
            if (!discarded_draft_cache)
                return discarded_draft_cache.error();
            if (!proposed)
                return proposed.error();

            size_t draft_count = std::min(proposal.token_ids.size(), remaining - 1);
            if (opt.speculative_max_draft_tokens != 0)
                draft_count = std::min(draft_count, static_cast<size_t>(opt.speculative_max_draft_tokens));
            if (opt.speculative_confidence_threshold > 0.0f && !proposal.confidence_logits.empty())
            {
                draft_count = std::min(draft_count, proposal.confidence_logits.size());
                for (size_t index = 0; index < draft_count; ++index)
                {
                    const float confidence = 1.0f / (1.0f + float_approximate_exp(-proposal.confidence_logits[index]));
                    if (confidence < opt.speculative_confidence_threshold)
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
            Result<void> target_transaction = begin_speculative_cache(use_mtp,
                                                                      state->layers,
                                                                      verify_input_ids.size(),
                                                                      window_verify);
            if (!target_transaction && window_verify)
            {
                const Error transaction_error = target_transaction.error();
                if (transaction_error.code != ErrorCode::UnsupportedModel)
                    return transaction_error;
                window_verify = false;
                target_transaction = begin_speculative_cache(use_mtp,
                                                             state->layers,
                                                             verify_input_ids.size(),
                                                             false);
            }
            if (!target_transaction)
                return target_transaction.error();

            std::vector<ActivationBuffer> sequential_logits;
            Result<void> verified = forward_speculative_verify(model,
                                                               *state,
                                                               stats_scratch,
                                                               token_count,
                                                               verify_input_ids,
                                                               draft_count,
                                                               use_mtp,
                                                               window_verify,
                                                               mtp_hidden_columns,
                                                               sequential_logits);
            if (!verified)
            {
                Result<void> rolled_back = finish_speculative_cache(*state, use_mtp, state->layers, 0);
                if (!rolled_back)
                    return rolled_back.error();
                return verified.error();
            }

            size_t accepted = 0;
            accepted_probabilities.reserve(draft_count);
            while (accepted < draft_count)
            {
                const Span<const float> target_row = target_logits_row_at(*state,
                                                                          sequential_logits,
                                                                          use_mtp,
                                                                          window_verify,
                                                                          accepted);
                if (opt.sampling.temperature == 0.0f)
                {
                    Result<SampledToken> target_token = sample_unlocked(target_row.data(),
                                                                        target_row.size(),
                                                                        opt.sampling);
                    if (!target_token)
                    {
                        Result<void> rolled_back = finish_speculative_cache(*state, use_mtp, state->layers, 0);
                        if (!rolled_back)
                            return rolled_back.error();
                        return target_token.error();
                    }
                    if (target_token.value().token_id != proposal.token_ids[accepted])
                        break;
                    accepted_probabilities.push_back(1.0f);
                }
                else
                {
                    float target_normalizer = 0.0f;
                    float draft_normalizer = 0.0f;
                    const Span<const float> draft_row = proposal.logits[accepted].values();
                    const int target_rc = sampler.build_distribution(target_row.data(),
                                                                     target_row.size(),
                                                                     opt.sampling,
                                                                     speculative_target_candidates,
                                                                     &target_normalizer);
                    const int draft_rc = sampler.build_distribution(draft_row.data(),
                                                                    draft_row.size(),
                                                                    opt.sampling,
                                                                    speculative_draft_candidates,
                                                                    &draft_normalizer);
                    if (target_rc != NCNN_MOE_OK || draft_rc != NCNN_MOE_OK)
                    {
                        Result<void> rolled_back = finish_speculative_cache(*state, use_mtp, state->layers, 0);
                        if (!rolled_back)
                            return rolled_back.error();
                        return Error{ErrorCode::InvalidArgument, sampler.last_error()};
                    }
                    for (size_t ci = 0; ci < speculative_target_candidates.size(); ++ci)
                        speculative_target_candidates[ci].probability /= target_normalizer;
                    for (size_t ci = 0; ci < speculative_draft_candidates.size(); ++ci)
                        speculative_draft_candidates[ci].probability /= draft_normalizer;
                    const int32_t token_id = proposal.token_ids[accepted];
                    const float target_probability = Sampler::candidate_probability(speculative_target_candidates.data(),
                                                                                    speculative_target_candidates.size(),
                                                                                    token_id);
                    const float draft_probability = Sampler::candidate_probability(speculative_draft_candidates.data(),
                                                                                   speculative_draft_candidates.size(),
                                                                                   token_id);
                    if (draft_probability <= 0.0f)
                    {
                        Result<void> rolled_back = finish_speculative_cache(*state, use_mtp, state->layers, 0);
                        if (!rolled_back)
                            return rolled_back.error();
                        return Error{ErrorCode::InternalError, "sampled draft token has zero probability"};
                    }
                    const float acceptance_probability = std::min(1.0f, target_probability / draft_probability);
                    if (sampler.next_unit_float() >= acceptance_probability)
                        break;
                    accepted_probabilities.push_back(target_probability);
                }
                ++accepted;
            }
            if (accepted == 0 && !use_mtp)
            {
                Result<void> rolled_back = finish_speculative_cache(*state, use_mtp, state->layers, 0);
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

            Result<SampledToken> next = select_next_speculative_token(*this,
                                                                      model,
                                                                      opt,
                                                                      sequential_logits,
                                                                      accepted,
                                                                      draft_count,
                                                                      use_mtp,
                                                                      window_verify);
            if (!next)
            {
                Result<void> rolled_back = finish_speculative_cache(*state, use_mtp, state->layers, 0);
                if (!rolled_back)
                    return rolled_back.error();
                return next.error();
            }

            output_tokens.reserve(accepted + 1);
            for (size_t index = 0; index < accepted; ++index)
                output_tokens.push_back(SampledToken(proposal.token_ids[index], accepted_probabilities[index]));
            output_tokens.push_back(next.value());

            size_t emitted = 0;
            bool continue_generation = true;
            for (size_t i = 0; i < output_tokens.size(); ++i)
            {
                const SampledToken& sampled = output_tokens[i];
                StreamToken token;
                token.index = static_cast<uint32_t>(out_result->tokens.size());
                token.token_id = sampled.token_id;
                token.probability = sampled.probability;
                token.is_stop_token = contains_token(opt.stop_tokens, token.token_id);
                Result<bool> step_cb = emit_token(token, on_token, on_token_userdata, decode_text, decode_text_userdata);
                if (!step_cb)
                {
                    Result<void> rolled_back = finish_speculative_cache(*state, use_mtp, state->layers, 0);
                    if (!rolled_back)
                        return rolled_back.error();
                    return step_cb.error();
                }
                out_result->tokens.push_back(std::move(token));
                ++emitted;
                if (!step_cb.value())
                {
                    out_result->stopped_by_callback = true;
                    continue_generation = false;
                    break;
                }
                if (out_result->tokens.back().is_stop_token)
                {
                    out_result->stopped_by_stop_token = true;
                    continue_generation = false;
                    break;
                }
                if (out_result->tokens.size() == opt.max_new_tokens)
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
                if (model.vulkan_runtime)
                    replay_before = get_vulkan_statistics(model.vulkan_runtime);
                Result<void> replayed = replay_speculative_verify_rows(model, *state, emitted);
                if (!replayed)
                    return replayed.error();
                Result<void> committed = finish_state_cache_window_transaction(state->layers, emitted);
                if (!committed)
                    return committed.error();
                verify_window_replay_started = false;
                if (model.vulkan_runtime)
                    record_vulkan_delta(stats_scratch, replay_before, get_vulkan_statistics(model.vulkan_runtime));
                state->execution_failed = previous_execution_failure;
            }
            else
            {
                state->execution_failed = true;
                Result<void> committed = finish_speculative_cache(*state, use_mtp, state->layers, emitted);
                if (!committed)
                    return committed.error();
            }

            state->speculative_main_hidden.reset(emitted, state->speculative_main_hidden.columns(), false);
            if (use_mtp)
            {
                state->speculative_direct_alignment_ids.resize(emitted);
                for (size_t index = 0; index < emitted; ++index)
                    state->speculative_direct_alignment_ids[index] = output_tokens[index].token_id;
            }
            Result<void> speculative_context = update_speculative_context(model, stats_scratch, *state);
            if (!speculative_context)
                return speculative_context.error();
            stats_scratch.speculative_accepted_tokens += emitted > 0 ? emitted - 1 : 0;
            commit_execution(0, emitted);
            if (!continue_generation)
                break;
        }
        return Result<void>();
    }
    catch (...)
    {
        Result<void> target = finish_speculative_cache(*state, use_mtp, state->layers, 0);
        Result<void> draft = finish_speculative_cache(*state, use_mtp, state->speculative_layers, 0);
        if (verify_window_replay_started)
            state->execution_failed = true;
        if (!target)
            return target.error();
        if (!draft)
            return draft.error();
        throw;
    }
}

void SessionPrivate::begin_generation(uint64_t input_tokens)
{
    generation_input_tokens.store(input_tokens);
    generation_output_tokens.store(0);
    generation_elapsed_us.store(0);
    generation_first_token_us.store(0);
    generation_start_us.store(monotonic_time_us());
    generation_active.store(1);
    const SessionStatistics snapshot = snapshot_stats();
    stats_mutex.lock();
    metrics_base = metric_counters(snapshot, 0);
    metrics_valid = true;
    stats_mutex.unlock();
}

void SessionPrivate::finish_generation() noexcept
{
    if (generation_active.load() == 0)
        return;
    const uint64_t end_us = monotonic_time_us();
    const uint64_t start_us = generation_start_us.load();
    generation_elapsed_us.store(end_us >= start_us ? end_us - start_us : 0);
    generation_active.store(0);
}

Prefill::Prefill()
    : session(0),
      last_processed_tokens(0),
      last_has_logits(0)
{
    error_message[0] = '\0';
}

void Prefill::init(Session* target_session)
{
    session = target_session;
    last_processed_tokens = 0;
    last_has_logits = 0;
    error_message[0] = '\0';
}

void Prefill::clear()
{
    session = 0;
    last_processed_tokens = 0;
    last_has_logits = 0;
    error_message[0] = '\0';
}

int Prefill::run(const int32_t* input_ids,
                 size_t count,
                 int compute_logits,
                 const MultimodalPrefill* multimodal)
{
    if (!session || session->empty())
    {
        copy_session_error(error_message, sizeof(error_message), "prefill session is null or empty");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (!input_ids && count > 0)
    {
        copy_session_error(error_message, sizeof(error_message), "prefill input_ids cannot be null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (!session->d->try_acquire_busy())
    {
        copy_session_error(error_message, sizeof(error_message), "session is busy");
        return NCNN_MOE_ERR_BUSY;
    }

    int status = NCNN_MOE_OK;
    try
    {
        Result<void> executed = session->d->prefill_unlocked(input_ids, count, multimodal, compute_logits);
        if (!executed)
        {
            copy_session_error(error_message, sizeof(error_message), executed.error().message.c_str());
            status = error_to_status_code(executed.error().code);
        }
        else
        {
            last_processed_tokens = static_cast<uint32_t>(count);
            last_has_logits = compute_logits ? 1 : 0;
            session->d->stats_mutex.lock();
            session->d->metrics_valid = false;
            session->d->stats_mutex.unlock();
            error_message[0] = '\0';
        }
    }
    catch (const std::exception& error)
    {
        copy_session_error(error_message, sizeof(error_message), error.what());
        status = NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        copy_session_error(error_message, sizeof(error_message), "prefill failed");
        status = NCNN_MOE_ERR_INTERNAL;
    }
    session->d->release_busy();
    return status;
}

const float* Prefill::logits() const
{
    if (!session || session->empty() || !last_has_logits)
        return 0;
    return session->d->logits_ptr();
}

size_t Prefill::logits_size() const
{
    if (!session || session->empty() || !last_has_logits)
        return 0;
    return session->d->logits_count();
}

int Prefill::extract_logits(float* out, size_t capacity) const
{
    if (!session || session->empty() || !last_has_logits || !out)
        return NCNN_MOE_ERR_INVALID_ARG;
    if (!session->d->try_acquire_busy())
        return NCNN_MOE_ERR_BUSY;

    int status = NCNN_MOE_OK;
    const float* src = session->d->logits_ptr();
    const size_t count = session->d->logits_count();
    if (!src || count == 0)
        status = NCNN_MOE_ERR_INTERNAL;
    else if (capacity < count)
        status = NCNN_MOE_ERR_INVALID_ARG;
    else
        std::memcpy(out, src, count * sizeof(float));
    session->d->release_busy();
    return status;
}

uint32_t Prefill::processed_tokens() const
{
    return last_processed_tokens;
}

const char* Prefill::last_error() const
{
    return error_message;
}

Decode::Decode()
    : session(0),
      last_has_logits(0)
{
    error_message[0] = '\0';
}

void Decode::init(Session* target_session)
{
    session = target_session;
    last_has_logits = 0;
    error_message[0] = '\0';
}

void Decode::clear()
{
    session = 0;
    last_has_logits = 0;
    error_message[0] = '\0';
}

int Decode::step(int32_t input_id, int compute_logits)
{
    if (!session || session->empty())
    {
        copy_session_error(error_message, sizeof(error_message), "decode session is null or empty");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (!session->d->try_acquire_busy())
    {
        copy_session_error(error_message, sizeof(error_message), "session is busy");
        return NCNN_MOE_ERR_BUSY;
    }

    int status = NCNN_MOE_OK;
    try
    {
        Result<void> executed = session->d->decode_unlocked(input_id, compute_logits);
        if (!executed)
        {
            copy_session_error(error_message, sizeof(error_message), executed.error().message.c_str());
            status = error_to_status_code(executed.error().code);
        }
        else
        {
            last_has_logits = compute_logits ? 1 : 0;
            session->d->stats_mutex.lock();
            session->d->metrics_valid = false;
            session->d->stats_mutex.unlock();
            error_message[0] = '\0';
        }
    }
    catch (const std::exception& error)
    {
        copy_session_error(error_message, sizeof(error_message), error.what());
        status = NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        copy_session_error(error_message, sizeof(error_message), "decode failed");
        status = NCNN_MOE_ERR_INTERNAL;
    }
    session->d->release_busy();
    return status;
}

const float* Decode::logits() const
{
    if (!session || session->empty() || !last_has_logits)
        return 0;
    return session->d->logits_ptr();
}

size_t Decode::logits_size() const
{
    if (!session || session->empty() || !last_has_logits)
        return 0;
    return session->d->logits_count();
}

int Decode::extract_logits(float* out, size_t capacity) const
{
    if (!session || session->empty() || !last_has_logits || !out)
        return NCNN_MOE_ERR_INVALID_ARG;
    if (!session->d->try_acquire_busy())
        return NCNN_MOE_ERR_BUSY;

    int status = NCNN_MOE_OK;
    const float* src = session->d->logits_ptr();
    const size_t count = session->d->logits_count();
    if (!src || count == 0)
        status = NCNN_MOE_ERR_INTERNAL;
    else if (capacity < count)
        status = NCNN_MOE_ERR_INVALID_ARG;
    else
        std::memcpy(out, src, count * sizeof(float));
    session->d->release_busy();
    return status;
}

uint64_t Decode::sequence_length() const
{
    if (!session)
        return 0;
    return session->sequence_length();
}

const char* Decode::last_error() const
{
    return error_message;
}

Generator::Generator()
    : session(0)
{
    error_message[0] = '\0';
}

void Generator::init(Session* target_session)
{
    session = target_session;
    error_message[0] = '\0';
}

void Generator::clear()
{
    session = 0;
    error_message[0] = '\0';
}

int Generator::run(const int32_t* input_ids,
                   size_t count,
                   const GenerationOptions& opt,
                   GenerationResult* out_result,
                   TokenStreamFunc on_token,
                   void* on_token_userdata,
                   TokenTextDecodeFunc decode_text,
                   void* decode_text_userdata,
                   const MultimodalPrefill* multimodal)
{
    if (!session || session->empty() || !out_result)
    {
        copy_session_error(error_message, sizeof(error_message), "generator session or output is invalid");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (!input_ids && count > 0)
    {
        copy_session_error(error_message, sizeof(error_message), "generator input_ids cannot be null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (opt.max_new_tokens == 0)
    {
        copy_session_error(error_message, sizeof(error_message), "max_new_tokens must be non-zero");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (!std::isfinite(opt.speculative_confidence_threshold)
        || opt.speculative_confidence_threshold < 0.0f
        || opt.speculative_confidence_threshold > 1.0f)
    {
        copy_session_error(error_message, sizeof(error_message), "speculative_confidence_threshold must be in [0, 1]");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    const char* valid_sampling = Sampler::validate_options_error(opt.sampling);
    if (valid_sampling != 0)
    {
        copy_session_error(error_message, sizeof(error_message), valid_sampling);
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (!session->d->try_acquire_busy())
    {
        copy_session_error(error_message, sizeof(error_message), "session is busy");
        return NCNN_MOE_ERR_BUSY;
    }

    Result<void> valid_state = validate_execution_state(*session->d->state);
    if (!valid_state)
    {
        session->d->release_busy();
        copy_session_error(error_message, sizeof(error_message), valid_state.error().message.c_str());
        return error_to_status_code(valid_state.error().code);
    }

    const CompiledModel& compiled = *session->d->compiled;
    expert_backend_enter_foreground(compiled.expert_backend);

    int status = NCNN_MOE_OK;
    try
    {
        session->d->begin_generation(count);
        Result<void> ret = session->d->generate_unlocked(input_ids,
                                                         count,
                                                         opt,
                                                         out_result,
                                                         on_token,
                                                         on_token_userdata,
                                                         decode_text,
                                                         decode_text_userdata,
                                                         multimodal);
        session->d->finish_generation();
        expert_backend_leave_foreground(compiled.expert_backend);
        if (!ret)
        {
            copy_session_error(error_message, sizeof(error_message), ret.error().message.c_str());
            status = error_to_status_code(ret.error().code);
        }
        else
        {
            error_message[0] = '\0';
        }
    }
    catch (const std::exception& error)
    {
        session->d->finish_generation();
        expert_backend_leave_foreground(compiled.expert_backend);
        copy_session_error(error_message, sizeof(error_message), error.what());
        status = NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        session->d->finish_generation();
        expert_backend_leave_foreground(compiled.expert_backend);
        copy_session_error(error_message, sizeof(error_message), "generation failed");
        status = NCNN_MOE_ERR_INTERNAL;
    }
    session->d->release_busy();
    return status;
}

const char* Generator::last_error() const
{
    return error_message;
}

Session::Session()
    : d(new SessionPrivate)
{
}

Session::~Session()
{
    clear();
    delete d;
}

bool Session::empty() const
{
    return !d || !d->compiled || !d->state;
}

void Session::clear()
{
    if (!d)
        return;
    while (!d->try_acquire_busy())
        cpu_pause();
    d->clear();
    d->release_busy();
}

int Session::reset()
{
    if (empty())
        return NCNN_MOE_ERR_INVALID_ARG;
    if (!d->try_acquire_busy())
    {
        d->set_error("session is busy");
        return NCNN_MOE_ERR_BUSY;
    }
    const int status = d->reset_unlocked();
    d->release_busy();
    return status;
}

uint64_t Session::sequence_length() const
{
    return d ? d->atomic_token_count.load() : 0;
}

SessionStatistics Session::statistics() const
{
    if (empty())
        return SessionStatistics();
    return d->snapshot_stats();
}

SessionMetrics Session::metrics() const
{
    if (empty())
        return SessionMetrics();

    SessionMetrics result;
    const SessionStatistics current = d->snapshot_stats();
    result.cumulative = metric_counters(current, 0);

    d->stats_mutex.lock();
    const bool valid = d->metrics_valid;
    const RuntimeMetricCounters base = d->metrics_base;
    d->stats_mutex.unlock();

    const RuntimeMetricCounters& baseline = valid ? base : result.cumulative;
    result.generation = metric_counters(current, &baseline);
    result.gpu_available = uses_vulkan(d->compiled->opt.hybrid_mode);

    const bool active = d->generation_active.load() != 0;
    const uint64_t input_tokens = d->generation_input_tokens.load();
    const uint64_t output_tokens = d->generation_output_tokens.load();
    const uint64_t start_us = d->generation_start_us.load();
    const uint64_t first_token_us = d->generation_first_token_us.load();
    uint64_t elapsed_us = d->generation_elapsed_us.load();
    if (active)
    {
        const uint64_t now_us = monotonic_time_us();
        elapsed_us = now_us >= start_us ? now_us - start_us : 0;
    }

    result.timing.active = active;
    result.timing.input_tokens = input_tokens;
    result.timing.output_tokens = output_tokens;
    result.timing.elapsed_microseconds = elapsed_us;

    uint64_t ttft_us = 0;
    if (output_tokens != 0 && first_token_us >= start_us)
    {
        ttft_us = first_token_us - start_us;
        result.timing.has_prompt_elapsed = true;
        result.timing.prompt_elapsed_microseconds = ttft_us;
        result.timing.has_ttft = true;
        result.timing.ttft_microseconds = ttft_us;
        if (input_tokens != 0 && ttft_us != 0)
        {
            result.timing.has_prompt_tokens_per_second = true;
            result.timing.prompt_tokens_per_second = static_cast<double>(input_tokens) * 1000000.0
                                                     / static_cast<double>(ttft_us);
        }
    }

    if (output_tokens != 0 && elapsed_us >= ttft_us)
    {
        const uint64_t decode_elapsed_us = elapsed_us - ttft_us;
        result.timing.has_generation_elapsed = true;
        result.timing.generation_elapsed_microseconds = decode_elapsed_us;
        if (output_tokens > 1 && decode_elapsed_us != 0)
        {
            const uint64_t decode_tokens = output_tokens - 1;
            result.timing.has_tpot = true;
            result.timing.tpot_microseconds = static_cast<double>(decode_elapsed_us) / static_cast<double>(decode_tokens);
            result.timing.has_generation_tokens_per_second = true;
            result.timing.generation_tokens_per_second = static_cast<double>(decode_tokens) * 1000000.0 / static_cast<double>(decode_elapsed_us);
            result.timing.has_decode_tokens_per_second = true;
            result.timing.decode_tokens_per_second = result.timing.generation_tokens_per_second;
        }
    }
    return result;
}

const char* Session::last_error() const
{
    return d ? d->error_message : "";
}

Prefill Session::create_prefill()
{
    Prefill role;
    role.init(this);
    return role;
}

Decode Session::create_decode()
{
    Decode role;
    role.init(this);
    return role;
}

Generator Session::create_generator()
{
    Generator role;
    role.init(this);
    return role;
}

} // namespace moe
} // namespace ncnn
