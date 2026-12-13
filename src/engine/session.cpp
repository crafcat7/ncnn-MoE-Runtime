#include "ncnn/moe/session.h"

#include "executor.h"
#include "expertbackend.h"
#include "graph/compiledmodel.h"
#include "graphresources.h"
#include "kernels/fastmath.h"
#include "kernels/latentattention.h"
#include "kernels/statecache.h"
#include "kernels/vector.h"
#include "session_private.h"
#include "sessionstate.h"
#include "storage/expertcache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

static constexpr const char* token_id_error_message = "token id is outside the model vocabulary";
static constexpr const char* execution_failure_error_message = "session is unavailable after an execution failure; reset is required";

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

SessionPrivate::SessionPrivate()
    : token_count(0),
      state(0),
      prefill_chunk_size(512),
      use_speculative_context(true),
      mrope_active(false),
      mrope_next_position(0),
      metrics_valid(false),
      generation_active(false),
      generation_input_tokens(0),
      generation_output_tokens(0),
      generation_elapsed_microseconds(0)
{
    atomic_token_count.init(0);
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
}

void SessionPrivate::clear()
{
    delete state;
    state = 0;
    compiled.reset();
    token_count = 0;
    atomic_token_count.store(0);
    stats = SessionStatistics();
    stats_scratch = SessionStatistics();
    sampler.clear();
    prefill_chunk_size = 512;
    use_speculative_context = true;
    mrope_active = false;
    mrope_next_position = 0;
    metrics_base = RuntimeMetricCounters();
    metrics_valid = false;
    generation_active = false;
    generation_input_tokens = 0;
    generation_output_tokens = 0;
    generation_elapsed_microseconds = 0;
    generation_start_time = {};
    generation_first_token_time = {};
    speculative_target_candidates.clear();
    speculative_draft_candidates.clear();
}

uint32_t SessionPrivate::context_limit(const MoeModelDescriptor& descriptor) noexcept
{
    if (descriptor.layers.empty())
        return 0;
    const AttentionDescriptor& attention = descriptor.layers.front().attention;
    return attention.kind == AttentionKind::None ? 0 : attention.max_context_length;
}

Session::Session()
    : d(new SessionPrivate)
{
}

Session::Session(std::shared_ptr<const CompiledModel> _compiled, const SessionOptions& opt)
    : d(new SessionPrivate)
{
    d->init(std::move(_compiled), opt);
}

Session::~Session()
{
    clear();
    delete d;
}

void Session::init_compiled(const std::shared_ptr<const CompiledModel>& _compiled, const SessionOptions& opt)
{
    d->mutex.lock();
    d->init(_compiled, opt);
    d->mutex.unlock();
}

bool Session::empty() const
{
    return !d || !d->compiled || !d->state;
}

void Session::clear()
{
    if (!d)
        return;
    d->mutex.lock();
    d->clear();
    d->mutex.unlock();
}

int Session::reset_state()
{
    if (empty())
        return NCNN_MOE_ERR_INVALID_ARG;
    char err_buf[NCNN_MOE_SESSION_ERROR_CAPACITY];
    err_buf[0] = '\0';
    d->mutex.lock();
    const int status = d->reset_unlocked(err_buf, sizeof(err_buf));
    d->mutex.unlock();
    return status;
}

int Session::sample_token(const float* logits, size_t vocab_size, const SamplingOptions& opt, SampledToken* out)
{
    if (!d)
        return NCNN_MOE_ERR_INVALID_ARG;
    d->mutex.lock();
    int status = NCNN_MOE_OK;
    try
    {
        status = d->sampler.sample(logits, vocab_size, opt, out);
    }
    catch (...)
    {
        status = NCNN_MOE_ERR_INTERNAL;
    }
    d->mutex.unlock();
    return status;
}

uint64_t Session::sequence_length() const noexcept
{
    return d ? d->atomic_token_count.load() : 0;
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

const float* Session::logits() const
{
    if (!d || !d->state || d->state->logits.rows() == 0 || d->state->logits.columns() == 0)
        return 0;
    return d->state->logits.row(0);
}

size_t Session::logits_size() const
{
    if (!d || !d->state || d->state->logits.rows() == 0 || d->state->logits.columns() == 0)
        return 0;
    return d->state->logits.rows() * static_cast<size_t>(d->state->logits.columns());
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

    int status = NCNN_MOE_OK;
    session->d->mutex.lock();
    try
    {
        const std::span<const int32_t> tokens(input_ids, count);
        auto executed = session->d->prefill_unlocked(tokens, multimodal, compute_logits);
        if (!executed)
        {
            copy_session_error(error_message, sizeof(error_message), executed.error().message.c_str());
            status = error_to_status_code(executed.error().code);
        }
        else
        {
            last_processed_tokens = static_cast<uint32_t>(count);
            last_has_logits = compute_logits ? 1 : 0;
            session->d->metrics_valid = false;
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
    session->d->mutex.unlock();
    return status;
}

const float* Prefill::logits() const
{
    if (!session || !last_has_logits)
        return 0;
    return session->logits();
}

size_t Prefill::logits_size() const
{
    if (!session || !last_has_logits)
        return 0;
    return session->logits_size();
}

int Prefill::extract_logits(float* out, size_t capacity) const
{
    if (!session || !last_has_logits || !out)
        return NCNN_MOE_ERR_INVALID_ARG;

    int status = NCNN_MOE_OK;
    session->d->mutex.lock();
    const float* src = session->logits();
    const size_t count = session->logits_size();
    if (!src || count == 0)
        status = NCNN_MOE_ERR_INTERNAL;
    else if (capacity < count)
        status = NCNN_MOE_ERR_INVALID_ARG;
    else
        std::memcpy(out, src, count * sizeof(float));
    session->d->mutex.unlock();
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

    int status = NCNN_MOE_OK;
    session->d->mutex.lock();
    try
    {
        auto executed = session->d->decode_unlocked(input_id, compute_logits);
        if (!executed)
        {
            copy_session_error(error_message, sizeof(error_message), executed.error().message.c_str());
            status = error_to_status_code(executed.error().code);
        }
        else
        {
            last_has_logits = compute_logits ? 1 : 0;
            session->d->metrics_valid = false;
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
    session->d->mutex.unlock();
    return status;
}

const float* Decode::logits() const
{
    if (!session || !last_has_logits)
        return 0;
    return session->logits();
}

size_t Decode::logits_size() const
{
    if (!session || !last_has_logits)
        return 0;
    return session->logits_size();
}

int Decode::extract_logits(float* out, size_t capacity) const
{
    if (!session || !last_has_logits || !out)
        return NCNN_MOE_ERR_INVALID_ARG;

    int status = NCNN_MOE_OK;
    session->d->mutex.lock();
    const float* src = session->logits();
    const size_t count = session->logits_size();
    if (!src || count == 0)
        status = NCNN_MOE_ERR_INTERNAL;
    else if (capacity < count)
        status = NCNN_MOE_ERR_INVALID_ARG;
    else
        std::memcpy(out, src, count * sizeof(float));
    session->d->mutex.unlock();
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

SessionStatistics SessionPrivate::snapshot_stats() const
{
    SessionStatistics result = stats;
    if (compiled->expert_cache)
        apply_cache_stats(result, compiled->expert_cache->statistics());
    if (compiled->expert_backend)
        apply_backend_stats(result, compiled->expert_backend->statistics());
    return result;
}

SessionStatistics Session::statistics() const
{
    if (empty())
        return SessionStatistics();
    d->mutex.lock();
    const SessionStatistics snapshot = d->snapshot_stats();
    d->mutex.unlock();
    return snapshot;
}

void SessionPrivate::commit_execution(uint64_t prefill_tokens, uint64_t decode_tokens)
{
    stats = stats_scratch;
    stats.prefill_tokens += prefill_tokens;
    stats.decode_tokens += decode_tokens;
    token_count += prefill_tokens + decode_tokens;
    atomic_token_count.store(token_count);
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

Result<void> SessionPrivate::prefill_unlocked(std::span<const int32_t> input_ids,
                                              const MultimodalPrefill* multimodal,
                                              int compute_logits)
{
    auto valid_state = validate_execution_state(*state);
    if (!valid_state)
        return valid_state.error();
    if (input_ids.empty())
        return Error{ErrorCode::InvalidArgument, "prefill requires at least one token"};
    if (input_ids.size() > std::numeric_limits<uint32_t>::max())
        return Error{ErrorCode::InvalidArgument, "prefill token count exceeds uint32 range"};
    const uint32_t max_context_length = context_limit(compiled->descriptor);
    if (max_context_length > 0 && input_ids.size() > max_context_length - std::min<uint64_t>(token_count, max_context_length))
        return Error{ErrorCode::InvalidArgument, "prefill exceeds the model context length"};
    auto valid_tokens = validate_token_ids(compiled->descriptor, input_ids);
    if (!valid_tokens)
        return valid_tokens.error();

    const uint32_t hidden_size = compiled->descriptor.hidden_size;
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

    const CompiledModel& model = *compiled;
    state->planned_context = std::max<uint64_t>(state->planned_context, token_count + input_ids.size());
    state->execution_failed = true;
    stats_scratch = stats;
    SessionStatistics& updated_statistics = stats_scratch;
    size_t processed_tokens = 0;
    // Device workspaces and resident graph resources are planned for
    // default_prefill_rows; never run a larger default prefill chunk than the
    // plan anticipates on Vulkan sessions. An explicit chunk size still wins.
    size_t chunk_cap = prefill_chunk_size;
    if (chunk_cap == 0 && !model.memory_plan.gpu_devices.empty())
        chunk_cap = default_prefill_rows;
    while (processed_tokens < input_ids.size())
    {
        const size_t remaining_tokens = input_ids.size() - processed_tokens;
        size_t chunk_size = chunk_cap == 0 ? remaining_tokens
                                           : std::min<size_t>(remaining_tokens, chunk_cap);
        if (model.graph_resources && !model.memory_plan.gpu_devices.empty())
        {
            auto admitted = admit_prefill_chunk(model, chunk_size, state->planned_context);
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
        const LogitsOutput logits_output = (compute_logits && processed_tokens + chunk_size == input_ids.size())
                                               ? LogitsOutput::Last
                                               : LogitsOutput::None;
        auto executed = forward_model(model,
                                      chunk,
                                      updated_statistics,
                                      *state,
                                      token_count + processed_tokens,
                                      logits_output,
                                      overrides,
                                      chunk_positions);
        if (!executed)
            return executed.error();
        auto speculative_context = update_speculative_context(model,
                                                              updated_statistics,
                                                              *state);
        if (!speculative_context)
            return speculative_context.error();
        if (logits_output == LogitsOutput::Last)
        {
            if (state->logits.rows() != 1
                || state->logits.columns() != model.descriptor.vocabulary_size)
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
    if (empty())
        return Error{ErrorCode::InvalidArgument, "session is empty"};
    try
    {
        PrefillResult result;
        // Reserve the public result before execution arms the failure marker.
        result.logits.reserve(d->compiled->descriptor.vocabulary_size);
        Prefill role = create_prefill();
        const int status = role.run(input_ids.data(), input_ids.size(), 1, multimodal);
        if (status != NCNN_MOE_OK)
            return Error{status_code_to_error_code(status), role.last_error()};
        const size_t count = role.logits_size();
        result.logits.resize(count);
        if (count > 0)
        {
            const int extract_status = role.extract_logits(result.logits.data(), count);
            if (extract_status != NCNN_MOE_OK)
                return Error{ErrorCode::InternalError, "failed to extract prefill logits"};
        }
        result.processed_tokens = role.processed_tokens();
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

Result<void> SessionPrivate::decode_unlocked(int32_t input_id, int compute_logits)
{
    auto valid_state = validate_execution_state(*state);
    if (!valid_state)
        return valid_state.error();
    const uint32_t max_context_length = context_limit(compiled->descriptor);
    if (max_context_length > 0 && token_count >= max_context_length)
        return Error{ErrorCode::InvalidArgument, "decode exceeds the model context length"};
    const std::array<int32_t, 1> input = {input_id};
    auto valid_tokens = validate_token_ids(compiled->descriptor, input);
    if (!valid_tokens)
        return valid_tokens.error();
    const CompiledModel& model = *compiled;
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
    const LogitsOutput logits_output = compute_logits ? LogitsOutput::All : LogitsOutput::None;
    auto executed = forward_model(model, input, updated_statistics, *state, token_count,
                                  logits_output,
                                  std::span<const EmbeddingOverride>{},
                                  decode_positions);
    if (!executed)
        return executed.error();
    if (compute_logits)
    {
        if (state->logits.rows() != 1
            || state->logits.columns() != model.descriptor.vocabulary_size)
        {
            return Error{ErrorCode::InternalError, "decode produced an invalid logits row"};
        }
    }
    else if (state->logits.rows() != 0)
    {
        return Error{ErrorCode::InternalError, "decode produced unexpected logits"};
    }
    auto speculative_context = update_speculative_context(model,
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
    if (empty())
        return Error{ErrorCode::InvalidArgument, "session is empty"};
    try
    {
        DecodeResult result;
        // Reserve the public result before execution arms the failure marker.
        result.logits.reserve(d->compiled->descriptor.vocabulary_size);
        Decode role = create_decode();
        const int status = role.step(input_id, 1);
        if (status != NCNN_MOE_OK)
            return Error{status_code_to_error_code(status), role.last_error()};
        const size_t count = role.logits_size();
        result.logits.resize(count);
        if (count > 0)
        {
            const int extract_status = role.extract_logits(result.logits.data(), count);
            if (extract_status != NCNN_MOE_OK)
                return Error{ErrorCode::InternalError, "failed to extract decode logits"};
        }
        result.sequence_length = role.sequence_length();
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

int SessionPrivate::reset_unlocked(char* err_buf, size_t err_cap)
{
    try
    {
        // Allocate before touching the live state so a failed reset leaves the
        // session usable instead of half-cleared.
        SessionState* next = new SessionState;
        token_count = 0;
        atomic_token_count.store(0);
        mrope_active = false;
        mrope_next_position = 0;
        stats = SessionStatistics();
        stats_scratch = SessionStatistics();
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
        delete state;
        state = next;
        state->use_speculative_context = use_speculative_context;
        metrics_base = RuntimeMetricCounters();
        metrics_valid = false;
        generation_active = false;
        generation_input_tokens = 0;
        generation_output_tokens = 0;
        generation_elapsed_microseconds = 0;
        generation_start_time = {};
        generation_first_token_time = {};
        return NCNN_MOE_OK;
    }
    catch (const std::exception& error)
    {
        copy_session_error(err_buf, err_cap, error.what());
        return NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        copy_session_error(err_buf, err_cap, "session reset failed");
        return NCNN_MOE_ERR_INTERNAL;
    }
}

Result<void> Session::reset()
{
    if (empty())
        return Error{ErrorCode::InvalidArgument, "session is empty"};
    char err_buf[NCNN_MOE_SESSION_ERROR_CAPACITY];
    err_buf[0] = '\0';
    d->mutex.lock();
    const int status = d->reset_unlocked(err_buf, sizeof(err_buf));
    d->mutex.unlock();
    if (status != NCNN_MOE_OK)
        return Error{ErrorCode::InternalError, err_buf};
    return {};
}

static bool contains_token(const std::vector<int32_t>& tokens, int32_t token)
{
    return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

Result<GenerationResult> Session::generate(std::span<const int32_t> input_ids, const GenerationOptions& opt, TokenStreamCallback on_token, TokenTextDecoder decode_text, const MultimodalPrefill* multimodal)
{
    if (empty())
        return Error{ErrorCode::InvalidArgument, "session is empty"};
    std::unique_lock<std::mutex> lock(d->mutex);
    auto valid_state = validate_execution_state(*d->state);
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
    auto valid_sampling = Sampler::validate_options_error(opt.sampling);
    if (valid_sampling != 0)
        return Error{ErrorCode::InvalidArgument, valid_sampling};

    const CompiledModel& compiled = *d->compiled;
    // Keep device-weight admission out of the foreground generation path.
    expert_backend_enter_foreground(compiled.expert_backend);

    try
    {
        d->begin_generation(input_ids.size());
        auto ret = d->generate_unlocked(input_ids, opt, on_token, decode_text, lock, multimodal);
        d->finish_generation();
        expert_backend_leave_foreground(compiled.expert_backend);
        return ret;
    }
    catch (const std::exception& error)
    {
        if (!lock.owns_lock())
            lock.lock();
        d->finish_generation();
        expert_backend_leave_foreground(compiled.expert_backend);
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        if (!lock.owns_lock())
            lock.lock();
        d->finish_generation();
        expert_backend_leave_foreground(compiled.expert_backend);
        return Error{ErrorCode::InternalError, "generation failed"};
    }
}

Result<bool> SessionPrivate::emit_token(StreamToken& token, const TokenStreamCallback& on_token, const TokenTextDecoder& decode_text, std::unique_lock<std::mutex>& lock)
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

Result<GenerationResult> SessionPrivate::generate_unlocked(std::span<const int32_t> input_ids, const GenerationOptions& opt, const TokenStreamCallback& on_token, const TokenTextDecoder& decode_text, std::unique_lock<std::mutex>& lock, const MultimodalPrefill* multimodal)
{
    const CompiledModel& model = *compiled;
    const bool use_speculative = use_speculative_context
                                 && opt.use_speculative
                                 && model.speculative.enabled();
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

Result<GenerationResult> SessionPrivate::generate_speculative(const GenerationOptions& opt, const TokenStreamCallback& on_token, const TokenTextDecoder& decode_text, std::unique_lock<std::mutex>& lock)
{
    const CompiledModel& compiled = *this->compiled;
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
                    float target_normalizer = 0.0f;
                    float draft_normalizer = 0.0f;
                    const std::span<const float> target_row = target_row_at(accepted);
                    const std::span<const float> draft_row = proposal.logits[accepted].values();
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
                        auto rolled_back = finish_cache(state->layers,
                                                        0);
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
                    if (sampler.next_unit_float()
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
                    SampledToken residual_token;
                    const int residual_rc = sampler.sample_residual(speculative_target_candidates.data(),
                                                                    speculative_target_candidates.size(),
                                                                    speculative_draft_candidates.data(),
                                                                    speculative_draft_candidates.size(),
                                                                    compiled.descriptor.vocabulary_size,
                                                                    &residual_token);
                    if (residual_rc != NCNN_MOE_OK)
                        return Error{status_code_to_error_code(residual_rc), sampler.last_error()};
                    return residual_token;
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

Result<SampledToken> SessionPrivate::sample_unlocked(std::span<const float> logits,
                                                     const SamplingOptions& opt)
{
    SampledToken selected;
    const int status = sampler.sample(logits.data(), logits.size(), opt, &selected);
    if (status != NCNN_MOE_OK)
        return Error{status_code_to_error_code(status), sampler.last_error()};
    return selected;
}

Result<SampledToken> Session::sample(std::span<const float> logits, const SamplingOptions& opt)
{
    if (!d)
        return Error{ErrorCode::InvalidArgument, "session is empty"};
    d->mutex.lock();
    try
    {
        auto sampled = d->sample_unlocked(logits, opt);
        d->mutex.unlock();
        return sampled;
    }
    catch (const std::exception& error)
    {
        d->mutex.unlock();
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        d->mutex.unlock();
        return Error{ErrorCode::InternalError, "sampling failed"};
    }
}

void SessionPrivate::begin_generation(uint64_t input_tokens)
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

void SessionPrivate::finish_generation() noexcept
{
    if (!generation_active)
        return;
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - generation_start_time);
    generation_elapsed_microseconds = static_cast<uint64_t>(elapsed.count());
    generation_active = false;
}

SessionMetrics Session::metrics() const
{
    if (empty())
        return SessionMetrics();
    d->mutex.lock();
    SessionMetrics result;
    const SessionStatistics current = d->snapshot_stats();
    result.cumulative = metric_counters(current, nullptr);
    const RuntimeMetricCounters& baseline = d->metrics_valid ? d->metrics_base : result.cumulative;
    result.generation = metric_counters(current, &baseline);
    result.gpu_available = uses_vulkan(d->compiled->opt.hybrid_mode);
    result.timing.active = d->generation_active;
    result.timing.input_tokens = d->generation_input_tokens;
    result.timing.output_tokens = d->generation_output_tokens;

    uint64_t elapsed_microseconds = d->generation_elapsed_microseconds;
    if (d->generation_active)
    {
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - d->generation_start_time);
        elapsed_microseconds = static_cast<uint64_t>(elapsed.count());
    }
    result.timing.elapsed_microseconds = elapsed_microseconds;

    uint64_t ttft_microseconds = 0;
    if (d->generation_output_tokens != 0)
    {
        const auto ttft = std::chrono::duration_cast<std::chrono::microseconds>(d->generation_first_token_time - d->generation_start_time);
        ttft_microseconds = static_cast<uint64_t>(ttft.count());
        result.timing.has_prompt_elapsed = true;
        result.timing.prompt_elapsed_microseconds = ttft_microseconds;
        result.timing.has_ttft = true;
        result.timing.ttft_microseconds = ttft_microseconds;
        if (d->generation_input_tokens != 0 && ttft_microseconds != 0)
        {
            result.timing.has_prompt_tokens_per_second = true;
            result.timing.prompt_tokens_per_second = static_cast<double>(d->generation_input_tokens) * 1000000.0
                                                     / static_cast<double>(ttft_microseconds);
        }
    }

    if (d->generation_output_tokens != 0 && elapsed_microseconds >= ttft_microseconds)
    {
        const uint64_t decode_elapsed_microseconds = elapsed_microseconds - ttft_microseconds;
        result.timing.has_generation_elapsed = true;
        result.timing.generation_elapsed_microseconds = decode_elapsed_microseconds;
        if (d->generation_output_tokens > 1 && decode_elapsed_microseconds != 0)
        {
            const uint64_t decode_tokens = d->generation_output_tokens - 1;
            result.timing.has_tpot = true;
            result.timing.tpot_microseconds = static_cast<double>(decode_elapsed_microseconds) / static_cast<double>(decode_tokens);
            result.timing.has_generation_tokens_per_second = true;
            result.timing.generation_tokens_per_second = static_cast<double>(decode_tokens) * 1000000.0 / static_cast<double>(decode_elapsed_microseconds);
            result.timing.has_decode_tokens_per_second = true;
            result.timing.decode_tokens_per_second = result.timing.generation_tokens_per_second;
        }
    }
    d->mutex.unlock();
    return result;
}

} // namespace moe
} // namespace ncnn
