#include "ncnn/moe/session.h"

#include "executor.h"
#include "graph/compiledmodel.h"
#include "graphresources.h"
#include "ncnn/moe/compat.h"
#include "session_private.h"
#include "sessionstate.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

SessionPrivate::SessionPrivate()
    : token_count(0),
      state(0),
      prefill_chunk_size(SessionOptions().prefill_chunk_size),
      use_speculative_context(true),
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
    delete state;
}

void SessionPrivate::init(std::shared_ptr<const CompiledModel> _compiled, const SessionOptions& opt)
{
    // Preserve the previous session if allocating its replacement fails.
    SessionState* next = new SessionState;
    clear();
    state = next;
    prefill_chunk_size = opt.prefill_chunk_size;
    use_speculative_context = opt.use_speculative_context && _compiled && _compiled->speculative.enabled();
    state->draft.enabled = use_speculative_context;
    sampler.init(opt.sampling_seed);
    stats_mutex.lock();
    compiled = std::move(_compiled);
    stats_mutex.unlock();
}

// The caller holds stats_mutex while resetting the published counters.
void SessionPrivate::clear_progress()
{
    token_count = 0;
    atomic_token_count.store(0);
    stats = SessionStatistics();
    published = SessionStatistics();
    metrics_base = RuntimeMetricCounters();
    metrics_valid = false;
    mrope_next.reset();
    generation_active.store(0);
    generation_input_tokens.store(0);
    generation_output_tokens.store(0);
    generation_start_us.store(0);
    generation_first_token_us.store(0);
    generation_elapsed_us.store(0);
    error_message[0] = '\0';
}

void SessionPrivate::clear()
{
    delete state;
    state = 0;
    // Drop the last model reference outside the statistics lock.
    std::shared_ptr<const CompiledModel> previous;
    stats_mutex.lock();
    previous.swap(compiled);
    clear_progress();
    stats_mutex.unlock();
    sampler.clear();
    prefill_chunk_size = SessionOptions().prefill_chunk_size;
    use_speculative_context = true;
}

bool SessionPrivate::try_acquire_busy()
{
    int32_t expected = 0;
    return busy.compare_exchange(&expected, 1);
}

int SessionPrivate::acquire(char* error)
{
    // Only the owner may inspect state while clear() or init() can replace it.
    if (!try_acquire_busy())
    {
        copy_session_error(error, NCNN_MOE_SESSION_ERROR_CAPACITY, "session is busy");
        return NCNN_MOE_ERR_BUSY;
    }
    if (!state || !compiled)
    {
        release_busy();
        copy_session_error(error, NCNN_MOE_SESSION_ERROR_CAPACITY, "session is empty");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    return NCNN_MOE_OK;
}

void SessionPrivate::release_busy()
{
    busy.store(0);
}

void SessionPrivate::set_error(const char* message)
{
    copy_session_error(error_message, sizeof(error_message), message);
}

Span<const float> SessionPrivate::logits()
{
    if (acquire() != NCNN_MOE_OK)
        return {};
    const Span<const float> values = state->logits.values();
    release_busy();
    // This view is borrowed until the next session mutation.
    return values.empty() ? Span<const float>() : values;
}

int SessionPrivate::extract_logits(float* out, size_t capacity)
{
    int status = acquire();
    if (status != NCNN_MOE_OK)
        return status;
    const Span<const float> values = state->logits.values();
    if (values.empty())
        status = NCNN_MOE_ERR_INTERNAL;
    else if (capacity < values.size())
        status = NCNN_MOE_ERR_INVALID_ARG;
    else
        std::memcpy(out, values.data(), values.size() * sizeof(float));
    release_busy();
    return status;
}

Result<void> SessionPrivate::check_input(const int32_t* ids, size_t count) const
{
    if (state->execution_failed)
        return Error{ErrorCode::InternalError, execution_failure_error_message};
    if (!ids || !count)
        return Error{ErrorCode::InvalidArgument, "prefill requires at least one token"};
    if (count > UINT32_MAX)
        return Error{ErrorCode::InvalidArgument, "prefill token count exceeds uint32 range"};
    const uint32_t limit = compiled->max_context;
    if (limit && count > limit - std::min<uint64_t>(token_count, limit))
        return Error{ErrorCode::InvalidArgument, "input exceeds the model context length"};
    const uint32_t vocab = compiled->descriptor.vocabulary_size;
    for (size_t i = 0; i < count; ++i)
    {
        if (ids[i] < 0 || static_cast<uint32_t>(ids[i]) >= vocab)
            return Error{ErrorCode::InvalidArgument, "token id is outside the model vocabulary"};
    }
    return {};
}

// Only media prompts and their text continuations have a position distinct
// from the KV offset. Publish the next coordinate after all chunks succeed.
static Result<void> forward_media(SessionPrivate& session, Span<const int32_t> ids,
                                  const MultimodalPrefill* multimodal, LogitsOutput output)
{
    PromptRows prompt;
    Optional<int64_t> next = session.mrope_next;
    const size_t count = ids.size();
    if (multimodal)
    {
        const uint32_t hidden_size = session.compiled->descriptor.hidden_size;
        if (multimodal->embedding_span_count > 0 && !multimodal->embedding_spans)
            return Error{ErrorCode::InvalidArgument, "multimodal embedding spans pointer is null"};
        if (multimodal->mrope_position_count > 0 && !multimodal->mrope_positions)
            return Error{ErrorCode::InvalidArgument, "mRoPE positions pointer is null"};
        const Span<const MultimodalEmbeddingSpan> embeddings(multimodal->embedding_spans, multimodal->embedding_span_count);
        bool has_rows = false;
        for (const MultimodalEmbeddingSpan& span : embeddings)
        {
            if (span.value_count > 0 && !span.values)
                return Error{ErrorCode::InvalidArgument, "multimodal embedding values pointer is null"};
            if (span.value_count % hidden_size != 0)
                return Error{ErrorCode::InvalidArgument, "multimodal embeddings do not match the hidden size"};
            const size_t rows = span.value_count / hidden_size;
            if (rows != 0 && (span.row_begin >= count || rows > count - span.row_begin))
                return Error{ErrorCode::InvalidArgument, "multimodal embedding rows are outside the prompt"};
            has_rows |= rows != 0;
        }
        if (has_rows)
            prompt.embeddings = embeddings;
        if (multimodal->mrope_position_count)
        {
            if (count > SIZE_MAX / 3 || multimodal->mrope_position_count != count * 3)
                return Error{ErrorCode::InvalidArgument, "mRoPE positions do not cover the prompt"};
            prompt.positions = {multimodal->mrope_positions, count * 3};
            const int64_t last = *std::max_element(prompt.positions.begin(), prompt.positions.end());
            if (last == INT64_MAX)
                return Error{ErrorCode::InvalidArgument, "mRoPE position overflows"};
            next = last + 1;
        }
    }
    if (next && prompt.positions.empty())
    {
        if (count > SIZE_MAX / 3 || *next > INT64_MAX - static_cast<int64_t>(count))
            return Error{ErrorCode::InvalidArgument, "mRoPE position overflows"};
        *next += static_cast<int64_t>(count);
    }

    const bool media = next || !prompt.embeddings.empty();
    if (media)
        session.state->draft.enabled = false;
    auto ret = session.prefill_rows(ids, session.token_count, output, media ? &prompt : nullptr);
    if (ret)
        session.mrope_next = next;
    return ret;
}

Result<void> SessionPrivate::prefill_unlocked(const int32_t* input_ids,
                                              size_t count,
                                              const MultimodalPrefill* multimodal,
                                              int compute_logits)
{
    auto valid = check_input(input_ids, count);
    if (!valid)
        return valid.error();

    const Span<const int32_t> ids(input_ids, count);
    const LogitsOutput output = compute_logits ? LogitsOutput::Last : LogitsOutput::None;
    auto ret = multimodal || mrope_next ? forward_media(*this, ids, multimodal, output)
                                        : prefill_rows(ids, token_count, output);
    if (ret)
        commit_execution(count, 0);
    return ret;
}

Result<void> SessionPrivate::prefill_rows(Span<const int32_t> ids, uint64_t position, LogitsOutput output,
                                          const PromptRows* prompt)
{
    state->execution_failed = true;
    const CompiledModel& model = *compiled;
    const size_t count = ids.size();
    state->planned_context = std::max(state->planned_context, position + count);
    const PrefillMode prefill = prompt ? PrefillMode::Unpacked : PrefillMode::LastLogits;
    size_t chunk_size = prefill_chunk_size;
    if (chunk_size == 0 && !model.memory_plan.gpu_devices.empty())
        chunk_size = SessionOptions().prefill_chunk_size;
    if (chunk_size == 0)
        chunk_size = count;

    PromptRows block;
    if (prompt) block.embeddings = prompt->embeddings;
    int64_t coords[3];
    for (size_t offset = 0; offset < count; offset += chunk_size)
    {
        uint64_t slot = 0;
        auto rows = reserve_prefill(model, std::min(chunk_size, count - offset), state->planned_context, prefill, &slot);
        if (!rows)
            return rows.error();
        chunk_size = rows.value();

        // Use the admitted rows for tokens, embedding offsets and all three axes.
        if (prompt)
        {
            block.offset = offset;
            if (!prompt->positions.empty())
                block.positions = {prompt->positions.data() + offset * 3, chunk_size * 3};
            else if (mrope_next)
            {
                int64_t* out = coords;
                if (chunk_size > 1)
                {
                    mrope.resize(chunk_size * 3);
                    out = mrope.data();
                }
                int64_t pos = *mrope_next + static_cast<int64_t>(offset);
                for (size_t i = 0; i < chunk_size; ++i)
                    std::fill_n(out + i * 3, 3, pos++);
                block.positions = {out, chunk_size * 3};
            }
        }
        const LogitsOutput logits = offset + chunk_size == count ? output : LogitsOutput::None;
        auto ret = forward_model(model, {ids.data() + offset, chunk_size}, stats, *state, position + offset,
                                 logits, false, prompt ? &block : nullptr, &slot);
        if (!ret)
            return ret.error();
    }

    return {};
}

Result<void> SessionPrivate::decode_unlocked(int32_t input_id, int compute_logits)
{
    auto ret = check_input(&input_id, 1);
    if (!ret)
        return ret.error();

    const Span<const int32_t> ids(&input_id, 1);
    const LogitsOutput output = compute_logits ? LogitsOutput::All : LogitsOutput::None;
    if (mrope_next)
        ret = forward_media(*this, ids, nullptr, output);
    else
    {
        state->execution_failed = true;
        ret = forward_model(*compiled, ids, stats, *state, token_count, output);
    }
    if (ret)
        commit_execution(0, 1);
    return ret;
}

int SessionPrivate::reset_unlocked()
{
    try
    {
        // Allocate the replacement before releasing the live state.
        SessionState* next = new SessionState;
        if (generation_active.load() == 0)
        {
            next->expert_scratch.expert_workspaces = std::move(state->expert_scratch.expert_workspaces);
            next->attention_scratch = std::move(state->attention_scratch);
            next->attention_scratch.clear_latent_rows();
            next->hidden.swap(state->hidden);
            next->hidden.clear();
            next->logits.swap(state->logits);
            next->logits.clear();
#if NCNN_MOE_WITH_VULKAN
            next->gpu_segment.reuse_output(state->gpu_segment, compiled->descriptor.vocabulary_size);
#endif
        }
        delete state;
        state = next;
        state->draft.enabled = use_speculative_context;
        stats_mutex.lock();
        clear_progress();
        stats_mutex.unlock();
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
    if (!session)
    {
        copy_session_error(error_message, sizeof(error_message), "prefill session is null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (!input_ids && count > 0)
    {
        copy_session_error(error_message, sizeof(error_message), "prefill input_ids cannot be null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    int status = session->d->acquire(error_message);
    if (status != NCNN_MOE_OK)
        return status;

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
    return session && last_has_logits ? session->d->logits().data() : 0;
}

size_t Prefill::logits_size() const
{
    return session && last_has_logits ? session->d->logits().size() : 0;
}

int Prefill::extract_logits(float* out, size_t capacity) const
{
    if (!session || !last_has_logits || !out)
        return NCNN_MOE_ERR_INVALID_ARG;
    return session->d->extract_logits(out, capacity);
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
    if (!session)
    {
        copy_session_error(error_message, sizeof(error_message), "decode session is null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    int status = session->d->acquire(error_message);
    if (status != NCNN_MOE_OK)
        return status;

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
    return session && last_has_logits ? session->d->logits().data() : 0;
}

size_t Decode::logits_size() const
{
    return session && last_has_logits ? session->d->logits().size() : 0;
}

int Decode::extract_logits(float* out, size_t capacity) const
{
    if (!session || !last_has_logits || !out)
        return NCNN_MOE_ERR_INVALID_ARG;
    return session->d->extract_logits(out, capacity);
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
    d->stats_mutex.lock();
    const bool unbound = !d->compiled;
    d->stats_mutex.unlock();
    return unbound;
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
    int status = d->acquire();
    if (status != NCNN_MOE_OK)
        return status;
    status = d->reset_unlocked();
    d->release_busy();
    return status;
}

uint64_t Session::sequence_length() const
{
    return d ? d->atomic_token_count.load() : 0;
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

} // namespace moe
} // namespace ncnn
