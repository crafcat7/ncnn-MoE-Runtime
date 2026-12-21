#include "ncnn/moe/session.h"

#include "executor.h"
#include "expertbackend.h"
#include "kernels/fastmath.h"
#include "kernels/latentattention.h"
#include "kernels/statecache.h"
#include "session_private.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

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

// One call borrows the session's RNG. Callbacks and draft buffers never
// outlive Generator::run().
struct Generation
{
    SessionPrivate& session;
    const GenerationOptions& opt;
    GenerationResult& out;
    TokenStreamFunc on_token;
    void* token_data;
    TokenTextDecodeFunc decode_text;
    void* text_data;

    Result<SampledToken> sample(Span<const float> logits);
    Result<bool> emit(const SampledToken& sampled);
    Result<void> decode();
    Result<void> speculative();
};

Result<SampledToken> Generation::sample(Span<const float> logits)
{
    SampledToken selected;
    const int rc = session.sampler.sample(logits.data(), logits.size(), opt.sampling, &selected);
    if (rc != NCNN_MOE_OK)
        return Error{status_code_to_error_code(rc), session.sampler.last_error()};
    return selected;
}

static Result<int32_t> sample_draft(const float* logits, size_t size, void* userdata)
{
    auto sampled = static_cast<Generation*>(userdata)->sample({logits, size});
    if (!sampled)
        return sampled.error();
    return sampled.value().token_id;
}

Result<bool> Generation::emit(const SampledToken& sampled)
{
    StreamToken token;
    token.index = static_cast<uint32_t>(out.tokens.size());
    token.token_id = sampled.token_id;
    token.probability = sampled.probability;
    token.is_stop_token = std::find(opt.stop_tokens.begin(), opt.stop_tokens.end(), token.token_id) != opt.stop_tokens.end();
    if (token.index == 0)
        session.generation_first_token_us.store(monotonic_time_us());
    session.generation_output_tokens.store(out.tokens.size() + 1);

    if (decode_text)
    {
        const int rc = decode_text(token.token_id, &token.text, text_data);
        if (rc != NCNN_MOE_OK)
            return Error{status_code_to_error_code(rc), "token text decode callback failed"};
    }
    out.stopped_by_callback = on_token && on_token(&token, token_data) == 0;
    out.stopped_by_stop_token = !out.stopped_by_callback && token.is_stop_token;
    out.tokens.push_back(std::move(token));
    return !out.stopped_by_callback && !out.stopped_by_stop_token && out.tokens.size() < opt.max_new_tokens;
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
    const bool speculative = use_speculative_context && !mrope_next && opt.use_speculative;
    const bool previous = state->draft.enabled;
    if (speculative && !previous && token_count)
        return Error{ErrorCode::InvalidArgument, "cannot enable speculative context after non-speculative decoding"};

    state->draft.enabled = speculative;
    auto ret = prefill_unlocked(input_ids, count, multimodal);
    if (!ret)
    {
        state->draft.enabled = previous;
        return ret;
    }

    Generation gen = {*this, opt, *out_result, on_token, on_token_userdata, decode_text, decode_text_userdata};
    out_result->tokens.clear();
    out_result->tokens.reserve(opt.max_new_tokens);
    out_result->stopped_by_stop_token = false;
    out_result->stopped_by_callback = false;

    auto first = gen.sample(state->logits.values());
    if (!first)
        return first.error();
    auto more = gen.emit(first.value());
    if (!more)
        return more.error();
    if (!more.value())
        return {};
    if (!state->draft.enabled)
        return gen.decode();

    ret = gen.speculative();
    // A discarded draft may leave the session usable without a reset.
    if (!ret)
        stats = published;
    return ret;
}

Result<void> Generation::decode()
{
    for (;;)
    {
        auto ret = session.decode_unlocked(out.tokens.back().token_id);
        if (!ret)
            return ret;
        auto token = sample(session.state->logits.values());
        if (!token)
            return token.error();
        auto more = emit(token.value());
        if (!more)
            return more.error();
        if (!more.value())
            return {};
    }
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

static Result<void> verify_draft(SessionPrivate& session,
                                 Span<const int32_t> ids,
                                 bool window_verify,
                                 std::vector<ActivationBuffer>& rows)
{
    const CompiledModel& compiled = *session.compiled;
    SessionState& state = *session.state;
    const bool use_mtp = compiled.speculative.kind == SpeculativeModelKind::Mtp;
    const uint32_t hidden_size = state.draft.hidden.columns();
    if (use_mtp && !window_verify)
    {
        // Forward keeps the final logits in state. Save only the draft rows.
        rows.resize(ids.size() - 1);
        ActivationBuffer& hidden = state.draft.previous;
        hidden.reset(ids.size(), hidden_size, false);
        for (size_t index = 0; index < ids.size(); ++index)
        {
            const Span<const int32_t> input(&ids[index], 1);
            auto executed = forward_model(compiled, input, session.stats, state, session.token_count + index, LogitsOutput::All, true);
            if (!executed)
                return executed.error();
            if (state.draft.hidden.rows() != 1
                || state.draft.hidden.columns() != hidden_size)
            {
                return Error{ErrorCode::InternalError, "sequential MTP verification produced invalid rows"};
            }
            std::copy_n(state.draft.hidden.row(0), hidden_size, hidden.row(index));
            if (index < rows.size())
                rows[index].swap(state.logits);
        }
        state.draft.hidden.swap(hidden);
        state.draft.position = session.token_count;
        return Result<void>();
    }

    auto executed = forward_model(compiled, ids, session.stats, state, session.token_count, LogitsOutput::All, true);
    if (!executed)
        return executed.error();
    if (use_mtp
        && (state.draft.hidden.rows() != ids.size()
            || state.draft.hidden.columns() != hidden_size))
    {
        return Error{ErrorCode::InternalError, "speculative verification did not capture one hidden row per target row"};
    }
    return Result<void>();
}

static Span<const float> target_logits(const SessionState& state,
                                       const std::vector<ActivationBuffer>& rows,
                                       size_t index)
{
    if (rows.empty())
        return Span<const float>(state.logits.row(index), state.logits.columns());
    return index < rows.size() ? rows[index].values() : state.logits.values();
}

Result<void> Generation::speculative()
{
    const CompiledModel& model = *session.compiled;
    SessionState* state = session.state;
    SessionStatistics& stats = session.stats;
    Sampler& sampler = session.sampler;
    const bool use_mtp = model.speculative.kind == SpeculativeModelKind::Mtp;
    bool verify_window_replay_started = false;
    try
    {
        std::vector<SampledToken> target;
        std::vector<SampledToken> draft;
        std::vector<ActivationBuffer> sequential_logits;
        std::vector<SampledToken> output_tokens;
        SpeculativeProposal proposal;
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
        // Preserve the original failure unless rollback itself failed.
        const auto rollback = [state, use_mtp](const Error& error) -> Result<void> {
            auto ret = finish_speculative_cache(*state, use_mtp, state->layers, 0);
            return ret ? error : ret.error();
        };
        size_t rejected = 0;
        while (out.tokens.size() < opt.max_new_tokens)
        {
            output_tokens.clear();
            const int32_t anchor = out.tokens.back().token_id;
            const size_t remaining = opt.max_new_tokens - out.tokens.size();
            // Near the position limit, decode one row without staging a draft window.
            if (remaining == 1 || (model.max_context && session.token_count + model.speculative.block_size > model.max_context))
                break;

            auto draft_transaction = begin_speculative_cache(use_mtp, state->speculative_layers, model.speculative.block_size, false);
            if (!draft_transaction)
                return draft_transaction.error();
            auto proposed = propose_speculative(model, anchor, stats, *state, session.token_count, proposal, sample_draft, this);
            auto discarded_draft_cache = finish_speculative_cache(*state, use_mtp, state->speculative_layers,
                                                                  proposed ? proposal.committed_context_rows : 0);
            if (!discarded_draft_cache)
                return discarded_draft_cache.error();
            if (!proposed)
                return proposed.error();

            size_t draft_count = std::min(proposal.token_ids.size() - 1, remaining - 1);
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
                // Keep the proposal counters when confidence filtering drops every draft.
                session.commit_execution(0, 0);
                break;
            }
            const Span<const int32_t> ids(proposal.token_ids.data(), draft_count + 1);
            auto target_transaction = begin_speculative_cache(use_mtp, state->layers, ids.size(), window_verify);
            if (!target_transaction && window_verify)
            {
                if (target_transaction.error().code != ErrorCode::UnsupportedModel)
                    return target_transaction.error();
                window_verify = false;
                target_transaction = begin_speculative_cache(use_mtp, state->layers, ids.size(), false);
            }
            if (!target_transaction)
                return target_transaction.error();

            auto verified = verify_draft(session, ids, window_verify, sequential_logits);
            if (!verified)
                return rollback(verified.error());

            size_t accepted = 0;
            output_tokens.reserve(draft_count + 1);
            while (accepted < draft_count)
            {
                const Span<const float> target_row = target_logits(*state, sequential_logits, accepted);
                if (opt.sampling.temperature == 0.0f)
                {
                    auto target_token = sample(target_row);
                    if (!target_token)
                        return rollback(target_token.error());
                    if (target_token.value().token_id != ids[accepted + 1])
                        break;
                    output_tokens.push_back(SampledToken(ids[accepted + 1], 1.0f));
                }
                else
                {
                    float target_normalizer = 0.0f;
                    float draft_normalizer = 0.0f;
                    const Span<const float> draft_row = proposal.logits[accepted].values();
                    const int target_rc = sampler.build_distribution(target_row.data(), target_row.size(), opt.sampling,
                                                                     target, &target_normalizer);
                    const int draft_rc = sampler.build_distribution(draft_row.data(), draft_row.size(), opt.sampling,
                                                                    draft, &draft_normalizer);
                    if (target_rc != NCNN_MOE_OK || draft_rc != NCNN_MOE_OK)
                        return rollback(Error{ErrorCode::InvalidArgument, sampler.last_error()});
                    for (auto& item : target)
                        item.probability /= target_normalizer;
                    for (auto& item : draft)
                        item.probability /= draft_normalizer;
                    const int32_t token_id = ids[accepted + 1];
                    const float target_probability = Sampler::candidate_probability(target.data(), target.size(), token_id);
                    const float draft_probability = Sampler::candidate_probability(draft.data(), draft.size(), token_id);
                    if (draft_probability <= 0.0f)
                        return rollback(Error{ErrorCode::InternalError, "sampled draft token has zero probability"});
                    const float acceptance_probability = std::min(1.0f, target_probability / draft_probability);
                    if (sampler.next_unit_float() >= acceptance_probability)
                        break;
                    output_tokens.push_back(SampledToken(token_id, target_probability));
                }
                ++accepted;
            }
            if (accepted == 0 && !use_mtp)
            {
                Result<void> rolled_back = finish_speculative_cache(*state, use_mtp, state->layers, 0);
                if (!rolled_back)
                    return rolled_back.error();
                session.commit_execution(0, 0);
                break;
            }
            rejected = accepted == 0 ? rejected + 1 : 0;
            Result<SampledToken> next = SampledToken();
            if (accepted < draft_count && opt.sampling.temperature > 0.0f)
            {
                const int rc = sampler.sample_residual(target.data(), target.size(), draft.data(), draft.size(),
                                                       model.descriptor.vocabulary_size, &next.value());
                if (rc != NCNN_MOE_OK)
                    next = Error{status_code_to_error_code(rc), sampler.last_error()};
            }
            else
                next = sample(target_logits(*state, sequential_logits, accepted));

            // Release mapped outputs while retaining owned row capacity for the next draft.
            for (ActivationBuffer& row : sequential_logits)
                row.clear();
            if (!next)
                return rollback(next.error());

            output_tokens.push_back(next.value());
            // The sampled token guarantees at least one emitted row on success.
            size_t emitted = 0;
            bool more = true;
            for (const SampledToken& token : output_tokens)
            {
                auto step_cb = emit(token);
                if (!step_cb)
                    return rollback(step_cb.error());
                ++emitted;
                more = step_cb.value();
                if (!more)
                    break;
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
                    record_vulkan_delta(stats, replay_before, get_vulkan_statistics(model.vulkan_runtime));
                state->execution_failed = previous_execution_failure;
            }
            else
            {
                state->execution_failed = true;
                Result<void> committed = finish_speculative_cache(*state, use_mtp, state->layers, emitted);
                if (!committed)
                    return committed.error();
            }

            state->draft.hidden.reset(emitted, state->draft.hidden.columns(), false);
            // The anchor and the accepted draft tokens are already the input
            // prefix. The final sampled token starts the next proposal.
            auto speculative_context = update_speculative_context(model, stats, *state, {ids.data(), emitted});
            if (!speculative_context)
                return speculative_context.error();
            stats.speculative_accepted_tokens += emitted - 1;
            session.commit_execution(0, emitted);
            if (!more)
                return {};
            if (rejected >= 2)
                break;
        }
    }
    catch (...)
    {
        stats = session.published;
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
    // Release draft rows before continuing one token at a time.
    return decode();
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
    if (!session || !out_result)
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
    SessionPrivate& ctx = *session->d;
    int status = ctx.acquire(error_message);
    if (status != NCNN_MOE_OK)
        return status;

    if (ctx.state->execution_failed)
    {
        ctx.release_busy();
        copy_session_error(error_message, sizeof(error_message), execution_failure_error_message);
        return NCNN_MOE_ERR_INTERNAL;
    }

    const CompiledModel& compiled = *ctx.compiled;
    expert_backend_enter_foreground(compiled.expert_backend);

    try
    {
        ctx.begin_generation(count);
        auto ret = ctx.generate_unlocked(input_ids, count, opt, out_result, on_token, on_token_userdata,
                                         decode_text, decode_text_userdata, multimodal);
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
        copy_session_error(error_message, sizeof(error_message), error.what());
        status = NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        copy_session_error(error_message, sizeof(error_message), "generation failed");
        status = NCNN_MOE_ERR_INTERNAL;
    }
    ctx.finish_generation();
    expert_backend_leave_foreground(compiled.expert_backend);
    ctx.release_busy();
    return status;
}

const char* Generator::last_error() const
{
    return error_message;
}

Generator Session::create_generator()
{
    Generator role;
    role.init(this);
    return role;
}

} // namespace moe
} // namespace ncnn
