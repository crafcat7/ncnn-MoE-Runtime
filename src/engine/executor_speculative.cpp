#include "executor.h"

#include "sessionstate.h"
#include "expertbackend.h"
#include "expert.h"
#include "graph/router.h"
#include "graph/compiledmodel.h"
#include "kernels/attention.h"
#include "kernels/gatedresidual.h"
#include "kernels/hyperconnection.h"
#include "kernels/latentattention.h"
#include "kernels/ops.h"
#include "kernels/vector.h"
#include "storage/expertcache.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/net/residual_layer.h"
#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/session.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

namespace ncnn {
namespace moe {

static uint32_t mtp_columns(const CompiledModel& model) noexcept
{
    if (model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
        return model.descriptor.hidden_size * model.descriptor.hyper_connection_multiplier;
    return model.descriptor.hidden_size;
}

void SessionState::prepare_draft(const CompiledModel& model, size_t rows, uint64_t position, uint64_t context)
{
    const bool mtp = model.speculative.kind == SpeculativeModelKind::Mtp;
    const uint32_t width = mtp ? mtp_columns(model) : model.descriptor.hidden_size * model.descriptor.speculative_layer_count;
    // MTP overwrites all rows. DSpark accumulates per-layer features.
    draft.hidden.reset(rows, width, !mtp);
    draft.position = position;
    speculative_layers.resize(model.speculative.net.layer_plans.size());
    if (context)
        for (LayerCache& cache : speculative_layers)
            cache.reserved_tokens = std::max(cache.reserved_tokens, context);
}

void capture_draft(const CompiledModel& model, Span<const DecodeBatchEntry> entries,
                   const ActivationBuffer& src, uint32_t target)
{
    const uint32_t width = model.descriptor.hidden_size;
    const uint32_t streams = model.descriptor.hyper_connection_multiplier;
    const float scale = 1.0f / static_cast<float>(streams);
    for (size_t i = 0; i < entries.size(); ++i)
    {
        auto& draft = entries[i].state->draft;
        if (!draft.enabled) continue;
        for (size_t row = 0; row < draft.hidden.rows(); ++row)
        {
            const float* in = src.row(i + row);
            float* out = draft.hidden.row(row) + static_cast<size_t>(target) * width;
            for (uint32_t copy = 0; copy < streams; ++copy, in += width)
                for (uint32_t col = 0; col < width; ++col)
                    out[col] += in[col];
            for (uint32_t col = 0; col < width; ++col)
                out[col] *= scale;
        }
    }
}

// Normalize the hc-wide residual across all streams and split per-stream rows.
static void mtp_residual_norm(const ActivationBuffer& residual,
                              const TensorData& weight,
                              uint32_t hidden_size,
                              uint32_t stream_count,
                              float epsilon,
                              float weight_offset,
                              ActivationBuffer& normalized,
                              ActivationBuffer& stream_rows)
{
    forward_rms_norm(residual, weight, epsilon, normalized, weight_offset);
    stream_rows.reset(residual.rows() * stream_count, hidden_size, false);
    for (size_t row = 0; row < residual.rows(); ++row)
    {
        for (uint32_t stream = 0; stream < stream_count; ++stream)
        {
            std::copy_n(normalized.row(row) + static_cast<size_t>(stream) * hidden_size,
                        hidden_size,
                        stream_rows.row(row * stream_count + stream));
        }
    }
}

static Result<void> forward_speculative_layer(const CompiledModel& model, size_t index, uint64_t position_offset,
                                              ActivationBuffer& hidden, SessionStatistics& statistics, SessionState& state)
{
    const CompiledLayerPlan& layer = model.speculative.net.layer_plans[index];
    LayerCache& cache = state.speculative_layers[index];
    LayerState& layer_state = state.execution_state;
    auto& scratch = state.expert_scratch;
    auto& attention_scratch = state.attention_scratch;
    const bool gated_residual = model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual;
    const uint32_t multiplier = model.descriptor.hyper_connection_multiplier;
    auto* hyper = gated_residual || multiplier > 1 ? &state.hc() : nullptr;
    const ActivationBuffer* attention_input = &hidden;
    if (gated_residual)
    {
        auto mixed = gr_pre(hidden,
                            model.weights,
                            model.operators,
                            layer.attention_gated_residual,
                            model.descriptor,
                            hyper->transient_mix,
                            *hyper,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        attention_input = &hyper->transient_mix.reduced;
    }
    else if (multiplier > 1)
    {
        auto mixed = hc_pre(hidden,
                            model.weights.at(layer.hyper_connection.attention_function),
                            model.weights.at(layer.hyper_connection.attention_scale),
                            model.weights.at(layer.hyper_connection.attention_base),
                            multiplier,
                            model.descriptor.hyper_connection_iterations,
                            model.descriptor.norm_epsilon,
                            model.descriptor.hyper_connection_epsilon,
                            hyper->transient_mix,
                            *hyper,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        attention_input = &hyper->transient_mix.reduced;
    }
    if (model.speculative.kind == SpeculativeModelKind::Mtp)
    {
        auto attention = forward_attention(model.weights,
                                           model.operators,
                                           layer.attention,
                                           layer.attention_backend,
                                           position_offset,
                                           cache,
                                           attention_scratch,
                                           *attention_input,
                                           attention_scratch.output,
                                           model.opt.optimization_flags);
        if (!attention)
            return attention.error();
        if (gated_residual)
        {
            auto connected = gr_post(attention_scratch.output, hidden, hyper->transient_mix, multiplier, hidden);
            if (!connected)
                return connected.error();
        }
        else
        {
            hidden.swap(attention_scratch.output);
        }
    }
    else
    {
        auto attention = forward_dspark_attention(model.weights,
                                                  model.operators,
                                                  layer.attention,
                                                  layer.attention_backend,
                                                  position_offset,
                                                  cache,
                                                  attention_scratch,
                                                  *attention_input,
                                                  attention_scratch.output,
                                                  model.opt.optimization_flags);
        if (!attention)
            return attention.error();
        if (multiplier > 1)
        {
            auto connected = hc_post(attention_scratch.output,
                                     hidden,
                                     hyper->transient_mix,
                                     multiplier,
                                     state.staged_output);
            if (!connected)
                return connected.error();
            hidden.swap(state.staged_output);
        }
        else
        {
            add_batch_inplace(hidden, attention_scratch.output);
        }
    }

    const MoeBlockPlan& moe = layer.moe;
    auto routed = router_fwd(model, layer, hidden, state);
    if (!routed)
        return routed;
    ExpertDispatchOptions dispatch_options;
    init_route_options(model, moe, dispatch_options);
    auto dispatched = forward_router(layer_state.router_logits.values(),
                                     static_cast<uint32_t>(layer_state.router_logits.rows()),
                                     dispatch_options,
                                     layer_state.dispatch_plan);
    if (!dispatched)
        return dispatched.error();
    prepare_experts(moe, layer_state, &statistics);

    auto ret = forward_moe(model, moe, layer_state, &statistics, scratch, layer.layer_id,
                           layer.expert_backend, model.opt.hybrid_mode == HybridMode::HybridExperts,
                           moe.has_shared_expert ? &layer : nullptr);
    if (!ret)
        return ret;
    ret = combine_experts(model, moe, layer_state, scratch, hidden.rows());
    if (!ret)
        return ret;
    ActivationBuffer& moe_output = layer_state.normalized;
    if (gated_residual)
    {
        auto connected = gr_post(moe_output,
                                 hidden,
                                 hyper->transient_mix,
                                 multiplier,
                                 hidden);
        if (!connected)
            return connected.error();
    }
    else if (multiplier > 1)
    {
        auto connected = hc_post(moe_output,
                                 hidden,
                                 hyper->transient_mix,
                                 multiplier,
                                 state.staged_output);
        if (!connected)
            return connected.error();
        hidden.swap(state.staged_output);
    }
    else
    {
        add_batch_inplace(hidden, moe_output);
    }
    return {};
}

static void forward_mtp_input(const CompiledModel& model,
                              Span<const int32_t> input_ids,
                              const ActivationBuffer& target_hidden,
                              AttentionScratch& scratch,
                              ActivationBuffer& output)
{
    const uint32_t expected_columns = mtp_columns(model);
    ActivationBuffer& emb = scratch.normalized;
    forward_embedding(model.weights.at(model.token_embedding),
                      input_ids,
                      emb);
    forward_rms_norm(emb,
                     model.weights.at(model.speculative.mtp_embedding_norm_weight),
                     model.descriptor.norm_epsilon,
                     emb,
                     model.descriptor.norm_weight_offset);
    if (model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
    {
        const uint32_t hidden_size = model.descriptor.hidden_size;
        const uint32_t multiplier = model.descriptor.hyper_connection_multiplier;
        if (model.speculative.mtp_fused_input_projection_weight != invalid_tensor_handle)
        {
            forward_rms_norm(target_hidden,
                             model.weights.at(model.speculative.mtp_hidden_norm_weight),
                             model.descriptor.norm_epsilon,
                             scratch.gate,
                             model.descriptor.norm_weight_offset);
            ActivationBuffer& packed = scratch.fused_qkv;
            packed.reset(target_hidden.rows() * multiplier, hidden_size * 2, false);
            for (size_t row = 0; row < target_hidden.rows(); ++row)
            {
                const float* h_norm = scratch.gate.row(row);
                for (uint32_t stream = 0; stream < multiplier; ++stream)
                {
                    float* destination = packed.row(row * multiplier + stream);
                    std::copy_n(emb.row(row), hidden_size, destination);
                    std::copy_n(h_norm + static_cast<size_t>(stream) * hidden_size, hidden_size,
                                destination + hidden_size);
                }
            }
            ActivationBuffer& projected = scratch.projected;
            forward_linear(model.weights.at(model.speculative.mtp_fused_input_projection_weight),
                           packed,
                           projected,
                           model.opt.optimization_flags,
                           model.operators.find_weight(model.speculative.mtp_fused_input_projection_weight));
            output.reset(target_hidden.rows(), expected_columns, false);
            for (size_t row = 0; row < target_hidden.rows(); ++row)
            {
                for (uint32_t stream = 0; stream < multiplier; ++stream)
                {
                    std::copy_n(projected.row(row * multiplier + stream),
                                hidden_size,
                                output.row(row) + static_cast<size_t>(stream) * hidden_size);
                }
            }
            return;
        }
        ActivationBuffer& h_norm_rows = scratch.query;
        mtp_residual_norm(target_hidden,
                          model.weights.at(model.speculative.mtp_hidden_norm_weight),
                          hidden_size,
                          multiplier,
                          model.descriptor.norm_epsilon,
                          model.descriptor.norm_weight_offset,
                          scratch.gate,
                          h_norm_rows);
        ActivationBuffer& e_proj = scratch.projected;
        forward_linear(model.weights.at(model.speculative.mtp_fc_embedding_weight),
                       emb,
                       e_proj,
                       model.opt.optimization_flags,
                       model.operators.find_weight(model.speculative.mtp_fc_embedding_weight));
        ActivationBuffer& h_proj = scratch.gate;
        forward_linear(model.weights.at(model.speculative.mtp_fc_hidden_weight),
                       h_norm_rows,
                       h_proj,
                       model.opt.optimization_flags,
                       model.operators.find_weight(model.speculative.mtp_fc_hidden_weight));
        output.reset(target_hidden.rows(), expected_columns, false);
        for (size_t row = 0; row < target_hidden.rows(); ++row)
        {
            const float* e_row = e_proj.row(row);
            float* dst = output.row(row);
            for (uint32_t stream = 0; stream < multiplier; ++stream)
            {
                const float* h_row = h_proj.row(row * multiplier + stream);
                float* dst_stream = dst + static_cast<size_t>(stream) * hidden_size;
                for (uint32_t col = 0; col < hidden_size; ++col)
                    dst_stream[col] = e_row[col] + h_row[col];
            }
        }
        return;
    }

    ActivationBuffer& norm = scratch.query;
    forward_rms_norm(target_hidden,
                     model.weights.at(model.speculative.mtp_hidden_norm_weight),
                     model.descriptor.norm_epsilon,
                     norm,
                     model.descriptor.norm_weight_offset);
    ActivationBuffer& packed = scratch.fused_qkv;
    packed.reset(target_hidden.rows(),
                 model.descriptor.hidden_size * 2,
                 false);
    for (size_t row = 0; row < target_hidden.rows(); ++row)
    {
        std::copy_n(emb.row(row),
                    model.descriptor.hidden_size,
                    packed.row(row));
        std::copy_n(norm.row(row),
                    model.descriptor.hidden_size,
                    packed.row(row) + model.descriptor.hidden_size);
    }
    forward_linear(model.weights.at(model.speculative.mtp_input_projection_weight),
                   packed,
                   output,
                   model.opt.optimization_flags,
                   model.operators.find_weight(model.speculative.mtp_input_projection_weight));
    return;
}

static Result<void> forward_mtp(const CompiledModel& model,
                                Span<const int32_t> input_ids, const ActivationBuffer& target_hidden,
                                uint64_t position_offset, SessionStatistics& statistics,
                                SessionState& state, ActivationBuffer& output)
{
    forward_mtp_input(model, input_ids, target_hidden, state.attention_scratch, output);
    auto executed = forward_speculative_layer(model, 0, position_offset, output, statistics, state);
    state.execution_state.reset();
    if (!executed)
        return executed.error();
    if (model.speculative.final_norm_weight != invalid_tensor_handle)
    {
        forward_rms_norm(output,
                         model.weights.at(model.speculative.final_norm_weight),
                         model.descriptor.norm_epsilon,
                         output,
                         model.descriptor.norm_weight_offset);
    }
    return {};
}

static Result<void> append_mtp_context(const CompiledModel& model,
                                       Span<const int32_t> input_ids,
                                       const ActivationBuffer& target_hidden,
                                       uint64_t position_offset,
                                       SessionState& state)
{
    const auto& layers = model.speculative.net.layer_plans;
    if (layers.empty())
        return Error{ErrorCode::InternalError, "missing speculative layer plan"};
    ActivationBuffer& prepared = state.draft.input;
    forward_mtp_input(model, input_ids, target_hidden, state.attention_scratch, prepared);
    const CompiledLayerPlan& layer = layers.front();
    if (model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
    {
        if (model.gated_residual_chain)
        {
            const auto& fused = model.operators.at_weight(layer.attention.output_weight).gated_residual_layer;
            state.gated_residual_layer.reset();
            ExpertDispatchOptions dummy_options;
            ExpertDispatchPlan dummy_routes;
            std::string device_error;
            bool ok = false;
            try
            {
                ok = fused->forward(prepared,
                                    input_ids,
                                    position_offset,
                                    state.speculative_layers.front(),
                                    dummy_options,
                                    dummy_routes,
                                    state.gated_residual_layer,
                                    device_error,
                                    {},
                                    nullptr,
                                    true);
            }
            catch (...)
            {
                state.gated_residual_layer.reset();
                throw;
            }
            state.gated_residual_layer.reset();
            if (!ok)
            {
                return Error{ErrorCode::InternalError, "speculative gated residual Vulkan context append failed: " + device_error};
            }
            return {};
        }
        auto& hyper = state.hc();
        auto mixed = gr_pre(prepared,
                            model.weights,
                            model.operators,
                            layer.attention_gated_residual,
                            model.descriptor,
                            hyper.transient_mix,
                            hyper,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        return append_attention_context(model.weights,
                                        model.operators,
                                        layer.attention,
                                        layer.attention_backend,
                                        position_offset,
                                        state.speculative_layers.front(),
                                        state.attention_scratch,
                                        hyper.transient_mix.reduced,
                                        model.opt.optimization_flags);
    }
    auto appended = append_attention_context(model.weights,
                                             model.operators,
                                             layer.attention,
                                             layer.attention_backend,
                                             position_offset,
                                             state.speculative_layers.front(),
                                             state.attention_scratch,
                                             prepared,
                                             model.opt.optimization_flags);
    return appended;
}

static Result<void> update_mtp_context(const CompiledModel& model, SessionState& state, Span<const int32_t> ids)
{
    DraftState& draft = state.draft;
    const uint32_t width = mtp_columns(model);
    const size_t rows = draft.hidden.rows();
    if (!rows || rows != ids.size() || draft.hidden.columns() != width)
        return Error{ErrorCode::InternalError, "invalid MTP target rows"};

    // Pair each hidden row with the following token. At a chunk boundary the
    // first token belongs to the last pending row of the previous chunk.
    if (draft.pending.rows())
    {
        if (draft.pending.columns() != width || draft.pending_position + 1 != draft.position)
            return Error{ErrorCode::InternalError, "Qwen MTP pending target row is out of sequence"};
        if (rows > 1)
        {
            draft.pending.reset(rows, width, false);
            std::copy_n(draft.hidden.row(0), (rows - 1) * width, draft.pending.row(1));
        }
        auto ret = append_mtp_context(model, ids, draft.pending, draft.pending_position, state);
        if (!ret)
            return ret;
    }
    else if (rows > 1)
    {
        const auto prefix = draft.hidden.row_view(0, rows - 1);
        auto ret = append_mtp_context(model, {ids.data() + 1, rows - 1}, prefix, draft.position, state);
        if (!ret)
            return ret;
    }
    draft.pending.reset(1, width, false);
    std::copy_n(draft.hidden.row(rows - 1), width, draft.pending.row(0));
    draft.pending_position = draft.position + rows - 1;
    return {};
}

Result<void> replay_speculative_verify_rows(const CompiledModel& model,
                                            SessionState& state,
                                            size_t rows)
{
    if (rows == 0)
        return {};
    for (const CompiledLayerPlan& layer : model.net.layer_plans)
    {
        if (layer.attention.kind != AttentionKind::GatedDeltaNet)
            continue;
        if (layer.layer_id >= state.layers.size())
        {
            return Error{
                ErrorCode::InternalError,
                "verification replay layer cache is out of range"};
        }
        const CompiledOperator& operation = model.operators.at(layer.attention.gated_delta_vulkan_operator);
        if (!operation.gated_delta
            || !operation.gated_delta->replay_window(state.layers[layer.layer_id], rows))
        {
            return Error{
                ErrorCode::InternalError,
                "failed to replay the accepted verification rows through Vulkan Gated DeltaNet"};
        }
    }
    return {};
}

Result<void> update_speculative_context(const CompiledModel& model, SessionStatistics& statistics, SessionState& state,
                                        Span<const int32_t> ids)
{
    VulkanStatistics vulkan_before;
    if (model.vulkan_runtime)
        vulkan_before = get_vulkan_statistics(model.vulkan_runtime);
    if (model.speculative.kind == SpeculativeModelKind::Mtp)
    {
        auto updated = update_mtp_context(model, state, ids);
        if (!updated)
            return updated.error();
        if (model.vulkan_runtime)
            record_vulkan_delta(statistics, vulkan_before, get_vulkan_statistics(model.vulkan_runtime));
        return {};
    }
    const uint32_t expected_columns = model.descriptor.hidden_size
                                      * model.descriptor.speculative_layer_count;
    if (state.draft.hidden.rows() == 0
        || state.draft.hidden.columns() != expected_columns)
    {
        return Error{
            ErrorCode::InternalError,
            "target execution did not capture DSpark context features"};
    }
    AttentionScratch& attention_scratch = state.attention_scratch;
    ActivationBuffer& projected = attention_scratch.normalized;
    forward_linear(model.weights.at(model.speculative.main_projection_weight),
                   state.draft.hidden,
                   projected,
                   model.opt.optimization_flags,
                   model.operators.find_weight(model.speculative.main_projection_weight),
                   ExecutionBackend::Cpu,
                   &attention_scratch.quantized_input);
    forward_rms_norm(projected,
                     model.weights.at(model.speculative.main_norm_weight),
                     model.descriptor.norm_epsilon,
                     projected,
                     model.descriptor.norm_weight_offset);
    const auto& layers = model.speculative.net.layer_plans;
    if (layers.empty())
        return Error{ErrorCode::InternalError, "missing speculative layer plan"};
    for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index)
    {
        const CompiledLayerPlan& layer = layers[layer_index];
        auto appended = append_dspark_attention_context(model.weights,
                                                        model.operators,
                                                        layer.attention,
                                                        layer.attention_backend,
                                                        state.draft.position,
                                                        state.speculative_layers[layer_index],
                                                        attention_scratch,
                                                        projected,
                                                        model.opt.optimization_flags);
        if (!appended)
            return appended.error();
    }
    if (model.vulkan_runtime)
        record_vulkan_delta(statistics, vulkan_before, get_vulkan_statistics(model.vulkan_runtime));
    return {};
}

static Result<void> propose_mtp(const CompiledModel& model,
                                int32_t input_id,
                                SessionStatistics& statistics,
                                SessionState& state,
                                uint64_t position_offset,
                                SpeculativeProposal& proposal,
                                SpeculativeSamplerFunc sampler,
                                void* sampler_userdata)
{
    if (!sampler)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "Qwen MTP proposal requires a token sampler"};
    }
    const uint32_t expected_columns = mtp_columns(model);
    if (input_id < 0
        || static_cast<uint32_t>(input_id)
               >= model.descriptor.vocabulary_size
        || state.speculative_layers.size() != 1
        || state.draft.pending.rows() != 1
        || state.draft.pending.columns() != expected_columns
        || position_offset == 0
        || state.draft.pending_position + 1
               != position_offset)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "invalid Qwen MTP proposal state"};
    }

    VulkanStatistics vulkan_before;
    if (model.vulkan_runtime)
        vulkan_before = get_vulkan_statistics(model.vulkan_runtime);
    const auto& layers = model.speculative.net.layer_plans;
    if (layers.empty())
        return Error{ErrorCode::InternalError, "missing speculative layer plan"};
    proposal.logits.resize(model.speculative.block_size);
    proposal.committed_context_rows = 1;
    const CompiledOperator* lm_head_operator = model.operators.find_weight(model.lm_head_weight);
    const ExecutionBackend lm_head_backend = model.net.head_backend;
    const bool gpu_chain = model.gated_residual_chain
                           && model.speculative.gated_residual_device_head != nullptr;
    int32_t previous_token = input_id;
    const ActivationBuffer* input_hidden = &state.draft.pending;
    ActivationBuffer* output_hidden = &state.draft.input;
    ActivationBuffer* spare_hidden = &state.draft.previous;
    for (uint32_t row = 0;
         row < model.speculative.block_size;
         ++row)
    {
        const Span<const int32_t> token(&previous_token,
                                        1);
        if (gpu_chain)
        {
            const CompiledLayerPlan& layer = layers.front();
            forward_mtp_input(model, token, *input_hidden, state.attention_scratch, *output_hidden);
            const auto& fused = model.operators.at_weight(layer.attention.output_weight).gated_residual_layer;
            state.gated_residual_layer.reset();
            LayerState& layer_state = state.execution_state;
            ExpertDispatchOptions options;
            init_route_options(model, layer.moe, options);
            const bool hybrid_experts = model.opt.hybrid_mode == HybridMode::HybridExperts;
            std::string device_error;
            try
            {
                if (!fused->forward(*output_hidden, token, state.draft.pending_position + row,
                                    state.speculative_layers.front(), options, layer_state.dispatch_plan,
                                    state.gated_residual_layer, device_error, {}, hybrid_experts ? &layer_state.normalized : nullptr))
                {
                    layer_state.reset();
                    state.gated_residual_layer.reset();
                    return Error{ErrorCode::InternalError, "speculative gated residual Vulkan forward failed: " + device_error};
                }
                if (!hybrid_experts)
                    layer_state.normalized.clear();
                layer_state.normalized_device = state.gated_residual_layer.device_input();
                layer_state.shared_expert_device_output = state.gated_residual_layer.device_shared();
                layer_state.require_device_execution = !hybrid_experts;
                prepare_experts(layer.moe, layer_state, &statistics);
                auto executed = forward_moe(model, layer.moe, layer_state, &statistics,
                                            state.expert_scratch, layer.layer_id, layer.expert_backend, hybrid_experts);
                const bool combined = executed && defer_gated_experts(state, layer.moe, token.size(), model.descriptor.hidden_size);
                layer_state.reset();
                if (!combined)
                {
                    state.gated_residual_layer.reset();
                    if (!executed) return executed.error();
                    return Error{ErrorCode::InternalError, "speculative gated residual Vulkan Expert combine failed"};
                }
                ActivationBuffer* next_hidden = row + 1 < model.speculative.block_size ? output_hidden : nullptr;
                if (!GatedResidualLayer_vulkan::finish(model,
                                                       true,
                                                       false,
                                                       proposal.logits[row],
                                                       state.gated_residual_layer,
                                                       next_hidden,
                                                       model.speculative.gated_residual_device_head.get()))
                {
                    state.gated_residual_layer.reset();
                    return Error{ErrorCode::InternalError, "speculative gated residual Vulkan LM head execution failed"};
                }
            }
            catch (...)
            {
                layer_state.reset();
                state.gated_residual_layer.reset();
                throw;
            }
            state.gated_residual_layer.reset();
            const Span<const float> row_logits_span = proposal.logits[row].values();
            Result<int32_t> sampled = sampler(row_logits_span.data(), row_logits_span.size(), sampler_userdata);
            if (!sampled)
                return sampled.error();
            previous_token = sampled.value();
            proposal.token_ids.push_back(previous_token);
            input_hidden = output_hidden;
            std::swap(output_hidden, spare_hidden);
            continue;
        }
        auto mtp_status = forward_mtp(model,
                                      token, *input_hidden,
                                      state.draft.pending_position + row, statistics, state, *output_hidden);
        if (!mtp_status)
            return mtp_status.error();
        const ActivationBuffer* lm_input = output_hidden;
        if (model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
        {
            auto reduced = gr_head(*output_hidden,
                                   model.weights,
                                   model.operators,
                                   model.speculative.gated_residual_head,
                                   model.descriptor,
                                   state.staged_output,
                                   state.hc(),
                                   model.opt.optimization_flags);
            if (!reduced)
                return reduced.error();
            lm_input = &state.staged_output;
        }
        forward_linear(model.weights.at(model.lm_head_weight),
                       *lm_input,
                       proposal.logits[row],
                       model.opt.optimization_flags,
                       lm_head_operator,
                       lm_head_backend);
        const Span<const float> row_logits_span = proposal.logits[row].values();
        Result<int32_t> sampled = sampler(row_logits_span.data(), row_logits_span.size(), sampler_userdata);
        if (!sampled)
            return sampled.error();
        previous_token = sampled.value();
        proposal.token_ids.push_back(previous_token);
        input_hidden = output_hidden;
        std::swap(output_hidden, spare_hidden);
    }
    state.draft.pending.clear();

    if (model.vulkan_runtime)
        record_vulkan_delta(statistics, vulkan_before, get_vulkan_statistics(model.vulkan_runtime));
    ++statistics.speculative_proposals;
    statistics.speculative_draft_tokens += proposal.token_ids.size() - 1;
    return {};
}

Result<void> propose_speculative(const CompiledModel& model,
                                 int32_t input_id,
                                 SessionStatistics& statistics,
                                 SessionState& state,
                                 uint64_t position_offset,
                                 SpeculativeProposal& proposal,
                                 SpeculativeSamplerFunc sampler,
                                 void* sampler_userdata)
{
    proposal.token_ids.clear();
    proposal.token_ids.reserve(static_cast<size_t>(model.speculative.block_size) + 1);
    proposal.token_ids.push_back(input_id);
    proposal.confidence_logits.clear();
    proposal.committed_context_rows = 0;
    if (!model.speculative.enabled())
    {
        return Error{
            ErrorCode::UnsupportedModel,
            "the model does not provide a speculative execution plan"};
    }
    if (model.speculative.kind == SpeculativeModelKind::Mtp)
    {
        return propose_mtp(model,
                           input_id,
                           statistics,
                           state,
                           position_offset,
                           proposal,
                           sampler,
                           sampler_userdata);
    }
    if (!sampler)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "DSpark proposal requires a token sampler"};
    }
    const auto& layers = model.speculative.net.layer_plans;
    if (layers.empty())
        return Error{ErrorCode::InternalError, "missing speculative layer plan"};
    if (input_id < 0
        || static_cast<uint32_t>(input_id)
               >= model.descriptor.vocabulary_size
        || state.speculative_layers.size()
               != layers.size())
    {
        return Error{
            ErrorCode::InvalidArgument,
            "invalid DSpark proposal state"};
    }
    for (const LayerCache& cache : state.speculative_layers)
    {
        if (cache.latent_token_count != position_offset)
        {
            return Error{
                ErrorCode::InternalError,
                "DSpark context cache is out of sync with the target model"};
        }
    }

    VulkanStatistics vulkan_before;
    if (model.vulkan_runtime)
        vulkan_before = get_vulkan_statistics(model.vulkan_runtime);

    proposal.token_ids.resize(model.speculative.block_size, static_cast<int32_t>(model.speculative.noise_token_id));
    ActivationBuffer& hidden = state.draft.input;
    forward_embedding(model.weights.at(model.token_embedding), proposal.token_ids, hidden);
    hyper_connection_expand(hidden, model.descriptor.hyper_connection_multiplier, state.staged_output);
    for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index)
    {
        auto executed = forward_speculative_layer(model, layer_index, position_offset, hidden, statistics, state);
        state.execution_state.reset();
        if (!executed)
            return executed.error();
    }

    auto headed = hc_head(hidden,
                          model.weights.at(model.speculative.hyper_head_function),
                          model.weights.at(model.speculative.hyper_head_scale),
                          model.weights.at(model.speculative.hyper_head_base),
                          model.descriptor.hyper_connection_multiplier,
                          model.descriptor.norm_epsilon,
                          model.descriptor.hyper_connection_epsilon,
                          state.staged_output,
                          state.hc(),
                          model.opt.optimization_flags);
    if (!headed)
        return headed.error();
    forward_rms_norm(state.staged_output,
                     model.weights.at(model.speculative.final_norm_weight),
                     model.descriptor.norm_epsilon,
                     hidden,
                     model.descriptor.norm_weight_offset);
    forward_linear(model.weights.at(model.lm_head_weight),
                   hidden,
                   state.staged_merged,
                   model.opt.optimization_flags,
                   model.operators.find_weight(model.lm_head_weight),
                   model.net.head_backend);
    const ActivationBuffer& head_hidden = state.staged_output;
    const ActivationBuffer& base_logits = state.staged_merged;

    proposal.token_ids.resize(1);
    proposal.logits.resize(model.speculative.block_size);
    proposal.confidence_logits.reserve(model.speculative.block_size);
    int32_t previous_token = input_id;
    const TensorData& confidence = model.weights.at(model.speculative.confidence_weight);
    // The head and base logits stay live while the confidence projection
    // reuses the completed hyper connection buffers.
    auto& hyper = state.hc();
    ActivationBuffer& confidence_input = hyper.auxiliary;
    ActivationBuffer& confidence_output = hyper.normalized;
    ActivationBuffer& quantized_input = hyper.projection;
    const CompiledOperator* confidence_operator = model.operators.find_weight(model.speculative.confidence_weight);
    const TensorData& markov_embedding_weight = model.weights.at(model.speculative.markov_embedding_weight);
    const TensorData& markov_head_weight = model.weights.at(model.speculative.markov_head_weight);
    const CompiledOperator* markov_head_operator = model.operators.find_weight(model.speculative.markov_head_weight);
    ActivationBuffer& markov_embedding = state.draft.previous;
    for (uint32_t row = 0; row < model.speculative.block_size; ++row)
    {
        const Span<const int32_t> previous(&previous_token, 1);
        forward_embedding(markov_embedding_weight, previous, markov_embedding);
        forward_linear(markov_head_weight,
                       markov_embedding,
                       proposal.logits[row],
                       model.opt.optimization_flags,
                       markov_head_operator);
        float* row_logits = proposal.logits[row].row(0);
        for (uint32_t token_id = 0; token_id < model.descriptor.vocabulary_size; ++token_id)
        {
            row_logits[token_id] += base_logits.row(row)[token_id];
        }
        const Span<const float> row_logits_span = proposal.logits[row].values();
        Result<int32_t> sampled = sampler(row_logits_span.data(), row_logits_span.size(), sampler_userdata);
        if (!sampled)
            return sampled.error();
        const int32_t selected = sampled.value();
        proposal.token_ids.push_back(selected);
        previous_token = selected;

        confidence_input.reset(1, model.descriptor.hidden_size + model.speculative.markov_rank, false);
        std::copy_n(head_hidden.row(row), model.descriptor.hidden_size, confidence_input.row(0));
        std::copy_n(markov_embedding.row(0), model.speculative.markov_rank,
                    confidence_input.row(0) + model.descriptor.hidden_size);
        forward_linear(confidence, confidence_input, confidence_output,
                       model.opt.optimization_flags, confidence_operator,
                       ExecutionBackend::Cpu, &quantized_input);
        proposal.confidence_logits.push_back(confidence_output.row(0)[0]);
    }

    if (model.vulkan_runtime)
        record_vulkan_delta(statistics, vulkan_before, get_vulkan_statistics(model.vulkan_runtime));
    ++statistics.speculative_proposals;
    statistics.speculative_draft_tokens += proposal.token_ids.size() - 1;
    return {};
}

} // namespace moe
} // namespace ncnn
