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
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/net/residual_layer.h"
#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/session.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <utility>

namespace ncnn {
namespace moe {

struct ScopedMtpResidualWorkspace
{
    GatedResidualWorkspace_vulkan& workspace;
    explicit ScopedMtpResidualWorkspace(GatedResidualWorkspace_vulkan& value) : workspace(value)
    { workspace.reset(); }
    ~ScopedMtpResidualWorkspace()
    { workspace.reset(); }
};

static uint32_t mtp_hidden_columns(const CompiledModel& model) noexcept
{
    if (model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
        return model.descriptor.hidden_size * model.descriptor.hyper_connection_multiplier;
    return model.descriptor.hidden_size;
}

static void grouped_rms_norm_rows(const ActivationBuffer& input,
                                  const TensorData& weight,
                                  uint32_t group_size,
                                  uint32_t groups,
                                  float epsilon,
                                  float weight_offset,
                                  ActivationBuffer& output)
{
    output.reset(input.rows() * groups, group_size, false);
    const bool bf16 = weight.dtype == DType::BFloat16;
    const std::span<const uint16_t> bf16_w = bf16 ? weight.bfloat16_values() : std::span<const uint16_t>{};
    const std::span<const float> f32_w = bf16 ? std::span<const float>{} : weight.float32_values();
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t group = 0; group < groups; ++group)
        {
            const size_t offset = static_cast<size_t>(group) * group_size;
            const float* src = input.row(row) + offset;
            float* dst = output.row(row * groups + group);
            if (bf16)
            {
                bfloat16_rms_norm(dst, src, bf16_w.data() + offset, epsilon, weight_offset, group_size);
                continue;
            }
            float sum_sq = 0.0f;
            for (uint32_t col = 0; col < group_size; ++col)
                sum_sq += src[col] * src[col];
            const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(group_size) + epsilon);
            for (uint32_t col = 0; col < group_size; ++col)
                dst[col] = src[col] * inv_rms * (f32_w[offset + col] + weight_offset);
        }
    }
}

static ExecutionBackend shared_lm_head_backend(const CompiledModel& model)
{
    // The draft shares the target head, including its selected backend and
    // device-only weight lifetime. Other draft projections keep their own
    // placement; Hybrid mode alone does not imply that the head uses Vulkan.
    for (const Layer& node : model.net.layers)
    {
        if (node.kind == LayerKind::LmHead
            && !node.weights.empty()
            && node.weights.front() == model.lm_head_weight)
            return node.backend;
    }
    return ExecutionBackend::Cpu;
}

static Result<void> forward_speculative_layer(const CompiledModel& model,
                                              const SpeculativeModelPlan::LayerNodes& execution,
                                              size_t plan_index,
                                              uint64_t position_offset,
                                              LayerCache& cache,
                                              ActivationBuffer& hidden,
                                              SessionStatistics& statistics,
                                              LayerState& layer_state,
                                              ExpertScratch& scratch,
                                              HyperConnectionScratch& hyper_connection_scratch,
                                              AttentionScratch& attention_scratch)
{
    const Net& graph = model.speculative.net;
    if (plan_index >= graph.layer_plans.size()
        || execution.attention >= graph.layers.size()
        || execution.router >= graph.layers.size()
        || execution.expert_dispatch >= graph.layers.size()
        || execution.expert_group >= graph.layers.size()
        || execution.combine >= graph.layers.size())
    {
        return Error{
            ErrorCode::InternalError,
            "speculative execution graph has an incomplete layer binding"};
    }
    const CompiledLayerPlan& layer = graph.layer_plans[plan_index];
    const Layer& attention_node = graph.layers[execution.attention];
    const Layer& expert_group_node = graph.layers[execution.expert_group];
    const ExecutionBackend attention_backend = attention_node.backend;
    const ExecutionBackend expert_backend = expert_group_node.backend;
    const bool cpu_prefetch = has_flag(expert_group_node.flags, LayerCpuPrefetch);

    // Target and draft layers execute sequentially with the same FFN workspace.
    layer_state.reset();
    const bool gated_residual = model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual;
    const uint32_t multiplier = model.descriptor.hyper_connection_multiplier;
    HyperConnectionMix& attention_mix = hyper_connection_scratch.transient_mix;
    const ActivationBuffer* attention_input = &hidden;
    if (gated_residual)
    {
        auto mixed = gr_pre(hidden,
                            model.weights,
                            model.operators,
                            layer.attention_gated_residual,
                            model.descriptor,
                            attention_mix,
                            hyper_connection_scratch,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        attention_input = &attention_mix.reduced;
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
                            attention_mix,
                            hyper_connection_scratch,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        attention_input = &attention_mix.reduced;
    }
    if (model.speculative.kind == SpeculativeModelKind::Mtp)
    {
        auto attention = forward_attention(model.weights,
                                           model.operators,
                                           layer.attention,
                                           attention_backend,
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
            auto connected = gr_post(attention_scratch.output, hidden, attention_mix, multiplier, hidden);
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
                                                  attention_backend,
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
                                     attention_mix,
                                     multiplier,
                                     scratch.staged_output);
            if (!connected)
                return connected.error();
            hidden.swap(scratch.staged_output);
        }
        else
        {
            add_batch_inplace(hidden, attention_scratch.output);
        }
    }

    const MoeBlockPlan& moe = layer.moe;
    if (gated_residual)
    {
        auto mixed = gr_pre(hidden,
                            model.weights,
                            model.operators,
                            layer.ffn_gated_residual,
                            model.descriptor,
                            layer_state.ffn_hyper_mix,
                            hyper_connection_scratch,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        if (moe.pre_ffn_norm_weight != invalid_tensor_handle)
        {
            forward_rms_norm(layer_state.ffn_hyper_mix.reduced, model.weights.at(moe.pre_ffn_norm_weight), model.descriptor.norm_epsilon, layer_state.normalized, model.descriptor.norm_weight_offset);
        }
        else
        {
            layer_state.normalized.reset(layer_state.ffn_hyper_mix.reduced.rows(),
                                         layer_state.ffn_hyper_mix.reduced.columns(),
                                         false);
            for (size_t row = 0; row < layer_state.ffn_hyper_mix.reduced.rows(); ++row)
            {
                std::copy_n(layer_state.ffn_hyper_mix.reduced.row(row),
                            layer_state.ffn_hyper_mix.reduced.columns(),
                            layer_state.normalized.row(row));
            }
        }
    }
    else if (multiplier > 1)
    {
        auto mixed = hc_pre(hidden,
                            model.weights.at(layer.hyper_connection.ffn_function),
                            model.weights.at(layer.hyper_connection.ffn_scale),
                            model.weights.at(layer.hyper_connection.ffn_base),
                            multiplier,
                            model.descriptor.hyper_connection_iterations,
                            model.descriptor.norm_epsilon,
                            model.descriptor.hyper_connection_epsilon,
                            layer_state.ffn_hyper_mix,
                            hyper_connection_scratch,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        forward_rms_norm(layer_state.ffn_hyper_mix.reduced, model.weights.at(moe.pre_ffn_norm_weight), model.descriptor.norm_epsilon, layer_state.normalized, model.descriptor.norm_weight_offset);
    }
    else
    {
        forward_rms_norm(hidden, model.weights.at(moe.pre_ffn_norm_weight), model.descriptor.norm_epsilon, layer_state.normalized, model.descriptor.norm_weight_offset);
    }
    forward_linear(model.weights.at(moe.router_weight),
                   layer_state.normalized,
                   layer_state.router_logits,
                   model.opt.optimization_flags,
                   model.operators.find_weight(moe.router_weight));
    ExpertDispatchOptions dispatch_options;
    dispatch_options.expert_count = static_cast<uint32_t>(moe.experts.size());
    dispatch_options.top_k = moe.top_k;
    dispatch_options.score_function = moe.score_function;
    dispatch_options.normalization = moe.normalization;
    dispatch_options.routed_scaling_factor = moe.routed_scaling_factor;
    if (moe.router_selection_bias != invalid_tensor_handle)
    {
        dispatch_options.selection_bias = model.weights.at(moe.router_selection_bias).float32_values();
    }
    auto dispatched = forward_router(layer_state.router_logits.values(),
                                     static_cast<uint32_t>(layer_state.router_logits.rows()),
                                     dispatch_options,
                                     layer_state.dispatch_plan);
    if (!dispatched)
        return dispatched.error();
    prepare_experts(moe, layer_state, &statistics);
    const auto execute_shared = [&]() -> Result<void> {
        if (execution.shared_expert_group >= graph.layers.size())
            return Error{ErrorCode::InternalError, "speculative execution graph has no shared Expert binding"};
        const bool require_gpu = graph.layers[execution.shared_expert_group].backend == ExecutionBackend::Vulkan
                                 && uses_vulkan(model.opt.hybrid_mode);
        return forward_shared_expert(model, moe, layer_state.normalized, layer_state.shared_expert_output,
                                     layer_state.shared_expert_workspace, {}, nullptr, false, require_gpu);
    };

    if (has_flag(graph.layers[execution.expert_dispatch].flags, LayerRequestExperts))
    {
        if (!moe.has_shared_expert || execution.shared_expert_group >= graph.layers.size())
            return Error{ErrorCode::InternalError, "speculative execution graph has no shared Expert binding"};
        auto requested = request_experts(model,
                                         moe,
                                         layer_state,
                                         scratch,
                                         layer.layer_id);
        if (!requested)
            return requested.error();
        auto shared = execute_shared();
        if (!shared) return shared.error();
    }

    auto executed = forward_moe(model,
                                moe,
                                layer_state,
                                &statistics,
                                scratch,
                                layer.layer_id,
                                expert_backend,
                                cpu_prefetch);
    if (!executed)
        return executed.error();
    if (moe.has_shared_expert && layer_state.shared_expert_output.rows() == 0)
    {
        auto shared = execute_shared();
        if (!shared) return shared.error();
    }
    ActivationBuffer& moe_output = layer_state.normalized;
    const bool has_backend_aggregation = init_moe_output(scratch,
                                                         hidden.rows(),
                                                         model.descriptor.hidden_size,
                                                         moe_output);
    for (size_t active_index = 0; active_index < layer_state.active_experts().size(); ++active_index)
    {
        const ExpertState& active = layer_state.active_experts()[active_index];
        if (has_backend_aggregation
            && active_index < scratch.backend_aggregated.size()
            && scratch.backend_aggregated[active_index] != 0)
        {
            continue;
        }
        for (size_t batch_index = 0; batch_index < active.batch.routes.size(); ++batch_index)
        {
            const ExpertRoute& route = active.batch.routes[batch_index];
            float* destination = moe_output.row(route.token_index);
            const float* source = active.output.row(batch_index);
            for (uint32_t column = 0; column < model.descriptor.hidden_size; ++column)
            {
                destination[column] += route.weight * source[column];
            }
        }
    }
    if (moe.has_shared_expert)
        add_batch_inplace(moe_output, layer_state.shared_expert_output);
    if (gated_residual)
    {
        auto connected = gr_post(moe_output,
                                 hidden,
                                 layer_state.ffn_hyper_mix,
                                 multiplier,
                                 hidden);
        if (!connected)
            return connected.error();
    }
    else if (multiplier > 1)
    {
        auto connected = hc_post(moe_output,
                                 hidden,
                                 layer_state.ffn_hyper_mix,
                                 multiplier,
                                 scratch.staged_output);
        if (!connected)
            return connected.error();
        hidden.swap(scratch.staged_output);
    }
    else
    {
        add_batch_inplace(hidden, moe_output);
    }
    return {};
}

static Result<void> forward_mtp_input(const CompiledModel& model,
                                      std::span<const int32_t> input_ids,
                                      const ActivationBuffer& target_hidden,
                                      AttentionScratch& scratch,
                                      ActivationBuffer& output)
{
    const uint32_t expected_columns = mtp_hidden_columns(model);
    if (input_ids.empty()
        || input_ids.size() != target_hidden.rows()
        || target_hidden.columns() != expected_columns)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "invalid Qwen MTP input batch"};
    }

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
        ActivationBuffer& e_proj = scratch.projected;
        forward_linear(model.weights.at(model.speculative.mtp_fc_embedding_weight),
                       emb,
                       e_proj,
                       model.opt.optimization_flags,
                       model.operators.find_weight(model.speculative.mtp_fc_embedding_weight));
        ActivationBuffer& h_norm_rows = scratch.query;
        grouped_rms_norm_rows(target_hidden,
                              model.weights.at(model.speculative.mtp_hidden_norm_weight),
                              hidden_size,
                              multiplier,
                              model.descriptor.norm_epsilon,
                              model.descriptor.norm_weight_offset,
                              h_norm_rows);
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
        return {};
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
    return {};
}

static Result<void> forward_mtp(const CompiledModel& model,
                                const SpeculativeModelPlan::LayerNodes& execution,
                                std::span<const int32_t> input_ids, const ActivationBuffer& target_hidden,
                                uint64_t position_offset, SessionStatistics& statistics,
                                SessionState& state, ActivationBuffer& output)
{
    if (state.speculative_layers.size() != 1)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "invalid Qwen MTP execution state"};
    }
    auto prepared = forward_mtp_input(model,
                                      input_ids,
                                      target_hidden,
                                      state.attention_scratch,
                                      output);
    if (!prepared)
        return prepared.error();
    auto executed = forward_speculative_layer(model,
                                              execution,
                                              0,
                                              position_offset,
                                              state.speculative_layers.front(),
                                              output,
                                              statistics,
                                              state.execution_state,
                                              state.expert_scratch,
                                              state.hyper_connection_scratch,
                                              state.attention_scratch);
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
                                       std::span<const int32_t> input_ids,
                                       const ActivationBuffer& target_hidden,
                                       uint64_t position_offset,
                                       SessionState& state)
{
    const std::vector<SpeculativeModelPlan::LayerNodes>& layer_nodes = model.speculative.layer_nodes;
    const Net& graph = model.speculative.net;
    if (layer_nodes.size() != graph.layer_plans.size())
    {
        return Error{
            ErrorCode::InternalError,
            "speculative execution graph has an incomplete layer binding"};
    }
    if (layer_nodes.size() != 1
        || state.speculative_layers.size() != 1)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "invalid Qwen MTP context state"};
    }
    ActivationBuffer& prepared = state.mtp_draft_input;
    auto prepared_status = forward_mtp_input(model,
                                             input_ids,
                                             target_hidden,
                                             state.attention_scratch,
                                             prepared);
    if (!prepared_status)
        return prepared_status.error();
    const SpeculativeModelPlan::LayerNodes& execution = layer_nodes.front();
    if (execution.attention >= graph.layers.size())
    {
        return Error{
            ErrorCode::InternalError,
            "speculative execution graph has an incomplete layer binding"};
    }
    const CompiledLayerPlan& layer = graph.layer_plans.front();
    if (model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
    {
        if (model.gated_residual_chain)
        {
            const auto& fused = model.operators.at_weight(layer.attention.output_weight).gated_residual_layer;
            if (!fused)
                return Error{ErrorCode::InternalError, "speculative gated residual Vulkan layer is missing"};
            const ScopedMtpResidualWorkspace workspace_scope(state.gated_residual_layer);
            ExpertDispatchOptions dummy_options;
            ExpertDispatchPlan dummy_routes;
            std::string device_error;
            if (!fused->forward(prepared,
                                input_ids,
                                position_offset,
                                state.speculative_layers.front(),
                                dummy_options,
                                dummy_routes,
                                state.gated_residual_layer,
                                device_error,
                                {},
                                false,
                                true))
            {
                return Error{ErrorCode::InternalError, "speculative gated residual Vulkan context append failed: " + device_error};
            }
            return {};
        }
        auto mixed = gr_pre(prepared,
                            model.weights,
                            model.operators,
                            layer.attention_gated_residual,
                            model.descriptor,
                            state.hyper_connection_scratch.transient_mix,
                            state.hyper_connection_scratch,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        return append_attention_context(model.weights,
                                        model.operators,
                                        layer.attention,
                                        graph.layers[execution.attention].backend,
                                        position_offset,
                                        state.speculative_layers.front(),
                                        state.attention_scratch,
                                        state.hyper_connection_scratch.transient_mix.reduced,
                                        model.opt.optimization_flags);
    }
    auto appended = append_attention_context(model.weights,
                                             model.operators,
                                             layer.attention,
                                             graph.layers[execution.attention].backend,
                                             position_offset,
                                             state.speculative_layers.front(),
                                             state.attention_scratch,
                                             prepared,
                                             model.opt.optimization_flags);
    return appended;
}

static Result<void> update_mtp_context(const CompiledModel& model,
                                       SessionState& state)
{
    const uint32_t expected_columns = mtp_hidden_columns(model);
    const ActivationBuffer& target_hidden = state.speculative_main_hidden;
    if (target_hidden.rows() == 0
        || target_hidden.columns() != expected_columns)
    {
        return Error{
            ErrorCode::InternalError,
            "target execution did not capture Qwen final hidden states"};
    }

    const bool direct_alignment = !state.speculative_direct_alignment_ids.empty();
    const std::vector<int32_t>& input_ids = direct_alignment
                                                ? state.speculative_direct_alignment_ids
                                                : state.speculative_input_ids;
    if (input_ids.size() != target_hidden.rows())
    {
        return Error{
            ErrorCode::InternalError,
            "Qwen MTP alignment IDs do not match target hidden states"};
    }
    if (direct_alignment
        && state.mtp_pending_target_hidden.rows() != 0)
    {
        return Error{
            ErrorCode::InternalError,
            "Qwen MTP direct alignment still has a pending target row"};
    }

    const bool has_pending = state.mtp_pending_target_hidden.rows() != 0;
    if (has_pending
        && (state.mtp_pending_target_hidden.rows() != 1
            || state.mtp_pending_target_hidden.columns() != expected_columns
            || state.mtp_pending_target_position + 1
                   != state.speculative_main_hidden_position))
    {
        return Error{
            ErrorCode::InternalError,
            "Qwen MTP pending target row is out of sequence"};
    }

    const size_t aligned_rows = direct_alignment
                                    ? target_hidden.rows() - 1
                                    : (has_pending ? 1 : 0) + target_hidden.rows() - 1;
    if (aligned_rows != 0)
    {
        ActivationBuffer& aligned_hidden = state.mtp_aligned_hidden;
        aligned_hidden.reset(aligned_rows, expected_columns, false);
        std::vector<int32_t>& aligned_ids = state.mtp_aligned_ids;
        aligned_ids.clear();
        aligned_ids.reserve(aligned_rows);
        size_t output_row = 0;
        uint64_t aligned_position = state.speculative_main_hidden_position;
        if (!direct_alignment && has_pending)
        {
            aligned_position = state.mtp_pending_target_position;
            std::copy_n(state.mtp_pending_target_hidden.row(0),
                        expected_columns,
                        aligned_hidden.row(output_row++));
            aligned_ids.push_back(input_ids.front());
        }
        for (size_t row = 0;
             row + 1 < target_hidden.rows();
             ++row)
        {
            std::copy_n(target_hidden.row(row),
                        expected_columns,
                        aligned_hidden.row(output_row++));
            aligned_ids.push_back(input_ids[row + (direct_alignment ? 0 : 1)]);
        }
        auto aligned = append_mtp_context(model,
                                          aligned_ids,
                                          aligned_hidden,
                                          aligned_position,
                                          state);
        if (!aligned)
            return aligned.error();
    }

    state.mtp_pending_target_hidden.reset(1,
                                          expected_columns,
                                          false);
    std::copy_n(target_hidden.row(target_hidden.rows() - 1),
                expected_columns,
                state.mtp_pending_target_hidden.row(0));
    state.mtp_pending_target_position = state.speculative_main_hidden_position
                                        + target_hidden.rows() - 1;
    state.speculative_input_ids.clear();
    state.speculative_direct_alignment_ids.clear();
    return {};
}

Result<void> update_speculative_context(const CompiledModel& model, SessionStatistics& statistics, SessionState& state)
{
    if (!model.speculative.enabled()
        || !state.use_speculative_context)
        return {};
    VulkanStatistics vulkan_before;
    if (model.vulkan_runtime)
        vulkan_before = get_vulkan_statistics(model.vulkan_runtime);
    if (model.speculative.kind == SpeculativeModelKind::Mtp)
    {
        auto updated = update_mtp_context(model,
                                          state);
        if (!updated)
            return updated.error();
        if (model.vulkan_runtime)
        {
            const VulkanStatistics vulkan_after = get_vulkan_statistics(model.vulkan_runtime);
            record_vulkan_delta(statistics, vulkan_before, vulkan_after);
        }
        return {};
    }
    const uint32_t expected_columns = model.descriptor.hidden_size
                                      * static_cast<uint32_t>(model.speculative.target_layer_ids.size());
    if (state.speculative_main_hidden.rows() == 0
        || state.speculative_main_hidden.columns() != expected_columns)
    {
        return Error{
            ErrorCode::InternalError,
            "target execution did not capture DSpark context features"};
    }
    AttentionScratch& attention_scratch = state.attention_scratch;
    ActivationBuffer& projected = attention_scratch.normalized;
    forward_linear(model.weights.at(model.speculative.main_projection_weight),
                   state.speculative_main_hidden,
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
    const std::vector<SpeculativeModelPlan::LayerNodes>& layer_nodes = model.speculative.layer_nodes;
    const Net& graph = model.speculative.net;
    if (layer_nodes.size() != graph.layer_plans.size())
    {
        return Error{
            ErrorCode::InternalError,
            "speculative execution graph has an incomplete layer binding"};
    }
    if (state.speculative_layers.size() != layer_nodes.size())
        state.speculative_layers.resize(layer_nodes.size());
    for (size_t layer_index = 0; layer_index < layer_nodes.size(); ++layer_index)
    {
        const SpeculativeModelPlan::LayerNodes& execution = layer_nodes[layer_index];
        if (execution.attention >= graph.layers.size())
        {
            return Error{
                ErrorCode::InternalError,
                "speculative execution graph has an incomplete layer binding"};
        }
        const CompiledLayerPlan& layer = graph.layer_plans[layer_index];
        auto appended = append_dspark_attention_context(model.weights,
                                                        model.operators,
                                                        layer.attention,
                                                        graph.layers[execution.attention].backend,
                                                        state.speculative_main_hidden_position,
                                                        state.speculative_layers[layer_index],
                                                        attention_scratch,
                                                        projected,
                                                        model.opt.optimization_flags);
        if (!appended)
            return appended.error();
    }
    if (model.vulkan_runtime)
    {
        const VulkanStatistics vulkan_after = get_vulkan_statistics(model.vulkan_runtime);
        record_vulkan_delta(statistics, vulkan_before, vulkan_after);
    }
    return {};
}

static Result<void> propose_mtp(const CompiledModel& model,
                                int32_t input_id,
                                SessionStatistics& statistics,
                                SessionState& state,
                                uint64_t position_offset,
                                SpeculativeProposal& proposal,
                                const SpeculativeSampler& sampler)
{
    if (!sampler)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "Qwen MTP proposal requires a token sampler"};
    }
    const uint32_t expected_columns = mtp_hidden_columns(model);
    if (input_id < 0
        || static_cast<uint32_t>(input_id)
               >= model.descriptor.vocabulary_size
        || state.speculative_layers.size() != 1
        || state.mtp_pending_target_hidden.rows() != 1
        || state.mtp_pending_target_hidden.columns() != expected_columns
        || position_offset == 0
        || state.mtp_pending_target_position + 1
               != position_offset)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "invalid Qwen MTP proposal state"};
    }

    VulkanStatistics vulkan_before;
    if (model.vulkan_runtime)
        vulkan_before = get_vulkan_statistics(model.vulkan_runtime);
    const std::vector<SpeculativeModelPlan::LayerNodes>& layer_nodes = model.speculative.layer_nodes;
    if (layer_nodes.size() != model.speculative.net.layer_plans.size())
    {
        return Error{
            ErrorCode::InternalError,
            "speculative execution graph has an incomplete layer binding"};
    }
    if (layer_nodes.size() != 1)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "invalid Qwen MTP execution state"};
    }
    const SpeculativeModelPlan::LayerNodes& execution = layer_nodes.front();

    proposal.token_ids.reserve(model.speculative.block_size);
    proposal.logits.resize(model.speculative.block_size);
    proposal.confidence_logits.reserve(model.speculative.block_size);
    proposal.committed_context_rows = 1;
    const CompiledOperator* lm_head_operator = model.operators.find_weight(model.lm_head_weight);
    const ExecutionBackend lm_head_backend = shared_lm_head_backend(model);
    const bool gpu_chain = model.gated_residual_chain
                           && model.speculative.gated_residual_device_head != nullptr;
    int32_t previous_token = input_id;
    const ActivationBuffer* input_hidden = &state.mtp_pending_target_hidden;
    ActivationBuffer* output_hidden = &state.mtp_draft_input;
    ActivationBuffer* spare_hidden = &state.mtp_prev_hidden;
    for (uint32_t row = 0;
         row < model.speculative.block_size;
         ++row)
    {
        const std::span<const int32_t> token(&previous_token,
                                             1);
        if (gpu_chain)
        {
            const Net& graph = model.speculative.net;
            if (execution.expert_group >= graph.layers.size())
                return Error{ErrorCode::InternalError, "speculative execution graph has an incomplete layer binding"};
            const CompiledLayerPlan& layer = graph.layer_plans.front();
            const Layer& expert_group_node = graph.layers[execution.expert_group];
            auto prepared_status = forward_mtp_input(model, token, *input_hidden, state.attention_scratch, *output_hidden);
            if (!prepared_status)
                return prepared_status.error();
            const auto& fused = model.operators.at_weight(layer.attention.output_weight).gated_residual_layer;
            if (!fused)
                return Error{ErrorCode::InternalError, "speculative gated residual Vulkan layer is missing"};
            const ScopedMtpResidualWorkspace workspace_scope(state.gated_residual_layer);
            LayerState& layer_state = state.execution_state;
            layer_state.reset();
            ExpertDispatchOptions options;
            options.expert_count = static_cast<uint32_t>(layer.moe.experts.size());
            options.top_k = layer.moe.top_k;
            options.score_function = layer.moe.score_function;
            options.normalization = layer.moe.normalization;
            options.routed_scaling_factor = layer.moe.routed_scaling_factor;
            if (layer.moe.router_selection_bias != invalid_tensor_handle)
                options.selection_bias = model.weights.at(layer.moe.router_selection_bias).float32_values();
            const bool hybrid_experts = model.opt.hybrid_mode == HybridMode::HybridExperts;
            std::string device_error;
            if (!fused->forward(*output_hidden, token, state.mtp_pending_target_position + row,
                                state.speculative_layers.front(), options, layer_state.dispatch_plan,
                                state.gated_residual_layer, device_error, {}, hybrid_experts))
            {
                layer_state.reset();
                return Error{ErrorCode::InternalError, "speculative gated residual Vulkan forward failed: " + device_error};
            }
            if (hybrid_experts && state.gated_residual_layer.host_input().rows() == token.size())
            {
                const ActivationBuffer& downloaded = state.gated_residual_layer.host_input();
                layer_state.normalized.reset(downloaded.rows(), downloaded.columns(), false);
                std::memcpy(layer_state.normalized.row(0), downloaded.row(0), downloaded.bytes().size());
            }
            else
            {
                layer_state.normalized.reset(token.size(), model.descriptor.hidden_size, false);
            }
            layer_state.normalized_device = state.gated_residual_layer.device_input();
            layer_state.shared_expert_device_output = state.gated_residual_layer.device_shared();
            layer_state.require_device_execution = !hybrid_experts;
            prepare_experts(layer.moe, layer_state, &statistics);
            const ExecutionBackend expert_backend = expert_group_node.backend;
            const bool cpu_prefetch = has_flag(expert_group_node.flags, LayerCpuPrefetch);
            auto executed = forward_moe(model, layer.moe, layer_state, &statistics,
                                        state.expert_scratch, layer.layer_id, expert_backend, cpu_prefetch);
            if (!executed)
            {
                layer_state.reset();
                return executed.error();
            }
            std::vector<MoeCombineInput_vulkan>& inputs = state.expert_scratch.combine_inputs;
            inputs.clear();
            inputs.reserve(layer_state.active_experts().size());
            for (const auto& active : layer_state.active_experts())
            {
                if (active.device_output && !active.device_output->empty())
                {
                    inputs.push_back({nullptr, active.device_output, active.batch.routes});
                }
                else if (active.output.rows() != 0)
                {
                    inputs.push_back({&active.output, nullptr, active.batch.routes});
                }
                else
                {
                    inputs.clear();
                    layer_state.reset();
                    return Error{ErrorCode::InternalError, "speculative gated residual Vulkan Expert output is missing"};
                }
            }
            if ((layer.moe.has_shared_expert && !layer_state.shared_expert_device_output)
                || !GatedResidualLayer_vulkan::defer_combine(inputs, token.size(), model.descriptor.hidden_size,
                                                             layer_state.shared_expert_device_output, state.gated_residual_layer))
            {
                inputs.clear();
                layer_state.reset();
                return Error{ErrorCode::InternalError, "speculative gated residual Vulkan Expert combine failed"};
            }
            inputs.clear();
            layer_state.reset();
            ActivationBuffer* next_hidden = row + 1 < model.speculative.block_size ? output_hidden : nullptr;
            if (!GatedResidualLayer_vulkan::finish(model,
                                                   true,
                                                   false,
                                                   proposal.logits[row],
                                                   state.gated_residual_layer,
                                                   next_hidden,
                                                   model.speculative.gated_residual_device_head.get()))
            {
                return Error{ErrorCode::InternalError, "speculative gated residual Vulkan LM head execution failed"};
            }
            auto sampled = sampler(proposal.logits[row].values());
            if (!sampled)
                return sampled.error();
            previous_token = sampled.value();
            proposal.token_ids.push_back(previous_token);
            proposal.confidence_logits.push_back(std::numeric_limits<float>::infinity());
            input_hidden = output_hidden;
            std::swap(output_hidden, spare_hidden);
            continue;
        }
        auto mtp_status = forward_mtp(model, execution,
                                      token, *input_hidden,
                                      state.mtp_pending_target_position + row, statistics, state, *output_hidden);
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
                                   state.expert_scratch.staged_output,
                                   state.hyper_connection_scratch,
                                   model.opt.optimization_flags);
            if (!reduced)
                return reduced.error();
            lm_input = &state.expert_scratch.staged_output;
        }
        forward_linear(model.weights.at(model.lm_head_weight),
                       *lm_input,
                       proposal.logits[row],
                       model.opt.optimization_flags,
                       lm_head_operator,
                       lm_head_backend);
        auto sampled = sampler(proposal.logits[row].values());
        if (!sampled)
            return sampled.error();
        previous_token = sampled.value();
        proposal.token_ids.push_back(previous_token);
        proposal.confidence_logits.push_back(std::numeric_limits<float>::infinity());
        input_hidden = output_hidden;
        std::swap(output_hidden, spare_hidden);
    }
    state.mtp_pending_target_hidden.clear();

    if (model.vulkan_runtime)
    {
        const VulkanStatistics vulkan_after = get_vulkan_statistics(model.vulkan_runtime);
        record_vulkan_delta(statistics, vulkan_before, vulkan_after);
    }
    ++statistics.speculative_proposals;
    statistics.speculative_draft_tokens += proposal.token_ids.size();
    return {};
}

Result<void> propose_speculative(const CompiledModel& model, int32_t input_id, SessionStatistics& statistics, SessionState& state, uint64_t position_offset,
                                 SpeculativeProposal& proposal, const SpeculativeSampler& sampler)
{
    proposal.token_ids.clear();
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
        auto proposed = propose_mtp(model,
                                    input_id,
                                    statistics,
                                    state,
                                    position_offset,
                                    proposal,
                                    sampler);
        return proposed;
    }
    if (!sampler)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "DSpark proposal requires a token sampler"};
    }
    const std::vector<SpeculativeModelPlan::LayerNodes>& layer_nodes = model.speculative.layer_nodes;
    if (layer_nodes.size() != model.speculative.net.layer_plans.size())
    {
        return Error{
            ErrorCode::InternalError,
            "speculative execution graph has an incomplete layer binding"};
    }
    if (input_id < 0
        || static_cast<uint32_t>(input_id)
               >= model.descriptor.vocabulary_size
        || state.speculative_layers.size()
               != layer_nodes.size())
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

    std::vector<int32_t> draft_input_ids(model.speculative.block_size, static_cast<int32_t>(model.speculative.noise_token_id));
    draft_input_ids.front() = input_id;
    ActivationBuffer hidden;
    forward_embedding(model.weights.at(model.token_embedding), draft_input_ids, hidden);
    hyper_connection_expand(hidden, model.descriptor.hyper_connection_multiplier, state.expert_scratch.staged_output);
    for (size_t layer_index = 0; layer_index < layer_nodes.size(); ++layer_index)
    {
        auto executed = forward_speculative_layer(model,
                                                  layer_nodes[layer_index],
                                                  layer_index,
                                                  position_offset,
                                                  state.speculative_layers[layer_index],
                                                  hidden,
                                                  statistics,
                                                  state.execution_state,
                                                  state.expert_scratch,
                                                  state.hyper_connection_scratch,
                                                  state.attention_scratch);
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
                          state.expert_scratch.staged_output,
                          state.hyper_connection_scratch,
                          model.opt.optimization_flags);
    if (!headed)
        return headed.error();
    forward_rms_norm(state.expert_scratch.staged_output,
                     model.weights.at(model.speculative.final_norm_weight),
                     model.descriptor.norm_epsilon,
                     state.final_norm,
                     model.descriptor.norm_weight_offset);
    forward_linear(model.weights.at(model.lm_head_weight),
                   state.final_norm,
                   state.expert_scratch.staged_merged,
                   model.opt.optimization_flags,
                   model.operators.find_weight(model.lm_head_weight),
                   shared_lm_head_backend(model));
    const ActivationBuffer& head_hidden = state.expert_scratch.staged_output;
    const ActivationBuffer& base_logits = state.expert_scratch.staged_merged;

    proposal.token_ids.reserve(model.speculative.block_size);
    proposal.logits.resize(model.speculative.block_size);
    proposal.confidence_logits.reserve(model.speculative.block_size);
    int32_t previous_token = input_id;
    const TensorData& confidence = model.weights.at(model.speculative.confidence_weight);
    // The head and base logits remain live in ExpertScratch until every
    // proposal row is processed. HyperConnectionScratch is independent and
    // its head projection is complete, so its buffers can hold this work.
    ActivationBuffer& confidence_input = state.hyper_connection_scratch.auxiliary;
    ActivationBuffer& confidence_output = state.hyper_connection_scratch.normalized;
    ActivationBuffer& quantized_input = state.hyper_connection_scratch.projection;
    const CompiledOperator* confidence_operator = model.operators.find_weight(model.speculative.confidence_weight);
    const TensorData& markov_embedding_weight = model.weights.at(model.speculative.markov_embedding_weight);
    const TensorData& markov_head_weight = model.weights.at(model.speculative.markov_head_weight);
    const CompiledOperator* markov_head_operator = model.operators.find_weight(model.speculative.markov_head_weight);
    ActivationBuffer markov_embedding;
    for (uint32_t row = 0; row < model.speculative.block_size; ++row)
    {
        const std::span<const int32_t> previous(&previous_token, 1);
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
        auto sampled = sampler(proposal.logits[row].values());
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
    {
        const VulkanStatistics vulkan_after = get_vulkan_statistics(model.vulkan_runtime);
        record_vulkan_delta(statistics, vulkan_before, vulkan_after);
    }
    ++statistics.speculative_proposals;
    statistics.speculative_draft_tokens += proposal.token_ids.size();
    return {};
}

} // namespace moe
} // namespace ncnn
