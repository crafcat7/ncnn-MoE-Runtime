#include "compiler_internal.h"

#include "models/tensornames.h"

#include <cstdint>
#include <string>

namespace ncnn {
namespace moe {

static Result<void> compile_mtp_speculative_model(CompiledModel& compiled)
{
    const bool gated_residual = compiled.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual;
    const uint32_t multiplier = compiled.descriptor.hyper_connection_multiplier;
    if (compiled.descriptor.speculative_layer_count != 1
        || compiled.descriptor.speculative_block_size == 0
        || !compiled.descriptor.speculative_target_layer_ids.empty()
        || (!gated_residual && multiplier != 1)
        || (gated_residual && multiplier <= 1)
        || compiled.net.layer_plans.empty()
        || compiled.net.layer_plans.back().attention.kind != AttentionKind::Standard
        || compiled.net.layer_plans.back().attention.sliding_window != 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid Qwen MTP speculative model configuration"};
    }

    size_t base_layer_index = compiled.net.layer_plans.size();
    for (size_t index = compiled.net.layer_plans.size(); index > 0; --index)
    {
        const CompiledLayerPlan& candidate = compiled.net.layer_plans[index - 1];
        if (candidate.attention.kind == AttentionKind::Standard
            && candidate.attention.sliding_window == 0
            && (!gated_residual || has_flag(candidate.attention.flags, AttentionBlockQsa)))
        {
            base_layer_index = index - 1;
            break;
        }
    }
    if (base_layer_index >= compiled.net.layer_plans.size())
        return Error{ErrorCode::InvalidModel, "invalid Qwen MTP speculative attention configuration"};

    SpeculativeModelPlan& speculative = compiled.speculative;
    speculative.kind = SpeculativeModelKind::Mtp;
    speculative.block_size = compiled.descriptor.speculative_block_size;
    const uint32_t hidden_size = compiled.descriptor.hidden_size;
    const uint32_t hidden_norm_columns = gated_residual ? hidden_size * multiplier : hidden_size;
    Result<void> status = bind_tensor(compiled.weights,
                                      "speculative.mtp.embedding_norm.weight",
                                      {hidden_size},
                                      compiled.descriptor.activation_dtype,
                                      speculative.mtp_embedding_norm_weight);
    if (!status)
        return status.error();
    status = bind_tensor(compiled.weights,
                         "speculative.mtp.hidden_norm.weight",
                         {hidden_norm_columns},
                         compiled.descriptor.activation_dtype,
                         speculative.mtp_hidden_norm_weight);
    if (!status)
        return status.error();
    if (gated_residual)
    {
        const TensorHandle fused_input = compiled.weights.find_handle("speculative.mtp.fused_input_projection.weight");
        if (fused_input != invalid_tensor_handle)
        {
            status = bind_linear(compiled.weights,
                                 "speculative.mtp.fused_input_projection.weight",
                                 {hidden_size, hidden_size * 2},
                                 speculative.mtp_fused_input_projection_weight);
            if (!status)
                return status.error();
        }
        else
        {
            status = bind_linear(compiled.weights,
                                 "speculative.mtp.fc_embedding.weight",
                                 {hidden_size, hidden_size},
                                 speculative.mtp_fc_embedding_weight);
            if (!status)
                return status.error();
            status = bind_linear(compiled.weights,
                                 "speculative.mtp.fc_hidden.weight",
                                 {hidden_size, hidden_size},
                                 speculative.mtp_fc_hidden_weight);
            if (!status)
                return status.error();
        }
        status = compile_gated_residual_plan(compiled.weights,
                                             "speculative.gated_residual.head.",
                                             compiled.descriptor,
                                             false,
                                             speculative.gated_residual_head);
        if (!status)
            return status.error();
    }
    else
    {
        status = bind_tensor(compiled.weights,
                             "speculative.mtp.input_projection.weight",
                             {hidden_size, hidden_size * 2},
                             compiled.descriptor.activation_dtype,
                             speculative.mtp_input_projection_weight);
        if (!status)
            return status.error();
    }
    if (compiled.descriptor.final_norm != NormType::None)
    {
        status = bind_tensor(compiled.weights,
                             "speculative.final_norm.weight",
                             {hidden_size},
                             compiled.descriptor.activation_dtype,
                             speculative.final_norm_weight);
        if (!status)
            return status.error();
    }
    // The draft owns its projections. Only the base layer's dimensions and
    // attention settings carry over, never its operators or expert keys.
    LayerDescriptor draft = compiled.descriptor.layers[base_layer_index];
    draft.ple = {};
    if (!gated_residual)
    {
        draft.attention.flags &= ~AttentionDescriptorBias;
        draft.pre_attention_norm = NormType::RmsNorm;
    }
    draft.pre_ffn_norm = gated_residual ? NormType::None : NormType::RmsNorm;
    draft.moe.flags &= MoeDescriptorSharedExpertGate;
    if (draft.moe.layout != ExpertLayout::InterleavedGateUpDown)
        draft.moe.layout = ExpertLayout::PackedGateUpDown;

    speculative.net.layer_plans.emplace_back();
    CompiledLayerPlan& plan = speculative.net.layer_plans.back();
    plan.layer_id = static_cast<uint32_t>(compiled.descriptor.layers.size());
    plan.vulkan_device_index = compiled.opt.vulkan_device_index;
    // MTP experts are materialized even when the target streams its weights.
    return compile_layer(compiled, speculative_layer_prefix(0), draft, plan, 0);
}

Result<void> compile_speculative_model(CompiledModel& compiled, uint32_t flags)
{
    if (compiled.descriptor.speculative_layer_count == 0)
        return {};
    if (compiled.descriptor.speculative_kind == SpeculativeModelKind::Mtp)
        return compile_mtp_speculative_model(compiled);
    if (compiled.descriptor.layers.empty()
        || compiled.descriptor.layers.back().attention.kind != AttentionKind::MultiHeadLatent
        || (compiled.descriptor.hyper_connection_multiplier > 1
            && compiled.descriptor.hyper_connection_kind != HyperConnectionKind::Sinkhorn)
        || compiled.descriptor.speculative_target_layer_ids.size() != compiled.descriptor.speculative_layer_count
        || compiled.descriptor.speculative_block_size == 0
        || compiled.descriptor.speculative_noise_token_id >= compiled.descriptor.vocabulary_size
        || compiled.descriptor.speculative_markov_rank == 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid speculative model configuration"};
    }

    SpeculativeModelPlan& speculative = compiled.speculative;
    speculative.kind = SpeculativeModelKind::DSpark;
    const std::vector<uint32_t>& targets = compiled.descriptor.speculative_target_layer_ids;
    for (uint32_t i = 0; i < targets.size(); ++i)
        compiled.net.layer_plans[targets[i]].capture_index = i;
    speculative.block_size = compiled.descriptor.speculative_block_size;
    speculative.noise_token_id = compiled.descriptor.speculative_noise_token_id;
    speculative.markov_rank = compiled.descriptor.speculative_markov_rank;
    const uint32_t hidden_size = compiled.descriptor.hidden_size;
    const uint32_t multiplier = compiled.descriptor.hyper_connection_multiplier;
    const uint32_t hyper_columns = multiplier * hidden_size;
    Result<void> status = bind_linear(compiled.weights,
                                      "speculative.main_projection.weight",
                                      {hidden_size, hidden_size * compiled.descriptor.speculative_layer_count},
                                      speculative.main_projection_weight);
    if (!status)
        return status.error();
    status = bind_tensor(compiled.weights,
                         "speculative.main_norm.weight",
                         {hidden_size},
                         compiled.descriptor.activation_dtype,
                         speculative.main_norm_weight);
    if (!status)
        return status.error();
    status = bind_tensor(compiled.weights,
                         "speculative.final_norm.weight",
                         {hidden_size},
                         compiled.descriptor.activation_dtype,
                         speculative.final_norm_weight);
    if (!status)
        return status.error();
    status = bind_linear(compiled.weights,
                         "speculative.hyper.head.function",
                         {multiplier, hyper_columns},
                         speculative.hyper_head_function);
    if (!status)
        return status.error();
    status = bind_tensor(compiled.weights, "speculative.hyper.head.base", {multiplier}, DType::Float32, speculative.hyper_head_base);
    if (!status)
        return status.error();
    status = bind_tensor(compiled.weights, "speculative.hyper.head.scale", {1}, DType::Float32, speculative.hyper_head_scale);
    if (!status)
        return status.error();
    status = bind_linear(compiled.weights,
                         "speculative.markov.embedding.weight",
                         {compiled.descriptor.vocabulary_size, speculative.markov_rank},
                         speculative.markov_embedding_weight);
    if (!status)
        return status.error();
    status = bind_linear(compiled.weights,
                         "speculative.markov.head.weight",
                         {compiled.descriptor.vocabulary_size, speculative.markov_rank},
                         speculative.markov_head_weight);
    if (!status)
        return status.error();
    status = bind_linear(compiled.weights,
                         "speculative.confidence.weight",
                         {1, hidden_size + speculative.markov_rank},
                         speculative.confidence_weight);
    if (!status)
        return status.error();

    LayerDescriptor draft = compiled.descriptor.layers.back();
    draft.ple = {};
    draft.attention.compression_ratio = 0;
    draft.pre_ffn_norm = NormType::RmsNorm;
    draft.moe.flags = (draft.moe.flags & MoeDescriptorFileBackedExperts) | MoeDescriptorRouterBias;
    draft.moe.router_group_count = 0;
    draft.moe.router_top_k_groups = 0;
    draft.moe.normalization = RouterNormalization::SelectedExperts;
    draft.moe.shared_expert_count = 1;

    const uint32_t main_layer_count = static_cast<uint32_t>(compiled.descriptor.layers.size());
    speculative.net.layer_plans.reserve(compiled.descriptor.speculative_layer_count);
    for (uint32_t i = 0; i < compiled.descriptor.speculative_layer_count; ++i)
    {
        speculative.net.layer_plans.emplace_back();
        CompiledLayerPlan& plan = speculative.net.layer_plans.back();
        plan.layer_id = main_layer_count + i;
        plan.vulkan_device_index = compiled.opt.vulkan_device_index;
        status = compile_layer(compiled, speculative_layer_prefix(i), draft, plan, flags);
        if (!status)
            return status;
    }
    return {};
}

} // namespace moe
} // namespace ncnn