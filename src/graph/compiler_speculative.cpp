#include "compiler_internal.h"

#include "kernels/qnk.h"
#include "models/tensornames.h"

#include <cstdint>
#include <string>
#include <utility>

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
    Result<void> status = assign_required_tensor(compiled.weights,
                                                 "speculative.mtp.embedding_norm.weight",
                                                 {hidden_size},
                                                 compiled.descriptor.activation_dtype,
                                                 speculative.mtp_embedding_norm_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights,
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
            status = bind_linear_tensor(compiled.weights,
                                        "speculative.mtp.fused_input_projection.weight",
                                        {hidden_size, hidden_size * 2},
                                        compiled.descriptor.activation_dtype,
                                        speculative.mtp_fused_input_projection_weight);
            if (!status)
                return status.error();
        }
        else
        {
            status = bind_linear_tensor(compiled.weights,
                                        "speculative.mtp.fc_embedding.weight",
                                        {hidden_size, hidden_size},
                                        compiled.descriptor.activation_dtype,
                                        speculative.mtp_fc_embedding_weight);
            if (!status)
                return status.error();
            status = bind_linear_tensor(compiled.weights,
                                        "speculative.mtp.fc_hidden.weight",
                                        {hidden_size, hidden_size},
                                        compiled.descriptor.activation_dtype,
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
        status = assign_required_tensor(compiled.weights,
                                        "speculative.mtp.input_projection.weight",
                                        {hidden_size, hidden_size * 2},
                                        compiled.descriptor.activation_dtype,
                                        speculative.mtp_input_projection_weight);
        if (!status)
            return status.error();
    }
    if (compiled.descriptor.final_norm != NormType::None)
    {
        status = assign_required_tensor(compiled.weights,
                                        "speculative.final_norm.weight",
                                        {hidden_size},
                                        compiled.descriptor.activation_dtype,
                                        speculative.final_norm_weight);
        if (!status)
            return status.error();
    }
    const std::string layer_name = speculative_layer_prefix(0);
    speculative.net.layer_plans.emplace_back(compiled.net.layer_plans[base_layer_index]);
    CompiledLayerPlan& layer_plan = speculative.net.layer_plans.back();
    layer_plan.layer_id = static_cast<uint32_t>(compiled.descriptor.layers.size());
    layer_plan.vulkan_device_index = compiled.opt.vulkan_device_index;
    layer_plan.hyper_connection = {};
    layer_plan.attention_gated_residual = {};
    layer_plan.ffn_gated_residual = {};
    layer_plan.ple = {};
    AttentionBlockPlan& attention = layer_plan.attention;
    attention.vulkan_attention_operator = invalid_compiled_operator_handle;
    attention.fused_qkv_operator = invalid_compiled_operator_handle;
    attention.fused_qkv_gate_bfloat16_operator = invalid_compiled_operator_handle;
    attention.query_bias = invalid_tensor_handle;
    attention.key_bias = invalid_tensor_handle;
    attention.value_bias = invalid_tensor_handle;
    attention.output_bias = invalid_tensor_handle;

    if (gated_residual)
    {
        status = compile_gated_residual_plan(compiled.weights,
                                             layer_name + "gated_residual.attention.",
                                             compiled.descriptor,
                                             true,
                                             layer_plan.attention_gated_residual);
        if (!status)
            return status.error();
        status = compile_gated_residual_plan(compiled.weights,
                                             layer_name + "gated_residual.ffn.",
                                             compiled.descriptor,
                                             true,
                                             layer_plan.ffn_gated_residual);
        if (!status)
            return status.error();
        LayerDescriptor draft_layer = compiled.descriptor.layers[base_layer_index];
        draft_layer.ple = {};
        attention = {};
        attention.norm_epsilon = compiled.descriptor.norm_epsilon;
        attention.kv_cache_dtype = compiled.descriptor.kv_cache_dtype;
        status = compile_standard_attention(compiled.weights, layer_name, compiled.descriptor, draft_layer, attention);
        if (!status)
            return status.error();
    }
    else
    {
        status = assign_required_tensor(compiled.weights,
                                        layer_name + "pre_attention_norm.weight",
                                        {hidden_size},
                                        compiled.descriptor.activation_dtype,
                                        attention.pre_attention_norm_weight);
        if (!status)
            return status.error();
        status = bind_linear_tensor(compiled.weights,
                                    layer_name + "attention.query.weight",
                                    {attention.head_count * attention.head_dimension, hidden_size},
                                    compiled.descriptor.activation_dtype,
                                    attention.query_weight);
        if (!status)
            return status.error();
        status = bind_linear_tensor(compiled.weights,
                                    layer_name + "attention.key.weight",
                                    {attention.kv_head_count * attention.head_dimension, hidden_size},
                                    compiled.descriptor.activation_dtype,
                                    attention.key_weight);
        if (!status)
            return status.error();
        status = bind_linear_tensor(compiled.weights,
                                    layer_name + "attention.value.weight",
                                    {attention.kv_head_count * attention.head_dimension, hidden_size},
                                    compiled.descriptor.activation_dtype,
                                    attention.value_weight);
        if (!status)
            return status.error();
        status = bind_linear_tensor(compiled.weights,
                                    layer_name + "attention.output.weight",
                                    {hidden_size, attention.head_count * attention.head_dimension},
                                    compiled.descriptor.activation_dtype,
                                    attention.output_weight);
        if (!status)
            return status.error();
        if (has_flag(attention.flags, AttentionBlockQueryKeyNorm))
        {
            status = assign_required_tensor(compiled.weights,
                                            layer_name + "attention.query_norm.weight",
                                            {attention.head_dimension},
                                            compiled.descriptor.activation_dtype,
                                            attention.query_norm_weight);
            if (!status)
                return status.error();
            status = assign_required_tensor(compiled.weights,
                                            layer_name + "attention.key_norm.weight",
                                            {attention.head_dimension},
                                            compiled.descriptor.activation_dtype,
                                            attention.key_norm_weight);
            if (!status)
                return status.error();
        }
        if (has_flag(attention.flags, AttentionBlockOutputGate))
        {
            status = bind_linear_tensor(compiled.weights,
                                        layer_name + "attention.output_gate.weight",
                                        {attention.head_count * attention.head_dimension, hidden_size},
                                        compiled.descriptor.activation_dtype,
                                        attention.output_gate_weight);
            if (!status)
                return status.error();
        }
    }
    const MoeDescriptor& moe = compiled.descriptor.layers[base_layer_index].moe;
    MoeBlockPlan& compiled_moe = layer_plan.moe;
    compiled_moe.pre_ffn_norm_weight = invalid_tensor_handle;
    compiled_moe.pre_ffn_norm_bias = invalid_tensor_handle;
    compiled_moe.router_bias = invalid_tensor_handle;
    compiled_moe.router_selection_bias = invalid_tensor_handle;
    compiled_moe.token_experts = invalid_tensor_handle;
    compiled_moe.experts.clear();
    compiled_moe.shared_expert = {};
    if (!gated_residual)
    {
        status = assign_required_tensor(compiled.weights,
                                        layer_name + "pre_ffn_norm.weight",
                                        {hidden_size},
                                        compiled.descriptor.activation_dtype,
                                        compiled_moe.pre_ffn_norm_weight);
        if (!status)
            return status.error();
    }
    status = bind_linear_tensor(compiled.weights,
                                layer_name + "router.weight",
                                {moe.expert_count, hidden_size},
                                compiled.descriptor.activation_dtype,
                                compiled_moe.router_weight);
    if (!status)
        return status.error();
    status = compile_shared_expert(compiled.weights, layer_name, compiled.descriptor, moe,
                                   compiled_moe.shared_expert);
    if (!status)
        return status.error();
    compiled_moe.shared_expert.residency_group = layer_plan.layer_id;
    if (has_flag(moe.flags, MoeDescriptorSharedExpertGate))
    {
        status = bind_linear_tensor(compiled.weights,
                                    layer_name + "shared_expert.router_gate.weight",
                                    {1, hidden_size},
                                    compiled.descriptor.activation_dtype,
                                    compiled_moe.shared_expert_gate_weight);
        if (!status)
            return status.error();
    }
    compiled_moe.experts.reserve(moe.expert_count);
    for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
    {
        ExpertPlan expert;
        expert.activation = moe.activation;
        // MTP draft Experts load one fused gate/up projection, so the plan layout
        // must describe fused rows even when the target layer keeps them separate.
        expert.layout = moe.layout == ExpertLayout::InterleavedGateUpDown
                            ? ExpertLayout::InterleavedGateUpDown
                            : ExpertLayout::PackedGateUpDown;
        expert.activation_limit = moe.activation_limit;
        const std::string prefix = speculative_expert_prefix(0, expert_id);
        status = bind_linear_tensor(compiled.weights,
                                    prefix + "gate_up.weight",
                                    {moe.intermediate_size * 2, hidden_size},
                                    moe.expert_weight_dtype,
                                    expert.gate_up_weight);
        if (!status)
            return status.error();
        if (is_qnk_dtype(compiled.weights.at(expert.gate_up_weight).dtype))
        {
            compiled.weights.at_mutable(expert.gate_up_weight).qnk_interleave_rows = expert.layout == ExpertLayout::InterleavedGateUpDown;
        }
        status = bind_linear_tensor(compiled.weights,
                                    prefix + "down.weight",
                                    {hidden_size, moe.intermediate_size},
                                    moe.expert_weight_dtype,
                                    expert.down_weight);
        if (!status)
            return status.error();
        // Draft Experts keep their gate/up fused into one resident matrix, so
        // they never use the deferred file-backed Expert path.
        status = finalize_expert(compiled.weights, expert, prefix, moe, false);
        if (!status)
            return status.error();
        compiled_moe.experts.push_back(std::move(expert));
    }
    return {};
}

Result<void> compile_speculative_model(CompiledModel& compiled,
                                       bool use_file_backed_experts)
{
    if (compiled.descriptor.speculative_layer_count == 0)
        return {};
    if (compiled.descriptor.speculative_kind == SpeculativeModelKind::Mtp)
    {
        (void)use_file_backed_experts;
        return compile_mtp_speculative_model(compiled);
    }
    if (compiled.descriptor.speculative_target_layer_ids.size() != compiled.descriptor.speculative_layer_count
        || compiled.descriptor.speculative_block_size == 0
        || compiled.descriptor.speculative_noise_token_id >= compiled.descriptor.vocabulary_size
        || compiled.descriptor.speculative_markov_rank == 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid speculative model configuration"};
    }

    SpeculativeModelPlan& speculative = compiled.speculative;
    speculative.kind = SpeculativeModelKind::DSpark;
    speculative.target_layer_ids = compiled.descriptor.speculative_target_layer_ids;
    speculative.block_size = compiled.descriptor.speculative_block_size;
    speculative.noise_token_id = compiled.descriptor.speculative_noise_token_id;
    speculative.markov_rank = compiled.descriptor.speculative_markov_rank;
    const uint32_t hidden_size = compiled.descriptor.hidden_size;
    const uint32_t multiplier = compiled.descriptor.hyper_connection_multiplier;
    const uint32_t hyper_columns = multiplier * hidden_size;
    Result<void> status = bind_linear_tensor(compiled.weights,
                                             "speculative.main_projection.weight",
                                             {hidden_size, hidden_size * static_cast<uint32_t>(speculative.target_layer_ids.size())},
                                             DType::Float8E4M3,
                                             speculative.main_projection_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights,
                                    "speculative.main_norm.weight",
                                    {hidden_size},
                                    compiled.descriptor.activation_dtype,
                                    speculative.main_norm_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights,
                                    "speculative.final_norm.weight",
                                    {hidden_size},
                                    compiled.descriptor.activation_dtype,
                                    speculative.final_norm_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(compiled.weights,
                                "speculative.hyper.head.function",
                                {multiplier, hyper_columns},
                                DType::Float32,
                                speculative.hyper_head_function);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights,
                                    "speculative.hyper.head.base",
                                    {multiplier},
                                    DType::Float32,
                                    speculative.hyper_head_base);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights,
                                    "speculative.hyper.head.scale",
                                    {1},
                                    DType::Float32,
                                    speculative.hyper_head_scale);
    if (!status)
        return status.error();
    status = bind_linear_tensor(compiled.weights,
                                "speculative.markov.embedding.weight",
                                {compiled.descriptor.vocabulary_size, speculative.markov_rank},
                                compiled.descriptor.activation_dtype,
                                speculative.markov_embedding_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(compiled.weights,
                                "speculative.markov.head.weight",
                                {compiled.descriptor.vocabulary_size, speculative.markov_rank},
                                compiled.descriptor.activation_dtype,
                                speculative.markov_head_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(compiled.weights,
                                "speculative.confidence.weight",
                                {1, hidden_size + speculative.markov_rank},
                                compiled.descriptor.activation_dtype,
                                speculative.confidence_weight);
    if (!status)
        return status.error();

    LayerDescriptor draft_layer = compiled.descriptor.layers.back();
    draft_layer.attention.compression_ratio = 0;
    draft_layer.moe.flags |= MoeDescriptorRouterBias;
    const uint32_t main_layer_count = static_cast<uint32_t>(compiled.descriptor.layers.size());
    speculative.net.layer_plans.reserve(compiled.descriptor.speculative_layer_count);
    for (uint32_t layer_id = 0; layer_id < compiled.descriptor.speculative_layer_count; ++layer_id)
    {
        const std::string layer_name = speculative_layer_prefix(layer_id);
        const MoeDescriptor& moe = draft_layer.moe;
        speculative.net.layer_plans.emplace_back();
        CompiledLayerPlan& layer_plan = speculative.net.layer_plans.back();
        layer_plan.layer_id = main_layer_count + layer_id;
        layer_plan.vulkan_device_index = compiled.opt.vulkan_device_index;
        layer_plan.attention.norm_epsilon = compiled.descriptor.norm_epsilon;
        layer_plan.attention.kv_cache_dtype = compiled.descriptor.kv_cache_dtype;
        layer_plan.moe.top_k = moe.top_k;
        layer_plan.moe.score_function = moe.score_function;
        layer_plan.moe.normalization = RouterNormalization::SelectedExperts;
        layer_plan.moe.routed_scaling_factor = moe.routed_scaling_factor;
        layer_plan.moe.jitter = moe.jitter;
        layer_plan.moe.has_shared_expert = true;

        const uint32_t mix_count = (2 + multiplier) * multiplier;
        status = bind_linear_tensor(compiled.weights,
                                    layer_name + "hyper.attention.function",
                                    {mix_count, hyper_columns},
                                    DType::Float32,
                                    layer_plan.hyper_connection.attention_function);
        if (!status)
            return status.error();
        status = assign_required_tensor(compiled.weights,
                                        layer_name + "hyper.attention.base",
                                        {mix_count},
                                        DType::Float32,
                                        layer_plan.hyper_connection.attention_base);
        if (!status)
            return status.error();
        status = assign_required_tensor(compiled.weights,
                                        layer_name + "hyper.attention.scale",
                                        {3},
                                        DType::Float32,
                                        layer_plan.hyper_connection.attention_scale);
        if (!status)
            return status.error();
        status = bind_linear_tensor(compiled.weights,
                                    layer_name + "hyper.ffn.function",
                                    {mix_count, hyper_columns},
                                    DType::Float32,
                                    layer_plan.hyper_connection.ffn_function);
        if (!status)
            return status.error();
        status = assign_required_tensor(compiled.weights,
                                        layer_name + "hyper.ffn.base",
                                        {mix_count},
                                        DType::Float32,
                                        layer_plan.hyper_connection.ffn_base);
        if (!status)
            return status.error();
        status = assign_required_tensor(compiled.weights,
                                        layer_name + "hyper.ffn.scale",
                                        {3},
                                        DType::Float32,
                                        layer_plan.hyper_connection.ffn_scale);
        if (!status)
            return status.error();

        status = compile_latent_attention(compiled.weights,
                                          layer_name,
                                          compiled.descriptor,
                                          draft_layer.attention,
                                          layer_plan.attention);
        if (!status)
            return status.error();
        status = assign_required_tensor(compiled.weights,
                                        layer_name + "pre_ffn_norm.weight",
                                        {hidden_size},
                                        compiled.descriptor.activation_dtype,
                                        layer_plan.moe.pre_ffn_norm_weight);
        if (!status)
            return status.error();
        status = bind_linear_tensor(compiled.weights,
                                    layer_name + "router.weight",
                                    {moe.expert_count, hidden_size},
                                    compiled.descriptor.activation_dtype,
                                    layer_plan.moe.router_weight);
        if (!status)
            return status.error();
        status = assign_required_tensor(compiled.weights,
                                        layer_name + "router.selection_bias",
                                        {moe.expert_count},
                                        DType::Float32,
                                        layer_plan.moe.router_selection_bias);
        if (!status)
            return status.error();
        status = compile_shared_expert(compiled.weights, layer_name, compiled.descriptor, moe,
                                       layer_plan.moe.shared_expert);
        if (!status)
            return status.error();
        layer_plan.moe.shared_expert.residency_group = layer_plan.layer_id;
        layer_plan.moe.experts.reserve(moe.expert_count);
        for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
        {
            ExpertPlan expert;
            expert.activation = moe.activation;
            expert.activation_limit = moe.activation_limit;
            const std::string prefix = speculative_expert_prefix(layer_id, expert_id);
            const bool fused = compiled.weights.find_handle(prefix + "gate_up.weight") != invalid_tensor_handle;
            expert.layout = fused ? ExpertLayout::InterleavedGateUpDown : ExpertLayout::GateUpDown;
            if (fused)
                status = bind_linear_tensor(compiled.weights, prefix + "gate_up.weight",
                                            {moe.intermediate_size * 2, hidden_size},
                                            moe.expert_weight_dtype, expert.gate_up_weight);
            else
            {
                status = bind_linear_tensor(compiled.weights, prefix + "gate.weight",
                                            {moe.intermediate_size, hidden_size},
                                            moe.expert_weight_dtype, expert.gate_weight);
                if (!status)
                    return status.error();
                status = bind_linear_tensor(compiled.weights, prefix + "up.weight",
                                            {moe.intermediate_size, hidden_size},
                                            moe.expert_weight_dtype, expert.up_weight);
            }
            if (!status)
                return status.error();
            if (fused && is_qnk_dtype(compiled.weights.at(expert.gate_up_weight).dtype))
            {
                compiled.weights.at_mutable(expert.gate_up_weight).qnk_interleave_rows = expert.layout == ExpertLayout::InterleavedGateUpDown;
            }
            status = bind_linear_tensor(compiled.weights, prefix + "down.weight",
                                        {hidden_size, moe.intermediate_size},
                                        moe.expert_weight_dtype, expert.down_weight);
            if (!status)
                return status.error();
            status = finalize_expert(compiled.weights, expert, prefix, moe, use_file_backed_experts);
            if (!status)
                return status.error();
            layer_plan.moe.experts.push_back(std::move(expert));
        }
    }
    return {};
}

} // namespace moe
} // namespace ncnn