#include "compiler_internal.h"

#include "kernels/attention.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <limits>
#include <string>

namespace ncnn {
namespace moe {

Result<void> compile_gated_residual_plan(const WeightStore& weights,
                                         const std::string& prefix,
                                         const MoeModelDescriptor& descriptor,
                                         bool with_injection,
                                         GatedResidualPlan& plan)
{
    const uint32_t expanded_size = descriptor.hyper_connection_multiplier * descriptor.hidden_size;
    Result<void> status = assign_required_tensor(weights, prefix + "norm.weight", {expanded_size},
                                                 descriptor.activation_dtype, plan.norm_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, prefix + "mix_down.weight",
                                {descriptor.hyper_connection_low_rank, expanded_size},
                                descriptor.activation_dtype, plan.mix_down_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, prefix + "mix_up.weight",
                                {expanded_size, descriptor.hyper_connection_low_rank},
                                descriptor.activation_dtype, plan.mix_up_weight);
    if (!status)
        return status.error();
    if (!with_injection)
        return {};
    return bind_linear_tensor(weights, prefix + "inject.weight",
                              {descriptor.hyper_connection_multiplier, expanded_size},
                              descriptor.activation_dtype, plan.inject_weight);
}

Result<void> compile_ple_plan(CompiledModel& compiled,
                              const std::string& layer_name,
                              const PleDescriptor& descriptor,
                              PleBlockPlan& plan)
{
    if (!descriptor.enabled())
        return {};
    if (descriptor.ngram_size < 2)
        return Error{ErrorCode::InvalidModel, "invalid PLE dimensions"};
    const uint32_t head_count = (descriptor.ngram_size - 1) * descriptor.heads_per_ngram;
    if (head_count == 0
        || descriptor.embedding_dimension != compiled.descriptor.hidden_size
        || descriptor.embedding_dimension % head_count != 0
        || descriptor.convolution_kernel_size == 0
        || descriptor.embedding_shard_count == 0
        || descriptor.embedding_row_count == 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid PLE dimensions"};
    }
    const uint32_t expanded_size = compiled.descriptor.hyper_connection_multiplier
                                   * compiled.descriptor.hidden_size;
    const uint32_t head_dimension = descriptor.embedding_dimension / head_count;
    Result<void> status = bind_linear_tensor(compiled.weights, layer_name + "ple.key.weight",
                                             {expanded_size, compiled.descriptor.hidden_size},
                                             compiled.descriptor.activation_dtype, plan.key_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(compiled.weights, layer_name + "ple.value.weight",
                                {compiled.descriptor.hidden_size, compiled.descriptor.hidden_size},
                                compiled.descriptor.activation_dtype, plan.value_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights, layer_name + "ple.key_norm.weight", {expanded_size},
                                    compiled.descriptor.activation_dtype, plan.key_norm_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights, layer_name + "ple.query_norm.weight", {expanded_size},
                                    compiled.descriptor.activation_dtype, plan.query_norm_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights, layer_name + "ple.convolution_norm.weight",
                                    {expanded_size}, compiled.descriptor.activation_dtype,
                                    plan.convolution_norm_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights, layer_name + "ple.convolution.weight",
                                    {expanded_size, 1, descriptor.convolution_kernel_size},
                                    compiled.descriptor.activation_dtype, plan.convolution_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights, layer_name + "ple.hash_multipliers",
                                    {descriptor.ngram_size}, DType::Int64, plan.hash_multipliers);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights, layer_name + "ple.head_vocabulary_sizes",
                                    {head_count}, DType::Int64, plan.head_vocabulary_sizes);
    if (!status)
        return status.error();
    status = assign_required_tensor(compiled.weights, layer_name + "ple.head_offsets",
                                    {head_count}, DType::Int64, plan.head_offsets);
    if (!status)
        return status.error();

    uint64_t embedding_rows = 0;
    plan.embedding_shards.reserve(descriptor.embedding_shard_count);
    for (uint32_t shard = 0; shard < descriptor.embedding_shard_count; ++shard)
    {
        const std::string name = layer_name + "ple.embedding_shard." + std::to_string(shard);
        const TensorHandle handle = compiled.weights.find_handle(name);
        if (handle == invalid_tensor_handle)
            return Error{ErrorCode::InvalidModel, "missing tensor: " + name};
        const TensorData& tensor = compiled.weights.at(handle);
        if (tensor.shape.size() != 2 || tensor.shape[0] == 0
            || tensor.shape[1] != head_dimension)
        {
            return Error{ErrorCode::InvalidModel, "invalid PLE embedding shard: " + name};
        }
        auto valid_shard = require_linear_tensor(compiled.weights, name,
                                                 {tensor.shape[0], head_dimension}, compiled.descriptor.activation_dtype);
        if (!valid_shard)
            return valid_shard.error();
        if (tensor.shape[0] > std::numeric_limits<uint64_t>::max() - embedding_rows)
            return Error{ErrorCode::InvalidModel, "PLE embedding row count overflows"};
        embedding_rows += tensor.shape[0];
        plan.embedding_shards.push_back(handle);
        plan.shard_ends.push_back(embedding_rows);
    }
    if (embedding_rows != descriptor.embedding_row_count)
        return Error{ErrorCode::InvalidModel, "PLE embedding shard rows do not match the model configuration"};

    const Span<const int64_t> vocabulary_sizes = compiled.weights.at(plan.head_vocabulary_sizes).int64_values();
    const Span<const int64_t> offsets = compiled.weights.at(plan.head_offsets).int64_values();
    uint64_t required_rows = 0;
    for (uint32_t head = 0; head < head_count; ++head)
    {
        if (vocabulary_sizes[head] <= 0 || offsets[head] < 0
            || static_cast<uint64_t>(offsets[head]) != required_rows)
        {
            return Error{ErrorCode::InvalidModel, "invalid PLE embedding metadata"};
        }
        const uint64_t size = static_cast<uint64_t>(vocabulary_sizes[head]);
        if (size > std::numeric_limits<uint64_t>::max() - required_rows)
            return Error{ErrorCode::InvalidModel, "PLE embedding metadata overflows"};
        required_rows += size;
    }
    if (required_rows > embedding_rows)
        return Error{ErrorCode::InvalidModel, "PLE embedding metadata exceeds the embedding table"};
    plan.embedding_dimension = descriptor.embedding_dimension;
    plan.convolution_kernel_size = descriptor.convolution_kernel_size;
    plan.ngram_size = descriptor.ngram_size;
    plan.heads_per_ngram = descriptor.heads_per_ngram;
    plan.eos_token_id = descriptor.eos_token_id;

    return {};
}

Result<void> compile_latent_attention(const WeightStore& weights,
                                      const std::string& layer_name,
                                      const MoeModelDescriptor& descriptor,
                                      const AttentionDescriptor& attention,
                                      AttentionBlockPlan& plan)
{
    const bool latent_value = has_flag(attention.flags, AttentionDescriptorLatentValue);
    const uint32_t kv_width = latent_value
                                  ? attention.kv_lora_rank + attention.qk_rope_head_dimension
                                  : attention.head_dimension;
    if (attention.query_lora_rank == 0
        || attention.head_count == 0
        || attention.head_dimension == 0
        || attention.qk_rope_head_dimension == 0
        || attention.qk_rope_head_dimension > attention.head_dimension)
        return Error{ErrorCode::InvalidModel, "invalid multi-head latent attention dimensions"};
    if (latent_value)
    {
        if (attention.qk_nope_head_dimension == 0
            || attention.qk_nope_head_dimension + attention.qk_rope_head_dimension != attention.head_dimension
            || attention.kv_lora_rank == 0
            || attention.value_head_dimension == 0
            || attention.kv_head_count != attention.head_count
            || attention.output_group_count != attention.head_count
            || attention.output_lora_rank != attention.value_head_dimension
            || attention.compression_ratio != 0)
            return Error{ErrorCode::InvalidModel, "invalid expanded-value latent attention dimensions"};
    }
    else if (attention.qk_rope_head_dimension == attention.head_dimension
             || attention.output_group_count == 0
             || attention.head_count % attention.output_group_count != 0
             || attention.output_lora_rank == 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid multi-head latent attention dimensions"};
    }
    if (!latent_value
        && attention.compression_ratio != 0 && attention.compression_ratio != 4 && attention.compression_ratio != 128)
        return Error{ErrorCode::UnsupportedModel, "compressed latent attention only supports ratios 4 and 128"};

    plan.kind = AttentionKind::MultiHeadLatent;
    if (latent_value)
    {
        plan.flags |= AttentionBlockLatentValue;
        if (has_flag(attention.flags, AttentionDescriptorOutputGate))
            plan.flags |= AttentionBlockOutputGate;
    }
    else
        plan.flags |= AttentionBlockSink | AttentionBlockQueryKeyNorm;
    plan.head_count = attention.head_count;
    plan.kv_head_count = attention.kv_head_count;
    plan.qk_head_dimension = attention.head_dimension;
    plan.head_dimension = latent_value ? attention.kv_lora_rank + attention.qk_rope_head_dimension
                                       : attention.head_dimension;
    plan.value_head_dimension = latent_value ? attention.value_head_dimension : attention.head_dimension;
    plan.kv_lora_rank = latent_value ? attention.kv_lora_rank : 0;
    plan.qk_nope_head_dimension = latent_value ? attention.qk_nope_head_dimension : 0;
    plan.sliding_window = latent_value ? 0 : attention.sliding_window;
    plan.initial_context_length = attention.initial_context_length;
    plan.query_lora_rank = attention.query_lora_rank;
    plan.rope_head_dimension = attention.qk_rope_head_dimension;
    plan.output_lora_rank = attention.output_lora_rank;
    plan.output_group_count = attention.output_group_count;
    plan.compression_ratio = attention.compression_ratio;
    plan.index_head_count = attention.index_head_count;
    plan.index_head_dimension = attention.index_head_dimension;
    plan.index_top_k = attention.index_top_k;
    plan.rope_theta = attention.rope_theta;
    plan.compressed_rope_theta = attention.compressed_rope_theta;
    plan.rope_scaling_factor = attention.rope_scaling_factor;
    plan.rope_ntk_alpha = attention.rope_ntk_alpha;
    plan.rope_ntk_beta = attention.rope_ntk_beta;

    Result<void> status = assign_required_tensor(weights, layer_name + "pre_attention_norm.weight", {descriptor.hidden_size}, descriptor.activation_dtype, plan.pre_attention_norm_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.query_a.weight", {attention.query_lora_rank, descriptor.hidden_size}, attention.projection_weight_dtype, plan.query_a_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(weights, layer_name + "attention.query_norm.weight", {attention.query_lora_rank}, descriptor.activation_dtype, plan.query_norm_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.query_b.weight", {attention.head_count * attention.head_dimension, attention.query_lora_rank}, attention.projection_weight_dtype, plan.query_b_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.key_value.weight", {kv_width, descriptor.hidden_size}, attention.projection_weight_dtype, plan.key_value_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(weights, layer_name + "attention.key_value_norm.weight", {latent_value ? attention.kv_lora_rank : attention.head_dimension}, descriptor.activation_dtype, plan.key_value_norm_weight);
    if (!status)
        return status.error();
    if (latent_value)
    {
        status = bind_linear_tensor(weights, layer_name + "attention.query_b_absorbed.weight", {attention.head_count * plan.head_dimension, attention.query_lora_rank}, attention.projection_weight_dtype, plan.query_b_absorbed_weight);
        if (!status)
            return status.error();
        status = bind_linear_tensor(weights, layer_name + "attention.key_value_b.weight", {attention.head_count * (attention.qk_nope_head_dimension + attention.value_head_dimension), attention.kv_lora_rank}, attention.projection_weight_dtype, plan.key_value_b_weight);
        if (!status)
            return status.error();
        status = bind_linear_tensor(weights, layer_name + "attention.output_a.weight", {attention.output_group_count * attention.output_lora_rank, plan.head_dimension}, attention.projection_weight_dtype, plan.output_a_weight);
        if (!status)
            return status.error();
        status = bind_linear_tensor(weights, layer_name + "attention.output.weight", {descriptor.hidden_size, attention.head_count * attention.value_head_dimension}, attention.projection_weight_dtype, plan.output_b_weight);
        if (!status)
            return status.error();
        if (!has_flag(attention.flags, AttentionDescriptorOutputGate))
            return {};
        return bind_linear_tensor(weights, layer_name + "attention.output_gate.weight", {attention.head_count, descriptor.hidden_size}, descriptor.activation_dtype, plan.output_gate_weight);
    }
    status = assign_required_tensor(weights, layer_name + "attention.sinks", {attention.head_count}, DType::Float32, plan.sinks);
    if (!status)
        return status.error();
    const uint32_t group_input = attention.head_count * attention.head_dimension / attention.output_group_count;
    status = bind_linear_tensor(weights, layer_name + "attention.output_a.weight", {attention.output_group_count * attention.output_lora_rank, group_input}, attention.projection_weight_dtype, plan.output_a_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.output_b.weight", {descriptor.hidden_size, attention.output_group_count * attention.output_lora_rank}, attention.projection_weight_dtype, plan.output_b_weight);
    if (!status)
        return status.error();

    if (attention.compression_ratio == 0)
        return {};

    const uint32_t compressor_multiplier = attention.compression_ratio == 4 ? 2 : 1;
    status = assign_required_tensor(weights, layer_name + "attention.compressor.position", {attention.compression_ratio, compressor_multiplier * attention.head_dimension}, DType::Float32, plan.compressor_position);
    if (!status)
        return status.error();
    status = assign_required_tensor(weights, layer_name + "attention.compressor.norm.weight", {attention.head_dimension}, descriptor.activation_dtype, plan.compressor_norm_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.compressor.key_value.weight", {compressor_multiplier * attention.head_dimension, descriptor.hidden_size}, descriptor.activation_dtype, plan.compressor_key_value_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.compressor.gate.weight", {compressor_multiplier * attention.head_dimension, descriptor.hidden_size}, descriptor.activation_dtype, plan.compressor_gate_weight);
    if (!status)
        return status.error();

    if (attention.compression_ratio != 4)
        return {};
    if (attention.index_head_count == 0 || attention.index_head_dimension == 0 || attention.index_top_k == 0)
        return Error{ErrorCode::InvalidModel, "ratio-4 compressed attention requires an indexer"};
    status = assign_required_tensor(weights, layer_name + "attention.indexer.compressor.position", {attention.compression_ratio, 2 * attention.index_head_dimension}, DType::Float32, plan.indexer_compressor_position);
    if (!status)
        return status.error();
    status = assign_required_tensor(weights, layer_name + "attention.indexer.compressor.norm.weight", {attention.index_head_dimension}, descriptor.activation_dtype, plan.indexer_compressor_norm_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.indexer.compressor.key_value.weight", {2 * attention.index_head_dimension, descriptor.hidden_size}, descriptor.activation_dtype, plan.indexer_compressor_key_value_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.indexer.compressor.gate.weight", {2 * attention.index_head_dimension, descriptor.hidden_size}, descriptor.activation_dtype, plan.indexer_compressor_gate_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights, layer_name + "attention.indexer.query.weight", {attention.index_head_count * attention.index_head_dimension, attention.query_lora_rank}, attention.projection_weight_dtype, plan.indexer_query_weight);
    if (!status)
        return status.error();
    return bind_linear_tensor(weights, layer_name + "attention.indexer.weights.weight", {attention.index_head_count, descriptor.hidden_size}, descriptor.activation_dtype, plan.indexer_weights_weight);
}

Result<void> compile_gated_delta_attention(const WeightStore& weights,
                                           const std::string& layer_name,
                                           const MoeModelDescriptor& descriptor,
                                           const AttentionDescriptor& attention,
                                           AttentionBlockPlan& plan)
{
    if (attention.head_count == 0
        || attention.kv_head_count == 0
        || attention.head_count % attention.kv_head_count != 0
        || attention.head_dimension == 0
        || attention.value_head_dimension == 0
        || attention.convolution_kernel_size == 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid gated DeltaNet dimensions"};
    }

    plan.kind = AttentionKind::GatedDeltaNet;
    if (descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
        plan.flags |= AttentionBlockExternalResidual;
    if (has_flag(attention.flags, AttentionDescriptorSigmoidGate))
        plan.flags |= AttentionBlockSigmoidGate;
    const bool bounded_gate = has_flag(attention.flags, AttentionDescriptorDeltaGate);
    if (bounded_gate)
    {
        plan.flags |= AttentionBlockDeltaGate;
        plan.delta_gate_channels = attention.head_dimension;
        plan.delta_lower_bound = attention.delta_lower_bound;
    }
    plan.head_count = attention.head_count;
    plan.kv_head_count = attention.kv_head_count;
    plan.head_dimension = attention.head_dimension;
    plan.value_head_dimension = attention.value_head_dimension;
    plan.convolution_kernel_size = attention.convolution_kernel_size;
    plan.norm_weight_offset = descriptor.norm_weight_offset;

    const uint32_t key_size = attention.kv_head_count * attention.head_dimension;
    const uint32_t value_size = attention.head_count * attention.value_head_dimension;
    const uint32_t convolution_size = key_size * 2 + value_size;
    const uint32_t gate_size = attention.head_count * plan.delta_gate_channels;
    Result<void> status;
    if (descriptor.hyper_connection_kind != HyperConnectionKind::GatedResidual)
    {
        status = assign_required_tensor(weights,
                                        layer_name + "pre_attention_norm.weight",
                                        {descriptor.hidden_size},
                                        descriptor.activation_dtype,
                                        plan.pre_attention_norm_weight);
        if (!status)
            return status.error();
    }
    status = bind_linear_tensor(weights,
                                layer_name + "attention.delta.qkv.weight",
                                {convolution_size, descriptor.hidden_size},
                                descriptor.activation_dtype,
                                plan.delta_qkv_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights,
                                layer_name + "attention.delta.z.weight",
                                {value_size, descriptor.hidden_size},
                                descriptor.activation_dtype,
                                plan.delta_z_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights,
                                layer_name + "attention.delta.beta.weight",
                                {attention.head_count, descriptor.hidden_size},
                                descriptor.activation_dtype,
                                plan.delta_beta_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights,
                                layer_name + "attention.delta.alpha.weight",
                                {gate_size, descriptor.hidden_size},
                                descriptor.activation_dtype,
                                plan.delta_alpha_weight);
    if (!status)
        return status.error();
    status = assign_required_tensor(weights,
                                    layer_name + "attention.delta.convolution.weight",
                                    {convolution_size, 1, attention.convolution_kernel_size},
                                    descriptor.activation_dtype,
                                    plan.delta_convolution_weight);
    if (!status)
        return status.error();
    // Gate scalars and the head norm stay FP32 in some checkpoints.
    status = bind_linear_tensor(weights,
                                layer_name + "attention.delta.time_bias",
                                {gate_size},
                                descriptor.activation_dtype,
                                plan.delta_time_bias);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights,
                                layer_name + "attention.delta.decay_log",
                                {attention.head_count},
                                descriptor.activation_dtype,
                                plan.delta_decay_log);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights,
                                layer_name + "attention.delta.norm.weight",
                                {attention.value_head_dimension},
                                descriptor.activation_dtype,
                                plan.delta_norm_weight);
    if (!status)
        return status.error();
    return bind_linear_tensor(weights,
                              layer_name + "attention.output.weight",
                              {descriptor.hidden_size, value_size},
                              descriptor.activation_dtype,
                              plan.output_weight);
}

static Result<void> assign_float_parameter(const WeightStore& weights,
                                           const std::string& name,
                                           std::initializer_list<uint32_t> shape,
                                           DType preferred_dtype,
                                           TensorHandle& destination)
{
    const TensorHandle handle = weights.find_handle(name);
    if (handle != invalid_tensor_handle)
    {
        const DType stored_dtype = weights.at(handle).dtype;
        if (stored_dtype == DType::Float32 || stored_dtype == DType::BFloat16)
            preferred_dtype = stored_dtype;
    }
    return assign_required_tensor(weights, name, shape, preferred_dtype, destination);
}

Result<void> compile_mamba2(const WeightStore& weights,
                            const std::string& layer_name,
                            const MoeModelDescriptor& descriptor,
                            const AttentionDescriptor& attention,
                            AttentionBlockPlan& plan)
{
    const Mamba2PlanSize mamba_size = mamba2_plan_size(attention.head_count,
                                                       attention.kv_head_count,
                                                       attention.head_dimension,
                                                       attention.value_head_dimension);
    plan.kind = AttentionKind::Mamba2;
    plan.head_count = attention.head_count;
    plan.kv_head_count = attention.kv_head_count;
    plan.head_dimension = attention.head_dimension;
    plan.value_head_dimension = attention.value_head_dimension;
    plan.convolution_kernel_size = attention.convolution_kernel_size;
    plan.mamba_dt_min = attention.dt_min;
    plan.mamba_dt_max = attention.dt_max;

    Result<void> status = assign_required_tensor(weights,
                                                 layer_name + "pre_attention_norm.weight",
                                                 {descriptor.hidden_size},
                                                 descriptor.activation_dtype,
                                                 plan.pre_attention_norm_weight);
    if (!status)
        return status.error();
    status = bind_linear_tensor(weights,
                                layer_name + "attention.mamba.in_proj.weight",
                                {mamba_size.in_proj_rows, descriptor.hidden_size},
                                attention.projection_weight_dtype,
                                plan.mamba_in_proj_weight);
    if (!status)
        return status.error();
    status = assign_float_parameter(weights,
                                    layer_name + "attention.mamba.conv.weight",
                                    {mamba_size.conv, attention.convolution_kernel_size},
                                    descriptor.activation_dtype,
                                    plan.mamba_conv_weight);
    if (!status)
        return status.error();
    if (weights.find_handle(layer_name + "attention.mamba.conv.bias") != invalid_tensor_handle)
    {
        status = assign_float_parameter(weights,
                                        layer_name + "attention.mamba.conv.bias",
                                        {mamba_size.conv},
                                        descriptor.activation_dtype,
                                        plan.mamba_conv_bias);
        if (!status)
            return status.error();
    }
    status = assign_float_parameter(weights,
                                    layer_name + "attention.mamba.a_log",
                                    {attention.head_count},
                                    DType::Float32,
                                    plan.mamba_a_log);
    if (!status)
        return status.error();
    status = assign_float_parameter(weights,
                                    layer_name + "attention.mamba.d",
                                    {attention.head_count},
                                    DType::Float32,
                                    plan.mamba_d);
    if (!status)
        return status.error();
    status = assign_float_parameter(weights,
                                    layer_name + "attention.mamba.dt_bias",
                                    {attention.head_count},
                                    DType::Float32,
                                    plan.mamba_dt_bias);
    if (!status)
        return status.error();
    status = assign_float_parameter(weights,
                                    layer_name + "attention.mamba.norm.weight",
                                    {mamba_size.inner},
                                    descriptor.activation_dtype,
                                    plan.mamba_norm_weight);
    if (!status)
        return status.error();
    return bind_linear_tensor(weights,
                              layer_name + "attention.output.weight",
                              {descriptor.hidden_size, mamba_size.inner},
                              attention.projection_weight_dtype,
                              plan.output_weight);
}

Result<void> compile_standard_attention(const WeightStore& weights, const std::string& layer_name,
                                        const MoeModelDescriptor& descriptor, const LayerDescriptor& layer,
                                        AttentionBlockPlan& plan)
{
    const AttentionDescriptor& attention = layer.attention;
    plan.kind = AttentionKind::Standard;
    plan.head_count = attention.head_count;
    plan.kv_head_count = attention.kv_head_count;
    plan.head_dimension = attention.head_dimension;
    plan.rope_head_dimension = attention.qk_rope_head_dimension;
    plan.rope_active = attention.rope_active;
    plan.sliding_window = attention.sliding_window;
    plan.initial_context_length = attention.initial_context_length;
    plan.rope_theta = attention.rope_theta;
    plan.rope_scaling_factor = attention.rope_scaling_factor;
    plan.rope_ntk_alpha = attention.rope_ntk_alpha;
    plan.rope_ntk_beta = attention.rope_ntk_beta;
    plan.attn_scale = attention.attn_scale;
    plan.mrope_section[0] = attention.mrope_section[0];
    plan.mrope_section[1] = attention.mrope_section[1];
    plan.mrope_section[2] = attention.mrope_section[2];
    plan.mrope_interleaved = attention.mrope_interleaved;
    plan.norm_weight_offset = descriptor.norm_weight_offset;
    if (has_flag(attention.flags, AttentionDescriptorMrope))
        plan.flags |= AttentionBlockMrope;
    if (has_flag(attention.flags, AttentionDescriptorSinks))
        plan.flags |= AttentionBlockSink;
    if (has_flag(attention.flags, AttentionDescriptorQueryKeyNorm))
        plan.flags |= AttentionBlockQueryKeyNorm;
    if (has_flag(attention.flags, AttentionDescriptorOutputGate))
        plan.flags |= AttentionBlockOutputGate;
    if (has_flag(attention.flags, AttentionDescriptorNoRope))
        plan.flags |= AttentionBlockNoRope;
    if (has_flag(attention.flags, AttentionDescriptorQsa))
    {
        plan.flags |= AttentionBlockQsa;
        plan.index_head_count = attention.index_head_count;
        plan.index_head_dimension = attention.index_head_dimension;
        plan.index_top_k = attention.index_top_k;
        plan.compression_ratio = attention.compression_ratio;
    }
    if (descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
        plan.flags |= AttentionBlockExternalResidual;
    if (plan.rope_head_dimension != 0
        && (plan.rope_head_dimension > plan.head_dimension
            || plan.rope_head_dimension % 2 != 0))
    {
        return Error{ErrorCode::InvalidModel, "invalid partial rotary dimension"};
    }
    if (has_flag(plan.flags, AttentionBlockMrope))
    {
        const uint32_t rope_half = (plan.rope_active != 0 ? plan.rope_active : plan.rope_head_dimension) / 2;
        const uint32_t section_sum = plan.mrope_section[0] + plan.mrope_section[1] + plan.mrope_section[2];
        if (plan.rope_head_dimension == 0 || rope_half == 0 || section_sum != rope_half)
            return Error{ErrorCode::InvalidModel, "invalid mRoPE sections"};
    }
    if (has_flag(plan.flags, AttentionBlockQsa))
    {
        if (attention.sliding_window != 0)
        {
            return Error{
                ErrorCode::UnsupportedModel,
                "QSA attention does not support a sliding-window KV cache"};
        }
        if (attention.index_head_count == 0
            || attention.index_head_dimension == 0
            || attention.index_top_k == 0
            || attention.index_token_budget == 0
            || attention.compression_ratio == 0
            || plan.rope_head_dimension > attention.index_head_dimension
            || attention.index_token_budget % attention.compression_ratio != 0
            || attention.index_top_k
                   != attention.index_token_budget / attention.compression_ratio)
        {
            return Error{ErrorCode::InvalidModel, "invalid QSA indexer dimensions"};
        }
    }

    const uint32_t query_size = attention.head_count * attention.head_dimension;
    const uint32_t key_value_size = attention.kv_head_count * attention.head_dimension;
    Result<void> ret;
    if (layer.pre_attention_norm == NormType::RmsNorm)
    {
        ret = assign_required_tensor(weights, layer_name + "pre_attention_norm.weight", {descriptor.hidden_size}, descriptor.activation_dtype, plan.pre_attention_norm_weight);
        if (!ret)
            return ret.error();
    }
    else if (layer.pre_attention_norm == NormType::LayerNorm)
    {
        ret = assign_required_tensor(weights, layer_name + "pre_attention_norm.weight", {descriptor.hidden_size}, descriptor.activation_dtype, plan.pre_attention_norm_weight);
        if (!ret)
            return ret.error();
        ret = assign_required_tensor(weights, layer_name + "pre_attention_norm.bias", {descriptor.hidden_size}, descriptor.activation_dtype, plan.pre_attention_norm_bias);
        if (!ret)
            return ret.error();
    }
    ret = bind_linear_tensor(weights, layer_name + "attention.query.weight", {query_size, descriptor.hidden_size}, descriptor.activation_dtype, plan.query_weight);
    if (!ret)
        return ret.error();
    if (has_flag(attention.flags, AttentionDescriptorBias))
    {
        ret = assign_required_tensor(weights, layer_name + "attention.query.bias", {query_size}, descriptor.activation_dtype, plan.query_bias);
        if (!ret)
            return ret.error();
    }
    if (has_flag(plan.flags, AttentionBlockQueryKeyNorm))
    {
        ret = assign_required_tensor(weights, layer_name + "attention.query_norm.weight", {attention.head_dimension}, descriptor.activation_dtype, plan.query_norm_weight);
        if (!ret)
            return ret.error();
    }
    ret = bind_linear_tensor(weights, layer_name + "attention.key.weight", {key_value_size, descriptor.hidden_size}, descriptor.activation_dtype, plan.key_weight);
    if (!ret)
        return ret.error();
    if (has_flag(attention.flags, AttentionDescriptorBias))
    {
        ret = assign_required_tensor(weights, layer_name + "attention.key.bias", {key_value_size}, descriptor.activation_dtype, plan.key_bias);
        if (!ret)
            return ret.error();
    }
    if (has_flag(plan.flags, AttentionBlockQueryKeyNorm))
    {
        ret = assign_required_tensor(weights, layer_name + "attention.key_norm.weight", {attention.head_dimension}, descriptor.activation_dtype, plan.key_norm_weight);
        if (!ret)
            return ret.error();
    }
    ret = bind_linear_tensor(weights, layer_name + "attention.value.weight", {key_value_size, descriptor.hidden_size}, descriptor.activation_dtype, plan.value_weight);
    if (!ret)
        return ret.error();
    if (has_flag(attention.flags, AttentionDescriptorValueNorm))
    {
        plan.flags |= AttentionBlockValueNorm;
        ret = assign_required_tensor(weights, layer_name + "attention.value_norm.weight", {attention.head_dimension}, descriptor.activation_dtype, plan.v_norm);
        if (!ret)
            return ret.error();
    }
    if (has_flag(attention.flags, AttentionDescriptorPostNorm))
    {
        plan.flags |= AttentionBlockPostNorm;
        ret = assign_required_tensor(weights, layer_name + "post_attention_norm.weight", {descriptor.hidden_size}, descriptor.activation_dtype, plan.attn_post_norm);
        if (!ret)
            return ret.error();
    }
    if (has_flag(attention.flags, AttentionDescriptorBias))
    {
        ret = assign_required_tensor(weights, layer_name + "attention.value.bias", {key_value_size}, descriptor.activation_dtype, plan.value_bias);
        if (!ret)
            return ret.error();
    }
    ret = bind_linear_tensor(weights, layer_name + "attention.output.weight", {descriptor.hidden_size, query_size}, descriptor.activation_dtype, plan.output_weight);
    if (!ret)
        return ret.error();
    if (has_flag(attention.flags, AttentionDescriptorBias))
    {
        ret = assign_required_tensor(weights, layer_name + "attention.output.bias", {descriptor.hidden_size}, descriptor.activation_dtype, plan.output_bias);
        if (!ret)
            return ret.error();
    }
    if (has_flag(plan.flags, AttentionBlockOutputGate))
    {
        ret = bind_linear_tensor(weights, layer_name + "attention.output_gate.weight", {query_size, descriptor.hidden_size}, descriptor.activation_dtype, plan.output_gate_weight);
        if (!ret)
            return ret.error();
    }
    if (has_flag(plan.flags, AttentionBlockQsa))
    {
        ret = bind_linear_tensor(weights,
                                 layer_name + "attention.qsa.query_key.weight",
                                 {(attention.index_head_count + 1) * attention.index_head_dimension,
                                  descriptor.hidden_size},
                                 descriptor.activation_dtype, plan.qsa_query_key_weight);
        if (!ret)
            return ret.error();
        ret = assign_required_tensor(weights, layer_name + "attention.qsa.query_norm.weight", {attention.index_head_dimension}, descriptor.activation_dtype, plan.qsa_query_norm_weight);
        if (!ret)
            return ret.error();
        ret = assign_required_tensor(weights, layer_name + "attention.qsa.key_norm.weight", {attention.index_head_dimension}, descriptor.activation_dtype, plan.qsa_key_norm_weight);
        if (!ret)
            return ret.error();
    }
    if (has_flag(plan.flags, AttentionBlockSink))
    {
        ret = assign_required_tensor(weights, layer_name + "attention.sinks", {attention.head_count}, descriptor.activation_dtype, plan.sinks);
        if (!ret)
            return ret.error();
    }
    build_rope_plan(plan);
    return {};
}

} // namespace moe
} // namespace ncnn