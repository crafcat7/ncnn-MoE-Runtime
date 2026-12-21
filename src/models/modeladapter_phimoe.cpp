#include "modeladapter_phimoe.h"

#include "json.h"
#include "modeladapter.h"
#include "safetensors.h"
#include "tensornames.h"

#include <utility>

namespace ncnn {
namespace moe {

bool PhiMoeModelAdapter::can_load(const ModelManifest& manifest) const
{
    return manifest.model_type == "phimoe";
}

Result<MoeModelDescriptor> PhiMoeModelAdapter::parse_model(const ModelPackage& package) const
{
    if (!can_load(package.manifest))
        return Error{ErrorCode::UnsupportedModel, "unsupported Phi model_type: " + package.manifest.model_type};

    const std::string& json = package.manifest.raw_json;
    MoeModelDescriptor descriptor;
    descriptor.model_type = package.manifest.model_type;
    auto layer_count = read_dimensions(json, descriptor, "PhiMoE ", "intermediate_size", "num_local_experts");
    if (!layer_count)
        return layer_count.error();
    auto maximum_context = read_manifest_uint32(json, "max_position_embeddings", "PhiMoE ");
    if (!maximum_context)
        return maximum_context.error();
    auto norm_epsilon = read_manifest_float(json, "rms_norm_eps", "PhiMoE ");
    if (!norm_epsilon)
        return norm_epsilon.error();
    auto rope_theta = read_manifest_float(json, "rope_theta", "PhiMoE ");
    if (!rope_theta)
        return rope_theta.error();
    auto activation = read_manifest_string(json, "hidden_act", "PhiMoE ");
    if (!activation)
        return activation.error();
    auto activation_dtype = read_manifest_string(json, find_manifest_member(json, "dtype") ? "dtype" : "torch_dtype", "PhiMoE ");
    if (!activation_dtype)
        return activation_dtype.error();
    auto attention_bias = read_manifest_bool(json, "attention_bias", "PhiMoE ");
    if (!attention_bias)
        return attention_bias.error();

    if (descriptor.kv_head_count == 0
        || descriptor.attention_head_count % descriptor.kv_head_count != 0
        || descriptor.head_dimension == 0
        || descriptor.head_dimension % 2 != 0
        || activation.value() != "silu"
        || (activation_dtype.value() != "bfloat16" && activation_dtype.value() != "float16")
        || !attention_bias.value())
    {
        return Error{ErrorCode::InvalidModel, "unsupported PhiMoE architectural dimensions"};
    }

    AttentionDescriptor attention;
    attention.kind = AttentionKind::Standard;
    attention.head_count = descriptor.attention_head_count;
    attention.kv_head_count = descriptor.kv_head_count;
    attention.head_dimension = descriptor.head_dimension;
    attention.qk_rope_head_dimension = descriptor.head_dimension;
    attention.value_head_dimension = descriptor.head_dimension;
    // The official PhiMoE eager/SDPA attention is full causal attention.
    // Sliding window is only active in the FlashAttention path, so keep the
    // runtime cache full length.
    attention.sliding_window = 0;
    attention.initial_context_length = maximum_context.value();
    attention.max_context_length = maximum_context.value();
    attention.rope_theta = rope_theta.value();
    attention.flags = AttentionDescriptorBias;

    MoeDescriptor moe;
    moe.expert_count = descriptor.expert_count;
    moe.top_k = descriptor.experts_per_token;
    moe.intermediate_size = descriptor.intermediate_size;
    moe.score_function = RouterScoreFunction::SparseMixer;
    moe.jitter = optional_manifest_float(json, "router_jitter_noise", 0.01f);
    moe.normalization = RouterNormalization::SelectedExperts;
    moe.activation = ExpertActivation::Silu;
    moe.layout = ExpertLayout::GateUpDown;
    moe.expert_weight_dtype = DType::BFloat16;

    descriptor.norm_epsilon = norm_epsilon.value();
    descriptor.norm_weight_offset = 0.0f;
    descriptor.final_norm = NormType::LayerNorm;
    descriptor.layers.resize(layer_count.value());
    for (uint32_t layer_id = 0; layer_id < layer_count.value(); ++layer_id)
    {
        LayerDescriptor& layer = descriptor.layers[layer_id];
        layer.pre_attention_norm = NormType::LayerNorm;
        layer.pre_ffn_norm = NormType::LayerNorm;
        layer.attention = attention;
        layer.moe = moe;
    }
    return descriptor;
}

Result<WeightMapping> PhiMoeModelAdapter::map_weights(const ModelPackage& package, const MoeModelDescriptor& descriptor) const
{
    if (descriptor.model_type != "phimoe")
        return Error{ErrorCode::UnsupportedModel, "unsupported Phi model_type: " + descriptor.model_type};
    auto opened = open_weights(package);
    if (!opened)
        return opened.error();
    const SafetensorsArchive& archive = *opened.value();
    WeightMapping mapping;
    uint32_t expert_load_flags = 0;
    if (has_flag(package.flags, ModelPackageDeferMxfp4Experts))
        expert_load_flags |= SafetensorLoadDeferMxfp4Data;

    auto status = add_tensor(mapping,
                             archive,
                             "token_embedding.weight",
                             "model.embed_tokens.weight");
    if (!status)
        return status.error();
    status = add_tensor(mapping,
                        archive,
                        "final_norm.weight",
                        "model.norm.weight");
    if (!status)
        return status.error();
    status = add_tensor(mapping,
                        archive,
                        "final_norm.bias",
                        "model.norm.bias");
    if (!status)
        return status.error();
    status = add_tensor(mapping, archive, "lm_head.weight", "lm_head.weight");
    if (!status)
        return status.error();
    if (archive.contains_tensor("lm_head.bias"))
    {
        status = add_tensor(mapping, archive, "lm_head.bias", "lm_head.bias");
        if (!status)
            return status.error();
    }

    for (uint32_t layer_id = 0; layer_id < descriptor.layers.size(); ++layer_id)
    {
        const std::string source = "model.layers." + std::to_string(layer_id) + ".";
        const std::string target = layer_prefix(layer_id);
        const std::pair<const char*, const char*> layer_tensors[] = {
            {"pre_attention_norm.weight", "input_layernorm.weight"},
            {"pre_attention_norm.bias", "input_layernorm.bias"},
            {"attention.query.weight", "self_attn.q_proj.weight"},
            {"attention.query.bias", "self_attn.q_proj.bias"},
            {"attention.key.weight", "self_attn.k_proj.weight"},
            {"attention.key.bias", "self_attn.k_proj.bias"},
            {"attention.value.weight", "self_attn.v_proj.weight"},
            {"attention.value.bias", "self_attn.v_proj.bias"},
            {"attention.output.weight", "self_attn.o_proj.weight"},
            {"attention.output.bias", "self_attn.o_proj.bias"},
            {"pre_ffn_norm.weight", "post_attention_layernorm.weight"},
            {"pre_ffn_norm.bias", "post_attention_layernorm.bias"},
            {"router.weight", "block_sparse_moe.gate.weight"},
        };
        for (const auto& item : layer_tensors)
        {
            status = add_tensor(mapping, archive, target + item.first, source + item.second);
            if (!status)
                return status.error();
        }

        const MoeDescriptor& moe = descriptor.layers[layer_id].moe;
        status = add_experts(mapping, archive, source + "block_sparse_moe.experts.", target,
                             moe, descriptor.hidden_size, expert_load_flags, w_projections);
        if (!status)
            return status.error();
    }
    return mapping;
}

} // namespace moe
} // namespace ncnn
