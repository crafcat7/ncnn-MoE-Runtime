#include "modeladapter_gptoss.h"
#include "json.h"

#include "tensornames.h"
#include "modeladapter.h"
#include "safetensors.h"
#include "ncnn/moe/compat.h"

#include <utility>

namespace ncnn {
namespace moe {

static bool has_blocks(const SafetensorsArchive& archive, const std::string& source)
{
    return archive.contains_tensor(source + "gate_up_proj_blocks")
           || archive.contains_tensor(source + "0.gate_up_proj_blocks");
}

static Result<void> read_gpt_oss_experts(const SafetensorsArchive& archive, const std::string& source, MoeDescriptor& moe)
{
    if (!has_blocks(archive, source))
        return read_experts(archive, source, moe, mlp_projections, /*mixed=*/true);

    std::string key;
    key.reserve(source.size() + 32);
    for (uint32_t i = 0; i < moe.expert_count; ++i)
    {
        key.assign(source).append(std::to_string(i)).append(".");
        const size_t base = key.size();
        if (archive.contains_tensor(key.append("gate_up_proj.weight"))
            || archive.contains_tensor(key.replace(base, std::string::npos, "gate_proj.weight"))
            || archive.contains_tensor(key.replace(base, std::string::npos, "up_proj.weight")))
            return Error{ErrorCode::InvalidModel, "duplicate GPT-OSS Expert projection encodings: " + key};
    }
    moe.layout = ExpertLayout::InterleavedGateUpDown;
    moe.expert_weight_dtype = DType::MxFp4;
    return {};
}

static Result<void> add_gpt_oss_expert_bias(WeightMapping& mapping, const SafetensorsArchive& archive,
                                            std::string& key, const std::string& target,
                                            const SafetensorsArchive::Bank& gate_bias, const SafetensorsArchive::Bank& down_bias,
                                            uint32_t expert_id, uint32_t intermediate_size, uint32_t hidden_size,
                                            ExpertLayout layout)
{
    const size_t base = key.size();
    const auto name = [&](const char* suffix) -> const std::string& {
        return key.replace(base, std::string::npos, suffix);
    };
    const bool separate = layout == ExpertLayout::GateUpDown;
    const bool gate_bias_found = archive.contains_tensor(name("gate_proj.bias"));
    if (!separate && gate_bias_found && archive.contains_tensor(name("up_proj.bias")))
    {
        auto gate = archive.load_tensor(name("gate_proj.bias"));
        auto up = archive.load_tensor(name("up_proj.bias"));
        if (!gate)
            return gate.error();
        if (!up)
            return up.error();
        if (gate.value().dtype != DType::BFloat16 || up.value().dtype != DType::BFloat16
            || gate.value().shape.size() != 1 || gate.value().shape[0] != intermediate_size || up.value().shape != gate.value().shape)
            return Error{ErrorCode::InvalidModel, "invalid GPT-OSS GGUF Expert bias shape: " + key};
        TensorData fused;
        fused.dtype = DType::BFloat16;
        fused.shape = {intermediate_size * 2};
        fused.bfloat16_data.resize(static_cast<size_t>(intermediate_size) * 2);
        for (size_t i = 0; i < intermediate_size; ++i)
        {
            fused.bfloat16_data[i * 2] = gate.value().bfloat16_values()[i];
            fused.bfloat16_data[i * 2 + 1] = up.value().bfloat16_values()[i];
        }
        mapping.emplace(target + "gate_up.bias", std::move(fused));
    }
    else if (separate && (gate_bias_found || archive.contains_tensor(name("up_proj.bias"))))
    {
        auto status = add_tensor(mapping, archive, target + "gate.bias", name("gate_proj.bias"));
        if (!status)
            return status.error();
        status = add_tensor(mapping, archive, target + "up.bias", name("up_proj.bias"));
        if (!status)
            return status.error();
    }
    else
    {
        auto bias = archive.contains_tensor(name("gate_up_proj.bias"))
                        ? archive.load_tensor(key)
                        : archive.load_bfloat16_slice(gate_bias, expert_id, {intermediate_size * 2});
        if (!bias)
            return bias.error();
        if (!separate)
            mapping.emplace(target + "gate_up.bias", std::move(bias).value());
        else
        {
            const TensorData& packed = bias.value();
            if (packed.dtype != DType::BFloat16 || packed.shape.size() != 1 || packed.shape[0] != intermediate_size * 2
                || packed.bfloat16_values().size() != static_cast<uint64_t>(intermediate_size) * 2)
                return Error{ErrorCode::InvalidModel, "invalid GPT-OSS interleaved Expert bias: " + key};
            TensorData gate;
            gate.dtype = DType::BFloat16;
            gate.shape = {intermediate_size};
            gate.bfloat16_data.resize(intermediate_size);
            TensorData up = gate;
            for (uint32_t row = 0; row < intermediate_size; ++row)
            {
                gate.bfloat16_data[row] = packed.bfloat16_values()[row * 2];
                up.bfloat16_data[row] = packed.bfloat16_values()[row * 2 + 1];
            }
            mapping.emplace(target + "gate.bias", std::move(gate));
            mapping.emplace(target + "up.bias", std::move(up));
        }
    }
    auto down = archive.contains_tensor(name("down_proj.bias"))
                    ? archive.load_tensor(key)
                    : archive.load_bfloat16_slice(down_bias, expert_id, {hidden_size});
    if (!down)
        return down.error();
    mapping.emplace(target + "down.bias", std::move(down).value());
    return {};
}

bool GptOssModelAdapter::can_load(const ModelManifest& manifest) const
{
    return manifest.model_type == "gpt_oss";
}

Result<MoeModelDescriptor> GptOssModelAdapter::parse_model(const ModelPackage& package) const
{
    if (package.manifest.model_type != "gpt_oss")
        return Error{ErrorCode::UnsupportedModel, "unsupported built-in model_type: " + package.manifest.model_type};
    const std::string& json = package.manifest.raw_json;
    MoeModelDescriptor descriptor;
    descriptor.model_type = "gpt_oss";
    auto layer_count = read_dimensions(json, descriptor, "", "intermediate_size", "num_local_experts", "experts_per_token");
    if (!layer_count)
        return layer_count.error();
    auto sliding_window = read_manifest_uint32(json, "sliding_window");
    if (!sliding_window)
        return sliding_window.error();
    auto initial_context_length = read_manifest_uint32(json, "initial_context_length");
    if (!initial_context_length)
        return initial_context_length.error();
    auto max_context_length = read_manifest_uint32(json, "max_position_embeddings");
    if (!max_context_length)
        return max_context_length.error();

    descriptor.norm_epsilon = optional_manifest_float(json, "rms_norm_eps", 1e-5f);

    MoeDescriptor moe;
    moe.expert_count = descriptor.expert_count;
    moe.top_k = descriptor.experts_per_token;
    moe.intermediate_size = descriptor.intermediate_size;
    moe.score_function = RouterScoreFunction::Softmax;
    moe.normalization = RouterNormalization::SelectedExperts;
    moe.activation = ExpertActivation::GptOssSwiGlu;
    moe.layout = ExpertLayout::InterleavedGateUpDown;
    moe.expert_weight_dtype = DType::MxFp4;
    moe.flags = MoeDescriptorRouterBias | MoeDescriptorProjectionBias;
    moe.activation_limit = optional_manifest_float(json, "swiglu_limit", 7.0f);

    std::string rope_scaling_json;
    const std::string* rope_json = &json;
    if (find_manifest_member(json, "rope_scaling"))
    {
        auto parsed_rope_scaling = read_manifest_object(json, "rope_scaling", "GPT-OSS ");
        if (!parsed_rope_scaling)
            return parsed_rope_scaling.error();
        rope_scaling_json = std::move(parsed_rope_scaling).value();
        rope_json = &rope_scaling_json;
    }

    AttentionDescriptor attention;
    attention.kind = AttentionKind::Standard;
    attention.head_count = descriptor.attention_head_count;
    attention.kv_head_count = descriptor.kv_head_count;
    attention.head_dimension = descriptor.head_dimension;
    attention.initial_context_length = initial_context_length.value();
    attention.max_context_length = max_context_length.value();
    attention.rope_theta = optional_manifest_float(json, "rope_theta", 150000.0f);
    attention.rope_scaling_factor = optional_manifest_float(*rope_json, "factor", 32.0f);
    attention.rope_ntk_alpha = optional_manifest_float(*rope_json, "beta_slow", 1.0f);
    attention.rope_ntk_beta = optional_manifest_float(*rope_json, "beta_fast", 32.0f);
    attention.flags = AttentionDescriptorSinks;
    auto attention_bias = read_manifest_bool(json, "attention_bias");
    const bool use_attention_bias = !attention_bias || attention_bias.value();
    if (use_attention_bias)
        attention.flags |= AttentionDescriptorBias;

    std::shared_ptr<const SafetensorsArchive> archive;
    if (!package.root.empty())
    {
        auto opened = open_weights(package);
        if (opened)
            archive = std::move(opened).value();
    }

    descriptor.layers.resize(layer_count.value());
    for (uint32_t layer_id = 0; layer_id < layer_count.value(); ++layer_id)
    {
        LayerDescriptor& layer = descriptor.layers[layer_id];
        layer.pre_attention_norm = NormType::RmsNorm;
        layer.pre_ffn_norm = NormType::RmsNorm;
        layer.attention = attention;
        layer.attention.sliding_window = layer_id % 2 == 0 ? sliding_window.value() : 0;
        layer.moe = moe;
        if (archive)
        {
            auto status = read_gpt_oss_experts(*archive, "model.layers." + std::to_string(layer_id) + ".mlp.experts.", layer.moe);
            if (!status)
                return status.error();
        }
    }
    return descriptor;
}

Result<WeightMapping> GptOssModelAdapter::map_weights(const ModelPackage& package, const MoeModelDescriptor& descriptor) const
{
    if (descriptor.model_type != "gpt_oss")
        return Error{ErrorCode::UnsupportedModel, "unsupported built-in model_type: " + descriptor.model_type};
    const bool indexed = has_index();
    auto opened = open_weights(package);
    if (!opened)
        return opened.error();
    const SafetensorsArchive& archive = *opened.value();
    uint32_t expert_load_flags = 0;
    if (has_flag(package.flags, ModelPackageDeferMxfp4Experts))
        expert_load_flags |= SafetensorLoadDeferMxfp4Data;
    WeightMapping mapping;

    auto status = add_tensor(mapping, archive, "token_embedding.weight", "model.embed_tokens.weight");
    if (!status)
        return status.error();

    for (uint32_t layer_id = 0; layer_id < descriptor.layers.size(); ++layer_id)
    {
        const std::string source = "model.layers." + std::to_string(layer_id) + ".";
        const std::string target = layer_prefix(layer_id);
        status = add_tensor(mapping, archive, target + "pre_attention_norm.weight", source + "input_layernorm.weight");
        if (!status)
            return status.error();
        static const std::pair<const char*, const char*> projections[] = {
            {"attention.query.", "self_attn.q_proj."},
            {"attention.key.", "self_attn.k_proj."},
            {"attention.value.", "self_attn.v_proj."},
            {"attention.output.", "self_attn.o_proj."}};
        const bool bias = has_flag(descriptor.layers[layer_id].attention.flags, AttentionDescriptorBias);
        std::string src;
        src.reserve(source.size() + 32);
        for (const auto& proj : projections)
        {
            src.assign(source).append(proj.second);
            const size_t base = src.size();
            status = add_tensor(mapping, archive, target + proj.first + "weight", src.append("weight"));
            if (!status)
                return status.error();
            if (bias)
            {
                status = add_tensor(mapping, archive, target + proj.first + "bias", src.replace(base, std::string::npos, "bias"));
                if (!status)
                    return status.error();
            }
        }
        status = add_tensor(mapping, archive, target + "attention.sinks", source + "self_attn.sinks");
        if (!status)
            return status.error();
        status = add_tensor(mapping, archive, target + "pre_ffn_norm.weight", source + "post_attention_layernorm.weight");
        if (!status)
            return status.error();
        status = add_tensor(mapping, archive, target + "router.weight", source + "mlp.router.weight");
        if (!status)
            return status.error();
        status = add_tensor(mapping, archive, target + "router.bias", source + "mlp.router.bias");
        if (!status)
            return status.error();

        const std::string experts_source = source + "mlp.experts.";
        MoeDescriptor moe = descriptor.layers[layer_id].moe;
        // Standalone adapters may reopen a different checkpoint after parsing.
        if (!indexed)
        {
            status = read_gpt_oss_experts(archive, experts_source, moe);
            if (!status)
                return status.error();
            if (moe.layout != descriptor.layers[layer_id].moe.layout)
                return Error{ErrorCode::InvalidModel, "GPT-OSS Expert layout changed after model parsing"};
        }
        const bool blocks = moe.expert_weight_dtype == DType::MxFp4 && has_blocks(archive, experts_source);
        const auto gate_up_blocks = blocks ? archive.bank(experts_source + "gate_up_proj_blocks") : SafetensorsArchive::Bank{};
        const auto gate_up_scales = blocks ? archive.bank(experts_source + "gate_up_proj_scales") : SafetensorsArchive::Bank{};
        const auto down_blocks = blocks ? archive.bank(experts_source + "down_proj_blocks") : SafetensorsArchive::Bank{};
        const auto down_scales = blocks ? archive.bank(experts_source + "down_proj_scales") : SafetensorsArchive::Bank{};
        const auto gate_bias = archive.bank(experts_source + "gate_up_proj_bias");
        const auto down_bias = archive.bank(experts_source + "down_proj_bias");
        std::string expert = target + "experts.";
        const size_t pos = expert.size();
        const uint32_t inter = moe.intermediate_size;
        if (inter > UINT32_MAX / 2)
            return Error{ErrorCode::InvalidModel, "GPT-OSS Expert dimensions overflow"};
        src.reserve(experts_source.size() + 32);
        for (uint32_t i = 0; i < moe.expert_count; ++i)
        {
            const std::string id = std::to_string(i);
            expert.resize(pos);
            expert.append(id).append(".");
            src.assign(experts_source).append(id).append(".");
            const size_t base = src.size();
            status = add_gpt_oss_expert_bias(mapping, archive, src, expert, gate_bias, down_bias,
                                             i, inter, descriptor.hidden_size, moe.layout);
            if (!status)
                return status.error();
            if (!blocks)
                continue;

            src.resize(base);
            const bool individual = archive.contains_tensor(src.append("gate_up_proj_blocks"));
            src.resize(base);
            auto gate_up = individual
                               ? archive.load_mxfp4_tensor(src + "gate_up_proj_blocks", src + "gate_up_proj_scales", inter * 2, descriptor.hidden_size, expert_load_flags)
                               : archive.load_mxfp4_expert(gate_up_blocks, gate_up_scales, src, i, inter * 2, descriptor.hidden_size, expert_load_flags);
            if (!gate_up)
                return gate_up.error();
            auto down = individual
                            ? archive.load_mxfp4_tensor(src + "down_proj_blocks", src + "down_proj_scales", descriptor.hidden_size, inter, expert_load_flags)
                            : archive.load_mxfp4_expert(down_blocks, down_scales, src, i, descriptor.hidden_size, inter, expert_load_flags);
            if (!down)
                return down.error();
            mapping.emplace(expert + "gate_up.weight", std::move(gate_up).value());
            mapping.emplace(expert + "down.weight", std::move(down).value());
        }
        if (!blocks)
        {
            status = add_experts(mapping, archive, experts_source, target, moe, descriptor.hidden_size, expert_load_flags);
            if (!status)
                return status.error();
        }
    }

    status = add_tensor(mapping, archive, "final_norm.weight", "model.norm.weight");
    if (!status)
        return status.error();
    status = add_tensor(mapping, archive, "lm_head.weight", "lm_head.weight");
    if (!status)
        return status.error();
    return mapping;
}

} // namespace moe
} // namespace ncnn
