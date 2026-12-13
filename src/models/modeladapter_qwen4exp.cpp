#include "modeladapter_qwen4exp.h"
#include "json.h"

#include "kernels/qnk.h"
#include "tensornames.h"
#include "modeladapter.h"
#include "safetensors.h"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

namespace ncnn {
namespace moe {

static bool is_qwen4_model_type(std::string_view model_type) noexcept
{
    return model_type == "qwen4_exp" || model_type == "qwen4_moe";
}

struct Qwen4Artifact
{
    const char* name;
    const char* prefix;
};

// MXFP4 sidecar name and Expert tensor prefix for the Qwen4-Exp and Qwen4-MoE layouts.
static Qwen4Artifact qwen4_artifact(std::string_view model_type) noexcept
{
    if (model_type == "qwen4_moe")
        return {"ncnn-moe-qwen4-mxfp4.safetensors", "__ncnn_moe_qwen4_mxfp4__"};
    return {"ncnn-moe-qwen3.8-mxfp4.safetensors", "__ncnn_moe_qwen3_8_mxfp4__"};
}

static std::string mxfp4_expert_prefix(std::string_view model_type, uint32_t layer_id)
{
    return std::string(qwen4_artifact(model_type).prefix) + ".layers." + std::to_string(layer_id) + ".experts.";
}

static std::string mxfp4_mtp_expert_prefix(std::string_view model_type, uint32_t layer_id)
{
    return std::string(qwen4_artifact(model_type).prefix) + ".mtp.layers." + std::to_string(layer_id) + ".experts.";
}

static Result<void> validate_mxfp4_artifact(const ModelPackage& package,
                                            std::string_view model_type,
                                            uint32_t layer_count,
                                            uint32_t mtp_layer_count,
                                            uint32_t expert_count,
                                            uint32_t hidden_size,
                                            uint32_t intermediate_size)
{
    if (hidden_size % 32 != 0 || intermediate_size % 32 != 0)
        return Error{ErrorCode::InvalidModel, "Qwen4 Exp MXFP4 artifact dimensions must be divisible by 32"};
    const Qwen4Artifact artifact = qwen4_artifact(model_type);
    auto opened = SafetensorsArchive::open_file(package.root / artifact.name);
    if (!opened)
        return opened.error();
    SafetensorsArchive archive = std::move(opened).value();
    const std::string identity = std::string(artifact.prefix) + ".identity.v1.";
    auto status = validate_artifact_id(archive,
                                       package,
                                       identity.c_str(),
                                       layer_count,
                                       mtp_layer_count,
                                       expert_count,
                                       hidden_size,
                                       intermediate_size,
                                       "Qwen4 Exp artifact identity source",
                                       "Qwen4 Exp MXFP4 artifact");
    if (!status)
        return status.error();

    for (uint32_t layer_id = 0; layer_id < layer_count; ++layer_id)
    {
        status = validate_artifact_bank(archive,
                                        mxfp4_expert_prefix(model_type, layer_id),
                                        expert_count,
                                        hidden_size,
                                        intermediate_size,
                                        "Qwen4 Exp MXFP4 artifact");
        if (!status)
            return status.error();
    }
    if (model_type == "qwen4_moe")
    {
        for (uint32_t layer_id = 0; layer_id < mtp_layer_count; ++layer_id)
        {
            status = validate_artifact_bank(archive,
                                            mxfp4_mtp_expert_prefix(model_type, layer_id),
                                            expert_count,
                                            hidden_size,
                                            intermediate_size,
                                            "Qwen4 Exp MXFP4 artifact");
            if (!status)
                return status.error();
        }
    }
    return {};
}

static bool is_prime(uint64_t value) noexcept
{
    if (value < 2)
        return false;
    if (value % 2 == 0)
        return value == 2;
    for (uint64_t divisor = 3; divisor <= value / divisor; divisor += 2)
    {
        if (value % divisor == 0)
            return false;
    }
    return true;
}

static Result<uint64_t> ple_embedding_rows(uint32_t ngram_size,
                                           uint32_t heads_per_ngram,
                                           uint32_t vocabulary_base,
                                           uint32_t alignment)
{
    if (ngram_size < 2 || heads_per_ngram == 0
        || vocabulary_base == 0 || alignment == 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid Qwen4 Exp PLE vocabulary"};
    }
    const uint64_t head_count = static_cast<uint64_t>(ngram_size - 1)
                                * heads_per_ngram;
    uint64_t candidate = vocabulary_base - 1;
    uint64_t total = 0;
    for (uint64_t head = 0; head < head_count; ++head)
    {
        do
        {
            if (candidate == std::numeric_limits<uint64_t>::max())
                return Error{ErrorCode::InvalidModel, "Qwen4 Exp PLE vocabulary overflows"};
            ++candidate;
        } while (!is_prime(candidate));
        if (candidate > std::numeric_limits<uint64_t>::max() - total)
            return Error{ErrorCode::InvalidModel, "Qwen4 Exp PLE vocabulary overflows"};
        total += candidate;
    }
    const uint64_t remainder = total % alignment;
    if (remainder == 0)
        return total;
    const uint64_t padding = alignment - remainder;
    if (padding > std::numeric_limits<uint64_t>::max() - total)
        return Error{ErrorCode::InvalidModel, "Qwen4 Exp PLE vocabulary overflows"};
    return total + padding;
}

static Result<void> add_gated_residual(WeightMapping& mapping, const SafetensorsArchive& archive,
                                       const std::string& source, const std::string& target,
                                       bool has_injection)
{
    const std::pair<const char*, const char*> common[] = {
        {"norm.weight", "hc_norm.weight"},
        {"mix_down.weight", "input_mix_weight_down.weight"},
        {"mix_up.weight", "input_mix_weight_up.weight"},
    };
    for (const auto& item : common)
    {
        auto status = add_tensor(mapping, archive, target + item.first, source + item.second);
        if (!status)
            return status.error();
    }
    if (has_injection)
        return add_tensor(mapping, archive, target + "inject.weight", source + "block_inject_weight.weight");
    return {};
}

// The MTP draft layer consumes one fused gate/up projection while checkpoints
// keep the two blockwise matrices separate. Concatenate their rows without
// dequantizing: FP8 also keeps its 128-row scale blocks in order, and every
// Qn_K block format (Q2_K/Q4_K/Q5_K/Q6_K/Q8_0/...) is row self-contained.
Result<TensorData> fuse_expert_gate_up_rows(const TensorData& gate, const TensorData& up)
{
    if (gate.dtype != up.dtype || gate.shape.size() != 2 || up.shape.size() != 2
        || gate.shape[0] == 0 || up.shape[0] == 0 || gate.shape[1] == 0
        || gate.shape[1] != up.shape[1] || !gate.input_column_indices.empty()
        || !up.input_column_indices.empty())
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp MTP gate/up fusion"};
    }
    const uint64_t rows = static_cast<uint64_t>(gate.shape[0]) + up.shape[0];
    TensorData fused;
    fused.dtype = gate.dtype;
    fused.shape = {static_cast<uint32_t>(rows), gate.shape[1]};
    if (gate.dtype == DType::Float8E4M3)
    {
        if (gate.float8_scale_row_size != 128 || up.float8_scale_row_size != 128
            || gate.shape[0] % 128 != 0 || up.shape[0] % 128 != 0)
        {
            return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp MTP FP8 gate/up fusion"};
        }
        const std::span<const uint8_t> gate_values = gate.float8_values();
        const std::span<const uint8_t> up_values = up.float8_values();
        const uint64_t input_blocks = (gate.shape[1] + 127) / 128;
        if (gate_values.size() != static_cast<uint64_t>(gate.shape[0]) * gate.shape[1]
            || up_values.size() != static_cast<uint64_t>(up.shape[0]) * up.shape[1]
            || gate.quantization_scales.size() != static_cast<uint64_t>(gate.shape[0]) / 128 * input_blocks
            || up.quantization_scales.size() != static_cast<uint64_t>(up.shape[0]) / 128 * input_blocks)
        {
            return Error{ErrorCode::InvalidModel, "invalid Qwen4 Exp MTP FP8 gate/up source"};
        }
        fused.float8_scale_row_size = 128;
        fused.quantized_data.reserve(static_cast<size_t>(gate_values.size() + up_values.size()));
        fused.quantized_data.insert(fused.quantized_data.end(), gate_values.begin(), gate_values.end());
        fused.quantized_data.insert(fused.quantized_data.end(), up_values.begin(), up_values.end());
        fused.quantization_scales = gate.quantization_scales;
        fused.quantization_scales.insert(fused.quantization_scales.end(),
                                         up.quantization_scales.begin(), up.quantization_scales.end());
        return fused;
    }
    const bool qnk = is_qnk_dtype(gate.dtype);
    if (!qnk)
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp MTP gate/up fusion"};
    const uint64_t expected = qnk_storage_bytes(gate.dtype, fused.shape[0], fused.shape[1]);
    const uint64_t gate_expected = qnk_storage_bytes(gate.dtype, gate.shape[0], gate.shape[1]);
    const uint64_t up_expected = qnk_storage_bytes(gate.dtype, up.shape[0], up.shape[1]);
    const std::span<const uint8_t> gate_values = gate.qnk_values();
    const std::span<const uint8_t> up_values = up.qnk_values();
    if (expected == 0 || gate_expected != gate_values.size() || up_expected != up_values.size()
        || gate_values.size() > expected || up_values.size() != expected - gate_values.size())
    {
        return Error{ErrorCode::InvalidModel, "invalid Qwen4 Exp MTP gate/up source"};
    }
    fused.quantized_data.reserve(static_cast<size_t>(expected));
    fused.quantized_data.insert(fused.quantized_data.end(), gate_values.begin(), gate_values.end());
    fused.quantized_data.insert(fused.quantized_data.end(), up_values.begin(), up_values.end());
    return fused;
}

bool Qwen4ExpModelAdapter::can_load(const ModelManifest& manifest) const
{
    return is_qwen4_model_type(manifest.model_type);
}

Result<MoeModelDescriptor> Qwen4ExpModelAdapter::parse_model(const ModelPackage& package) const
{
    if (!is_qwen4_model_type(package.manifest.model_type))
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp model_type: " + package.manifest.model_type};

    auto text_config = read_manifest_object(package.manifest.raw_json, "text_config", "Qwen4 Exp ");
    if (!text_config)
        return text_config.error();
    const std::string& json = text_config.value();
    std::string rope_parameters_json;
    const std::string* rope_json = &json;
    if (find_manifest_member(json, "rope_parameters"))
    {
        auto parsed_rope_parameters = read_manifest_object(json, "rope_parameters", "Qwen4 Exp ");
        if (!parsed_rope_parameters)
            return parsed_rope_parameters.error();
        rope_parameters_json = std::move(parsed_rope_parameters).value();
        rope_json = &rope_parameters_json;
    }
    auto vocabulary_size = read_manifest_uint32(json, "vocab_size", "Qwen4 Exp ");
    if (!vocabulary_size)
        return vocabulary_size.error();
    auto hidden_size = read_manifest_uint32(json, "hidden_size", "Qwen4 Exp ");
    if (!hidden_size)
        return hidden_size.error();
    auto intermediate_size = read_manifest_uint32(json, "moe_intermediate_size", "Qwen4 Exp ");
    if (!intermediate_size)
        return intermediate_size.error();
    auto shared_intermediate_size = read_manifest_uint32(json, "shared_expert_intermediate_size", "Qwen4 Exp ");
    if (!shared_intermediate_size)
        return shared_intermediate_size.error();
    auto layer_count = read_manifest_uint32(json, "num_hidden_layers", "Qwen4 Exp ");
    if (!layer_count)
        return layer_count.error();
    auto expert_count = read_manifest_uint32(json, "num_experts", "Qwen4 Exp ");
    if (!expert_count)
        return expert_count.error();
    auto top_k = read_manifest_uint32(json, "num_experts_per_tok", "Qwen4 Exp ");
    if (!top_k)
        return top_k.error();
    auto attention_head_count = read_manifest_uint32(json, "num_attention_heads", "Qwen4 Exp ");
    if (!attention_head_count)
        return attention_head_count.error();
    auto kv_head_count = read_manifest_uint32(json, "num_key_value_heads", "Qwen4 Exp ");
    if (!kv_head_count)
        return kv_head_count.error();
    auto head_dimension = read_manifest_uint32(json, "head_dim", "Qwen4 Exp ");
    if (!head_dimension)
        return head_dimension.error();
    auto linear_key_head_count = read_manifest_uint32(json, "linear_num_key_heads", "Qwen4 Exp ");
    if (!linear_key_head_count)
        return linear_key_head_count.error();
    auto linear_value_head_count = read_manifest_uint32(json, "linear_num_value_heads", "Qwen4 Exp ");
    if (!linear_value_head_count)
        return linear_value_head_count.error();
    auto linear_key_head_dimension = read_manifest_uint32(json, "linear_key_head_dim", "Qwen4 Exp ");
    if (!linear_key_head_dimension)
        return linear_key_head_dimension.error();
    auto linear_value_head_dimension = read_manifest_uint32(json, "linear_value_head_dim", "Qwen4 Exp ");
    if (!linear_value_head_dimension)
        return linear_value_head_dimension.error();
    auto linear_convolution = read_manifest_uint32(json, "linear_conv_kernel_dim", "Qwen4 Exp ");
    if (!linear_convolution)
        return linear_convolution.error();
    auto maximum_context = read_manifest_uint32(json, "max_position_embeddings", "Qwen4 Exp ");
    if (!maximum_context)
        return maximum_context.error();
    auto norm_epsilon = read_manifest_float(json, "rms_norm_eps", "Qwen4 Exp ");
    if (!norm_epsilon)
        return norm_epsilon.error();
    auto rope_theta = read_manifest_float(*rope_json, "rope_theta", "Qwen4 Exp ");
    if (!rope_theta)
        return rope_theta.error();
    auto partial_rotary_factor = read_manifest_float(*rope_json, "partial_rotary_factor", "Qwen4 Exp ");
    if (!partial_rotary_factor)
        return partial_rotary_factor.error();
    auto index_head_count = read_manifest_uint32(json, "indexer_n_heads", "Qwen4 Exp ");
    if (!index_head_count)
        return index_head_count.error();
    auto index_kv_head_count = read_manifest_uint32(json, "indexer_kv_heads", "Qwen4 Exp ");
    if (!index_kv_head_count)
        return index_kv_head_count.error();
    auto index_head_dimension = read_manifest_uint32(json, "indexer_head_dim", "Qwen4 Exp ");
    if (!index_head_dimension)
        return index_head_dimension.error();
    auto index_budget = read_manifest_uint32(json, "indexer_budget", "Qwen4 Exp ");
    if (!index_budget)
        return index_budget.error();
    auto index_compression = read_manifest_uint32(json, "indexer_compress_ratio", "Qwen4 Exp ");
    if (!index_compression)
        return index_compression.error();
    auto hyper_count = read_manifest_uint32(json, "hc_count", "Qwen4 Exp ");
    if (!hyper_count)
        return hyper_count.error();
    auto hyper_low_rank = read_manifest_uint32(json, "hc_lowrank", "Qwen4 Exp ");
    if (!hyper_low_rank)
        return hyper_low_rank.error();
    auto ple_embedding_dimension = read_manifest_uint32(json, "ple_embed_dim", "Qwen4 Exp ");
    if (!ple_embedding_dimension)
        return ple_embedding_dimension.error();
    auto ple_convolution = read_manifest_uint32(json, "ple_conv_kernel_size", "Qwen4 Exp ");
    if (!ple_convolution)
        return ple_convolution.error();
    auto ngram_size = read_manifest_uint32(json, "ngram_size", "Qwen4 Exp ");
    if (!ngram_size)
        return ngram_size.error();
    auto heads_per_ngram = read_manifest_uint32(json, "heads_per_ngram", "Qwen4 Exp ");
    if (!heads_per_ngram)
        return heads_per_ngram.error();
    auto ngram_vocabulary_base = read_manifest_uint32(json, "ngram_vocab_size_base", "Qwen4 Exp ");
    if (!ngram_vocabulary_base)
        return ngram_vocabulary_base.error();
    auto ngram_vocabulary_alignment = read_manifest_uint32(json, "make_ngram_vocab_size_divisible_by", "Qwen4 Exp ");
    if (!ngram_vocabulary_alignment)
        return ngram_vocabulary_alignment.error();
    auto embedding_shards = read_manifest_uint32(json, "split_ngram_parts", "Qwen4 Exp ");
    if (!embedding_shards)
        return embedding_shards.error();
    auto eos_token_id = read_manifest_uint32(json, "eos_token_id", "Qwen4 Exp ");
    if (!eos_token_id)
        return eos_token_id.error();
    auto layer_types = read_manifest_string_array(json, "layer_types", "Qwen4 Exp ");
    if (!layer_types)
        return layer_types.error();
    auto ple_layer_ids = read_manifest_uint32_array(json, "ple_layer_ids", "Qwen4 Exp ");
    if (!ple_layer_ids)
        return ple_layer_ids.error();
    auto activation = read_manifest_string(json, "hidden_act", "Qwen4 Exp ");
    if (!activation)
        return activation.error();
    auto activation_dtype = read_manifest_string(json, find_manifest_member(json, "dtype") ? "dtype" : "torch_dtype", "Qwen4 Exp ");
    if (!activation_dtype)
        return activation_dtype.error();
    auto state_dtype = read_manifest_string(json, "mamba_ssm_dtype", "Qwen4 Exp ");
    if (!state_dtype)
        return state_dtype.error();
    auto output_gate_type = read_manifest_string(json, "output_gate_type", "Qwen4 Exp ");
    if (!output_gate_type)
        return output_gate_type.error();
    auto attention_bias = read_manifest_bool(json, "attention_bias", "Qwen4 Exp ");
    if (!attention_bias)
        return attention_bias.error();

    auto rotary_dimension_result = get_rotary_dimension(head_dimension.value(), partial_rotary_factor.value(),
                                                        "unsupported Qwen4 Exp architectural dimensions");
    if (!rotary_dimension_result)
        return rotary_dimension_result.error();
    const uint32_t rotary_dimension = rotary_dimension_result.value();
    if (hidden_size.value() == 0 || intermediate_size.value() == 0
        || intermediate_size.value() > std::numeric_limits<uint32_t>::max() / 2
        || layer_count.value() == 0 || expert_count.value() == 0
        || top_k.value() == 0 || top_k.value() > expert_count.value()
        || attention_head_count.value() == 0 || kv_head_count.value() == 0
        || head_dimension.value() == 0
        || linear_key_head_count.value() == 0
        || linear_value_head_count.value() == 0
        || linear_key_head_dimension.value() == 0
        || linear_value_head_dimension.value() == 0
        || layer_types.value().size() != layer_count.value()
        || shared_intermediate_size.value() != intermediate_size.value()
        || attention_head_count.value() % kv_head_count.value() != 0
        || linear_value_head_count.value() % linear_key_head_count.value() != 0
        || linear_convolution.value() == 0
        || index_head_count.value() == 0
        || index_head_dimension.value() == 0
        || index_kv_head_count.value() != 1 || index_compression.value() == 0
        || index_budget.value() % index_compression.value() != 0
        || hyper_low_rank.value() == 0
        || rotary_dimension > index_head_dimension.value()
        || activation.value() != "silu" || (activation_dtype.value() != "bfloat16" && activation_dtype.value() != "float16")
        || state_dtype.value() != "float32" || output_gate_type.value() != "sigmoid"
        || attention_bias.value() || hyper_count.value() != 4
        || ple_embedding_dimension.value() != hidden_size.value()
        || ple_convolution.value() == 0 || embedding_shards.value() == 0
        || ple_layer_ids.value().size() != 1 || ple_layer_ids.value()[0] == 0
        || ple_layer_ids.value()[0] > layer_count.value())
    {
        return Error{ErrorCode::InvalidModel, "unsupported Qwen4 Exp architectural dimensions"};
    }
    auto ple_embedding_row_count = ple_embedding_rows(ngram_size.value(), heads_per_ngram.value(),
                                                      ngram_vocabulary_base.value(), ngram_vocabulary_alignment.value());
    if (!ple_embedding_row_count)
        return ple_embedding_row_count.error();

    AttentionDescriptor full_attention;
    full_attention.kind = AttentionKind::Standard;
    full_attention.head_count = attention_head_count.value();
    full_attention.kv_head_count = kv_head_count.value();
    full_attention.head_dimension = head_dimension.value();
    full_attention.value_head_dimension = head_dimension.value();
    full_attention.qk_rope_head_dimension = rotary_dimension;
    full_attention.initial_context_length = maximum_context.value();
    full_attention.max_context_length = maximum_context.value();
    full_attention.rope_theta = rope_theta.value();
    full_attention.flags = AttentionDescriptorQueryKeyNorm | AttentionDescriptorOutputGate | AttentionDescriptorQsa;
    auto mrope_status = parse_mrope_config(*rope_json, rotary_dimension, full_attention, "Qwen4 Exp ");
    if (!mrope_status)
        return mrope_status.error();
    full_attention.index_head_count = index_head_count.value();
    full_attention.index_head_dimension = index_head_dimension.value();
    full_attention.index_token_budget = index_budget.value();
    full_attention.index_top_k = index_budget.value() / index_compression.value();
    full_attention.compression_ratio = index_compression.value();

    AttentionDescriptor linear_attention;
    linear_attention.kind = AttentionKind::GatedDeltaNet;
    linear_attention.head_count = linear_value_head_count.value();
    linear_attention.kv_head_count = linear_key_head_count.value();
    linear_attention.head_dimension = linear_key_head_dimension.value();
    linear_attention.value_head_dimension = linear_value_head_dimension.value();
    linear_attention.convolution_kernel_size = linear_convolution.value();
    linear_attention.max_context_length = maximum_context.value();
    linear_attention.flags = AttentionDescriptorSigmoidGate;

    MoeDescriptor moe;
    moe.expert_count = expert_count.value();
    moe.top_k = top_k.value();
    moe.intermediate_size = intermediate_size.value();
    moe.shared_expert_count = 1;
    moe.score_function = RouterScoreFunction::Softmax;
    moe.normalization = RouterNormalization::SelectedExperts;
    moe.activation = ExpertActivation::Silu;
    moe.layout = ExpertLayout::PackedGateUpDown;
    uint32_t mtp_layer_count = 0;
    if (find_manifest_member(json, "mtp_num_hidden_layers"))
    {
        auto parsed_mtp_layer_count = read_manifest_uint32(json, "mtp_num_hidden_layers", "Qwen4 Exp ");
        if (!parsed_mtp_layer_count)
            return parsed_mtp_layer_count.error();
        mtp_layer_count = parsed_mtp_layer_count.value();
    }
    if (find_manifest_member(json, "mtp"))
    {
        auto mtp_config = read_manifest_object(json, "mtp", "Qwen4 Exp ");
        if (!mtp_config)
            return mtp_config.error();
        if (find_manifest_member(mtp_config.value(), "num_hidden_layers"))
        {
            auto mtp_layers = read_manifest_uint32(mtp_config.value(), "num_hidden_layers", "Qwen4 Exp ");
            if (!mtp_layers)
                return mtp_layers.error();
            if (mtp_layer_count == 0)
                mtp_layer_count = mtp_layers.value();
            else if (mtp_layer_count != mtp_layers.value())
                return Error{ErrorCode::InvalidModel, "inconsistent Qwen4 Exp MTP layer counts"};
        }
        if (mtp_layer_count > 1)
            return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp MTP layer count"};
        if (find_manifest_member(mtp_config.value(), "layer_types"))
        {
            auto mtp_types = read_manifest_string_array(mtp_config.value(), "layer_types", "Qwen4 Exp ");
            if (!mtp_types)
                return mtp_types.error();
            if (mtp_types.value().size() != mtp_layer_count)
                return Error{ErrorCode::InvalidModel, "invalid Qwen4 Exp MTP layer_types count"};
            if (mtp_layer_count == 1 && mtp_types.value().front() != "full_attention")
                return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp MTP layer type: " + mtp_types.value().front()};
        }
    }
    else if (mtp_layer_count > 1)
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp MTP layer count"};
    }
    auto artifact_status = package.weights_path.empty() ? optional_artifact_exists(package.root / qwen4_artifact(package.manifest.model_type).name, "Qwen4 Exp MXFP4 artifact") : Result<bool>(false);
    if (!artifact_status)
        return artifact_status.error();
    const bool artifact_exists = artifact_status.value();
    if (artifact_exists)
    {
        auto artifact_status = validate_mxfp4_artifact(package,
                                                       package.manifest.model_type,
                                                       layer_count.value(),
                                                       mtp_layer_count,
                                                       expert_count.value(),
                                                       hidden_size.value(),
                                                       intermediate_size.value());
        if (!artifact_status)
            return artifact_status.error();
    }
    moe.expert_weight_dtype = artifact_exists ? DType::MxFp4 : DType::BFloat16;
    std::vector<DType> expert_weight_dtypes(layer_count.value(), moe.expert_weight_dtype);
    std::vector<DType> shared_expert_weight_dtypes(layer_count.value(), moe.shared_expert_weight_dtype);
    std::vector<ExpertLayout> expert_layouts(layer_count.value(), moe.layout);
    bool has_mtp_weights = false;
    if (!package.root.empty())
    {
        std::error_code archive_error;
        if (std::filesystem::is_directory(package.root, archive_error) && !archive_error)
        {
            auto opened = SafetensorsArchive::open(package.weights_path.empty() ? package.root : package.weights_path, package.manifest.raw_json);
            if (opened)
            {
                const SafetensorsArchive& archive = opened.value();
                if (mtp_layer_count == 1)
                    has_mtp_weights = archive.contains_tensor("mtp.layers.0.self_attn.q_proj.weight");
                if (!artifact_exists)
                {
                    for (uint32_t layer_id = 0; layer_id < layer_count.value(); ++layer_id)
                    {
                        const std::string shared = "model.language_model.layers." + std::to_string(layer_id) + ".mlp.shared_expert.";
                        for (const char* projection : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"})
                        {
                            const std::string name = shared + projection;
                            if (!archive.contains_tensor(name))
                                continue;
                            auto dtype = archive.tensor_dtype(name);
                            if (!dtype)
                                return dtype.error();
                            if (std::string_view(projection) == "gate_proj.weight")
                                shared_expert_weight_dtypes[layer_id] = dtype.value();
                        }
                        const std::string source = "model.language_model.layers." + std::to_string(layer_id) + ".mlp.experts.";
                        const char* projections[] = {"gate_proj.weight", "up_proj.weight", "down_proj.weight"};
                        bool separate_experts = false;
                        for (uint32_t expert_id = 0; expert_id < expert_count.value(); ++expert_id)
                        {
                            for (const char* projection : projections)
                            {
                                const std::string name = source + std::to_string(expert_id) + "." + projection;
                                if (archive.contains_tensor(name) || archive.find(name + ".__int4_shape")
                                    || archive.find(name + ".__int4_scales") || archive.find(name + ".__int4_zeros")
                                    || archive.find(name + ".__int4_g_idx") || archive.find(name + ".__qnk_shape"))
                                {
                                    separate_experts = true;
                                }
                            }
                        }
                        if (separate_experts)
                        {
                            bool first_projection = true;
                            auto first_dtype = archive.tensor_dtype(source + "0.gate_proj.weight");
                            if (!first_dtype)
                                return first_dtype.error();
                            const bool native_mxfp4 = first_dtype.value() == DType::MxFp4;
                            for (uint32_t expert_id = 0; expert_id < expert_count.value(); ++expert_id)
                            {
                                for (const char* projection : projections)
                                {
                                    const std::string name = source + std::to_string(expert_id) + "." + projection;
                                    auto dtype = archive.tensor_dtype(name);
                                    if (!dtype)
                                        return dtype.error();
                                    if ((dtype.value() == DType::MxFp4) != native_mxfp4)
                                        return Error{ErrorCode::UnsupportedModel, "inconsistent Qwen4 native MXFP4 Expert encodings: " + name};
                                    if (dtype.value() != DType::Float32 && dtype.value() != DType::BFloat16
                                        && dtype.value() != DType::Float8E4M3
                                        && dtype.value() != DType::MxFp4
                                        && dtype.value() != DType::Int4 && !is_qnk_dtype(dtype.value()))
                                    {
                                        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp separate Expert dtype: " + name};
                                    }
                                    if (first_projection || dtype.value() == DType::Int4)
                                        expert_weight_dtypes[layer_id] = dtype.value();
                                    first_projection = false;
                                }
                            }
                            expert_layouts[layer_id] = native_mxfp4 ? ExpertLayout::InterleavedGateUpDown : ExpertLayout::GateUpDown;
                            continue;
                        }
                        const SafetensorInfo* gate_up = archive.find(source + "gate_up_proj");
                        const SafetensorInfo* down = archive.find(source + "down_proj");
                        if ((!gate_up || gate_up->dtype != "U8") && (!down || down->dtype != "U8"))
                            continue;
                        const auto gate_up_dtype = archive.find_qnk_expert_dtype(source + "gate_up_proj",
                                                                                 expert_count.value(),
                                                                                 intermediate_size.value() * 2,
                                                                                 hidden_size.value());
                        const auto down_dtype = archive.find_qnk_expert_dtype(source + "down_proj",
                                                                              expert_count.value(),
                                                                              hidden_size.value(),
                                                                              intermediate_size.value());
                        if (!gate_up_dtype || !down_dtype || gate_up_dtype != down_dtype)
                            return Error{ErrorCode::InvalidModel, "invalid Qwen4 Exp Qn_K Expert banks: " + source};
                        expert_weight_dtypes[layer_id] = *gate_up_dtype;
                    }
                }
            }
        }
    }
    moe.shared_expert_weight_dtype = DType::BFloat16;
    moe.flags = MoeDescriptorSharedExpertGate;

    MoeModelDescriptor descriptor;
    descriptor.model_type = package.manifest.model_type;
    descriptor.vocabulary_size = vocabulary_size.value();
    descriptor.hidden_size = hidden_size.value();
    descriptor.intermediate_size = intermediate_size.value();
    descriptor.attention_head_count = attention_head_count.value();
    descriptor.kv_head_count = kv_head_count.value();
    descriptor.head_dimension = head_dimension.value();
    descriptor.expert_count = expert_count.value();
    descriptor.experts_per_token = top_k.value();
    descriptor.activation_dtype = DType::BFloat16;
    descriptor.kv_cache_dtype = DType::BFloat16;
    descriptor.norm_epsilon = norm_epsilon.value();
    descriptor.norm_weight_offset = 1.0f;
    descriptor.final_norm = NormType::None;
    descriptor.hyper_connection_kind = HyperConnectionKind::GatedResidual;
    descriptor.hyper_connection_multiplier = hyper_count.value();
    descriptor.hyper_connection_low_rank = hyper_low_rank.value();
    descriptor.layers.resize(layer_count.value());
    for (uint32_t layer_id = 0; layer_id < layer_count.value(); ++layer_id)
    {
        const std::string& type = layer_types.value()[layer_id];
        if (type != "linear_attention" && type != "full_attention")
            return Error{ErrorCode::InvalidModel, "unsupported Qwen4 Exp layer type: " + type};
        LayerDescriptor& layer = descriptor.layers[layer_id];
        layer.pre_attention_norm = NormType::None;
        layer.pre_ffn_norm = NormType::None;
        layer.attention = type == "linear_attention" ? linear_attention : full_attention;
        layer.moe = moe;
        layer.moe.shared_expert_weight_dtype = shared_expert_weight_dtypes[layer_id];
        layer.moe.expert_weight_dtype = expert_weight_dtypes[layer_id];
        layer.moe.layout = expert_layouts[layer_id];
        if (layer_id + 1 == ple_layer_ids.value()[0])
        {
            layer.ple.embedding_dimension = ple_embedding_dimension.value();
            layer.ple.convolution_kernel_size = ple_convolution.value();
            layer.ple.ngram_size = ngram_size.value();
            layer.ple.heads_per_ngram = heads_per_ngram.value();
            layer.ple.embedding_shard_count = embedding_shards.value();
            layer.ple.embedding_row_count = ple_embedding_row_count.value();
            layer.ple.eos_token_id = eos_token_id.value();
        }
    }
    auto mm_status = parse_qwen_vision_config(package.manifest.raw_json, descriptor, "Qwen4 Exp ");
    if (!mm_status)
        return mm_status.error();
    if (mtp_layer_count == 1 && has_mtp_weights)
    {
        descriptor.speculative_kind = SpeculativeModelKind::Mtp;
        descriptor.speculative_layer_count = 1;
        descriptor.speculative_block_size = 2;
    }
    return descriptor;
}

Result<WeightMapping> Qwen4ExpModelAdapter::map_weights(const ModelPackage& package, const MoeModelDescriptor& descriptor) const
{
    if (!is_qwen4_model_type(descriptor.model_type))
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp model_type: " + descriptor.model_type};
    auto opened = SafetensorsArchive::open(package.weights_path.empty() ? package.root : package.weights_path, package.manifest.raw_json);
    if (!opened)
        return opened.error();
    SafetensorsArchive archive = std::move(opened).value();
    WeightMapping mapping;
    uint32_t expert_load_flags = 0;
    if (has_flag(package.flags, ModelPackageDeferMxfp4Experts))
        expert_load_flags |= SafetensorLoadDeferMxfp4Data;
    auto status = add_tensor(mapping, archive, "token_embedding.weight", "model.language_model.embed_tokens.weight");
    if (!status)
        return status.error();
    status = add_tensor(mapping, archive, "lm_head.weight", "lm_head.weight");
    if (!status)
        return status.error();
    status = add_gated_residual(mapping, archive, "model.language_model.hyper_connection_mixer.", "gated_residual.head.", false);
    if (!status)
        return status.error();

    for (uint32_t layer_id = 0; layer_id < descriptor.layers.size(); ++layer_id)
    {
        const std::string source = "model.language_model.layers." + std::to_string(layer_id) + ".";
        const std::string target = layer_prefix(layer_id);
        status = add_gated_residual(mapping, archive, source + "attn_hyper_connection.", target + "gated_residual.attention.", true);
        if (!status)
            return status.error();
        status = add_gated_residual(mapping, archive, source + "mlp_hyper_connection.", target + "gated_residual.ffn.", true);
        if (!status)
            return status.error();
        status = add_tensor(mapping, archive, target + "router.weight", source + "mlp.gate.weight");
        if (!status)
            return status.error();
        status = add_qwen_shared_expert(mapping, archive, source, target);
        if (!status)
            return status.error();
        const MoeDescriptor& moe = descriptor.layers[layer_id].moe;
        const std::string artifact_experts = mxfp4_expert_prefix(descriptor.model_type, layer_id);
        if (moe.layout == ExpertLayout::GateUpDown)
        {
            const std::pair<const char*, const char*> projections[] = {
                {"gate.weight", "gate_proj.weight"},
                {"up.weight", "up_proj.weight"},
                {"down.weight", "down_proj.weight"},
            };
            for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
            {
                const std::string expert = expert_prefix(layer_id, expert_id);
                const std::string expert_source = source + "mlp.experts." + std::to_string(expert_id) + ".";
                for (const auto& projection : projections)
                {
                    status = add_tensor(mapping, archive, expert + projection.first,
                                        expert_source + projection.second, expert_load_flags);
                    if (!status)
                        return status.error();
                }
            }
        }
        else if (moe.expert_weight_dtype == DType::MxFp4 && archive.contains_tensor(source + "mlp.experts.0.gate_proj.weight"))
        {
            for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
            {
                const std::string expert_source = source + "mlp.experts." + std::to_string(expert_id) + ".";
                const std::string expert = expert_prefix(layer_id, expert_id);
                auto gate_up = archive.load_mxfp4(expert_source + "gate_proj.weight", {},
                                                  expert_source + "up_proj.weight", {},
                                                  moe.intermediate_size, descriptor.hidden_size,
                                                  expert_load_flags);
                if (!gate_up)
                    return gate_up.error();
                mapping.emplace(expert + "gate_up.weight", std::move(gate_up).value());
                auto down = archive.load_mxfp4_tensor(expert_source + "down_proj.weight", {},
                                                      descriptor.hidden_size, moe.intermediate_size, expert_load_flags);
                if (!down)
                    return down.error();
                mapping.emplace(expert + "down.weight", std::move(down).value());
            }
        }
        else if (moe.expert_weight_dtype == DType::MxFp4)
        {
            for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
            {
                const std::string expert = expert_prefix(layer_id, expert_id);
                status = add_mxfp4_expert(mapping,
                                          archive,
                                          expert + "gate_up.weight",
                                          artifact_experts + "gate_up.blocks",
                                          artifact_experts + "gate_up.scales",
                                          expert_id,
                                          moe.intermediate_size * 2,
                                          descriptor.hidden_size,
                                          expert_load_flags);
                if (!status)
                    return status.error();
                status = add_mxfp4_expert(mapping,
                                          archive,
                                          expert + "down.weight",
                                          artifact_experts + "down.blocks",
                                          artifact_experts + "down.scales",
                                          expert_id,
                                          descriptor.hidden_size,
                                          moe.intermediate_size,
                                          expert_load_flags);
                if (!status)
                    return status.error();
            }
        }
        else if (is_qnk_dtype(moe.expert_weight_dtype))
        {
            for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
            {
                const std::string expert = expert_prefix(layer_id, expert_id);
                auto gate_up = archive.load_qnk_expert(source + "mlp.experts.gate_up_proj",
                                                       moe.expert_weight_dtype,
                                                       expert_id,
                                                       moe.expert_count,
                                                       moe.intermediate_size * 2,
                                                       descriptor.hidden_size,
                                                       expert_load_flags);
                if (!gate_up)
                    return gate_up.error();
                mapping.emplace(expert + "gate_up.weight", std::move(gate_up).value());
                auto down = archive.load_qnk_expert(source + "mlp.experts.down_proj",
                                                    moe.expert_weight_dtype,
                                                    expert_id,
                                                    moe.expert_count,
                                                    descriptor.hidden_size,
                                                    moe.intermediate_size,
                                                    expert_load_flags);
                if (!down)
                    return down.error();
                mapping.emplace(expert + "down.weight", std::move(down).value());
            }
        }
        else
        {
            if (moe.intermediate_size > std::numeric_limits<uint32_t>::max() / 2)
                return Error{ErrorCode::InvalidModel, "Qwen4 Exp BF16 Expert dimensions overflow"};
            status = add_bfloat16_expert_bank(mapping, archive, target, "gate_up.weight",
                                              source + "mlp.experts.gate_up_proj", moe.expert_count,
                                              {moe.intermediate_size * 2, descriptor.hidden_size});
            if (!status)
                return status.error();
            status = add_bfloat16_expert_bank(mapping, archive, target, "down.weight",
                                              source + "mlp.experts.down_proj", moe.expert_count,
                                              {descriptor.hidden_size, moe.intermediate_size});
            if (!status)
                return status.error();
        }

        const AttentionDescriptor& attention = descriptor.layers[layer_id].attention;
        if (attention.kind == AttentionKind::GatedDeltaNet)
        {
            status = add_qwen_gated_delta_net(mapping, archive, source, target);
            if (!status)
                return status.error();
        }
        else
        {
            status = add_qwen_attention(mapping, archive, source, target,
                                        attention.head_count, attention.head_dimension,
                                        descriptor.hidden_size, "Qwen4 Exp");
            if (!status)
                return status.error();
            const std::pair<const char*, const char*> qsa_tensors[] = {
                {"attention.qsa.query_key.weight", "self_attn.indexer.index_qk_proj.weight"},
                {"attention.qsa.query_norm.weight", "self_attn.indexer.q_layernorm.weight"},
                {"attention.qsa.key_norm.weight", "self_attn.indexer.k_layernorm.weight"},
            };
            for (const auto& item : qsa_tensors)
            {
                status = add_tensor(mapping, archive, target + item.first, source + item.second);
                if (!status)
                    return status.error();
            }
        }

        const PleDescriptor& ple = descriptor.layers[layer_id].ple;
        if (!ple.enabled())
            continue;
        const std::string ple_source = source + "ple.";
        const std::pair<const char*, const char*> ple_tensors[] = {
            {"ple.key.weight", "key_proj.weight"},
            {"ple.value.weight", "value_proj.weight"},
            {"ple.key_norm.weight", "norm_key.weight"},
            {"ple.query_norm.weight", "norm_query.weight"},
            {"ple.convolution_norm.weight", "norm_conv.weight"},
            {"ple.convolution.weight", "conv1d.weight"},
            {"ple.hash_multipliers", "ple_embedding.layer_multipliers"},
            {"ple.head_vocabulary_sizes", "ple_embedding.ngram_heads_vocab_sizes"},
            {"ple.head_offsets", "ple_embedding.ngram_heads_offsets"},
        };
        for (const auto& item : ple_tensors)
        {
            status = add_tensor(mapping, archive, target + item.first, ple_source + item.second);
            if (!status)
                return status.error();
        }
        for (uint32_t shard = 0; shard < ple.embedding_shard_count; ++shard)
        {
            status = add_tensor(mapping, archive, target + "ple.embedding_shard." + std::to_string(shard),
                                ple_source + "ple_embedding.ngram_embedding.shard_" + std::to_string(shard) + ".weight");
            if (!status)
                return status.error();
        }
    }
    if (descriptor.speculative_kind == SpeculativeModelKind::Mtp
        && descriptor.speculative_layer_count == 1)
    {
        const std::pair<const char*, const char*> mtp_norms[] = {
            {"speculative.mtp.embedding_norm.weight", "mtp.pre_fc_norm_embedding.weight"},
            {"speculative.mtp.hidden_norm.weight", "mtp.pre_fc_norm_hidden.weight"},
        };
        for (const auto& item : mtp_norms)
        {
            status = add_tensor(mapping, archive, item.first, item.second);
            if (!status)
                return status.error();
        }
        // GGUF keeps the two input projections fused as one eh_proj matrix; a
        // fused linear over [e | h_stream] is mathematically the same sum.
        if (archive.contains_tensor("mtp.fused_input_projection.weight"))
        {
            status = add_tensor(mapping, archive, "speculative.mtp.fused_input_projection.weight",
                                "mtp.fused_input_projection.weight");
            if (!status)
                return status.error();
        }
        else
        {
            const std::pair<const char*, const char*> mtp_inputs[] = {
                {"speculative.mtp.fc_embedding.weight", "mtp.fc_embedding.weight"},
                {"speculative.mtp.fc_hidden.weight", "mtp.fc_hidden.weight"},
            };
            for (const auto& item : mtp_inputs)
            {
                status = add_tensor(mapping, archive, item.first, item.second);
                if (!status)
                    return status.error();
            }
        }
        status = add_gated_residual(mapping, archive, "mtp.hyper_connection_mixer.", "speculative.gated_residual.head.", false);
        if (!status)
            return status.error();
        const std::string mtp_source = "mtp.layers.0.";
        const std::string mtp_target = speculative_layer_prefix(0);
        status = add_gated_residual(mapping, archive, mtp_source + "attn_hyper_connection.", mtp_target + "gated_residual.attention.", true);
        if (!status)
            return status.error();
        status = add_gated_residual(mapping, archive, mtp_source + "mlp_hyper_connection.", mtp_target + "gated_residual.ffn.", true);
        if (!status)
            return status.error();
        status = add_tensor(mapping, archive, mtp_target + "router.weight", mtp_source + "mlp.gate.weight");
        if (!status)
            return status.error();
        status = add_qwen_shared_expert(mapping, archive, mtp_source, mtp_target);
        if (!status)
            return status.error();
        const AttentionDescriptor* full_attention = nullptr;
        for (const LayerDescriptor& candidate : descriptor.layers)
        {
            if (candidate.attention.kind == AttentionKind::Standard
                && has_flag(candidate.attention.flags, AttentionDescriptorQsa))
            {
                full_attention = &candidate.attention;
            }
        }
        if (!full_attention)
            return Error{ErrorCode::InvalidModel, "Qwen4 Exp MTP requires a full QSA attention template"};
        status = add_qwen_attention(mapping, archive, mtp_source, mtp_target,
                                    full_attention->head_count, full_attention->head_dimension,
                                    descriptor.hidden_size, "Qwen4 Exp MTP");
        if (!status)
            return status.error();
        const std::pair<const char*, const char*> mtp_qsa_tensors[] = {
            {"attention.qsa.query_key.weight", "self_attn.indexer.index_qk_proj.weight"},
            {"attention.qsa.query_norm.weight", "self_attn.indexer.q_layernorm.weight"},
            {"attention.qsa.key_norm.weight", "self_attn.indexer.k_layernorm.weight"},
        };
        for (const auto& item : mtp_qsa_tensors)
        {
            status = add_tensor(mapping, archive, mtp_target + item.first, mtp_source + item.second);
            if (!status)
                return status.error();
        }
        const MoeDescriptor& mtp_moe = descriptor.layers.back().moe;
        const std::string artifact_mtp_experts = mxfp4_mtp_expert_prefix(descriptor.model_type, 0);
        if (mtp_moe.expert_weight_dtype == DType::MxFp4
            && descriptor.model_type == "qwen4_moe")
        {
            for (uint32_t expert_id = 0; expert_id < mtp_moe.expert_count; ++expert_id)
            {
                const std::string expert = speculative_expert_prefix(0, expert_id);
                status = add_mxfp4_expert(mapping,
                                          archive,
                                          expert + "gate_up.weight",
                                          artifact_mtp_experts + "gate_up.blocks",
                                          artifact_mtp_experts + "gate_up.scales",
                                          expert_id,
                                          mtp_moe.intermediate_size * 2,
                                          descriptor.hidden_size,
                                          expert_load_flags);
                if (!status)
                    return status.error();
                status = add_mxfp4_expert(mapping,
                                          archive,
                                          expert + "down.weight",
                                          artifact_mtp_experts + "down.blocks",
                                          artifact_mtp_experts + "down.scales",
                                          expert_id,
                                          descriptor.hidden_size,
                                          mtp_moe.intermediate_size,
                                          expert_load_flags);
                if (!status)
                    return status.error();
            }
        }
        else if (mtp_moe.expert_weight_dtype == DType::BFloat16)
        {
            status = add_bfloat16_expert_bank(mapping, archive, mtp_target, "gate_up.weight",
                                              mtp_source + "mlp.experts.gate_up_proj", mtp_moe.expert_count,
                                              {mtp_moe.intermediate_size * 2, descriptor.hidden_size});
            if (!status)
                return status.error();
            status = add_bfloat16_expert_bank(mapping, archive, mtp_target, "down.weight",
                                              mtp_source + "mlp.experts.down_proj", mtp_moe.expert_count,
                                              {descriptor.hidden_size, mtp_moe.intermediate_size});
            if (!status)
                return status.error();
        }
        else if (archive.contains_tensor(mtp_source + "mlp.experts.0.gate_proj.weight"))
        {
            for (uint32_t expert_id = 0; expert_id < mtp_moe.expert_count; ++expert_id)
            {
                const std::string expert = speculative_expert_prefix(0, expert_id);
                const std::string expert_source = mtp_source + "mlp.experts." + std::to_string(expert_id) + ".";
                // The draft layer needs one fused gate/up matrix, so the two
                // sources are materialized instead of keeping deferred ranges.
                auto gate = archive.load_tensor(expert_source + "gate_proj.weight");
                if (!gate)
                    return gate.error();
                auto up = archive.load_tensor(expert_source + "up_proj.weight");
                if (!up)
                    return up.error();
                auto gate_up = fuse_expert_gate_up_rows(gate.value(), up.value());
                if (!gate_up)
                    return gate_up.error();
                mapping.emplace(expert + "gate_up.weight", std::move(gate_up).value());
                status = add_tensor(mapping, archive, expert + "down.weight",
                                    expert_source + "down_proj.weight");
                if (!status)
                    return status.error();
            }
        }
        else
        {
            return Error{ErrorCode::UnsupportedModel, "unsupported Qwen4 Exp MTP Expert weight encoding"};
        }
    }
    return mapping;
}

} // namespace moe
} // namespace ncnn
