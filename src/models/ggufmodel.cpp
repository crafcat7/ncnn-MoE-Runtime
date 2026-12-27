#include "ggufmodel.h"
#include "ggufmodel_gptoss.h"
#include "ggufmodel_qwen.h"
#include "ggufmodel_qwen3.h"
#include "json.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <cmath>
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace ncnn {
namespace moe {

static bool gguf_extension(const FilePath& path)
{
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return extension == ".gguf";
}

bool has_gguf_source(const FilePath& path)
{
    if (gguf_extension(path))
        return true;
    if (!fs_is_directory(path))
        return false;
    std::vector<FilePath> entries;
    if (!fs_list_directory(path, &entries))
        return false;
    bool found = false;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        if (!fs_is_regular_file(entries[i]))
            continue;
        if (entries[i].extension().string() == ".safetensors")
            return false;
        if (gguf_extension(entries[i]))
            found = true;
    }
    return found;
}

// NVFP4 stores its block scales inline. Only an external scalar of exactly
// one can be omitted without changing the projected values.
bool gguf_unit_scale(const GgufArchive& archive, const std::string& name, const GgufTensorInfo& info)
{
    if (info.dtype != DType::Float32 || info.shape.size() != 1 || info.shape[0] != 1
        || info.size != 4 || !str_ends_with(name, ".scale"))
        return false;

    const auto* weight = archive.find(name.substr(0, name.size() - 6) + ".weight");
    if (!weight || weight->dtype != DType::NvFp4 || weight->shape.size() != 2
        || info.offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()))
        return false;

    std::ifstream stream = fs_open_ifstream(info.path, std::ios::binary);
    unsigned char bytes[4];
    return stream.seekg(static_cast<std::streamoff>(info.offset))
           && stream.read(reinterpret_cast<char*>(bytes), sizeof(bytes))
           && bytes[0] == 0 && bytes[1] == 0 && bytes[2] == 0x80 && bytes[3] == 0x3f;
}

bool gguf_layer_name(StringView name, StringView& number, StringView& suffix) noexcept
{
    number = {};
    suffix = {};
    if (!str_starts_with(name.data(), name.size(), "blk."))
        return false;
    const size_t separator = name.find('.', 4);
    if (separator == StringView::npos)
        return false;
    const StringView layer = name.substr(4, separator - 4);
    const StringView role = name.substr(separator + 1);
    if (layer.empty() || role.empty()
        || !std::all_of(layer.begin(), layer.end(), [](char c) { return c >= '0' && c <= '9'; })
        || std::any_of(role.begin(), role.end(), [](char c) { return c == '\n' || c == '\r'; }))
        return false;
    number = layer;
    suffix = role;
    return true;
}

static Result<std::string> metadata_json(const GgufMetadataValue& value)
{
    if (const auto* string = value.string())
        return json_escape(*string);
    if (const auto* array = value.array())
    {
        std::string result = "[";
        for (const auto& item : *array)
        {
            auto encoded = metadata_json(item);
            if (!encoded)
                return encoded.error();
            if (result.size() != 1)
                result += ',';
            result += encoded.value();
        }
        return result + ']';
    }
    if (const auto number = value.number())
    {
        if (!std::isfinite(*number))
            return Error{ErrorCode::InvalidModel, "non-finite GGUF model metadata"};
        std::ostringstream stream;
        stream << std::setprecision(17) << *number;
        return stream.str();
    }
    return Error{ErrorCode::InvalidModel, "invalid GGUF model metadata type"};
}

static Result<std::string> deepseek_gguf_manifest(const GgufArchive& archive)
{
    const auto* architecture = archive.find_metadata("general.architecture");
    if (!architecture || !architecture->string() || *architecture->string() != "deepseek4")
        return Error{ErrorCode::UnsupportedModel, "direct GGUF loading currently requires deepseek4 architecture"};
    const auto* tokens = archive.find_metadata("tokenizer.ggml.tokens");
    if (!tokens || !tokens->array() || tokens->array()->empty())
        return Error{ErrorCode::InvalidModel, "GGUF tokenizer vocabulary is missing"};
    const auto* blocks = archive.find_metadata("deepseek4.block_count");
    const auto total_layers = blocks ? blocks->unsigned_integer() : nullopt;
    const auto* mtp_layers = archive.find_metadata("deepseek4.nextn_predict_layers");
    const auto draft_layers = mtp_layers ? mtp_layers->unsigned_integer() : Optional<uint64_t>(0);
    if (!total_layers || !draft_layers || *draft_layers >= *total_layers || *total_layers > archive.tensor_infos().size())
        return Error{ErrorCode::InvalidModel, "invalid DeepSeek GGUF target/MTP layer counts"};
    const uint64_t target_layers = *total_layers - *draft_layers;
    std::string result = "{\"model_type\":\"deepseek_v4\",\"expert_dtype\":\"fp4\",\"scoring_func\":\"sqrtsoftplus\",\"vocab_size\":"
                         + std::to_string(tokens->array()->size());
    const std::pair<const char*, const char*> fields[] = {
        {"block_count", "num_hidden_layers"},
        {"context_length", "max_position_embeddings"},
        {"embedding_length", "hidden_size"},
        {"expert_count", "n_routed_experts"},
        {"expert_used_count", "num_experts_per_tok"},
        {"expert_shared_count", "n_shared_experts"},
        {"expert_feed_forward_length", "moe_intermediate_size"},
        {"expert_weights_scale", "routed_scaling_factor"},
        {"attention.head_count", "num_attention_heads"},
        {"attention.head_count_kv", "num_key_value_heads"},
        {"attention.key_length", "head_dim"},
        {"attention.q_lora_rank", "q_lora_rank"},
        {"attention.output_group_count", "o_groups"},
        {"attention.output_lora_rank", "o_lora_rank"},
        {"attention.sliding_window", "sliding_window"},
        {"attention.indexer.head_count", "index_n_heads"},
        {"attention.indexer.key_length", "index_head_dim"},
        {"attention.indexer.top_k", "index_topk"},
        {"rope.dimension_count", "qk_rope_head_dim"},
        {"rope.freq_base", "rope_theta"},
        {"attention.compress_rope_freq_base", "compress_rope_theta"},
        {"attention.compress_ratios", "compress_ratios"},
        {"attention.layer_norm_rms_epsilon", "rms_norm_eps"},
        {"hyper_connection.count", "hc_mult"},
        {"hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters"},
        {"hyper_connection.epsilon", "hc_eps"},
        {"hash_layer_count", "num_hash_layers"}};
    for (const auto& field : fields)
    {
        const char* source = field.first;
        const char* target = field.second;
        const auto* value = archive.find_metadata(std::string("deepseek4.") + source);
        if (!value)
            return Error{ErrorCode::InvalidModel, std::string("missing GGUF model metadata: deepseek4.") + source};
        auto encoded = metadata_json(*value);
        if (!encoded)
            return encoded.error();
        if (StringView(source) == "block_count")
        {
            result += ",\"num_hidden_layers\":" + std::to_string(target_layers);
        }
        else
            result += ",\"" + std::string(target) + "\":" + encoded.value();
    }
    const auto* gating = archive.find_metadata("deepseek4.expert_gating_func");
    if (!gating || gating->unsigned_integer() != 4)
        return Error{ErrorCode::UnsupportedModel, "unsupported DeepSeek GGUF routing score function"};
    const auto* normalized = archive.find_metadata("deepseek4.expert_weights_norm");
    if (!normalized || normalized->boolean() != true)
        return Error{ErrorCode::UnsupportedModel, "DeepSeek GGUF requires normalized selected Expert weights"};
    const auto* clamp = archive.find_metadata("deepseek4.swiglu_clamp_exp");
    if (!clamp)
        return Error{ErrorCode::InvalidModel, "missing DeepSeek GGUF SwiGLU clamp"};
    Optional<double> limit = clamp->number();
    if (const auto* values = clamp->array())
    {
        if (values->size() < target_layers)
            return Error{ErrorCode::InvalidModel, "DeepSeek GGUF SwiGLU clamp array is shorter than its target layers"};
        for (size_t i = 0; i < target_layers; ++i)
        {
            const auto number = (*values)[i].number();
            if (!number || (limit && *number != *limit))
                return Error{ErrorCode::UnsupportedModel, "nonuniform DeepSeek GGUF SwiGLU clamps are unsupported"};
            limit = number;
        }
    }
    if (!limit || !std::isfinite(*limit) || *limit <= 0)
        return Error{ErrorCode::InvalidModel, "invalid DeepSeek GGUF SwiGLU clamp"};
    if (const auto* shared_clamp = archive.find_metadata("deepseek4.swiglu_clamp_shexp"))
    {
        if (const auto* values = shared_clamp->array())
        {
            if (values->size() < target_layers)
                return Error{ErrorCode::InvalidModel, "DeepSeek GGUF shared clamp array is shorter than its target layers"};
            for (size_t i = 0; i < target_layers; ++i)
                if ((*values)[i].number() != limit)
                    return Error{ErrorCode::UnsupportedModel, "DeepSeek GGUF requires the same routed and shared Expert clamps"};
        }
        else if (shared_clamp->number() != limit)
            return Error{ErrorCode::UnsupportedModel, "DeepSeek GGUF requires the same routed and shared Expert clamps"};
    }
    const auto* scaling = archive.find_metadata("deepseek4.rope.scaling.type");
    if (!scaling || !scaling->string() || *scaling->string() != "yarn")
        return Error{ErrorCode::UnsupportedModel, "DeepSeek GGUF requires explicit YaRN scaling metadata"};
    result += ",\"swiglu_limit\":" + std::to_string(*limit) + ",\"rope_scaling\":{\"type\":\"yarn\"";
    static const std::pair<const char*, const char*> rope_fields[] = {
        {"factor", "factor"},
        {"original_context_length", "original_max_position_embeddings"},
        {"yarn_beta_fast", "beta_fast"},
        {"yarn_beta_slow", "beta_slow"}};
    for (const auto& rope_field : rope_fields)
    {
        const char* source = rope_field.first;
        const char* target = rope_field.second;
        const auto* value = archive.find_metadata(std::string("deepseek4.rope.scaling.") + source);
        if (!value)
            return Error{ErrorCode::InvalidModel, std::string("missing GGUF RoPE metadata: ") + source};
        auto encoded = metadata_json(*value);
        if (!encoded)
            return encoded.error();
        result += ",\"" + std::string(target) + "\":" + encoded.value();
    }
    return result + "}}";
}

static Result<std::string> deepseek_gguf_tensor_name(const std::string& name,
                                                     StringView number,
                                                     StringView suffix)
{
    static const std::unordered_map<std::string, std::string> roots = {
        {"token_embd.weight", "embed.weight"},
        {"output_norm.weight", "norm.weight"},
        {"output.weight", "head.weight"},
        {"output_hc_fn.weight", "hc_head_fn"},
        {"output_hc_base.weight", "hc_head_base"},
        {"output_hc_scale.weight", "hc_head_scale"}};
    const auto found_root = roots.find(name);
    if (found_root != roots.end())
        return found_root->second;
    static const std::unordered_map<std::string, std::string> fields = {
        {"hc_attn_fn.weight", "hc_attn_fn"},
        {"hc_attn_base.weight", "hc_attn_base"},
        {"hc_attn_scale.weight", "hc_attn_scale"},
        {"hc_ffn_fn.weight", "hc_ffn_fn"},
        {"hc_ffn_base.weight", "hc_ffn_base"},
        {"hc_ffn_scale.weight", "hc_ffn_scale"},
        {"attn_sinks.weight", "attn.attn_sink"},
        {"attn_q_a.weight", "attn.wq_a.weight"},
        {"attn_q_b.weight", "attn.wq_b.weight"},
        {"attn_q_a_norm.weight", "attn.q_norm.weight"},
        {"attn_kv.weight", "attn.wkv.weight"},
        {"attn_kv_norm.weight", "attn.kv_norm.weight"},
        {"attn_kv_a_norm.weight", "attn.kv_norm.weight"},
        {"attn_output_a.weight", "attn.wo_a.weight"},
        {"attn_output_b.weight", "attn.wo_b.weight"},
        {"attn_compressor_ape.weight", "attn.compressor.ape"},
        {"attn_compressor_kv.weight", "attn.compressor.wkv.weight"},
        {"attn_compressor_gate.weight", "attn.compressor.wgate.weight"},
        {"attn_compressor_norm.weight", "attn.compressor.norm.weight"},
        {"indexer.attn_q_b.weight", "attn.indexer.wq_b.weight"},
        {"indexer.proj.weight", "attn.indexer.weights_proj.weight"},
        {"indexer_compressor_ape.weight", "attn.indexer.compressor.ape"},
        {"indexer_compressor_kv.weight", "attn.indexer.compressor.wkv.weight"},
        {"indexer_compressor_gate.weight", "attn.indexer.compressor.wgate.weight"},
        {"indexer_compressor_norm.weight", "attn.indexer.compressor.norm.weight"},
        {"attn_norm.weight", "attn_norm.weight"},
        {"ffn_norm.weight", "ffn_norm.weight"},
        {"ffn_gate_inp.weight", "ffn.gate.weight"},
        {"exp_probs_b.bias", "ffn.gate.bias"},
        {"exp_probs_b_vl.bias", "ffn.gate.bias_vl"},
        {"ffn_gate_tid2eid.weight", "ffn.gate.tid2eid"},
        {"ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight"},
        {"ffn_up_shexp.weight", "ffn.shared_experts.w3.weight"},
        {"ffn_down_shexp.weight", "ffn.shared_experts.w2.weight"}};
    const auto found_field = fields.find(std::string(suffix));
    if (found_field != fields.end() && !number.empty())
        return "layers." + std::string(number) + "." + found_field->second;
    return Error{ErrorCode::UnsupportedModel, "unsupported DeepSeek GGUF tensor: " + name};
}

SafetensorInfo::SafetensorInfo(const GgufTensorInfo& info)
    : SafetensorInfo(info, info.shape, info.offset, info.size)
{
}

SafetensorInfo::SafetensorInfo(const GgufTensorInfo& info, std::vector<uint32_t> dims, uint64_t start, uint64_t bytes)
    : path(info.path), shape(std::move(dims)), offset(start), size(bytes), gguf_dtype(info.dtype)
{
    switch (info.dtype)
    {
    case DType::Float32: dtype = "F32"; break;
    case DType::Float16: dtype = "F16"; break;
    case DType::Int32: dtype = "I32"; break;
    case DType::BFloat16: dtype = "BF16"; break;
    case DType::MxFp4: dtype = "MXFP4"; break;
    default: dtype = "U8"; break;
    }
}

static Result<std::unordered_map<std::string, SafetensorInfo>> deepseek_gguf_tensors(const GgufArchive& archive)
{
    const size_t maximum_tensor_aliases = 1024 * 1024;
    auto manifest = deepseek_gguf_manifest(archive);
    if (!manifest)
        return manifest.error();
    const auto* layers = archive.find_metadata("deepseek4.block_count");
    const auto* experts = archive.find_metadata("deepseek4.expert_count");
    const auto layer_count = layers ? layers->unsigned_integer() : nullopt;
    const auto expert_count = experts ? experts->unsigned_integer() : nullopt;
    if (!layer_count || !expert_count || *expert_count == 0 || *expert_count > UINT32_MAX)
        return Error{ErrorCode::InvalidModel, "invalid GGUF layer or Expert count"};
    const auto* mtp = archive.find_metadata("deepseek4.nextn_predict_layers");
    const uint64_t target_layers = *layer_count - (mtp ? mtp->unsigned_integer().value_or(0) : 0);
    std::unordered_map<std::string, SafetensorInfo> result;
    for (const auto& entry : archive.tensor_infos())
    {
        const std::string& name = entry.first;
        const GgufTensorInfo& info = entry.second;
        if (gguf_unit_scale(archive, name, info))
            continue;
        StringView number;
        StringView suffix;
        const bool block_tensor = gguf_layer_name(name, number, suffix);
        if (block_tensor)
        {
            uint64_t layer = 0;
            if (!parse_u64(number.data(), number.data() + number.size(), &layer) || layer >= *layer_count)
                return Error{ErrorCode::InvalidModel, "GGUF tensor exceeds target layer count: " + name};
            if (layer >= target_layers)
                continue;
        }
        StringView role;
        if (suffix == "ffn_gate_exps.weight")
            role = "w1";
        else if (suffix == "ffn_up_exps.weight")
            role = "w3";
        else if (suffix == "ffn_down_exps.weight")
            role = "w2";
        if (block_tensor && !role.empty())
        {
            if (info.shape.size() != 3 || info.shape[0] != *expert_count || info.size % *expert_count != 0)
                return Error{ErrorCode::InvalidModel, "invalid GGUF Expert bank: " + name};
            if (*expert_count > maximum_tensor_aliases - std::min(result.size(), maximum_tensor_aliases))
                return Error{ErrorCode::InvalidModel, "GGUF Expert aliases exceed the supported catalog size"};
            const uint64_t slice_size = info.size / *expert_count;
            for (uint32_t expert = 0; expert < *expert_count; ++expert)
            {
                const std::string target = "layers." + std::string(number) + ".ffn.experts." + std::to_string(expert) + "." + std::string(role) + ".weight";
                SafetensorInfo slice{info, {info.shape[1], info.shape[2]}, info.offset + expert * slice_size, slice_size};
                if (!result.emplace(target, std::move(slice)).second)
                    return Error{ErrorCode::InvalidModel, "duplicate mapped GGUF tensor: " + target};
            }
            continue;
        }
        auto target = deepseek_gguf_tensor_name(name, number, suffix);
        if (!target)
            return target.error();
        if (result.size() >= maximum_tensor_aliases)
            return Error{ErrorCode::InvalidModel, "GGUF tensor aliases exceed the supported catalog size"};
        SafetensorInfo tensor(info);
        if (!result.emplace(target.value(), std::move(tensor)).second)
            return Error{ErrorCode::InvalidModel, "duplicate mapped GGUF tensor: " + target.value()};
    }
    return result;
}

struct GgufModelEntry
{
    const char* architecture;
    Result<std::string> (*manifest)(const GgufArchive&);
    Result<std::unordered_map<std::string, SafetensorInfo>> (*tensors)(const GgufArchive&);
};

static Result<const GgufModelEntry*> gguf_model_entry(const GgufArchive& archive)
{
    static const GgufModelEntry entries[] = {
        {"deepseek4", deepseek_gguf_manifest, deepseek_gguf_tensors},
        {"gpt-oss", gguf_gpt_oss_manifest, gguf_gpt_oss_tensors},
        {"qwen3", gguf_qwen3_manifest, gguf_qwen3_tensors},
        {"qwen35", gguf_qwen_manifest, gguf_qwen_tensors},
        {"qwen35moe", gguf_qwen_manifest, gguf_qwen_tensors},
        {"qwen4exp", gguf_qwen_manifest, gguf_qwen_tensors},
        {"qwen4moe", gguf_qwen_manifest, gguf_qwen_tensors},
        {"clip", nullptr, nullptr}};
    const auto* architecture = archive.find_metadata("general.architecture");
    if (!architecture || !architecture->string())
        return Error{ErrorCode::InvalidModel, "GGUF model architecture is missing"};
    for (const auto& entry : archive.metadata_values())
    {
        std::string lower = entry.first;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (lower.find("hadamard") != std::string::npos)
            return Error{ErrorCode::UnsupportedModel, "Hadamard-transformed GGUF weights are unsupported"};
    }
    for (const auto& entry : entries)
        if (*architecture->string() == entry.architecture)
            return &entry;
    return Error{ErrorCode::UnsupportedModel, "unsupported GGUF model architecture: " + *architecture->string()};
}

static uint32_t mmproj_u32(const GgufArchive& archive, const char* key, uint32_t def) noexcept
{
    const auto* field = archive.find_metadata(key);
    const auto val = field ? field->unsigned_integer() : nullopt;
    if (!val || *val > UINT32_MAX)
        return def;
    return static_cast<uint32_t>(*val);
}

static float mmproj_f32(const GgufArchive& archive, const char* key, float def) noexcept
{
    const auto* field = archive.find_metadata(key);
    const auto val = field ? field->number() : nullopt;
    if (!val || !std::isfinite(*val))
        return def;
    return static_cast<float>(*val);
}

static void mmproj_rgb(const GgufArchive& archive, const char* key, float out[3]) noexcept
{
    const auto* field = archive.find_metadata(key);
    const auto* arr = field ? field->array() : nullptr;
    if (!arr || arr->size() != 3)
        return;
    for (size_t i = 0; i < 3; ++i)
    {
        const auto val = (*arr)[i].number();
        if (!val || !std::isfinite(*val))
            return;
    }
    for (size_t i = 0; i < 3; ++i)
        out[i] = static_cast<float>(*(*arr)[i].number());
}

static Result<VisArch> mmproj_vis_arch(const GgufArchive& archive)
{
    if (const auto* pt = archive.find_metadata("clip.projector_type"))
    {
        if (pt->string())
        {
            std::string lower = *pt->string();
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            if (str_starts_with(lower.data(), lower.size(), "qwen"))
                return VisArch::Qwen;
            if (str_starts_with(lower.data(), lower.size(), "deepseek"))
                return VisArch::DeepSeek;
            return Error{ErrorCode::UnsupportedModel, "unsupported mmproj projector_type: " + *pt->string()};
        }
    }
    if (archive.find("v.blk.0.ffn_gate.weight") != nullptr
        && archive.find("v.position_embd.weight") == nullptr)
        return VisArch::DeepSeek;
    return VisArch::Qwen;
}

Result<MmCfg> gguf_mmproj_config(const GgufArchive& archive,
                                 VisArch expected_arch,
                                 uint32_t text_hidden,
                                 StringView manifest_json)
{
    const auto* arch = archive.find_metadata("general.architecture");
    if (!arch || !arch->string() || *arch->string() != "clip")
        return Error{ErrorCode::UnsupportedModel, "mmproj GGUF requires general.architecture=clip"};
    const auto* has_vis = archive.find_metadata("clip.has_vision_encoder");
    if (has_vis && has_vis->boolean() == false)
        return Error{ErrorCode::UnsupportedModel, "mmproj GGUF has no vision encoder"};
    auto proj_arch = mmproj_vis_arch(archive);
    if (!proj_arch)
        return proj_arch.error();
    if (proj_arch.value() != expected_arch)
        return Error{ErrorCode::UnsupportedModel, "mmproj vision architecture does not match main model"};

    VitCfg v;
    v.arch = expected_arch;
    v.depth = mmproj_u32(archive, "clip.vision.block_count", 0);
    v.dim = mmproj_u32(archive, "clip.vision.embedding_length", 0);
    v.nh = mmproj_u32(archive, "clip.vision.attention.head_count", 0);
    v.kv_nh = v.nh;
    v.inter = mmproj_u32(archive, "clip.vision.feed_forward_length", 0);
    v.patch = mmproj_u32(archive, "clip.vision.patch_size", 0);
    v.out_dim = mmproj_u32(archive, "clip.vision.projection_dim", text_hidden);
    v.eps = mmproj_f32(archive, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    v.theta = mmproj_f32(archive, "clip.vision.rope.freq_base", 10000.0f);
    if (v.nh != 0)
        v.hd = v.dim / v.nh;

    MmCfg cfg;
    cfg.vis_mode = VisMode::Continuous;
    if (expected_arch == VisArch::DeepSeek)
    {
        v.merge = mmproj_u32(archive, "clip.vision.spatial_merge_size",
                             mmproj_u32(archive, "clip.vision.downsample_ratio", 3));
        v.tp = 1;
        v.pos_sz = 0;
        cfg.in_mods = MmModImage;
        cfg.uses_mrope = false;
    }
    else
    {
        v.merge = mmproj_u32(archive, "clip.vision.spatial_merge_size", 2);
        v.tp = mmproj_u32(archive, "clip.vision.temporal_patch_size",
                          archive.find("v.patch_embd.weight.1") != nullptr ? 2u : 1u);
        if (const auto* pos = archive.find("v.position_embd.weight"))
        {
            if (!pos->shape.empty())
                v.pos_sz = pos->shape[0];
        }
        if (v.pos_sz == 0)
            return Error{ErrorCode::InvalidModel, "unsupported mmproj GGUF vision dimensions"};
        cfg.in_mods = MmModImage | MmModVideo;
        cfg.uses_mrope = true;
        cfg.min_px = mmproj_u32(archive, "clip.vision.image_min_pixels", 65536u);
        cfg.max_px = mmproj_u32(archive, "clip.vision.image_max_pixels", 16777216u);
    }

    if (v.depth == 0 || v.dim == 0 || v.nh == 0 || v.dim % v.nh != 0
        || v.inter == 0 || v.patch == 0 || v.tp == 0 || v.merge == 0
        || v.out_dim != text_hidden)
    {
        return Error{ErrorCode::InvalidModel, "unsupported mmproj GGUF vision dimensions"};
    }

    cfg.vit = v;
    mmproj_rgb(archive, "clip.vision.image_mean", cfg.mean);
    mmproj_rgb(archive, "clip.vision.image_std", cfg.std);

    if (expected_arch == VisArch::Qwen)
    {
        const auto img_id = json_integer(manifest_json, "image_token_id");
        if (img_id && *img_id >= 0)
            cfg.img_tok = static_cast<int32_t>(*img_id);
        const auto vid_id = json_integer(manifest_json, "video_token_id");
        if (vid_id && *vid_id >= 0)
            cfg.vid_tok = static_cast<int32_t>(*vid_id);
        const auto start_id = json_integer(manifest_json, "vision_start_token_id");
        if (start_id && *start_id >= 0)
            cfg.vis_start = static_cast<int32_t>(*start_id);
        const auto end_id = json_integer(manifest_json, "vision_end_token_id");
        if (end_id && *end_id >= 0)
            cfg.vis_end = static_cast<int32_t>(*end_id);
    }
    return cfg;
}

static bool map_mmproj_block_tensor(const std::string& name,
                                    const char* blk_prefix,
                                    bool ds,
                                    std::string& target)
{
    static const char* const k_prefix = "v.blk.";
    if (!str_starts_with(name.data(), name.size(), k_prefix))
        return false;
    const size_t dot = name.find('.', 6);
    if (dot == std::string::npos)
        return false;
    const StringView idx(name.data() + 6, dot - 6);
    if (idx.empty())
        return false;
    for (char c : idx)
    {
        if (c < '0' || c > '9')
            return false;
    }
    const StringView role(name.data() + dot + 1, name.size() - dot - 1);
    static const std::pair<const char*, const char*> k_qwen_blk[] = {
        {"ln1.weight", ".norm1.weight"},
        {"ln1.bias", ".norm1.bias"},
        {"ln2.weight", ".norm2.weight"},
        {"ln2.bias", ".norm2.bias"},
        {"attn_qkv.weight", ".attn.qkv.weight"},
        {"attn_qkv.bias", ".attn.qkv.bias"},
        {"attn_out.weight", ".attn.proj.weight"},
        {"attn_out.bias", ".attn.proj.bias"},
        {"ffn_up.weight", ".mlp.linear_fc1.weight"},
        {"ffn_up.bias", ".mlp.linear_fc1.bias"},
        {"ffn_down.weight", ".mlp.linear_fc2.weight"},
        {"ffn_down.bias", ".mlp.linear_fc2.bias"}};
    static const std::pair<const char*, const char*> k_ds_blk[] = {
        {"ln1.weight", ".norm1.weight"},
        {"ln1.bias", ".norm1.bias"},
        {"ln2.weight", ".norm2.weight"},
        {"ln2.bias", ".norm2.bias"},
        {"attn_qkv.weight", ".attn.qkv.weight"},
        {"attn_qkv.bias", ".attn.qkv.bias"},
        {"attn_out.weight", ".attn.proj.weight"},
        {"attn_out.bias", ".attn.proj.bias"},
        {"ffn_gate.weight", ".mlp.gate_proj.weight"},
        {"ffn_up.weight", ".mlp.up_proj.weight"},
        {"ffn_down.weight", ".mlp.down_proj.weight"}};
    const std::pair<const char*, const char*>* table = ds ? k_ds_blk : k_qwen_blk;
    const size_t count = ds ? (sizeof(k_ds_blk) / sizeof(k_ds_blk[0]))
                            : (sizeof(k_qwen_blk) / sizeof(k_qwen_blk[0]));
    for (size_t i = 0; i < count; ++i)
    {
        if (role == table[i].first)
        {
            target = std::string(blk_prefix) + std::string(idx) + table[i].second;
            return true;
        }
    }
    return false;
}

static Result<void> concat_mmproj_qkv(std::unordered_map<std::string, SafetensorInfo>& out,
                                      const GgufArchive& archive,
                                      const char* blk_prefix,
                                      uint32_t layer,
                                      const char* src_suffix,
                                      const char* dst_suffix)
{
    const std::string base = "v.blk." + std::to_string(layer) + ".";
    const GgufTensorInfo* q = archive.find(base + "attn_q" + src_suffix);
    const GgufTensorInfo* k = archive.find(base + "attn_k" + src_suffix);
    const GgufTensorInfo* v = archive.find(base + "attn_v" + src_suffix);
    if (!q || !k || !v)
        return {};
    if (q->shape.empty() || q->shape.size() != k->shape.size() || q->shape.size() != v->shape.size())
        return Error{ErrorCode::InvalidModel, "mmproj split Q/K/V rank mismatch at layer " + std::to_string(layer)};
    for (size_t d = 1; d < q->shape.size(); ++d)
    {
        if (k->shape[d] != q->shape[d] || v->shape[d] != q->shape[d])
            return Error{ErrorCode::InvalidModel, "mmproj split Q/K/V shape mismatch at layer " + std::to_string(layer)};
    }
    auto transform = std::make_shared<GgufTensorTransform>();
    transform->sources.emplace_back(*q);
    transform->sources.emplace_back(*k);
    transform->sources.emplace_back(*v);
    std::vector<uint32_t> shape = q->shape;
    shape[0] = q->shape[0] + k->shape[0] + v->shape[0];
    SafetensorInfo fused(*q, std::move(shape), q->offset, q->size + k->size + v->size);
    fused.transform = std::move(transform);
    out.emplace(std::string(blk_prefix) + std::to_string(layer) + dst_suffix, std::move(fused));
    return {};
}

static Result<std::unordered_map<std::string, SafetensorInfo>> gguf_mmproj_tensors(const GgufArchive& archive)
{
    auto proj_arch = mmproj_vis_arch(archive);
    if (!proj_arch)
        return proj_arch.error();
    const bool ds = proj_arch.value() == VisArch::DeepSeek;
    const char* blk_prefix = ds ? "model.vision.blocks." : "model.visual.blocks.";
    static const std::pair<const char*, const char*> k_qwen_root[] = {
        {"v.patch_embd.weight", "model.visual.patch_embed.proj.weight"},
        {"v.patch_embd.weight.1", "model.visual.patch_embed.proj.weight.1"},
        {"v.patch_embd.bias", "model.visual.patch_embed.proj.bias"},
        {"v.position_embd.weight", "model.visual.pos_embed.weight"},
        {"v.post_ln.weight", "model.visual.merger.norm.weight"},
        {"v.post_ln.bias", "model.visual.merger.norm.bias"},
        {"mm.0.weight", "model.visual.merger.linear_fc1.weight"},
        {"mm.0.bias", "model.visual.merger.linear_fc1.bias"},
        {"mm.2.weight", "model.visual.merger.linear_fc2.weight"},
        {"mm.2.bias", "model.visual.merger.linear_fc2.bias"}};
    static const std::pair<const char*, const char*> k_ds_root[] = {
        {"v.patch_embd.weight", "model.vision.patch_embed.proj.weight"},
        {"v.patch_embd.bias", "model.vision.patch_embed.proj.bias"},
        {"v.post_ln.weight", "model.vision.norm.weight"},
        {"v.post_ln.bias", "model.vision.norm.bias"},
        {"mm.0.weight", "model.aligner.w1.weight"},
        {"mm.0.bias", "model.aligner.w1.bias"},
        {"mm.2.weight", "model.aligner.w2.weight"},
        {"mm.2.bias", "model.aligner.w2.bias"}};
    const std::pair<const char*, const char*>* root_map = ds ? k_ds_root : k_qwen_root;
    const size_t root_count = ds ? (sizeof(k_ds_root) / sizeof(k_ds_root[0]))
                                 : (sizeof(k_qwen_root) / sizeof(k_qwen_root[0]));
    std::unordered_map<std::string, SafetensorInfo> result;
    for (const auto& entry : archive.tensor_infos())
    {
        const std::string& name = entry.first;
        std::string target;
        for (size_t i = 0; i < root_count; ++i)
        {
            if (name == root_map[i].first)
            {
                target = root_map[i].second;
                break;
            }
        }
        if (target.empty() && !map_mmproj_block_tensor(name, blk_prefix, ds, target))
            continue;
        result.emplace(std::move(target), SafetensorInfo(entry.second));
    }

    const uint32_t depth = mmproj_u32(archive, "clip.vision.block_count", 0);
    for (uint32_t i = 0; i < depth; ++i)
    {
        const std::string qkv_w = std::string(blk_prefix) + std::to_string(i) + ".attn.qkv.weight";
        if (result.find(qkv_w) == result.end())
        {
            auto st = concat_mmproj_qkv(result, archive, blk_prefix, i, ".weight", ".attn.qkv.weight");
            if (!st)
                return st.error();
            st = concat_mmproj_qkv(result, archive, blk_prefix, i, ".bias", ".attn.qkv.bias");
            if (!st)
                return st.error();
        }
    }
    return result;
}

Result<std::string> gguf_model_manifest(const GgufArchive& archive)
{
    auto entry = gguf_model_entry(archive);
    if (!entry)
        return entry.error();
    if (!entry.value()->manifest)
        return Error{ErrorCode::UnsupportedModel, std::string("unsupported GGUF model architecture: ") + entry.value()->architecture};
    return entry.value()->manifest(archive);
}

Result<std::unordered_map<std::string, SafetensorInfo>> gguf_model_tensors(const GgufArchive& archive)
{
    auto entry = gguf_model_entry(archive);
    if (!entry)
        return entry.error();
    if (!entry.value()->tensors)
        return gguf_mmproj_tensors(archive);
    return entry.value()->tensors(archive);
}

} // namespace moe
} // namespace ncnn
