#include "models/modeladapter_nemotronh.h"

#include "models/modeladapter.h"
#include "models/json.h"
#include "models/safetensors.h"
#include "models/tensornames.h"
#include "multimodal/mm.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

static constexpr const char* mxfp4_sidecar_filename = "ncnn-moe-nemotron-h-mxfp4.safetensors";

struct NemotronHConfig
{
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t num_hidden_layers = 0;
    std::string pattern;
    float norm_epsilon = 1e-5f;
    uint32_t max_position_embeddings = 262144;
    bool tie_word_embeddings = false;
    DType activation_dtype = DType::BFloat16;

    // Attention ('*') parameters.
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    bool attention_bias = false;

    // Mamba-2 ('M') parameters.
    uint32_t mamba_num_heads = 0;
    uint32_t mamba_head_dim = 0;
    uint32_t n_groups = 1;
    uint32_t ssm_state_size = 0;
    uint32_t conv_kernel = 4;
    float dt_min = 0.0f;
    float dt_max = std::numeric_limits<float>::infinity();

    // MoE ('E') parameters.
    uint32_t n_routed_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t moe_intermediate_size = 0;
    uint32_t n_shared_experts = 0;
    uint32_t moe_shared_expert_intermediate_size = 0;
    uint32_t n_group = 1;
    uint32_t topk_group = 1;
    bool norm_topk_prob = false;
    float routed_scaling_factor = 1.0f;
    ExpertActivation activation = ExpertActivation::Relu2;

    // Optional dense ('-') parameters.
    uint32_t intermediate_size = 0;
};

static Result<NemotronHConfig> parse_config(const std::string& json)
{
    NemotronHConfig cfg;
    auto vocab = read_manifest_uint32(json, "vocab_size", "nemotron_h: ");
    if (!vocab)
        return vocab.error();
    cfg.vocab_size = vocab.value();

    auto hidden = read_manifest_uint32(json, "hidden_size", "nemotron_h: ");
    if (!hidden)
        return hidden.error();
    cfg.hidden_size = hidden.value();

    auto layers = read_manifest_uint32(json, "num_hidden_layers", "nemotron_h: ");
    if (!layers)
        return layers.error();
    cfg.num_hidden_layers = layers.value();

    auto pattern = read_manifest_string(json, "hybrid_override_pattern", "nemotron_h: ");
    if (!pattern)
        return pattern.error();
    cfg.pattern = pattern.value();
    if (cfg.pattern.size() != cfg.num_hidden_layers)
        return Error{ErrorCode::InvalidModel, "nemotron_h hybrid_override_pattern length does not match num_hidden_layers"};

    cfg.norm_epsilon = optional_manifest_float(json, "layer_norm_epsilon",
                                               optional_manifest_float(json, "rms_norm_eps", 1e-5f));
    if (auto max_pos = read_manifest_uint32(json, "max_position_embeddings", "nemotron_h: "))
        cfg.max_position_embeddings = max_pos.value();
    if (auto tie = read_manifest_bool(json, "tie_word_embeddings", "nemotron_h: "))
        cfg.tie_word_embeddings = tie.value();

    auto act_dtype = read_manifest_string(json, "dtype", "nemotron_h: ");
    if (!act_dtype)
        act_dtype = read_manifest_string(json, "torch_dtype", "nemotron_h: ");
    if (!act_dtype || act_dtype.value() == "bfloat16")
        cfg.activation_dtype = DType::BFloat16;
    else if (act_dtype.value() == "float32")
        cfg.activation_dtype = DType::Float32;
    else
        return Error{ErrorCode::UnsupportedModel, "nemotron_h supports float32 and bfloat16 activation dtypes"};

    const bool has_attention = cfg.pattern.find('*') != std::string::npos;
    const bool has_mamba = cfg.pattern.find('M') != std::string::npos;
    const bool has_moe = cfg.pattern.find('E') != std::string::npos;
    const bool has_dense = cfg.pattern.find('-') != std::string::npos;
    for (char ch : cfg.pattern)
    {
        if (ch != 'M' && ch != '*' && ch != 'E' && ch != '-')
            return Error{ErrorCode::UnsupportedModel, std::string("unsupported nemotron_h pattern symbol: ") + ch};
    }

    if (has_attention)
    {
        auto heads = read_manifest_uint32(json, "num_attention_heads", "nemotron_h: ");
        if (!heads)
            return heads.error();
        cfg.num_attention_heads = heads.value();
        auto kv_heads = read_manifest_uint32(json, "num_key_value_heads", "nemotron_h: ");
        cfg.num_key_value_heads = kv_heads ? kv_heads.value() : cfg.num_attention_heads;
        if (auto hd = read_manifest_uint32(json, "head_dim", "nemotron_h: "))
            cfg.head_dim = hd.value();
        else if (cfg.num_attention_heads != 0)
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        if (auto bias = read_manifest_bool(json, "attention_bias", "nemotron_h: "))
            cfg.attention_bias = bias.value();
    }

    if (has_mamba)
    {
        auto m_heads = read_manifest_uint32(json, "mamba_num_heads", "nemotron_h: ");
        if (!m_heads)
            return m_heads.error();
        cfg.mamba_num_heads = m_heads.value();
        auto m_dim = read_manifest_uint32(json, "mamba_head_dim", "nemotron_h: ");
        if (!m_dim)
            return m_dim.error();
        cfg.mamba_head_dim = m_dim.value();
        auto groups = read_manifest_uint32(json, "n_groups", "nemotron_h: ");
        if (!groups)
            return groups.error();
        cfg.n_groups = groups.value();
        auto state = read_manifest_uint32(json, "ssm_state_size", "nemotron_h: ");
        if (!state)
            return state.error();
        cfg.ssm_state_size = state.value();
        auto conv = read_manifest_uint32(json, "conv_kernel", "nemotron_h: ");
        if (!conv)
            return conv.error();
        cfg.conv_kernel = conv.value();
        // Reads the two-element time_step_limit pair used by HF Mamba2 configs;
        // config writers spell Infinity as a bare token, a quoted string, or a
        // wrapper object.
        {
            // Pass a view so the result cannot outlive an owning overload's
            // temporary string.
            const std::optional<std::string_view> limit = find_manifest_member(std::string_view(json), "time_step_limit");
            if (limit && !limit->empty() && limit->front() == '[')
            {
                const std::string_view text = *limit;
                float values[2] = {cfg.dt_min, cfg.dt_max};
                size_t position = 1;
                bool parsed = true;
                for (float& value : values)
                {
                    position = skip_space(text, position);
                    const size_t begin = position;
                    if (position >= text.size() || !parse_json_value(text, position))
                    {
                        parsed = false;
                        break;
                    }
                    std::string_view item = text.substr(begin, position - begin);
                    if (const std::optional<std::string_view> wrapped = find_manifest_member(item, "__float__"))
                        item = *wrapped;
                    if (item.size() >= 2 && item.front() == '"' && item.back() == '"')
                        item = item.substr(1, item.size() - 2);
                    const std::string token(item);
                    char* end = nullptr;
                    const float parsed_value = std::strtof(token.c_str(), &end);
                    if (end != token.c_str() + token.size())
                    {
                        parsed = false;
                        break;
                    }
                    value = parsed_value;
                    position = skip_space(text, position);
                    if (position < text.size() && text[position] == ',')
                        ++position;
                }
                if (parsed)
                {
                    cfg.dt_min = values[0];
                    cfg.dt_max = values[1];
                }
            }
        }
    }

    if (has_moe || has_dense)
    {
        auto act = read_manifest_string(json, "mlp_hidden_act", "nemotron_h: ");
        cfg.activation = ExpertActivation::Relu2;
        if (act)
        {
            const std::string& value = act.value();
            if (value == "relu2")
                cfg.activation = ExpertActivation::Relu2;
            else if (value == "silu")
                cfg.activation = ExpertActivation::Silu;
            else if (value == "relu")
                cfg.activation = ExpertActivation::Relu;
            else if (value == "gelu")
                cfg.activation = ExpertActivation::Gelu;
            else if (value == "gelu_tanh" || value == "gelu_pytorch_tanh")
                cfg.activation = ExpertActivation::GeluTanh;
            else
                return Error{ErrorCode::UnsupportedModel, "unsupported nemotron_h activation: " + value};
        }
    }

    if (has_moe)
    {
        auto experts = read_manifest_uint32(json, "n_routed_experts", "nemotron_h: ");
        if (!experts)
            return experts.error();
        cfg.n_routed_experts = experts.value();
        auto top_k = read_manifest_uint32(json, "num_experts_per_tok", "nemotron_h: ");
        if (!top_k)
            return top_k.error();
        cfg.num_experts_per_tok = top_k.value();
        auto moe_inter = read_manifest_uint32(json, "moe_intermediate_size", "nemotron_h: ");
        if (!moe_inter)
            return moe_inter.error();
        cfg.moe_intermediate_size = moe_inter.value();
        if (auto shared = read_manifest_uint32(json, "n_shared_experts", "nemotron_h: "))
            cfg.n_shared_experts = shared.value();
        if (auto shared_inter = read_manifest_uint32(json, "moe_shared_expert_intermediate_size", "nemotron_h: "))
            cfg.moe_shared_expert_intermediate_size = shared_inter.value();
        if (auto n_grp = read_manifest_uint32(json, "n_group", "nemotron_h: "))
            cfg.n_group = n_grp.value();
        if (auto top_grp = read_manifest_uint32(json, "topk_group", "nemotron_h: "))
            cfg.topk_group = top_grp.value();
        if (auto norm_topk = read_manifest_bool(json, "norm_topk_prob", "nemotron_h: "))
            cfg.norm_topk_prob = norm_topk.value();
        cfg.routed_scaling_factor = optional_manifest_float(json, "routed_scaling_factor", 1.0f);
    }

    if (has_dense)
    {
        auto inter = read_manifest_uint32(json, "intermediate_size", "nemotron_h: ");
        if (!inter)
            return inter.error();
        cfg.intermediate_size = inter.value();
    }

    return cfg;
}

static Result<std::optional<SafetensorsArchive>> open_mxfp4_sidecar(const ModelPackage& package)
{
    if (package.root.empty())
        return std::optional<SafetensorsArchive>{};
    const std::filesystem::path path = package.root / mxfp4_sidecar_filename;
    auto exists = optional_artifact_exists(path, "nemotron_h MXFP4 sidecar");
    if (!exists)
        return exists.error();
    if (!exists.value())
        return std::optional<SafetensorsArchive>{};
    auto archive = SafetensorsArchive::open_file(path);
    if (!archive)
        return archive.error();
    return std::optional<SafetensorsArchive>(std::move(archive).value());
}

static Result<DType> resolved_tensor_dtype(const SafetensorsArchive& archive,
                                           const std::string& name,
                                           uint32_t float_flags,
                                           DType fallback)
{
    if (!archive.contains_tensor(name))
        return fallback;
    auto dt = archive.tensor_dtype(name);
    if (!dt)
        return dt.error();
    if (dt.value() == DType::Float32 && has_flag(float_flags, SafetensorLoadConvertFloat32ToBFloat16))
        return DType::BFloat16;
    return dt.value();
}

bool NemotronHModelAdapter::can_load(const ModelManifest& manifest) const
{
    return manifest.model_type == "nemotron_h";
}

Result<MoeModelDescriptor> NemotronHModelAdapter::parse_model(const ModelPackage& package) const
{
    auto cfg_result = parse_config(package.manifest.raw_json);
    if (!cfg_result)
        return cfg_result.error();
    const NemotronHConfig& cfg = cfg_result.value();

    auto archive = SafetensorsArchive::open(package.weights_path.empty() ? package.root : package.weights_path,
                                            package.manifest.raw_json);
    if (!archive)
        return archive.error();
    auto sidecar = open_mxfp4_sidecar(package);
    if (!sidecar)
        return sidecar.error();

    const uint32_t float_flags = cfg.activation_dtype == DType::BFloat16
                                     ? SafetensorLoadConvertFloat32ToBFloat16
                                     : 0u;

    MoeModelDescriptor descriptor;
    descriptor.model_type = "nemotron_h";
    descriptor.hidden_size = cfg.hidden_size;
    descriptor.vocabulary_size = cfg.vocab_size;
    descriptor.norm_epsilon = cfg.norm_epsilon;
    descriptor.final_norm = NormType::RmsNorm;
    descriptor.activation_dtype = cfg.activation_dtype;
    descriptor.kv_cache_dtype = cfg.activation_dtype;
    descriptor.attention_head_count = cfg.num_attention_heads != 0 ? cfg.num_attention_heads : cfg.mamba_num_heads;
    descriptor.kv_head_count = cfg.num_key_value_heads != 0 ? cfg.num_key_value_heads : cfg.n_groups;
    descriptor.head_dimension = cfg.head_dim != 0 ? cfg.head_dim : cfg.ssm_state_size;
    descriptor.varied_attn = true;
    descriptor.expert_count = cfg.n_routed_experts;
    descriptor.experts_per_token = cfg.num_experts_per_tok;
    descriptor.intermediate_size = cfg.moe_intermediate_size != 0 ? cfg.moe_intermediate_size : cfg.intermediate_size;

    descriptor.layers.resize(cfg.num_hidden_layers);
    for (uint32_t layer_id = 0; layer_id < cfg.num_hidden_layers; ++layer_id)
    {
        LayerDescriptor& layer = descriptor.layers[layer_id];
        layer.pre_attention_norm = NormType::None;
        layer.pre_ffn_norm = NormType::None;

        const std::string src = "backbone.layers." + std::to_string(layer_id) + ".";
        const char kind = cfg.pattern[layer_id];
        if (kind == 'M')
        {
            layer.pre_attention_norm = NormType::RmsNorm;
            layer.attention.kind = AttentionKind::Mamba2;
            layer.attention.head_count = cfg.mamba_num_heads;
            layer.attention.kv_head_count = cfg.n_groups;
            layer.attention.head_dimension = cfg.ssm_state_size;
            layer.attention.value_head_dimension = cfg.mamba_head_dim;
            layer.attention.max_context_length = cfg.max_position_embeddings;
            layer.attention.convolution_kernel_size = cfg.conv_kernel;
            layer.attention.dt_min = cfg.dt_min;
            layer.attention.dt_max = cfg.dt_max;
            auto proj_dtype = resolved_tensor_dtype(archive.value(),
                                                    src + "mixer.in_proj.weight",
                                                    float_flags,
                                                    cfg.activation_dtype);
            if (!proj_dtype)
                return proj_dtype.error();
            layer.attention.projection_weight_dtype = proj_dtype.value();
        }
        else if (kind == '*')
        {
            layer.pre_attention_norm = NormType::RmsNorm;
            layer.attention.kind = AttentionKind::Standard;
            layer.attention.head_count = cfg.num_attention_heads;
            layer.attention.kv_head_count = cfg.num_key_value_heads;
            layer.attention.head_dimension = cfg.head_dim;
            layer.attention.max_context_length = cfg.max_position_embeddings;
            layer.attention.qk_rope_head_dimension = 0;
            layer.attention.rope_active = 0;
            layer.attention.flags = AttentionDescriptorNoRope
                                    | (cfg.attention_bias ? AttentionDescriptorBias : 0u);
            auto proj_dtype = resolved_tensor_dtype(archive.value(),
                                                    src + "mixer.q_proj.weight",
                                                    float_flags,
                                                    cfg.activation_dtype);
            if (!proj_dtype)
                return proj_dtype.error();
            layer.attention.projection_weight_dtype = proj_dtype.value();
        }
        else if (kind == 'E')
        {
            layer.pre_ffn_norm = NormType::RmsNorm;
            MoeDescriptor& moe = layer.moe;
            moe.expert_count = cfg.n_routed_experts;
            moe.top_k = cfg.num_experts_per_tok;
            moe.intermediate_size = cfg.moe_intermediate_size;
            moe.shared_expert_count = cfg.n_shared_experts;
            moe.shared_intermediate_size = cfg.moe_shared_expert_intermediate_size;
            moe.router_group_count = cfg.n_group;
            moe.router_top_k_groups = cfg.topk_group;
            moe.routed_scaling_factor = cfg.routed_scaling_factor;
            moe.score_function = RouterScoreFunction::Sigmoid;
            moe.normalization = cfg.norm_topk_prob
                                    ? RouterNormalization::SelectedExperts
                                    : RouterNormalization::None;
            moe.activation = cfg.activation;
            moe.layout = ExpertLayout::UpDown;
            moe.shared_expert_layout = ExpertLayout::UpDown;
            if (archive.value().contains_tensor(src + "mixer.gate.e_score_correction_bias"))
                moe.flags |= MoeDescriptorRouterBias;

            const std::string sidecar_prefix = "ncnn_moe_nemotron_h.layers." + std::to_string(layer_id) + ".experts.";
            const bool use_sidecar = sidecar.value().has_value()
                                     && sidecar.value()->contains_tensor(sidecar_prefix + "up.blocks");
            if (use_sidecar)
            {
                moe.expert_weight_dtype = DType::MxFp4;
                if (has_flag(package.flags, ModelPackageDeferMxfp4Experts))
                    moe.flags |= MoeDescriptorFileBackedExperts;
            }
            else
            {
                auto exp_dtype = resolved_tensor_dtype(archive.value(),
                                                       src + "mixer.experts.0.up_proj.weight",
                                                       float_flags,
                                                       cfg.activation_dtype);
                if (!exp_dtype)
                    return exp_dtype.error();
                moe.expert_weight_dtype = exp_dtype.value();
            }

            if (cfg.n_shared_experts > 0)
            {
                auto shared_dtype = resolved_tensor_dtype(archive.value(),
                                                          src + "mixer.shared_experts.up_proj.weight",
                                                          float_flags,
                                                          cfg.activation_dtype);
                if (!shared_dtype)
                    return shared_dtype.error();
                moe.shared_expert_weight_dtype = shared_dtype.value();
            }
        }
        else if (kind == '-')
        {
            layer.pre_ffn_norm = NormType::RmsNorm;
            layer.dense.intermediate_size = cfg.intermediate_size;
            layer.dense.activation = cfg.activation;
            layer.dense.layout = ExpertLayout::UpDown;
            auto up_dt = resolved_tensor_dtype(archive.value(),
                                               src + "mixer.up_proj.weight",
                                               float_flags,
                                               cfg.activation_dtype);
            if (!up_dt)
                return up_dt.error();
            auto down_dt = resolved_tensor_dtype(archive.value(),
                                                 src + "mixer.down_proj.weight",
                                                 float_flags,
                                                 cfg.activation_dtype);
            if (!down_dt)
                return down_dt.error();
            layer.dense.up_weight_dtype = up_dt.value();
            layer.dense.down_weight_dtype = down_dt.value();
        }
    }

    if (!package.root.empty())
    {
        std::error_code ec;
        const std::filesystem::path ext_path = package.root / "unitron_extension_manifest.json";
        if (std::filesystem::is_regular_file(ext_path, ec) && !ec)
        {
            std::ifstream ext_stream(ext_path, std::ios::binary);
            if (ext_stream)
            {
                const std::string ext_text((std::istreambuf_iterator<char>(ext_stream)), std::istreambuf_iterator<char>());
                const auto ranges = find_manifest_member(ext_text, "unitron_token_ranges");
                const std::string_view range_root = ranges ? *ranges : std::string_view(ext_text);
                if (const auto vis = find_manifest_member(range_root, "vision"))
                {
                    const auto start_id = json_integer(*vis, "start_id");
                    const auto count = json_integer(*vis, "count");
                    if (start_id && *start_id >= 0 && count && *count > 0)
                    {
                        MmCfg mm = descriptor.mm_cfg ? *descriptor.mm_cfg : MmCfg{};
                        mm.in_mods |= MmModImage;
                        mm.out_mods |= MmModImage;
                        mm.vis_mode = VisMode::Discrete;
                        mm.disc_start = static_cast<uint32_t>(*start_id);
                        mm.disc_count = static_cast<uint32_t>(*count);
                        descriptor.mm_info = mm.to_info();
                        descriptor.mm_cfg = std::make_shared<MmCfg>(std::move(mm));
                    }
                }
            }
        }
        const std::filesystem::path tok_cfg_path = package.root / "Nemotron-Labs-Image-Tokenizer" / "config.json";
        if (std::filesystem::is_regular_file(tok_cfg_path, ec) && !ec)
        {
            std::ifstream cfg_stream(tok_cfg_path, std::ios::binary);
            if (cfg_stream)
            {
                const std::string tok_cfg((std::istreambuf_iterator<char>(cfg_stream)), std::istreambuf_iterator<char>());
                VitCfg v;
                v.arch = VisArch::L24sq;
                v.patch = static_cast<uint32_t>(json_integer(tok_cfg, "patch_size").value_or(16));
                v.tp = 1;
                v.merge = 1;
                v.dim = static_cast<uint32_t>(json_integer(tok_cfg, "width").value_or(1024));
                v.depth = static_cast<uint32_t>(json_integer(tok_cfg, "layers").value_or(24));
                v.nh = static_cast<uint32_t>(json_integer(tok_cfg, "heads").value_or(16));
                v.kv_nh = v.nh;
                v.hd = v.nh != 0 ? v.dim / v.nh : 64;
                const double mlp_ratio = json_number(tok_cfg, "mlp_ratio").value_or(4.0);
                v.inter = ((static_cast<uint32_t>(static_cast<double>(v.dim) * mlp_ratio * 2.0 / 3.0) + 63u) / 64u) * 64u;
                v.theta = optional_manifest_float(tok_cfg, "vit_rope_theta", 10000.0f);
                v.eps = 1e-6f;
                v.cb_sz = static_cast<uint32_t>(json_integer(tok_cfg, "n_embed").value_or(196560));
                v.cb_dim = static_cast<uint32_t>(json_integer(tok_cfg, "embed_dim").value_or(24));
                v.cb_l2 = json_boolean(tok_cfg, "l2_norm").value_or(true);
                v.use_ffn = json_boolean(tok_cfg, "use_ffn_output").value_or(true);
                v.zero_mean = json_boolean(tok_cfg, "zero_mean").value_or(true);
                v.cmin = -1.0f;
                v.cmax = 1.0f;
                if (const auto clamp_member = find_manifest_member(tok_cfg, "clamp_range");
                    clamp_member && clamp_member->size() >= 3 && clamp_member->front() == '[')
                {
                    // Simple two-element float array parse.
                    const std::string_view arr = *clamp_member;
                    const size_t comma = arr.find(',');
                    if (comma != std::string_view::npos)
                    {
                        const std::string lo_str(arr.substr(1, comma - 1));
                        const std::string hi_str(arr.substr(comma + 1, arr.size() - comma - 2));
                        char* lo_end = nullptr;
                        char* hi_end = nullptr;
                        const float lo = std::strtof(lo_str.c_str(), &lo_end);
                        const float hi = std::strtof(hi_str.c_str(), &hi_end);
                        if (lo_end != lo_str.c_str() && hi_end != hi_str.c_str() && hi > lo)
                        {
                            v.cmin = lo;
                            v.cmax = hi;
                        }
                    }
                }
                if (v.depth != 0 && v.dim != 0 && v.nh != 0
                    && v.dim % v.nh == 0 && v.cb_sz != 0 && v.cb_dim != 0)
                {
                    MmCfg mm = descriptor.mm_cfg ? *descriptor.mm_cfg : MmCfg{};
                    mm.in_mods |= MmModImage;
                    mm.out_mods |= MmModImage;
                    mm.vis_mode = VisMode::Discrete;
                    mm.vit = v;
                    descriptor.mm_info = mm.to_info();
                    descriptor.mm_cfg = std::make_shared<MmCfg>(std::move(mm));
                }
            }
        }
    }

    return descriptor;
}

Result<WeightMapping> NemotronHModelAdapter::map_weights(const ModelPackage& package,
                                                         const MoeModelDescriptor& descriptor) const
{
    auto cfg_result = parse_config(package.manifest.raw_json);
    if (!cfg_result)
        return cfg_result.error();
    const NemotronHConfig& cfg = cfg_result.value();

    auto archive_res = SafetensorsArchive::open(package.weights_path.empty() ? package.root : package.weights_path,
                                                package.manifest.raw_json);
    if (!archive_res)
        return archive_res.error();
    const SafetensorsArchive& archive = archive_res.value();

    auto sidecar_res = open_mxfp4_sidecar(package);
    if (!sidecar_res)
        return sidecar_res.error();
    const std::optional<SafetensorsArchive>& sidecar = sidecar_res.value();

    const uint32_t float_flags = cfg.activation_dtype == DType::BFloat16
                                     ? SafetensorLoadConvertFloat32ToBFloat16
                                     : 0u;
    const uint32_t mxfp4_flags = has_flag(package.flags, ModelPackageDeferMxfp4Experts)
                                     ? SafetensorLoadDeferMxfp4Data
                                     : 0u;

    WeightMapping weights;
    Result<void> status = add_tensor(weights, archive, "token_embedding.weight", "backbone.embeddings.weight", float_flags);
    if (!status)
        return status.error();
    status = add_tensor(weights, archive, "final_norm.weight", "backbone.norm_f.weight", float_flags);
    if (!status)
        return status.error();

    if (archive.contains_tensor("lm_head.weight"))
    {
        status = add_tensor(weights, archive, "lm_head.weight", "lm_head.weight", float_flags);
        if (!status)
            return status.error();
    }
    else if (cfg.tie_word_embeddings)
    {
        weights.emplace("lm_head.weight", weights.at("token_embedding.weight"));
    }
    else
    {
        return Error{ErrorCode::InvalidModel, "missing nemotron_h tensor: lm_head.weight"};
    }

    for (uint32_t layer_id = 0; layer_id < descriptor.layers.size(); ++layer_id)
    {
        const std::string dst = "layers." + std::to_string(layer_id) + ".";
        const std::string src = "backbone.layers." + std::to_string(layer_id) + ".";
        const char kind = cfg.pattern[layer_id];

        if (kind == 'M')
        {
            status = add_tensor(weights, archive, dst + "pre_attention_norm.weight", src + "norm.weight", float_flags);
            if (!status)
                return status.error();
            status = add_tensor(weights, archive, dst + "attention.mamba.in_proj.weight", src + "mixer.in_proj.weight", float_flags);
            if (!status)
                return status.error();

            auto conv = archive.load_tensor(src + "mixer.conv1d.weight", float_flags);
            if (!conv)
                return conv.error();
            TensorData conv_tensor = std::move(conv).value();
            if (conv_tensor.shape.size() == 3 && conv_tensor.shape[1] == 1)
                conv_tensor.shape = {conv_tensor.shape[0], conv_tensor.shape[2]};
            weights.emplace(dst + "attention.mamba.conv.weight", std::move(conv_tensor));

            if (archive.contains_tensor(src + "mixer.conv1d.bias"))
            {
                status = add_tensor(weights, archive, dst + "attention.mamba.conv.bias", src + "mixer.conv1d.bias", float_flags);
                if (!status)
                    return status.error();
            }

            // Keep scalar/state parameters (A_log, D, dt_bias) at full source precision.
            status = add_tensor(weights, archive, dst + "attention.mamba.a_log", src + "mixer.A_log", 0u);
            if (!status)
                return status.error();
            status = add_tensor(weights, archive, dst + "attention.mamba.d", src + "mixer.D", 0u);
            if (!status)
                return status.error();
            status = add_tensor(weights, archive, dst + "attention.mamba.dt_bias", src + "mixer.dt_bias", 0u);
            if (!status)
                return status.error();
            status = add_tensor(weights, archive, dst + "attention.mamba.norm.weight", src + "mixer.norm.weight", float_flags);
            if (!status)
                return status.error();
            status = add_tensor(weights, archive, dst + "attention.output.weight", src + "mixer.out_proj.weight", float_flags);
            if (!status)
                return status.error();
        }
        else if (kind == '*')
        {
            status = add_tensor(weights, archive, dst + "pre_attention_norm.weight", src + "norm.weight", float_flags);
            if (!status)
                return status.error();
            const std::pair<const char*, const char*> attn_projs[] = {
                {"attention.query", "mixer.q_proj"},
                {"attention.key", "mixer.k_proj"},
                {"attention.value", "mixer.v_proj"},
                {"attention.output", "mixer.o_proj"},
            };
            for (const auto& [target_base, source_base] : attn_projs)
            {
                status = add_tensor(weights, archive,
                                    dst + target_base + ".weight",
                                    src + source_base + ".weight",
                                    float_flags);
                if (!status)
                    return status.error();
                if (cfg.attention_bias)
                {
                    status = add_tensor(weights, archive,
                                        dst + target_base + ".bias",
                                        src + source_base + ".bias",
                                        float_flags);
                    if (!status)
                        return status.error();
                }
            }
        }
        else if (kind == 'E')
        {
            status = add_tensor(weights, archive, dst + "pre_ffn_norm.weight", src + "norm.weight", float_flags);
            if (!status)
                return status.error();
            status = add_tensor(weights, archive, dst + "router.weight", src + "mixer.gate.weight", float_flags);
            if (!status)
                return status.error();

            if (archive.contains_tensor(src + "mixer.gate.e_score_correction_bias"))
            {
                auto bias = archive.load_float32_tensor(src + "mixer.gate.e_score_correction_bias");
                if (!bias)
                    return bias.error();
                weights.emplace(dst + "router.selection_bias", std::move(bias).value());
            }

            if (cfg.n_shared_experts > 0)
            {
                status = add_tensor(weights, archive,
                                    dst + "shared_expert.up.weight",
                                    src + "mixer.shared_experts.up_proj.weight",
                                    float_flags);
                if (!status)
                    return status.error();
                status = add_tensor(weights, archive,
                                    dst + "shared_expert.down.weight",
                                    src + "mixer.shared_experts.down_proj.weight",
                                    float_flags);
                if (!status)
                    return status.error();
            }

            const std::string sidecar_prefix = "ncnn_moe_nemotron_h.layers." + std::to_string(layer_id) + ".experts.";
            const bool use_sidecar = sidecar.has_value()
                                     && sidecar->contains_tensor(sidecar_prefix + "up.blocks");
            for (uint32_t expert_id = 0; expert_id < cfg.n_routed_experts; ++expert_id)
            {
                const std::string exp_src = src + "mixer.experts." + std::to_string(expert_id) + ".";
                const std::string exp_dst = dst + "experts." + std::to_string(expert_id) + ".";
                if (use_sidecar)
                {
                    auto up = sidecar->load_mxfp4_expert(sidecar_prefix + "up.blocks",
                                                         sidecar_prefix + "up.scales",
                                                         expert_id,
                                                         cfg.moe_intermediate_size,
                                                         cfg.hidden_size,
                                                         mxfp4_flags);
                    if (!up)
                        return up.error();
                    weights.emplace(exp_dst + "up.weight", std::move(up).value());

                    auto down = sidecar->load_mxfp4_expert(sidecar_prefix + "down.blocks",
                                                           sidecar_prefix + "down.scales",
                                                           expert_id,
                                                           cfg.hidden_size,
                                                           cfg.moe_intermediate_size,
                                                           mxfp4_flags);
                    if (!down)
                        return down.error();
                    weights.emplace(exp_dst + "down.weight", std::move(down).value());
                }
                else
                {
                    status = add_tensor(weights, archive,
                                        exp_dst + "up.weight",
                                        exp_src + "up_proj.weight",
                                        float_flags | mxfp4_flags);
                    if (!status)
                        return status.error();
                    status = add_tensor(weights, archive,
                                        exp_dst + "down.weight",
                                        exp_src + "down_proj.weight",
                                        float_flags | mxfp4_flags);
                    if (!status)
                        return status.error();
                }
            }
        }
        else if (kind == '-')
        {
            status = add_tensor(weights, archive, dst + "pre_ffn_norm.weight", src + "norm.weight", float_flags);
            if (!status)
                return status.error();
            status = add_tensor(weights, archive, dst + "ffn.up.weight", src + "mixer.up_proj.weight", float_flags);
            if (!status)
                return status.error();
            status = add_tensor(weights, archive, dst + "ffn.down.weight", src + "mixer.down_proj.weight", float_flags);
            if (!status)
                return status.error();
        }
    }

    return weights;
}

} // namespace moe
} // namespace ncnn
