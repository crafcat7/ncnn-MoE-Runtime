#include "ggufmodel_qwen.h"
#include "ggufmodel.h"
#include "json.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_set>

namespace ncnn {
namespace moe {

static Result<uint32_t> qwen_gguf_integer(const GgufArchive& archive, const std::string& key, bool allow_zero = false)
{
    const auto* field = archive.find_metadata(key);
    const auto value = field ? field->unsigned_integer() : nullopt;
    if (!value || *value > UINT32_MAX || (!allow_zero && *value == 0))
        return Error{ErrorCode::InvalidModel, "missing or invalid Qwen GGUF integer: " + key};
    return static_cast<uint32_t>(*value);
}

static Result<std::vector<int64_t>> qwen_gguf_integers(const GgufArchive& archive, const std::string& key)
{
    const auto* field = archive.find_metadata(key);
    if (!field || !field->array() || field->array()->empty())
        return Error{ErrorCode::InvalidModel, "missing Qwen GGUF integer array: " + key};
    std::vector<int64_t> result;
    result.reserve(field->array()->size());
    for (const GgufMetadataValue& item : *field->array())
    {
        const auto value = item.integer();
        if (!value)
            return Error{ErrorCode::InvalidModel, "Qwen GGUF array requires exact signed integers: " + key};
        result.push_back(*value);
    }
    return result;
}

struct QwenGgufConfig
{
    std::string architecture;
    std::string model_type;
    uint32_t source_layers = 0;
    uint32_t layers = 0;
    uint32_t hidden = 0;
    uint32_t vocabulary = 0;
    uint32_t heads = 0;
    uint32_t kv_heads = 0;
    uint32_t head_dimension = 0;
    uint32_t rope_dimension = 0;
    uint32_t linear_keys = 0;
    uint32_t linear_values = 0;
    uint32_t linear_key_dimension = 0;
    uint32_t linear_value_dimension = 0;
    uint32_t linear_inner = 0;
    uint32_t convolution = 0;
    uint32_t intermediate = 0;
    uint32_t shared_intermediate = 0;
    uint32_t experts = 0;
    uint32_t top_k = 0;
    uint32_t context = 0;
    uint32_t mtp_layers = 0;
    uint32_t hyper_count = 0;
    uint32_t hyper_low_rank = 0;
    std::vector<bool> recurrent;
};

static Result<QwenGgufConfig> qwen_gguf_config(const GgufArchive& archive)
{
    const auto* architecture = archive.find_metadata("general.architecture");
    if (!architecture || !architecture->string())
        return Error{ErrorCode::InvalidModel, "GGUF architecture is missing"};
    QwenGgufConfig config;
    config.architecture = *architecture->string();
    if (config.architecture != "qwen35" && config.architecture != "qwen35moe"
        && config.architecture != "qwen4exp" && config.architecture != "qwen4moe")
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen GGUF architecture: " + config.architecture};
    config.model_type = config.architecture == "qwen35"      ? "qwen3_5"
                        : config.architecture == "qwen35moe" ? "qwen3_5_moe"
                        : config.architecture == "qwen4moe"  ? "qwen4_moe"
                                                             : "qwen4_exp";
    const std::string prefix = config.architecture + ".";
    if (const auto* type = archive.find_metadata(prefix + "rope.scaling.type"))
    {
        if (!type->string() || (*type->string() != "none" && !type->string()->empty()))
            return Error{ErrorCode::UnsupportedModel, "Qwen GGUF RoPE scaling is unsupported"};
    }
    for (const char* key : {"rope.scaling.factor", "rope.scaling.attn_factor", "rope.scaling.attention_factor"})
    {
        const auto* value = archive.find_metadata(prefix + key);
        if (value && value->number() != 1.0)
            return Error{ErrorCode::UnsupportedModel, "Qwen GGUF RoPE scaling factors must equal one"};
    }
    const std::pair<const char*, uint32_t*> fields[] = {
        {"block_count", &config.source_layers},
        {"context_length", &config.context},
        {"embedding_length", &config.hidden},
        {"attention.head_count", &config.heads},
        {"attention.head_count_kv", &config.kv_heads},
        {"rope.dimension_count", &config.rope_dimension},
        {"ssm.group_count", &config.linear_keys},
        {"ssm.state_size", &config.linear_key_dimension},
        {"ssm.time_step_rank", &config.linear_values},
        {"ssm.inner_size", &config.linear_inner},
        {"ssm.conv_kernel", &config.convolution}};
    for (const auto& field : fields)
    {
        const char* name = field.first;
        uint32_t* destination = field.second;
        auto value = qwen_gguf_integer(archive, prefix + name);
        if (!value)
            return value.error();
        *destination = value.value();
    }
    uint32_t mtp = 0;
    if (archive.find_metadata(prefix + "nextn_predict_layers"))
    {
        auto value = qwen_gguf_integer(archive, prefix + "nextn_predict_layers", true);
        if (!value)
            return value.error();
        mtp = value.value();
    }
    if (mtp >= config.source_layers || config.source_layers > archive.tensor_infos().size()
        || config.linear_values % config.linear_keys != 0 || config.linear_inner % config.linear_values != 0)
        return Error{ErrorCode::InvalidModel, "invalid Qwen GGUF layer or GDN head dimensions"};
    config.layers = config.source_layers - mtp;
    config.mtp_layers = mtp;
    config.linear_value_dimension = config.linear_inner / config.linear_values;
    if (config.architecture == "qwen4exp" || config.architecture == "qwen4moe")
    {
        auto count = qwen_gguf_integer(archive, prefix + "hyper_connection.count");
        auto low_rank = qwen_gguf_integer(archive, prefix + "hyper_connection.low_rank");
        if (!count || !low_rank || count.value() == 0 || low_rank.value() == 0)
            return Error{ErrorCode::InvalidModel, "invalid Qwen4 GGUF hyper-connection metadata"};
        config.hyper_count = count.value();
        config.hyper_low_rank = low_rank.value();
    }
    const uint64_t key_rows = static_cast<uint64_t>(config.linear_keys) * config.linear_key_dimension;
    if (key_rows > (static_cast<uint64_t>(UINT32_MAX) - config.linear_inner) / 2)
        return Error{ErrorCode::InvalidModel, "Qwen GGUF GDN projection dimensions overflow"};
    const uint64_t qkv_rows = key_rows * 2 + config.linear_inner;
    const auto* embedding = archive.find("token_embd.weight");
    const auto* tokens = archive.find_metadata("tokenizer.ggml.tokens");
    if (!embedding || embedding->shape.size() != 2 || embedding->shape[1] != config.hidden
        || !tokens || !tokens->array() || tokens->array()->size() != embedding->shape[0])
        return Error{ErrorCode::InvalidModel, "Qwen GGUF embedding/vocabulary metadata disagree"};
    config.vocabulary = embedding->shape[0];
    for (uint32_t layer = 0; layer < config.layers; ++layer)
    {
        const std::string block = "blk." + std::to_string(layer) + ".";
        const bool linear = archive.find(block + "ssm_conv1d.weight") != nullptr;
        if (linear == (archive.find(block + "attn_q.weight") != nullptr))
            return Error{ErrorCode::InvalidModel, "Qwen GGUF layer must contain exactly one attention kind: " + block};
        if (linear)
        {
            // Exporters may fuse the projections sharing one input into a
            // single [a | b] tensor. Accept either the fused or the
            // split layout, but require exactly one consistent form.
            const auto* qkv = archive.find(block + "attn_qkv.weight");
            const auto* gate = archive.find(block + "attn_gate.weight");
            const auto* qkv_gate = archive.find(block + "attn_qkv_gate.weight");
            const bool split_qkv = qkv != nullptr || gate != nullptr;
            const bool fused_qkv = qkv_gate != nullptr;
            if (split_qkv == fused_qkv)
                return Error{ErrorCode::InvalidModel, "Qwen GGUF GDN qkv/gate layout is ambiguous: " + block};
            if (fused_qkv)
            {
                if (qkv_gate->shape.size() != 2 || qkv_gate->shape[1] != config.hidden
                    || qkv_gate->shape[0] != static_cast<uint32_t>(qkv_rows) + config.linear_inner)
                {
                    return Error{ErrorCode::InvalidModel, "Qwen GGUF GDN metadata disagree with tensor shape: " + block + "attn_qkv_gate.weight"};
                }
            }
            else if (!qkv || !gate || qkv->shape != std::vector<uint32_t>{static_cast<uint32_t>(qkv_rows), config.hidden}
                     || gate->shape != std::vector<uint32_t>{config.linear_inner, config.hidden})
            {
                return Error{ErrorCode::InvalidModel, "Qwen GGUF GDN metadata disagree with tensor shape: " + block + "attn_qkv.weight"};
            }
            const auto* beta = archive.find(block + "ssm_beta.weight");
            const auto* alpha = archive.find(block + "ssm_alpha.weight");
            const auto* beta_alpha = archive.find(block + "ssm_beta_alpha.weight");
            const bool split_beta_alpha = beta != nullptr || alpha != nullptr;
            const bool fused_beta_alpha = beta_alpha != nullptr;
            if (split_beta_alpha == fused_beta_alpha)
                return Error{ErrorCode::InvalidModel, "Qwen GGUF GDN beta/alpha layout is ambiguous: " + block};
            if (fused_beta_alpha)
            {
                if (beta_alpha->shape.size() != 2 || beta_alpha->shape[1] != config.hidden
                    || beta_alpha->shape[0] != config.linear_values * 2)
                {
                    return Error{ErrorCode::InvalidModel, "Qwen GGUF GDN metadata disagree with tensor shape: " + block + "ssm_beta_alpha.weight"};
                }
            }
            else if (!beta || !alpha || beta->shape != std::vector<uint32_t>{config.linear_values, config.hidden}
                     || alpha->shape != std::vector<uint32_t>{config.linear_values, config.hidden})
            {
                return Error{ErrorCode::InvalidModel, "Qwen GGUF GDN metadata disagree with tensor shape: " + block + "ssm_beta.weight"};
            }
            const std::pair<const char*, std::vector<uint32_t>> shapes[] = {
                {"ssm_out.weight", {config.hidden, config.linear_inner}},
                {"ssm_conv1d.weight", {static_cast<uint32_t>(qkv_rows), config.convolution}}};
            for (const auto& entry : shapes)
            {
                const char* name = entry.first;
                const std::vector<uint32_t>& shape = entry.second;
                const auto* tensor = archive.find(block + name);
                if (!tensor || tensor->shape != shape)
                    return Error{ErrorCode::InvalidModel, "Qwen GGUF GDN metadata disagree with tensor shape: " + block + name};
            }
        }
        config.recurrent.push_back(linear);
        if (!linear && config.head_dimension == 0)
        {
            const auto* norm = archive.find(block + "attn_q_norm.weight");
            if (norm && norm->shape.size() == 1)
                config.head_dimension = norm->shape[0];
        }
    }
    if (archive.find_metadata(prefix + "attention.key_length"))
    {
        auto dimension = qwen_gguf_integer(archive, prefix + "attention.key_length");
        if (!dimension)
            return dimension.error();
        if (config.head_dimension != 0 && config.head_dimension != dimension.value())
            return Error{ErrorCode::InvalidModel, "Qwen GGUF attention head metadata disagree with query norm"};
        config.head_dimension = dimension.value();
    }
    if (config.head_dimension == 0 || config.rope_dimension > config.head_dimension
        || config.heads % config.kv_heads != 0)
        return Error{ErrorCode::InvalidModel, "invalid Qwen GGUF full attention dimensions"};
    const auto* value_len = archive.find_metadata(prefix + "attention.value_length");
    if (value_len && value_len->unsigned_integer() != config.head_dimension)
        return Error{ErrorCode::UnsupportedModel, "Qwen GGUF key/value head dimensions must match"};
    const std::pair<const char*, uint32_t*> ffn_fields[] = {
        {config.experts == 0 && config.architecture == "qwen35" ? "feed_forward_length" : "expert_feed_forward_length", &config.intermediate},
        {"expert_shared_feed_forward_length", &config.shared_intermediate},
        {"expert_count", &config.experts},
        {"expert_used_count", &config.top_k}};
    for (size_t i = 0; i < (config.architecture == "qwen35" ? 1u : 4u); ++i)
    {
        auto value = qwen_gguf_integer(archive, prefix + ffn_fields[i].first);
        if (!value)
            return value.error();
        *ffn_fields[i].second = value.value();
    }
    return config;
}

static Result<void> qwen_add_metadata_number(JsonObject& object, const GgufArchive& archive,
                                             const std::string& source, const char* destination)
{
    const auto* field = archive.find_metadata(source);
    const auto number = field ? field->number() : nullopt;
    if (!number || !std::isfinite(*number) || *number <= 0)
        return Error{ErrorCode::InvalidModel, "missing or invalid Qwen GGUF number: " + source};
    object.add_double(destination, *number);
    return {};
}

Result<std::string> gguf_qwen_manifest(const GgufArchive& archive)
{
    auto parsed = qwen_gguf_config(archive);
    if (!parsed)
        return parsed.error();
    const QwenGgufConfig& config = parsed.value();
    const std::string prefix = config.architecture + ".";
    JsonObject text;
    text.add_string("model_type", config.model_type + "_text");
    const std::pair<const char*, uint32_t> fields[] = {
        {"vocab_size", config.vocabulary},
        {"hidden_size", config.hidden},
        {"num_hidden_layers", config.layers},
        {"num_attention_heads", config.heads},
        {"num_key_value_heads", config.kv_heads},
        {"head_dim", config.head_dimension},
        {"linear_num_key_heads", config.linear_keys},
        {"linear_num_value_heads", config.linear_values},
        {"linear_key_head_dim", config.linear_key_dimension},
        {"linear_value_head_dim", config.linear_value_dimension},
        {"linear_conv_kernel_dim", config.convolution},
        {"max_position_embeddings", config.context}};
    for (const auto& entry : fields)
        text.add_uint(entry.first, entry.second);
    text.add_uint(config.experts == 0 ? "intermediate_size" : "moe_intermediate_size", config.intermediate);
    if (config.experts != 0)
    {
        text.add_uint("num_experts", config.experts);
        text.add_uint("num_experts_per_tok", config.top_k);
        text.add_uint("shared_expert_intermediate_size", config.shared_intermediate);
    }
    text.add_uint("mtp_num_hidden_layers", config.mtp_layers);
    text.add_bool("mtp_use_dedicated_embeddings", false);
    if (config.mtp_layers != 0)
        text.add_raw("mtp", "{\"num_hidden_layers\":" + std::to_string(config.mtp_layers)
                                + ",\"layer_types\":[\"full_attention\"]}");
    text.add_string("hidden_act", "silu");
    text.add_string("dtype", "bfloat16");
    text.add_string("mamba_ssm_dtype", "float32");
    text.add_bool("attention_bias", false);
    text.add_bool("attn_output_gate", true);
    text.add_bool("tie_word_embeddings", archive.find("output.weight") == nullptr);
    auto status = qwen_add_metadata_number(text, archive, prefix + "attention.layer_norm_rms_epsilon", "rms_norm_eps");
    if (!status)
        return status.error();
    JsonObject rope;
    status = qwen_add_metadata_number(rope, archive, prefix + "rope.freq_base", "rope_theta");
    if (!status)
        return status.error();
    rope.add_double("partial_rotary_factor", static_cast<double>(config.rope_dimension) / config.head_dimension);
    if (archive.find_metadata(prefix + "rope.dimension_sections"))
    {
        auto sections = qwen_gguf_integers(archive, prefix + "rope.dimension_sections");
        if (!sections || sections.value().size() < 3)
            return Error{ErrorCode::InvalidModel, "invalid Qwen GGUF rope.dimension_sections"};
        const int64_t s0 = sections.value()[0];
        const int64_t s1 = sections.value()[1];
        const int64_t s2 = sections.value()[2];
        if (s0 <= 0 || s1 <= 0 || s2 <= 0 || (s0 + s1 + s2) * 2 != config.rope_dimension)
            return Error{ErrorCode::InvalidModel, "unsupported Qwen GGUF rope.dimension_sections"};
        rope.add_raw("mrope_section", "[" + std::to_string(s0) + "," + std::to_string(s1) + "," + std::to_string(s2) + "]");
        rope.add_bool("mrope_interleaved", true);
    }
    text.add_raw("rope_parameters", rope.finish());
    std::string layers = "[";
    for (bool recurrent : config.recurrent)
    {
        if (layers.size() != 1)
            layers += ',';
        layers += recurrent ? "\"linear_attention\"" : "\"full_attention\"";
    }
    text.add_raw("layer_types", layers + ']');
    if (config.architecture == "qwen4exp" || config.architecture == "qwen4moe")
    {
        const std::pair<const char*, const char*> extra_fields[] = {
            {"hyper_connection.count", "hc_count"},
            {"hyper_connection.low_rank", "hc_lowrank"},
            {"attention.indexer.head_count", "indexer_n_heads"},
            {"attention.indexer.key_length", "indexer_head_dim"},
            {"attention.indexer.top_k", "indexer_budget"},
            {"ple.ngram_size", "ngram_size"},
            {"ple.heads_per_ngram", "heads_per_ngram"},
            {"ple.conv_kernel", "ple_conv_kernel_size"}};
        for (const auto& extra : extra_fields)
        {
            const char* source = extra.first;
            const char* destination = extra.second;
            auto value = qwen_gguf_integer(archive, prefix + source);
            if (!value)
                return value.error();
            text.add_uint(destination, value.value());
        }
        auto ratios = qwen_gguf_integers(archive, prefix + "attention.compress_ratios");
        if (!ratios || ratios.value().size() < config.layers)
            return Error{ErrorCode::InvalidModel, "Qwen4 GGUF compress ratios do not cover the target layers"};
        uint32_t compression = 0;
        for (uint32_t layer = 0; layer < config.layers; ++layer)
        {
            const int64_t ratio = ratios.value()[layer];
            if (ratio < 0 || ratio > UINT32_MAX || (config.recurrent[layer] && ratio != 0)
                || (!config.recurrent[layer] && (ratio == 0 || (compression != 0 && ratio != compression))))
                return Error{ErrorCode::UnsupportedModel, "Qwen4 GGUF requires uniform full-attention QSA compression"};
            if (ratio != 0)
                compression = static_cast<uint32_t>(ratio);
        }
        text.add_uint("indexer_compress_ratio", compression);
        text.add_uint("indexer_kv_heads", 1);
        text.add_string("output_gate_type", "sigmoid");
        auto ple_layers = qwen_gguf_integers(archive, prefix + "ple.layers");
        auto vocabulary = qwen_gguf_integers(archive, prefix + "ple.head_vocab_sizes");
        const auto* table = archive.find("per_layer_token_embd.weight");
        if (!ple_layers || ple_layers.value().size() != 1 || ple_layers.value()[0] < 0
            || ple_layers.value()[0] >= config.layers || !vocabulary || vocabulary.value()[0] <= 0
            || vocabulary.value()[0] > UINT32_MAX || !table || table->shape.size() != 2)
            return Error{ErrorCode::InvalidModel, "invalid Qwen4 GGUF PLE layer/table metadata"};
        text.add_raw("ple_layer_ids", "[" + std::to_string(ple_layers.value()[0] + 1) + "]");
        text.add_uint("ple_embed_dim", config.hidden);
        // GGUF combines the original HF storage shards. One mapped shard and
        // an equivalent row alignment preserve every hash-table address.
        text.add_uint("split_ngram_parts", 1);
        text.add_uint("ngram_vocab_size_base", static_cast<uint64_t>(vocabulary.value()[0]));
        text.add_uint("make_ngram_vocab_size_divisible_by", table->shape[0]);
        auto eos = qwen_gguf_integer(archive, prefix + "ple.eos_token_id", true);
        if (!eos)
            return eos.error();
        text.add_uint("eos_token_id", eos.value());
    }
    JsonObject manifest;
    manifest.add_string("model_type", config.model_type);
    manifest.add_raw("text_config", text.finish());
    static const char* const v_tok[4] = {"<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"};
    static const char* const v_key[4] = {"vision_start_token_id", "vision_end_token_id", "image_token_id", "video_token_id"};
    int64_t v_id[4] = {-1, -1, -1, -1};
    if (const auto* f = archive.find_metadata(prefix + "ple.image_token_id"))
    {
        const auto v = f->unsigned_integer();
        if (v && *v <= INT32_MAX)
            v_id[2] = static_cast<int64_t>(*v);
    }
    const auto* tf = archive.find_metadata("tokenizer.ggml.tokens");
    const auto* toks = tf ? tf->array() : nullptr;
    if (toks && !toks->empty())
    {
        const size_t n = toks->size();
        const size_t tail = n > 1024 ? n - 1024 : 0;
        const auto scan = [&](size_t begin, size_t end) {
            for (size_t i = end; i > begin; --i)
            {
                const std::string* s = (*toks)[i - 1].string();
                if (!s)
                    continue;
                int found = 0;
                for (int k = 0; k < 4; ++k)
                {
                    if (v_id[k] < 0 && *s == v_tok[k])
                        v_id[k] = static_cast<int64_t>(i - 1);
                    found += v_id[k] >= 0;
                }
                if (found == 4)
                    return true;
            }
            return false;
        };
        if (!scan(tail, n) && tail > 0)
            scan(0, tail);
    }
    for (int k = 0; k < 4; ++k)
    {
        if (v_id[k] >= 0)
            manifest.add_uint(v_key[k], static_cast<uint64_t>(v_id[k]));
    }
    return manifest.finish();
}

static std::vector<uint32_t> qwen_grouped_rows(uint32_t keys, uint32_t heads, uint32_t dimension, uint32_t prefix = 0)
{
    const uint32_t repetitions = heads / keys;
    std::vector<uint32_t> rows(static_cast<size_t>(prefix) + static_cast<size_t>(heads) * dimension);
    std::iota(rows.begin(), rows.begin() + prefix, 0u);
    for (uint32_t key = 0; key < keys; ++key)
    {
        for (uint32_t repetition = 0; repetition < repetitions; ++repetition)
        {
            for (uint32_t column = 0; column < dimension; ++column)
                rows[prefix + (key * repetitions + repetition) * dimension + column] = prefix + (repetition * keys + key) * dimension + column;
        }
    }
    return rows;
}

static Result<std::string> qwen_tensor_name(const std::string& name, bool extended,
                                            StringView number, StringView suffix)
{
    const std::string prefix = "model.language_model.";
    static const std::unordered_map<std::string, std::string> roots = {
        {"token_embd.weight", "embed_tokens.weight"},
        {"output_norm.weight", "norm.weight"},
        {"output_hc_norm.weight", "hyper_connection_mixer.hc_norm.weight"},
        {"output_hc_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight"},
        {"output_hc_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight"}};
    if (name == "output.weight")
        return std::string("lm_head.weight");
    const auto found_root = roots.find(name);
    if (found_root != roots.end())
        return prefix + found_root->second;
    if (number.empty() || suffix.empty())
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen GGUF tensor: " + name};
    static const std::unordered_map<std::string, std::string> fields = {
        {"attn_norm.weight", "input_layernorm.weight"},
        {"post_attention_norm.weight", "post_attention_layernorm.weight"},
        {"ffn_norm.weight", "post_attention_layernorm.weight"},
        {"attn_q.weight", "self_attn.q_proj.weight"},
        {"attn_k.weight", "self_attn.k_proj.weight"},
        {"attn_v.weight", "self_attn.v_proj.weight"},
        {"attn_output.weight", "self_attn.o_proj.weight"},
        {"attn_q_norm.weight", "self_attn.q_norm.weight"},
        {"attn_k_norm.weight", "self_attn.k_norm.weight"},
        {"attn_qkv.weight", "linear_attn.in_proj_qkv.weight"},
        {"attn_gate.weight", "linear_attn.in_proj_z.weight"},
        {"ssm_conv1d.weight", "linear_attn.conv1d.weight"},
        {"ssm_dt.bias", "linear_attn.dt_bias"},
        {"ssm_a", "linear_attn.A_log"},
        {"ssm_norm.weight", "linear_attn.norm.weight"},
        {"ssm_out.weight", "linear_attn.out_proj.weight"},
        {"ssm_alpha.weight", "linear_attn.in_proj_a.weight"},
        {"ssm_beta.weight", "linear_attn.in_proj_b.weight"},
        {"ffn_gate.weight", "mlp.gate_proj.weight"},
        {"ffn_up.weight", "mlp.up_proj.weight"},
        {"ffn_down.weight", "mlp.down_proj.weight"},
        {"ffn_gate_inp.weight", "mlp.gate.weight"},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"},
        {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"},
        {"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"},
        {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"},
        {"ple_key.weight", "ple.key_proj.weight"},
        {"ple_value.weight", "ple.value_proj.weight"},
        {"ple_norm_key.weight", "ple.norm_key.weight"},
        {"ple_norm_query.weight", "ple.norm_query.weight"},
        {"ple_norm_conv.weight", "ple.norm_conv.weight"},
        {"ple_conv1d.weight", "ple.conv1d.weight"}};
    const auto found = fields.find(std::string(suffix));
    if (found != fields.end())
        return prefix + "layers." + std::string(number) + "." + found->second;
    if (extended)
    {
        static const std::pair<const char*, const char*> hc_roles[] = {
            {"attn", "attn"},
            {"ffn", "mlp"}};
        static const std::pair<const char*, const char*> hc_parts[] = {
            {"norm", "hc_norm"},
            {"down", "input_mix_weight_down"},
            {"up", "input_mix_weight_up"},
            {"inject", "block_inject_weight"}};
        for (const auto& role : hc_roles)
        {
            const char* gguf_role = role.first;
            const char* hf_role = role.second;
            for (const auto& part : hc_parts)
            {
                const char* gguf_part = part.first;
                const char* hf_part = part.second;
                if (suffix == std::string("hc_") + gguf_role + "_" + gguf_part + ".weight")
                    return prefix + "layers." + std::string(number) + "." + hf_role + "_hyper_connection." + hf_part + ".weight";
            }
        }
    }
    return Error{ErrorCode::UnsupportedModel, "unsupported Qwen GGUF tensor: " + name};
}

// The MTP draft block is a full-attention Qwen4 layer plus four NextN
// projections. Map its GGUF suffixes into the canonical `mtp.*` names the
// Qwen adapter expects.
static Result<std::string> qwen_mtp_tensor_name(const std::string& name, StringView suffix)
{
    static const std::unordered_map<std::string, std::string> fields = {
        {"attn_q.weight", "mtp.layers.0.self_attn.q_proj.weight"},
        {"attn_k.weight", "mtp.layers.0.self_attn.k_proj.weight"},
        {"attn_v.weight", "mtp.layers.0.self_attn.v_proj.weight"},
        {"attn_output.weight", "mtp.layers.0.self_attn.o_proj.weight"},
        {"attn_q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight"},
        {"attn_k_norm.weight", "mtp.layers.0.self_attn.k_norm.weight"},
        {"indexer.q_norm.weight", "mtp.layers.0.self_attn.indexer.q_layernorm.weight"},
        {"indexer.k_norm.weight", "mtp.layers.0.self_attn.indexer.k_layernorm.weight"},
        {"ffn_gate_inp.weight", "mtp.layers.0.mlp.gate.weight"},
        {"ffn_gate_inp_shexp.weight", "mtp.layers.0.mlp.shared_expert_gate.weight"},
        {"ffn_gate_shexp.weight", "mtp.layers.0.mlp.shared_expert.gate_proj.weight"},
        {"ffn_up_shexp.weight", "mtp.layers.0.mlp.shared_expert.up_proj.weight"},
        {"ffn_down_shexp.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight"},
        {"hc_attn_norm.weight", "mtp.layers.0.attn_hyper_connection.hc_norm.weight"},
        {"hc_attn_down.weight", "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"},
        {"hc_attn_up.weight", "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"},
        {"hc_attn_inject.weight", "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"},
        {"hc_ffn_norm.weight", "mtp.layers.0.mlp_hyper_connection.hc_norm.weight"},
        {"hc_ffn_down.weight", "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"},
        {"hc_ffn_up.weight", "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"},
        {"hc_ffn_inject.weight", "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"},
        {"nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight"},
        {"nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight"},
        {"nextn.eh_proj.weight", "mtp.fused_input_projection.weight"},
        {"nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight"},
        {"nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight"},
        {"nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight"},
    };
    const auto found = fields.find(std::string(suffix));
    if (found == fields.end())
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen MTP GGUF tensor: " + name};
    return found->second;
}

Result<std::unordered_map<std::string, SafetensorInfo>> gguf_qwen_tensors(const GgufArchive& archive)
{
    auto parsed = qwen_gguf_config(archive);
    if (!parsed)
        return parsed.error();
    const QwenGgufConfig& config = parsed.value();
    const bool extended = config.architecture == "qwen4exp" || config.architecture == "qwen4moe";
    std::unordered_map<std::string, SafetensorInfo> result;
    std::unordered_set<std::string> consumed;
    const auto add = [&](const std::string& name, SafetensorInfo info) -> Result<void> {
        if (result.size() >= 1024 * 1024 || !result.emplace(name, std::move(info)).second)
            return Error{ErrorCode::InvalidModel, "duplicate or excessive Qwen GGUF tensor aliases: " + name};
        return {};
    };
    // Expose a row range of a fused GGUF projection as its own logical matrix,
    // applying the same grouped-to-tiled head permutation the split tensors use.
    const auto add_row_slice = [&add](const std::string& target, const GgufTensorInfo& tensor,
                                      uint32_t first_row, uint32_t row_count,
                                      std::vector<uint32_t> row_indices) -> Result<void> {
        if (tensor.shape.size() != 2 || tensor.shape[0] == 0 || tensor.shape[1] == 0
            || tensor.size == 0 || tensor.size % tensor.shape[0] != 0
            || first_row > tensor.shape[0] || row_count == 0 || row_count > tensor.shape[0] - first_row
            || (!row_indices.empty() && row_indices.size() != row_count))
        {
            return Error{ErrorCode::InvalidModel, "invalid Qwen GGUF fused projection slice: " + target};
        }
        const uint64_t row_bytes = tensor.size / tensor.shape[0];
        SafetensorInfo info(tensor);
        info.shape = {row_count, tensor.shape[1]};
        info.offset += static_cast<uint64_t>(first_row) * row_bytes;
        info.size = static_cast<uint64_t>(row_count) * row_bytes;
        if (!row_indices.empty())
        {
            auto transform = std::make_shared<GgufTensorTransform>();
            transform->sources = {info};
            transform->row_indices = std::move(row_indices);
            info.transform = std::move(transform);
        }
        return add(target, std::move(info));
    };
    for (const auto& entry : archive.tensor_infos())
    {
        const std::string& name = entry.first;
        const GgufTensorInfo& tensor = entry.second;
        if (gguf_unit_scale(archive, name, tensor))
            continue;
        if (consumed.find(name) != consumed.end() || name == "per_layer_token_embd.weight")
            continue;
        StringView number;
        StringView suffix;
        const bool block_tensor = gguf_layer_name(name, number, suffix);
        bool mtp_layer = false;
        std::string layer_target;
        if (block_tensor)
        {
            uint32_t layer = 0;
            if (!parse_u32(number.data(), number.data() + number.size(), &layer) || layer >= config.source_layers)
                return Error{ErrorCode::InvalidModel, "Qwen GGUF tensor exceeds source layer count: " + name};
            mtp_layer = layer == config.layers && config.mtp_layers != 0;
            if (layer >= config.layers && !mtp_layer)
                continue;
            layer_target = mtp_layer ? "mtp.layers.0."
                                     : "model.language_model.layers." + std::string(number) + ".";
            StringView role;
            if (suffix == "ffn_gate_exps.weight")
                role = "gate";
            else if (suffix == "ffn_up_exps.weight")
                role = "up";
            else if (suffix == "ffn_down_exps.weight")
                role = "down";
            else if (suffix == "ffn_gate_up_exps.weight")
                role = "gate_up";
            if (!role.empty())
            {
                if (config.experts == 0 || tensor.shape.size() != 3 || tensor.shape[0] != config.experts
                    || tensor.size % config.experts != 0 || config.experts > 1024 * 1024 - result.size())
                    return Error{ErrorCode::InvalidModel, "invalid Qwen GGUF Expert bank: " + name};
                const uint64_t expert_size = tensor.size / config.experts;
                for (uint32_t index = 0; index < config.experts; ++index)
                {
                    SafetensorInfo info(tensor);
                    info.offset += static_cast<uint64_t>(index) * expert_size;
                    info.size = expert_size;
                    info.shape.erase(info.shape.begin());
                    const std::string target = layer_target + "mlp.experts." + std::to_string(index) + ".";
                    if (role == "gate_up")
                    {
                        if (info.shape[0] != config.intermediate * 2 || info.size % 2 != 0)
                            return Error{ErrorCode::InvalidModel, "invalid Qwen fused Expert gate/up bank: " + name};
                        info.shape[0] /= 2;
                        info.size /= 2;
                        auto status = add(target + "gate_proj.weight", info);
                        if (!status)
                            return status.error();
                        info.offset += info.size;
                        status = add(target + "up_proj.weight", std::move(info));
                        if (!status)
                            return status.error();
                    }
                    else
                    {
                        auto status = add(target + std::string(role) + "_proj.weight", std::move(info));
                        if (!status)
                            return status.error();
                    }
                }
                continue;
            }
            if ((extended || mtp_layer) && (suffix == "indexer.q_proj.weight" || suffix == "indexer.k_proj.weight"))
            {
                const std::string base = "blk." + std::string(number) + ".indexer.";
                const auto* query = archive.find(base + "q_proj.weight");
                const auto* key = archive.find(base + "k_proj.weight");
                if (!query || !key || query->shape.size() != 2 || key->shape.size() != 2
                    || query->shape[1] != key->shape[1] || query->dtype != key->dtype
                    || query->shape[0] > UINT32_MAX - key->shape[0])
                    return Error{ErrorCode::InvalidModel, "invalid Qwen4 GGUF indexer projection pair"};
                SafetensorInfo info(*query);
                auto transform = std::make_shared<GgufTensorTransform>();
                transform->sources = {info, SafetensorInfo(*key)};
                info.shape[0] += key->shape[0];
                info.size += key->size;
                info.transform = std::move(transform);
                auto status = add(layer_target + "self_attn.indexer.index_qk_proj.weight", std::move(info));
                if (!status)
                    return status.error();
                consumed.insert(base + "q_proj.weight");
                consumed.insert(base + "k_proj.weight");
                continue;
            }
            if (suffix == "attn_qkv_gate.weight")
            {
                const uint32_t key_rows = config.linear_keys * config.linear_key_dimension;
                const uint32_t qkv_rows = key_rows * 2 + config.linear_inner;
                const std::string target = "model.language_model.layers." + std::string(number) + ".linear_attn.";
                const bool reorder = config.linear_keys != config.linear_values;
                auto status = add_row_slice(target + "in_proj_qkv.weight", tensor, 0, qkv_rows,
                                            reorder ? qwen_grouped_rows(config.linear_keys, config.linear_values,
                                                                        config.linear_value_dimension, key_rows * 2)
                                                    : std::vector<uint32_t>{});
                if (!status)
                    return status.error();
                status = add_row_slice(target + "in_proj_z.weight", tensor, qkv_rows, config.linear_inner,
                                       reorder ? qwen_grouped_rows(config.linear_keys, config.linear_values,
                                                                   config.linear_value_dimension)
                                               : std::vector<uint32_t>{});
                if (!status)
                    return status.error();
                continue;
            }
            if (suffix == "ssm_beta_alpha.weight")
            {
                const std::string target = "model.language_model.layers." + std::string(number) + ".linear_attn.";
                const bool reorder = config.linear_keys != config.linear_values;
                auto status = add_row_slice(target + "in_proj_b.weight", tensor, 0, config.linear_values,
                                            reorder ? qwen_grouped_rows(config.linear_keys, config.linear_values, 1)
                                                    : std::vector<uint32_t>{});
                if (!status)
                    return status.error();
                status = add_row_slice(target + "in_proj_a.weight", tensor, config.linear_values,
                                       config.linear_values,
                                       reorder ? qwen_grouped_rows(config.linear_keys, config.linear_values, 1)
                                               : std::vector<uint32_t>{});
                if (!status)
                    return status.error();
                continue;
            }
            if ((extended || mtp_layer) && (suffix == "hc_attn_down_inject.weight" || suffix == "hc_ffn_down_inject.weight"))
            {
                const bool attention = str_starts_with(suffix.data(), suffix.size(), "hc_attn_");
                const std::string target = layer_target + (attention ? "attn" : "mlp") + "_hyper_connection.";
                auto status = add_row_slice(target + "input_mix_weight_down.weight", tensor, 0,
                                            config.hyper_low_rank, {});
                if (!status)
                    return status.error();
                status = add_row_slice(target + "block_inject_weight.weight", tensor,
                                       config.hyper_low_rank, config.hyper_count, {});
                if (!status)
                    return status.error();
                continue;
            }
        }
        auto target = mtp_layer ? qwen_mtp_tensor_name(name, suffix)
                                : qwen_tensor_name(name, extended, number, suffix);
        if (!target)
            return target.error();
        SafetensorInfo info(tensor);
        GgufTensorTransform transform;
        const std::string& canonical = target.value();
        if (str_ends_with(canonical, ".mlp.shared_expert_gate.weight"))
        {
            // GGML writes this one-output Linear as an n_embd vector. Restore
            // its logical row without transforming or copying the file range.
            if (info.shape == std::vector<uint32_t>{config.hidden})
                info.shape.insert(info.shape.begin(), 1);
            else if (info.shape != std::vector<uint32_t>{1, config.hidden})
                return Error{ErrorCode::InvalidModel, "invalid Qwen GGUF shared Expert gate shape: " + name};
        }
        // The converter folds zero-centred gammas to (1 + w) for every norm it
        // writes, including the MTP pre-FC input norms whose canonical names do
        // not end in `norm.weight`. The runtime adds the offset back, so strip it
        // here or those two gammas would be applied as (1 + w) + 1.
        const bool mtp_input_norm = canonical == "mtp.pre_fc_norm_embedding.weight"
                                    || canonical == "mtp.pre_fc_norm_hidden.weight";
        if ((str_ends_with(canonical, "norm.weight") || mtp_input_norm
             || str_ends_with(canonical, ".ple.norm_key.weight")
             || str_ends_with(canonical, ".ple.norm_query.weight") || str_ends_with(canonical, ".ple.norm_conv.weight"))
            && !str_ends_with(canonical, "linear_attn.norm.weight"))
            transform.value_transform = GgufValueTransform::SubtractOne;
        if (str_ends_with(canonical, "linear_attn.A_log"))
            transform.value_transform = GgufValueTransform::LogNegative;
        if (canonical.find(".linear_attn.") != std::string::npos && config.linear_keys != config.linear_values)
        {
            if (str_ends_with(canonical, "in_proj_qkv.weight") || str_ends_with(canonical, "conv1d.weight"))
                transform.row_indices = qwen_grouped_rows(config.linear_keys, config.linear_values, config.linear_value_dimension,
                                                          config.linear_keys * config.linear_key_dimension * 2);
            else if (str_ends_with(canonical, "in_proj_z.weight"))
                transform.row_indices = qwen_grouped_rows(config.linear_keys, config.linear_values, config.linear_value_dimension);
            else if (str_ends_with(canonical, "in_proj_a.weight") || str_ends_with(canonical, "in_proj_b.weight")
                     || str_ends_with(canonical, ".A_log") || str_ends_with(canonical, ".dt_bias"))
                transform.row_indices = qwen_grouped_rows(config.linear_keys, config.linear_values, 1);
            else if (str_ends_with(canonical, "out_proj.weight"))
            {
                auto columns = qwen_grouped_rows(config.linear_keys, config.linear_values, config.linear_value_dimension);
                if (is_qnk_dtype(tensor.dtype) || tensor.dtype == DType::MxFp4)
                {
                    transform.input_column_indices.resize(columns.size());
                    for (uint32_t column = 0; column < columns.size(); ++column)
                        transform.input_column_indices[columns[column]] = column;
                }
                else
                    transform.column_indices = std::move(columns);
            }
        }
        if (str_ends_with(canonical, "conv1d.weight"))
        {
            if (info.shape.size() != 2)
                return Error{ErrorCode::InvalidModel, "Qwen GGUF convolution must be a matrix"};
            info.shape.insert(info.shape.begin() + 1, 1);
        }
        if (transform.value_transform != GgufValueTransform::None || !transform.row_indices.empty()
            || !transform.column_indices.empty() || !transform.input_column_indices.empty())
        {
            transform.sources.push_back(SafetensorInfo(tensor));
            info.transform = std::make_shared<GgufTensorTransform>(std::move(transform));
        }
        auto status = add(canonical, std::move(info));
        if (!status)
            return status.error();
    }
    if (!archive.find("output.weight"))
    {
        auto status = add("lm_head.weight", SafetensorInfo(*archive.find("token_embd.weight")));
        if (!status)
            return status.error();
    }
    if (extended)
    {
        const std::string ple_prefix = archive.find_metadata(config.architecture + ".ple.layers")
                                           ? (config.architecture + ".ple.")
                                           : std::string("qwen4exp.ple.");
        auto ple_layers = qwen_gguf_integers(archive, ple_prefix + "layers");
        const auto* table = archive.find("per_layer_token_embd.weight");
        if (!ple_layers || ple_layers.value().size() != 1 || ple_layers.value()[0] < 0
            || ple_layers.value()[0] >= config.layers || !table || table->shape.size() != 2)
            return Error{ErrorCode::InvalidModel, "invalid Qwen4 GGUF PLE embedding metadata"};
        const std::string prefix = "model.language_model.layers." + std::to_string(ple_layers.value()[0]) + ".ple.ple_embedding.";
        static const std::pair<const char*, const char*> ple_fields[] = {
            {"layer_multipliers", "layer_multipliers"},
            {"head_offsets", "ngram_heads_offsets"},
            {"head_vocab_sizes", "ngram_heads_vocab_sizes"}};
        for (const auto& field : ple_fields)
        {
            const char* source = field.first;
            const char* target = field.second;
            auto values = qwen_gguf_integers(archive, ple_prefix + source);
            if (!values)
                return values.error();
            auto transform = std::make_shared<GgufTensorTransform>();
            transform->generated_i64 = std::move(values).value();
            SafetensorInfo info;
            info.dtype = "I64";
            info.shape = {static_cast<uint32_t>(transform->generated_i64.size())};
            info.size = static_cast<uint64_t>(info.shape[0]) * sizeof(int64_t);
            info.transform = std::move(transform);
            auto status = add(prefix + target, std::move(info));
            if (!status)
                return status.error();
        }
        auto status = add(prefix + "ngram_embedding.shard_0.weight", SafetensorInfo(*table));
        if (!status)
            return status.error();
    }
    return result;
}

} // namespace moe
} // namespace ncnn
