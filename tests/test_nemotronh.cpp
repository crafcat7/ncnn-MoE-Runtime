#include "test_runtime_decls.h"
#include "test_runtime_support.h"

#include "backends/vulkan/vulkan.h"
#include "kernels/mamba2.h"
#include "models/tokenizer.h"

namespace ncnn {
namespace moe {

struct NemotronHSafetensorSpec
{
    std::string name;
    std::string dtype;
    std::vector<uint32_t> shape;
    std::vector<uint8_t> data;
};

static std::vector<uint8_t> float32_to_raw_bytes(const std::vector<float>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(float));
    if (!values.empty())
        std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

static void write_nemotronh_text_file(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream out(path, std::ios::binary);
    check(static_cast<bool>(out));
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    check(static_cast<bool>(out));
}

static void write_nemotronh_safetensors_file(const std::filesystem::path& path,
                                             const std::vector<NemotronHSafetensorSpec>& specs)
{
    std::string header = "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < specs.size(); ++i)
    {
        if (i != 0)
            header += ",";
        const auto& s = specs[i];
        header += "\"" + s.name + "\":{\"dtype\":\"" + s.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < s.shape.size(); ++d)
        {
            if (d != 0)
                header += ",";
            header += std::to_string(s.shape[d]);
        }
        const uint64_t end = offset + s.data.size();
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
        offset = end;
    }
    header += "}";
    while (header.size() % 8 != 0)
        header.push_back(' ');

    std::ofstream out(path, std::ios::binary);
    check(static_cast<bool>(out));
    const uint64_t header_len = header.size();
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& s : specs)
    {
        if (!s.data.empty())
            out.write(reinterpret_cast<const char*>(s.data.data()), static_cast<std::streamsize>(s.data.size()));
    }
    check(static_cast<bool>(out));
}

static std::vector<float> nemotronh_deterministic_weights(size_t count, float scale, float offset = 0.0f)
{
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i)
    {
        const int signed_mod = static_cast<int>(i % 19) - 9;
        v[i] = offset + scale * static_cast<float>(signed_mod);
    }
    return v;
}

struct NemotronHMamba2RefState
{
    uint32_t hidden = 0;
    uint32_t num_heads = 0;
    uint32_t head_dim = 0;
    uint32_t n_groups = 0;
    uint32_t ssm_state_size = 0;
    uint32_t conv_kernel = 0;
    float eps = 1e-5f;
    float dt_min = 0.0f;
    float dt_max = std::numeric_limits<float>::infinity();

    std::vector<float> pre_norm_w;
    std::vector<float> in_proj_w;
    std::vector<float> conv_w;
    std::vector<float> conv_b;
    std::vector<float> a_log;
    std::vector<float> d_param;
    std::vector<float> dt_bias;
    std::vector<float> norm_w;
    std::vector<float> out_proj_w;

    std::vector<float> conv_state;
    std::vector<float> ssm_state;

    std::vector<float> step(const float* x_in)
    {
        const uint32_t d_inner = num_heads * head_dim;
        const uint32_t bc_dim = n_groups * ssm_state_size;
        const uint32_t conv_dim = d_inner + 2 * bc_dim;
        const uint32_t in_proj_rows = d_inner + conv_dim + num_heads;

        auto silu = [](float x) {
            return x / (1.0f + std::exp(-x));
        };
        auto softplus = [](float x) {
            return x > 20.0f ? x : std::log1p(std::exp(x));
        };

        float sq = 0.0f;
        for (uint32_t c = 0; c < hidden; ++c)
            sq += x_in[c] * x_in[c];
        const float inv_rms_in = 1.0f / std::sqrt(sq / static_cast<float>(hidden) + eps);
        std::vector<float> normed(hidden);
        for (uint32_t c = 0; c < hidden; ++c)
            normed[c] = x_in[c] * inv_rms_in * pre_norm_w[c];

        std::vector<float> proj(in_proj_rows, 0.0f);
        for (uint32_t r = 0; r < in_proj_rows; ++r)
        {
            float acc = 0.0f;
            for (uint32_t c = 0; c < hidden; ++c)
                acc += in_proj_w[r * hidden + c] * normed[c];
            proj[r] = acc;
        }

        const float* z = proj.data();
        const float* raw_xbc = proj.data() + d_inner;
        const float* dt_raw = proj.data() + d_inner + conv_dim;

        std::vector<float> act_xbc(conv_dim, 0.0f);
        for (uint32_t c = 0; c < conv_dim; ++c)
        {
            for (uint32_t k = 0; k + 1 < conv_kernel; ++k)
                conv_state[c * conv_kernel + k] = conv_state[c * conv_kernel + k + 1];
            conv_state[c * conv_kernel + conv_kernel - 1] = raw_xbc[c];
            float acc = conv_b[c];
            for (uint32_t k = 0; k < conv_kernel; ++k)
                acc += conv_state[c * conv_kernel + k] * conv_w[c * conv_kernel + k];
            act_xbc[c] = silu(acc);
        }

        std::vector<float> y(d_inner, 0.0f);
        const uint32_t heads_per_group = num_heads / n_groups;
        for (uint32_t h = 0; h < num_heads; ++h)
        {
            const uint32_t g = h / heads_per_group;
            const float A = -std::exp(a_log[h]);
            const float dt = std::clamp(softplus(dt_raw[h] + dt_bias[h]), dt_min, dt_max);
            const float dA = std::exp(dt * A);
            for (uint32_t p = 0; p < head_dim; ++p)
            {
                const float x_val = act_xbc[h * head_dim + p];
                float acc = 0.0f;
                for (uint32_t n = 0; n < ssm_state_size; ++n)
                {
                    const size_t idx = (static_cast<size_t>(h) * head_dim + p) * ssm_state_size + n;
                    const float B = act_xbc[d_inner + g * ssm_state_size + n];
                    const float C = act_xbc[d_inner + bc_dim + g * ssm_state_size + n];
                    ssm_state[idx] = dA * ssm_state[idx] + dt * x_val * B;
                    acc += ssm_state[idx] * C;
                }
                y[h * head_dim + p] = acc + d_param[h] * x_val;
            }
        }

        // MambaRMSNormGated(norm_before_gate=False, group_size=d_inner / n_groups)
        for (uint32_t i = 0; i < d_inner; ++i)
            y[i] *= silu(z[i]);
        const uint32_t group_size = d_inner / n_groups;
        for (uint32_t g = 0; g < n_groups; ++g)
        {
            float gsq = 0.0f;
            for (uint32_t j = 0; j < group_size; ++j)
                gsq += y[g * group_size + j] * y[g * group_size + j];
            const float inv = 1.0f / std::sqrt(gsq / static_cast<float>(group_size) + eps);
            for (uint32_t j = 0; j < group_size; ++j)
                y[g * group_size + j] *= inv * norm_w[g * group_size + j];
        }

        std::vector<float> out(hidden, 0.0f);
        for (uint32_t r = 0; r < hidden; ++r)
        {
            float acc = x_in[r];
            for (uint32_t c = 0; c < d_inner; ++c)
                acc += out_proj_w[r * d_inner + c] * y[c];
            out[r] = acc;
        }
        return out;
    }
};

// One synthetic NemotronH checkpoint description. The defaults match the CPU
// reference fixture; the Vulkan parity fixture uses the wider variant.
struct NemotronHFixture
{
    uint32_t hidden = 32;
    uint32_t attn_head_dim = 8;
    uint32_t mamba_head_dim = 8;
    uint32_t ssm_state = 4;
    uint32_t conv_kernel = 3;
    uint32_t moe_inter = 32;
    uint32_t shared_inter = 64;
    uint32_t dense_inter = 0;
    bool bfloat16 = false;
    bool mxfp4_sidecar = false;
};

static void build_synthetic_nemotronh_checkpoint(const std::filesystem::path& dir,
                                                 const NemotronHFixture& fixture)
{
    const uint32_t vocab = 64;
    const uint32_t hidden = fixture.hidden;
    const bool has_dense = fixture.dense_inter != 0;
    const uint32_t num_layers = has_dense ? 4 : 3;
    const std::string pattern = has_dense ? "M*E-" : "M*E";
    const uint32_t attn_heads = 4;
    const uint32_t attn_kv_heads = 2;
    const uint32_t attn_head_dim = fixture.attn_head_dim;
    const uint32_t mamba_heads = 4;
    const uint32_t mamba_head_dim = fixture.mamba_head_dim;
    const uint32_t n_groups = 2;
    const uint32_t ssm_state = fixture.ssm_state;
    const uint32_t conv_kernel = fixture.conv_kernel;
    const uint32_t n_routed = 4;
    const uint32_t top_k = 2;
    const uint32_t moe_inter = fixture.moe_inter;
    const uint32_t shared_inter = fixture.shared_inter;
    const uint32_t dense_inter = fixture.dense_inter;

    std::string cfg = "{";
    cfg += "\"model_type\":\"nemotron_h\",";
    cfg += "\"vocab_size\":" + std::to_string(vocab) + ",";
    cfg += "\"hidden_size\":" + std::to_string(hidden) + ",";
    cfg += "\"num_hidden_layers\":" + std::to_string(num_layers) + ",";
    cfg += "\"hybrid_override_pattern\":\"" + pattern + "\",";
    cfg += "\"layer_norm_epsilon\":1e-5,";
    cfg += "\"max_position_embeddings\":1024,";
    cfg += "\"tie_word_embeddings\":false,";
    cfg += std::string("\"dtype\":\"") + (fixture.bfloat16 ? "bfloat16" : "float32") + "\",";
    cfg += "\"num_attention_heads\":" + std::to_string(attn_heads) + ",";
    cfg += "\"num_key_value_heads\":" + std::to_string(attn_kv_heads) + ",";
    cfg += "\"head_dim\":" + std::to_string(attn_head_dim) + ",";
    cfg += "\"attention_bias\":false,";
    cfg += "\"mamba_num_heads\":" + std::to_string(mamba_heads) + ",";
    cfg += "\"mamba_head_dim\":" + std::to_string(mamba_head_dim) + ",";
    cfg += "\"n_groups\":" + std::to_string(n_groups) + ",";
    cfg += "\"ssm_state_size\":" + std::to_string(ssm_state) + ",";
    cfg += "\"conv_kernel\":" + std::to_string(conv_kernel) + ",";
    cfg += "\"time_step_limit\":[0.0,{\"__float__\":\"Infinity\"}],";
    cfg += "\"n_routed_experts\":" + std::to_string(n_routed) + ",";
    cfg += "\"num_experts_per_tok\":" + std::to_string(top_k) + ",";
    cfg += "\"moe_intermediate_size\":" + std::to_string(moe_inter) + ",";
    cfg += "\"n_shared_experts\":1,";
    cfg += "\"moe_shared_expert_intermediate_size\":" + std::to_string(shared_inter) + ",";
    cfg += "\"n_group\":1,\"topk_group\":1,\"norm_topk_prob\":true,";
    cfg += "\"routed_scaling_factor\":2.5,";
    cfg += "\"intermediate_size\":" + std::to_string(dense_inter) + ",";
    cfg += "\"mlp_hidden_act\":\"relu2\"";
    cfg += "}";
    write_nemotronh_text_file(dir / "config.json", cfg);

    std::vector<NemotronHSafetensorSpec> specs;
    auto add_f32 = [&](std::string name, std::vector<uint32_t> shape, std::vector<float> vals) {
        specs.push_back({std::move(name), "F32", std::move(shape), float32_to_raw_bytes(vals)});
    };

    add_f32("backbone.embeddings.weight", {vocab, hidden}, nemotronh_deterministic_weights(vocab * hidden, 0.02f));
    add_f32("backbone.norm_f.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add_f32("lm_head.weight", {vocab, hidden}, nemotronh_deterministic_weights(vocab * hidden, 0.015f));

    // Layer 0: Mamba2
    const uint32_t d_inner = mamba_heads * mamba_head_dim;
    const uint32_t conv_dim = d_inner + 2 * n_groups * ssm_state;
    const uint32_t in_proj_rows = d_inner + conv_dim + mamba_heads;
    add_f32("backbone.layers.0.norm.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add_f32("backbone.layers.0.mixer.in_proj.weight", {in_proj_rows, hidden},
            nemotronh_deterministic_weights(in_proj_rows * hidden, 0.01f));
    add_f32("backbone.layers.0.mixer.conv1d.weight", {conv_dim, 1, conv_kernel},
            nemotronh_deterministic_weights(conv_dim * conv_kernel, 0.03f, 0.05f));
    add_f32("backbone.layers.0.mixer.conv1d.bias", {conv_dim}, nemotronh_deterministic_weights(conv_dim, 0.01f));
    add_f32("backbone.layers.0.mixer.A_log", {mamba_heads}, {-0.5f, -0.3f, -0.7f, -0.4f});
    add_f32("backbone.layers.0.mixer.D", {mamba_heads}, {0.5f, 0.4f, 0.6f, 0.3f});
    add_f32("backbone.layers.0.mixer.dt_bias", {mamba_heads}, {-1.0f, -0.8f, -1.2f, -0.9f});
    add_f32("backbone.layers.0.mixer.norm.weight", {d_inner}, std::vector<float>(d_inner, 1.0f));
    add_f32("backbone.layers.0.mixer.out_proj.weight", {hidden, d_inner},
            nemotronh_deterministic_weights(hidden * d_inner, 0.01f));

    // Layer 1: NoPE Attention
    const uint32_t kv_dim = attn_kv_heads * attn_head_dim;
    add_f32("backbone.layers.1.norm.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add_f32("backbone.layers.1.mixer.q_proj.weight", {hidden, hidden}, nemotronh_deterministic_weights(hidden * hidden, 0.01f));
    add_f32("backbone.layers.1.mixer.k_proj.weight", {kv_dim, hidden}, nemotronh_deterministic_weights(kv_dim * hidden, 0.01f));
    add_f32("backbone.layers.1.mixer.v_proj.weight", {kv_dim, hidden}, nemotronh_deterministic_weights(kv_dim * hidden, 0.01f));
    add_f32("backbone.layers.1.mixer.o_proj.weight", {hidden, hidden}, nemotronh_deterministic_weights(hidden * hidden, 0.01f));

    // Layer 2: UpDown Relu2 MoE
    add_f32("backbone.layers.2.norm.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add_f32("backbone.layers.2.mixer.gate.weight", {n_routed, hidden}, nemotronh_deterministic_weights(n_routed * hidden, 0.02f));
    add_f32("backbone.layers.2.mixer.gate.e_score_correction_bias", {n_routed}, {0.1f, -0.05f, 0.2f, 0.0f});
    add_f32("backbone.layers.2.mixer.shared_experts.up_proj.weight", {shared_inter, hidden},
            nemotronh_deterministic_weights(shared_inter * hidden, 0.01f));
    add_f32("backbone.layers.2.mixer.shared_experts.down_proj.weight", {hidden, shared_inter},
            nemotronh_deterministic_weights(hidden * shared_inter, 0.01f));
    for (uint32_t e = 0; e < n_routed; ++e)
    {
        const std::string ep = "backbone.layers.2.mixer.experts." + std::to_string(e) + ".";
        add_f32(ep + "up_proj.weight", {moe_inter, hidden},
                nemotronh_deterministic_weights(moe_inter * hidden, 0.01f, 0.002f * static_cast<float>(e)));
        add_f32(ep + "down_proj.weight", {hidden, moe_inter},
                nemotronh_deterministic_weights(hidden * moe_inter, 0.01f, -0.001f * static_cast<float>(e)));
    }
    if (has_dense)
    {
        add_f32("backbone.layers.3.norm.weight", {hidden}, std::vector<float>(hidden, 1.0f));
        add_f32("backbone.layers.3.mixer.up_proj.weight", {dense_inter, hidden},
                nemotronh_deterministic_weights(dense_inter * hidden, 0.01f));
        add_f32("backbone.layers.3.mixer.down_proj.weight", {hidden, dense_inter},
                nemotronh_deterministic_weights(hidden * dense_inter, 0.01f));
    }
    write_nemotronh_safetensors_file(dir / "model.safetensors", specs);

    if (fixture.mxfp4_sidecar)
    {
        const uint32_t up_groups = hidden / 32;
        const uint32_t down_groups = moe_inter / 32;
        std::vector<NemotronHSafetensorSpec> sidecar;
        sidecar.push_back({"ncnn_moe_nemotron_h.layers.2.experts.up.blocks",
                           "U8",
                           {n_routed, moe_inter, up_groups, 16},
                           std::vector<uint8_t>(static_cast<size_t>(n_routed) * moe_inter * up_groups * 16, 0x22u)});
        sidecar.push_back({"ncnn_moe_nemotron_h.layers.2.experts.up.scales",
                           "U8",
                           {n_routed, moe_inter, up_groups},
                           std::vector<uint8_t>(static_cast<size_t>(n_routed) * moe_inter * up_groups, 125u)});
        sidecar.push_back({"ncnn_moe_nemotron_h.layers.2.experts.down.blocks",
                           "U8",
                           {n_routed, hidden, down_groups, 16},
                           std::vector<uint8_t>(static_cast<size_t>(n_routed) * hidden * down_groups * 16, 0x11u)});
        sidecar.push_back({"ncnn_moe_nemotron_h.layers.2.experts.down.scales",
                           "U8",
                           {n_routed, hidden, down_groups},
                           std::vector<uint8_t>(static_cast<size_t>(n_routed) * hidden * down_groups, 125u)});
        write_nemotronh_safetensors_file(dir / "ncnn-moe-nemotron-h-mxfp4.safetensors", sidecar);
    }
}

static void build_synthetic_nemotronh_tokenizer(const std::filesystem::path& dir)
{
    write_nemotronh_text_file(dir / "config.json", "{\"model_type\":\"nemotron_h\",\"vocab_size\":400}");
    write_nemotronh_text_file(dir / "tokenizer_config.json",
                              "{\"tokenizer_class\":\"TokenizersBackend\",\"clean_up_tokenization_spaces\":false,"
                              "\"add_prefix_space\":false,\"bos_token\":\"<s>\",\"eos_token\":\"<|im_end|>\"}");

    // 6 added tokens (0..5) + 256 byte-level tokens (6..261) + 2 merged tokens (262..263) = 264 base vocab.
    auto byte_symbol = [](uint32_t b) -> std::string {
        uint32_t cp = b;
        if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)))
        {
            uint32_t skip = 0;
            for (uint32_t x = 0; x < b; ++x)
            {
                if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255)))
                    ++skip;
            }
            cp = 256 + skip;
        }
        std::string s;
        if (cp < 0x80)
        {
            s.push_back(static_cast<char>(cp));
        }
        else
        {
            s.push_back(static_cast<char>(0xc0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        }
        return s;
    };

    const std::vector<std::pair<std::string, bool>> special = {
        {"<unk>", true},
        {"<s>", true},
        {"<|im_start|>", true},
        {"<|im_end|>", true},
        {"<think>", false},
        {"</think>", false},
    };

    std::string tok = "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[";
    for (size_t i = 0; i < special.size(); ++i)
    {
        if (i != 0)
            tok += ",";
        tok += "{\"id\":" + std::to_string(i) + ",\"content\":\"" + special[i].first
               + "\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":"
               + (special[i].second ? "true" : "false") + "}";
    }
    tok += "],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[";
    tok += "{\"type\":\"Split\",\"pattern\":{\"Regex\":";
    tok += json_escape("[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
                       "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
                       "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");
    tok += "},\"behavior\":\"Isolated\",\"invert\":false},";
    tok += "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},";
    tok += "\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":true},";
    tok += "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},";
    tok += "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,";
    tok += "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":true,\"vocab\":{";
    bool first = true;
    auto emit_vocab = [&](const std::string& piece, size_t id) {
        if (!first)
            tok += ",";
        first = false;
        tok += json_escape(piece) + ":" + std::to_string(id);
    };
    for (size_t i = 0; i < special.size(); ++i)
        emit_vocab(special[i].first, i);
    for (uint32_t b = 0; b < 256; ++b)
        emit_vocab(byte_symbol(b), 6 + b);
    const std::string space_sym = byte_symbol(' ');
    emit_vocab("hi", 262);
    emit_vocab(space_sym + "hi", 263);
    tok += "},\"merges\":[[\"h\",\"i\"],[" + json_escape(space_sym) + ",\"hi\"]]}}";
    write_nemotronh_text_file(dir / "tokenizer.json", tok);

    write_nemotronh_text_file(dir / "unitron_extension_manifest.json",
                              "{\"embedding_rows\":400,\"framing\":{\"<|img_start|>\":300,\"<|img_end|>\":301,\"<|vis_row|>\":302},"
                              "\"vision\":{\"prefix\":\"<|vis_\",\"suffix\":\"|>\",\"start_id\":303,\"count\":90}}");
}

void test_mamba2_prefill_decode_and_reference()
{
    NemotronHMamba2RefState ref;
    ref.hidden = 8;
    ref.num_heads = 4;
    ref.head_dim = 2;
    ref.n_groups = 2;
    ref.ssm_state_size = 4;
    ref.conv_kernel = 3;
    ref.eps = 1e-5f;
    ref.dt_min = 0.001f;
    ref.dt_max = 0.1f;

    const uint32_t d_inner = ref.num_heads * ref.head_dim;
    const uint32_t conv_dim = d_inner + 2 * ref.n_groups * ref.ssm_state_size;
    const uint32_t in_proj_rows = d_inner + conv_dim + ref.num_heads;

    ref.pre_norm_w = {1.0f, 1.1f, 0.9f, 1.05f, 0.95f, 1.0f, 1.2f, 0.85f};
    ref.in_proj_w = nemotronh_deterministic_weights(in_proj_rows * ref.hidden, 0.02f);
    ref.conv_w = nemotronh_deterministic_weights(conv_dim * ref.conv_kernel, 0.03f, 0.04f);
    ref.conv_b = nemotronh_deterministic_weights(conv_dim, 0.01f);
    ref.a_log = {-0.6f, -0.4f, -0.8f, -0.3f};
    ref.d_param = {0.5f, -0.2f, 0.7f, 0.1f};
    ref.dt_bias = {-0.9f, -1.1f, -0.7f, -1.3f};
    ref.norm_w = nemotronh_deterministic_weights(d_inner, 0.05f, 1.0f);
    ref.out_proj_w = nemotronh_deterministic_weights(ref.hidden * d_inner, 0.02f);
    ref.conv_state.assign(static_cast<size_t>(conv_dim) * ref.conv_kernel, 0.0f);
    ref.ssm_state.assign(static_cast<size_t>(ref.num_heads) * ref.head_dim * ref.ssm_state_size, 0.0f);

    WeightStore weights;
    CompiledOperatorTable operators;
    AttentionBlockPlan plan;
    plan.kind = AttentionKind::Mamba2;
    plan.head_count = ref.num_heads;
    plan.kv_head_count = ref.n_groups;
    plan.head_dimension = ref.ssm_state_size;
    plan.value_head_dimension = ref.head_dim;
    plan.convolution_kernel_size = ref.conv_kernel;
    plan.norm_epsilon = ref.eps;
    plan.mamba_dt_min = ref.dt_min;
    plan.mamba_dt_max = ref.dt_max;
    auto add_f32 = [&](std::string name, std::vector<uint32_t> shape, std::vector<float> values) {
        return add_float_tensor(weights, name, std::move(shape), std::move(values));
    };
    plan.pre_attention_norm_weight = add_f32("pre_norm", {ref.hidden}, ref.pre_norm_w);
    plan.mamba_in_proj_weight = add_f32("in_proj", {in_proj_rows, ref.hidden}, ref.in_proj_w);
    plan.mamba_conv_weight = add_f32("conv_w", {conv_dim, ref.conv_kernel}, ref.conv_w);
    plan.mamba_conv_bias = add_f32("conv_b", {conv_dim}, ref.conv_b);
    plan.mamba_a_log = add_f32("a_log", {ref.num_heads}, ref.a_log);
    plan.mamba_d = add_f32("d", {ref.num_heads}, ref.d_param);
    plan.mamba_dt_bias = add_f32("dt_bias", {ref.num_heads}, ref.dt_bias);
    plan.mamba_norm_weight = add_f32("norm_w", {d_inner}, ref.norm_w);
    plan.output_weight = add_f32("out_proj", {ref.hidden, d_inner}, ref.out_proj_w);

    const size_t prompt_len = 5;
    ActivationBuffer prompt(prompt_len, ref.hidden);
    for (size_t t = 0; t < prompt_len; ++t)
    {
        for (uint32_t c = 0; c < ref.hidden; ++c)
            prompt.row(t)[c] = 0.1f * static_cast<float>(t + 1) + 0.05f * static_cast<float>(c) - 0.2f;
    }

    LayerCache prefill_cache;
    Mamba2Scratch scratch;
    ActivationBuffer prefill_out;
    auto prefill_status = forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, prefill_cache, scratch, prompt, prefill_out, g_test_optimization_flags);
    check(static_cast<bool>(prefill_status));
    check(prefill_out.rows() == prompt_len && prefill_out.columns() == ref.hidden);

    LayerCache decode_cache;
    for (size_t t = 0; t < prompt_len; ++t)
    {
        const std::vector<float> ref_row = ref.step(prompt.row(t));
        ActivationBuffer tok(1, ref.hidden);
        std::memcpy(tok.row(0), prompt.row(t), ref.hidden * sizeof(float));
        ActivationBuffer dec_out;
        auto dec_status = forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, decode_cache, scratch, tok, dec_out, g_test_optimization_flags);
        check(static_cast<bool>(dec_status));
        for (uint32_t c = 0; c < ref.hidden; ++c)
        {
            check_near(prefill_out.row(t)[c], ref_row[c], 1e-5f);
            check_near(dec_out.row(0)[c], ref_row[c], 1e-5f);
        }
    }

    // Verify LayerCacheTransaction rollback restores Mamba2 convolution and SSM state cleanly.
    std::vector<LayerCache> caches{prefill_cache};
    check(static_cast<bool>(begin_state_cache_transaction(caches, 2)));
    for (int s = 0; s < 2; ++s)
    {
        ActivationBuffer spec_tok(1, ref.hidden);
        for (uint32_t c = 0; c < ref.hidden; ++c)
            spec_tok.row(0)[c] = 0.5f + 0.1f * static_cast<float>(s);
        ActivationBuffer spec_out;
        check(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, caches[0], scratch, spec_tok, spec_out, g_test_optimization_flags)));
    }
    check(static_cast<bool>(finish_state_cache_transaction(caches, 0)));

    ActivationBuffer next_tok(1, ref.hidden);
    for (uint32_t c = 0; c < ref.hidden; ++c)
        next_tok.row(0)[c] = -0.3f + 0.04f * static_cast<float>(c);
    ActivationBuffer rolled_out;
    ActivationBuffer clean_out;
    check(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, caches[0], scratch, next_tok, rolled_out, g_test_optimization_flags)));
    check(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, decode_cache, scratch, next_tok, clean_out, g_test_optimization_flags)));
    for (uint32_t c = 0; c < ref.hidden; ++c)
        check_near(rolled_out.row(0)[c], clean_out.row(0)[c], 1e-6f);
}

void test_nemotronh_hybrid_compile_and_execute()
{
    Runtime runtime;

    // 1. Native Float32 checkpoint execution
    ScopedTestDirectory f32_dir("ncnn_moe_nemotronh_f32_");
    build_synthetic_nemotronh_checkpoint(f32_dir.path(), NemotronHFixture{});
    Option f32_opt;
    f32_opt.hybrid_mode = HybridMode::CpuOnly;
    auto f32_model = runtime.load_model(f32_dir.path(), f32_opt);
    if (!f32_model)
        throw std::runtime_error("nemotron_h F32 load failed: " + f32_model.error().message);
    const auto& desc = f32_model.value()->descriptor();
    check(desc.model_type == "nemotron_h");
    check(desc.layers.size() == 3);
    check(desc.layers[0].attention.kind == AttentionKind::Mamba2);
    check(desc.layers[1].attention.kind == AttentionKind::Standard);
    check(has_flag(desc.layers[1].attention.flags, AttentionDescriptorNoRope));
    check(desc.layers[2].moe.layout == ExpertLayout::UpDown);
    check(desc.layers[2].moe.activation == ExpertActivation::Relu2);
    check(desc.layers[2].moe.shared_intermediate_size == 64);

    auto f32_sess = runtime.create_session(f32_model.value());
    check(static_cast<bool>(f32_sess));
    const std::vector<int32_t> prompt = {1, 5, 12, 7};
    auto f32_pre = f32_sess.value()->prefill(prompt);
    if (!f32_pre)
        throw std::runtime_error("nemotron_h F32 prefill failed: " + f32_pre.error().message);
    check(f32_pre.value().logits.size() == desc.vocabulary_size);
    for (float v : f32_pre.value().logits)
        check(std::isfinite(v));
    auto f32_dec = f32_sess.value()->decode(9);
    if (!f32_dec)
        throw std::runtime_error("nemotron_h F32 decode failed: " + f32_dec.error().message);
    check(f32_dec.value().logits.size() == desc.vocabulary_size);
    for (float v : f32_dec.value().logits)
        check(std::isfinite(v));

    // Verify determinism across sessions and CPU step-by-step equivalence.
    auto f32_sess2 = runtime.create_session(f32_model.value());
    check(static_cast<bool>(f32_sess2));
    for (size_t i = 0; i < prompt.size(); ++i)
    {
        auto step = f32_sess2.value()->decode(prompt[i]);
        check(static_cast<bool>(step));
        if (i + 1 == prompt.size())
        {
            for (size_t k = 0; k < desc.vocabulary_size; ++k)
                check_near(step.value().logits[k], f32_pre.value().logits[k], 1e-4f);
        }
    }

    // 2. Online F32 -> BF16 conversion (torch_dtype = "bfloat16" over F32 shards)
    ScopedTestDirectory bf16_dir("ncnn_moe_nemotronh_bf16_");
    NemotronHFixture bf16_fixture;
    bf16_fixture.bfloat16 = true;
    build_synthetic_nemotronh_checkpoint(bf16_dir.path(), bf16_fixture);
    auto bf16_model = runtime.load_model(bf16_dir.path(), f32_opt);
    if (!bf16_model)
        throw std::runtime_error("nemotron_h BF16 load failed: " + bf16_model.error().message);
    check(bf16_model.value()->descriptor().activation_dtype == DType::BFloat16);
    auto bf16_sess = runtime.create_session(bf16_model.value());
    check(static_cast<bool>(bf16_sess));
    auto bf16_pre = bf16_sess.value()->prefill(prompt);
    check(static_cast<bool>(bf16_pre));
    for (size_t k = 0; k < desc.vocabulary_size; ++k)
    {
        check(std::isfinite(bf16_pre.value().logits[k]));
        check_near(bf16_pre.value().logits[k], f32_pre.value().logits[k], 5e-2f);
    }

    // 3. On-demand file-backed UpDown MXFP4 sidecar execution via ExpertCache
    ScopedTestDirectory mxfp4_dir("ncnn_moe_nemotronh_mxfp4_");
    NemotronHFixture mxfp4_fixture;
    mxfp4_fixture.bfloat16 = true;
    mxfp4_fixture.mxfp4_sidecar = true;
    build_synthetic_nemotronh_checkpoint(mxfp4_dir.path(), mxfp4_fixture);
    Option ondemand_opt;
    ondemand_opt.hybrid_mode = HybridMode::CpuOnly;
    ondemand_opt.expert_memory_mode = ExpertMemoryMode::OnDemand;
    ondemand_opt.expert_cache_size = 4ull * 1024ull * 1024ull;
    auto mxfp4_model = runtime.load_model(mxfp4_dir.path(), ondemand_opt);
    if (!mxfp4_model)
        throw std::runtime_error("nemotron_h MXFP4 sidecar load failed: " + mxfp4_model.error().message);
    check(mxfp4_model.value()->descriptor().layers[2].moe.expert_weight_dtype == DType::MxFp4);
    check(has_flag(mxfp4_model.value()->descriptor().layers[2].moe.flags, MoeDescriptorFileBackedExperts));
    auto mxfp4_sess = runtime.create_session(mxfp4_model.value());
    check(static_cast<bool>(mxfp4_sess));
    auto mxfp4_pre = mxfp4_sess.value()->prefill(prompt);
    if (!mxfp4_pre)
        throw std::runtime_error("nemotron_h MXFP4 prefill failed: " + mxfp4_pre.error().message);
    auto mxfp4_dec = mxfp4_sess.value()->decode(9);
    if (!mxfp4_dec)
        throw std::runtime_error("nemotron_h MXFP4 decode failed: " + mxfp4_dec.error().message);
    for (float v : mxfp4_dec.value().logits)
        check(std::isfinite(v));

#if defined(NCNN_MOE_WITH_VULKAN) && NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() > 0)
    {
        // NemotronH layers are single-sublayer blocks (mixer-only or FFN-only),
        // so the per-node hybrid contract applies: mixer/attention nodes run on
        // Vulkan while the routed/Shared Expert nodes stay on the CPU. The
        // resident segment/bank chain needs paired attention+FFN layers and is
        // not applicable here. An FP32 checkpoint keeps the Mamba2 Vulkan path
        // on its native-linear representation.
        auto check_vulkan_parity = [&](const char* tag) {
            ScopedTestDirectory vk_dir(tag);
            NemotronHFixture fixture;
            fixture.hidden = 64;
            fixture.attn_head_dim = 16;
            fixture.mamba_head_dim = 16;
            fixture.ssm_state = 8;
            fixture.conv_kernel = 4;
            fixture.moe_inter = 128;
            fixture.shared_inter = 128;
            fixture.dense_inter = 128;
            build_synthetic_nemotronh_checkpoint(vk_dir.path(), fixture);

            Option vk_cpu_opt;
            vk_cpu_opt.hybrid_mode = HybridMode::CpuOnly;
            auto cpu_m = runtime.load_model(vk_dir.path(), vk_cpu_opt);
            if (!cpu_m)
                throw std::runtime_error("vulkan parity CPU load failed: " + cpu_m.error().message);
            auto cpu_s = runtime.create_session(cpu_m.value());
            check(static_cast<bool>(cpu_s));
            auto cpu_pre = cpu_s.value()->prefill(prompt);
            if (!cpu_pre)
                throw std::runtime_error("vulkan parity CPU prefill failed: " + cpu_pre.error().message);
            auto cpu_d1 = cpu_s.value()->decode(9);
            auto cpu_d2 = cpu_s.value()->decode(11);
            check(static_cast<bool>(cpu_d1) && static_cast<bool>(cpu_d2));

            Option vk_gpu_opt;
            vk_gpu_opt.hybrid_mode = HybridMode::HybridExperts;
            vk_gpu_opt.vulkan_device_index = get_default_gpu_index();
            vk_gpu_opt.flags |= OptionDisableGpuExpertExecution;
            auto gpu_m = runtime.load_model(vk_dir.path(), vk_gpu_opt);
            if (!gpu_m)
                throw std::runtime_error("vulkan parity GPU load failed: " + gpu_m.error().message);
            auto gpu_s = runtime.create_session(gpu_m.value());
            check(static_cast<bool>(gpu_s));
            auto gpu_pre = gpu_s.value()->prefill(prompt);
            if (!gpu_pre)
                throw std::runtime_error("vulkan parity GPU prefill failed: " + gpu_pre.error().message);
            auto gpu_d1 = gpu_s.value()->decode(9);
            if (!gpu_d1)
                throw std::runtime_error("vulkan parity GPU decode 1 failed: " + gpu_d1.error().message);
            auto gpu_d2 = gpu_s.value()->decode(11);
            if (!gpu_d2)
                throw std::runtime_error("vulkan parity GPU decode 2 failed: " + gpu_d2.error().message);

            for (size_t k = 0; k < 64; ++k)
            {
                check(std::isfinite(gpu_pre.value().logits[k]));
                check_near(gpu_pre.value().logits[k], cpu_pre.value().logits[k], 5e-2f);
                check(std::isfinite(gpu_d1.value().logits[k]));
                check_near(gpu_d1.value().logits[k], cpu_d1.value().logits[k], 5e-2f);
                check(std::isfinite(gpu_d2.value().logits[k]));
                check_near(gpu_d2.value().logits[k], cpu_d2.value().logits[k], 5e-2f);
            }
            const SessionStatistics stats = gpu_s.value()->statistics();
            check(stats.vulkan_compute_submissions > 0 || stats.vulkan_linear_dispatches > 0 || stats.vulkan_recurrent_submissions > 0);
            check(stats.expert_gpu_execution_failures == 0);
        };

        check_vulkan_parity("ncnn_moe_nemotronh_vk_f32");
    }
#endif
}

void test_nemotronh_tokenizer_and_vision_tokens()
{
    ScopedTestDirectory tok_dir("ncnn_moe_nemotronh_tok_");
    build_synthetic_nemotronh_tokenizer(tok_dir.path());

    Tokenizer tok;
    check(tok.load(tok_dir.path().string(), 400));
    const std::string text = "hi <|img_start|><|vis_0|><|vis_42|><|vis_89|><|vis_row|><|img_end|> world";
    const std::vector<int32_t> ids = tok.encode(text);
    check(!ids.empty());
    check(std::find(ids.begin(), ids.end(), 262) != ids.end()); // ignore_merges / "hi"
    check(std::find(ids.begin(), ids.end(), 300) != ids.end()); // <|img_start|>
    check(std::find(ids.begin(), ids.end(), 303) != ids.end()); // <|vis_0|>
    check(std::find(ids.begin(), ids.end(), 345) != ids.end()); // <|vis_42|>
    check(std::find(ids.begin(), ids.end(), 392) != ids.end()); // <|vis_89|>
    check(std::find(ids.begin(), ids.end(), 302) != ids.end()); // <|vis_row|>
    check(std::find(ids.begin(), ids.end(), 301) != ids.end()); // <|img_end|>

    std::string pending;
    std::string decoded;
    for (int32_t id : ids)
        decoded += tok.decode(id, pending, false);
    decoded += tok.decode(-1, pending, true);
    check(decoded == text);

    // Out-of-range vision token must not map to a single virtual ID.
    const std::vector<int32_t> oob = tok.encode("<|vis_90|>");
    check(oob.size() > 1);

    const std::vector<int32_t> chat_nothink = tok.encode_chat("[{\"role\":\"user\",\"content\":\"hi\"}]", false);
    pending.clear();
    std::string rendered_nothink;
    for (int32_t id : chat_nothink)
        rendered_nothink += tok.decode(id, pending, false);
    rendered_nothink += tok.decode(-1, pending, true);
    check(rendered_nothink == "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>");

    const std::vector<int32_t> chat_think = tok.encode_chat("[{\"role\":\"system\",\"content\":\"sys\"},{\"role\":\"user\",\"content\":\"hi\"}]", true);
    pending.clear();
    std::string rendered_think;
    for (int32_t id : chat_think)
        rendered_think += tok.decode(id, pending, false);
    rendered_think += tok.decode(-1, pending, true);
    check(rendered_think == "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n");
}

} // namespace moe
} // namespace ncnn
