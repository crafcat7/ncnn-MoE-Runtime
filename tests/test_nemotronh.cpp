#include "test_runtime_decls.h"
#include "test_runtime_support.h"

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

static void nemotronh_text(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream out(path, std::ios::binary);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    check(static_cast<bool>(out));
}

static std::vector<uint8_t> nemotronh_float_bytes(const std::vector<float>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

static void nemotronh_safetensors(const std::filesystem::path& path,
                                  const std::vector<NemotronHSafetensorSpec>& specs)
{
    std::string header = "{";
    uint64_t offset = 0;
    for (size_t index = 0; index < specs.size(); ++index)
    {
        const NemotronHSafetensorSpec& spec = specs[index];
        header += (index == 0 ? "" : ",");
        header += "\"" + spec.name + "\":{\"dtype\":\"" + spec.dtype + "\",\"shape\":[";
        for (size_t dimension = 0; dimension < spec.shape.size(); ++dimension)
            header += (dimension == 0 ? std::string() : ",") + std::to_string(spec.shape[dimension]);
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + spec.data.size()) + "]}";
        offset += spec.data.size();
    }
    header += "}";
    header.append((8 - header.size() % 8) % 8, ' ');
    std::ofstream out(path, std::ios::binary);
    const uint64_t header_size = header.size();
    out.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const NemotronHSafetensorSpec& spec : specs)
        out.write(reinterpret_cast<const char*>(spec.data.data()), static_cast<std::streamsize>(spec.data.size()));
    check(static_cast<bool>(out));
}

static std::vector<float> nemotronh_weights(size_t count, float scale, float offset = 0.0f)
{
    std::vector<float> values(count);
    for (size_t index = 0; index < count; ++index)
        values[index] = offset + scale * static_cast<float>(static_cast<int>(index % 19) - 9);
    return values;
}

// Independent FP32 reference for one Mamba2 CPU token; it mirrors the checkpoint
// layout instead of the runtime kernels.
struct NemotronHMamba2Reference
{
    uint32_t hidden = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    uint32_t groups = 0;
    uint32_t state_size = 0;
    uint32_t kernel = 0;
    float epsilon = 1e-5f;
    float dt_min = 0.0f, dt_max = std::numeric_limits<float>::infinity();
    std::vector<float> pre_norm, in_proj, conv_w, conv_b, a_log, d, dt_bias, norm_w, out_proj, conv_state, state;
    std::vector<float> step(const float* input)
    {
        const uint32_t d_inner = heads * head_dim;
        const uint32_t bc_dim = groups * state_size;
        const uint32_t conv_dim = d_inner + 2 * bc_dim;
        const uint32_t in_proj_rows = d_inner + conv_dim + heads;
        const auto silu = [](float value) { return value / (1.0f + std::exp(-value)); };
        const auto softplus = [](float value) { return value > 20.0f ? value : std::log1p(std::exp(value)); };
        float square_sum = 0.0f;
        for (uint32_t column = 0; column < hidden; ++column)
            square_sum += input[column] * input[column];
        const float inverse_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(hidden) + epsilon);
        std::vector<float> normalized(hidden);
        for (uint32_t column = 0; column < hidden; ++column)
            normalized[column] = input[column] * inverse_rms * pre_norm[column];
        std::vector<float> projected(in_proj_rows, 0.0f);
        for (uint32_t row = 0; row < in_proj_rows; ++row)
            for (uint32_t column = 0; column < hidden; ++column)
                projected[row] += in_proj[row * hidden + column] * normalized[column];
        const float* z = projected.data();
        const float* raw = z + d_inner;
        const float* dt_raw = raw + conv_dim;
        std::vector<float> activated(conv_dim, 0.0f);
        for (uint32_t channel = 0; channel < conv_dim; ++channel)
        {
            for (uint32_t tap = 0; tap + 1 < kernel; ++tap)
                conv_state[channel * kernel + tap] = conv_state[channel * kernel + tap + 1];
            conv_state[channel * kernel + kernel - 1] = raw[channel];
            float value = conv_b[channel];
            for (uint32_t tap = 0; tap < kernel; ++tap)
                value += conv_state[channel * kernel + tap] * conv_w[channel * kernel + tap];
            activated[channel] = silu(value);
        }
        std::vector<float> y(d_inner, 0.0f);
        const uint32_t heads_per_group = heads / groups;
        for (uint32_t head = 0; head < heads; ++head)
        {
            const uint32_t group = head / heads_per_group;
            const float dt = std::clamp(softplus(dt_raw[head] + dt_bias[head]), dt_min, dt_max);
            const float decay = std::exp(dt * -std::exp(a_log[head]));
            for (uint32_t p = 0; p < head_dim; ++p)
            {
                const float x = activated[head * head_dim + p];
                float acc = 0.0f;
                for (uint32_t n = 0; n < state_size; ++n)
                {
                    const size_t index = (static_cast<size_t>(head) * head_dim + p) * state_size + n;
                    state[index] = decay * state[index] + dt * x * activated[d_inner + group * state_size + n];
                    acc += state[index] * activated[d_inner + bc_dim + group * state_size + n];
                }
                y[head * head_dim + p] = acc + d[head] * x;
            }
        }
        for (uint32_t index = 0; index < d_inner; ++index)
            y[index] *= silu(z[index]);
        const uint32_t group_size = d_inner / groups;
        for (uint32_t group = 0; group < groups; ++group)
        {
            float group_square_sum = 0.0f;
            for (uint32_t index = 0; index < group_size; ++index)
                group_square_sum += y[group * group_size + index] * y[group * group_size + index];
            const float group_inverse_rms = 1.0f / std::sqrt(group_square_sum / static_cast<float>(group_size) + epsilon);
            for (uint32_t index = 0; index < group_size; ++index)
                y[group * group_size + index] *= group_inverse_rms * norm_w[group * group_size + index];
        }
        std::vector<float> output(hidden, 0.0f);
        for (uint32_t row = 0; row < hidden; ++row)
        {
            float acc = input[row];
            for (uint32_t column = 0; column < d_inner; ++column)
                acc += out_proj[row * d_inner + column] * y[column];
            output[row] = acc;
        }
        return output;
    }
};

// One synthetic hybrid checkpoint with pattern "M*E-" that exercises every
// NemotronH adapter branch.
static void build_synthetic_nemotronh_checkpoint(const std::filesystem::path& dir, bool bfloat16)
{
    const uint32_t vocab = 64;
    const uint32_t hidden = 32;
    const uint32_t attn_head_dim = 8;
    const uint32_t mamba_head_dim = 8;
    const uint32_t ssm_state = 4;
    const uint32_t conv_kernel = 3;
    const uint32_t groups = 2;
    const uint32_t mamba_heads = 4;
    const uint32_t d_inner = mamba_heads * mamba_head_dim;
    const uint32_t conv_dim = d_inner + 2 * groups * ssm_state;
    const uint32_t in_proj_rows = d_inner + conv_dim + mamba_heads;
    const uint32_t moe_inter = 32;
    const uint32_t shared_inter = 64;
    const uint32_t dense_inter = 64;
    std::string config = "{\"model_type\":\"nemotron_h\"";
    config += ",\"vocab_size\":" + std::to_string(vocab);
    config += ",\"hidden_size\":" + std::to_string(hidden);
    config += ",\"num_hidden_layers\":4,\"hybrid_override_pattern\":\"M*E-\",\"layer_norm_epsilon\":1e-5";
    config += std::string(",\"dtype\":\"") + (bfloat16 ? "bfloat16" : "float32") + "\"";
    config += ",\"num_attention_heads\":4,\"num_key_value_heads\":2";
    config += ",\"mamba_num_heads\":4,\"mamba_head_dim\":" + std::to_string(mamba_head_dim);
    config += ",\"n_groups\":2,\"ssm_state_size\":" + std::to_string(ssm_state);
    config += ",\"conv_kernel\":" + std::to_string(conv_kernel);
    config += ",\"time_step_limit\":[0.0,{\"__float__\":\"Infinity\"}]";
    config += ",\"n_routed_experts\":4,\"num_experts_per_tok\":2,\"moe_intermediate_size\":" + std::to_string(moe_inter);
    config += ",\"n_shared_experts\":1,\"moe_shared_expert_intermediate_size\":" + std::to_string(shared_inter);
    config += ",\"norm_topk_prob\":true,\"intermediate_size\":" + std::to_string(dense_inter) + "}";
    nemotronh_text(dir / "config.json", config);
    std::vector<NemotronHSafetensorSpec> specs;
    const auto add = [&](const std::string& name, std::vector<uint32_t> shape, std::vector<float> values) {
        specs.push_back({name, "F32", std::move(shape), nemotronh_float_bytes(values)});
    };
    add("backbone.embeddings.weight", {vocab, hidden}, nemotronh_weights(vocab * hidden, 0.02f));
    add("backbone.norm_f.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add("lm_head.weight", {vocab, hidden}, nemotronh_weights(vocab * hidden, 0.015f));
    add("backbone.layers.0.norm.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add("backbone.layers.0.mixer.in_proj.weight", {in_proj_rows, hidden}, nemotronh_weights(in_proj_rows * hidden, 0.01f));
    add("backbone.layers.0.mixer.conv1d.weight", {conv_dim, 1, conv_kernel}, nemotronh_weights(conv_dim * conv_kernel, 0.03f, 0.05f));
    add("backbone.layers.0.mixer.conv1d.bias", {conv_dim}, nemotronh_weights(conv_dim, 0.01f));
    add("backbone.layers.0.mixer.A_log", {mamba_heads}, {-0.5f, -0.3f, -0.7f, -0.4f});
    add("backbone.layers.0.mixer.D", {mamba_heads}, {0.5f, 0.4f, 0.6f, 0.3f});
    add("backbone.layers.0.mixer.dt_bias", {mamba_heads}, {-1.0f, -0.8f, -1.2f, -0.9f});
    add("backbone.layers.0.mixer.norm.weight", {d_inner}, std::vector<float>(d_inner, 1.0f));
    add("backbone.layers.0.mixer.out_proj.weight", {hidden, d_inner}, nemotronh_weights(hidden * d_inner, 0.01f));

    add("backbone.layers.1.norm.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add("backbone.layers.1.mixer.q_proj.weight", {hidden, hidden}, nemotronh_weights(hidden * hidden, 0.01f));
    add("backbone.layers.1.mixer.k_proj.weight", {2 * attn_head_dim, hidden}, nemotronh_weights(2 * attn_head_dim * hidden, 0.01f));
    add("backbone.layers.1.mixer.v_proj.weight", {2 * attn_head_dim, hidden}, nemotronh_weights(2 * attn_head_dim * hidden, 0.01f));
    add("backbone.layers.1.mixer.o_proj.weight", {hidden, hidden}, nemotronh_weights(hidden * hidden, 0.01f));

    add("backbone.layers.2.norm.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add("backbone.layers.2.mixer.gate.weight", {4, hidden}, nemotronh_weights(4 * hidden, 0.02f));
    add("backbone.layers.2.mixer.gate.e_score_correction_bias", {4}, {0.1f, -0.05f, 0.2f, 0.0f});
    add("backbone.layers.2.mixer.shared_experts.up_proj.weight", {shared_inter, hidden}, nemotronh_weights(shared_inter * hidden, 0.01f));
    add("backbone.layers.2.mixer.shared_experts.down_proj.weight", {hidden, shared_inter}, nemotronh_weights(hidden * shared_inter, 0.01f));
    for (uint32_t expert = 0; expert < 4; ++expert)
    {
        const std::string prefix = "backbone.layers.2.mixer.experts." + std::to_string(expert) + ".";
        add(prefix + "up_proj.weight", {moe_inter, hidden},
            nemotronh_weights(moe_inter * hidden, 0.01f, 0.002f * static_cast<float>(expert)));
        add(prefix + "down_proj.weight", {hidden, moe_inter},
            nemotronh_weights(hidden * moe_inter, 0.01f, -0.001f * static_cast<float>(expert)));
    }

    add("backbone.layers.3.norm.weight", {hidden}, std::vector<float>(hidden, 1.0f));
    add("backbone.layers.3.mixer.up_proj.weight", {dense_inter, hidden}, nemotronh_weights(dense_inter * hidden, 0.01f));
    add("backbone.layers.3.mixer.down_proj.weight", {hidden, dense_inter}, nemotronh_weights(hidden * dense_inter, 0.01f));
    nemotronh_safetensors(dir / "model.safetensors", specs);
}

static std::string nemotronh_byte_symbol(uint32_t byte)
{
    const auto printable = [](uint32_t value) {
        return (value >= 33 && value <= 126) || (value >= 161 && value <= 172) || (value >= 174 && value <= 255);
    };
    uint32_t codepoint = byte;
    if (!printable(byte))
    {
        uint32_t skipped = 0;
        for (uint32_t value = 0; value < byte; ++value)
            skipped += printable(value) ? 0u : 1u;
        codepoint = 256 + skipped;
    }
    // Byte symbols are code points, not raw bytes: only ASCII stays one byte.
    if (codepoint < 0x80)
        return std::string(1, static_cast<char>(codepoint));
    std::string encoded;
    encoded.push_back(static_cast<char>(0xc0u | (codepoint >> 6)));
    encoded.push_back(static_cast<char>(0x80u | (codepoint & 0x3fu)));
    return encoded;
}

static void build_synthetic_nemotronh_tokenizer(const std::filesystem::path& dir)
{
    nemotronh_text(dir / "config.json", R"({"model_type":"nemotron_h","vocab_size":400})");
    nemotronh_text(dir / "tokenizer_config.json",
                   R"({"tokenizer_class":"TokenizersBackend","clean_up_tokenization_spaces":false,"add_prefix_space":false,"bos_token":"<s>","eos_token":"<|im_end|>"})");

    // Six added tokens (0..5), the 256 byte-level tokens (6..261), and two merged tokens (262..263).
    const char* const special[] = {"<unk>", "<s>", "<|im_start|>", "<|im_end|>", "<think >", "</think >"};
    const bool special_flag[] = {true, true, true, true, false, false};
    std::string added, vocab;
    for (uint32_t id = 0; id < 6; ++id)
    {
        const std::string content(special[id]);
        added += std::string(id == 0 ? "" : ",") + "{\"id\":" + std::to_string(id) + ",\"content\":" + json_escape(content)
                 + ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":"
                 + (special_flag[id] ? "true" : "false") + "}";
        vocab += json_escape(content) + ":" + std::to_string(id) + ",";
    }
    for (uint32_t byte = 0; byte < 256; ++byte)
        vocab += json_escape(nemotronh_byte_symbol(byte)) + ":" + std::to_string(6 + byte) + ",";
    vocab += json_escape("hi") + ":262," + json_escape(nemotronh_byte_symbol(' ') + "hi") + ":263";
    const std::string merges = "[\"h\",\"i\"],[" + json_escape(nemotronh_byte_symbol(' ')) + ",\"hi\"]";

    std::string tokenizer = R"JSON({"version":"1.0","truncation":null,"padding":null,"added_tokens":[__ADDED__],"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},"post_processor":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{__VOCAB__},"merges":[__MERGES__]}})JSON";
    tokenizer.replace(tokenizer.find("__ADDED__"), 9, added);
    tokenizer.replace(tokenizer.find("__VOCAB__"), 9, vocab);
    tokenizer.replace(tokenizer.find("__MERGES__"), 10, merges);
    nemotronh_text(dir / "tokenizer.json", tokenizer);

    nemotronh_text(dir / "unitron_extension_manifest.json",
                   R"({"embedding_rows":400,"framing":{"<|img_start|>":300,"<|img_end|>":301,"<|vis_row|>":302},"vision":{"prefix":"<|vis_","suffix":"|>","start_id":303,"count":90}})");
}

void test_mamba2_prefill_decode_and_reference()
{
    NemotronHMamba2Reference ref;
    ref.hidden = 8;
    ref.heads = 4;
    ref.head_dim = 2;
    ref.groups = 2;
    ref.state_size = 4;
    ref.kernel = 4;
    ref.epsilon = 1e-5f;
    ref.dt_min = 0.001f;
    ref.dt_max = 0.1f;
    const uint32_t d_inner = ref.heads * ref.head_dim;
    const uint32_t conv_dim = d_inner + 2 * ref.groups * ref.state_size;
    const uint32_t in_proj_rows = d_inner + conv_dim + ref.heads;

    ref.pre_norm = {1.0f, 1.1f, 0.9f, 1.05f, 0.95f, 1.0f, 1.2f, 0.85f};
    ref.in_proj = nemotronh_weights(in_proj_rows * ref.hidden, 0.02f);
    ref.conv_w = nemotronh_weights(conv_dim * ref.kernel, 0.03f, 0.04f);
    ref.conv_b = nemotronh_weights(conv_dim, 0.01f);
    ref.a_log = {-0.6f, -0.4f, -0.8f, -0.3f};
    ref.d = {0.5f, -0.2f, 0.7f, 0.1f};
    ref.dt_bias = {-0.9f, -1.1f, -0.7f, -1.3f};
    ref.norm_w = nemotronh_weights(d_inner, 0.05f, 1.0f);
    ref.out_proj = nemotronh_weights(ref.hidden * d_inner, 0.02f);
    ref.conv_state.assign(static_cast<size_t>(conv_dim) * ref.kernel, 0.0f);
    ref.state.assign(static_cast<size_t>(ref.heads) * ref.head_dim * ref.state_size, 0.0f);
    WeightStore weights;
    CompiledOperatorTable operators;
    AttentionBlockPlan plan;
    plan.kind = AttentionKind::Mamba2;
    plan.head_count = ref.heads;
    plan.kv_head_count = ref.groups;
    plan.head_dimension = ref.state_size;
    plan.value_head_dimension = ref.head_dim;
    plan.convolution_kernel_size = ref.kernel;
    plan.norm_epsilon = ref.epsilon;
    plan.mamba_dt_min = ref.dt_min;
    plan.mamba_dt_max = ref.dt_max;
    const auto add = [&](const std::string& name, std::vector<uint32_t> shape, std::vector<float> values) {
        return add_float_tensor(weights, name, std::move(shape), std::move(values));
    };
    plan.pre_attention_norm_weight = add("pre_norm", {ref.hidden}, ref.pre_norm);
    plan.mamba_in_proj_weight = add("in_proj", {in_proj_rows, ref.hidden}, ref.in_proj);
    plan.mamba_conv_weight = add("conv_w", {conv_dim, ref.kernel}, ref.conv_w);
    plan.mamba_conv_bias = add("conv_b", {conv_dim}, ref.conv_b);
    plan.mamba_a_log = add("a_log", {ref.heads}, ref.a_log);
    plan.mamba_d = add("d", {ref.heads}, ref.d);
    plan.mamba_dt_bias = add("dt_bias", {ref.heads}, ref.dt_bias);
    plan.mamba_norm_weight = add("norm_w", {d_inner}, ref.norm_w);
    plan.output_weight = add("out_proj", {ref.hidden, d_inner}, ref.out_proj);
    const size_t prompt_length = 5;
    ActivationBuffer prompt(prompt_length, ref.hidden);
    for (size_t token = 0; token < prompt_length; ++token)
        for (uint32_t column = 0; column < ref.hidden; ++column)
            prompt.row(token)[column] = 0.1f * static_cast<float>(token + 1) + 0.05f * static_cast<float>(column) - 0.2f;
    // Batched prefill and per-token decode must both match the FP32 reference.
    LayerCache prefill_cache, decode_cache;
    Mamba2Scratch scratch;
    ActivationBuffer prefill_out;
    check(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, prefill_cache, scratch, prompt, prefill_out, g_test_optimization_flags)));
    for (size_t token = 0; token < prompt_length; ++token)
    {
        const std::vector<float> reference = ref.step(prompt.row(token));
        ActivationBuffer single(1, ref.hidden);
        std::memcpy(single.row(0), prompt.row(token), ref.hidden * sizeof(float));
        ActivationBuffer single_out;
        check(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, decode_cache, scratch, single, single_out, g_test_optimization_flags)));
        for (uint32_t column = 0; column < ref.hidden; ++column)
        {
            check_near(prefill_out.row(token)[column], reference[column], 1e-5f);
            check_near(single_out.row(0)[column], reference[column], 1e-5f);
        }
    }
    // A rolled-back transaction must restore convolution and SSM state, so the
    // continuation matches an untouched decode cache.
    std::vector<LayerCache> caches{prefill_cache};
    check(static_cast<bool>(begin_state_cache_transaction(caches, 2)));
    for (int32_t step = 0; step < 2; ++step)
    {
        ActivationBuffer speculative(1, ref.hidden);
        for (uint32_t column = 0; column < ref.hidden; ++column)
            speculative.row(0)[column] = 0.5f + 0.1f * static_cast<float>(step);
        ActivationBuffer speculative_out;
        check(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, caches[0], scratch, speculative, speculative_out, g_test_optimization_flags)));
    }
    check(static_cast<bool>(finish_state_cache_transaction(caches, 0)));
    ActivationBuffer continuation(1, ref.hidden);
    for (uint32_t column = 0; column < ref.hidden; ++column)
        continuation.row(0)[column] = -0.3f + 0.04f * static_cast<float>(column);
    ActivationBuffer rolled_out, clean_out;
    check(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, caches[0], scratch, continuation, rolled_out, g_test_optimization_flags)));
    check(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, decode_cache, scratch, continuation, clean_out, g_test_optimization_flags)));
    for (uint32_t column = 0; column < ref.hidden; ++column)
        check_near(rolled_out.row(0)[column], clean_out.row(0)[column], 1e-6f);
}

void test_nemotronh_hybrid_compile_and_execute()
{
    Runtime runtime;
    const std::vector<int32_t> prompt = {1, 5, 12, 7};
    ScopedTestDirectory checkpoint_dir("ncnn_moe_nemotronh_");
    build_synthetic_nemotronh_checkpoint(checkpoint_dir.path(), false);
    Option cpu_option;
    cpu_option.hybrid_mode = HybridMode::CpuOnly;
    auto model = runtime.load_model(checkpoint_dir.path(), cpu_option);
    if (!model)
        throw std::runtime_error("nemotron_h load failed: " + model.error().message);
    const MoeModelDescriptor& descriptor = model.value()->descriptor();
    check(descriptor.model_type == "nemotron_h");
    check(descriptor.layers[0].attention.kind == AttentionKind::Mamba2);
    auto session = runtime.create_session(model.value());
    check(static_cast<bool>(session));
    auto prefill = session.value()->prefill(prompt);
    if (!prefill)
        throw std::runtime_error("nemotron_h prefill failed: " + prefill.error().message);
    check(prefill.value().logits.size() == descriptor.vocabulary_size);
    for (float value : prefill.value().logits)
        check(std::isfinite(value));
    check(static_cast<bool>(session.value()->decode(9)));
    // Token-by-token decode must reproduce the batched prefill logits.
    auto stepped_session = runtime.create_session(model.value());
    check(static_cast<bool>(stepped_session));
    std::vector<float> stepped_logits;
    for (int32_t token : prompt)
    {
        auto step = stepped_session.value()->decode(token);
        check(static_cast<bool>(step));
        stepped_logits = step.value().logits;
    }
    for (size_t index = 0; index < stepped_logits.size(); ++index)
        check_near(stepped_logits[index], prefill.value().logits[index], 1e-4f);
    // FP32 shards loaded through the BF16 conversion flag must stay close.
    ScopedTestDirectory bf16_dir("ncnn_moe_nemotronh_bf16_");
    build_synthetic_nemotronh_checkpoint(bf16_dir.path(), true);
    auto bf16_model = runtime.load_model(bf16_dir.path(), cpu_option);
    if (!bf16_model)
        throw std::runtime_error("nemotron_h bf16 load failed: " + bf16_model.error().message);
    check(bf16_model.value()->descriptor().activation_dtype == DType::BFloat16);
    auto bf16_session = runtime.create_session(bf16_model.value());
    check(static_cast<bool>(bf16_session));
    auto bf16_prefill = bf16_session.value()->prefill(prompt);
    if (!bf16_prefill)
        throw std::runtime_error("nemotron_h bf16 prefill failed: " + bf16_prefill.error().message);
    for (size_t index = 0; index < prefill.value().logits.size(); ++index)
    {
        check(std::isfinite(bf16_prefill.value().logits[index]));
        check_near(bf16_prefill.value().logits[index], prefill.value().logits[index], 5e-2f);
    }
}

void test_nemotronh_tokenizer_and_vision_tokens()
{
    ScopedTestDirectory tokenizer_dir("ncnn_moe_nemotronh_tok_");
    build_synthetic_nemotronh_tokenizer(tokenizer_dir.path());
    Tokenizer tokenizer;
    check(tokenizer.load(tokenizer_dir.path().string(), 400));
    const std::string text = "hi <|img_start|><|vis_0|><|vis_42|><|vis_89|><|vis_row|><|img_end|> world";
    const std::vector<int32_t> ids = tokenizer.encode(text);
    for (int32_t id : {300, 303, 345, 392, 302, 301})
        check(std::find(ids.begin(), ids.end(), id) != ids.end());
    check(tokenizer.encode("<|vis_90|>").size() > 1);

    std::string pending, decoded;
    for (int32_t id : ids)
        decoded += tokenizer.decode(id, pending, false);
    decoded += tokenizer.decode(-1, pending, true);
    check(decoded == text);
}

void test_nemotronh_vulkan_experts_and_deferred_bf16()
{
    Runtime runtime;
    const std::vector<int32_t> prompt = {1, 5, 12, 7};
    ScopedTestDirectory bf16_dir("ncnn_moe_nemotronh_vk_bf16_");
    build_synthetic_nemotronh_checkpoint(bf16_dir.path(), true);
    ScopedTestDirectory fp32_dir("ncnn_moe_nemotronh_vk_fp32_");
    build_synthetic_nemotronh_checkpoint(fp32_dir.path(), false);

    auto run = [&](const std::filesystem::path& dir, const Option& opt, const char* tag) {
        auto model = runtime.load_model(dir, opt);
        if (!model)
            throw std::runtime_error(std::string(tag) + " load failed: " + model.error().message);
        auto session = runtime.create_session(model.value());
        check(static_cast<bool>(session));
        auto prefill = session.value()->prefill(prompt);
        auto decode = session.value()->decode(9);
        check(static_cast<bool>(prefill) && static_cast<bool>(decode));
        return std::tuple{model.value(), session.value()->statistics(),
                          std::move(prefill).value().logits, std::move(decode).value().logits};
    };

    auto check_logits = [](const std::vector<float>& got, const std::vector<float>& ref, float tol) {
        check(got.size() == ref.size());
        for (size_t i = 0; i < ref.size(); ++i)
            check_near(got[i], ref[i], tol);
    };

    Option opt;
    opt.hybrid_mode = HybridMode::CpuOnly;
    opt.expert_memory_mode = ExpertMemoryMode::Eager;
    auto [cpu_m, cpu_s, cpu_p, cpu_d] = run(bf16_dir.path(), opt, "cpu bf16 eager");

    // Deferred F32-to-BF16 on-demand loading on CPU must match eager BF16.
    opt.expert_memory_mode = ExpertMemoryMode::OnDemand;
    auto [ond_m, ond_s, ond_p, ond_d] = run(bf16_dir.path(), opt, "cpu bf16 ondemand");
    check(model_compiled(*ond_m).memory_plan.selected_mode == ExpertMemoryMode::OnDemand);
    check(model_compiled(*ond_m).expert_cache != nullptr);
    check_logits(ond_p, cpu_p, 1e-5f);
    check_logits(ond_d, cpu_d, 1e-5f);

    if (!has_flag(runtime.info().flags, RuntimeVulkan))
        return;

    auto verify_vk = [&](const std::filesystem::path& dir, ExpertMemoryMode mem_mode, uint64_t gpu_cache,
                         const std::vector<float>& ref_p, const std::vector<float>& ref_d, float tol, const char* tag) {
        Option vk;
        vk.hybrid_mode = HybridMode::HybridExperts;
        vk.expert_memory_mode = mem_mode;
        vk.expert_gpu_cache_size = gpu_cache;
        auto [m, st, p, d] = run(dir, vk, tag);
        const CompiledModel& compiled = model_compiled(*m);
        check(compiled.memory_plan.selected_mode == mem_mode);
        check(compiled.expert_backend != nullptr && compiled.opt.expert_gpu_cache_size > 0);
        check(st.expert_gpu_routes > 0 && st.expert_cpu_routes == 0 && st.expert_cpu_fallbacks == 0);
        check_logits(p, ref_p, tol);
        check_logits(d, ref_d, tol);
    };

    verify_vk(bf16_dir.path(), ExpertMemoryMode::Eager, 8 * 1024 * 1024, cpu_p, cpu_d, 5e-2f, "vk bf16 eager");
    verify_vk(bf16_dir.path(), ExpertMemoryMode::OnDemand, 0, cpu_p, cpu_d, 5e-2f, "vk bf16 ondemand");

    // FP32 Eager exercises QnkExpert_vulkan with Relu2 + UpDown.
    opt.expert_memory_mode = ExpertMemoryMode::Eager;
    auto [fp32_m, fp32_s, fp32_p, fp32_d] = run(fp32_dir.path(), opt, "cpu fp32 eager");
    verify_vk(fp32_dir.path(), ExpertMemoryMode::Eager, 0, fp32_p, fp32_d, 1e-3f, "vk fp32 eager");
}

} // namespace moe
} // namespace ncnn
