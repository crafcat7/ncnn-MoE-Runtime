#include "testutil.h"

#include "backends/vulkan/net/residual_layer.h"
#include "engine/executor.h"
#include "engine/session_private.h"
#include "engine/sessionstate.h"
#include "graph/compiledmodel.h"
#include "graph/compiler.h"
#include "graph/memoryplan.h"
#include "graph/router.h"
#include "kernels/activationbuffer.h"
#include "kernels/bfloat16.h"
#include "kernels/hyperconnection.h"
#include "kernels/mamba2.h"
#include "kernels/statecache.h"
#include "models/modeladapter.h"
#include "models/modeladapter_deepseekv4.h"
#include "models/modeladapter_qwen3_5.h"
#include "models/modeladapter_qwen4exp.h"
#include "models/tokenizer.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/session.h"
#include "storage/expertcache.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace ncnn {
namespace moe {

struct ModelTempDir
{
    std::string dir;

    bool init(const char* prefix)
    {
        dir = test_make_temp_dir(prefix);
        return !dir.empty();
    }

    void cleanup()
    {
        if (!dir.empty())
        {
            test_remove_temp_dir(dir);
            dir.clear();
        }
    }
};

struct RawSafetensorEntry
{
    std::string name;
    std::string dtype;
    std::vector<uint32_t> shape;
    std::vector<float> f32;
};

struct Mamba2Reference
{
    uint32_t hidden = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    uint32_t groups = 0;
    uint32_t state_size = 0;
    uint32_t kernel = 0;
    float epsilon = 1e-5f;
    float dt_min = 0.0f;
    float dt_max = 0.0f;
    std::vector<float> pre_norm;
    std::vector<float> in_proj;
    std::vector<float> conv_w;
    std::vector<float> conv_b;
    std::vector<float> a_log;
    std::vector<float> d;
    std::vector<float> dt_bias;
    std::vector<float> norm_w;
    std::vector<float> out_proj;
    std::vector<float> conv_state;
    std::vector<float> state;

    static float silu(float v)
    {
        return v / (1.0f + expf(-v));
    }

    static float softplus(float v)
    {
        return v > 20.0f ? v : log1pf(expf(v));
    }

    std::vector<float> step(const float* input)
    {
        const uint32_t d_inner = heads * head_dim;
        const uint32_t bc_dim = groups * state_size;
        const uint32_t conv_dim = d_inner + 2 * bc_dim;
        const uint32_t in_proj_rows = d_inner + conv_dim + heads;

        float square_sum = 0.0f;
        for (uint32_t c = 0; c < hidden; ++c)
            square_sum += input[c] * input[c];
        const float inv_rms = 1.0f / sqrtf(square_sum / static_cast<float>(hidden) + epsilon);

        std::vector<float> normalized(hidden);
        for (uint32_t c = 0; c < hidden; ++c)
            normalized[c] = input[c] * inv_rms * pre_norm[c];

        std::vector<float> projected(in_proj_rows, 0.0f);
        for (uint32_t r = 0; r < in_proj_rows; ++r)
            for (uint32_t c = 0; c < hidden; ++c)
                projected[r] += in_proj[r * hidden + c] * normalized[c];

        const float* z = projected.data();
        const float* raw = z + d_inner;
        const float* dt_raw = raw + conv_dim;

        std::vector<float> activated(conv_dim, 0.0f);
        for (uint32_t ch = 0; ch < conv_dim; ++ch)
        {
            for (uint32_t tap = 0; tap + 1 < kernel; ++tap)
                conv_state[ch * kernel + tap] = conv_state[ch * kernel + tap + 1];
            conv_state[ch * kernel + kernel - 1] = raw[ch];
            float v = conv_b[ch];
            for (uint32_t tap = 0; tap < kernel; ++tap)
                v += conv_state[ch * kernel + tap] * conv_w[ch * kernel + tap];
            activated[ch] = silu(v);
        }

        std::vector<float> y(d_inner, 0.0f);
        const uint32_t heads_per_group = heads / groups;
        for (uint32_t h = 0; h < heads; ++h)
        {
            const uint32_t g = h / heads_per_group;
            const float dt = clamp_f32(softplus(dt_raw[h] + dt_bias[h]), dt_min, dt_max);
            const float decay = expf(dt * -expf(a_log[h]));
            for (uint32_t p = 0; p < head_dim; ++p)
            {
                const float x = activated[h * head_dim + p];
                float acc = 0.0f;
                for (uint32_t n = 0; n < state_size; ++n)
                {
                    const size_t idx = (static_cast<size_t>(h) * head_dim + p) * state_size + n;
                    state[idx] = decay * state[idx] + dt * x * activated[d_inner + g * state_size + n];
                    acc += state[idx] * activated[d_inner + bc_dim + g * state_size + n];
                }
                y[h * head_dim + p] = acc + d[h] * x;
            }
        }

        for (uint32_t i = 0; i < d_inner; ++i)
            y[i] *= silu(z[i]);

        const uint32_t group_size = d_inner / groups;
        for (uint32_t g = 0; g < groups; ++g)
        {
            float sq = 0.0f;
            for (uint32_t i = 0; i < group_size; ++i)
                sq += y[g * group_size + i] * y[g * group_size + i];
            const float g_inv = 1.0f / sqrtf(sq / static_cast<float>(group_size) + epsilon);
            for (uint32_t i = 0; i < group_size; ++i)
                y[g * group_size + i] *= g_inv * norm_w[g * group_size + i];
        }

        std::vector<float> output(hidden, 0.0f);
        for (uint32_t r = 0; r < hidden; ++r)
        {
            float acc = input[r];
            for (uint32_t c = 0; c < d_inner; ++c)
                acc += out_proj[r * d_inner + c] * y[c];
            output[r] = acc;
        }
        return output;
    }
};

static std::vector<float> pattern_weights(size_t count, float scale, float offset = 0.0f)
{
    std::vector<float> values(count);
    for (size_t index = 0; index < count; ++index)
        values[index] = offset + scale * static_cast<float>(static_cast<int>(index % 19) - 9);
    return values;
}

static bool write_text_file(const std::string& path, const std::string& text)
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f)
        return false;
    const bool ok = text.empty() || fwrite(text.data(), 1, text.size(), f) == text.size();
    fclose(f);
    return ok;
}

static bool write_safetensors_f32(const std::string& path, const std::vector<RawSafetensorEntry>& entries)
{
    std::string header = "{";
    uint64_t offset = 0;
    char buf[64];
    for (size_t i = 0; i < entries.size(); ++i)
    {
        const RawSafetensorEntry& e = entries[i];
        const uint64_t bytes = static_cast<uint64_t>(e.f32.size()) * sizeof(float);
        if (i != 0)
            header += ',';
        header += '"';
        header += e.name;
        header += "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d)
        {
            if (d != 0)
                header += ',';
            snprintf(buf, sizeof(buf), "%u", e.shape[d]);
            header += buf;
        }
        snprintf(buf, sizeof(buf), "],\"data_offsets\":[%llu,%llu]}",
                 static_cast<unsigned long long>(offset),
                 static_cast<unsigned long long>(offset + bytes));
        header += buf;
        offset += bytes;
    }
    header += '}';
    while ((header.size() % 8) != 0)
        header.push_back(' ');

    FILE* f = fopen(path.c_str(), "wb");
    if (!f)
        return false;
    const uint64_t header_len = static_cast<uint64_t>(header.size());
    bool ok = fwrite(&header_len, sizeof(header_len), 1, f) == 1;
    ok = ok && (header.empty() || fwrite(header.data(), 1, header.size(), f) == header.size());
    for (size_t i = 0; ok && i < entries.size(); ++i)
    {
        if (!entries[i].f32.empty())
            ok = fwrite(entries[i].f32.data(), sizeof(float), entries[i].f32.size(), f) == entries[i].f32.size();
    }
    fclose(f);
    return ok;
}

static TensorHandle add_f32_weight(WeightStore& store, const std::string& name, std::vector<uint32_t> shape, std::vector<float> values)
{
    TensorData t;
    t.dtype = DType::Float32;
    t.shape = shape;
    t.float32_data = values;
    Result<TensorHandle> added = store.add(name, t);
    return added ? added.value() : invalid_tensor_handle;
}

static void add_bf16_weight(WeightMapping& mapping, const std::string& name, std::vector<uint32_t> shape, float value = 0.0f)
{
    TensorData t;
    t.dtype = DType::BFloat16;
    t.shape = shape;
    t.bfloat16_data.assign(static_cast<size_t>(t.element_count()), float_to_bfloat16(value));
    mapping[name] = t;
}

static void add_i64_weight(WeightMapping& mapping, const std::string& name, std::vector<int64_t> values)
{
    TensorData t;
    t.dtype = DType::Int64;
    t.shape.push_back(static_cast<uint32_t>(values.size()));
    t.int64_data = values;
    mapping[name] = t;
}

static int test_deepseek_router_and_descriptors()
{
    static const uint64_t test_opt = OptimizationDefaultFlags & ~OptimizationCpuInt8Activation;

    // 1. Route grouping across 4 tokens / 6 experts.
    ExpertDispatchOptions options;
    options.expert_count = 6;
    options.top_k = 1;
    static const float logits_data[24] = {
        0.0f,
        5.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f,
        0.0f,
        5.0f,
        0.0f,
        4.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f,
        0.0f,
        4.0f,
    };
    const std::vector<float> logits(logits_data, logits_data + 24);
    ExpertDispatchPlan dispatch;
    TEST_CHECK(static_cast<bool>(forward_router(logits, 4, options, dispatch)));
    TEST_CHECK(dispatch.assignment_count == 4);
    TEST_CHECK(dispatch.batches.size() == 2);
    TEST_CHECK(dispatch.batches[0].expert_id == 1);
    TEST_CHECK(dispatch.batches[0].routes.size() == 2);
    TEST_CHECK(dispatch.batches[0].routes[0].token_index == 0);
    TEST_CHECK(dispatch.batches[0].routes[1].token_index == 2);
    TEST_CHECK_NEAR(dispatch.batches[0].routes[0].weight, 1.0f, 1e-6f);
    TEST_CHECK(dispatch.batches[1].expert_id == 5);
    TEST_CHECK(dispatch.batches[1].routes.size() == 2);

    // 2. SqrtSoftplus router scoring with selection bias + routed scaling factor.
    ExpertDispatchOptions ds_opt;
    ds_opt.expert_count = 4;
    ds_opt.top_k = 2;
    ds_opt.score_function = RouterScoreFunction::SqrtSoftplus;
    ds_opt.routed_scaling_factor = 1.5f;
    static const float bias_arr[4] = {0.0f, 100.0f, 0.0f, 0.0f};
    ds_opt.selection_bias = bias_arr;
    static const float ds_logits[4] = {4.0f, -4.0f, 3.0f, 2.0f};
    ExpertDispatchPlan routed;
    TEST_CHECK(static_cast<bool>(forward_router(ds_logits, 1, ds_opt, routed)));
    TEST_CHECK(routed.batches.size() == 2);
    TEST_CHECK(routed.batches[0].expert_id == 0 && routed.batches[1].expert_id == 1);
    TEST_CHECK_NEAR(routed.batches[0].routes[0].weight + routed.batches[1].routes[0].weight, 1.5f, 1e-5f);

    // 3. Hyper-connection Sinkhorn pre-mix (Float32 and Float8 parity).
    ActivationBuffer hyper_input(1, 2);
    hyper_input.row(0)[0] = 2.0f;
    hyper_input.row(0)[1] = 4.0f;
    TensorData fn_f32;
    fn_f32.dtype = DType::Float32;
    fn_f32.shape.push_back(8);
    fn_f32.shape.push_back(2);
    fn_f32.float32_data.assign(16, 0.0f);
    TensorData base;
    base.dtype = DType::Float32;
    base.shape.push_back(8);
    base.float32_data.assign(8, 0.0f);
    TensorData scale;
    scale.dtype = DType::Float32;
    scale.shape.push_back(3);
    scale.float32_data.assign(3, 0.0f);

    HyperConnectionMix mixed;
    HyperConnectionScratch scratch;
    TEST_CHECK(static_cast<bool>(hc_pre(hyper_input, fn_f32, scale, base, 2, 2, 1e-6f, 1e-6f, mixed, scratch, test_opt)));
    TEST_CHECK_NEAR(mixed.reduced.row(0)[0], 3.000006f, 1e-4f);

    TensorData fn_fp8 = fn_f32;
    fn_fp8.dtype = DType::Float8E4M3;
    fn_fp8.float32_data.clear();
    fn_fp8.quantized_data.assign(16, 0);
    fn_fp8.quantization_scales.assign(1, 1.0f);
    HyperConnectionMix fp8_mix;
    HyperConnectionScratch fp8_scratch;
    TEST_CHECK(static_cast<bool>(hc_pre(hyper_input, fn_fp8, scale, base, 2, 2, 1e-6f, 1e-6f, fp8_mix, fp8_scratch, test_opt)));
    TEST_CHECK(test_compare_floats(fp8_mix.reduced.row(0), mixed.reduced.row(0), mixed.reduced.values().size(), 1e-5f, "hc_fp8") == 0);

    // 4. DeepSeek-V4 descriptor parsing + speculative DSpark fields + memory plan.
    ModelPackage pkg;
    pkg.manifest.model_type = "deepseek_v4";
    pkg.manifest.raw_json = "{\n"
                            "  \"vocab_size\": 129280,\n"
                            "  \"hidden_size\": 4096,\n"
                            "  \"moe_intermediate_size\": 2048,\n"
                            "  \"num_hidden_layers\": 4,\n"
                            "  \"n_routed_experts\": 256,\n"
                            "  \"num_experts_per_tok\": 6,\n"
                            "  \"n_shared_experts\": 1,\n"
                            "  \"num_attention_heads\": 64,\n"
                            "  \"num_key_value_heads\": 1,\n"
                            "  \"head_dim\": 512,\n"
                            "  \"q_lora_rank\": 1024,\n"
                            "  \"qk_rope_head_dim\": 64,\n"
                            "  \"o_groups\": 8,\n"
                            "  \"o_lora_rank\": 1024,\n"
                            "  \"sliding_window\": 128,\n"
                            "  \"max_position_embeddings\": 1048576,\n"
                            "  \"original_max_position_embeddings\": 65536,\n"
                            "  \"num_hash_layers\": 3,\n"
                            "  \"index_n_heads\": 64,\n"
                            "  \"index_head_dim\": 128,\n"
                            "  \"index_topk\": 512,\n"
                            "  \"hc_mult\": 4,\n"
                            "  \"hc_sinkhorn_iters\": 20,\n"
                            "  \"compress_ratios\": [0, 0, 4, 128],\n"
                            "  \"dspark_target_layer_ids\": [1, 2, 3],\n"
                            "  \"dspark_block_size\": 5,\n"
                            "  \"dspark_noise_token_id\": 127,\n"
                            "  \"dspark_markov_rank\": 256,\n"
                            "  \"expert_dtype\": \"fp4\",\n"
                            "  \"scoring_func\": \"sqrtsoftplus\",\n"
                            "  \"quant_method\": \"fp8\",\n"
                            "  \"fmt\": \"e4m3\",\n"
                            "  \"scale_fmt\": \"ue8m0\",\n"
                            "  \"weight_block_size\": [128, 128],\n"
                            "  \"rms_norm_eps\": 0.000001,\n"
                            "  \"hc_eps\": 0.000001,\n"
                            "  \"swiglu_limit\": 10.0,\n"
                            "  \"routed_scaling_factor\": 1.5\n"
                            "}\n";

    DeepSeekV4ModelAdapter adapter;
    Result<MoeModelDescriptor> parsed = adapter.parse_model(pkg);
    TEST_CHECK(static_cast<bool>(parsed));
    const MoeModelDescriptor& desc = parsed.value();
    TEST_CHECK(desc.model_type == "deepseek_v4");
    TEST_CHECK(desc.hyper_connection_multiplier == 4);
    TEST_CHECK(desc.speculative_kind == SpeculativeModelKind::DSpark);
    TEST_CHECK(desc.speculative_layer_count == 3);
    TEST_CHECK(desc.speculative_block_size == 5);
    TEST_CHECK(desc.layers[2].attention.kind == AttentionKind::MultiHeadLatent);
    TEST_CHECK(desc.layers[2].attention.compression_ratio == 4);
    TEST_CHECK(desc.layers[3].attention.compression_ratio == 128);
    TEST_CHECK(desc.layers[0].moe.score_function == RouterScoreFunction::SqrtSoftplus);

    Option mem_opt;
    Result<ModelMemoryPlan> mem_plan = plan_model_memory(desc, mem_opt, UINT64_C(8) * 1024 * 1024 * 1024);
    TEST_CHECK(static_cast<bool>(mem_plan));
    TEST_CHECK(mem_plan.value().selected_mode == ExpertMemoryMode::OnDemand);

    return 0;
}

static int test_speculative_stats(MoeModelDescriptor descriptor, const WeightMapping& target)
{
    // Reuse the tiny model's full-attention layer as a two-token MTP draft.
    descriptor.speculative_kind = SpeculativeModelKind::Mtp;
    descriptor.speculative_layer_count = 1;
    descriptor.speculative_block_size = 2;
    WeightMapping weights = target;
    const std::string layer = "layers." + std::to_string(descriptor.layers.size() - 1) + ".";
    for (const auto& entry : target)
    {
        if (str_starts_with(entry.first, layer))
            weights.emplace("speculative.layers.0." + entry.first.substr(layer.size()), entry.second);
        if (str_starts_with(entry.first, "gated_residual.head."))
            weights.emplace("speculative." + entry.first, entry.second);
    }
    const uint32_t hidden = descriptor.hidden_size;
    add_bf16_weight(weights, "speculative.mtp.embedding_norm.weight", {hidden});
    add_bf16_weight(weights, "speculative.mtp.hidden_norm.weight", {hidden * descriptor.hyper_connection_multiplier});
    add_bf16_weight(weights, "speculative.mtp.fused_input_projection.weight", {hidden, 2 * hidden});

    std::shared_ptr<CompiledModel> model = std::make_shared<CompiledModel>();
    const auto compiled = compile_model(descriptor, std::move(weights), *model, HybridMode::CpuOnly);
    if (!compiled)
        fprintf(stderr, "MTP compile failed: %s\n", compiled.error().message.c_str());
    TEST_CHECK(compiled && model->speculative.enabled());
    SessionPrivate session;
    session.init(model, SessionOptions());
    GenerationOptions opt;
    opt.max_new_tokens = 16;
    opt.sampling.temperature = 0.0f;
    GenerationResult output;
    const int32_t prompt[] = {1, 2};
    AtomicInt32 reading;
    reading.init(0);
    bool consistent = true;
    std::thread reader([&]() {
        reading.store(1);
        while (reading.load())
        {
            const SessionStatistics stats = session.snapshot_stats();
            if (stats.speculative_draft_tokens != descriptor.speculative_block_size * stats.speculative_proposals)
                consistent = false;
            std::this_thread::yield();
        }
    });
    while (!reading.load())
        std::this_thread::yield();
    const auto generated = session.generate_unlocked(prompt, 2, opt, &output, 0, 0, 0, 0);
    reading.store(0);
    reader.join();
    if (!generated)
        fprintf(stderr, "MTP generation failed: %s\n", generated.error().message.c_str());
    TEST_CHECK(generated && output.tokens.size() == opt.max_new_tokens && consistent);
    const SessionStatistics stats = session.snapshot_stats();
    TEST_CHECK(stats.speculative_proposals > 0);
    TEST_CHECK(stats.speculative_draft_tokens == descriptor.speculative_block_size * stats.speculative_proposals);

    GenerationOptions greedy = opt;
    greedy.use_speculative = false;
    GenerationResult expected;
    TEST_CHECK(session.reset_unlocked() == NCNN_MOE_OK);
    TEST_CHECK(session.generate_unlocked(prompt, 2, greedy, &expected, 0, 0, 0, 0));
    TEST_CHECK(expected.tokens.size() == output.tokens.size());
    for (size_t i = 0; i < expected.tokens.size(); ++i)
        TEST_CHECK(expected.tokens[i].token_id == output.tokens[i].token_id);

    // Reject the first token after the anchor. A later decode must not publish the draft.
    TEST_CHECK(session.reset_unlocked() == NCNN_MOE_OK);
    int calls = 0;
    const auto reject = [](int32_t, std::string*, void* data) -> int {
        return ++*static_cast<int*>(data) == 2 ? NCNN_MOE_ERR_INVALID_ARG : NCNN_MOE_OK;
    };
    opt.speculative_confidence_threshold = 0.0f;
    TEST_CHECK(!session.generate_unlocked(prompt, 2, opt, &output, 0, 0, reject, &calls));
    TEST_CHECK(calls == 2 && session.decode_unlocked(1, 1));
    TEST_CHECK(session.snapshot_stats().speculative_proposals == 0);
    return 0;
}

static int test_qwen_descriptors_and_compile()
{
    // 1. Qwen3.5-MoE descriptor + memory plan.
    ModelPackage q35_pkg;
    q35_pkg.manifest.model_type = "qwen3_5_moe";
    q35_pkg.manifest.raw_json = "{\n"
                                "  \"vocab_size\": 128,\n"
                                "  \"hidden_size\": 16,\n"
                                "  \"moe_intermediate_size\": 4,\n"
                                "  \"shared_expert_intermediate_size\": 4,\n"
                                "  \"num_hidden_layers\": 4,\n"
                                "  \"mtp_num_hidden_layers\": 1,\n"
                                "  \"mtp_use_dedicated_embeddings\": false,\n"
                                "  \"num_experts\": 4,\n"
                                "  \"num_experts_per_tok\": 2,\n"
                                "  \"num_attention_heads\": 2,\n"
                                "  \"num_key_value_heads\": 1,\n"
                                "  \"head_dim\": 4,\n"
                                "  \"linear_num_key_heads\": 1,\n"
                                "  \"linear_num_value_heads\": 2,\n"
                                "  \"linear_key_head_dim\": 2,\n"
                                "  \"linear_value_head_dim\": 2,\n"
                                "  \"linear_conv_kernel_dim\": 2,\n"
                                "  \"max_position_embeddings\": 128,\n"
                                "  \"rms_norm_eps\": 0.000001,\n"
                                "  \"rope_theta\": 10000.0,\n"
                                "  \"partial_rotary_factor\": 0.5,\n"
                                "  \"layer_types\": [\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"],\n"
                                "  \"hidden_act\": \"silu\",\n"
                                "  \"dtype\": \"bfloat16\",\n"
                                "  \"mamba_ssm_dtype\": \"float32\",\n"
                                "  \"attention_bias\": false,\n"
                                "  \"attn_output_gate\": true\n"
                                "}\n";

    Qwen3_5MoeModelAdapter q35_adapter;
    Result<MoeModelDescriptor> q35_res = q35_adapter.parse_model(q35_pkg);
    TEST_CHECK(static_cast<bool>(q35_res));
    const MoeModelDescriptor& q35 = q35_res.value();
    TEST_CHECK(q35.model_type == "qwen3_5_moe");
    TEST_CHECK(q35.layers.size() == 4);
    TEST_CHECK(q35.layers[0].attention.kind == AttentionKind::GatedDeltaNet);
    TEST_CHECK(q35.layers[3].attention.kind == AttentionKind::Standard);
    TEST_CHECK(q35.layers[0].moe.expert_weight_dtype == DType::BFloat16);
    TEST_CHECK(q35.layers[0].moe.layout == ExpertLayout::PackedGateUpDown);

    Option opt;
    Result<ModelMemoryPlan> q35_mem = plan_model_memory(q35, opt, UINT64_C(8) * 1024 * 1024 * 1024);
    TEST_CHECK(static_cast<bool>(q35_mem));
    TEST_CHECK(q35_mem.value().selected_mode == ExpertMemoryMode::Eager);

    // 2. Qwen4-Exp descriptor + synthetic CPU compile & execute (GDN + QSA + PLE + file-backed experts).
    ModelPackage q4_pkg;
    q4_pkg.manifest.model_type = "qwen4_exp";
    q4_pkg.manifest.raw_json = "{\n"
                               "  \"model_type\": \"qwen4_exp\",\n"
                               "  \"text_config\": {\n"
                               "    \"attention_bias\": false,\n"
                               "    \"dtype\": \"bfloat16\",\n"
                               "    \"eos_token_id\": 127,\n"
                               "    \"hc_count\": 4,\n"
                               "    \"hc_lowrank\": 2,\n"
                               "    \"head_dim\": 8,\n"
                               "    \"heads_per_ngram\": 1,\n"
                               "    \"hidden_act\": \"silu\",\n"
                               "    \"hidden_size\": 16,\n"
                               "    \"indexer_budget\": 16,\n"
                               "    \"indexer_compress_ratio\": 4,\n"
                               "    \"indexer_head_dim\": 4,\n"
                               "    \"indexer_kv_heads\": 1,\n"
                               "    \"indexer_n_heads\": 2,\n"
                               "    \"layer_types\": [\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"],\n"
                               "    \"linear_conv_kernel_dim\": 2,\n"
                               "    \"linear_key_head_dim\": 4,\n"
                               "    \"linear_num_key_heads\": 1,\n"
                               "    \"linear_num_value_heads\": 2,\n"
                               "    \"linear_value_head_dim\": 4,\n"
                               "    \"mamba_ssm_dtype\": \"float32\",\n"
                               "    \"max_position_embeddings\": 128,\n"
                               "    \"make_ngram_vocab_size_divisible_by\": 4,\n"
                               "    \"moe_intermediate_size\": 4,\n"
                               "    \"mtp_num_hidden_layers\": 1,\n"
                               "    \"mtp\": {\"num_hidden_layers\": 1, \"rope_theta\": 10000.0},\n"
                               "    \"ngram_size\": 3,\n"
                               "    \"ngram_vocab_size_base\": 2,\n"
                               "    \"num_attention_heads\": 2,\n"
                               "    \"num_experts\": 4,\n"
                               "    \"num_experts_per_tok\": 2,\n"
                               "    \"num_hidden_layers\": 4,\n"
                               "    \"num_key_value_heads\": 1,\n"
                               "    \"output_gate_type\": \"sigmoid\",\n"
                               "    \"ple_conv_kernel_size\": 2,\n"
                               "    \"ple_embed_dim\": 16,\n"
                               "    \"ple_layer_ids\": [2],\n"
                               "    \"rms_norm_eps\": 0.000001,\n"
                               "    \"rope_parameters\": {\"partial_rotary_factor\": 0.5, \"rope_theta\": 10000.0},\n"
                               "    \"shared_expert_intermediate_size\": 4,\n"
                               "    \"split_ngram_parts\": 2,\n"
                               "    \"vocab_size\": 128\n"
                               "  }\n"
                               "}\n";

    Qwen4ExpModelAdapter q4_adapter;
    Result<MoeModelDescriptor> q4_res = q4_adapter.parse_model(q4_pkg);
    TEST_CHECK(static_cast<bool>(q4_res));
    const MoeModelDescriptor& q4 = q4_res.value();
    TEST_CHECK(q4.model_type == "qwen4_exp");
    TEST_CHECK(q4.hyper_connection_kind == HyperConnectionKind::GatedResidual);
    TEST_CHECK(q4.layers.size() == 4);

    WeightMapping mapping;
    add_bf16_weight(mapping, "token_embedding.weight", {q4.vocabulary_size, q4.hidden_size});
    add_bf16_weight(mapping, "lm_head.weight", {q4.vocabulary_size, q4.hidden_size});
    const uint32_t expanded_size = q4.hyper_connection_multiplier * q4.hidden_size;
    add_bf16_weight(mapping, "gated_residual.head.norm.weight", {expanded_size});
    add_bf16_weight(mapping, "gated_residual.head.mix_down.weight", {q4.hyper_connection_low_rank, expanded_size});
    add_bf16_weight(mapping, "gated_residual.head.mix_up.weight", {expanded_size, q4.hyper_connection_low_rank});

    static const char* const hc_blocks[2] = {"attention", "ffn"};
    static const char* const ple_norms[3] = {"key", "query", "convolution"};
    for (uint32_t layer_id = 0; layer_id < q4.layers.size(); ++layer_id)
    {
        const std::string layer = "layers." + std::to_string(layer_id) + ".";
        for (size_t b = 0; b < 2; ++b)
        {
            const std::string prefix = layer + "gated_residual." + hc_blocks[b] + ".";
            add_bf16_weight(mapping, prefix + "norm.weight", {expanded_size});
            add_bf16_weight(mapping, prefix + "mix_down.weight", {q4.hyper_connection_low_rank, expanded_size});
            add_bf16_weight(mapping, prefix + "mix_up.weight", {expanded_size, q4.hyper_connection_low_rank});
            add_bf16_weight(mapping, prefix + "inject.weight", {q4.hyper_connection_multiplier, expanded_size});
        }
        const MoeDescriptor& moe = q4.layers[layer_id].moe;
        add_bf16_weight(mapping, layer + "router.weight", {moe.expert_count, q4.hidden_size});
        add_bf16_weight(mapping, layer + "shared_expert.gate.weight", {moe.intermediate_size, q4.hidden_size});
        add_bf16_weight(mapping, layer + "shared_expert.up.weight", {moe.intermediate_size, q4.hidden_size});
        add_bf16_weight(mapping, layer + "shared_expert.down.weight", {q4.hidden_size, moe.intermediate_size});
        add_bf16_weight(mapping, layer + "shared_expert.router_gate.weight", {1, q4.hidden_size});
        for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
        {
            const std::string expert = layer + "experts." + std::to_string(expert_id) + ".";
            add_bf16_weight(mapping, expert + "gate_up.weight", {moe.intermediate_size * 2, q4.hidden_size});
            add_bf16_weight(mapping, expert + "down.weight", {q4.hidden_size, moe.intermediate_size});
        }
        const AttentionDescriptor& attn = q4.layers[layer_id].attention;
        if (attn.kind == AttentionKind::GatedDeltaNet)
        {
            const uint32_t k_sz = attn.kv_head_count * attn.head_dimension;
            const uint32_t v_sz = attn.head_count * attn.value_head_dimension;
            add_bf16_weight(mapping, layer + "attention.delta.qkv.weight", {k_sz * 2 + v_sz, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.delta.z.weight", {v_sz, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.delta.beta.weight", {attn.head_count, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.delta.alpha.weight", {attn.head_count, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.delta.convolution.weight", {k_sz * 2 + v_sz, 1, attn.convolution_kernel_size});
            add_bf16_weight(mapping, layer + "attention.delta.time_bias", {attn.head_count});
            add_bf16_weight(mapping, layer + "attention.delta.decay_log", {attn.head_count});
            add_bf16_weight(mapping, layer + "attention.delta.norm.weight", {attn.value_head_dimension});
            add_bf16_weight(mapping, layer + "attention.output.weight", {q4.hidden_size, v_sz});
        }
        else
        {
            const uint32_t q_sz = attn.head_count * attn.head_dimension;
            const uint32_t kv_sz = attn.kv_head_count * attn.head_dimension;
            add_bf16_weight(mapping, layer + "attention.query.weight", {q_sz, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.key.weight", {kv_sz, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.value.weight", {kv_sz, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.output.weight", {q4.hidden_size, q_sz});
            add_bf16_weight(mapping, layer + "attention.output_gate.weight", {q_sz, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.query_norm.weight", {attn.head_dimension});
            add_bf16_weight(mapping, layer + "attention.key_norm.weight", {attn.head_dimension});
            add_bf16_weight(mapping, layer + "attention.qsa.query_key.weight", {(attn.index_head_count + 1) * attn.index_head_dimension, q4.hidden_size});
            add_bf16_weight(mapping, layer + "attention.qsa.query_norm.weight", {attn.index_head_dimension});
            add_bf16_weight(mapping, layer + "attention.qsa.key_norm.weight", {attn.index_head_dimension});
        }
        const PleDescriptor& ple = q4.layers[layer_id].ple;
        if (ple.enabled())
        {
            add_bf16_weight(mapping, layer + "ple.key.weight", {expanded_size, q4.hidden_size});
            add_bf16_weight(mapping, layer + "ple.value.weight", {q4.hidden_size, q4.hidden_size});
            for (size_t n = 0; n < 3; ++n)
                add_bf16_weight(mapping, layer + "ple." + ple_norms[n] + "_norm.weight", {expanded_size});
            add_bf16_weight(mapping, layer + "ple.convolution.weight", {expanded_size, 1, ple.convolution_kernel_size});
            add_i64_weight(mapping, layer + "ple.hash_multipliers", {1, 3, 5});
            add_i64_weight(mapping, layer + "ple.head_vocabulary_sizes", {2, 3});
            add_i64_weight(mapping, layer + "ple.head_offsets", {0, 2});
            const uint32_t h_cnt = (ple.ngram_size - 1) * ple.heads_per_ngram;
            const uint32_t h_dim = ple.embedding_dimension / h_cnt;
            for (uint32_t shard = 0; shard < ple.embedding_shard_count; ++shard)
                add_bf16_weight(mapping, layer + "ple.embedding_shard." + std::to_string(shard), {4, h_dim});
        }
    }

    TEST_CHECK(test_speculative_stats(q4, mapping) == 0);

    // Back routed experts via mapped memory to exercise ExpertCache paging during Qwen4 prefill/decode.
    for (WeightMapping::iterator it = mapping.begin(); it != mapping.end(); ++it)
    {
        if (it->first.find(".experts.") == std::string::npos)
            continue;
        TensorData& t = it->second;
        auto storage = std::make_shared<std::vector<uint16_t>>(t.bfloat16_data);
        t.bfloat16_data.clear();
        t.mapped_data = std::shared_ptr<const uint8_t>(storage, reinterpret_cast<const uint8_t*>(storage->data()));
        t.mapped_size = storage->size() * sizeof(uint16_t);
    }

    CompilerOption copt;
    copt.flags |= BackendFileBackedExperts;
    CompiledModel compiled;
    TEST_CHECK(static_cast<bool>(compile_model(q4, std::move(mapping), compiled, HybridMode::CpuOnly, copt)));
    TEST_CHECK(compiled.net.layer_plans.size() == 4);
    TEST_CHECK(compiled.net.layer_plans[1].ple.enabled());
    TEST_CHECK(has_flag(compiled.net.layer_plans[3].attention.flags, AttentionBlockQsa));

    const uint64_t pair_size = UINT64_C(3) * q4.intermediate_size * q4.hidden_size * sizeof(uint16_t);
    compiled.expert_cache = std::make_shared<ExpertCache>(pair_size);

    SessionState state;
    SessionStatistics stats;
    static const int32_t prompt_ids[4] = {1, 2, 9, 3};
    TEST_CHECK(static_cast<bool>(forward_model(compiled, prompt_ids, stats, state, 0, LogitsOutput::All)));
    TEST_CHECK(state.logits.rows() == 4);
    TEST_CHECK(state.layers[1].ple_token_history == std::vector<int32_t>({9, 3}));
    TEST_CHECK(compiled.expert_cache->statistics().misses > 0);

    std::vector<float> decoded_logits;
    BatchWorkspace ws;
    DecodeBatchEntry entry;
    entry.input_id = 4;
    entry.statistics = &stats;
    entry.state = &state;
    entry.position_offset = 4;
    entry.logits = &decoded_logits;
    std::vector<DecodeBatchEntry> batch(1, entry);
    TEST_CHECK(static_cast<bool>(forward_decode_batch(compiled, batch, ws)));
    TEST_CHECK(decoded_logits.size() == q4.vocabulary_size);

#if NCNN_MOE_WITH_VULKAN
    // Verify PLE row encoding ABI contract for Vulkan residual decoder.
    uint32_t encoding = 0;
    uint32_t stride = 0;
    TEST_CHECK(ple_row_encoding(DType::BFloat16, 256, 0, encoding, stride) && encoding == 30);
    TEST_CHECK(ple_row_encoding(DType::Int4, 256, 32, encoding, stride) && encoding == 100);
    TEST_CHECK(ple_row_encoding(DType::Int8, 256, 0, encoding, stride) && encoding == 101);
    TEST_CHECK(!ple_row_encoding(DType::Q4K, 100, 0, encoding, stride));
    TEST_CHECK(!ple_row_encoding(DType::Int4, 256, 0, encoding, stride));
#endif

    return 0;
}

static int test_nemotronh_mamba2_and_hybrid()
{
    static const uint64_t test_opt = OptimizationDefaultFlags & ~OptimizationCpuInt8Activation;

    // 1. Mamba2 prefill vs token decode vs FP32 reference + transaction rollback.
    Mamba2Reference ref;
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

    static const float pre_norm_vals[8] = {1.0f, 1.1f, 0.9f, 1.05f, 0.95f, 1.0f, 1.2f, 0.85f};
    static const float a_log_vals[4] = {-0.6f, -0.4f, -0.8f, -0.3f};
    static const float d_vals[4] = {0.5f, -0.2f, 0.7f, 0.1f};
    static const float dt_bias_vals[4] = {-0.9f, -1.1f, -0.7f, -1.3f};
    ref.pre_norm.assign(pre_norm_vals, pre_norm_vals + 8);
    ref.in_proj = pattern_weights(in_proj_rows * ref.hidden, 0.02f);
    ref.conv_w = pattern_weights(conv_dim * ref.kernel, 0.03f, 0.04f);
    ref.conv_b = pattern_weights(conv_dim, 0.01f);
    ref.a_log.assign(a_log_vals, a_log_vals + 4);
    ref.d.assign(d_vals, d_vals + 4);
    ref.dt_bias.assign(dt_bias_vals, dt_bias_vals + 4);
    ref.norm_w = pattern_weights(d_inner, 0.05f, 1.0f);
    ref.out_proj = pattern_weights(ref.hidden * d_inner, 0.02f);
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
    plan.pre_attention_norm_weight = add_f32_weight(weights, "pre_norm", {ref.hidden}, ref.pre_norm);
    plan.mamba_in_proj_weight = add_f32_weight(weights, "in_proj", {in_proj_rows, ref.hidden}, ref.in_proj);
    plan.mamba_conv_weight = add_f32_weight(weights, "conv_w", {conv_dim, ref.kernel}, ref.conv_w);
    plan.mamba_conv_bias = add_f32_weight(weights, "conv_b", {conv_dim}, ref.conv_b);
    plan.mamba_a_log = add_f32_weight(weights, "a_log", {ref.heads}, ref.a_log);
    plan.mamba_d = add_f32_weight(weights, "d", {ref.heads}, ref.d);
    plan.mamba_dt_bias = add_f32_weight(weights, "dt_bias", {ref.heads}, ref.dt_bias);
    plan.mamba_norm_weight = add_f32_weight(weights, "norm_w", {d_inner}, ref.norm_w);
    plan.output_weight = add_f32_weight(weights, "out_proj", {ref.hidden, d_inner}, ref.out_proj);

    static const size_t prompt_len = 5;
    ActivationBuffer prompt(prompt_len, ref.hidden);
    for (size_t tok = 0; tok < prompt_len; ++tok)
        for (uint32_t col = 0; col < ref.hidden; ++col)
            prompt.row(tok)[col] = 0.1f * static_cast<float>(tok + 1) + 0.05f * static_cast<float>(col) - 0.2f;

    LayerCache prefill_cache;
    LayerCache decode_cache;
    Mamba2Scratch scratch;
    ActivationBuffer prefill_out;
    TEST_CHECK(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, prefill_cache, scratch, prompt, prefill_out, test_opt)));

    for (size_t tok = 0; tok < prompt_len; ++tok)
    {
        const std::vector<float> expected = ref.step(prompt.row(tok));
        ActivationBuffer single(1, ref.hidden);
        memcpy(single.row(0), prompt.row(tok), ref.hidden * sizeof(float));
        ActivationBuffer single_out;
        TEST_CHECK(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, decode_cache, scratch, single, single_out, test_opt)));
        TEST_CHECK(test_compare_floats(prefill_out.row(tok), expected.data(), ref.hidden, 1e-5f, "mamba2_prefill") == 0);
        TEST_CHECK(test_compare_floats(single_out.row(0), expected.data(), ref.hidden, 1e-5f, "mamba2_decode") == 0);
    }

    // Speculative rollback must restore both conv and SSM states cleanly.
    std::vector<LayerCache> caches(1, prefill_cache);
    TEST_CHECK(static_cast<bool>(begin_state_cache_transaction(caches, 2)));
    for (int32_t step = 0; step < 2; ++step)
    {
        ActivationBuffer spec_buf(1, ref.hidden);
        for (uint32_t col = 0; col < ref.hidden; ++col)
            spec_buf.row(0)[col] = 0.5f + 0.1f * static_cast<float>(step);
        ActivationBuffer spec_out;
        TEST_CHECK(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, caches[0], scratch, spec_buf, spec_out, test_opt)));
    }
    TEST_CHECK(static_cast<bool>(finish_state_cache_transaction(caches, 0)));

    ActivationBuffer continuation(1, ref.hidden);
    for (uint32_t col = 0; col < ref.hidden; ++col)
        continuation.row(0)[col] = -0.3f + 0.04f * static_cast<float>(col);
    ActivationBuffer rolled_out;
    ActivationBuffer clean_out;
    TEST_CHECK(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, caches[0], scratch, continuation, rolled_out, test_opt)));
    TEST_CHECK(static_cast<bool>(forward_mamba2(weights, operators, plan, ExecutionBackend::Cpu, decode_cache, scratch, continuation, clean_out, test_opt)));
    TEST_CHECK(test_compare_floats(rolled_out.row(0), clean_out.row(0), ref.hidden, 1e-6f, "mamba2_rollback") == 0);

    // 2. Synthetic Nemotron-H hybrid checkpoint ("M*E-") load, prefill, and token decode parity.
    ModelTempDir ckpt;
    TEST_CHECK(ckpt.init("ncnn_moe_nemotronh_"));

    static const uint32_t vocab = 64;
    static const uint32_t hidden = 32;
    static const uint32_t attn_hd = 8;
    static const uint32_t m_hd = 8;
    static const uint32_t ssm_state = 4;
    static const uint32_t conv_k = 3;
    static const uint32_t n_groups = 2;
    static const uint32_t m_heads = 4;
    static const uint32_t m_inner = m_heads * m_hd;
    static const uint32_t m_conv_dim = m_inner + 2 * n_groups * ssm_state;
    static const uint32_t m_in_rows = m_inner + m_conv_dim + m_heads;
    static const uint32_t moe_inter = 32;
    static const uint32_t shared_inter = 64;
    static const uint32_t dense_inter = 64;

    const char* config = "{\"model_type\":\"nemotron_h\",\"vocab_size\":64,\"hidden_size\":32,"
                         "\"num_hidden_layers\":4,\"hybrid_override_pattern\":\"M*E-\",\"layer_norm_epsilon\":1e-5,"
                         "\"dtype\":\"float32\",\"num_attention_heads\":4,\"num_key_value_heads\":2,"
                         "\"mamba_num_heads\":4,\"mamba_head_dim\":8,\"n_groups\":2,\"ssm_state_size\":4,\"conv_kernel\":3,"
                         "\"time_step_limit\":[0.0,{\"__float__\":\"Infinity\"}],"
                         "\"n_routed_experts\":4,\"num_experts_per_tok\":2,\"moe_intermediate_size\":32,"
                         "\"n_shared_experts\":1,\"moe_shared_expert_intermediate_size\":64,"
                         "\"norm_topk_prob\":true,\"intermediate_size\":64}";
    TEST_CHECK(write_text_file(ckpt.dir + "/config.json", config));

    std::vector<RawSafetensorEntry> st;
    st.push_back({"backbone.embeddings.weight", "F32", {vocab, hidden}, pattern_weights(vocab * hidden, 0.02f)});
    st.push_back({"backbone.norm_f.weight", "F32", {hidden}, std::vector<float>(hidden, 1.0f)});
    st.push_back({"lm_head.weight", "F32", {vocab, hidden}, pattern_weights(vocab * hidden, 0.015f)});
    st.push_back({"backbone.layers.0.norm.weight", "F32", {hidden}, std::vector<float>(hidden, 1.0f)});
    st.push_back({"backbone.layers.0.mixer.in_proj.weight", "F32", {m_in_rows, hidden}, pattern_weights(m_in_rows * hidden, 0.01f)});
    st.push_back({"backbone.layers.0.mixer.conv1d.weight", "F32", {m_conv_dim, 1, conv_k}, pattern_weights(m_conv_dim * conv_k, 0.03f, 0.05f)});
    st.push_back({"backbone.layers.0.mixer.conv1d.bias", "F32", {m_conv_dim}, pattern_weights(m_conv_dim, 0.01f)});
    st.push_back({"backbone.layers.0.mixer.A_log", "F32", {m_heads}, {-0.5f, -0.3f, -0.7f, -0.4f}});
    st.push_back({"backbone.layers.0.mixer.D", "F32", {m_heads}, {0.5f, 0.4f, 0.6f, 0.3f}});
    st.push_back({"backbone.layers.0.mixer.dt_bias", "F32", {m_heads}, {-1.0f, -0.8f, -1.2f, -0.9f}});
    st.push_back({"backbone.layers.0.mixer.norm.weight", "F32", {m_inner}, std::vector<float>(m_inner, 1.0f)});
    st.push_back({"backbone.layers.0.mixer.out_proj.weight", "F32", {hidden, m_inner}, pattern_weights(hidden * m_inner, 0.01f)});

    st.push_back({"backbone.layers.1.norm.weight", "F32", {hidden}, std::vector<float>(hidden, 1.0f)});
    st.push_back({"backbone.layers.1.mixer.q_proj.weight", "F32", {hidden, hidden}, pattern_weights(hidden * hidden, 0.01f)});
    st.push_back({"backbone.layers.1.mixer.k_proj.weight", "F32", {2 * attn_hd, hidden}, pattern_weights(2 * attn_hd * hidden, 0.01f)});
    st.push_back({"backbone.layers.1.mixer.v_proj.weight", "F32", {2 * attn_hd, hidden}, pattern_weights(2 * attn_hd * hidden, 0.01f)});
    st.push_back({"backbone.layers.1.mixer.o_proj.weight", "F32", {hidden, hidden}, pattern_weights(hidden * hidden, 0.01f)});

    st.push_back({"backbone.layers.2.norm.weight", "F32", {hidden}, std::vector<float>(hidden, 1.0f)});
    st.push_back({"backbone.layers.2.mixer.gate.weight", "F32", {4, hidden}, pattern_weights(4 * hidden, 0.02f)});
    st.push_back({"backbone.layers.2.mixer.gate.e_score_correction_bias", "F32", {4}, {0.1f, -0.05f, 0.2f, 0.0f}});
    st.push_back({"backbone.layers.2.mixer.shared_experts.up_proj.weight", "F32", {shared_inter, hidden}, pattern_weights(shared_inter * hidden, 0.01f)});
    st.push_back({"backbone.layers.2.mixer.shared_experts.down_proj.weight", "F32", {hidden, shared_inter}, pattern_weights(hidden * shared_inter, 0.01f)});
    for (uint32_t expert = 0; expert < 4; ++expert)
    {
        const std::string ep = "backbone.layers.2.mixer.experts." + std::to_string(expert) + ".";
        st.push_back({ep + "up_proj.weight", "F32", {moe_inter, hidden}, pattern_weights(moe_inter * hidden, 0.01f, 0.002f * static_cast<float>(expert))});
        st.push_back({ep + "down_proj.weight", "F32", {hidden, moe_inter}, pattern_weights(hidden * moe_inter, 0.01f, -0.001f * static_cast<float>(expert))});
    }
    st.push_back({"backbone.layers.3.norm.weight", "F32", {hidden}, std::vector<float>(hidden, 1.0f)});
    st.push_back({"backbone.layers.3.mixer.up_proj.weight", "F32", {dense_inter, hidden}, pattern_weights(dense_inter * hidden, 0.01f)});
    st.push_back({"backbone.layers.3.mixer.down_proj.weight", "F32", {hidden, dense_inter}, pattern_weights(hidden * dense_inter, 0.01f)});
    TEST_CHECK(write_safetensors_f32(ckpt.dir + "/model.safetensors", st));

    Runtime runtime;
    Option cpu_opt;
    cpu_opt.hybrid_mode = HybridMode::CpuOnly;
    Model model;
    TEST_CHECK(runtime.load_model(ckpt.dir.c_str(), &model, cpu_opt) == NCNN_MOE_OK);
    TEST_CHECK(model.descriptor().model_type == "nemotron_h");
    TEST_CHECK(model.descriptor().layers[0].attention.kind == AttentionKind::Mamba2);

    Session s_prefill;
    Session s_decode;
    TEST_CHECK(runtime.create_session(&model, &s_prefill) == NCNN_MOE_OK);
    TEST_CHECK(runtime.create_session(&model, &s_decode) == NCNN_MOE_OK);

    static const int32_t tokens[4] = {1, 5, 12, 7};
    Prefill prefill = s_prefill.create_prefill();
    TEST_CHECK(prefill.run(tokens, 4, 1) == NCNN_MOE_OK);
    TEST_CHECK(prefill.logits_size() == vocab);
    std::vector<float> prefill_logits(vocab);
    TEST_CHECK(prefill.extract_logits(&prefill_logits[0], vocab) == NCNN_MOE_OK);

    Decode decode = s_decode.create_decode();
    std::vector<float> stepped_logits(vocab);
    for (size_t i = 0; i < 4; ++i)
    {
        TEST_CHECK(decode.step(tokens[i], 1) == NCNN_MOE_OK);
        TEST_CHECK(decode.logits_size() == vocab);
        TEST_CHECK(decode.extract_logits(&stepped_logits[0], vocab) == NCNN_MOE_OK);
    }
    TEST_CHECK(test_compare_floats(stepped_logits.data(), prefill_logits.data(), vocab, 1e-4f, "nemotronh_parity") == 0);

    ckpt.cleanup();
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    ncnn::moe::test_srand(7767517);
    return 0
           || ncnn::moe::test_deepseek_router_and_descriptors()
           || ncnn::moe::test_qwen_descriptors_and_compile()
           || ncnn::moe::test_nemotronh_mamba2_and_hybrid();
}
