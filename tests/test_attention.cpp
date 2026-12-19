#include "testutil.h"

#include "graph/compiledoperator.h"
#include "graph/layerplan.h"
#include "graph/router.h"
#include "kernels/attention.h"
#include "kernels/gateddeltanet.h"
#include "kernels/gatedresidual.h"
#include "kernels/hyperconnection.h"
#include "kernels/latentattention.h"
#include "kernels/mamba2.h"
#include "kernels/ops.h"
#include "kernels/statecache.h"
#include "kernels/vector.h"
#include "ncnn/moe/option.h"
#include "storage/weightstore.h"

#if NCNN_MOE_WITH_VULKAN
#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/layernorm_vulkan.h"
#include "backends/vulkan/layer/mamba2_vulkan.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "engine/graphresources.h"
#include "engine/memorysnapshot.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/linear/core.h"
#include "backends/vulkan/net/memory.h"
#include "backends/vulkan/net/workspaceplan.h"
#include "graph/compiledmodel.h"
#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/compat.h"
#include <command.h>
#include <mat.h>
#endif

#include <algorithm>
#include <cstring>
#include <math.h>
#include <thread>
#include <vector>

namespace ncnn {
namespace moe {

struct AttentionTestCase
{
    uint32_t head_count;
    uint32_t kv_head_count;
    uint32_t head_dimension;
    uint32_t sliding_window;
    bool qk_norm;
    bool sink;
};

static void reference_rms_norm(const ActivationBuffer& input,
                               const TensorData& weight,
                               float epsilon,
                               float weight_offset,
                               ActivationBuffer& output)
{
    const size_t rows = input.rows();
    const uint32_t cols = input.columns();
    output.reset(rows, cols, false);
    for (size_t r = 0; r < rows; ++r)
    {
        const float* in_row = input.row(r);
        float* out_row = output.row(r);
        double sq_sum = 0.0;
        for (uint32_t c = 0; c < cols; ++c)
            sq_sum += static_cast<double>(in_row[c]) * static_cast<double>(in_row[c]);
        const double inv_rms = 1.0 / sqrt(sq_sum / static_cast<double>(cols) + static_cast<double>(epsilon));
        for (uint32_t c = 0; c < cols; ++c)
            out_row[c] = static_cast<float>(static_cast<double>(in_row[c]) * inv_rms
                                            * (static_cast<double>(weight.float32_data[c]) + static_cast<double>(weight_offset)));
    }
}

static void reference_layer_norm(const ActivationBuffer& input,
                                 const TensorData& weight,
                                 const TensorData& bias,
                                 float epsilon,
                                 ActivationBuffer& output)
{
    const size_t rows = input.rows();
    const uint32_t cols = input.columns();
    output.reset(rows, cols, false);
    for (size_t r = 0; r < rows; ++r)
    {
        const float* in_row = input.row(r);
        float* out_row = output.row(r);
        double sum = 0.0;
        for (uint32_t c = 0; c < cols; ++c)
            sum += static_cast<double>(in_row[c]);
        const double mean = sum / static_cast<double>(cols);
        double var_sum = 0.0;
        for (uint32_t c = 0; c < cols; ++c)
        {
            const double diff = static_cast<double>(in_row[c]) - mean;
            var_sum += diff * diff;
        }
        const double inv_std = 1.0 / sqrt(var_sum / static_cast<double>(cols) + static_cast<double>(epsilon));
        for (uint32_t c = 0; c < cols; ++c)
        {
            const double norm = (static_cast<double>(in_row[c]) - mean) * inv_std;
            out_row[c] = static_cast<float>(norm * static_cast<double>(weight.float32_data[c])
                                            + static_cast<double>(bias.float32_data[c]));
        }
    }
}

static int add_f32_weight(WeightStore& weights,
                          const char* prefix,
                          uint32_t rows,
                          uint32_t cols,
                          TensorHandle& out_handle,
                          float lo = -0.35f,
                          float hi = 0.35f)
{
    TensorData t = (rows == 0) ? test_make_f32_vector(cols, lo, hi) : test_make_f32_tensor(rows, cols, lo, hi);
    const std::string name = std::string(prefix) + "_" + std::to_string(weights.size());
    const Result<TensorHandle> added = weights.add(name, std::move(t));
    TEST_CHECK(static_cast<bool>(added));
    out_handle = added.value();
    return 0;
}

static int add_f32_const_vector(WeightStore& weights,
                                const char* prefix,
                                uint32_t cols,
                                float value,
                                TensorHandle& out_handle)
{
    TensorData t;
    t.dtype = DType::Float32;
    t.shape.push_back(cols);
    t.float32_data.assign(cols, value);
    const std::string name = std::string(prefix) + "_" + std::to_string(weights.size());
    const Result<TensorHandle> added = weights.add(name, std::move(t));
    TEST_CHECK(static_cast<bool>(added));
    out_handle = added.value();
    return 0;
}

#if NCNN_MOE_WITH_VULKAN
static int run_vulkan_rms_norm_check(const ActivationBuffer& input,
                                     const TensorData& weight,
                                     float epsilon,
                                     float weight_offset,
                                     const ActivationBuffer& cpu_expected,
                                     const char* tag)
{
    const VulkanRuntimePtr rt = create_vulkan_runtime();
    TEST_CHECK(static_cast<bool>(rt));
    const std::shared_ptr<VulkanContext> ctx = VulkanContext::acquire(get_default_gpu_index(), rt, OptimizationDefaultFlags);
    TEST_CHECK(static_cast<bool>(ctx));
    const ncnn::Option opt = make_vk_opt(*ctx);

    const std::shared_ptr<RmsNorm_vulkan> op = RmsNorm_vulkan::create(weight, epsilon, weight_offset, ctx, opt);
    TEST_CHECK(static_cast<bool>(op));

    ncnn::VkMat upload_staging;
    ncnn::VkMat download_staging;
    ncnn::VkMat dev_in;
    ncnn::VkMat dev_out;
    TEST_CHECK(fill_staging_upload(input, upload_staging, ctx->staging_allocator()));
    TEST_CHECK(prepare_staging_batch(download_staging, input.rows(), input.columns(), ctx->staging_allocator(), sizeof(float)));

    ncnn::VkCompute cmd(ctx->device());
    ctx->command_mutex().lock();
    bool ok = record_mapped_act_upload(upload_staging, dev_in, cmd, ctx->device(), opt, DType::Float32)
              && op->record(dev_in, dev_out, cmd)
              && record_staging_download(dev_out, input.rows(), input.columns(), download_staging, cmd, ctx->device(), opt, DType::Float32)
              && submit_wait(cmd, ctx->device()) == 0;
    ctx->command_mutex().unlock();
    TEST_CHECK(ok);

    ActivationBuffer vk_out;
    vk_out.reset(input.rows(), input.columns(), false);
    TEST_CHECK(copy_staging_to_cpu_batch(download_staging, vk_out));
    TEST_CHECK(test_compare_buffer(vk_out, cpu_expected, 1e-3f, tag) == 0);
    return 0;
}

static int run_vulkan_layer_norm_check(const ActivationBuffer& input,
                                       const TensorData& weight,
                                       const TensorData& bias,
                                       float epsilon,
                                       const ActivationBuffer& cpu_expected,
                                       const char* tag)
{
    const VulkanRuntimePtr rt = create_vulkan_runtime();
    TEST_CHECK(static_cast<bool>(rt));
    const std::shared_ptr<VulkanContext> ctx = VulkanContext::acquire(get_default_gpu_index(), rt, OptimizationDefaultFlags);
    TEST_CHECK(static_cast<bool>(ctx));
    const ncnn::Option opt = make_vk_opt(*ctx);

    const std::shared_ptr<LayerNorm_vulkan> op = LayerNorm_vulkan::create(weight, bias, epsilon, ctx, opt);
    TEST_CHECK(static_cast<bool>(op));

    ncnn::VkMat upload_staging;
    ncnn::VkMat download_staging;
    ncnn::VkMat dev_in;
    ncnn::VkMat dev_out;
    TEST_CHECK(fill_staging_upload(input, upload_staging, ctx->staging_allocator()));
    TEST_CHECK(prepare_staging_batch(download_staging, input.rows(), input.columns(), ctx->staging_allocator(), sizeof(float)));

    ncnn::VkCompute cmd(ctx->device());
    ctx->command_mutex().lock();
    bool ok = record_mapped_act_upload(upload_staging, dev_in, cmd, ctx->device(), opt, DType::Float32)
              && op->record(dev_in, dev_out, cmd)
              && record_staging_download(dev_out, input.rows(), input.columns(), download_staging, cmd, ctx->device(), opt, DType::Float32)
              && submit_wait(cmd, ctx->device()) == 0;
    ctx->command_mutex().unlock();
    TEST_CHECK(ok);

    ActivationBuffer vk_out;
    vk_out.reset(input.rows(), input.columns(), false);
    TEST_CHECK(copy_staging_to_cpu_batch(download_staging, vk_out));
    TEST_CHECK(test_compare_buffer(vk_out, cpu_expected, 1e-3f, tag) == 0);
    return 0;
}
#endif

static int test_norm_and_softmax()
{
    const ActivationBuffer input = test_random_buffer(4, 32, -1.5f, 1.5f);
    const TensorData rms_w = test_make_f32_vector(32, 0.5f, 1.5f);
    const TensorData ln_b = test_make_f32_vector(32, -0.3f, 0.3f);

    ActivationBuffer rms_ref;
    ActivationBuffer rms_actual;
    reference_rms_norm(input, rms_w, 1e-5f, 0.0f, rms_ref);
    forward_rms_norm(input, rms_w, 1e-5f, rms_actual, 0.0f);
    TEST_CHECK(test_compare_buffer(rms_actual, rms_ref, 1e-5f, "rms_norm_0") == 0);

    reference_rms_norm(input, rms_w, 1e-5f, 1.0f, rms_ref);
    forward_rms_norm(input, rms_w, 1e-5f, rms_actual, 1.0f);
    TEST_CHECK(test_compare_buffer(rms_actual, rms_ref, 1e-5f, "rms_norm_1") == 0);

    ActivationBuffer ln_ref;
    ActivationBuffer ln_actual;
    reference_layer_norm(input, rms_w, ln_b, 1e-5f, ln_ref);
    forward_layer_norm(input, rms_w, ln_b, 1e-5f, ln_actual);
    TEST_CHECK(test_compare_buffer(ln_actual, ln_ref, 1e-5f, "layer_norm") == 0);

    std::vector<float> logits(2 * 9);
    for (size_t i = 0; i < logits.size(); ++i)
        logits[i] = test_rand_float(-4.0f, 4.0f);
    std::vector<float> softmax_ref(logits.size());
    for (uint32_t r = 0; r < 2; ++r)
    {
        float max_v = logits[r * 9];
        for (uint32_t c = 1; c < 9; ++c)
            max_v = std::max(max_v, logits[r * 9 + c]);
        double sum = 0.0;
        for (uint32_t c = 0; c < 9; ++c)
        {
            const double e = exp(static_cast<double>(logits[r * 9 + c] - max_v));
            softmax_ref[r * 9 + c] = static_cast<float>(e);
            sum += e;
        }
        for (uint32_t c = 0; c < 9; ++c)
            softmax_ref[r * 9 + c] = static_cast<float>(softmax_ref[r * 9 + c] / sum);
    }
    softmax_inplace(logits.data(), 2, 9);
    TEST_CHECK(test_compare_floats(logits.data(), softmax_ref.data(), logits.size(), 1e-5f, "softmax") == 0);

#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() > 0)
    {
        forward_rms_norm(input, rms_w, 1e-5f, rms_actual, 0.0f);
        TEST_CHECK(run_vulkan_rms_norm_check(input, rms_w, 1e-5f, 0.0f, rms_actual, "vk_rms_norm_0") == 0);
        forward_rms_norm(input, rms_w, 1e-5f, rms_actual, 1.0f);
        TEST_CHECK(run_vulkan_rms_norm_check(input, rms_w, 1e-5f, 1.0f, rms_actual, "vk_rms_norm_1") == 0);
        TEST_CHECK(run_vulkan_layer_norm_check(input, rms_w, ln_b, 1e-5f, ln_actual, "vk_layer_norm") == 0);
    }
#endif
    return 0;
}

static int test_router_and_combine()
{
    static const float softmax_logits[8] = {2.0f, 0.5f, -1.0f, 3.0f, -0.5f, 1.5f, 2.5f, 0.0f};
    ExpertDispatchOptions opts;
    opts.expert_count = 4;
    opts.top_k = 2;
    opts.score_function = RouterScoreFunction::Softmax;
    opts.normalization = RouterNormalization::SelectedExperts;
    opts.routed_scaling_factor = 1.5f;

    ExpertDispatchPlan plan;
    TEST_CHECK(static_cast<bool>(forward_router(softmax_logits, 2, opts, plan)));
    TEST_CHECK(plan.assignment_count == 4);
    TEST_CHECK(!plan.batches.empty());
    float row_sums[2] = {0.0f, 0.0f};
    for (size_t bi = 0; bi < plan.batches.size(); ++bi)
    {
        if (bi > 0)
            TEST_CHECK(plan.batches[bi].expert_id > plan.batches[bi - 1].expert_id);
        for (size_t ri = 0; ri < plan.batches[bi].routes.size(); ++ri)
            row_sums[plan.batches[bi].routes[ri].token_index] += plan.batches[bi].routes[ri].weight;
    }
    TEST_CHECK_NEAR(row_sums[0], 1.5f, 1e-5f);
    TEST_CHECK_NEAR(row_sums[1], 1.5f, 1e-5f);

    static const float group_logits[6] = {1.0f, 4.0f, 0.1f, 0.2f, 2.0f, 3.0f};
    static const float bias[6] = {0.0f, -10.0f, 0.0f, 0.0f, 5.0f, 0.0f};
    ExpertDispatchOptions group_opts;
    group_opts.expert_count = 6;
    group_opts.top_k = 2;
    group_opts.group_count = 3;
    group_opts.top_k_groups = 1;
    group_opts.score_function = RouterScoreFunction::Sigmoid;
    group_opts.normalization = RouterNormalization::SelectedExperts;
    group_opts.selection_bias = Span<const float>(bias, 6);
    ExpertDispatchPlan group_plan;
    TEST_CHECK(static_cast<bool>(forward_router(group_logits, 1, group_opts, group_plan)));
    TEST_CHECK(group_plan.batches.size() == 2);
    TEST_CHECK(group_plan.batches[0].expert_id == 4 && group_plan.batches[1].expert_id == 5);

#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() > 0)
    {
        const VulkanRuntimePtr rt = create_vulkan_runtime();
        TEST_CHECK(static_cast<bool>(rt));
        const std::shared_ptr<VulkanContext> ctx = VulkanContext::acquire(get_default_gpu_index(), rt, OptimizationDefaultFlags);
        TEST_CHECK(static_cast<bool>(ctx));
        const std::shared_ptr<MoeCombine_vulkan> combiner = MoeCombine_vulkan::create(ctx);
        TEST_CHECK(static_cast<bool>(combiner));

        const ActivationBuffer expert0 = test_random_buffer(2, 16, -0.5f, 0.5f);
        const ActivationBuffer expert1 = test_random_buffer(1, 16, -0.5f, 0.5f);
        const ActivationBuffer shared = test_random_buffer(2, 16, -0.25f, 0.25f);
        static const ExpertRoute routes0[2] = {{0, 0, 0.6f}, {1, 0, 0.8f}};
        static const ExpertRoute routes1[1] = {{0, 1, 0.4f}};
        MoeCombineInput_vulkan inputs[2];
        inputs[0].host = &expert0;
        inputs[0].routes = Span<const ExpertRoute>(routes0, 2);
        inputs[1].host = &expert1;
        inputs[1].routes = Span<const ExpertRoute>(routes1, 1);

        std::shared_ptr<DeviceTensor_vulkan> out_dev;
        TEST_CHECK(combiner->combine(Span<const MoeCombineInput_vulkan>(inputs, 2),
                                     2,
                                     16,
                                     &shared,
                                     std::shared_ptr<const DeviceTensor_vulkan>(),
                                     out_dev));
        ActivationBuffer vk_out;
        TEST_CHECK(MoeCombine_vulkan::materialize(*out_dev, vk_out));

        ActivationBuffer cpu_ref(2, 16, DType::Float32);
        for (uint32_t c = 0; c < 16; ++c)
        {
            cpu_ref.row(0)[c] = shared.row(0)[c] + 0.6f * expert0.row(0)[c] + 0.4f * expert1.row(0)[c];
            cpu_ref.row(1)[c] = shared.row(1)[c] + 0.8f * expert0.row(1)[c];
        }
        TEST_CHECK(test_compare_buffer(vk_out, cpu_ref, 1e-4f, "vk_moe_combine") == 0);
    }
#endif
    return 0;
}

static int test_standard_attention()
{
    static const AttentionTestCase cases[2] = {
        {4, 2, 8, 0, false, false},
        {4, 2, 8, 2, true, true},
    };
    const uint32_t hidden = 32;
    const ActivationBuffer prefill_in = test_random_buffer(4, hidden, -0.5f, 0.5f);

    for (size_t ci = 0; ci < 2; ++ci)
    {
        const AttentionTestCase& tc = cases[ci];
        WeightStore weights;
        CompiledOperatorTable operators;
        AttentionBlockPlan plan;
        plan.kind = AttentionKind::Standard;
        plan.head_count = tc.head_count;
        plan.kv_head_count = tc.kv_head_count;
        plan.head_dimension = tc.head_dimension;
        plan.rope_head_dimension = tc.head_dimension;
        plan.sliding_window = tc.sliding_window;
        plan.initial_context_length = 16;
        plan.norm_epsilon = 1e-5f;
        plan.rope_theta = 10000.0f;

        const uint32_t q_cols = tc.head_count * tc.head_dimension;
        const uint32_t kv_cols = tc.kv_head_count * tc.head_dimension;
        TEST_CHECK(add_f32_const_vector(weights, "norm", hidden, 1.0f, plan.pre_attention_norm_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "q", q_cols, hidden, plan.query_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "k", kv_cols, hidden, plan.key_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "v", kv_cols, hidden, plan.value_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "o", hidden, q_cols, plan.output_weight) == 0);
        if (tc.qk_norm)
        {
            plan.flags |= AttentionBlockQueryKeyNorm;
            TEST_CHECK(add_f32_const_vector(weights, "qnorm", tc.head_dimension, 1.0f, plan.query_norm_weight) == 0);
            TEST_CHECK(add_f32_const_vector(weights, "knorm", tc.head_dimension, 1.0f, plan.key_norm_weight) == 0);
        }
        if (tc.sink)
        {
            plan.flags |= AttentionBlockSink;
            TEST_CHECK(add_f32_const_vector(weights, "sinks", tc.head_count, 0.1f, plan.sinks) == 0);
        }
        build_rope_plan(plan);
        operators.bind_weight_count(weights.size());

        LayerCache batch_cache;
        AttentionScratch scratch;
        ActivationBuffer batch_out;
        TEST_CHECK(static_cast<bool>(forward_attention(weights,
                                                       operators,
                                                       plan,
                                                       ExecutionBackend::Cpu,
                                                       0,
                                                       batch_cache,
                                                       scratch,
                                                       prefill_in,
                                                       batch_out,
                                                       OptimizationDefaultFlags)));
        TEST_CHECK(batch_out.rows() == 4 && batch_out.columns() == hidden);

        LayerCache step_cache;
        ActivationBuffer prefix_in(3, hidden, DType::Float32);
        std::memcpy(prefix_in.row(0), prefill_in.row(0), 3u * hidden * sizeof(float));
        ActivationBuffer prefix_out;
        TEST_CHECK(static_cast<bool>(forward_attention(weights,
                                                       operators,
                                                       plan,
                                                       ExecutionBackend::Cpu,
                                                       0,
                                                       step_cache,
                                                       scratch,
                                                       prefix_in,
                                                       prefix_out,
                                                       OptimizationDefaultFlags)));
        ActivationBuffer last_in(1, hidden, DType::Float32);
        std::memcpy(last_in.row(0), prefill_in.row(3), hidden * sizeof(float));
        ActivationBuffer last_out;
        TEST_CHECK(static_cast<bool>(forward_attention(weights,
                                                       operators,
                                                       plan,
                                                       ExecutionBackend::Cpu,
                                                       3,
                                                       step_cache,
                                                       scratch,
                                                       last_in,
                                                       last_out,
                                                       OptimizationDefaultFlags)));
        TEST_CHECK(test_compare_floats(last_out.row(0), batch_out.row(3), hidden, 1e-4f, "std_attn_cont") == 0);

        step_cache = LayerCache();
        TEST_CHECK(step_cache.token_count == 0);
        ActivationBuffer replay_out;
        TEST_CHECK(static_cast<bool>(forward_attention(weights,
                                                       operators,
                                                       plan,
                                                       ExecutionBackend::Cpu,
                                                       0,
                                                       step_cache,
                                                       scratch,
                                                       prefill_in,
                                                       replay_out,
                                                       OptimizationDefaultFlags)));
        TEST_CHECK(test_compare_buffer(replay_out, batch_out, 1e-5f, "std_attn_reset") == 0);

#if NCNN_MOE_WITH_VULKAN
        if (ci == 0 && get_gpu_count() > 0)
        {
            const VulkanRuntimePtr rt = create_vulkan_runtime();
            TEST_CHECK(static_cast<bool>(rt));
            std::vector<const TensorData*> qkv_mats;
            qkv_mats.push_back(&weights.at(plan.query_weight));
            qkv_mats.push_back(&weights.at(plan.key_weight));
            qkv_mats.push_back(&weights.at(plan.value_weight));
            std::vector<const TensorData*> qkv_biases(3, nullptr);
            const std::shared_ptr<Linear> qkv_vk = Linear::create_fused(qkv_mats, qkv_biases, get_default_gpu_index(), rt, OptimizationDefaultFlags);
            const std::shared_ptr<Linear> out_vk = Linear::create(weights.at(plan.output_weight), nullptr, get_default_gpu_index(), rt, OptimizationDefaultFlags);
            TEST_CHECK(static_cast<bool>(qkv_vk) && static_cast<bool>(out_vk));

            AttentionConfig_vulkan cfg;
            cfg.hidden_size = hidden;
            cfg.head_count = tc.head_count;
            cfg.kv_head_count = tc.kv_head_count;
            cfg.head_dimension = tc.head_dimension;
            cfg.rope_head_dimension = tc.head_dimension;
            cfg.sliding_window = tc.sliding_window;
            cfg.initial_context_length = 16;
            cfg.norm_epsilon = 1e-5f;
            cfg.rope_theta = 10000.0f;
            cfg.attn_scale = 1.0f / sqrtf(static_cast<float>(tc.head_dimension));
            const std::shared_ptr<Attention_vulkan> attn_vk = Attention_vulkan::create(weights.at(plan.pre_attention_norm_weight),
                                                                                       nullptr,
                                                                                       qkv_vk,
                                                                                       out_vk,
                                                                                       cfg);
            TEST_CHECK(static_cast<bool>(attn_vk));

            LayerCache vk_cache;
            ActivationBuffer vk_prefill;
            TEST_CHECK(attn_vk->forward(0, vk_cache, prefix_in, vk_prefill));
            ActivationBuffer vk_decode;
            TEST_CHECK(attn_vk->forward(3, vk_cache, last_in, vk_decode));
            TEST_CHECK(test_compare_floats(vk_decode.row(0), batch_out.row(3), hidden, 2e-3f, "vk_std_attn") == 0);
        }
#endif
    }

    AttentionBlockPlan mrope_plan;
    mrope_plan.rope_head_dimension = 12;
    mrope_plan.rope_theta = 10000.0f;
    mrope_plan.flags = AttentionBlockMrope;
    mrope_plan.mrope_section[0] = 2;
    mrope_plan.mrope_section[1] = 2;
    mrope_plan.mrope_section[2] = 2;
    build_rope_plan(mrope_plan);
    float cos_buf[6];
    float sin_buf[6];
    prepare_mrope_coefficients(12, 1, 2, 3, mrope_plan, cos_buf, sin_buf);
    for (int i = 0; i < 6; ++i)
        TEST_CHECK_NEAR(cos_buf[i] * cos_buf[i] + sin_buf[i] * sin_buf[i], 1.0f, 1e-5f);
    return 0;
}

static int test_latent_attention()
{
    WeightStore weights;
    CompiledOperatorTable operators;
    AttentionBlockPlan plan;
    plan.kind = AttentionKind::MultiHeadLatent;
    plan.norm_epsilon = 1e-6f;
    plan.head_count = 1;
    plan.kv_head_count = 1;
    plan.head_dimension = 2;
    plan.sliding_window = 4;
    plan.initial_context_length = 16;
    plan.query_lora_rank = 1;
    plan.rope_head_dimension = 2;
    plan.output_lora_rank = 1;
    plan.output_group_count = 1;

    TEST_CHECK(add_f32_const_vector(weights, "mla_norm", 2, 1.0f, plan.pre_attention_norm_weight) == 0);
    TEST_CHECK(add_f32_weight(weights, "mla_qa", 1, 2, plan.query_a_weight) == 0);
    TEST_CHECK(add_f32_const_vector(weights, "mla_qnorm", 1, 1.0f, plan.query_norm_weight) == 0);
    TEST_CHECK(add_f32_weight(weights, "mla_qb", 2, 1, plan.query_b_weight) == 0);
    TEST_CHECK(add_f32_weight(weights, "mla_kv", 2, 2, plan.key_value_weight) == 0);
    TEST_CHECK(add_f32_const_vector(weights, "mla_kvnorm", 2, 1.0f, plan.key_value_norm_weight) == 0);
    TEST_CHECK(add_f32_const_vector(weights, "mla_sink", 1, 0.0f, plan.sinks) == 0);
    TEST_CHECK(add_f32_weight(weights, "mla_oa", 1, 2, plan.output_a_weight) == 0);
    TEST_CHECK(add_f32_weight(weights, "mla_ob", 2, 1, plan.output_b_weight) == 0);
    operators.bind_weight_count(weights.size());

    const ActivationBuffer input = test_random_buffer(3, 2, -0.5f, 0.5f);
    LayerCache batch_cache;
    AttentionScratch scratch;
    ActivationBuffer batch_out;
    TEST_CHECK(static_cast<bool>(forward_latent_attention(weights,
                                                          operators,
                                                          plan,
                                                          ExecutionBackend::Cpu,
                                                          0,
                                                          batch_cache,
                                                          scratch,
                                                          input,
                                                          batch_out,
                                                          OptimizationDefaultFlags)));
    TEST_CHECK(batch_cache.latent_token_count == 3);

    LayerCache step_cache;
    ActivationBuffer row0(2, 2, DType::Float32);
    std::memcpy(row0.row(0), input.row(0), 4 * sizeof(float));
    ActivationBuffer step_out;
    TEST_CHECK(static_cast<bool>(forward_latent_attention(weights,
                                                          operators,
                                                          plan,
                                                          ExecutionBackend::Cpu,
                                                          0,
                                                          step_cache,
                                                          scratch,
                                                          row0,
                                                          step_out,
                                                          OptimizationDefaultFlags)));
    ActivationBuffer row2(1, 2, DType::Float32);
    std::memcpy(row2.row(0), input.row(2), 2 * sizeof(float));
    ActivationBuffer last_out;
    TEST_CHECK(static_cast<bool>(forward_latent_attention(weights,
                                                          operators,
                                                          plan,
                                                          ExecutionBackend::Cpu,
                                                          2,
                                                          step_cache,
                                                          scratch,
                                                          row2,
                                                          last_out,
                                                          OptimizationDefaultFlags)));
    TEST_CHECK(test_compare_floats(last_out.row(0), batch_out.row(2), 2, 1e-4f, "mla_cont") == 0);

    LayerCache tx_cache[1];
    tx_cache[0] = step_cache;
    begin_latent_cache_transaction(Span<LayerCache>(tx_cache, 1));
    ActivationBuffer rollback_in = test_random_buffer(2, 2, -0.5f, 0.5f);
    ActivationBuffer rollback_out;
    TEST_CHECK(static_cast<bool>(forward_latent_attention(weights,
                                                          operators,
                                                          plan,
                                                          ExecutionBackend::Cpu,
                                                          3,
                                                          tx_cache[0],
                                                          scratch,
                                                          rollback_in,
                                                          rollback_out,
                                                          OptimizationDefaultFlags)));
    TEST_CHECK(static_cast<bool>(finish_latent_cache_transaction(Span<LayerCache>(tx_cache, 1), 0)));
    TEST_CHECK(tx_cache[0].latent_token_count == 3);

    LayerCache batch_pair[2];
    LayerCache* batch_ptrs[2] = {&batch_pair[0], &batch_pair[1]};
    uint64_t positions[2] = {0, 0};
    ActivationBuffer pair_out;
    TEST_CHECK(static_cast<bool>(forward_latent_batch(weights,
                                                      operators,
                                                      plan,
                                                      ExecutionBackend::Cpu,
                                                      Span<const uint64_t>(positions, 2),
                                                      Span<LayerCache* const>(batch_ptrs, 2),
                                                      scratch,
                                                      row0,
                                                      pair_out,
                                                      OptimizationDefaultFlags)));
    TEST_CHECK(batch_pair[0].latent_token_count == 1 && batch_pair[1].latent_token_count == 1);
    return 0;
}

static int test_gated_delta_and_mamba2()
{
    {
        WeightStore weights;
        CompiledOperatorTable operators;
        AttentionBlockPlan plan;
        plan.kind = AttentionKind::GatedDeltaNet;
        plan.head_count = 1;
        plan.kv_head_count = 1;
        plan.head_dimension = 2;
        plan.value_head_dimension = 2;
        plan.convolution_kernel_size = 2;
        plan.norm_weight_offset = 1.0f;
        TEST_CHECK(add_f32_const_vector(weights, "gdn_norm", 2, 0.0f, plan.pre_attention_norm_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "gdn_qkv", 6, 2, plan.delta_qkv_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "gdn_z", 2, 2, plan.delta_z_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "gdn_b", 1, 2, plan.delta_beta_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "gdn_a", 1, 2, plan.delta_alpha_weight) == 0);
        TensorData conv = test_make_f32_tensor(6, 2, -0.5f, 0.5f);
        conv.shape = {6, 1, 2};
        const Result<TensorHandle> hconv = weights.add("gdn_conv", std::move(conv));
        TEST_CHECK(static_cast<bool>(hconv));
        plan.delta_convolution_weight = hconv.value();
        TEST_CHECK(add_f32_const_vector(weights, "gdn_tb", 1, 0.1f, plan.delta_time_bias) == 0);
        TEST_CHECK(add_f32_const_vector(weights, "gdn_dl", 1, -0.2f, plan.delta_decay_log) == 0);
        TEST_CHECK(add_f32_const_vector(weights, "gdn_dnorm", 2, 1.0f, plan.delta_norm_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "gdn_out", 2, 2, plan.output_weight) == 0);
        operators.bind_weight_count(weights.size());

        const ActivationBuffer input = test_random_buffer(3, 2, -0.5f, 0.5f);
        LayerCache prefill_cache;
        GatedDeltaScratch scratch;
        ActivationBuffer prefill_out;
        TEST_CHECK(static_cast<bool>(forward_gated_delta(weights,
                                                         operators,
                                                         plan,
                                                         ExecutionBackend::Cpu,
                                                         prefill_cache,
                                                         scratch,
                                                         input,
                                                         prefill_out,
                                                         OptimizationDefaultFlags)));

        LayerCache step_cache;
        for (size_t r = 0; r < 3; ++r)
        {
            ActivationBuffer step_in(1, 2, DType::Float32);
            std::memcpy(step_in.row(0), input.row(r), 2 * sizeof(float));
            ActivationBuffer step_out;
            TEST_CHECK(static_cast<bool>(forward_gated_delta(weights,
                                                             operators,
                                                             plan,
                                                             ExecutionBackend::Cpu,
                                                             step_cache,
                                                             scratch,
                                                             step_in,
                                                             step_out,
                                                             OptimizationDefaultFlags)));
            TEST_CHECK(test_compare_floats(step_out.row(0), prefill_out.row(r), 2, 1e-4f, "gdn_step") == 0);
        }

        LayerCache tx_cache[1];
        tx_cache[0] = step_cache;
        TEST_CHECK(static_cast<bool>(begin_state_cache_transaction(Span<LayerCache>(tx_cache, 1), 1)));
        ActivationBuffer roll_in = test_random_buffer(1, 2, -0.5f, 0.5f);
        ActivationBuffer roll_out;
        TEST_CHECK(static_cast<bool>(forward_gated_delta(weights,
                                                         operators,
                                                         plan,
                                                         ExecutionBackend::Cpu,
                                                         tx_cache[0],
                                                         scratch,
                                                         roll_in,
                                                         roll_out,
                                                         OptimizationDefaultFlags)));
        TEST_CHECK(static_cast<bool>(finish_state_cache_transaction(Span<LayerCache>(tx_cache, 1), 0)));
        TEST_CHECK(tx_cache[0].recurrent_tokens == 3);
    }

    {
        WeightStore weights;
        CompiledOperatorTable operators;
        AttentionBlockPlan plan;
        plan.kind = AttentionKind::Mamba2;
        plan.head_count = 2;
        plan.kv_head_count = 1;
        plan.head_dimension = 4;
        plan.value_head_dimension = 4;
        plan.convolution_kernel_size = 2;
        plan.norm_epsilon = 1e-5f;
        const Mamba2PlanSize sz = mamba2_plan_size(plan);
        const uint32_t hidden = 8;

        TEST_CHECK(add_f32_const_vector(weights, "m2_norm", hidden, 1.0f, plan.pre_attention_norm_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "m2_in", sz.in_proj_rows, hidden, plan.mamba_in_proj_weight) == 0);
        TensorData conv = test_make_f32_tensor(sz.conv, 2, -0.4f, 0.4f);
        conv.shape = {sz.conv, 1, 2};
        const Result<TensorHandle> hconv = weights.add("m2_conv", std::move(conv));
        TEST_CHECK(static_cast<bool>(hconv));
        plan.mamba_conv_weight = hconv.value();
        TEST_CHECK(add_f32_const_vector(weights, "m2_cb", sz.conv, 0.0f, plan.mamba_conv_bias) == 0);
        TEST_CHECK(add_f32_const_vector(weights, "m2_a", plan.head_count, -0.5f, plan.mamba_a_log) == 0);
        TEST_CHECK(add_f32_const_vector(weights, "m2_d", plan.head_count, 0.5f, plan.mamba_d) == 0);
        TEST_CHECK(add_f32_const_vector(weights, "m2_dt", plan.head_count, -1.0f, plan.mamba_dt_bias) == 0);
        TEST_CHECK(add_f32_const_vector(weights, "m2_ynorm", sz.inner, 1.0f, plan.mamba_norm_weight) == 0);
        TEST_CHECK(add_f32_weight(weights, "m2_out", hidden, sz.inner, plan.output_weight) == 0);
        operators.bind_weight_count(weights.size());

        const ActivationBuffer input = test_random_buffer(3, hidden, -0.5f, 0.5f);
        LayerCache prefill_cache;
        Mamba2Scratch scratch;
        ActivationBuffer prefill_out;
        TEST_CHECK(static_cast<bool>(forward_mamba2(weights,
                                                    operators,
                                                    plan,
                                                    ExecutionBackend::Cpu,
                                                    prefill_cache,
                                                    scratch,
                                                    input,
                                                    prefill_out,
                                                    OptimizationDefaultFlags)));

        LayerCache step_cache;
        for (size_t r = 0; r < 3; ++r)
        {
            ActivationBuffer step_in(1, hidden, DType::Float32);
            std::memcpy(step_in.row(0), input.row(r), hidden * sizeof(float));
            ActivationBuffer step_out;
            TEST_CHECK(static_cast<bool>(forward_mamba2(weights,
                                                        operators,
                                                        plan,
                                                        ExecutionBackend::Cpu,
                                                        step_cache,
                                                        scratch,
                                                        step_in,
                                                        step_out,
                                                        OptimizationDefaultFlags)));
            TEST_CHECK(test_compare_floats(step_out.row(0), prefill_out.row(r), hidden, 1e-4f, "mamba2_step") == 0);
        }

#if NCNN_MOE_WITH_VULKAN
        if (get_gpu_count() > 0)
        {
            const VulkanRuntimePtr rt = create_vulkan_runtime();
            TEST_CHECK(static_cast<bool>(rt));
            const std::shared_ptr<Linear> in_vk = Linear::create(weights.at(plan.mamba_in_proj_weight),
                                                                 nullptr,
                                                                 get_default_gpu_index(),
                                                                 rt,
                                                                 OptimizationDefaultFlags);
            const std::shared_ptr<Linear> out_vk = Linear::create(weights.at(plan.output_weight),
                                                                  nullptr,
                                                                  get_default_gpu_index(),
                                                                  rt,
                                                                  OptimizationDefaultFlags);
            TEST_CHECK(static_cast<bool>(in_vk) && static_cast<bool>(out_vk));
            const std::shared_ptr<Mamba2_vulkan> mamba_vk = Mamba2_vulkan::create(std::shared_ptr<Bfloat16Linear_vulkan>(),
                                                                                  std::shared_ptr<Bfloat16Linear_vulkan>(),
                                                                                  in_vk,
                                                                                  out_vk,
                                                                                  std::shared_ptr<QnkLinear_vulkan>(),
                                                                                  std::shared_ptr<QnkLinear_vulkan>(),
                                                                                  std::shared_ptr<Float8Linear_vulkan>(),
                                                                                  std::shared_ptr<Float8Linear_vulkan>(),
                                                                                  weights.at(plan.mamba_conv_weight),
                                                                                  &weights.at(plan.mamba_conv_bias),
                                                                                  weights.at(plan.mamba_a_log),
                                                                                  weights.at(plan.mamba_d),
                                                                                  weights.at(plan.mamba_dt_bias),
                                                                                  weights.at(plan.mamba_norm_weight),
                                                                                  plan.head_count,
                                                                                  plan.kv_head_count,
                                                                                  plan.head_dimension,
                                                                                  plan.value_head_dimension,
                                                                                  plan.convolution_kernel_size,
                                                                                  plan.norm_epsilon,
                                                                                  plan.mamba_dt_min,
                                                                                  plan.mamba_dt_max,
                                                                                  get_default_gpu_index(),
                                                                                  rt,
                                                                                  OptimizationDefaultFlags);
            TEST_CHECK(static_cast<bool>(mamba_vk));
            ActivationBuffer norm_in;
            forward_rms_norm(input, weights.at(plan.pre_attention_norm_weight), plan.norm_epsilon, norm_in, 0.0f);
            LayerCache vk_cache;
            ActivationBuffer vk_out;
            TEST_CHECK(mamba_vk->forward(norm_in, vk_cache, vk_out, false));
            add_batch_inplace(vk_out, input);
            TEST_CHECK(test_compare_buffer(vk_out, prefill_out, 2e-3f, "vk_mamba2") == 0);
        }
#endif
    }
    return 0;
}

static int test_gated_residual_and_hyper_connection()
{
    ActivationBuffer expand_buf(1, 2, DType::Float32);
    expand_buf.row(0)[0] = 1.0f;
    expand_buf.row(0)[1] = -2.0f;
    ActivationBuffer expand_scratch;
    hyper_connection_expand(expand_buf, 3, expand_scratch);
    TEST_CHECK(expand_buf.rows() == 1 && expand_buf.columns() == 6);
    TEST_CHECK_NEAR(expand_buf.row(0)[0], 1.0f, 1e-6f);
    TEST_CHECK_NEAR(expand_buf.row(0)[4], 1.0f, 1e-6f);
    TEST_CHECK_NEAR(expand_buf.row(0)[5], -2.0f, 1e-6f);

    ActivationBuffer hc_in(1, 2, DType::Float32);
    hc_in.row(0)[0] = 2.0f;
    hc_in.row(0)[1] = 4.0f;
    TensorData hc_fn;
    hc_fn.dtype = DType::Float32;
    hc_fn.shape = {8, 2};
    hc_fn.float32_data.assign(16, 0.0f);
    TensorData hc_base;
    hc_base.dtype = DType::Float32;
    hc_base.shape = {8};
    hc_base.float32_data.assign(8, 0.0f);
    TensorData hc_scale;
    hc_scale.dtype = DType::Float32;
    hc_scale.shape = {3};
    hc_scale.float32_data.assign(3, 0.0f);

    HyperConnectionMix hc_mix;
    HyperConnectionScratch hc_scratch;
    TEST_CHECK(static_cast<bool>(hc_pre(hc_in, hc_fn, hc_scale, hc_base, 2, 2, 1e-6f, 1e-6f, hc_mix, hc_scratch, OptimizationDefaultFlags)));
    TEST_CHECK(hc_mix.reduced.rows() == 1 && hc_mix.reduced.columns() == 1);
    TEST_CHECK_NEAR(hc_mix.reduced.row(0)[0], 3.0f, 1e-4f);

    ActivationBuffer hc_branch(1, 1, DType::Float32);
    hc_branch.row(0)[0] = 1.0f;
    ActivationBuffer hc_post_out;
    TEST_CHECK(static_cast<bool>(hc_post(hc_branch, hc_in, hc_mix, 2, hc_post_out)));
    TEST_CHECK(hc_post_out.rows() == 1 && hc_post_out.columns() == 2);

    TensorData head_fn;
    head_fn.dtype = DType::Float32;
    head_fn.shape = {2, 2};
    head_fn.float32_data.assign(4, 0.0f);
    TensorData head_scale;
    head_scale.dtype = DType::Float32;
    head_scale.shape = {1};
    head_scale.float32_data.assign(1, 0.0f);
    TensorData head_base;
    head_base.dtype = DType::Float32;
    head_base.shape = {2};
    head_base.float32_data.assign(2, 0.0f);
    ActivationBuffer hc_head_out;
    TEST_CHECK(static_cast<bool>(hc_head(hc_post_out, head_fn, head_scale, head_base, 2, 1e-6f, 1e-6f, hc_head_out, hc_scratch, OptimizationDefaultFlags)));
    TEST_CHECK(hc_head_out.rows() == 1 && hc_head_out.columns() == 1);

    WeightStore weights;
    CompiledOperatorTable operators;
    MoeModelDescriptor desc;
    desc.hyper_connection_multiplier = 2;
    desc.hidden_size = 2;
    desc.norm_epsilon = 1e-6f;
    desc.norm_weight_offset = 1.0f;
    GatedResidualPlan gr_plan;
    const Result<TensorHandle> hgr_norm = weights.add("gr_norm", test_make_bf16_vector(4, 0.0f, 0.0f));
    TEST_CHECK(static_cast<bool>(hgr_norm));
    gr_plan.norm_weight = hgr_norm.value();
    TEST_CHECK(add_f32_const_vector(weights, "gr_down", 4, 0.0f, gr_plan.mix_down_weight) == 0);
    weights.at_mutable(gr_plan.mix_down_weight).shape = {1, 4};
    TEST_CHECK(add_f32_const_vector(weights, "gr_up", 4, 0.0f, gr_plan.mix_up_weight) == 0);
    weights.at_mutable(gr_plan.mix_up_weight).shape = {4, 1};
    TEST_CHECK(add_f32_const_vector(weights, "gr_inj", 8, 0.0f, gr_plan.inject_weight) == 0);
    weights.at_mutable(gr_plan.inject_weight).shape = {2, 4};
    operators.bind_weight_count(weights.size());

    ActivationBuffer gr_in(1, 4, DType::Float32);
    gr_in.row(0)[0] = 1.0f;
    gr_in.row(0)[1] = 2.0f;
    gr_in.row(0)[2] = 3.0f;
    gr_in.row(0)[3] = 4.0f;
    HyperConnectionMix gr_mix;
    HyperConnectionScratch gr_scratch;
    TEST_CHECK(static_cast<bool>(gr_pre(gr_in, weights, operators, gr_plan, desc, gr_mix, gr_scratch, 0)));
    ActivationBuffer gr_branch(1, 2, DType::Float32);
    gr_branch.row(0)[0] = 10.0f;
    gr_branch.row(0)[1] = 20.0f;
    ActivationBuffer gr_post_out;
    TEST_CHECK(static_cast<bool>(gr_post(gr_branch, gr_in, gr_mix, 2, gr_post_out)));
    TEST_CHECK_NEAR(gr_post_out.row(0)[0], 11.0f, 1e-5f);
    TEST_CHECK_NEAR(gr_post_out.row(0)[1], 22.0f, 1e-5f);
    TEST_CHECK_NEAR(gr_post_out.row(0)[2], 13.0f, 1e-5f);
    TEST_CHECK_NEAR(gr_post_out.row(0)[3], 24.0f, 1e-5f);
    ActivationBuffer gr_head_out;
    TEST_CHECK(static_cast<bool>(gr_head(gr_in, weights, operators, gr_plan, desc, gr_head_out, gr_scratch, 0)));
    TEST_CHECK(gr_head_out.rows() == 1 && gr_head_out.columns() == 2);
    return 0;
}

static int test_qsa_cache_growth()
{
#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() == 0)
        return 0;
    const auto runtime = create_vulkan_runtime();
    const auto device = get_default_gpu_index();
    const auto ctx = VulkanContext::acquire(device, runtime, OptimizationDefaultFlags);
    TEST_CHECK(ctx);
    const auto& info = ctx->device()->info;
    const uint32_t ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if (info.subgroup_size() != 32 || (info.support_subgroup_ops() & ops) != ops)
        return 0;

    // Odd KV width forces FP32 words for both variants. The 32-column raw
    // index changes packing independently and pooling starts at token 12.
    CompiledModel model;
    auto& weights = model.weights;
    const auto weight = [&](uint32_t rows, uint32_t columns) {
        auto tensor = rows ? test_make_bf16_tensor(rows, columns) : test_make_bf16_vector(columns, 0.8f, 1.2f);
        return weights.add("qsa_" + std::to_string(weights.size()), std::move(tensor)).value();
    };
    AttentionBlockPlan plan;
    plan.kind = AttentionKind::Standard;
    plan.flags = AttentionBlockQsa;
    plan.head_count = 4;
    plan.kv_head_count = 1;
    plan.head_dimension = 33;
    plan.rope_head_dimension = 32;
    plan.index_head_count = 2;
    plan.index_head_dimension = 32;
    plan.index_top_k = 2;
    plan.compression_ratio = 4;
    plan.query_weight = weight(132, 128);
    plan.key_weight = weight(33, 128);
    plan.value_weight = weight(33, 128);
    plan.qsa_query_key_weight = weight(96, 128);
    plan.output_weight = weight(128, 132);
    plan.query_norm_weight = weight(0, 33);
    plan.key_norm_weight = weight(0, 33);
    plan.qsa_query_norm_weight = weight(0, 32);
    plan.qsa_key_norm_weight = weight(0, 32);

    const auto fp32 = QsaAttention_vulkan::create(weights, plan, device, runtime, OptimizationDefaultFlags);
    plan.kv_cache_dtype = DType::BFloat16;
    const auto bf16 = QsaAttention_vulkan::create(weights, plan, device, runtime, OptimizationDefaultFlags);
    TEST_CHECK(fp32 && bf16);

    // Keep the FP32 path dynamic and bind the BF16-cache variant to the
    // actual gated-layer layout, including the later router/bank intervals.
    model.descriptor.hidden_size = 128;
    model.net.layer_plans.resize(1);
    auto& layer_plan = model.net.layer_plans.front();
    layer_plan.vulkan_device_index = device;
    layer_plan.attention = plan;
    layer_plan.attention.vulkan_attention_operator = model.operators.allocate();
    model.operators.at_mutable(layer_plan.attention.vulkan_attention_operator).qsa_attention = bf16;
    layer_plan.moe.top_k = 2;
    layer_plan.moe.experts.resize(4);
    layer_plan.moe.experts.front().down_weight = weight(128, 48);
    std::vector<VkWorkspacePlan> plans;
    for (uint32_t rows : {63u, 64u, 65u, 68u})
    {
        TEST_CHECK(VkWorkspacePlan::create_moe(model, rows, plans) != 0);
        const auto& slices = plans[0].slices;
        TEST_CHECK(slices[static_cast<size_t>(VkWorkspace::Routes)].bytes);
        TEST_CHECK(bool(slices[static_cast<size_t>(VkWorkspace::ExpertOutputs)].bytes) == (rows != 65));
    }
    // Admission precedes bank creation. A 65-row plan must cover the
    // two simultaneous 64-row recordings and the unbound alternative.
    model.vulkan_runtime = runtime;
    model.gated_residual_chain = true;
    model.opt.optimization_flags |= OptimizationVulkanPackedSubmission;
    model.descriptor.hyper_connection_multiplier = 4;
    model.descriptor.vocabulary_size = 32768;
    layer_plan.attention_gated_residual.mix_down_weight = weight(4, 512);
    layer_plan.ffn_gated_residual.mix_down_weight = weight(4, 512);
    for (LayerKind kind : {LayerKind::Attention, LayerKind::Router, LayerKind::ExpertGroup, LayerKind::Combine, LayerKind::LmHead})
    {
        Layer node;
        node.id = static_cast<LayerId>(model.net.layers.size());
        node.kind = kind;
        node.plan_index = 0;
        node.backend = ExecutionBackend::Vulkan;
        node.backend_mask = ExecutionBackendVulkan;
        model.net.layers.push_back(node);
        model.net.order.push_back(node.id);
    }
    Blob logits;
    logits.producer = model.net.order.back();
    logits.shape = {0, model.descriptor.vocabulary_size};
    model.net.blobs.push_back(logits);
    const auto last = plan_model_graph_memory(model, 65, 1, 512);
    const auto all = plan_model_graph_memory(model, 65, 1, 512, 0, PrefillMode::AllLogits);
    TEST_CHECK(last && all && last.value().packed.logits_rows == 1 && all.value().packed.logits_rows == 65);
    const auto& b = last.value().packed;
    TEST_CHECK(b.fixed_bytes >= 2 * VkWorkspacePlan::create_moe(model, 64, plans));
    TEST_CHECK(b.fallback_bytes && b.dynamic_bytes && last.value().prefill.devices.size() == 1);
    TEST_CHECK(last.value().prefill.devices.front().peak_size == std::max(b.fixed_bytes + b.dynamic_bytes, b.fallback_bytes));
    TEST_CHECK(all.value().prefill.devices.front().peak_size > last.value().prefill.devices.front().peak_size);

    const auto budget = std::make_shared<SnapshotBudget>();
    const uint64_t page = 4096;
    const uint64_t charge = 5 * page - 1;
    const MemoryId id{0, MemoryRole::Qsa, false};
    QsaCacheSnapshot images[2];
    std::weak_ptr<QsaCache_vulkan> snapshot_sources[2];
    std::vector<uint8_t> expected[2];
    LayerCache cache[2];
    for (uint32_t rows : {8u, 4u, 4u, 2u, 1u, 16u})
    {
        const auto input = test_random_buffer(rows, 128);
        const auto reserved = VkWorkspacePlan::create_moe(model, rows, plans);
        TEST_CHECK(plans.size() == 1 && reserved >= plans[0].bytes && reserved % page == 0);
        const auto& slices = plans[0].slices;
        const auto& routes = slices[static_cast<size_t>(VkWorkspace::Routes)];
        const auto& intermediate = slices[static_cast<size_t>(VkWorkspace::ExpertIntermediate)];
        const auto& outputs = slices[static_cast<size_t>(VkWorkspace::ExpertOutputs)];
        TEST_CHECK(routes.w == 5 && routes.h == static_cast<int>(rows));
        TEST_CHECK(intermediate.w == 48 && outputs.w == 128);
        TEST_CHECK(intermediate.h == static_cast<int>(2 * rows) && outputs.h == intermediate.h);
        TEST_CHECK(routes.last == outputs.last && intermediate.last == outputs.first);
        bool reused = false;
        for (const auto& x : slices)
        {
            if (!x.bytes) continue;
            TEST_CHECK(x.offset % plans[0].alignment == 0 && x.offset + x.bytes <= plans[0].bytes);
            for (const auto& y : slices)
            {
                if (!y.bytes || &x == &y || x.offset >= y.offset + y.bytes || y.offset >= x.offset + x.bytes) continue;
                TEST_CHECK(x.first > y.last || y.first > x.last);
                reused = true;
            }
        }
        TEST_CHECK(reused);
        VkWorkspace scratch;
        TEST_CHECK(plans[0].bind(scratch, ctx->blob_allocator()) && scratch.usage.bound_bytes <= reserved);
        ActivationBuffer output[2];
        for (int i = 0; i < 2; ++i)
        {
            const auto& op = i == 0 ? fp32 : bf16;
            const auto& opt = op->option();
            ncnn::VkMat upload, download, in, out;
            TEST_CHECK(fill_staging_upload(input, upload, ctx->staging_allocator()));
            TEST_CHECK(prepare_staging_batch(download, rows, 128, ctx->staging_allocator(), sizeof(float)));
            QsaAttentionWork_vulkan work;
            ncnn::VkCompute cmd(ctx->device());
            const auto previous = cache[i].qsa_device_state;
            const bool verify = cache[i].token_count == 12;
            Span<LayerCache> layer(&cache[i], 1);
            if (verify)
                TEST_CHECK(begin_state_cache_transaction(layer, 4));
            ctx->command_mutex().lock();
            const bool ok = record_mapped_act_upload(upload, in, cmd, ctx->device(), opt, DType::Float32)
                            && op->record_forward(in, cache[i], cache[i].token_count, out, cmd, work, {}, i ? &scratch : nullptr)
                            && record_staging_download(out, rows, 128, download, cmd, ctx->device(), opt, DType::Float32)
                            && submit_wait(cmd, ctx->device()) == 0;
            ctx->command_mutex().unlock();
            TEST_CHECK(ok);
            // A grouped bank can reuse private attention scratch after
            // the download fence, before publishing the next cache state.
            work.release_scratch();
            TEST_CHECK(cache[i].qsa_device_state == previous && work.commit());
            const auto& state = *cache[i].qsa_device_state;
            TEST_CHECK(state.keys.w == 33 && state.index_raw.w == (i == 0 ? 32 : 16));
            auto shape = plan;
            shape.kv_cache_dtype = i == 0 ? DType::Float32 : DType::BFloat16;
            if (verify)
            {
                // Two accepted rows, two rolled back, then overwritten in place.
                TEST_CHECK(!QsaCacheSnapshot::capture(cache[i], shape, id, budget, page, UINT64_MAX));
                TEST_CHECK(finish_state_cache_transaction(layer, 2));
                TEST_CHECK(cache[i].token_count == 14 && state.pooled_blocks == 3);
            }
            if (cache[i].token_count == 12)
            {
                snapshot_sources[i] = cache[i].qsa_device_state;
                TEST_CHECK(!QsaCacheSnapshot::capture(cache[i], shape, id, budget, page, (i + 1) * charge - 1));
                auto copy = QsaCacheSnapshot::capture(cache[i], shape, id, budget, page, 2 * charge);
                TEST_CHECK(copy);
                images[i] = std::move(copy).value();
                const auto& image = images[i];
                TEST_CHECK(budget->live_bytes == (i + 1) * charge && image.layout.padded_bytes == page * 4);
                TEST_CHECK(reinterpret_cast<uintptr_t>(image.data.get()) % page == 0);
                TEST_CHECK(image.is_io_aligned(65536, page, 65536, 512));
                auto shifted = image;
                shifted.data = std::shared_ptr<const uint8_t>(image.data, image.data.get() + 1);
                TEST_CHECK(!shifted.is_io_aligned(0, page, page, page));
                TEST_CHECK(!image.is_io_aligned(4096, page, 65536, 512));
                TEST_CHECK(!image.is_io_aligned(0, page, page, 65536));
                TEST_CHECK(!image.is_io_aligned(0, 0, page, page));
                TEST_CHECK(!image.is_io_aligned(UINT64_MAX - page + 1, page, page, page));
                TEST_CHECK(image.tokens == 12 && image.pooled_blocks == 3);
                TEST_CHECK(image.layout.index_raw.bytes == (i == 0 ? 1536 : 768));
                for (const auto range : {image.layout.keys, image.layout.values, image.layout.index_raw, image.layout.pooled_keys})
                {
                    const uint8_t* start = image.data.get() + range.offset;
                    TEST_CHECK(std::any_of(start, start + range.bytes, [](uint8_t byte) { return byte != 0; }));
                    TEST_CHECK(std::all_of(start + range.bytes, start + page, [](uint8_t byte) { return byte == 0; }));
                }
                expected[i].assign(image.data.get(), image.data.get() + image.layout.padded_bytes);
            }
            TEST_CHECK(state.pooled_blocks == (cache[i].token_count < 12 ? 0 : cache[i].token_count / 4));
            output[i].reset(rows, 128, false);
            TEST_CHECK(copy_staging_to_cpu_batch(download, output[i]));
        }
        TEST_CHECK(test_compare_buffer(output[0], output[1], 1e-3f, "QSA odd-width KV") == 0);
    }
    TEST_CHECK(cache[0].token_count == 33 && cache[1].capacity_tokens == 64);
    TEST_CHECK(budget->live_bytes == 2 * charge && budget->peak_bytes == budget->live_bytes);
    TEST_CHECK(!QsaCacheSnapshot::capture(cache[1], plan, id, budget, page, 2 * charge));
    for (int i = 0; i < 2; ++i)
    {
        TEST_CHECK(snapshot_sources[i].expired());
        std::weak_ptr<QsaCache_vulkan> previous = cache[i].qsa_device_state;
        cache[i].qsa_device_state->rollback(4);
        cache[i] = LayerCache{};
        TEST_CHECK(previous.expired());
        auto pending = images[i];
        images[i] = {};
        TEST_CHECK(budget->live_bytes == (2 - i) * charge);
        bool intact = false;
        std::thread writer([&]() {
            intact = pending.is_io_aligned(0, page, page, page)
                     && std::equal(expected[i].begin(), expected[i].end(), pending.data.get());
            pending = {};
        });
        writer.join();
        TEST_CHECK(intact && budget->live_bytes == (1 - i) * charge);
    }
#endif
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    ncnn::moe::test_srand(7767517);
    return 0
           || ncnn::moe::test_norm_and_softmax()
           || ncnn::moe::test_router_and_combine()
           || ncnn::moe::test_standard_attention()
           || ncnn::moe::test_latent_attention()
           || ncnn::moe::test_gated_delta_and_mamba2()
           || ncnn::moe::test_gated_residual_and_hyper_connection()
           || ncnn::moe::test_qsa_cache_growth();
}
