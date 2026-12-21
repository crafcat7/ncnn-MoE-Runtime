#include "testutil.h"

#include "engine/expert.h"
#include "engine/sessionstate.h"
#include "graph/compiledmodel.h"
#include "graph/layerplan.h"
#include "kernels/activation.h"
#include "kernels/bfloat16.h"
#include "kernels/float8.h"
#include "kernels/int4.h"
#include "kernels/mxfp4.h"
#include "kernels/ops.h"
#include "kernels/qnk.h"
#include "ncnn/moe/option.h"

#if NCNN_MOE_WITH_VULKAN
#include "backends/vulkan/core/context.h"
#include "backends/vulkan/expert/backend.h"
#include "backends/vulkan/expert/bank.h"
#include "backends/vulkan/linear/bf16.h"
#include "backends/vulkan/linear/float8.h"
#include "backends/vulkan/linear/linear.h"
#include "backends/vulkan/linear/mxfp4.h"
#include "backends/vulkan/linear/qnk.h"
#include "graph/router.h"
#include <command.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <math.h>
#include <string>
#include <vector>

namespace ncnn {
namespace moe {

struct LinearShapeCase
{
    size_t input_rows;
    uint32_t out_cols;
    uint32_t in_cols;
    bool has_bias;
};

static float read_bias_value(const TensorData* bias, uint32_t col)
{
    if (!bias)
        return 0.0f;
    if (bias->dtype == DType::Float32)
        return bias->float32_data[col];
    if (bias->dtype == DType::BFloat16)
        return bfloat16_to_float(bias->bfloat16_data[col]);
    return 0.0f;
}

static void reference_linear(const TensorData& matrix,
                             const TensorData* bias,
                             const ActivationBuffer& input,
                             ActivationBuffer& output,
                             ActivationBuffer* l1_output = 0)
{
    const uint32_t out_cols = matrix.shape[0];
    const uint32_t in_cols = matrix.shape[1];
    output.reset(input.rows(), out_cols, true);
    if (l1_output)
        l1_output->reset(input.rows(), out_cols, true);

    std::vector<float> decoded_row(in_cols);
    const uint32_t f8_block = matrix.quantization_group_size != 0 ? matrix.quantization_group_size : 128u;
    const uint32_t f8_scale_cols = (in_cols + f8_block - 1u) / f8_block;

    for (uint32_t r = 0; r < out_cols; ++r)
    {
        if (matrix.dtype == DType::Float32)
        {
            const float* src = matrix.float32_data.data() + static_cast<size_t>(r) * in_cols;
            std::copy(src, src + in_cols, decoded_row.begin());
        }
        else if (matrix.dtype == DType::BFloat16)
        {
            const uint16_t* src = matrix.bfloat16_data.data() + static_cast<size_t>(r) * in_cols;
            for (uint32_t c = 0; c < in_cols; ++c)
                decoded_row[c] = bfloat16_to_float(src[c]);
        }
        else if (matrix.dtype == DType::Int8)
        {
            const int8_t* src = matrix.int8_data.data() + static_cast<size_t>(r) * in_cols;
            const float scale = matrix.quantization_scales[r];
            for (uint32_t c = 0; c < in_cols; ++c)
                decoded_row[c] = static_cast<float>(src[c]) * scale;
        }
        else if (matrix.dtype == DType::Float8E4M3)
        {
            const uint8_t* src = matrix.quantized_data.data() + static_cast<size_t>(r) * in_cols;
            const uint32_t sr = r / f8_block;
            for (uint32_t c = 0; c < in_cols; ++c)
            {
                const float scale = matrix.quantization_scales[static_cast<size_t>(sr) * f8_scale_cols + (c / f8_block)];
                decoded_row[c] = float8_e4m3_to_float(src[c]) * scale;
            }
        }
        else if (matrix.dtype == DType::MxFp4)
        {
            const uint32_t blocks_per_row = in_cols / 32u;
            for (uint32_t b = 0; b < blocks_per_row; ++b)
            {
                const uint8_t* packed = matrix.mxfp4_blocks.data() + (static_cast<size_t>(r) * blocks_per_row + b) * 16u;
                const uint8_t scale = matrix.mxfp4_scales[static_cast<size_t>(r) * blocks_per_row + b];
                mxfp4_dequantize_block(packed, scale, decoded_row.data() + static_cast<size_t>(b) * 32u);
            }
        }
        else if (is_qnk_dtype(matrix.dtype))
        {
            const uint32_t block_size = qnk_block_size(matrix.dtype);
            const size_t block_bytes = qnk_block_bytes(matrix.dtype);
            const uint32_t blocks_per_row = in_cols / block_size;
            for (uint32_t b = 0; b < blocks_per_row; ++b)
            {
                const uint8_t* block_ptr = matrix.quantized_data.data()
                                           + (static_cast<size_t>(r) * blocks_per_row + b) * block_bytes;
                qnk_dequantize_block(matrix.dtype, block_ptr, decoded_row.data() + static_cast<size_t>(b) * block_size);
            }
        }

        const float bval = read_bias_value(bias, r);
        for (size_t t = 0; t < input.rows(); ++t)
        {
            const float* in_row = input.row(t);
            double acc = static_cast<double>(bval);
            double acc_l1 = 0.0;
            for (uint32_t c = 0; c < in_cols; ++c)
            {
                const double prod = static_cast<double>(decoded_row[c]) * static_cast<double>(in_row[c]);
                acc += prod;
                acc_l1 += prod < 0.0 ? -prod : prod;
            }
            output.row(t)[r] = static_cast<float>(acc);
            if (l1_output)
                l1_output->row(t)[r] = static_cast<float>(acc_l1);
        }
    }
}

static float apply_activation(ExpertActivation act, float gate_val, float up_val, float limit)
{
    if (act == ExpertActivation::Relu2)
        return gate_val > 0.0f ? gate_val * gate_val : 0.0f;
    if (act == ExpertActivation::GeluTanh)
        return gelu_tanh(gate_val) * up_val;
    if (act == ExpertActivation::GptOssSwiGlu)
    {
        const float g = limit > 0.0f ? std::min(gate_val, limit) : gate_val;
        const float u = limit > 0.0f ? std::max(-limit, std::min(limit, up_val)) : up_val;
        const float sigmoid = 1.0f / (1.0f + expf(-1.702f * g));
        return (g * sigmoid) * (u + 1.0f);
    }
    const float u = (act == ExpertActivation::DeepSeekSwiGlu && limit > 0.0f)
                        ? std::max(-limit, std::min(limit, up_val))
                        : up_val;
    const float sigmoid = 1.0f / (1.0f + expf(-gate_val));
    return (gate_val * sigmoid) * u;
}

static void reference_expert(const TensorData* gate,
                             const TensorData* gate_bias,
                             const TensorData* up,
                             const TensorData* up_bias,
                             const TensorData& down,
                             const TensorData* down_bias,
                             ExpertActivation activation,
                             float activation_limit,
                             const ActivationBuffer& input,
                             ActivationBuffer& output,
                             bool interleaved = false)
{
    ActivationBuffer gate_out;
    reference_linear(*gate, gate_bias, input, gate_out);
    ActivationBuffer up_out;
    if (up)
        reference_linear(*up, up_bias, input, up_out);

    const uint32_t inter = up ? gate->shape[0] : (activation == ExpertActivation::Relu2 ? gate->shape[0] : gate->shape[0] / 2);
    ActivationBuffer activated(input.rows(), inter, DType::Float32);
    for (size_t t = 0; t < input.rows(); ++t)
    {
        const float* gr = gate_out.row(t);
        float* ar = activated.row(t);
        if (up)
        {
            const float* ur = up_out.row(t);
            for (uint32_t c = 0; c < inter; ++c)
                ar[c] = apply_activation(activation, gr[c], ur[c], activation_limit);
        }
        else if (activation == ExpertActivation::Relu2)
        {
            for (uint32_t c = 0; c < inter; ++c)
                ar[c] = apply_activation(activation, gr[c], 0.0f, activation_limit);
        }
        else if (interleaved)
        {
            for (uint32_t c = 0; c < inter; ++c)
                ar[c] = apply_activation(activation, gr[2u * c], gr[2u * c + 1u], activation_limit);
        }
        else
        {
            for (uint32_t c = 0; c < inter; ++c)
                ar[c] = apply_activation(activation, gr[c], gr[inter + c], activation_limit);
        }
    }
    reference_linear(down, down_bias, activated, output);
}

static int test_linear_f32_bf16()
{
    static const LinearShapeCase cases[4] = {
        {1, 4, 3, true},
        {3, 17, 19, false},
        {1, 32, 64, true},
        {5, 64, 128, true},
    };

#if NCNN_MOE_WITH_VULKAN
    const VulkanRuntimePtr vk_runtime = get_gpu_count() > 0 ? create_vulkan_runtime() : VulkanRuntimePtr();
#endif

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci)
    {
        const LinearShapeCase& sc = cases[ci];
        const ActivationBuffer input = test_random_buffer(sc.input_rows, sc.in_cols, -0.8f, 0.8f);

        const TensorData f32_mat = test_make_f32_tensor(sc.out_cols, sc.in_cols);
        const TensorData f32_bias = test_make_f32_vector(sc.out_cols, -0.2f, 0.2f);
        ActivationBuffer ref_f32;
        reference_linear(f32_mat, sc.has_bias ? &f32_bias : 0, input, ref_f32);

        const ActivationBuffer cpu_f32 = sc.has_bias
                                             ? forward_linear(f32_mat, f32_bias, input, OptimizationDefaultFlags)
                                             : forward_linear(f32_mat, input, OptimizationDefaultFlags);
        TEST_CHECK(test_compare_buffer(cpu_f32, ref_f32, 2e-4f, "cpu_f32") == 0);

        const TensorData bf16_mat = test_make_bf16_tensor(sc.out_cols, sc.in_cols);
        const TensorData bf16_bias = test_make_bf16_vector(sc.out_cols, -0.2f, 0.2f);
        ActivationBuffer ref_bf16;
        reference_linear(bf16_mat, sc.has_bias ? &bf16_bias : 0, input, ref_bf16);

        const ActivationBuffer cpu_bf16 = sc.has_bias
                                              ? forward_linear(bf16_mat, bf16_bias, input, OptimizationDefaultFlags)
                                              : forward_linear(bf16_mat, input, OptimizationDefaultFlags);
        TEST_CHECK(test_compare_buffer(cpu_bf16, ref_bf16, 1e-3f, "cpu_bf16") == 0);

#if NCNN_MOE_WITH_VULKAN
        if (vk_runtime)
        {
            const TensorData* f32_bias_ptr = sc.has_bias ? &f32_bias : 0;
            const std::shared_ptr<Linear> vk_f32 = Linear::create(f32_mat, f32_bias_ptr, automatic_vulkan_device_index,
                                                                  vk_runtime, OptimizationDefaultFlags);
            TEST_CHECK(static_cast<bool>(vk_f32));
            ActivationBuffer vk_f32_out;
            TEST_CHECK(vk_f32->forward(input, vk_f32_out));
            TEST_CHECK(test_compare_buffer(vk_f32_out, ref_f32, 1e-3f, "vk_f32") == 0);

            if (sc.in_cols % 4 == 0)
            {
                const TensorData* bf16_bias_ptr = sc.has_bias ? &bf16_bias : 0;
                const std::shared_ptr<Bfloat16Linear_vulkan> op = Bfloat16Linear_vulkan::create(bf16_mat, bf16_bias_ptr,
                                                                                                automatic_vulkan_device_index,
                                                                                                vk_runtime,
                                                                                                OptimizationDefaultFlags);
                TEST_CHECK(static_cast<bool>(op));
                ActivationBuffer vk_bf16_out;
                TEST_CHECK(op->forward(input, vk_bf16_out));
                TEST_CHECK(test_compare_buffer(vk_bf16_out, ref_bf16, 2e-2f, "vk_bf16") == 0);
            }
        }
#endif
    }
    return 0;
}

static int test_linear_int8_float8()
{
    const TensorData int8_mat = test_make_int8_tensor(32, 64, 0.02f);
    const TensorData int8_bias = test_make_f32_vector(32, -0.1f, 0.1f);
    const ActivationBuffer input_i8 = test_random_buffer(3, 64, -0.8f, 0.8f);

    ActivationBuffer ref_i8;
    reference_linear(int8_mat, &int8_bias, input_i8, ref_i8);
    const ActivationBuffer cpu_i8 = forward_linear(int8_mat, int8_bias, input_i8, OptimizationDefaultFlags);
    TEST_CHECK(test_compare_buffer(cpu_i8, ref_i8, 2e-4f, "cpu_int8") == 0);

    // Zero scales must be rejected by the Vulkan INT8 builder.
    TensorData bad_int8 = int8_mat;
    bad_int8.quantization_scales[0] = 0.0f;
#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() > 0)
    {
        const VulkanRuntimePtr vk_runtime = create_vulkan_runtime();
        uint32_t ic = 0;
        uint32_t oc = 0;
        TEST_CHECK(Bfloat16Linear_vulkan::int8_compatible(int8_mat, ic, oc));
        TEST_CHECK(!Bfloat16Linear_vulkan::int8_compatible(bad_int8, ic, oc));
        TEST_CHECK(!Bfloat16Linear_vulkan::create_int8(bad_int8, 0, automatic_vulkan_device_index, vk_runtime,
                                                       OptimizationDefaultFlags));
        const std::shared_ptr<Bfloat16Linear_vulkan> vk_i8 = Bfloat16Linear_vulkan::create_int8(int8_mat, &int8_bias,
                                                                                                automatic_vulkan_device_index,
                                                                                                vk_runtime,
                                                                                                OptimizationDefaultFlags);
        TEST_CHECK(static_cast<bool>(vk_i8));
        ActivationBuffer vk_i8_out;
        TEST_CHECK(vk_i8->forward(input_i8, vk_i8_out));
        TEST_CHECK(test_compare_buffer(vk_i8_out, ref_i8, 5e-2f, "vk_int8") == 0);
    }
#endif

    // Float8E4M3 linear + Expert SwiGLU
    const TensorData f8_gate = test_make_float8_tensor(128, 128, 128);
    const TensorData f8_up = test_make_float8_tensor(128, 128, 128);
    const TensorData f8_down = test_make_float8_tensor(128, 128, 128);
    const ActivationBuffer input_f8 = test_random_buffer(3, 128, -0.5f, 0.5f);

    ActivationBuffer ref_f8;
    reference_linear(f8_gate, 0, input_f8, ref_f8);
    const ActivationBuffer cpu_f8 = forward_linear(f8_gate, input_f8, OptimizationDefaultFlags);
    TEST_CHECK(test_compare_buffer(cpu_f8, ref_f8, 2e-2f, "cpu_float8") == 0);

    ActivationBuffer cpu_f8_act;
    TEST_CHECK(forward_gate_up_float8(f8_gate, f8_up, input_f8, ExpertActivation::Silu, 0.0f,
                                      cpu_f8_act, OptimizationDefaultFlags));

#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() > 0)
    {
        const VulkanRuntimePtr vk_runtime = create_vulkan_runtime();
        const std::shared_ptr<Float8Linear_vulkan> vk_f8 = Float8Linear_vulkan::create(f8_gate, 0, 1,
                                                                                       automatic_vulkan_device_index,
                                                                                       vk_runtime,
                                                                                       OptimizationDefaultFlags);
        TEST_CHECK(static_cast<bool>(vk_f8));
        ActivationBuffer vk_f8_out;
        TEST_CHECK(vk_f8->forward(input_f8, vk_f8_out));
        TEST_CHECK(test_compare_buffer(vk_f8_out, cpu_f8, 5e-2f, "vk_float8") == 0);

        const std::shared_ptr<Float8Expert_vulkan> vk_f8_exp = Float8Expert_vulkan::create(f8_gate, f8_up, f8_down,
                                                                                           0.0f,
                                                                                           automatic_vulkan_device_index,
                                                                                           ExpertActivation::Silu,
                                                                                           vk_runtime,
                                                                                           OptimizationDefaultFlags);
        TEST_CHECK(static_cast<bool>(vk_f8_exp));
        ActivationBuffer vk_expert_out;
        TEST_CHECK(vk_f8_exp->forward(input_f8, vk_expert_out));
        ActivationBuffer cpu_expert_ref;
        reference_expert(&f8_gate, 0, &f8_up, 0, f8_down, 0,
                         ExpertActivation::Silu, 0.0f, input_f8, cpu_expert_ref);
        TEST_CHECK(test_compare_buffer(vk_expert_out, cpu_expert_ref, 8e-2f, "vk_float8_expert") == 0);
    }
#endif
    return 0;
}

static int test_linear_int4_awq()
{
    TensorData int4_mat = test_make_int4_tensor(8, 32, 16);
    TEST_CHECK(static_cast<bool>(validate_int4_tensor(int4_mat)));

    TensorData bad_group = int4_mat;
    bad_group.quantization_group_size = 0;
    TEST_CHECK(!validate_int4_tensor(bad_group));

    TensorData bad_scale = int4_mat;
    bad_scale.quantization_scales[0] = -0.1f;
    TEST_CHECK(!validate_int4_tensor(bad_scale));

    TensorData bad_zero = int4_mat;
    bad_zero.quantization_zero_points[0] = 17;
    TEST_CHECK(!validate_int4_tensor(bad_zero));

    // Dequantize each row and compare against forward_linear_int4 (both unpermuted and permuted).
    const ActivationBuffer input = test_random_buffer(3, 32, -0.5f, 0.5f);
    ActivationBuffer output;
    TEST_CHECK(forward_linear_int4(int4_mat, input, output));
    TEST_CHECK(output.rows() == 3 && output.columns() == 8);

    std::vector<float> deq_row(32);
    for (uint32_t r = 0; r < 8; ++r)
    {
        TEST_CHECK(int4_dequantize_row(int4_mat, r, deq_row.data()));
        for (size_t t = 0; t < 3; ++t)
        {
            double dot = 0.0;
            for (uint32_t c = 0; c < 32; ++c)
                dot += static_cast<double>(deq_row[c]) * input.row(t)[c];
            TEST_CHECK_NEAR(output.row(t)[r], static_cast<float>(dot), 1e-4f);
        }
    }

    // Exercise input_column_indices permutation + embedding lookup.
    TensorData perm_int4 = int4_mat;
    perm_int4.input_column_indices.resize(32);
    for (uint32_t c = 0; c < 32; ++c)
        perm_int4.input_column_indices[c] = 31u - c;
    TEST_CHECK(static_cast<bool>(check_input_columns(perm_int4)));
    const ActivationBuffer perm_out = forward_linear(perm_int4, input, OptimizationDefaultFlags);
    TEST_CHECK(int4_dequantize_row(perm_int4, 0, deq_row.data()));
    double dot0 = 0.0;
    for (uint32_t c = 0; c < 32; ++c)
        dot0 += static_cast<double>(deq_row[c]) * input.row(0)[c];
    TEST_CHECK_NEAR(perm_out.row(0)[0], static_cast<float>(dot0), 1e-4f);

    std::vector<float> emb_row(32);
    forward_embedding_row(int4_mat, 2, emb_row.data());
    TEST_CHECK(int4_dequantize_row(int4_mat, 2, deq_row.data()));
    TEST_CHECK(test_compare_floats(emb_row.data(), deq_row.data(), 32, 1e-5f, "int4_emb") == 0);
    return 0;
}

static int test_linear_mxfp4()
{
    const TensorData gate_up = test_make_mxfp4_tensor(64, 64);
    const TensorData gate_up_bias = test_make_f32_vector(64, -0.05f, 0.05f);
    const TensorData down = test_make_mxfp4_tensor(64, 32);
    const TensorData down_bias = test_make_f32_vector(64, -0.05f, 0.05f);
    const ActivationBuffer input = test_random_buffer(4, 64, -0.5f, 0.5f);

    ActivationBuffer ref_lin;
    reference_linear(gate_up, 0, input, ref_lin);
    const ActivationBuffer cpu_fp32 = forward_linear(gate_up, input,
                                                     OptimizationDefaultFlags & ~OptimizationCpuMxfp4Q8);
    TEST_CHECK(test_compare_buffer(cpu_fp32, ref_lin, 2e-4f, "mxfp4_fp32") == 0);

    // Packed Q8 path with persistent sidecar on CompiledOperator
    CompiledOperator op;
    ActivationBuffer cpu_q8_packed;
    const uint64_t q8_packed_flags = OptimizationDefaultFlags | OptimizationCpuMxfp4Q8 | OptimizationCpuPackedWeights;
    forward_linear(gate_up, input, cpu_q8_packed, q8_packed_flags, &op, ExecutionBackend::Cpu);
    TEST_CHECK(test_compare_buffer(cpu_q8_packed, ref_lin, 0.25f, "mxfp4_q8_packed") == 0);

    // Fused gate_up + forward_experts_mxfp4 across supported activations
    const ExpertActivation acts[3] = {
        ExpertActivation::GptOssSwiGlu,
        ExpertActivation::Silu,
        ExpertActivation::GeluTanh,
    };
    Mxfp4Scratch scratch;
    for (size_t ai = 0; ai < sizeof(acts) / sizeof(acts[0]); ++ai)
    {
        const ExpertActivation act = acts[ai];
        const float limit = (act == ExpertActivation::GptOssSwiGlu) ? 7.0f : 0.0f;
        const TensorData down_act = test_make_mxfp4_tensor(64, 32u);
        ActivationBuffer ref_exp;
        reference_expert(&gate_up, &gate_up_bias, 0, 0, down_act, &down_bias, act, limit, input, ref_exp, true);

        ActivationBuffer actual_exp;
        Mxfp4Task task;
        task.gate_up = &gate_up;
        task.gate_up_bias = &gate_up_bias;
        task.down = &down_act;
        task.down_bias = &down_bias;
        task.input = &input;
        task.output = &actual_exp;
        task.activation = act;
        task.activation_limit = limit;
        const std::vector<Mxfp4Task> tasks(1, task);
        TEST_CHECK(forward_experts_mxfp4(tasks, &scratch, OptimizationDefaultFlags & ~OptimizationCpuMxfp4Q8));
        TEST_CHECK(test_compare_buffer(actual_exp, ref_exp, 5e-3f, "mxfp4_expert_cpu") == 0);

#if NCNN_MOE_WITH_VULKAN
        if (get_gpu_count() > 0 && act != ExpertActivation::GeluTanh)
        {
            const VulkanRuntimePtr vk_runtime = create_vulkan_runtime();
            const std::shared_ptr<Mxfp4Expert_vulkan> vk_exp = Mxfp4Expert_vulkan::create(gate_up, &gate_up_bias,
                                                                                          down_act, &down_bias, limit,
                                                                                          automatic_vulkan_device_index,
                                                                                          act, vk_runtime,
                                                                                          OptimizationDefaultFlags);
            TEST_CHECK(static_cast<bool>(vk_exp));
            ActivationBuffer vk_out;
            TEST_CHECK(vk_exp->forward(input, vk_out));
            TEST_CHECK(test_compare_buffer(vk_out, ref_exp, 5e-2f, "vk_mxfp4_expert") == 0);
        }
#endif
    }

#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() > 0)
    {
        const VulkanRuntimePtr vk_runtime = create_vulkan_runtime();
        const std::shared_ptr<Mxfp4Linear_vulkan> vk_lin = Mxfp4Linear_vulkan::create(gate_up, &gate_up_bias,
                                                                                      automatic_vulkan_device_index,
                                                                                      vk_runtime,
                                                                                      OptimizationDefaultFlags);
        TEST_CHECK(static_cast<bool>(vk_lin));
        ActivationBuffer ref_biased;
        reference_linear(gate_up, &gate_up_bias, input, ref_biased);
        ActivationBuffer vk_out;
        TEST_CHECK(vk_lin->forward(input, vk_out));
        TEST_CHECK(test_compare_buffer(vk_out, ref_biased, 2e-2f, "vk_mxfp4_linear") == 0);
    }
#endif
    return 0;
}

static int compare_buffer_l1(const ActivationBuffer& actual,
                             const ActivationBuffer& expected,
                             const ActivationBuffer& l1_norm,
                             float abs_tol,
                             float rel_l1,
                             const char* tag)
{
    TEST_CHECK(actual.rows() == expected.rows() && actual.columns() == expected.columns());
    TEST_CHECK(l1_norm.rows() == expected.rows() && l1_norm.columns() == expected.columns());
    for (size_t r = 0; r < actual.rows(); ++r)
    {
        const float* ar = actual.row(r);
        const float* er = expected.row(r);
        const float* lr = l1_norm.row(r);
        for (uint32_t c = 0; c < actual.columns(); ++c)
        {
            const float tol = abs_tol + rel_l1 * lr[c];
            if (!isfinite(ar[c]) || !isfinite(er[c]) || fabsf(ar[c] - er[c]) > tol)
            {
                fprintf(stderr, "%s mismatch at (%zu,%u) actual=%.6g expected=%.6g tol=%.6g\n",
                        tag ? tag : "compare", r, c, static_cast<double>(ar[c]),
                        static_cast<double>(er[c]), static_cast<double>(tol));
                return -1;
            }
        }
    }
    return 0;
}

static int compare_buffer_relative(const ActivationBuffer& actual,
                                   const ActivationBuffer& expected,
                                   float abs_tol,
                                   float rel_tol,
                                   const char* tag)
{
    TEST_CHECK(actual.rows() == expected.rows() && actual.columns() == expected.columns());
    for (size_t r = 0; r < actual.rows(); ++r)
    {
        const float* ar = actual.row(r);
        const float* er = expected.row(r);
        for (uint32_t c = 0; c < actual.columns(); ++c)
        {
            const float tol = abs_tol + rel_tol * fabsf(er[c]);
            if (!isfinite(ar[c]) || !isfinite(er[c]) || fabsf(ar[c] - er[c]) > tol)
            {
                fprintf(stderr, "%s mismatch at (%zu,%u) actual=%.6g expected=%.6g tol=%.6g\n",
                        tag ? tag : "compare", r, c, static_cast<double>(ar[c]),
                        static_cast<double>(er[c]), static_cast<double>(tol));
                return -1;
            }
        }
    }
    return 0;
}

#if NCNN_MOE_WITH_VULKAN
struct PrefillCase
{
    DType type;
    uint32_t rows;
};

static int test_iq_expert_batch(uint32_t device, const VulkanRuntimePtr& runtime)
{
    const auto ctx = VulkanContext::acquire(device, runtime, OptimizationDefaultFlags);
    TEST_CHECK(ctx);
    const auto& info = ctx->device()->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    if (!supports_workgroup(info, 128, 8192) || limits.maxPerStageDescriptorStorageBuffers < 5
        || limits.maxDescriptorSetStorageBuffers < 5)
        return 0;

    VulkanExpertBackend backend(4 * 1024 * 1024, device, nullptr, runtime, OptimizationDefaultFlags);
    auto x = test_random_buffer(23, 256, -0.2f, 0.2f);
    auto input = std::make_shared<DeviceTensor_vulkan>();
    ncnn::VkMat gpu;
    ncnn::VkCompute cmd(ctx->device());
    cmd.record_clone(ncnn::Mat(256, 23, x.row(0), sizeof(float)), gpu, make_vk_opt(*ctx));
    TEST_CHECK(cmd.submit_and_wait() == 0 && input->assign_completed(gpu, ctx));

    // Alternate packed and interleaved experts to check result ordering across groups.
    const char* keys[] = {"iq-a", "iq-b", "iq-c", "iq-d"};
    const uint32_t rows[] = {1, 17, 3, 21};
    ExpertRequest requests[4];
    std::vector<ExpertRoute> routes[4];
    ActivationBuffer host[4], ref[4];
    DeviceTensor_vulkan out[4];
    std::shared_ptr<const void> pins[4];
    for (uint32_t i = 0; i < 4; ++i)
    {
        const bool packed = i % 2 == 0;
        auto gate = std::make_shared<TensorData>(test_make_qnk_tensor(packed ? DType::IQ2S : DType::IQ3XXS, 512, 256));
        gate->qnk_interleave_rows = !packed;
        const auto gb = test_make_f32_vector(512, -0.02f, 0.02f);
        const auto db = test_make_f32_vector(256, -0.02f, 0.02f);
        ExpertDemandRequest demand{};
        demand.key = keys[i];
        demand.gate_up = gate;
        demand.gate_up_bias = &gb;
        demand.down = std::make_shared<TensorData>(test_make_qnk_tensor(packed ? DType::IQ3XXS : DType::IQ3S, 256, 256));
        demand.down_bias = &db;
        demand.activation = ExpertActivation::Silu;
        TEST_CHECK(backend.prepare_demand(demand, pins[i]));

        for (uint32_t j = 0; j < rows[i]; ++j)
            routes[i].push_back({(j * 7 + i) % 23, i, 1.f});
        auto& r = requests[i];
        r.key = keys[i];
        r.input_rows = rows[i];
        r.input_columns = 256;
        r.output = &host[i];
        r.device_input = input;
        r.device_routes = routes[i];
        r.device_output = &out[i];
    }

    // Each mixed pair must fall back to the phased projection. Use its
    // outputs as the reference for the full grouped batch.
    for (uint32_t i = 0; i < 4; i += 2)
    {
        const uint64_t start = get_vulkan_dispatches(runtime);
        auto pair = backend.submit_batch({requests + i, 2});
        TEST_CHECK(pair && pair->commit() && get_vulkan_dispatches(runtime) - start == 7);
    }
    for (uint32_t i = 0; i < 4; ++i)
    {
        TEST_CHECK(out[i].materialize(ref[i]));
        out[i].reset();
    }

    auto aborted = backend.submit_batch(requests);
    TEST_CHECK(aborted);
    aborted->abort();
    TEST_CHECK(!aborted->commit());
    aborted.reset();
    for (const auto& tensor : out)
        TEST_CHECK(tensor.empty());

    const uint64_t before = get_vulkan_dispatches(runtime);
    auto batch = backend.submit_batch(requests);
    TEST_CHECK(batch && batch->commit());
    TEST_CHECK(get_vulkan_dispatches(runtime) - before == 5); // Gather and two groups per pass.
    for (uint32_t i = 0; i < 4; ++i)
    {
        TEST_CHECK(out[i].materialize(host[i]));
        TEST_CHECK(test_compare_buffer(host[i], ref[i], 1e-5f, "iq_batch") == 0);
    }
    return 0;
}
#endif

static int test_vulkan_prefill()
{
#if NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() == 0)
        return 0;
    const VulkanRuntimePtr runtime = create_vulkan_runtime();
    const uint64_t flags = OptimizationDefaultFlags;
    const TensorData gate = test_make_float8_tensor(128, 128);
    const TensorData up = test_make_float8_tensor(128, 128);
    const TensorData down = test_make_float8_tensor(128, 128);
    const TensorData packed = test_make_bf16_tensor(256, 128, -0.1f, 0.1f);
    const TensorData projection = test_make_bf16_tensor(67, 128, -0.1f, 0.1f);
    const TensorData bias = test_make_f32_vector(67, -0.05f, 0.05f);
    for (uint32_t device = 0; device < get_gpu_count(); ++device)
    {
        TEST_CHECK(test_iq_expert_batch(device, runtime) == 0);
        const auto expert = Float8Expert_vulkan::create(gate, up, down, 0.0f, device,
                                                        ExpertActivation::Silu, runtime, flags);
        TEST_CHECK(expert);
        ActivationBuffer ref;
        ActivationBuffer actual;
        for (uint32_t rows : {1u, 5u})
        {
            const ActivationBuffer input = test_random_buffer(rows, 128, -0.2f, 0.2f);
            reference_expert(&gate, 0, &up, 0, down, 0, ExpertActivation::Silu, 0.0f, input, ref);
            TEST_CHECK(expert->forward(input, actual));
            TEST_CHECK(test_compare_buffer(actual, ref, 5e-2f, "fp8_rows") == 0);
        }

        // The chain quantizes its intermediate in place, unlike two separate calls.
        const auto fp8 = Float8Linear_vulkan::create(gate, nullptr, 1, device, runtime, flags);
        const ActivationBuffer fp8_input = test_random_buffer(7, 128, -0.2f, 0.2f);
        ActivationBuffer mid;
        TEST_CHECK(fp8 && fp8->forward(fp8_input, mid) && fp8->forward(mid, ref));
        TEST_CHECK(fp8->forward_chain(fp8_input, *fp8, actual));
        TEST_CHECK(test_compare_buffer(actual, ref, 5e-3f, "fp8_chain") == 0);

        // Five 256-column spans cross the workgroup boundary. Reverse the
        // eight-column lanes to exercise the vector store's scatter address.
        TensorData permuted = test_make_qnk_tensor(DType::Q4K, 34, 1280);
        const ActivationBuffer input_k = test_random_buffer(65, 1280, -0.2f, 0.2f);
        ActivationBuffer grouped;
        grouped.reset(65, 1280, false);
        permuted.input_column_indices.resize(1280);
        for (uint32_t j = 0; j < 1280; ++j)
        {
            const uint32_t column = 1272 - j / 8 * 8 + j % 8;
            permuted.input_column_indices[j] = column;
            for (uint32_t row = 0; row < 65; ++row)
                grouped.row(row)[j] = input_k.row(row)[column];
        }
        const auto scatter = QnkLinear_vulkan::create(permuted, nullptr, device, runtime, flags);
        ActivationBuffer l1;
        reference_linear(permuted, nullptr, grouped, ref, &l1);
        TEST_CHECK(scatter && scatter->forward(input_k, actual));
        TEST_CHECK(compare_buffer_l1(actual, ref, l1, 1e-3f, 2e-3f, "q4_scatter") == 0);

        // A Qn_K bank ends with guard words. Its byte allocation must also
        // accommodate VkMat's 16-byte cstep on devices with smaller alignment.
        const TensorData k4 = test_make_qnk_tensor(DType::Q4K, 256, 256);
        ExpertBankWeights_vulkan weights[1];
        weights[0].layout = ExpertLayout::GateUpDown;
        weights[0].gate_up = weights[0].up = weights[0].down = &k4;
        const auto plan = ExpertBank_vulkan::plan(weights, fp8->context());
        if (plan)
        {
            TEST_CHECK(plan.value().storage_size % 16 == 0);
            const auto load = [](uint32_t index, void* data) -> Result<ExpertBankWeights_vulkan> {
                return static_cast<ExpertBankWeights_vulkan*>(data)[index];
            };
            const auto bank = ExpertBank_vulkan::create(plan.value(), fp8->context(), load, weights);
            TEST_CHECK(bank && bank.value()->physical_size() == plan.value().physical_size);
        }

        // Cover the IQ tile thresholds and the tails of both block GEMMs.
        static const PrefillCase cases[] = {
            {DType::IQ2S, 8},
            {DType::IQ3XXS, 16},
            {DType::IQ3S, 17},
            {DType::Q8_0, 65},
            {DType::Q4K, 65},
            {DType::Q5K, 65},
            {DType::Q6K, 65},
            {DType::IQ4XS, 65}};
        for (const auto& tc : cases)
        {
            const TensorData w = test_make_qnk_tensor(tc.type, 66, 256);
            const TensorData b = test_make_f32_vector(66, -0.05f, 0.05f);
            const TensorData* add = tc.type == DType::Q8_0 ? nullptr : &b;
            const auto op = QnkLinear_vulkan::create(w, add, device, runtime, flags);
            const ActivationBuffer x = test_random_buffer(tc.rows, 256, -0.2f, 0.2f);
            ActivationBuffer norm;
            reference_linear(w, add, x, ref, &norm);
            TEST_CHECK(op && op->forward(x, actual));
            TEST_CHECK(compare_buffer_l1(actual, ref, norm, 1e-3f, 2e-3f, "block_prefill") == 0);
        }

        if (!supports_subgroup_32(ncnn::get_gpu_info(device), 32))
            continue;
        const auto first = Bfloat16Linear_vulkan::create(packed, nullptr, device, runtime, flags);
        const auto second = Bfloat16Linear_vulkan::create(projection, &bias, device, runtime, flags);
        const ActivationBuffer input = test_random_buffer(9, 128, -0.2f, 0.2f);
        reference_expert(&packed, 0, 0, 0, projection, &bias, ExpertActivation::Silu, 0.0f, input, ref);
        TEST_CHECK(first && second && first->forward_swiglu_chain(input, *second, 128, ExpertActivation::Silu, 0.0f, false, actual));
        TEST_CHECK(test_compare_buffer(actual, ref, 1e-3f, "bf16_down_tail") == 0);
    }
#endif
    return 0;
}

static int test_linear_qnk_matrix()
{
    static const DType dtypes[25] = {
        DType::Q2K, DType::Q3K, DType::Q4K, DType::Q5K, DType::Q6K, DType::Q8K,
        DType::Q8_0, DType::IQ4NL, DType::Q5_1, DType::Q4_0, DType::Q4_1, DType::Q5_0,
        DType::IQ4XS, DType::NvFp4, DType::IQ2XXS, DType::IQ2XS, DType::IQ2S,
        DType::IQ3XXS, DType::IQ3S, DType::IQ1S, DType::IQ1M, DType::TQ1_0,
        DType::TQ2_0, DType::Q1_0, DType::Q2_0};

    const uint32_t out_cols = 16;
    const uint32_t in_cols = 256;
    const ActivationBuffer input_decode = test_random_buffer(1, in_cols, -0.4f, 0.4f);
    const ActivationBuffer input_prefill = test_random_buffer(3, in_cols, -0.4f, 0.4f);

#if NCNN_MOE_WITH_VULKAN
    const VulkanRuntimePtr vk_runtime = get_gpu_count() > 0 ? create_vulkan_runtime() : VulkanRuntimePtr();
#endif

    for (size_t di = 0; di < sizeof(dtypes) / sizeof(dtypes[0]); ++di)
    {
        const DType dtype = dtypes[di];
        const TensorData mat = test_make_qnk_tensor(dtype, out_cols, in_cols);
        const TensorData bias = test_make_f32_vector(out_cols, -0.05f, 0.05f);

        ActivationBuffer ref_dec;
        ActivationBuffer ref_pre;
        ActivationBuffer l1_dec;
        ActivationBuffer l1_pre;
        reference_linear(mat, &bias, input_decode, ref_dec, &l1_dec);
        reference_linear(mat, &bias, input_prefill, ref_pre, &l1_pre);

        // Scalar / baseline CPU vs Q8 activation / repack path
        const uint64_t scalar_flags = OptimizationDefaultFlags & ~OptimizationCpuInt8Activation;
        const ActivationBuffer cpu_dec = forward_linear(mat, bias, input_decode, scalar_flags);
        const ActivationBuffer cpu_pre = forward_linear(mat, bias, input_prefill, OptimizationDefaultFlags | OptimizationCpuPackedWeights);
        TEST_CHECK(test_compare_buffer(cpu_dec, ref_dec, 1e-3f, "qnk_cpu_decode") == 0);
        TEST_CHECK(compare_buffer_l1(cpu_pre, ref_pre, l1_pre, 1e-3f, 2e-2f, "qnk_cpu_prefill") == 0);

#if NCNN_MOE_WITH_VULKAN
        if (vk_runtime)
        {
            const std::shared_ptr<QnkLinear_vulkan> vk_qnk = QnkLinear_vulkan::create(mat, &bias,
                                                                                      automatic_vulkan_device_index,
                                                                                      vk_runtime,
                                                                                      OptimizationDefaultFlags);
            TEST_CHECK(static_cast<bool>(vk_qnk));
            ActivationBuffer vk_dec;
            ActivationBuffer vk_pre;
            TEST_CHECK(vk_qnk->forward(input_decode, vk_dec));
            TEST_CHECK(vk_qnk->forward(input_prefill, vk_pre));
            TEST_CHECK(compare_buffer_l1(vk_dec, ref_dec, l1_dec, 1e-3f, 2e-2f, "qnk_vk_decode") == 0);
            TEST_CHECK(compare_buffer_l1(vk_pre, ref_pre, l1_pre, 1e-3f, 2e-2f, "qnk_vk_prefill") == 0);
        }
#endif
    }

#if NCNN_MOE_WITH_VULKAN
    if (vk_runtime)
    {
        static const DType expert_dtypes[5] = {DType::Q4K, DType::Q8_0, DType::IQ4XS, DType::NvFp4, DType::BFloat16};
        for (size_t i = 0; i < sizeof(expert_dtypes) / sizeof(expert_dtypes[0]); ++i)
        {
            const DType dt = expert_dtypes[i];
            const TensorData gate_up = dt == DType::BFloat16
                                           ? test_make_bf16_tensor(512, 256)
                                           : test_make_qnk_tensor(dt, 512, 256);
            const TensorData down = dt == DType::BFloat16
                                        ? test_make_bf16_tensor(128, 256)
                                        : test_make_qnk_tensor(dt, 128, 256);
            const ActivationBuffer ein = test_random_buffer(2, 256, -0.3f, 0.3f);
            ActivationBuffer eref;
            reference_expert(&gate_up, 0, 0, 0, down, 0, ExpertActivation::Silu, 0.0f, ein, eref, true);

            const uint64_t vk_flags = OptimizationDefaultFlags | OptimizationVulkanQnK;
            const std::shared_ptr<QnkExpert_vulkan> vk_exp = QnkExpert_vulkan::create(gate_up, 0, down, 0, 0.0f,
                                                                                      automatic_vulkan_device_index,
                                                                                      ExpertActivation::Silu,
                                                                                      vk_runtime, vk_flags);
            TEST_CHECK(static_cast<bool>(vk_exp));
            ActivationBuffer vk_out;
            TEST_CHECK(vk_exp->forward(ein, vk_out));
            TEST_CHECK(compare_buffer_relative(vk_out, eref, 0.5f, 0.05f, "qnk_vk_expert") == 0);
            if (dt == DType::BFloat16)
            {
                // Reach the CM2 gate path even without a BF16 accumulator store.
                const ActivationBuffer batch = test_random_buffer(9, 256, -0.05f, 0.05f);
                reference_expert(&gate_up, 0, 0, 0, down, 0, ExpertActivation::Silu, 0.0f, batch, eref, true);
                TEST_CHECK(vk_exp->forward(batch, vk_out));
                TEST_CHECK(compare_buffer_relative(vk_out, eref, 3e-3f, 2e-2f, "bf16_gate_prefill") == 0);
            }
        }
    }
#endif
    return 0;
}

static int test_dense_ffn_layouts()
{
    static const DType ffn_dtypes[2] = {DType::Float32, DType::BFloat16};
    for (size_t di = 0; di < 2; ++di)
    {
        const DType dt = ffn_dtypes[di];
        CompiledModel model;
        model.descriptor.hidden_size = 16;
        model.descriptor.intermediate_size = 12;
        model.opt.hybrid_mode = HybridMode::CpuOnly;
        model.opt.optimization_flags = OptimizationDefaultFlags;

        const TensorData g = dt == DType::Float32 ? test_make_f32_tensor(12, 16) : test_make_bf16_tensor(12, 16);
        const TensorData u = dt == DType::Float32 ? test_make_f32_tensor(12, 16) : test_make_bf16_tensor(12, 16);
        const TensorData d = dt == DType::Float32 ? test_make_f32_tensor(16, 12) : test_make_bf16_tensor(16, 12);
        const TensorData gu = dt == DType::Float32 ? test_make_f32_tensor(24, 16) : test_make_bf16_tensor(24, 16);

        const Result<TensorHandle> hg = model.weights.add("g", g);
        const Result<TensorHandle> hu = model.weights.add("u", u);
        const Result<TensorHandle> hd = model.weights.add("d", d);
        const Result<TensorHandle> hgu = model.weights.add("gu", gu);
        TEST_CHECK(static_cast<bool>(hg) && static_cast<bool>(hu)
                   && static_cast<bool>(hd) && static_cast<bool>(hgu));
        model.operators.bind_weight_count(model.weights.size());

        const ActivationBuffer input = test_random_buffer(3, 16, -0.5f, 0.5f);
        ExpertWorkspace ws;

        // Split GateUpDown + Silu
        ExpertPlan split_plan;
        split_plan.layout = ExpertLayout::GateUpDown;
        split_plan.activation = ExpertActivation::Silu;
        split_plan.gate_weight = hg.value();
        split_plan.up_weight = hu.value();
        split_plan.down_weight = hd.value();
        ActivationBuffer split_out;
        TEST_CHECK(static_cast<bool>(forward_dense_ffn(model, split_plan, input, split_out, ws, ExecutionBackend::Cpu)));
        ActivationBuffer split_ref;
        reference_expert(&g, 0, &u, 0, d, 0, ExpertActivation::Silu, 0.0f, input, split_ref);
        TEST_CHECK(test_compare_buffer(split_out, split_ref, 5e-3f, "ffn_split") == 0);

        // PackedGateUpDown + GeluTanh
        ExpertPlan packed_plan;
        packed_plan.layout = ExpertLayout::PackedGateUpDown;
        packed_plan.activation = ExpertActivation::GeluTanh;
        packed_plan.gate_up_weight = hgu.value();
        packed_plan.down_weight = hd.value();
        ActivationBuffer packed_out;
        TEST_CHECK(static_cast<bool>(forward_dense_ffn(model, packed_plan, input, packed_out, ws, ExecutionBackend::Cpu)));
        ActivationBuffer packed_ref;
        reference_expert(&gu, 0, 0, 0, d, 0, ExpertActivation::GeluTanh, 0.0f, input, packed_ref);
        TEST_CHECK(test_compare_buffer(packed_out, packed_ref, 5e-3f, "ffn_packed_gelu") == 0);

        // UpDown + Relu2
        ExpertPlan updown_plan;
        updown_plan.layout = ExpertLayout::UpDown;
        updown_plan.activation = ExpertActivation::Relu2;
        updown_plan.up_weight = hu.value();
        updown_plan.down_weight = hd.value();
        ActivationBuffer updown_out;
        TEST_CHECK(static_cast<bool>(forward_dense_ffn(model, updown_plan, input, updown_out, ws, ExecutionBackend::Cpu)));
        ActivationBuffer updown_ref;
        reference_expert(&u, 0, 0, 0, d, 0, ExpertActivation::Relu2, 0.0f, input, updown_ref);
        TEST_CHECK(test_compare_buffer(updown_out, updown_ref, 5e-3f, "ffn_updown_relu2") == 0);
    }
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    ncnn::moe::test_srand(7767517);
    return 0
           || ncnn::moe::test_linear_f32_bf16()
           || ncnn::moe::test_linear_int8_float8()
           || ncnn::moe::test_linear_int4_awq()
           || ncnn::moe::test_linear_mxfp4()
           || ncnn::moe::test_linear_qnk_matrix()
           || ncnn::moe::test_dense_ffn_layouts()
           || ncnn::moe::test_vulkan_prefill();
}
