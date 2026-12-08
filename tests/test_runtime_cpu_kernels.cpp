#include "test_runtime_decls.h"
#include "test_runtime_support.h"

#include "graph/compiledoperator.h"
#include "graph/layerplan.h"
#include "kernels/attention.h"
#include "kernels/cpu/cpu_macro_ops.h"

namespace ncnn {
namespace moe {

void test_norm_kernels()
{
    const auto make_weight = [](DType dtype, const std::vector<float>& vals) {
        TensorData w;
        w.dtype = dtype;
        w.shape = {static_cast<uint32_t>(vals.size())};
        if (dtype == DType::Float32)
        {
            w.float32_data = vals;
        }
        else
        {
            w.bfloat16_data.resize(vals.size());
            for (size_t i = 0; i < vals.size(); ++i)
                w.bfloat16_data[i] = float_to_bfloat16(vals[i]);
        }
        return w;
    };

    const auto verify_norm = [&](uint32_t rows, uint32_t cols, float eps, bool multi_path) {
        ActivationBuffer input(rows, cols);
        std::vector<float> g_vals(cols);
        std::vector<float> b_vals(cols);
        for (uint32_t col = 0; col < cols; ++col)
        {
            g_vals[col] = 0.5f + static_cast<float>(col % 7) * 0.125f;
            b_vals[col] = -0.25f + static_cast<float>(col % 5) * 0.125f;
        }
        for (uint32_t r = 0; r < rows; ++r)
        {
            for (uint32_t c = 0; c < cols; ++c)
                input.row(r)[c] = static_cast<float>(static_cast<int>((r * 13 + c * 3) % 15) - 7) * 0.25f;
        }

        const TensorData gamma_f32 = make_weight(DType::Float32, g_vals);
        const TensorData beta_f32 = make_weight(DType::Float32, b_vals);
        const TensorData gamma_bf16 = make_weight(DType::BFloat16, g_vals);
        const TensorData beta_bf16 = make_weight(DType::BFloat16, b_vals);
        const float rms_offset = multi_path ? 0.0f : 0.25f;

        ActivationBuffer ln_f32, ln_bf16, rms_f32, rms_bf16;
        forward_layer_norm(input, gamma_f32, beta_f32, eps, ln_f32);
        forward_layer_norm(input, gamma_bf16, beta_bf16, eps, ln_bf16);
        forward_rms_norm(input, gamma_f32, eps, rms_f32, 0.0f);
        forward_rms_norm(input, gamma_bf16, eps, rms_bf16, rms_offset);

        ActivationBuffer ln_inplace = input;
        ActivationBuffer rms_inplace = input;
        if (multi_path)
        {
            forward_layer_norm(ln_inplace, gamma_f32, beta_f32, eps, ln_inplace);
            forward_rms_norm(rms_inplace, gamma_f32, eps, rms_inplace, 0.0f);
        }

        std::vector<float> micro_f32(cols);
        std::vector<float> micro_bf16(cols);
        float_layer_norm(micro_f32.data(), input.row(0), gamma_f32.float32_data.data(), beta_f32.float32_data.data(), eps, cols);
        bfloat16_layer_norm(micro_bf16.data(), input.row(0), gamma_bf16.bfloat16_data.data(), beta_bf16.bfloat16_data.data(), eps, cols);

        for (uint32_t r = 0; r < rows; ++r)
        {
            float mean = 0.0f;
            float sq = 0.0f;
            for (uint32_t c = 0; c < cols; ++c)
            {
                const float v = input.row(r)[c];
                mean += v;
                sq += v * v;
            }
            mean /= static_cast<float>(cols);
            const float ln_inv = 1.0f / std::sqrt(sq / static_cast<float>(cols) - mean * mean + eps);
            const float rms_inv = 1.0f / std::sqrt(sq / static_cast<float>(cols) + eps);
            for (uint32_t c = 0; c < cols; ++c)
            {
                const float v = input.row(r)[c];
                const float exp_ln_f32 = (v - mean) * ln_inv * gamma_f32.float32_data[c] + beta_f32.float32_data[c];
                const float exp_ln_bf16 = (v - mean) * ln_inv * bfloat16_to_float(gamma_bf16.bfloat16_data[c]) + bfloat16_to_float(beta_bf16.bfloat16_data[c]);
                const float exp_rms_f32 = v * rms_inv * gamma_f32.float32_data[c];
                const float exp_rms_bf16 = v * rms_inv * (bfloat16_to_float(gamma_bf16.bfloat16_data[c]) + rms_offset);
                check_near(ln_f32.row(r)[c], exp_ln_f32, 1e-4f);
                check_near(ln_bf16.row(r)[c], exp_ln_bf16, 2e-3f);
                check_near(rms_f32.row(r)[c], exp_rms_f32, 1e-4f);
                check_near(rms_bf16.row(r)[c], exp_rms_bf16, 2e-3f);
                if (multi_path)
                {
                    check_near(ln_inplace.row(r)[c], exp_ln_f32, 1e-4f);
                    check_near(rms_inplace.row(r)[c], exp_rms_f32, 1e-4f);
                }
                else if (r == 0)
                {
                    check_near(micro_f32[c], exp_ln_f32, 1e-5f);
                    check_near(micro_bf16[c], exp_ln_bf16, 2e-3f);
                }
            }
        }
    };

    verify_norm(3, 23, 1e-5f, false);
    verify_norm(16, 64, 1e-5f, true);

    constexpr uint32_t count = 137;
    constexpr float epsilon = 1e-5f;
    constexpr float weight_offset = 0.125f;
    std::array<float, count> rms_in = {};
    std::array<float, count> float_w = {};
    std::array<uint16_t, count> bf16_w = {};
    std::array<float, count> float_out = {};
    std::array<float, count> bf16_out = {};
    for (uint32_t i = 0; i < count; ++i)
    {
        rms_in[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.0625f;
        float_w[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.03125f;
        bf16_w[i] = float_to_bfloat16(float_w[i]);
    }
    float square_sum = 0.0f;
    for (float value : rms_in)
        square_sum += value * value;
    const float inv_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(count) + epsilon);
    float_rms_norm(float_out.data(), rms_in.data(), float_w.data(), epsilon, weight_offset, count);
    bfloat16_rms_norm(bf16_out.data(), rms_in.data(), bf16_w.data(), epsilon, weight_offset, count);
    for (uint32_t i = 0; i < count; ++i)
    {
        check_near(float_out[i], rms_in[i] * inv_rms * (float_w[i] + weight_offset), 2e-4f);
        check_near(bf16_out[i], rms_in[i] * inv_rms * (bfloat16_to_float(bf16_w[i]) + weight_offset), 2e-4f);
    }

    for (uint32_t long_count : {2049u, 4097u})
    {
        std::vector<float> long_in(long_count, 1e-4f);
        long_in.front() = 1.0f;
        long_in.back() = 0.5f;
        std::vector<float> long_fw(long_count);
        std::vector<uint16_t> long_bw(long_count);
        for (uint32_t i = 0; i < long_count; ++i)
        {
            long_fw[i] = 0.5f + static_cast<float>(i % 7) * 0.0625f;
            long_bw[i] = float_to_bfloat16(long_fw[i]);
        }
        double long_sq = 0.0;
        for (float value : long_in)
            long_sq += static_cast<double>(value) * value;
        const double long_inv = 1.0 / std::sqrt(long_sq / static_cast<double>(long_count) + static_cast<double>(epsilon));
        std::vector<float> long_fout(long_count), long_bout(long_count);
        float_rms_norm(long_fout.data(), long_in.data(), long_fw.data(), epsilon, weight_offset, long_count);
        bfloat16_rms_norm(long_bout.data(), long_in.data(), long_bw.data(), epsilon, weight_offset, long_count);
        std::vector<float> long_falias = long_in, long_balias = long_in;
        float_rms_norm(long_falias.data(), long_falias.data(), long_fw.data(), epsilon, weight_offset, long_count);
        bfloat16_rms_norm(long_balias.data(), long_balias.data(), long_bw.data(), epsilon, weight_offset, long_count);
        for (uint32_t i = 0; i < long_count; ++i)
        {
            const double fexp = static_cast<double>(long_in[i]) * long_inv * (static_cast<double>(long_fw[i]) + weight_offset);
            const double bexp = static_cast<double>(long_in[i]) * long_inv * (static_cast<double>(bfloat16_to_float(long_bw[i])) + weight_offset);
            check(std::abs(static_cast<double>(long_fout[i]) - fexp) <= 3e-5 * std::abs(fexp));
            check(std::abs(static_cast<double>(long_bout[i]) - bexp) <= 3e-5 * std::abs(bexp));
            check(long_falias[i] == long_fout[i]);
            check(long_balias[i] == long_bout[i]);
        }
    }

    std::array<float, count> normalized = rms_in;
    float_rms_scale_inplace(normalized.data(), epsilon, count);
    for (uint32_t i = 0; i < count; ++i)
        check_near(normalized[i], rms_in[i] * inv_rms, 2e-4f);
    float_rms_scale_inplace(normalized.data(), epsilon, 0);

    ActivationBuffer batch(3, count);
    for (size_t row = 0; row < batch.rows(); ++row)
    {
        for (uint32_t col = 0; col < count; ++col)
            batch.row(row)[col] = rms_in[col] * static_cast<float>(row + 1);
    }
    for (DType dtype : {DType::Float32, DType::BFloat16})
    {
        const TensorData w = make_weight(dtype, std::vector<float>(float_w.begin(), float_w.end()));
        const ActivationBuffer expected = forward_rms_norm(batch, w, epsilon, weight_offset);
        ActivationBuffer inplace = batch;
        const std::byte* storage = inplace.bytes().data();
        forward_rms_norm(inplace, w, epsilon, inplace, weight_offset);
        check(inplace.bytes().data() == storage && inplace.rows() == batch.rows() && inplace.columns() == batch.columns());
        for (size_t row = 0; row < batch.rows(); ++row)
        {
            for (uint32_t col = 0; col < count; ++col)
                check_near(inplace.row(row)[col], expected.row(row)[col], 0.0f);
        }
    }

    std::array<float, count> l2_vals = {};
    for (uint32_t i = 0; i < count; ++i)
        l2_vals[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.125f;
    float l2_sq = 0.0f;
    for (float value : l2_vals)
        l2_sq += value * value;
    const float l2_inv = 1.0f / std::sqrt(l2_sq + 1e-6f);
    const std::array<float, count> l2_in = l2_vals;
    float_l2_scale_inplace(l2_vals.data(), 1e-6f, count);
    for (uint32_t i = 0; i < count; ++i)
        check_near(l2_vals[i], l2_in[i] * l2_inv, 2e-5f);
    float_l2_scale_inplace(l2_vals.data(), 1e-6f, 0);

    // Mutate norm weights in-place at the same address to verify no stale pointer caching.
    TensorData aba_w = make_weight(DType::Float32, std::vector<float>(count, 1.0f));
    TensorData aba_b = make_weight(DType::Float32, std::vector<float>(count, 0.0f));
    const ActivationBuffer rms_first = forward_rms_norm(batch, aba_w, epsilon, 0.0f);
    const ActivationBuffer ln_first = forward_layer_norm(batch, aba_w, aba_b, epsilon);
    std::fill(aba_w.float32_data.begin(), aba_w.float32_data.end(), 2.0f);
    std::fill(aba_b.float32_data.begin(), aba_b.float32_data.end(), 0.5f);
    const ActivationBuffer rms_second = forward_rms_norm(batch, aba_w, epsilon, 0.0f);
    const ActivationBuffer ln_second = forward_layer_norm(batch, aba_w, aba_b, epsilon);
    for (uint32_t col = 0; col < count; ++col)
    {
        check_near(rms_second.row(0)[col], rms_first.row(0)[col] * 2.0f, 1e-5f);
        check_near(ln_second.row(0)[col], ln_first.row(0)[col] * 2.0f + 0.5f, 1e-5f);
    }
}

void test_softmax_kernels()
{
    const auto verify_softmax = [](uint32_t sm_rows, uint32_t sm_cols) {
        std::vector<float> vals(static_cast<size_t>(sm_rows) * sm_cols);
        std::vector<float> ref(static_cast<size_t>(sm_rows) * sm_cols);
        for (uint32_t row = 0; row < sm_rows; ++row)
        {
            float row_max = -std::numeric_limits<float>::infinity();
            for (uint32_t col = 0; col < sm_cols; ++col)
            {
                const float v = static_cast<float>(static_cast<int>((row * 7 + col) % 11) - 5) * 0.25f;
                vals[static_cast<size_t>(row) * sm_cols + col] = v;
                row_max = std::max(row_max, v);
            }
            float row_sum = 0.0f;
            for (uint32_t col = 0; col < sm_cols; ++col)
            {
                const float e = std::exp(vals[static_cast<size_t>(row) * sm_cols + col] - row_max);
                ref[static_cast<size_t>(row) * sm_cols + col] = e;
                row_sum += e;
            }
            for (uint32_t col = 0; col < sm_cols; ++col)
                ref[static_cast<size_t>(row) * sm_cols + col] /= row_sum;
        }
        softmax_inplace(vals.data(), sm_rows, sm_cols);
        for (size_t i = 0; i < vals.size(); ++i)
            check_near(vals[i], ref[i], 1e-5f);
    };
    verify_softmax(2, 23);
    verify_softmax(4, 128);

    constexpr uint32_t micro_cols = 23;
    std::array<float, micro_cols> micro_sm = {};
    for (uint32_t col = 0; col < micro_cols; ++col)
        micro_sm[col] = static_cast<float>(static_cast<int>(col % 9) - 4) * 0.375f;
    constexpr float scale = 0.625f;
    const float max_val = f32_scale_max(micro_sm.data(), scale, micro_cols);
    const float sum_val = f32_softmax(micro_sm.data(), micro_cols, max_val);
    float expected_sum = 0.0f;
    for (uint32_t col = 0; col < micro_cols; ++col)
        expected_sum += std::exp(static_cast<float>(static_cast<int>(col % 9) - 4) * 0.375f * scale - max_val);
    check_near(sum_val, expected_sum, 1e-5f);
}

void test_f32_linear_ncnn_pack()
{
    constexpr uint32_t in_cols = 64;
    constexpr uint32_t out_cols = 64;
    TensorData weight;
    weight.dtype = DType::Float32;
    weight.shape = {out_cols, in_cols};
    weight.float32_data.resize(static_cast<size_t>(out_cols) * in_cols);
    for (uint32_t r = 0; r < out_cols; ++r)
    {
        for (uint32_t c = 0; c < in_cols; ++c)
            weight.float32_data[static_cast<size_t>(r) * in_cols + c] = static_cast<float>(static_cast<int>((r * 5 + c * 3) % 13) - 6) * 0.0625f;
    }

    const auto make_input = [&](uint32_t rows) {
        ActivationBuffer input(rows, in_cols);
        for (uint32_t r = 0; r < rows; ++r)
        {
            for (uint32_t c = 0; c < in_cols; ++c)
                input.row(r)[c] = static_cast<float>(static_cast<int>((r * 7 + c) % 9) - 4) * 0.125f;
        }
        return input;
    };
    const auto check_out = [&](const ActivationBuffer& actual, const ActivationBuffer& ref) {
        check(actual.rows() == ref.rows() && actual.columns() == ref.columns());
        for (uint32_t r = 0; r < actual.rows(); ++r)
        {
            for (uint32_t c = 0; c < actual.columns(); ++c)
                check_near(actual.row(r)[c], ref.row(r)[c], 1e-4f);
        }
    };

    const bool expect_pack = cpu_macro_ops().f32_linear != nullptr;
    const uint64_t expected_pack_bytes = expect_pack ? static_cast<uint64_t>(out_cols) * in_cols * sizeof(float) : 0;
    CompiledOperatorTable table;
    CompiledOperator& owner = table.at_mutable(table.allocate());
    for (uint32_t rows : {32u, 8u, 7u, 1u})
    {
        const ActivationBuffer input = make_input(rows);
        ActivationBuffer packed_out, ref_out;
        forward_linear(weight, input, packed_out, OptimizationCpuPackedWeights, &owner, ExecutionBackend::Cpu);
        forward_linear(weight, input, ref_out, 0, nullptr, ExecutionBackend::Cpu);
        check((owner.cpu.packed != nullptr) == expect_pack);
        check(table.cpu_packed_bytes() == expected_pack_bytes);
        if (expect_pack)
            check(owner.cpu.packed->bytes() == expected_pack_bytes);
        check_out(packed_out, ref_out);

        const auto cached_pack = owner.cpu.packed;
        forward_linear(weight, input, packed_out, OptimizationCpuPackedWeights, &owner, ExecutionBackend::Cpu);
        if (expect_pack)
            check(owner.cpu.packed.get() == cached_pack.get());
        check_out(packed_out, ref_out);
    }

    owner.cpu.release_host_packs();
    check(table.cpu_packed_bytes() == 0);

    const ActivationBuffer input32 = make_input(32);
    ActivationBuffer device_out, ref_out;
    CompiledOperator device_only;
    device_only.cpu.residency = WeightResidencyPolicy::DeviceOnly;
    forward_linear(weight, input32, device_out, OptimizationCpuPackedWeights, &device_only, ExecutionBackend::Cpu);
    forward_linear(weight, input32, ref_out, 0, nullptr, ExecutionBackend::Cpu);
    check(device_only.cpu.packed == nullptr);
    check_out(device_out, ref_out);

    CpuOperatorArtifacts hybrid_art;
    hybrid_art.residency = WeightResidencyPolicy::HybridDual;
    check(hybrid_art.allows_cpu_pack(1024ull * 1024, false));
    check(!hybrid_art.allows_cpu_pack(32ull * 1024 * 1024, false));
    check(hybrid_art.allows_cpu_pack(32ull * 1024 * 1024, true));

    // Exercise unaligned prefill dimensions across ncnn::Gemm / InnerProduct packing.
    TensorData odd_w;
    odd_w.dtype = DType::Float32;
    odd_w.shape = {67, 65};
    odd_w.float32_data.resize(67u * 65u);
    for (uint32_t i = 0; i < odd_w.float32_data.size(); ++i)
        odd_w.float32_data[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.0625f;
    ActivationBuffer odd_in(10, 65);
    for (uint32_t r = 0; r < 10; ++r)
    {
        for (uint32_t c = 0; c < 65; ++c)
            odd_in.row(r)[c] = static_cast<float>(static_cast<int>((r * 11 + c * 3) % 13) - 6) * 0.125f;
    }
    CompiledOperatorTable odd_table;
    CompiledOperator& odd_owner = odd_table.at_mutable(odd_table.allocate());
    ActivationBuffer odd_packed, odd_ref;
    forward_linear(odd_w, odd_in, odd_packed, OptimizationCpuPackedWeights, &odd_owner, ExecutionBackend::Cpu);
    forward_linear(odd_w, odd_in, odd_ref, 0, nullptr, ExecutionBackend::Cpu);
    check_out(odd_packed, odd_ref);

    // Ensure an OpenMP parallel region never poisons a cached >512K linear pack.
    TensorData big_w;
    big_w.dtype = DType::Float32;
    big_w.shape = {512, 1024};
    big_w.float32_data.resize(512u * 1024u);
    for (uint32_t i = 0; i < big_w.float32_data.size(); ++i)
        big_w.float32_data[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.03125f;
    ActivationBuffer big_in(8, 1024);
    for (uint32_t r = 0; r < 8; ++r)
        for (uint32_t c = 0; c < 1024; ++c)
            big_in.row(r)[c] = static_cast<float>(static_cast<int>((r * 7 + c) % 11) - 5) * 0.0625f;
    CompiledOperatorTable omp_table;
    CompiledOperator& omp_owner = omp_table.at_mutable(omp_table.allocate());
    ActivationBuffer omp_cold, omp_warm, big_serial, big_ref;
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        forward_linear(big_w, big_in, omp_cold, OptimizationCpuPackedWeights, &omp_owner, ExecutionBackend::Cpu);
    }
    forward_linear(big_w, big_in, big_serial, OptimizationCpuPackedWeights, &omp_owner, ExecutionBackend::Cpu);
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        forward_linear(big_w, big_in, omp_warm, OptimizationCpuPackedWeights, &omp_owner, ExecutionBackend::Cpu);
    }
    forward_linear(big_w, big_in, big_ref, 0, nullptr, ExecutionBackend::Cpu);
    check_out(omp_cold, big_ref);
    check_out(big_serial, big_ref);
    check_out(omp_warm, big_ref);
}

void test_vector_scale_add()
{
    std::array<float, 17> sa_out = {};
    std::array<float, 17> sa_in = {};
    std::array<float, 17> sa_exp = {};
    constexpr float sa_scale = -0.375f;
    for (size_t i = 0; i < sa_out.size(); ++i)
    {
        sa_out[i] = static_cast<float>(i) * 0.125f - 0.75f;
        sa_in[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
        sa_exp[i] = sa_out[i] + sa_scale * sa_in[i];
    }
    float_scaled_add(sa_out.data(), sa_in.data(), sa_scale, static_cast<uint32_t>(sa_out.size()));
    for (size_t i = 0; i < sa_out.size(); ++i)
        check_near(sa_out[i], sa_exp[i], 1e-6f);

    std::array<float, 19> values = {};
    std::array<float, 19> output = {};
    std::array<float, 19> expected_values = {};
    std::array<float, 19> expected_output = {};
    constexpr float value_scale = 0.625f;
    constexpr float output_scale = -0.375f;
    for (size_t index = 0; index < values.size(); ++index)
    {
        values[index] = static_cast<float>(static_cast<int>(index % 11) - 5)
                        * 0.125f;
        output[index] = static_cast<float>(static_cast<int>(index % 7) - 3)
                        * 0.25f;
        expected_values[index] = values[index] * value_scale;
        expected_output[index] = output[index]
                                 + output_scale * expected_values[index];
    }
    scale_add(values.data(),
              value_scale,
              output.data(),
              output_scale,
              static_cast<uint32_t>(values.size()));
    for (size_t index = 0; index < values.size(); ++index)
    {
        check_near(values[index], expected_values[index], 1e-6f);
        check_near(output[index], expected_output[index], 1e-6f);
    }

    std::array<float, 19> recurrent = {};
    std::array<float, 19> delta = {};
    std::array<float, 19> accumulated = {};
    std::array<float, 19> expected_recurrent = {};
    std::array<float, 19> expected_accumulated = {};
    constexpr float input_scale = 0.375f;
    constexpr float accumulate_scale = -0.625f;
    for (size_t index = 0; index < recurrent.size(); ++index)
    {
        recurrent[index] = static_cast<float>(static_cast<int>(index % 13) - 6)
                           * 0.125f;
        delta[index] = static_cast<float>(static_cast<int>(index % 7) - 3)
                       * 0.25f;
        accumulated[index] = static_cast<float>(static_cast<int>(index % 11) - 5)
                             * 0.0625f;
        const float product = delta[index] * input_scale;
        expected_recurrent[index] = recurrent[index] + product;
        expected_accumulated[index] = accumulated[index]
                                      + accumulate_scale * expected_recurrent[index];
    }
    scaled_acc(recurrent.data(),
               delta.data(),
               input_scale,
               accumulated.data(),
               accumulate_scale,
               static_cast<uint32_t>(recurrent.size()));
    for (size_t index = 0; index < recurrent.size(); ++index)
    {
        check_near(recurrent[index], expected_recurrent[index], 1e-6f);
        check_near(accumulated[index], expected_accumulated[index], 1e-6f);
    }

    // Multiplication must round before the state update; fusing it would
    // leave 2^-46 instead of zero in every SIMD lane and the scalar tail.
    recurrent.fill(-0x1.000004p0f);
    delta.fill(0x1.000002p0f);
    accumulated.fill(0.0f);
    scaled_acc(recurrent.data(),
               delta.data(),
               0x1.000002p0f,
               accumulated.data(),
               1.0f,
               static_cast<uint32_t>(recurrent.size()));
    for (size_t index = 0; index < recurrent.size(); ++index)
    {
        check(recurrent[index] == 0.0f);
        check(accumulated[index] == 0.0f);
    }

    std::array<float, 7> special_recurrent = {
        0.0f,
        -0.0f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::denorm_min(),
        1.25f};
    const std::array<float, 7> special_delta = {
        0.0f,
        -0.0f,
        -0.0f,
        0.0f,
        0.5f,
        std::numeric_limits<float>::denorm_min(),
        -0.5f};
    std::array<float, 7> special_output = {0.0f, -0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -0.75f};
    scaled_acc(special_recurrent.data(),
               special_delta.data(),
               0.5f,
               special_output.data(),
               1.0f,
               static_cast<uint32_t>(special_recurrent.size()));
    check(special_recurrent[0] == 0.0f && !std::signbit(special_recurrent[0]));
    check(special_recurrent[1] == 0.0f && std::signbit(special_recurrent[1]));
    check(std::isinf(special_recurrent[2]) && !std::signbit(special_recurrent[2]));
    check(std::isinf(special_recurrent[3]) && std::signbit(special_recurrent[3]));
    check(std::isnan(special_recurrent[4]));
    check(special_recurrent[5] == 0.0f
          || special_recurrent[5] == std::numeric_limits<float>::denorm_min());
    check(special_recurrent[6] == 1.0f);
    check(special_output[0] == 0.0f && !std::signbit(special_output[0]));
    check(special_output[1] == 0.0f && std::signbit(special_output[1]));
    check(std::isinf(special_output[2]) && !std::signbit(special_output[2]));
    check(std::isinf(special_output[3]) && std::signbit(special_output[3]));
    check(std::isnan(special_output[4]));
    check(special_output[5] == 0.0f
          || special_output[5] == std::numeric_limits<float>::denorm_min());
    check(special_output[6] == 0.25f);

    std::array<float, 23> fsa_out = {};
    std::array<float, 23> fsa_in = {};
    constexpr float fsa_out_scale = -0.375f;
    constexpr float fsa_in_scale = 0.625f;
    for (size_t index = 0; index < fsa_out.size(); ++index)
    {
        fsa_out[index] = static_cast<float>(static_cast<int>(index % 13) - 6) * 0.125f;
        fsa_in[index] = static_cast<float>(static_cast<int>(index % 17) - 8) * 0.0625f;
    }
    std::array<float, 23> fsa_exp = fsa_out;
    for (size_t index = 0; index < fsa_exp.size(); ++index)
        fsa_exp[index] = fsa_exp[index] * fsa_out_scale + fsa_in[index] * fsa_in_scale;
    float_scale_add(fsa_out.data(), fsa_out_scale, fsa_in.data(), fsa_in_scale, static_cast<uint32_t>(fsa_out.size()));
    for (size_t index = 0; index < fsa_out.size(); ++index)
        check_near(fsa_out[index], fsa_exp[index], 1e-6f);

    std::array<float, 35> ws_in = {};
    std::array<float, 35> ws_f32_w = {};
    std::array<uint16_t, 35> ws_bf16_w = {};
    std::array<float, 35> ws_f32_out = {};
    std::array<float, 35> ws_bf16_out = {};
    constexpr float ws_scale = 0.3125f;
    constexpr float ws_offset = 0.125f;
    for (size_t index = 0; index < ws_in.size(); ++index)
    {
        ws_in[index] = static_cast<float>(static_cast<int>(index % 9) - 4) * 0.1875f;
        ws_f32_w[index] = static_cast<float>(static_cast<int>(index % 7) - 3) * 0.25f;
        ws_bf16_w[index] = float_to_bfloat16(ws_f32_w[index]);
    }
    float_weighted_scale(ws_f32_out.data(), ws_in.data(), ws_f32_w.data(), ws_scale, ws_offset, static_cast<uint32_t>(ws_in.size()));
    bfloat16_weighted_scale(ws_bf16_out.data(), ws_in.data(), ws_bf16_w.data(), ws_scale, ws_offset, static_cast<uint32_t>(ws_in.size()));
    for (size_t index = 0; index < ws_in.size(); ++index)
    {
        check_near(ws_f32_out[index], ws_in[index] * ws_scale * (ws_f32_w[index] + ws_offset), 1e-6f);
        check_near(ws_bf16_out[index], ws_in[index] * ws_scale * (bfloat16_to_float(ws_bf16_w[index]) + ws_offset), 1e-6f);
    }
    float_weighted_scale(ws_in.data(), ws_in.data(), ws_f32_w.data(), ws_scale, ws_offset, static_cast<uint32_t>(ws_in.size()));
    for (size_t index = 0; index < ws_in.size(); ++index)
        check_near(ws_in[index], ws_f32_out[index], 1e-6f);
}

void test_float_dot()
{
    std::array<float, 137> left = {};
    std::array<float, 137> right = {};
    float expected = 0.0f;
    for (size_t index = 0; index < left.size(); ++index)
    {
        left[index] = static_cast<float>(static_cast<int>(index % 19) - 9) * 0.125f;
        right[index] = static_cast<float>(static_cast<int>(index % 11) - 5) * 0.0625f;
        expected += left[index] * right[index];
    }
    check_near(float_dot(left.data(), right.data(), static_cast<uint32_t>(left.size())),
               expected,
               1e-4f);
    check_near(float_dot(left.data(), right.data(), 0), 0.0f, 1e-6f);

    // Exercise unaligned inputs, SIMD boundaries and long reductions against
    // a double-precision reference instead of another float kernel.
    for (uint32_t count : {0u, 1u, 3u, 4u, 5u, 15u, 16u, 17u, 31u, 32u, 33u, 127u, 129u, 1024u, 1027u, 4099u})
    {
        std::vector<float> a(count + 1, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> b(count + 1, std::numeric_limits<float>::quiet_NaN());
        double reference = 0.0;
        double magnitude = 0.0;
        for (uint32_t index = 0; index < count; ++index)
        {
            a[index + 1] = static_cast<float>(static_cast<int>((index * 17 + 3) % 101) - 50) / 57.0f;
            b[index + 1] = static_cast<float>(static_cast<int>((index * 23 + 7) % 97) - 48) / 61.0f;
            const double product = static_cast<double>(a[index + 1]) * b[index + 1];
            reference += product;
            magnitude += std::abs(product);
        }
        const float tolerance = static_cast<float>(8.0 * std::numeric_limits<float>::epsilon()
                                                   * std::max(1.0, magnitude));
        check_near(float_dot(a.data() + 1, b.data() + 1, count),
                   static_cast<float>(reference), tolerance);
    }
}

void test_dense_gemm_tails()
{
    constexpr float sentinel = 12345.5f;
    for (uint32_t kernel = 0; kernel < 3; ++kernel)
    {
        const bool bfloat16 = kernel == 2;
        const uint32_t tile_size = kernel == 0 ? 4 : 8;
        for (uint32_t columns : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 15u, 16u, 17u, 31u, 33u, 129u, 1026u, 1027u})
        {
            for (uint32_t tokens = 0; tokens <= 4; ++tokens)
            {
                for (uint32_t outputs = 0; outputs <= tile_size; ++outputs)
                {
                    const size_t weight_stride = columns + 3;
                    const size_t input_stride = columns + 5;
                    const size_t output_stride = tile_size + 3;
                    std::vector<float> weights(tile_size * weight_stride + 1, std::numeric_limits<float>::quiet_NaN());
                    std::vector<uint16_t> bfloat16_weights(weights.size(), float_to_bfloat16(std::numeric_limits<float>::quiet_NaN()));
                    std::vector<float> input(4 * input_stride + 1, std::numeric_limits<float>::quiet_NaN());
                    std::vector<float> output(4 * output_stride + 2, sentinel);
                    for (uint32_t row = 0; row < outputs; ++row)
                        for (uint32_t column = 0; column < columns; ++column)
                        {
                            weights[1 + row * weight_stride + column] = static_cast<float>(static_cast<int>((row * 11 + column * 7) % 37) - 18) / 23.0f;
                            if (bfloat16)
                            {
                                const size_t index = 1 + row * weight_stride + column;
                                bfloat16_weights[index] = float_to_bfloat16(weights[index]);
                                weights[index] = bfloat16_to_float(bfloat16_weights[index]);
                            }
                        }
                    for (uint32_t token = 0; token < tokens; ++token)
                        for (uint32_t column = 0; column < columns; ++column)
                            input[1 + token * input_stride + column] = static_cast<float>(static_cast<int>((token * 13 + column * 17) % 41) - 20) / 29.0f;
                    if (bfloat16)
                        bfloat16_gemm_4x8(bfloat16_weights.data() + 1, weight_stride, input.data() + 1, input_stride,
                                          columns, outputs, tokens, output.data() + 1, output_stride);
                    else if (tile_size == 4)
                        float_gemm_4x4(weights.data() + 1, weight_stride, input.data() + 1, input_stride,
                                       columns, outputs, tokens, output.data() + 1, output_stride);
                    else
                        float_gemm_4x8(weights.data() + 1, weight_stride, input.data() + 1, input_stride,
                                       columns, outputs, tokens, output.data() + 1, output_stride);
                    check(output.front() == sentinel && output.back() == sentinel);
                    for (uint32_t token = 0; token < 4; ++token)
                    {
                        for (size_t row = 0; row < output_stride; ++row)
                        {
                            const float actual = output[1 + token * output_stride + row];
                            if (token >= tokens || row >= outputs)
                            {
                                check(actual == sentinel);
                                continue;
                            }
                            double reference = 0.0;
                            double magnitude = 0.0;
                            for (uint32_t column = 0; column < columns; ++column)
                            {
                                const double product = static_cast<double>(weights[1 + row * weight_stride + column])
                                                       * input[1 + token * input_stride + column];
                                reference += product;
                                magnitude += std::abs(product);
                            }
                            const float tolerance = static_cast<float>(8.0 * std::numeric_limits<float>::epsilon()
                                                                       * std::max(1.0, magnitude));
                            check_near(actual, static_cast<float>(reference), tolerance);
                        }
                    }
                }
            }
        }
    }

    struct Shape
    {
        uint32_t rows;
        uint32_t input_columns;
        uint32_t output_columns;
    };
    constexpr std::array shapes = {
        Shape{31, 33, 65},
        Shape{32, 255, 129},
        Shape{32, 256, 64},
        Shape{63, 257, 257},
        Shape{64, 257, 257},
        Shape{65, 257, 257},
        Shape{33, 256, 63},
        Shape{33, 257, 64},
        Shape{33, 511, 129},
        Shape{33, 512, 65},
        Shape{32, 513, 65},
        Shape{128, 1025, 129},
        Shape{128, 1027, 257},
        Shape{128, 2047, 129},
        Shape{128, 2048, 65},
        Shape{65, 2048, 513},
        Shape{128, 33, 129},
        Shape{31, 2048, 129},
        Shape{33, 255, 129},
        Shape{1, 513, 1025},
        Shape{1, 1023, 1025},
        Shape{1, 1024, 2048},
        Shape{1, 1024, 2049},
        Shape{32, 513, 257},
        Shape{33, 1025, 513},
        Shape{32, 2049, 257},
        Shape{32, 4097, 257},
        Shape{31, 4097, 257},
    };
    ActivationBuffer output;
    ActivationBuffer quantized_input_scratch(2, 7);
    for (size_t row = 0; row < quantized_input_scratch.rows(); ++row)
    {
        for (uint32_t column = 0; column < quantized_input_scratch.columns(); ++column)
            quantized_input_scratch.row(row)[column] = static_cast<float>(row * 7 + column) + 0.5f;
    }
    const auto check_scratch = [&] {
        check(quantized_input_scratch.rows() == 2);
        check(quantized_input_scratch.columns() == 7);
        for (size_t row = 0; row < quantized_input_scratch.rows(); ++row)
        {
            for (uint32_t column = 0; column < quantized_input_scratch.columns(); ++column)
            {
                check(quantized_input_scratch.row(row)[column]
                      == static_cast<float>(row * 7 + column) + 0.5f);
            }
        }
    };
    const auto check_reference = [](const TensorData& matrix,
                                    const TensorData* bias,
                                    const ActivationBuffer& input,
                                    const ActivationBuffer& actual) {
        check(actual.rows() == input.rows());
        check(actual.columns() == matrix.shape[0]);
        for (size_t row = 0; row < input.rows(); ++row)
        {
            for (uint32_t output_column = 0; output_column < matrix.shape[0]; ++output_column)
            {
                double reference = 0.0;
                double magnitude = 0.0;
                if (bias)
                {
                    const double bias_value = bias->dtype == DType::Float32
                                                  ? bias->float32_values()[output_column]
                                                  : bfloat16_to_float(bias->bfloat16_values()[output_column]);
                    reference = bias_value;
                    magnitude = std::abs(bias_value);
                }
                for (uint32_t input_column = 0; input_column < matrix.shape[1]; ++input_column)
                {
                    const size_t weight_index = static_cast<size_t>(output_column) * matrix.shape[1]
                                                + input_column;
                    const double weight = matrix.dtype == DType::Float32
                                              ? matrix.float32_values()[weight_index]
                                              : bfloat16_to_float(matrix.bfloat16_values()[weight_index]);
                    const double product = weight * input.row(row)[input_column];
                    reference += product;
                    magnitude += std::abs(product);
                }
                const float tolerance = static_cast<float>(8.0 * std::numeric_limits<float>::epsilon()
                                                           * std::max(1.0, magnitude));
                check_near(actual.row(row)[output_column], static_cast<float>(reference), tolerance);
            }
        }
    };

    for (uint32_t requested_threads : {1u, 2u, 8u})
    {
        CpuOpenMpThreadLimitScope thread_limit;
        thread_limit.set(requested_threads);
        for (size_t shape_index = 0; shape_index < shapes.size(); ++shape_index)
        {
            const Shape shape = shapes[shape_index];
            ActivationBuffer input(shape.rows, shape.input_columns);
            for (size_t row = 0; row < input.rows(); ++row)
            {
                for (uint32_t column = 0; column < input.columns(); ++column)
                {
                    const int value = static_cast<int>((row * 19 + column * 7 + shape_index * 11) % 43) - 21;
                    input.row(row)[column] = static_cast<float>(value) * 0.00390625f;
                }
            }
            for (uint32_t dtype_index = 0; dtype_index < 2; ++dtype_index)
            {
                const bool bfloat16 = dtype_index == 1;
                TensorData matrix;
                matrix.dtype = bfloat16 ? DType::BFloat16 : DType::Float32;
                matrix.shape = {shape.output_columns, shape.input_columns};
                if (bfloat16)
                    matrix.bfloat16_data.resize(matrix.element_count());
                else
                    matrix.float32_data.resize(matrix.element_count());
                for (uint32_t output_column = 0; output_column < shape.output_columns; ++output_column)
                {
                    for (uint32_t input_column = 0; input_column < shape.input_columns; ++input_column)
                    {
                        const size_t index = static_cast<size_t>(output_column) * shape.input_columns
                                             + input_column;
                        const int value = static_cast<int>((index * 13 + shape_index * 17) % 61) - 30;
                        const float weight = static_cast<float>(value) * 0.003125f;
                        if (bfloat16)
                            matrix.bfloat16_data[index] = float_to_bfloat16(weight);
                        else
                            matrix.float32_data[index] = weight;
                    }
                }

                TensorData bias;
                const bool use_bias = (shape_index + dtype_index) % 2 == 0;
                const TensorData* bias_pointer = nullptr;
                if (use_bias)
                {
                    bias.dtype = shape_index % 2 == 0 ? DType::Float32 : DType::BFloat16;
                    bias.shape = {shape.output_columns};
                    if (bias.dtype == DType::Float32)
                        bias.float32_data.resize(shape.output_columns);
                    else
                        bias.bfloat16_data.resize(shape.output_columns);
                    for (uint32_t column = 0; column < shape.output_columns; ++column)
                    {
                        const int value = static_cast<int>((column * 11 + shape_index * 5) % 19) - 9;
                        const float bias_value = static_cast<float>(value) * 0.0078125f;
                        if (bias.dtype == DType::Float32)
                            bias.float32_data[column] = bias_value;
                        else
                            bias.bfloat16_data[column] = float_to_bfloat16(bias_value);
                    }
                    bias_pointer = &bias;
                }

                if (requested_threads == 2
                    && shape.rows == 128
                    && shape.input_columns == 1025
                    && shape.output_columns == 129)
                {
                    const uint64_t operation_count = static_cast<uint64_t>(shape.rows)
                                                     * shape.input_columns * shape.output_columns;
                    check(cpu_linear_team_size(operation_count, matrix.dtype)
                          == static_cast<int>(cpu_linear_num_threads()));
                }

                const auto run_linear = [&] {
                    if (bias_pointer)
                    {
                        forward_linear(matrix,
                                       *bias_pointer,
                                       input,
                                       output,
                                       g_test_optimization_flags,
                                       nullptr,
                                       ExecutionBackend::Cpu,
                                       &quantized_input_scratch);
                    }
                    else
                    {
                        forward_linear(matrix,
                                       input,
                                       output,
                                       g_test_optimization_flags,
                                       nullptr,
                                       ExecutionBackend::Cpu,
                                       &quantized_input_scratch);
                    }
                    check_reference(matrix, bias_pointer, input, output);
                    check_scratch();
                };

#if defined(__APPLE__) && TARGET_OS_OSX && defined(__MAC_15_0)
                if (bfloat16
                    && ((requested_threads == 1
                         && shape.rows == 128
                         && shape.input_columns == 1025
                         && shape.output_columns == 129)
                        || (shape.rows == 65
                            && shape.input_columns == 2048
                            && shape.output_columns == 513)))
                {
                    if (__builtin_available(macOS 15.0, *))
                    {
                        const BLAS_THREADING previous_threading = BLASGetThreading();
                        for (BLAS_THREADING initial_threading : {BLAS_THREADING_MULTI_THREADED,
                                                                 BLAS_THREADING_SINGLE_THREADED})
                        {
                            const BLAS_THREADING previous_mode = BLASGetThreading();
                            const int set_status = BLASSetThreading(initial_threading);
                            const BLAS_THREADING expected_mode = set_status == 0
                                                                     ? initial_threading
                                                                     : previous_mode;
                            run_linear();
                            check(BLASGetThreading() == expected_mode);
                        }
                        (void)BLASSetThreading(previous_threading);
                        check(BLASGetThreading() == previous_threading);
                    }
                    else
                    {
                        run_linear();
                    }
                }
                else
#endif
                {
                    run_linear();
                }
            }
        }
    }
}

void test_float_exp()
{
    for (int step = -80; step <= 80; ++step)
    {
        const float value = static_cast<float>(step) * 0.25f;
        const float expected = std::exp(value);
        const float tolerance = std::max(1e-6f, std::abs(expected) * 5e-4f);
        check_near(float_approximate_exp(value), expected, tolerance);
    }
    check(std::isinf(float_approximate_exp(104.0f)));
    check(float_approximate_exp(-104.0f) == 0.0f);
    check(std::isnan(float_approximate_exp(std::numeric_limits<float>::quiet_NaN())));
    std::array<float, 37> values = {};
    std::array<float, 37> expected = {};
    for (size_t index = 0; index < values.size(); ++index)
    {
        values[index] = -6.0f + static_cast<float>(index) * 0.25f;
        expected[index] = std::exp(values[index]);
    }
    float_exp_inplace(values.data(), static_cast<uint32_t>(values.size()));
    for (size_t index = 0; index < values.size(); ++index)
        check_near(values[index], expected[index], 2e-4f);
    float_exp_inplace(values.data(), 0);

    for (uint32_t count : {4u, 5u, 7u, 8u, 9u})
    {
        std::array<float, 9> short_values = {};
        for (uint32_t index = 0; index < count; ++index)
            short_values[index] = -3.0f + static_cast<float>(index) * 0.75f;
        float_exp_inplace(short_values.data(), count);
        for (uint32_t index = 0; index < count; ++index)
            check_near(short_values[index], std::exp(-3.0f + static_cast<float>(index) * 0.75f), 2e-4f);
    }

    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float positive_104 = 104.0f;
    const float negative_104 = -104.0f;
    const float positive_88 = 88.72f;
    const float negative_88 = -88.72f;
    const std::array<float, 17> edge_values = {
        0.0f,
        -0.0f,
        infinity,
        -infinity,
        nan,
        positive_104,
        std::nextafter(positive_104, -infinity),
        std::nextafter(positive_104, infinity),
        negative_104,
        std::nextafter(negative_104, 0.0f),
        std::nextafter(negative_104, -infinity),
        positive_88,
        std::nextafter(positive_88, 0.0f),
        std::nextafter(positive_88, infinity),
        negative_88,
        std::nextafter(negative_88, 0.0f),
        std::nextafter(negative_88, -infinity),
    };
    const auto check_exp = [](float actual, float expected) {
        if (std::isnan(expected))
        {
            check(std::isnan(actual));
        }
        else if (std::isinf(expected))
        {
            check(std::isinf(actual) && std::signbit(actual) == std::signbit(expected));
        }
        else if (expected == 0.0f)
        {
            check(actual == 0.0f);
        }
        else
        {
            const float tolerance = std::max(std::numeric_limits<float>::denorm_min() * 4.0f,
                                             std::abs(expected) * 5e-4f);
            check_near(actual, expected, tolerance);
        }
    };
    std::array<float, 17> edge_actual = edge_values;
    float_exp_inplace(edge_actual.data(), static_cast<uint32_t>(edge_actual.size()));
    for (size_t index = 0; index < edge_actual.size(); ++index)
        check_exp(edge_actual[index], float_approximate_exp(edge_values[index]));
}

void test_int8_float_dot()
{
    std::array<int8_t, 137> left = {};
    std::array<float, 137> right = {};
    float expected = 0.0f;
    for (size_t index = 0; index < left.size(); ++index)
    {
        left[index] = static_cast<int8_t>(static_cast<int>(index % 23) - 11);
        right[index] = static_cast<float>(static_cast<int>(index % 17) - 8)
                       * 0.0625f;
        expected += static_cast<float>(left[index]) * right[index];
    }
    check_near(int8_float_dot(left.data(), right.data(), static_cast<uint32_t>(left.size())),
               expected,
               1e-4f);
    check_near(int8_float_dot(left.data(), right.data(), 0), 0.0f, 1e-6f);

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    if ((cpu_isa_flags() & CpuIsaX86Avx2Fma) != 0)
    {
        // Exercise AVX2 directly so AVX512-capable hosts cannot mask its tail path.
        check_near(avx2_int8_float_dot(left.data(), right.data(), static_cast<uint32_t>(left.size())),
                   expected,
                   1e-4f);
        constexpr std::array<uint32_t, 23> counts = {
            0,
            1,
            4,
            7,
            8,
            9,
            12,
            15,
            16,
            23,
            24,
            31,
            32,
            33,
            39,
            40,
            47,
            48,
            55,
            56,
            63,
            64,
            137,
        };
        std::array<int8_t, 137> avx2_left = {};
        std::array<float, 137> avx2_right = {};
        for (size_t index = 0; index < avx2_left.size(); ++index)
        {
            avx2_left[index] = static_cast<int8_t>(index % 13 + 1);
            avx2_right[index] = static_cast<float>(index % 7 + 1) * 0.125f;
        }
        for (const uint32_t count : counts)
        {
            float avx2_expected = 0.0f;
            for (uint32_t index = 0; index < count; ++index)
            {
                avx2_expected += static_cast<float>(avx2_left[index])
                                 * avx2_right[index];
            }
            check_near(avx2_int8_float_dot(avx2_left.data(), avx2_right.data(), count),
                       avx2_expected,
                       1e-4f);
        }
    }
#endif
}

void test_hyper_connection_vector_kernels()
{
    constexpr uint32_t hidden_size = 19;
    std::array<float, hidden_size * 4> input = {};
    std::array<float, hidden_size> reduced = {};
    constexpr std::array<float, 4> pre = {0.25f, -0.5f, 0.75f, 1.25f};
    for (size_t index = 0; index < input.size(); ++index)
        input[index] = static_cast<float>(static_cast<int>(index % 13) - 6) * 0.125f;
    float_hc_pre_4(reduced.data(), input.data(), pre[0], pre[1], pre[2], pre[3], hidden_size);
    for (uint32_t index = 0; index < hidden_size; ++index)
    {
        float expected = 0.0f;
        for (uint32_t copy = 0; copy < 4; ++copy)
            expected += input[static_cast<size_t>(copy) * hidden_size + index] * pre[copy];
        check_near(reduced[index], expected, 2e-5f);
    }

    std::array<float, hidden_size> branch = {};
    std::array<float, hidden_size * 4> residual = {};
    std::array<float, 4> post = {0.5f, 1.0f, -0.75f, 1.5f};
    std::array<float, 16> combine = {};
    std::array<float, hidden_size * 4> output = {};
    for (uint32_t index = 0; index < hidden_size; ++index)
        branch[index] = static_cast<float>(static_cast<int>(index % 7) - 3) * 0.25f;
    for (size_t index = 0; index < residual.size(); ++index)
        residual[index] = static_cast<float>(static_cast<int>(index % 11) - 5) * 0.125f;
    for (size_t index = 0; index < combine.size(); ++index)
        combine[index] = static_cast<float>(static_cast<int>(index % 9) - 4) * 0.0625f;
    float_hc_post_4(output.data(), branch.data(), residual.data(), post.data(), combine.data(), hidden_size);
    for (uint32_t output_index = 0; output_index < 4; ++output_index)
    {
        for (uint32_t index = 0; index < hidden_size; ++index)
        {
            float expected = branch[index] * post[output_index];
            for (uint32_t residual_index = 0; residual_index < 4; ++residual_index)
                expected += residual[static_cast<size_t>(residual_index) * hidden_size + index]
                            * combine[residual_index * 4 + output_index];
            check_near(output[static_cast<size_t>(output_index) * hidden_size + index],
                       expected,
                       2e-5f);
        }
    }
}

void test_float_rope_kernel()
{
    constexpr uint32_t dimension = 34;
    constexpr uint32_t half_dimension = dimension / 2;
    std::array<float, dimension> values = {};
    std::array<float, half_dimension> cosine = {};
    std::array<float, half_dimension> sine = {};
    std::array<float, dimension> expected = {};
    for (uint32_t index = 0; index < dimension; ++index)
        values[index] = static_cast<float>(static_cast<int>(index % 17) - 8) * 0.125f;
    for (uint32_t index = 0; index < half_dimension; ++index)
    {
        cosine[index] = 0.75f + static_cast<float>(index % 5) * 0.03125f;
        sine[index] = static_cast<float>(static_cast<int>(index % 7) - 3) * 0.0625f;
    }
    expected = values;
    for (uint32_t index = 0; index < half_dimension; ++index)
    {
        const float first = values[index];
        const float second = values[half_dimension + index];
        expected[index] = first * cosine[index] - second * sine[index];
        expected[half_dimension + index] = second * cosine[index] + first * sine[index];
    }
    float_rope_inplace(values.data(), cosine.data(), sine.data(), dimension);
    for (uint32_t index = 0; index < dimension; ++index)
        check_near(values[index], expected[index], 2e-5f);
}

static void test_silu_case(uint32_t n, float alpha, float off, int alias_mode)
{
    std::vector<float> gate(n);
    std::vector<float> up(n + 16);
    std::vector<float> dst(n);
    for (uint32_t i = 0; i < n + 16; ++i)
    {
        if (i < n)
            gate[i] = -3.0f + static_cast<float>(i % 25) * 0.25f;
        up[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
    }

    if (alpha == 1.0f && off == 0.0f && alias_mode == 0)
    {
        std::vector<float> inplace = gate;
        float_silu_inplace(inplace.data(), n);
        for (uint32_t i = 0; i < n; ++i)
            check_near(inplace[i], gate[i] / (1.0f + std::exp(-gate[i])), 5e-4f);
    }

    if (alias_mode == 0)
        float_silu_mul(dst.data(), gate.data(), up.data(), alpha, off, n);
    else if (alias_mode == 1)
    {
        dst = gate;
        float_silu_mul(dst.data(), dst.data(), up.data(), alpha, off, n);
    }
    else if (alias_mode == 2)
    {
        dst.assign(up.begin(), up.begin() + n);
        float_silu_mul(dst.data(), gate.data(), dst.data(), alpha, off, n);
    }
    else if (alias_mode == 3)
    {
        // Partial overlap (output precedes up) exercises the overlaps_up fallback.
        std::vector<float> buf = up;
        float_silu_mul(buf.data(), gate.data(), buf.data() + 16, alpha, off, n);
        for (uint32_t i = 0; i < n; ++i)
        {
            const float expected = gate[i] / (1.0f + std::exp(-alpha * gate[i])) * (up[16 + i] + off);
            check_near(buf[i], expected, 5e-4f);
        }
        return;
    }
    else
    {
        // Partial overlap (output precedes gate) exercises the partial gate-overlap fallback.
        std::vector<float> buf(n + 16);
        std::copy_n(gate.data(), n, buf.data() + 16);
        float_silu_mul(buf.data(), buf.data() + 16, up.data(), alpha, off, n);
        for (uint32_t i = 0; i < n; ++i)
        {
            const float expected = gate[i] / (1.0f + std::exp(-alpha * gate[i])) * (up[i] + off);
            check_near(buf[i], expected, 5e-4f);
        }
        return;
    }

    for (uint32_t i = 0; i < n; ++i)
    {
        const float expected = gate[i] / (1.0f + std::exp(-alpha * gate[i])) * (up[i] + off);
        check_near(dst[i], expected, 5e-4f);
    }
}

void test_float_silu_mul()
{
    std::array<float, 97> gate = {};
    std::array<float, 97> up = {};
    std::array<float, 97> output = {};
    for (size_t index = 0; index < gate.size(); ++index)
    {
        gate[index] = -7.0f + static_cast<float>(index % 29) * 0.5f;
        up[index] = static_cast<float>(static_cast<int>(index % 17) - 8) * 0.125f;
    }
    constexpr float sigmoid_scale = 1.702f;
    constexpr float up_offset = 1.0f;
    float_silu_mul(output.data(), gate.data(), up.data(), sigmoid_scale, up_offset,
                   static_cast<uint32_t>(output.size()));
    for (size_t index = 0; index < output.size(); ++index)
    {
        const float gate_value = gate[index];
        const float expected = gate_value / (1.0f + std::exp(-sigmoid_scale * gate_value))
                               * (up[index] + up_offset);
        check_near(output[index], expected, 5e-4f);
    }

    constexpr std::array<uint32_t, 6> counts = {4, 5, 7, 8, 9, 17};
    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float positive_104 = 104.0f;
    const float negative_104 = -104.0f;
    const float positive_88 = 88.72f;
    const float negative_88 = -88.72f;
    const std::array<float, 17> edge_gate = {
        0.0f,
        -0.0f,
        infinity,
        -infinity,
        nan,
        positive_104,
        std::nextafter(positive_104, -infinity),
        std::nextafter(positive_104, infinity),
        negative_104,
        std::nextafter(negative_104, 0.0f),
        std::nextafter(negative_104, -infinity),
        positive_88,
        std::nextafter(positive_88, 0.0f),
        std::nextafter(positive_88, infinity),
        negative_88,
        std::nextafter(negative_88, 0.0f),
        std::nextafter(negative_88, -infinity),
    };
    std::array<float, 17> edge_up = {};
    for (size_t index = 0; index < edge_up.size(); ++index)
        edge_up[index] = index % 2 == 0 ? 1.25f : -0.75f;
    const auto expected_silu_mul = [](float gate_value, float up_value) {
        return gate_value / (1.0f + float_approximate_exp(-gate_value)) * up_value;
    };
    const auto check_silu_mul = [](float actual, float expected) {
        if (std::isnan(expected))
        {
            check(std::isnan(actual));
        }
        else if (std::isinf(expected))
        {
            check(std::isinf(actual) && std::signbit(actual) == std::signbit(expected));
        }
        else if (expected == 0.0f)
        {
            check(actual == 0.0f);
        }
        else
        {
            const float tolerance = std::max(std::numeric_limits<float>::denorm_min() * 4.0f,
                                             std::abs(expected) * 5e-4f);
            check_near(actual, expected, tolerance);
        }
    };
    for (uint32_t count : counts)
    {
        std::array<float, 17> separate_output = {};
        float_silu_mul(separate_output.data(), edge_gate.data(), edge_up.data(), 1.0f, 0.0f, count);
        std::array<float, 17> aliased_output = edge_gate;
        float_silu_mul(aliased_output.data(), aliased_output.data(), edge_up.data(), 1.0f, 0.0f, count);
        for (uint32_t index = 0; index < count; ++index)
        {
            const float expected = expected_silu_mul(edge_gate[index], edge_up[index]);
            check_silu_mul(separate_output[index], expected);
            check_silu_mul(aliased_output[index], expected);
        }
    }

    for (uint32_t count : counts)
    {
        std::array<float, 17> in_place = edge_gate;
        float_silu_inplace(in_place.data(), count);
        for (uint32_t index = 0; index < count; ++index)
            check_silu_mul(in_place[index], expected_silu_mul(edge_gate[index], 1.0f));
    }

    std::array<float, 9> positive_gate = {};
    std::array<float, 9> negative_zero_up = {};
    std::array<float, 9> signed_zero_output = {};
    positive_gate.fill(1.0f);
    negative_zero_up.fill(-0.0f);
    float_silu_mul(signed_zero_output.data(),
                   positive_gate.data(),
                   negative_zero_up.data(),
                   1.0f,
                   0.0f,
                   static_cast<uint32_t>(signed_zero_output.size()));
    for (float value : signed_zero_output)
        check(value == 0.0f && std::signbit(value));

    constexpr uint32_t compact_rows = 3;
    constexpr uint32_t compact_columns = 9;
    std::array<float, compact_rows * compact_columns * 2> packed_gate_up = {};
    std::array<float, compact_rows * compact_columns> compact_expected = {};
    for (uint32_t row = 0; row < compact_rows; ++row)
    {
        for (uint32_t column = 0; column < compact_columns; ++column)
        {
            const float gate_value = static_cast<float>(static_cast<int>((row * 7 + column * 3) % 17) - 8)
                                     * 0.25f;
            const float up_value = static_cast<float>(static_cast<int>((row * 5 + column * 11) % 13) - 6)
                                   * 0.125f;
            packed_gate_up[static_cast<size_t>(row) * compact_columns * 2 + column] = gate_value;
            packed_gate_up[static_cast<size_t>(row) * compact_columns * 2 + compact_columns + column] = up_value;
            compact_expected[static_cast<size_t>(row) * compact_columns + column] = expected_silu_mul(gate_value, up_value);
        }
    }
    for (uint32_t row = 0; row < compact_rows; ++row)
    {
        const float* source = packed_gate_up.data() + static_cast<size_t>(row) * compact_columns * 2;
        float* destination = packed_gate_up.data() + static_cast<size_t>(row) * compact_columns;
        float_silu_mul(destination, source, source + compact_columns, 1.0f, 0.0f, compact_columns);
    }
    for (size_t index = 0; index < compact_expected.size(); ++index)
        check_near(packed_gate_up[index], compact_expected[index], 5e-4f);

    // Dispatch boundaries: 64 (scalar), 256 (NEON inplace), 512 (NEON mul), plus tail/alias/alpha.
    for (uint32_t n : {63u, 64u, 255u, 256u, 511u, 512u, 519u})
        test_silu_case(n, 1.0f, 0.0f, 0);
    for (int alias_mode : {1, 2, 3, 4})
        test_silu_case(519u, 1.0f, 0.0f, alias_mode);
    test_silu_case(519u, 1.702f, 1.0f, 0);
}

void test_float_sigmoid_mul()
{
    std::array<float, 97> gate = {};
    std::array<float, 97> input = {};
    std::array<float, 97> output = {};
    for (size_t index = 0; index < gate.size(); ++index)
    {
        gate[index] = -7.0f + static_cast<float>(index % 29) * 0.5f;
        input[index] = static_cast<float>(static_cast<int>(index % 17) - 8) * 0.125f;
    }
    float_sigmoid_mul(output.data(),
                      gate.data(),
                      input.data(),
                      static_cast<uint32_t>(output.size()));
    for (size_t index = 0; index < output.size(); ++index)
        check_near(output[index],
                   input[index] / (1.0f + std::exp(-gate[index])),
                   5e-4f);

    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 17> edges = {
        -infinity, -104.0f, std::nextafter(-104.0f, 0.0f), -90.0f,
        -88.0f, -80.0f, -1.0f, -0.0f, 0.0f, 1.0f, 80.0f, 88.0f,
        std::nextafter(104.0f, 0.0f), 104.0f, infinity, nan, -infinity};
    for (size_t index = 0; index < gate.size(); ++index)
    {
        gate[index] = edges[index % edges.size()];
        input[index] = 0.75f;
        if (index % 11 == 0)
            input[index] = -0.0f;
        else if (index % 13 == 0)
            input[index] = infinity;
        else if (index % 19 == 0)
            input[index] = nan;
    }
    for (uint32_t count : {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 96u, 97u})
    {
        output.fill(123.0f);
        std::array<float, 97> gate_alias = gate;
        std::array<float, 97> input_alias = input;
        float_sigmoid_mul(output.data(), gate.data(), input.data(), count);
        float_sigmoid_mul(gate_alias.data(), gate_alias.data(), input.data(), count);
        float_sigmoid_mul(input_alias.data(), gate.data(), input_alias.data(), count);
        for (size_t index = 0; index < gate.size(); ++index)
        {
            if (index >= count)
            {
                check(output[index] == 123.0f);
                check(std::memcmp(&gate_alias[index], &gate[index], sizeof(float)) == 0);
                check(std::memcmp(&input_alias[index], &input[index], sizeof(float)) == 0);
                continue;
            }
            // Preserve scalar exp overflow and non-finite behavior in SIMD lanes and tails.
            const float expected = input[index] / (1.0f + float_approximate_exp(-gate[index]));
            for (float actual : {output[index], gate_alias[index], input_alias[index]})
            {
                if (std::isnan(expected))
                    check(std::isnan(actual));
                else if (std::isinf(expected) || expected == 0.0f)
                    check(actual == expected && std::signbit(actual) == std::signbit(expected));
                else
                    check_near(actual, expected, std::max(std::numeric_limits<float>::denorm_min() * 4.0f, std::abs(expected) * 5e-4f));
            }
        }
    }
}

void test_dense_expert_thread_budget()
{
    // Compare the same Expert outputs across outer Expert teams, inner
    // matrix teams and serial execution, including reused uneven batches.
    for (DType dtype : {DType::Float32, DType::BFloat16})
    {
        for (uint32_t hidden : {32u, 1024u, 256u, 257u, 1025u})
        {
            if (dtype == DType::Float32 && hidden != 32 && hidden != 1024)
                continue;
            const bool grouped_bfloat16_case = dtype == DType::BFloat16
                                               && (hidden == 256 || hidden == 257 || hidden == 1025);
            const uint32_t intermediate = hidden == 1025 ? 2051u : hidden * 2;
            CompiledModel model;
            model.descriptor.hidden_size = hidden;
            model.opt.hybrid_mode = HybridMode::CpuOnly;
            model.opt.optimization_flags = g_test_optimization_flags;
            MoeBlockPlan moe;
            const size_t expert_count = hidden == 32 ? 5 : 2;
            moe.experts.resize(expert_count);
            const auto add_weight = [&](const std::string& name, uint32_t rows, uint32_t columns, uint32_t seed) {
                std::vector<float> values(static_cast<size_t>(rows) * columns);
                for (size_t index = 0; index < values.size(); ++index)
                    values[index] = static_cast<float>(static_cast<int>((index * 17 + seed) % 37) - 18) * 0.003f;
                if (dtype == DType::BFloat16)
                    return add_bfloat16_tensor(model.weights, name, {rows, columns}, values);
                return add_float_tensor(model.weights, name, {rows, columns}, std::move(values));
            };
            for (uint32_t expert_id = 0; expert_id < moe.experts.size(); ++expert_id)
            {
                ExpertPlan& expert = moe.experts[expert_id];
                const std::string prefix = "expert." + std::to_string(expert_id) + ".";
                expert.layout = ExpertLayout::PackedGateUpDown;
                expert.activation = ExpertActivation::Silu;
                if (grouped_bfloat16_case && hidden == 1025 && expert_id == 0)
                    expert.activation_limit = 0.125f;
                expert.gate_up_weight = add_weight(prefix + "gate_up", intermediate * 2, hidden, expert_id + 1);
                expert.down_weight = add_weight(prefix + "down", hidden, intermediate, expert_id + 9);
                if (!grouped_bfloat16_case)
                {
                    expert.gate_up_bias = add_float_tensor(model.weights, prefix + "gate_up_bias", {intermediate * 2}, std::vector<float>(intermediate * 2, 0.01f));
                    expert.down_bias = add_float_tensor(model.weights, prefix + "down_bias", {hidden}, std::vector<float>(hidden, -0.02f));
                }
            }

            LayerState state;
            state.resize_experts(moe.experts.size());
            ExpertScratch scratch;
            CpuOpenMpThreadLimitScope thread_limit;
            size_t retained_workspace_count = 0;
            std::vector<const std::byte*> retained_workspace_storage;
            std::vector<uint64_t> retained_workspace_capacity;
            bool checked_cold_backend_scratch = false;
            bool poisoned_backend_scratch = false;
            for (uint32_t token_count : {1u, 3u, 8u, 1u})
            {
                // Keep fast SiLU for the first decode, then test scalar activation on reused shapes.
                if (grouped_bfloat16_case && hidden == 256 && token_count > 1)
                    model.opt.optimization_flags = g_test_optimization_flags & ~OptimizationCpuFastSilu;
                state.normalized.reset(token_count, hidden, false);
                for (uint32_t row = 0; row < token_count; ++row)
                    for (uint32_t column = 0; column < hidden; ++column)
                        state.normalized.row(row)[column] = static_cast<float>(static_cast<int>((column * 7 + row * 5) % 31) - 15) * 0.03f;
                for (uint32_t expert_id = 0; expert_id < moe.experts.size(); ++expert_id)
                {
                    ExpertState& active = state.active_experts()[expert_id];
                    active.batch.expert_id = expert_id;
                    active.batch.routes.clear();
                    const uint32_t rows = expert_id == 0 ? token_count : 1;
                    for (uint32_t row = 0; row < rows; ++row)
                        active.batch.routes.push_back({token_count - row - 1, expert_id, 0.5f});
                }
                if (hidden == 32 && token_count == 1 && scratch.expert_workspaces.size() >= 4 && retained_workspace_count == 0)
                {
                    retained_workspace_count = scratch.expert_workspaces.size();
                    retained_workspace_storage.resize(retained_workspace_count);
                    retained_workspace_capacity.resize(retained_workspace_count);
                    for (size_t index = 0; index < retained_workspace_count; ++index)
                    {
                        retained_workspace_storage[index] = scratch.expert_workspaces[index].projection.bytes().data();
                        retained_workspace_capacity[index] = scratch.expert_workspaces[index].projection.allocated_bytes();
                    }
                }
                std::vector<ActivationBuffer> reference;
                for (uint32_t threads : {1u, 2u, 4u, 8u})
                {
                    if (threads == 8 && !grouped_bfloat16_case)
                        continue;
                    thread_limit.set(threads);
                    state.reset();
                    scratch.decode_tasks.push_back({});
                    SessionStatistics statistics;
                    const bool check_cold_backend_scratch = hidden == 32
                                                            && token_count == 1
                                                            && threads == 1
                                                            && !checked_cold_backend_scratch;
                    if (check_cold_backend_scratch)
                    {
                        check(scratch.backend_status.capacity() == 0);
                        check(scratch.backend_aggregated.capacity() == 0);
                        check(scratch.backend_indices.capacity() == 0);
                        check(scratch.backend_requests.capacity() == 0);
                    }
                    if (hidden == 32 && token_count == 1 && threads == 2 && !poisoned_backend_scratch)
                    {
                        const size_t stale_count = state.active_experts().size() + 3;
                        scratch.backend_status.assign(stale_count, ExpertStatus::Executed);
                        scratch.backend_aggregated.assign(stale_count, 1);
                        scratch.backend_indices.assign(stale_count, std::numeric_limits<size_t>::max());
                        scratch.backend_requests.resize(stale_count);
                        scratch.backend_aggregated_output_valid = true;
                        for (ExpertState& active : state.active_experts())
                        {
                            std::fill_n(active.output.row(0), active.output.values().size(), -91.0f);
                        }
                        poisoned_backend_scratch = true;
                    }
                    const bool prefetch = !grouped_bfloat16_case
                                          && threads == 1
                                          && token_count == 1;
                    check(static_cast<bool>(forward_moe(model, moe, state, &statistics, scratch, 0, ExecutionBackend::Cpu, prefetch)));
                    check(state.experts_executed);
                    check(scratch.decode_tasks.empty());
                    check(scratch.backend_status.empty());
                    check(scratch.backend_aggregated.empty());
                    check(scratch.backend_indices.empty());
                    check(scratch.backend_requests.empty());
                    check(!scratch.backend_aggregated_output_valid);
                    if (check_cold_backend_scratch)
                    {
                        check(scratch.backend_status.capacity() == 0);
                        check(scratch.backend_aggregated.capacity() == 0);
                        check(scratch.backend_indices.capacity() == 0);
                        check(scratch.backend_requests.capacity() == 0);
                        checked_cold_backend_scratch = true;
                    }
                    if (threads == 1 && retained_workspace_count != 0)
                    {
                        check(scratch.expert_workspaces.size() == retained_workspace_count);
                        for (size_t index = 1; index < retained_workspace_count; ++index)
                        {
                            check(scratch.expert_workspaces[index].projection.bytes().data() == retained_workspace_storage[index]);
                            check(scratch.expert_workspaces[index].projection.allocated_bytes() == retained_workspace_capacity[index]);
                        }
                    }
                    for (const ExpertState& active : state.active_experts())
                    {
                        check(active.output.rows() == active.batch.routes.size());
                        check(active.output.columns() == hidden);
                        if (threads == 1)
                        {
                            reference.push_back(active.output);
                            continue;
                        }
                        const ActivationBuffer& expected = reference[active.batch.expert_id];
                        for (size_t index = 0; index < active.output.values().size(); ++index)
                        {
                            check_near(active.output.values()[index], expected.values()[index], 1e-5f + 1e-5f * std::abs(expected.values()[index]));
#if defined(_OPENMP) && (defined(__aarch64__) || defined(_M_ARM64))
                            if (grouped_bfloat16_case && token_count == 1)
                                check(std::bit_cast<uint32_t>(active.output.values()[index]) == std::bit_cast<uint32_t>(expected.values()[index]));
#endif
                        }
                    }
                }
            }
            if (hidden == 32)
            {
                std::vector<float> previous_output;
                for (uint32_t pass = 0; pass < 3; ++pass)
                {
                    const size_t route_count = pass == 1 ? 3 : 1;
                    state.normalized.reset(1, hidden, false);
                    for (uint32_t column = 0; column < hidden; ++column)
                    {
                        const int sample = static_cast<int>((column * 11 + pass * 7) % 29) - 14;
                        state.normalized.row(0)[column] = static_cast<float>(sample) * 0.03125f;
                    }
                    state.reset();
                    for (uint32_t expert_id = 0; expert_id < moe.experts.size(); ++expert_id)
                    {
                        ExpertState& active = state.active_experts()[expert_id];
                        active.batch.expert_id = expert_id;
                        active.batch.routes.assign(route_count, {0, expert_id, 1.0f});
                    }
                    thread_limit.set(1);
                    SessionStatistics statistics;
                    const auto status = forward_moe(model,
                                                    moe,
                                                    state,
                                                    &statistics,
                                                    scratch,
                                                    0,
                                                    ExecutionBackend::Cpu,
                                                    false);
                    check(static_cast<bool>(status));
                    check(state.experts_executed && !state.normalized_device);
                    for (const ExpertState& active : state.active_experts())
                    {
                        check(active.input.rows() == (route_count == 1 ? 0 : route_count));
                        if (route_count != 1)
                        {
                            check(active.input.columns() == hidden);
                            for (size_t row = 0; row < route_count; ++row)
                                for (uint32_t column = 0; column < hidden; ++column)
                                    check(active.input.row(row)[column] == state.normalized.row(0)[column]);
                        }
                        check(active.output.rows() == route_count && active.output.columns() == hidden);

                        const ExpertPlan& expert = moe.experts[active.batch.expert_id];
                        const ActivationBuffer projected = forward_linear(model.weights.at(expert.gate_up_weight),
                                                                          model.weights.at(expert.gate_up_bias),
                                                                          state.normalized,
                                                                          model.opt.optimization_flags);
                        ActivationBuffer activated(1, intermediate);
                        for (uint32_t column = 0; column < intermediate; ++column)
                            activated.row(0)[column] = scaled_silu(projected.row(0)[column], 1.0f, model.opt.optimization_flags)
                                                       * projected.row(0)[intermediate + column];
                        const ActivationBuffer expected = forward_linear(model.weights.at(expert.down_weight),
                                                                         model.weights.at(expert.down_bias),
                                                                         activated,
                                                                         model.opt.optimization_flags);
                        for (size_t row = 0; row < route_count; ++row)
                            for (uint32_t column = 0; column < hidden; ++column)
                                check_near(active.output.row(row)[column], expected.row(0)[column],
                                           1e-5f + 1e-5f * std::abs(expected.row(0)[column]));
                    }
                    const ExpertState& first = state.active_experts().front();
                    if (!previous_output.empty())
                    {
                        bool changed = false;
                        for (uint32_t column = 0; column < hidden; ++column)
                            changed = changed || std::abs(first.output.row(0)[column] - previous_output[column]) > 1e-6f;
                        check(changed);
                    }
                    previous_output.assign(first.output.row(0), first.output.row(0) + hidden);
                }
            }
        }
    }
}

static float f32_from_bits(uint32_t bits) noexcept
{
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static void test_f32_to_bf16(uint32_t n)
{
    static const uint32_t k_edge_bits[] = {
        0x3f333333u, // 0.7f
        0xbf333333u, // -0.7f
        0x3f808000u, // even-tie
        0x3f818000u, // odd-tie
        0xbf808000u, // -even-tie
        0xbf818000u, // -odd-tie
        0x00000000u, // +0
        0x80000000u, // -0
        0x7f800000u, // +inf
        0xff800000u, // -inf
        0x7fc00000u, // qNaN
    };
    std::vector<float> src(n);
    std::vector<uint16_t> dst(n);
    for (uint32_t i = 0; i < n; ++i)
    {
        src[i] = i < std::size(k_edge_bits)
                     ? f32_from_bits(k_edge_bits[i])
                     : (static_cast<float>(static_cast<int>(i % 17) - 8) * 0.03125f + static_cast<float>(i) * 1e-5f);
    }
    float_to_bfloat16_array(dst.data(), src.data(), n);
    for (uint32_t i = 0; i < n; ++i)
        check(dst[i] == float_to_bfloat16(src[i]));
}

static void test_f32_to_bf16_checked()
{
    static const uint32_t k_edge_bits[] = {0x3f333333u, 0x3f808000u, 0x3f818000u, 0x00000000u, 0x7f7f7fffu, 0xff7f7fffu};
    for (size_t n : {size_t{0}, size_t{1}, size_t{7}, size_t{8}, size_t{16}, size_t{33}})
    {
        std::vector<float> src(n);
        std::vector<uint16_t> dst(n);
        for (size_t i = 0; i < n; ++i)
            src[i] = i < std::size(k_edge_bits) ? f32_from_bits(k_edge_bits[i]) : static_cast<float>(static_cast<int>(i) - 10) * 0.25f;
        check(f32_to_bf16_checked(dst.data(), src.data(), n) == Bf16Status::Ok);
        for (size_t i = 0; i < n; ++i)
            check(dst[i] == float_to_bfloat16(src[i]));
    }

    for (uint32_t bits : {0x7f7f8000u, 0xff7fffffu})
    {
        std::vector<float> src(23, 1.5f);
        std::vector<uint16_t> dst(23, 0);
        src[5] = f32_from_bits(bits);
        check(f32_to_bf16_checked(dst.data(), src.data(), src.size()) == Bf16Status::Overflow);
    }
    for (uint32_t bits : {0x7f800000u, 0x7fc00000u})
    {
        std::vector<float> src(23, -2.25f);
        std::vector<uint16_t> dst(23, 0);
        src[21] = f32_from_bits(bits);
        check(f32_to_bf16_checked(dst.data(), src.data(), src.size()) == Bf16Status::NonFinite);
    }

    // Exercise unaligned byte reads and parallel chunked OpenMP path.
    std::vector<float> src(70000);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.25f;
    std::vector<uint8_t> raw(1057 * sizeof(float) + 2, 0);
    std::memcpy(raw.data() + 1, src.data(), 1057 * sizeof(float));
    std::vector<uint16_t> dst(src.size(), 0);
    check(f32_bytes_to_bf16_checked(dst.data(), raw.data() + 1, 1057, false) == Bf16Status::Ok);
    check(dst[1056] == float_to_bfloat16(src[1056]));
    check(f32_bytes_to_bf16_checked(dst.data(), reinterpret_cast<const uint8_t*>(src.data()), src.size(), true) == Bf16Status::Ok);
    check(dst[16384] == float_to_bfloat16(src[16384]));

    src[68123] = f32_from_bits(0x7f7f8000u);
    check(f32_bytes_to_bf16_checked(dst.data(), reinterpret_cast<const uint8_t*>(src.data()), src.size(), true) == Bf16Status::Overflow);
    src[68123] = f32_from_bits(0x7fc00000u);
    check(f32_bytes_to_bf16_checked(dst.data(), reinterpret_cast<const uint8_t*>(src.data()), src.size(), true) == Bf16Status::NonFinite);
}

void test_bfloat16_vector_kernels()
{
    std::array<uint16_t, 129> weights = {};
    std::array<float, 129> input = {};
    for (size_t index = 0; index < weights.size(); ++index)
    {
        const float value = static_cast<float>(static_cast<int>(index % 13) - 6) * 0.375f;
        weights[index] = float_to_bfloat16(value);
        input[index] = static_cast<float>(static_cast<int>(index % 9) - 4) * 0.125f;
    }

    for (uint32_t count : {
             0u, 1u, 7u, 8u, 15u, 16u, 17u, 32u, 33u,
             63u, 64u, 65u, 127u, 128u, 129u})
    {
        float expected_dot = 0.0f;
        float expected_pair_dot = 0.0f;
        std::array<uint16_t, 129> pair_input = {};
        for (uint32_t index = 0; index < count; ++index)
        {
            expected_dot += bfloat16_to_float(weights[index]) * input[index];
            pair_input[index] = float_to_bfloat16(input[index]);
            expected_pair_dot += bfloat16_to_float(weights[index])
                                 * bfloat16_to_float(pair_input[index]);
        }
        check_near(bfloat16_dot(weights.data(), input.data(), count), expected_dot, 1e-4f);
        check_near(bfloat16_pair_dot(weights.data(),
                                     pair_input.data(),
                                     count),
                   expected_pair_dot,
                   1e-4f);

        std::array<float, 129> output = {};
        std::array<float, 129> expected_output = {};
        constexpr float scale = -0.625f;
        for (uint32_t index = 0; index < count; ++index)
        {
            output[index] = static_cast<float>(static_cast<int>(index % 5) - 2) * 0.25f;
            expected_output[index] = output[index] + scale * bfloat16_to_float(weights[index]);
        }
        bfloat16_scaled_add(output.data(), weights.data(), scale, count);
        for (uint32_t index = 0; index < count; ++index)
            check_near(output[index], expected_output[index], 1e-5f);
    }

    const auto next_u32 = [](uint32_t& state) noexcept {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    for (uint32_t count : {
             0u, 1u, 3u, 4u, 5u, 15u, 16u, 17u, 31u, 32u, 33u,
             63u, 64u, 65u, 127u, 128u, 129u, 1023u, 1024u,
             1025u, 4099u})
    {
        std::vector<uint16_t> weights(count + 8, 0x7fc0u);
        std::vector<float> input(count + 8, std::numeric_limits<float>::quiet_NaN());
        uint32_t weight_state = 0x1234abcdu ^ count;
        uint32_t input_state = 0x9e3779b9u ^ count;
        bool weight_positive = false;
        bool weight_negative = false;
        bool input_positive = false;
        bool input_negative = false;
        double reference = 0.0;
        for (uint32_t index = 0; index < count; ++index)
        {
            const int weight_sample = static_cast<int>(next_u32(weight_state) % 2001u) - 1000;
            const int input_sample = static_cast<int>(next_u32(input_state) % 2001u) - 1000;
            const float weight_value = static_cast<float>(weight_sample) * (1.0f / 256.0f);
            const float input_value = static_cast<float>(input_sample) * (1.0f / 512.0f);
            weights[index + 1] = float_to_bfloat16(weight_value);
            input[index + 1] = input_value;
            weight_positive = weight_positive || weight_sample > 0;
            weight_negative = weight_negative || weight_sample < 0;
            input_positive = input_positive || input_sample > 0;
            input_negative = input_negative || input_sample < 0;
            reference += static_cast<double>(bfloat16_to_float(weights[index + 1]))
                         * static_cast<double>(input[index + 1]);
        }
        if (count >= 16)
        {
            check(weight_positive && weight_negative);
            check(input_positive && input_negative);
        }

        const float actual = bfloat16_dot(weights.data() + 1,
                                          input.data() + 1,
                                          count);
        const double error = std::abs(static_cast<double>(actual) - reference);
        const double tolerance = 2.0e-5 + 2.0e-5 * std::abs(reference);
        check(std::isfinite(actual));
        check(error <= tolerance);
    }

    for (uint32_t n : {0u, 3u, 4u, 15u, 16u, 19u, 67u})
        test_f32_to_bf16(n);
    test_f32_to_bf16_checked();
}

void test_activation_buffer_reset()
{
    ActivationBuffer buffer(2, 3, DType::Int8);
    for (std::byte value : buffer.bytes())
        check(value == std::byte{0});
    std::fill(buffer.mutable_bytes().begin(), buffer.mutable_bytes().end(), std::byte{0x5a});
    bool rejected = false;
    try
    {
        // Exceed vector's size limit without attempting a large allocation.
        buffer.reset(std::vector<std::byte>().max_size() + 1, 1, false);
    }
    catch (const std::length_error&)
    {
        rejected = true;
    }
    check(rejected);
    check(buffer.rows() == 2);
    check(buffer.columns() == 3);
    check(buffer.bytes().size() == 6);
    for (std::byte value : buffer.bytes())
        check(value == std::byte{0x5a});

    rejected = false;
    try
    {
        // This product would wrap to zero before vector::resize sees it.
        buffer.reset(std::numeric_limits<size_t>::max() / 2 + 1, 2, false);
    }
    catch (const std::length_error&)
    {
        rejected = true;
    }
    check(rejected);
    check(buffer.rows() == 2);
    check(buffer.columns() == 3);
    check(buffer.bytes().size() == 6);
    for (std::byte value : buffer.bytes())
        check(value == std::byte{0x5a});

    ActivationBuffer typed(1, 2, DType::BFloat16);
    rejected = false;
    try
    {
        typed.reset(std::numeric_limits<size_t>::max() / sizeof(uint16_t) + 1, 1, false);
    }
    catch (const std::length_error&)
    {
        rejected = true;
    }
    check(rejected);
    check(typed.rows() == 1);
    check(typed.columns() == 2);
    check(typed.dtype() == DType::BFloat16);
    check(typed.element_size() == sizeof(uint16_t));
    check(typed.bytes().size() == 2 * sizeof(uint16_t));

    rejected = false;
    try
    {
        ActivationBuffer packed(1, 2, DType::MxFp4);
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }
    check(rejected);

    buffer.reset(1, 3, false);
    check(buffer.rows() == 1);
    check(buffer.columns() == 3);
    check(buffer.bytes().size() == 3);
    for (std::byte value : buffer.bytes())
        check(value == std::byte{0x5a});

    buffer.reset(3, 3, true);
    check(buffer.rows() == 3);
    check(buffer.columns() == 3);
    check(buffer.bytes().size() == 9);
    for (std::byte value : buffer.bytes())
        check(value == std::byte{0});

    std::fill(buffer.mutable_bytes().begin(), buffer.mutable_bytes().end(), std::byte{0x5a});
    buffer.reset(4, 3, false);
    for (size_t index = 0; index < buffer.bytes().size(); ++index)
        check(buffer.bytes()[index] == (index < 9 ? std::byte{0x5a} : std::byte{0}));

    buffer.reset(2, 3, true);
    for (std::byte value : buffer.bytes())
        check(value == std::byte{0});

    std::fill(buffer.mutable_bytes().begin(), buffer.mutable_bytes().end(), std::byte{0x5a});
    buffer.reset(2, 3, true);
    for (std::byte value : buffer.bytes())
        check(value == std::byte{0});

    buffer.clear();
    check(buffer.bytes().empty());
    buffer.reset(2, 3, false);
    for (std::byte value : buffer.bytes())
        check(value == std::byte{0});

    ActivationBuffer batch(2, 3);
    const std::array<float, 6> batch_values = {1.0f, -2.0f, 3.5f, 4.0f, -5.0f, 6.25f};
    for (size_t row = 0; row < batch.rows(); ++row)
        std::copy_n(batch_values.data() + row * batch.columns(), batch.columns(), batch.row(row));
    auto vectors = batch_to_vectors(batch);
    check(vectors.size() == 2);
    check(vectors[0].size() == 3);
    check(vectors[1].size() == 3);
    for (size_t index = 0; index < batch_values.size(); ++index)
        check(vectors[index / batch.columns()][index % batch.columns()] == batch_values[index]);
    batch.row(0)[0] = 99.0f;
    check(vectors[0][0] == batch_values[0]);
    vectors[1][1] = -42.0f;
    check(batch.row(1)[1] == batch_values[4]);

    ActivationBuffer empty_rows(0, 137);
    auto empty_row_vectors = batch_to_vectors(empty_rows);
    check(empty_row_vectors.empty());

    ActivationBuffer zero_columns(2, 0);
    auto zero_column_vectors = batch_to_vectors(zero_columns);
    check(zero_column_vectors.size() == 2);
    for (const std::vector<float>& row : zero_column_vectors)
        check(row.empty());
}

void test_bfloat16_batched_linear_kernel()
{
    constexpr size_t token_count = 5;
    constexpr uint32_t input_columns = 512;
    constexpr uint32_t output_columns = 2048;
    std::vector<uint16_t> weights(static_cast<size_t>(output_columns) * input_columns);
    std::vector<float> input(token_count * input_columns);
    std::vector<float> output(token_count * output_columns, -7.0f);
    std::vector<float> expected(token_count * output_columns);
    for (size_t index = 0; index < weights.size(); ++index)
    {
        weights[index] = float_to_bfloat16(static_cast<float>(static_cast<int>((index * 17 + 5) % 67) - 33)
                                           * 0.0009765625f);
    }
    for (size_t index = 0; index < input.size(); ++index)
    {
        input[index] = static_cast<float>(static_cast<int>((index * 13 + 7) % 29) - 14)
                           * 0.03125f
                       + static_cast<float>(static_cast<int>(index % 11) - 5) * 1e-5f;
    }
    for (size_t token = 0; token < token_count; ++token)
    {
        for (uint32_t output_column = 0;
             output_column < output_columns;
             ++output_column)
        {
            expected[token * output_columns + output_column] = bfloat16_dot(weights.data()
                                                                                + static_cast<size_t>(output_column) * input_columns,
                                                                            input.data() + token * input_columns,
                                                                            input_columns);
        }
    }

    const uint64_t batched_flags = OptimizationCpuBfloat16Batched;
    const uint64_t disabled_flags = g_test_optimization_flags & ~batched_flags;
    const uint64_t enabled_flags = g_test_optimization_flags | batched_flags;
    check(!forward_linear_bf16(weights.data(),
                               input.data(),
                               input_columns,
                               token_count,
                               output_columns,
                               input_columns,
                               output.data(),
                               output_columns,
                               4,
                               disabled_flags));
    check(static_cast<bool>(std::all_of(output.begin(), output.end(), [](float value) {
        return value == -7.0f;
    })));

    bool dispatched = false;
    dispatched = forward_linear_bf16(weights.data(),
                                     input.data(),
                                     input_columns,
                                     token_count,
                                     output_columns,
                                     input_columns,
                                     output.data(),
                                     output_columns,
                                     4,
                                     enabled_flags);
    if (dispatched)
    {
        for (size_t index = 0; index < output.size(); ++index)
            check_near(output[index], expected[index], 5e-5f);

        std::vector<float> single_output(output_columns, -9.0f);
        check(static_cast<bool>(forward_linear_bf16(weights.data(),
                                                    input.data(),
                                                    input_columns,
                                                    1,
                                                    output_columns,
                                                    input_columns,
                                                    single_output.data(),
                                                    output_columns,
                                                    4,
                                                    enabled_flags)));
        for (uint32_t output_column = 0;
             output_column < output_columns;
             ++output_column)
        {
            check(static_cast<bool>(single_output[output_column] == expected[output_column]));
        }
    }
    else
    {
        check(std::string(bfloat16_batched_linear_kernel_name(enabled_flags)) == "unavailable");
    }
}

void test_cpu_resource_coordination()
{
    const CpuThreadBudget budget = resolve_cpu_thread_budget(1);
#if defined(__APPLE__)
    uint32_t physical_cores = 0;
    size_t size = sizeof(physical_cores);
    check(sysctlbyname("hw.physicalcpu", &physical_cores, &size, nullptr, 0) == 0);
    check(physical_cores != 0);
    check(get_physical_cpu_count() == physical_cores);
    check(budget.max_threads == physical_cores);
#endif
    check(budget.num_threads >= 1);
    check(budget.num_threads <= budget.max_threads);
    check(budget.num_io_threads == 1);
    check(choose_cpu_team_size(0, 8, 4, budget.num_threads) == 1);
    check(choose_cpu_team_size(1024, 8, 4, budget.num_threads) <= budget.num_threads);
    check(choose_cpu_team_size(std::numeric_limits<uint64_t>::max(), 2, 4, 8) == 8);

#if defined(_OPENMP)
    const uint32_t original_thread_limit = cpu_openmp_thread_limit();
    {
        CpuOpenMpThreadLimitScope outer;
        outer.set(3);
        check(cpu_openmp_thread_limit() == 3);
        {
            CpuOpenMpThreadLimitScope inner;
            inner.set(2);
            check(cpu_openmp_thread_limit() == 2);
        }
        check(cpu_openmp_thread_limit() == 3);
    }
    check(cpu_openmp_thread_limit() == original_thread_limit);

    try
    {
        CpuOpenMpThreadLimitScope scope;
        scope.set(2);
        check(cpu_openmp_thread_limit() == 2);
        throw 1;
    }
    catch (int)
    {
    }
    check(cpu_openmp_thread_limit() == original_thread_limit);
#endif

#if defined(NCNN_MOE_WITH_NCNN) && NCNN_MOE_WITH_NCNN \
    && defined(_OPENMP)                               \
    && (defined(__clang__) || defined(_OPENMP_LLVM_RUNTIME))
    const int original_blocktime = ncnn::get_kmp_blocktime();
    ncnn::set_kmp_blocktime(13);
    // ncnn may be built without LLVM OpenMP even when this test uses it.
    if (ncnn::get_kmp_blocktime() == 13)
    {
        const int scoped_blocktime = cpu_openmp_thread_limit() <= 1 ? 13 : 1;
        {
            CpuOpenMpThreadLimitScope outer;
            check(ncnn::get_kmp_blocktime() == scoped_blocktime);
            {
                CpuOpenMpThreadLimitScope inner;
                check(ncnn::get_kmp_blocktime() == scoped_blocktime);
            }
            check(ncnn::get_kmp_blocktime() == scoped_blocktime);
        }
        check(ncnn::get_kmp_blocktime() == 13);
        try
        {
            CpuOpenMpThreadLimitScope scope;
            check(ncnn::get_kmp_blocktime() == scoped_blocktime);
            throw 1;
        }
        catch (int)
        {
        }
        check(ncnn::get_kmp_blocktime() == 13);
        {
            CpuOpenMpThreadLimitScope outer;
            outer.set(1);
            ncnn::set_kmp_blocktime(13);
            {
                const CpuOpenMpThreadLimitScope inner;
                check(ncnn::get_kmp_blocktime() == 13);
            }
            check(ncnn::get_kmp_blocktime() == 13);
        }
        check(ncnn::get_kmp_blocktime() == 13);
    }
    ncnn::set_kmp_blocktime(original_blocktime);
    check(ncnn::get_kmp_blocktime() == original_blocktime);
#endif

    // Test permit accounting independently of the host topology.
    CpuThreadBudgetController controller({2, 1, 4});
    check(controller.try_acquire_compute(0).empty());
    auto base = controller.acquire_compute(2, false);
    check(base.size() == 2);
    check(controller.try_acquire_compute(1, false).empty());
    auto extra = controller.try_acquire_compute(8);
    check(extra.size() == 2);
    check(controller.available() == 0);
    check(controller.try_acquire_compute(1).empty());

    // Extra permits must not prevent reuse of released base permits.
    base = {};
    check(controller.available(false) == 2);
    auto next = controller.try_acquire_compute(2, false);
    check(next.size() == 2);
    auto moved = std::move(extra);
    check(extra.empty());
    check(moved.size() == 2);
    check(controller.available() == 0);
    next = std::move(moved);
    check(moved.empty());
    check(controller.available(false) == 2);
    next = {};
    check(controller.available() == 4);
    check(controller.available(false) == 2);
    {
        auto scoped = controller.try_acquire_compute(4);
        check(scoped.size() == 4);
    }
    check(controller.available() == 4);

    const CpuThreadBudget scheduler_budget = resolve_cpu_thread_budget();
    constexpr std::array<uint32_t, 5> scheduler_thread_counts = {0, 1, 2, 4, std::numeric_limits<uint32_t>::max()};
    TestRuntime runtime;
    for (uint32_t requested_threads : scheduler_thread_counts)
    {
        SchedulerOptions options;
        options.num_threads = requested_threads;
        auto scheduler = runtime.create_scheduler(options);
        check(static_cast<bool>(scheduler));
        const SchedulerStatistics statistics = scheduler.value()->statistics();
        const uint32_t expected_threads = std::min(requested_threads == 0 ? 4u : requested_threads, scheduler_budget.num_threads);
        check(statistics.num_threads == expected_threads);
    }
}

void test_mrope_coefficients()
{
    AttentionBlockPlan plan;
    plan.rope_head_dimension = 64;
    plan.rope_theta = 10000000.0f;
    plan.mrope_section[0] = 11;
    plan.mrope_section[1] = 11;
    plan.mrope_section[2] = 10;
    plan.mrope_interleaved = 1;
    plan.flags |= AttentionBlockMrope;
    build_rope_plan(plan);

    // Reference: transformers Qwen3_5TextRotaryEmbedding with mrope_section
    // [11, 11, 10], mrope_interleaved=True, partial_rotary_factor=0.25,
    // rope_theta=1e7. Only the first 32 of the 64 cos/sin entries are needed
    // because rotate-half duplicates them.
    static constexpr int64_t positions[4][3] = {{0, 0, 0}, {1, 2, 3}, {5, 7, 11}, {100, 3, 200}};
    static constexpr float expected_cosine[4][32] = {
        {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
        {0.540302336f, 0.354335666f, 0.457582027f, 0.975750268f,
         0.964644730f, 0.970919907f, 0.998814523f, 0.998268545f,
         0.998577297f, 0.999942243f, 0.999915659f, 0.999930680f,
         0.999997199f, 0.999995887f, 0.999996603f, 0.999999881f,
         0.999999821f, 0.999999821f, 1.0f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f},
        {0.283662200f, -0.463830531f, -0.640748799f, 0.450592875f,
         0.595052779f, 0.632184982f, 0.970503986f, 0.978858769f,
         0.980929136f, 0.998556852f, 0.998966992f, 0.999068499f,
         0.999929726f, 0.999949694f, 0.999954641f, 0.999996603f,
         0.999997556f, 0.999997795f, 0.999999821f, 0.999999881f,
         0.999999881f, 1.0f, 1.0f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f},
        {0.862318873f, -0.239734888f, -0.712180257f, -0.997098923f,
         0.921039045f, -0.917567074f, 0.156638458f, 0.996105671f,
         -0.915129960f, 0.476077139f, 0.999810219f, 0.707502842f,
         0.972014427f, 0.999990761f, 0.985039592f, 0.998631120f,
         0.999999583f, 0.999269724f, 0.999933302f, 1.0f,
         0.999964416f, 0.999996781f, 1.0f, 0.999998271f,
         0.999999821f, 1.0f, 0.999999940f, 1.0f,
         1.0f, 1.0f, 1.0f, 1.0f},
    };
    static constexpr float expected_sine[4][32] = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
         0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
         0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
         0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.841470957f, 0.935118318f, 0.889167428f, 0.218886748f,
         0.263553679f, 0.239404663f, 0.048677508f, 0.058820575f,
         0.053323083f, 0.010745872f, 0.012987268f, 0.011772297f,
         0.002371371f, 0.002866021f, 0.002597890f, 0.000523299f,
         0.000632456f, 0.000573286f, 0.000115478f, 0.000139566f,
         0.000126509f, 0.000025483f, 0.000030799f, 0.000027917f,
         0.000005623f, 0.000006796f, 0.000006161f, 0.000001241f,
         0.000001500f, 0.000001359f, 0.000000274f, 0.000000331f},
        {-0.958924294f, -0.885923922f, -0.767750621f, 0.892729521f,
         0.803686619f, 0.774817467f, 0.241085097f, 0.204537228f,
         0.194365650f, 0.053704541f, 0.045441061f, 0.043152682f,
         0.011856591f, 0.010030920f, 0.009525463f, 0.002616492f,
         0.002213593f, 0.002102047f, 0.000577391f, 0.000488481f,
         0.000463866f, 0.000127415f, 0.000107795f, 0.000102363f,
         0.000028117f, 0.000023787f, 0.000022589f, 0.000006205f,
         0.000005249f, 0.000004985f, 0.000001369f, 0.000001158f},
        {-0.506365657f, 0.970838368f, -0.701996624f, -0.076116674f,
         0.389470309f, -0.397580981f, -0.987655997f, 0.088167191f,
         -0.403158993f, 0.879403532f, 0.019480217f, 0.706710517f,
         0.234921083f, 0.004299025f, 0.172328323f, 0.052306030f,
         0.000948683f, 0.038209759f, 0.011547563f, 0.000209349f,
         0.008433831f, 0.002548294f, 0.000046198f, 0.001861143f,
         0.000562341f, 0.000010195f, 0.000410705f, 0.000124094f,
         0.000002250f, 0.000090632f, 0.000027384f, 0.000000496f},
    };

    for (size_t position = 0; position < 4; ++position)
    {
        std::array<float, 32> cosine{};
        std::array<float, 32> sine{};
        prepare_mrope_coefficients(64,
                                   positions[position][0],
                                   positions[position][1],
                                   positions[position][2],
                                   plan,
                                   cosine.data(),
                                   sine.data());
        for (size_t index = 0; index < 32; ++index)
        {
            check_near(cosine[index], expected_cosine[position][index], 1e-5f);
            check_near(sine[index], expected_sine[position][index], 1e-5f);
        }
    }
}

} // namespace moe
} // namespace ncnn
