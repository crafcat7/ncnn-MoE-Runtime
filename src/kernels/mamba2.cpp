#include "kernels/mamba2.h"

#include "backends/vulkan/layer/mamba2_vulkan.h"
#include "fastmath.h"
#include "graph/compiledoperator.h"
#include "kernels/ops.h"
#include "ncnn/moe/platform.h"
#include "ops_internal.h"
#include "vector.h"

#include <algorithm>
#include <cmath>

namespace ncnn {
namespace moe {

// Materialize the per-head parameters and norm weight once per call so the
// token loop stays free of dtype switches and repeated transcendental math.
static void prepare_mamba_parameters(const TensorData& a_log,
                                     const TensorData& d,
                                     const TensorData& dt_bias,
                                     const TensorData& norm_weight,
                                     const TensorData* conv_bias,
                                     uint32_t head_count,
                                     uint32_t d_inner,
                                     uint32_t conv_dim,
                                     ActivationBuffer& buffer)
{
    buffer.reset(1, head_count * 3 + d_inner + conv_dim, false);
    float* values = buffer.row(0);
    for (uint32_t head = 0; head < head_count; ++head)
    {
        values[head] = -std::exp(tensor_value(a_log, head));
        values[head_count + head] = tensor_value(d, head);
        values[2 * head_count + head] = tensor_value(dt_bias, head);
    }
    float* norm = values + 3 * head_count;
    for (uint32_t column = 0; column < d_inner; ++column)
        norm[column] = tensor_value(norm_weight, column);
    if (!conv_bias)
        return;
    float* bias = norm + d_inner;
    for (uint32_t column = 0; column < conv_dim; ++column)
        bias[column] = tensor_value(*conv_bias, column);
}

// One selective-scan token for every head, followed by the gated grouped RMS
// norm. The caller materializes parameters and offsets once per forward call.
static void mamba_step(const float* parameters,
                       const AttentionBlockPlan& plan,
                       uint32_t d_inner,
                       uint32_t conv_dim,
                       const float* in_row,
                       float* recurrent,
                       float* output) noexcept
{
    const uint32_t head_count = plan.head_count;
    const uint32_t head_dim = plan.value_head_dimension;
    const uint32_t state_size = plan.head_dimension;
    const uint32_t group_count = plan.kv_head_count;
    const uint32_t heads_per_group = head_count / group_count;
    const uint32_t group_size = d_inner / group_count;
    const float* a_values = parameters;
    const float* d_values = parameters + head_count;
    const float* bias_values = parameters + 2 * head_count;
    const float* norm_values = parameters + 3 * head_count;

    const float* x_all = in_row + d_inner;
    const float* b_all = x_all + d_inner;
    const float* c_all = b_all + static_cast<size_t>(group_count) * state_size;
    const float* dt_raw = in_row + d_inner + conv_dim;

    for (uint32_t head = 0; head < head_count; ++head)
    {
        const uint32_t group = head / heads_per_group;
        const float dt = clamp_f32(float_softplus(dt_raw[head] + bias_values[head]),
                                   plan.mamba_dt_min,
                                   plan.mamba_dt_max);
        const float decay = std::exp(dt * a_values[head]);
        const float skip = d_values[head];

        const float* x_head = x_all + static_cast<size_t>(head) * head_dim;
        const float* b_group = b_all + static_cast<size_t>(group) * state_size;
        const float* c_group = c_all + static_cast<size_t>(group) * state_size;
        float* state = recurrent + static_cast<size_t>(head) * head_dim * state_size;
        float* out = output + static_cast<size_t>(head) * head_dim;

        for (uint32_t p = 0; p < head_dim; ++p)
        {
            const float x = x_head[p];
            float* state_row = state + static_cast<size_t>(p) * state_size;
            float_scale_add(state_row, decay, b_group, x * dt, state_size);
            out[p] = float_dot(state_row, c_group, state_size) + skip * x;
        }
    }

    // MambaRMSNormGated with norm_before_gate=False and one group per
    // `d_inner / kv_head_count` channels: gate first, then group RMS norm.
    float_silu_mul(output, in_row, output, 1.0f, 0.0f, d_inner);
    for (uint32_t group = 0; group < group_count; ++group)
    {
        const uint32_t base = group * group_size;
        float* values = output + base;
        const float square_sum = float_dot(values, values, group_size);
        const float inv_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(group_size) + plan.norm_epsilon);
        float_weighted_scale(values, values, norm_values + base, inv_rms, 0.0f, group_size);
    }
}

Result<void> forward_mamba2(const WeightStore& weights,
                            const CompiledOperatorTable& operators,
                            const AttentionBlockPlan& plan,
                            ExecutionBackend backend,
                            LayerCache& cache,
                            Mamba2Scratch& scratch,
                            const ActivationBuffer& hidden,
                            ActivationBuffer& output,
                            uint64_t optimization_flags)
{
    const bool normalize = plan.pre_attention_norm_weight != invalid_tensor_handle;
    const auto& vulkan_mamba = backend == ExecutionBackend::Vulkan
                                   ? operators.at(plan.mamba_vulkan_operator).mamba2
                                   : std::shared_ptr<Mamba2_vulkan>{};
    if (vulkan_mamba)
    {
        const bool device_norm = normalize && vulkan_mamba->has_input_rms_norm();
        const ActivationBuffer* normalized = &hidden;
        if (normalize && !device_norm)
        {
            forward_rms_norm(hidden,
                             weights.at(plan.pre_attention_norm_weight),
                             plan.norm_epsilon,
                             scratch.normalized,
                             plan.norm_weight_offset);
            normalized = &scratch.normalized;
        }
        ActivationBuffer& projected = &output == &hidden ? scratch.projected : output;
        if (!vulkan_mamba->forward(*normalized, cache, projected, device_norm))
            return Error{ErrorCode::InternalError, "Vulkan Mamba2 execution failed"};
        if (!has_flag(plan.flags, AttentionBlockExternalResidual))
            add_batch_inplace(projected, hidden);
        if (&projected != &output)
            output.swap(projected);
        return {};
    }

    const ActivationBuffer* normalized = &hidden;
    if (normalize)
    {
        forward_rms_norm(hidden,
                         weights.at(plan.pre_attention_norm_weight),
                         plan.norm_epsilon,
                         scratch.normalized,
                         plan.norm_weight_offset);
        normalized = &scratch.normalized;
    }

    const Mamba2PlanSize mamba_size = mamba2_plan_size(plan);
    const uint32_t d_inner = mamba_size.inner;
    const uint32_t conv_dim = mamba_size.conv;
    reset_recurrent_cache(cache,
                          static_cast<size_t>(conv_dim) * plan.convolution_kernel_size,
                          static_cast<size_t>(plan.head_count) * plan.value_head_dimension * plan.head_dimension);

    forward_linear(weights.at(plan.mamba_in_proj_weight),
                   *normalized,
                   scratch.in_proj,
                   optimization_flags,
                   operators.find_weight(plan.mamba_in_proj_weight),
                   ExecutionBackend::Cpu);

    const TensorData& conv_weight = weights.at(plan.mamba_conv_weight);
    const TensorData* conv_bias = plan.mamba_conv_bias != invalid_tensor_handle
                                      ? &weights.at(plan.mamba_conv_bias)
                                      : nullptr;
    prepare_mamba_parameters(weights.at(plan.mamba_a_log),
                             weights.at(plan.mamba_d),
                             weights.at(plan.mamba_dt_bias),
                             weights.at(plan.mamba_norm_weight),
                             conv_bias,
                             plan.head_count,
                             d_inner,
                             conv_dim,
                             scratch.parameters);
    const float* parameter_row = scratch.parameters.row(0);
    // Skip the bias pass when the checkpoint has no convolution bias.
    const float* conv_bias_values = conv_bias
                                        ? parameter_row + 3 * plan.head_count + d_inner
                                        : nullptr;

    scratch.y_norm.reset(hidden.rows(), d_inner, false);
    prepare_conv_taps(conv_weight, plan.convolution_kernel_size, conv_dim, cache);

    const size_t hidden_rows = hidden.rows();
    // A transaction snapshots the mixer state after every token, so it keeps
    // one row per chunk; ordinary prefill convolves the whole chunk at once.
    const size_t rows = cache.transaction.active ? 1 : hidden_rows;
    for (size_t first = 0; first < hidden_rows; first += rows)
    {
        conv_rows(plan.convolution_kernel_size,
                  conv_bias_values,
                  cache,
                  scratch.in_proj.row(0) + d_inner,
                  scratch.in_proj.columns(),
                  first,
                  rows,
                  conv_dim);
        for (size_t token = first; token < first + rows; ++token)
            mamba_step(parameter_row,
                       plan,
                       d_inner,
                       conv_dim,
                       scratch.in_proj.row(token),
                       cache.recurrent->state.data.data() + cache.recurrent->state.convolution_size,
                       scratch.y_norm.row(token));
        record_recurrent_cache_row(cache);
    }

    ActivationBuffer& projected = (&output == &hidden || &output == &scratch.y_norm)
                                      ? scratch.projected
                                      : output;
    forward_linear(weights.at(plan.output_weight),
                   scratch.y_norm,
                   projected,
                   optimization_flags,
                   operators.find_weight(plan.output_weight),
                   ExecutionBackend::Cpu);
    if (!has_flag(plan.flags, AttentionBlockExternalResidual))
        add_batch_inplace(projected, hidden);
    if (&projected != &output)
        output.swap(projected);
    cache.recurrent_tokens += hidden_rows;
    return {};
}

} // namespace moe
} // namespace ncnn
