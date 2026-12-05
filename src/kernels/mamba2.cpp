#include "kernels/mamba2.h"

#include "backends/vulkan/layer/mamba2_vulkan.h"
#include "fastmath.h"
#include "graph/compiledoperator.h"
#include "graph/graph.h"
#include "kernels/ops.h"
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
    float* bias = norm + d_inner;
    for (uint32_t column = 0; column < conv_dim; ++column)
        bias[column] = conv_bias ? tensor_value(*conv_bias, column) : 0.0f;
}

static void configure_mamba_cache(LayerCache& cache,
                                  uint32_t conv_dim,
                                  const AttentionBlockPlan& plan)
{
    reset_recurrent_cache(cache,
                          static_cast<size_t>(conv_dim) * plan.convolution_kernel_size,
                          static_cast<size_t>(plan.head_count) * plan.value_head_dimension * plan.head_dimension);
}

static void causal_conv_step(const TensorData& weight,
                             const float* bias_values,
                             uint32_t kernel_size,
                             uint32_t conv_dim,
                             std::vector<float>& taps,
                             std::vector<float>& state,
                             const float* raw_xbc,
                             float* activated_xbc) noexcept
{
    // Cache the [tap][channel] FP32 filter with the session state; the weights
    // are immutable, so decode avoids per-token dtype switches.
    if (taps.size() != static_cast<size_t>(kernel_size) * conv_dim)
    {
        taps.resize(static_cast<size_t>(kernel_size) * conv_dim);
        for (uint32_t tap = 0; tap < kernel_size; ++tap)
            for (uint32_t channel = 0; channel < conv_dim; ++channel)
                taps[static_cast<size_t>(tap) * conv_dim + channel] = tensor_value(weight, static_cast<size_t>(channel) * kernel_size + tap);
    }

    // State is stored [tap][channel], matching the shared recurrent-mixer
    // convolution state used by Gated DeltaNet.
    for (uint32_t channel = 0; channel < conv_dim; ++channel)
    {
        for (uint32_t tap = 0; tap + 1 < kernel_size; ++tap)
            state[static_cast<size_t>(tap) * conv_dim + channel] = state[static_cast<size_t>(tap + 1) * conv_dim + channel];
        state[static_cast<size_t>(kernel_size - 1) * conv_dim + channel] = raw_xbc[channel];

        float sum = bias_values[channel];
        for (uint32_t tap = 0; tap < kernel_size; ++tap)
        {
            const size_t index = static_cast<size_t>(tap) * conv_dim + channel;
            sum += state[index] * taps[index];
        }
        activated_xbc[channel] = sum;
    }
    // Activation is independent per element; one vectorized pass over the
    // contiguous row replaces a scalar call per channel.
    float_silu_inplace(activated_xbc, conv_dim);
}

static void mamba_step(const float* parameters,
                       const AttentionBlockPlan& plan,
                       uint32_t d_inner,
                       const float* z,
                       const float* xbc,
                       const float* dt_raw,
                       std::vector<float>& recurrent,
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

    const float* x_all = xbc;
    const float* b_all = xbc + d_inner;
    const float* c_all = xbc + d_inner + group_count * state_size;

    for (uint32_t head = 0; head < head_count; ++head)
    {
        const uint32_t group = head / heads_per_group;
        const float dt = std::clamp(float_softplus(dt_raw[head] + bias_values[head]),
                                    plan.mamba_dt_min,
                                    plan.mamba_dt_max);
        const float decay = std::exp(dt * a_values[head]);
        const float skip = d_values[head];

        const float* x_head = x_all + static_cast<size_t>(head) * head_dim;
        const float* b_group = b_all + static_cast<size_t>(group) * state_size;
        const float* c_group = c_all + static_cast<size_t>(group) * state_size;
        float* state = recurrent.data() + static_cast<size_t>(head) * head_dim * state_size;
        float* out = output + static_cast<size_t>(head) * head_dim;

        for (uint32_t p = 0; p < head_dim; ++p)
        {
            const float x = x_head[p];
            const float x_dt = x * dt;
            float* state_row = state + static_cast<size_t>(p) * state_size;
            float acc = 0.0f;
            for (uint32_t n = 0; n < state_size; ++n)
            {
                const float updated = state_row[n] * decay + x_dt * b_group[n];
                state_row[n] = updated;
                acc += updated * c_group[n];
            }
            out[p] = acc + skip * x;
        }
    }

    // MambaRMSNormGated with norm_before_gate=False and one group per
    // `d_inner / kv_head_count` channels: gate first, then group RMS norm.
    float_silu_mul(output, z, output, 1.0f, 0.0f, d_inner);

    for (uint32_t group = 0; group < group_count; ++group)
    {
        const uint32_t base = group * group_size;
        float* values = output + base;
        float square_sum = 0.0f;
        for (uint32_t i = 0; i < group_size; ++i)
            square_sum += values[i] * values[i];
        const float inv_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(group_size) + plan.norm_epsilon);
        for (uint32_t i = 0; i < group_size; ++i)
            values[i] *= inv_rms * norm_values[base + i];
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
    if (plan.head_count == 0
        || plan.kv_head_count == 0
        || plan.head_count % plan.kv_head_count != 0
        || plan.head_dimension == 0
        || plan.value_head_dimension == 0
        || plan.convolution_kernel_size == 0)
        return Error{ErrorCode::InvalidModel, "invalid Mamba2 runtime dimensions"};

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
    configure_mamba_cache(cache, conv_dim, plan);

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
    const float* conv_bias_values = parameter_row + 3 * plan.head_count + d_inner;

    scratch.conv_xbc.reset(1, conv_dim, false);
    scratch.y_norm.reset(hidden.rows(), d_inner, false);
    for (size_t token = 0; token < hidden.rows(); ++token)
    {
        const float* in_row = scratch.in_proj.row(token);
        causal_conv_step(conv_weight,
                         conv_bias_values,
                         plan.convolution_kernel_size,
                         conv_dim,
                         cache.recurrent_conv_taps,
                         cache.recurrent_convolution,
                         in_row + d_inner,
                         scratch.conv_xbc.row(0));
        mamba_step(parameter_row,
                   plan,
                   d_inner,
                   in_row,
                   scratch.conv_xbc.row(0),
                   in_row + d_inner + conv_dim,
                   cache.recurrent_state,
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
    cache.recurrent_tokens += hidden.rows();
    return {};
}

} // namespace moe
} // namespace ncnn
