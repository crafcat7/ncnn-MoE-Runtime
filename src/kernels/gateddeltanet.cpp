#include "gateddeltanet.h"

#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "cpu/cpu_ops.h"
#include "fastmath.h"
#include "bfloat16.h"
#include "ops.h"
#include "ops_internal.h"
#include "vector.h"
#include "statecache.h"
#include "backends/vulkan/linear/linear.h"
#include "graph/compiledoperator.h"
#include "engine/cpu.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

namespace ncnn {
namespace moe {

static void configure_gated_delta_cache(LayerCache& cache, const AttentionBlockPlan& plan)
{
    const uint32_t key_size = plan.kv_head_count * plan.head_dimension;
    const uint32_t value_size = plan.head_count * plan.value_head_dimension;
    const uint32_t convolution_size = key_size * 2 + value_size;
    reset_recurrent_cache(cache,
                          static_cast<size_t>(convolution_size) * plan.convolution_kernel_size,
                          static_cast<size_t>(plan.head_count) * plan.head_dimension * plan.value_head_dimension);
}

void prepare_conv_taps(const TensorData& weight,
                       uint32_t kernel_size,
                       uint32_t columns,
                       LayerCache& cache)
{
    // The weights are immutable, so the [tap][channel] FP32 filter is cached
    // with the session state and rebuilt only when the geometry changes.
    assert(weight.element_count() >= static_cast<uint64_t>(kernel_size) * columns);
    std::vector<float>& taps = cache.recurrent->taps;
    if (taps.size() == static_cast<size_t>(kernel_size) * columns)
        return;
    taps.resize(static_cast<size_t>(kernel_size) * columns);
    for (uint32_t tap = 0; tap < kernel_size; ++tap)
        for (uint32_t channel = 0; channel < columns; ++channel)
            taps[static_cast<size_t>(tap) * columns + channel] = tensor_value(weight, static_cast<size_t>(channel) * kernel_size + tap);
}

void conv_rows(uint32_t kernel_size,
               const float* bias,
               LayerCache& cache,
               float* values,
               size_t value_stride,
               size_t first,
               size_t row_count,
               uint32_t columns)
{
    std::vector<float>& taps = cache.recurrent->taps;
    assert(taps.size() == static_cast<size_t>(kernel_size) * columns);
    float* state = cache.recurrent->state.data.data();
    const CpuMicroOps& ops = cpu_micro_ops();

    // Split prefill by channel and keep a single decode row serial.
    const uint32_t team_size = row_count > 1
                                   ? static_cast<uint32_t>(cpu_linear_team_size(static_cast<uint64_t>(row_count) * columns * kernel_size,
                                                                                DType::Float32))
                                   : 1;
    const auto process_range = [&](uint32_t begin, uint32_t end) {
        if (kernel_size == 4)
        {
            ops.gdn_conv4(state, values, value_stride, first, row_count, begin, end, columns, taps.data());
        }
        else
        {
            for (size_t token = 0; token < row_count; ++token)
            {
                float* row = values + (first + token) * value_stride;
                for (uint32_t channel = begin; channel < end; ++channel)
                {
                    const float current = row[channel];
                    for (uint32_t tap = 0; tap + 1 < kernel_size; ++tap)
                        state[static_cast<size_t>(tap) * columns + channel] = state[static_cast<size_t>(tap + 1) * columns + channel];
                    state[static_cast<size_t>(kernel_size - 1) * columns + channel] = current;
                    float sum = 0.0f;
                    for (uint32_t tap = 0; tap < kernel_size; ++tap)
                        sum += state[static_cast<size_t>(tap) * columns + channel]
                               * taps[static_cast<size_t>(tap) * columns + channel];
                    row[channel] = sum;
                }
            }
        }
        // Apply the epilogue while this worker still owns the same channels.
        if (bias)
        {
            for (size_t token = 0; token < row_count; ++token)
                ops.float_scaled_add(values + (first + token) * value_stride + begin, bias + begin, 1.0f, end - begin);
        }
        for (size_t token = 0; token < row_count; ++token)
            ops.float_silu_inplace(values + (first + token) * value_stride + begin, end - begin);
    };

    if (team_size <= 1)
    {
        process_range(0, columns);
    }
    else
    {
        // Keep adjacent workers on separate 128-byte cache lines.
        const uint32_t chunk_size = ((columns - 1) / team_size / 32 + 1) * 32;
#pragma omp parallel num_threads(team_size)
        {
            cpu_bind_thread();
#pragma omp for schedule(static)
            for (int64_t chunk = 0; chunk < static_cast<int64_t>(team_size); ++chunk)
            {
                const uint32_t begin = static_cast<uint32_t>(chunk) * chunk_size;
                if (begin >= columns)
                    continue;
                const uint32_t end = std::min(columns, begin + chunk_size);
                process_range(begin, end);
            }
        }
    }
}

static void gdn_recurrence(const WeightStore& weights,
                           const AttentionBlockPlan& plan,
                           LayerCache& cache,
                           GatedDeltaScratch& scratch,
                           bool fused_input,
                           size_t first_row,
                           size_t row_count)
{
    const uint32_t key_size = plan.kv_head_count * plan.head_dimension;
    const uint32_t value_size = plan.head_count * plan.value_head_dimension;
    const uint32_t convolution_size = key_size * 2 + value_size;
    const uint32_t head_ratio = plan.head_count / plan.kv_head_count;
    const float query_scale = 1.0f / std::sqrt(static_cast<float>(plan.head_dimension));
    const TensorData& time_bias = weights.at(plan.delta_time_bias);
    const TensorData& decay_log = weights.at(plan.delta_decay_log);
    const TensorData& norm_weight = weights.at(plan.delta_norm_weight);
    const size_t qkv_stride = fused_input ? scratch.fused_input.columns() : scratch.qkv.columns();
    const size_t z_stride = fused_input ? scratch.fused_input.columns() : scratch.z.columns();
    const size_t beta_stride = fused_input ? scratch.fused_input.columns() : scratch.beta.columns();
    const size_t alpha_stride = fused_input ? scratch.fused_input.columns() : scratch.alpha.columns();
    float* qkv = fused_input ? scratch.fused_input.row(first_row) : scratch.qkv.row(first_row);
    const float* z = fused_input ? qkv + convolution_size : scratch.z.row(first_row);
    const float* beta_values = fused_input ? z + value_size : scratch.beta.row(first_row);
    const float* alpha_values = fused_input ? beta_values + plan.head_count : scratch.alpha.row(first_row);
    float* recurrent_output = scratch.recurrent_output.row(first_row);
    const CpuMicroOps& ops = cpu_micro_ops();

    // The recurrence performs several state/value vector sweeps per element;
    // this factor estimates that work for the shared linear team policy.
    const uint64_t operation_count = static_cast<uint64_t>(row_count)
                                     * static_cast<uint64_t>(plan.head_count)
                                     * static_cast<uint64_t>(plan.head_dimension)
                                     * static_cast<uint64_t>(plan.value_head_dimension)
                                     * 8;
    const uint32_t head_team_size = std::min(plan.head_count,
                                             static_cast<uint32_t>(cpu_linear_team_size(operation_count,
                                                                                        DType::Float32)));
    const bool bounded_gate = has_flag(plan.flags, AttentionBlockDeltaGate);
    const bool sigmoid_gate = has_flag(plan.flags, AttentionBlockSigmoidGate);
    const uint32_t gate_channels = plan.delta_gate_channels;
    const float* norm = norm_weight.dtype == DType::Float32 ? norm_weight.float32_values().data() : nullptr;
    const uint16_t* norm_bf16 = norm_weight.dtype == DType::BFloat16 ? norm_weight.bfloat16_values().data() : nullptr;

#pragma omp parallel num_threads(head_team_size) if (head_team_size > 1)
    {
        cpu_bind_thread();
        // Normalize each shared Q/K pair once before the value heads use it.
#pragma omp for schedule(static)
        for (int64_t token_index = 0; token_index < static_cast<int64_t>(row_count); ++token_index)
        {
            float* token_qkv = qkv + token_index * qkv_stride;
            for (uint32_t key_head = 0; key_head < plan.kv_head_count; ++key_head)
            {
                float* query = token_qkv + static_cast<size_t>(key_head) * plan.head_dimension;
                float* key = token_qkv + key_size
                             + static_cast<size_t>(key_head) * plan.head_dimension;
                ops.float_l2_scale_inplace(query, 1e-6f, plan.head_dimension);
                ops.float_l2_scale_inplace(key, 1e-6f, plan.head_dimension);
            }
        }

#pragma omp for schedule(static)
        for (int64_t value_head_index = 0;
             value_head_index < static_cast<int64_t>(plan.head_count);
             ++value_head_index)
        {
            const uint32_t value_head = static_cast<uint32_t>(value_head_index);
            const uint32_t key_head = value_head / head_ratio;
            float* recurrent = cache.recurrent->state.data.data() + cache.recurrent->state.convolution_size
                               + static_cast<size_t>(value_head) * plan.head_dimension
                                     * plan.value_head_dimension;
            const float decay_scale = -float_approximate_exp(tensor_value(decay_log, value_head));
            const size_t gate_offset = static_cast<size_t>(value_head) * gate_channels;
            const float bias = bounded_gate ? 0.0f : tensor_value(time_bias, gate_offset);
            for (size_t token_index = 0; token_index < row_count; ++token_index)
            {
                float* token_qkv = qkv + token_index * qkv_stride;
                const float* query = token_qkv + static_cast<size_t>(key_head) * plan.head_dimension;
                const float* key = token_qkv + key_size
                                   + static_cast<size_t>(key_head) * plan.head_dimension;
                float* value = token_qkv + key_size * 2
                               + static_cast<size_t>(value_head) * plan.value_head_dimension;
                const float* token_beta = beta_values + token_index * beta_stride;
                const float* token_alpha = alpha_values + token_index * alpha_stride
                                           + gate_offset;
                const float beta = float_sigmoid(token_beta[value_head]);
                float* head_output = recurrent_output
                                     + token_index * scratch.recurrent_output.columns()
                                     + static_cast<size_t>(value_head) * plan.value_head_dimension;
                if (!bounded_gate)
                {
                    const float decay = float_approximate_exp(decay_scale * float_softplus(token_alpha[0] + bias));
                    ops.gdn_step(recurrent, key, query, value, plan.head_dimension,
                                 plan.value_head_dimension, decay, beta, query_scale, head_output);
                }
                else
                {
                    // Reuse the value projection for the rank-one update. No
                    // other head reads this slice after convolution.
                    const uint32_t width = plan.value_head_dimension;
                    std::fill_n(head_output, width, 0.0f);
                    for (uint32_t i = 0; i < plan.head_dimension; ++i)
                    {
                        const float gate = token_alpha[i] + tensor_value(time_bias, gate_offset + i);
                        const float decay = float_approximate_exp(plan.delta_lower_bound * float_sigmoid(-decay_scale * gate));
                        ops.scale_add(recurrent + static_cast<size_t>(i) * width, decay, head_output, key[i], width);
                    }
                    for (uint32_t i = 0; i < width; ++i)
                        value[i] = (value[i] - head_output[i]) * beta;
                    std::fill_n(head_output, width, 0.0f);
                    for (uint32_t i = 0; i < plan.head_dimension; ++i)
                        ops.scaled_acc(recurrent + static_cast<size_t>(i) * width, value, key[i], head_output, query[i], width);
                    ops.float_scale_inplace(head_output, query_scale, width);
                }

                const float* head_gate = z + token_index * z_stride
                                         + static_cast<size_t>(value_head) * plan.value_head_dimension;
                if (norm)
                    ops.float_rms_norm(head_output, head_output, norm, plan.norm_epsilon, 0.0f, plan.value_head_dimension);
                else if (norm_bf16)
                    ops.bfloat16_rms_norm(head_output, head_output, norm_bf16, plan.norm_epsilon, 0.0f, plan.value_head_dimension);
                else
                {
                    const float square_sum = ops.float_dot(head_output, head_output, plan.value_head_dimension);
                    const float inverse_rms = 1.0f
                                              / std::sqrt(square_sum
                                                              / static_cast<float>(plan.value_head_dimension)
                                                          + plan.norm_epsilon);
                    for (uint32_t value_column = 0;
                         value_column < plan.value_head_dimension;
                         ++value_column)
                    {
                        head_output[value_column] *= inverse_rms
                                                     * tensor_value(norm_weight, value_column)
                                                     * (sigmoid_gate ? float_sigmoid(head_gate[value_column])
                                                                     : head_gate[value_column] * float_sigmoid(head_gate[value_column]));
                    }
                    continue;
                }
                if (sigmoid_gate)
                    ops.float_sigmoid_mul(head_output, head_gate, head_output, plan.value_head_dimension);
                else
                    ops.float_silu_mul(head_output, head_gate, head_output, 1.0f, 0.0f, plan.value_head_dimension);
            }
        }
    }
}

Result<void> forward_gated_delta(const WeightStore& weights,
                                 const CompiledOperatorTable& operators,
                                 const AttentionBlockPlan& plan,
                                 ExecutionBackend backend,
                                 LayerCache& cache,
                                 GatedDeltaScratch& scratch,
                                 const ActivationBuffer& hidden,
                                 ActivationBuffer& output,
                                 uint64_t optimization_flags)
{
    const CompiledOperator& gated_delta_operator = operators.at(plan.gated_delta_vulkan_operator);
    if (backend == ExecutionBackend::Vulkan && !gated_delta_operator.gated_delta)
        return Error{ErrorCode::InternalError, "Vulkan Gated DeltaNet was selected without a complete device operator"};
    const bool device_state_available = backend == ExecutionBackend::Vulkan
                                        && gated_delta_operator.gated_delta;
    const ActivationBuffer* normalized = &hidden;
    bool normalized_ready = false;
    if (device_state_available)
    {
        const bool device_input_rms_norm = gated_delta_operator.gated_delta->has_input_rms_norm();
        if (!device_input_rms_norm)
        {
            if (plan.pre_attention_norm_weight != invalid_tensor_handle)
            {
                forward_rms_norm(hidden,
                                 weights.at(plan.pre_attention_norm_weight),
                                 plan.norm_epsilon,
                                 scratch.normalized,
                                 plan.norm_weight_offset);
                normalized = &scratch.normalized;
            }
            normalized_ready = true;
        }
        const bool device_executed = device_input_rms_norm
                                         ? gated_delta_operator.gated_delta->forward_input_rms_norm(hidden,
                                                                                                    cache,
                                                                                                    scratch.projected)
                                         : gated_delta_operator.gated_delta->forward(*normalized,
                                                                                     cache,
                                                                                     scratch.projected);
        if (device_executed)
        {
            if (has_flag(plan.flags, AttentionBlockExternalResidual))
                output.swap(scratch.projected);
            else
            {
                add_batch_inplace(scratch.projected, hidden);
                output.swap(scratch.projected);
            }
            return {};
        }

        return Error{ErrorCode::InternalError, "Vulkan Gated DeltaNet execution failed"};
    }

    if (!normalized_ready)
    {
        if (plan.pre_attention_norm_weight != invalid_tensor_handle)
        {
            forward_rms_norm(hidden,
                             weights.at(plan.pre_attention_norm_weight),
                             plan.norm_epsilon,
                             scratch.normalized,
                             plan.norm_weight_offset);
            normalized = &scratch.normalized;
        }
        normalized_ready = true;
    }

    configure_gated_delta_cache(cache, plan);
    const uint32_t key_size = plan.kv_head_count * plan.head_dimension;
    const uint32_t value_size = plan.head_count * plan.value_head_dimension;
    const uint32_t convolution_size = key_size * 2 + value_size;
    const uint32_t fused_columns = convolution_size + value_size
                                   + plan.head_count * (1 + plan.delta_gate_channels);
    const CompiledOperator& fused_delta_operator = operators.at(plan.fused_delta_input_operator);
    bool fused_input = backend == ExecutionBackend::Vulkan
                       && fused_delta_operator.dense
                       && fused_delta_operator.dense->forward(*normalized, scratch.fused_input);
    if (fused_input)
    {
        fused_input = scratch.fused_input.rows() == hidden.rows()
                      && scratch.fused_input.columns() == fused_columns;
    }
    if (!fused_input)
    {
        ActivationBuffer* quantized_input = scratch.fused_input.dtype() == DType::Float32
                                                    && &scratch.fused_input != normalized
                                                    && &scratch.fused_input != &hidden
                                                ? &scratch.fused_input
                                                : nullptr;
        if (backend != ExecutionBackend::Cpu
            || !forward_linear({&weights.at(plan.delta_qkv_weight),
                                &weights.at(plan.delta_z_weight)},
                               *normalized, {&scratch.qkv, &scratch.z}, optimization_flags,
                               {operators.find_weight(plan.delta_qkv_weight),
                                operators.find_weight(plan.delta_z_weight)},
                               quantized_input))
        {
            const TensorData& qkv = weights.at(plan.delta_qkv_weight);
            const TensorData& z = weights.at(plan.delta_z_weight);
            forward_linear(qkv, *normalized, scratch.qkv, optimization_flags,
                           operators.find_weight(plan.delta_qkv_weight), ExecutionBackend::Cpu,
                           qkv.input_column_indices.empty() ? nullptr : quantized_input);
            forward_linear(z, *normalized, scratch.z, optimization_flags,
                           operators.find_weight(plan.delta_z_weight), ExecutionBackend::Cpu,
                           z.input_column_indices.empty() ? nullptr : quantized_input);
        }
        if (backend != ExecutionBackend::Cpu
            || !forward_linear({&weights.at(plan.delta_beta_weight),
                                &weights.at(plan.delta_alpha_weight)},
                               *normalized, {&scratch.beta, &scratch.alpha}, optimization_flags,
                               {operators.find_weight(plan.delta_beta_weight),
                                operators.find_weight(plan.delta_alpha_weight)},
                               quantized_input))
        {
            const TensorData& beta = weights.at(plan.delta_beta_weight);
            const TensorData& alpha = weights.at(plan.delta_alpha_weight);
            forward_linear(beta, *normalized, scratch.beta, optimization_flags,
                           operators.find_weight(plan.delta_beta_weight), ExecutionBackend::Cpu,
                           beta.input_column_indices.empty() ? nullptr : quantized_input);
            forward_linear(alpha, *normalized, scratch.alpha, optimization_flags,
                           operators.find_weight(plan.delta_alpha_weight), ExecutionBackend::Cpu,
                           alpha.input_column_indices.empty() ? nullptr : quantized_input);
        }
    }
    scratch.recurrent_output.reset(hidden.rows(),
                                   value_size,
                                   false);
    const size_t hidden_rows = hidden.rows();
    // Transactions retain each token's state; ordinary prefill shares one
    // head team across all rows without changing their recurrent order.
    const size_t rows = cache.transaction.active ? 1 : hidden_rows;
    float* conv_values = fused_input ? scratch.fused_input.row(0) : scratch.qkv.row(0);
    const size_t conv_stride = fused_input ? scratch.fused_input.columns() : scratch.qkv.columns();
    prepare_conv_taps(weights.at(plan.delta_convolution_weight),
                      plan.convolution_kernel_size,
                      convolution_size,
                      cache);
    for (size_t first = 0; first < hidden_rows; first += rows)
    {
        conv_rows(plan.convolution_kernel_size,
                  nullptr,
                  cache,
                  conv_values,
                  conv_stride,
                  first,
                  rows,
                  convolution_size);
        gdn_recurrence(weights,
                       plan,
                       cache,
                       scratch,
                       fused_input,
                       first,
                       rows);
        record_recurrent_cache_row(cache);
    }
    ActivationBuffer& projected = (&output == &hidden || &output == &scratch.recurrent_output)
                                      ? scratch.projected
                                      : output;
    forward_linear(weights.at(plan.output_weight),
                   scratch.recurrent_output,
                   projected,
                   optimization_flags,
                   operators.find_weight(plan.output_weight),
                   backend);
    if (!has_flag(plan.flags, AttentionBlockExternalResidual))
        add_batch_inplace(projected, hidden);
    if (&projected != &output)
        output.swap(projected);
    cache.recurrent_tokens += hidden_rows;
    return {};
}

bool forward_gated_delta_batch(const WeightStore& weights,
                               const CompiledOperatorTable& operators,
                               const AttentionBlockPlan& plan,
                               ExecutionBackend backend,
                               Span<GatedDeltaBatchEntry> entries,
                               std::vector<GatedDeltaBatchEntry_vulkan>& device_entries,
                               uint64_t optimization_flags)
{
    if (entries.empty())
        return true;
    const CompiledOperator& gated_delta_operator = operators.at(plan.gated_delta_vulkan_operator);
    const auto forward_each = [&]() {
        for (GatedDeltaBatchEntry& entry : entries)
        {
            if (!entry.hidden || !entry.scratch || !entry.cache || !entry.output)
                return false;
            auto executed = forward_gated_delta(weights,
                                                operators,
                                                plan,
                                                backend,
                                                *entry.cache,
                                                *entry.scratch,
                                                *entry.hidden,
                                                *entry.output,
                                                optimization_flags);
            if (!executed)
                return false;
        }
        return true;
    };
    if (backend != ExecutionBackend::Vulkan
        || !gated_delta_operator.gated_delta
        || entries.size() == 1)
    {
        return forward_each();
    }

    device_entries.clear();
    // Validate the complete batch before normalizing any row. A transaction
    // without an existing device mirror cannot enter the batch kernel, while
    // its single-row Vulkan path can still initialize and execute state.
    if (std::any_of(entries.begin(), entries.end(), [](const GatedDeltaBatchEntry& entry) {
            return !entry.hidden || !entry.scratch || !entry.cache || !entry.output
                   || entry.hidden->rows() != 1
                   || (entry.cache->transaction.active
                       && !entry.cache->recurrent_device_state);
        }))
    {
        return forward_each();
    }

    device_entries.reserve(entries.size());
    for (GatedDeltaBatchEntry& entry : entries)
    {
        const ActivationBuffer* normalized = entry.hidden;
        if (plan.pre_attention_norm_weight != invalid_tensor_handle)
        {
            forward_rms_norm(*entry.hidden,
                             weights.at(plan.pre_attention_norm_weight),
                             plan.norm_epsilon,
                             entry.scratch->normalized,
                             plan.norm_weight_offset);
            normalized = &entry.scratch->normalized;
        }
        device_entries.push_back({normalized,
                                  entry.cache,
                                  &entry.scratch->projected});
    }

    GatedDeltaBatchResult_vulkan batch_result = GatedDeltaBatchResult_vulkan::NotExecuted;
    if (!device_entries.empty()
        && device_entries.size() == entries.size())
    {
        batch_result = gated_delta_operator.gated_delta->forward_batch(device_entries);
    }
    if (batch_result == GatedDeltaBatchResult_vulkan::Executed)
    {
        for (GatedDeltaBatchEntry& entry : entries)
        {
            if (has_flag(plan.flags, AttentionBlockExternalResidual))
                entry.output->swap(entry.scratch->projected);
            else
            {
                add_batch_inplace(entry.scratch->projected, *entry.hidden);
                entry.output->swap(entry.scratch->projected);
            }
            entry.cache->recurrent.reset();
            record_recurrent_cache_row(*entry.cache);
        }
        return true;
    }
    if (batch_result == GatedDeltaBatchResult_vulkan::Failed)
        return false;

    // An unsupported batch shape can use each Session's selected backend.
    // A device allocation or execution failure returned above is terminal.
    return forward_each();
}

} // namespace moe
} // namespace ncnn
