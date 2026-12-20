#include "ple.h"

#include "attention.h"
#include "fastmath.h"
#include "graph/compiledoperator.h"
#include "ops.h"
#include "statecache.h"
#include "vector.h"
#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "storage/weightstore.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ncnn {
namespace moe {

static float ple_sigmoid(float value) noexcept
{
    return 1.0f / (1.0f + std::exp(-value));
}

static void forward_grouped_rms_norm(const ActivationBuffer& input, const TensorData& weight,
                                     uint32_t group_size, float epsilon,
                                     float weight_offset, ActivationBuffer& output)
{
    output.reset(input.rows(), input.columns(), false);
    const Span<const uint16_t> norm = weight.bfloat16_values();
    const uint32_t group_count = input.columns() / group_size;
    for (size_t row_index = 0; row_index < input.rows(); ++row_index)
    {
        const float* source = input.row(row_index);
        float* destination = output.row(row_index);
        for (uint32_t group = 0; group < group_count; ++group)
        {
            const size_t offset = static_cast<size_t>(group) * group_size;
            bfloat16_rms_norm(destination + offset, source + offset, norm.data() + offset, epsilon, weight_offset, group_size);
        }
    }
}

static int64_t wrapped_product(int64_t left, int64_t right) noexcept
{
    const uint64_t product = static_cast<uint64_t>(left) * static_cast<uint64_t>(right);
    return bit_cast_u64_to_i64(product);
}

static int64_t floor_remainder(int64_t value, int64_t divisor) noexcept
{
    const int64_t remainder = value % divisor;
    return remainder < 0 ? remainder + divisor : remainder;
}

static Result<void> embedding_row(const WeightStore& weights,
                                  const PleBlockPlan& plan,
                                  Span<const uint64_t> shard_ends,
                                  uint64_t global_row,
                                  float* destination)
{
    const auto shard_it = std::upper_bound(shard_ends.begin(), shard_ends.end(), global_row);
    if (shard_it != shard_ends.end())
    {
        const size_t shard_index = static_cast<size_t>(std::distance(shard_ends.begin(), shard_it));
        const uint64_t shard_base = shard_index == 0 ? 0 : shard_ends[shard_index - 1];
        const TensorData& shard = weights.at(plan.embedding_shards[shard_index]);
        forward_embedding_row(shard, static_cast<uint32_t>(global_row - shard_base), destination);
        return {};
    }
    return Error{ErrorCode::InvalidModel, "PLE hash index exceeds embedding shards"};
}

Result<void> forward_ple(const WeightStore& weights,
                         const CompiledOperatorTable& operators,
                         const PleBlockPlan& plan,
                         const MoeModelDescriptor& descriptor,
                         Span<const int32_t> input_ids,
                         LayerCache& cache,
                         AttentionScratch& scratch,
                         ActivationBuffer& hidden,
                         uint64_t flags)
{
    if (!plan.enabled())
        return {};
    const uint32_t multiplier = descriptor.hyper_connection_multiplier;
    const uint32_t hidden_size = descriptor.hidden_size;
    const float norm_epsilon = descriptor.norm_epsilon;
    const float norm_weight_offset = descriptor.norm_weight_offset;
    const uint32_t expanded_size = multiplier * hidden_size;
    const uint32_t head_count = (plan.ngram_size - 1) * plan.heads_per_ngram;
    if (multiplier == 0 || hidden.rows() != input_ids.size()
        || hidden.columns() != expanded_size || plan.ngram_size < 2
        || plan.convolution_kernel_size == 0 || head_count == 0
        || plan.embedding_dimension % head_count != 0)
    {
        return Error{ErrorCode::InvalidArgument, "invalid PLE execution dimensions"};
    }
    const uint32_t head_dimension = plan.embedding_dimension / head_count;
    const TensorData& multipliers = weights.at(plan.hash_multipliers);
    const TensorData& vocabulary_sizes = weights.at(plan.head_vocabulary_sizes);
    const TensorData& offsets = weights.at(plan.head_offsets);
    if (multipliers.int64_values().size() != plan.ngram_size
        || vocabulary_sizes.int64_values().size() != head_count
        || offsets.int64_values().size() != head_count)
    {
        return Error{ErrorCode::InvalidModel, "invalid PLE hash metadata"};
    }

    const uint32_t context_length = plan.ngram_size - 1;
    if (cache.ple_token_history.size() > context_length)
        return Error{ErrorCode::InternalError, "invalid PLE token history"};
    if (plan.shard_ends.size() != plan.embedding_shards.size())
        return Error{ErrorCode::InvalidModel, "invalid PLE embedding shard offsets"};
    ActivationBuffer& embeddings = scratch.normalized;
    embeddings.reset(input_ids.size(), plan.embedding_dimension, false);
    for (size_t row_index = 0; row_index < input_ids.size(); ++row_index)
    {
        int64_t mixed = wrapped_product(input_ids[row_index], multipliers.int64_values()[0]);
        bool crossed_eos = false;
        uint32_t head = 0;
        for (uint32_t ngram = 2; ngram <= plan.ngram_size; ++ngram)
        {
            const uint32_t shift = ngram - 1;
            int32_t previous_token = static_cast<int32_t>(plan.eos_token_id);
            if (row_index >= shift)
                previous_token = input_ids[row_index - shift];
            else if (shift - row_index <= cache.ple_token_history.size())
                previous_token = cache.ple_token_history[cache.ple_token_history.size() - (shift - row_index)];
            crossed_eos = crossed_eos || previous_token == static_cast<int32_t>(plan.eos_token_id);
            const int64_t token = crossed_eos ? static_cast<int64_t>(plan.eos_token_id)
                                              : static_cast<int64_t>(previous_token);
            const int64_t product = wrapped_product(token, multipliers.int64_values()[shift]);
            mixed = bit_cast_u64_to_i64(bit_cast_i64_to_u64(mixed)
                                        ^ bit_cast_i64_to_u64(product));
            for (uint32_t local_head = 0; local_head < plan.heads_per_ngram; ++local_head, ++head)
            {
                const int64_t vocabulary_size = vocabulary_sizes.int64_values()[head];
                const int64_t offset = offsets.int64_values()[head];
                if (vocabulary_size <= 0 || offset < 0)
                    return Error{ErrorCode::InvalidModel, "invalid PLE head vocabulary metadata"};
                const uint64_t index = static_cast<uint64_t>(floor_remainder(mixed, vocabulary_size) + offset);
                float* destination = embeddings.row(row_index) + static_cast<size_t>(head) * head_dimension;
                auto source = embedding_row(weights, plan, plan.shard_ends, index, destination);
                if (!source)
                    return source.error();
            }
        }
    }
    std::vector<int32_t>& history = cache.ple_token_history;
    const bool step_history_per_row = cache.transaction.active && input_ids.size() > 1;
    if (!step_history_per_row)
    {
        if (input_ids.size() >= context_length)
            history.assign(input_ids.end() - context_length, input_ids.end());
        else
        {
            history.insert(history.begin(), context_length - history.size(), static_cast<int32_t>(plan.eos_token_id));
            if (!input_ids.empty())
            {
                std::move(history.begin() + input_ids.size(), history.end(), history.begin());
                std::copy(input_ids.begin(), input_ids.end(), history.end() - input_ids.size());
            }
        }
    }

    ActivationBuffer& key = scratch.key;
    ActivationBuffer& value = scratch.value;
    forward_linear(weights.at(plan.key_weight),
                   embeddings,
                   key,
                   flags,
                   operators.find_weight(plan.key_weight),
                   ExecutionBackend::Cpu,
                   &scratch.quantized_input);
    forward_linear(weights.at(plan.value_weight),
                   embeddings,
                   value,
                   flags,
                   operators.find_weight(plan.value_weight),
                   ExecutionBackend::Cpu,
                   &scratch.quantized_input);
    ActivationBuffer& key_normed = scratch.query;
    ActivationBuffer& query_normed = scratch.gate;
    forward_grouped_rms_norm(key, weights.at(plan.key_norm_weight), hidden_size,
                             norm_epsilon, norm_weight_offset, key_normed);
    forward_grouped_rms_norm(hidden, weights.at(plan.query_norm_weight), hidden_size,
                             norm_epsilon, norm_weight_offset, query_normed);

    ActivationBuffer& gated = scratch.attention;
    gated.reset(input_ids.size(), expanded_size, false);
    const float inverse_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(hidden_size));
    for (size_t row_index = 0; row_index < input_ids.size(); ++row_index)
    {
        for (uint32_t copy = 0; copy < multiplier; ++copy)
        {
            const size_t offset = static_cast<size_t>(copy) * hidden_size;
            float score = 0.0f;
            for (uint32_t column = 0; column < hidden_size; ++column)
                score += key_normed.row(row_index)[offset + column]
                         * query_normed.row(row_index)[offset + column];
            score *= inverse_sqrt_hidden;
            if (score > 0.0f)
                score = std::sqrt(std::max(score, 1e-6f));
            else if (score < 0.0f)
                score = -std::sqrt(std::max(-score, 1e-6f));
            const float gate = ple_sigmoid(score);
            for (uint32_t column = 0; column < hidden_size; ++column)
                gated.row(row_index)[offset + column] = gate * value.row(row_index)[column];
        }
    }

    ActivationBuffer& convolution_input = scratch.projected;
    forward_grouped_rms_norm(gated, weights.at(plan.convolution_norm_weight),
                             hidden_size, norm_epsilon, norm_weight_offset,
                             convolution_input);
    const uint32_t kernel_size = plan.convolution_kernel_size;
    const uint32_t ngram_size = plan.ngram_size;
    const uint32_t state_length = (kernel_size - 1) * ngram_size;
    const size_t state_elements = static_cast<size_t>(state_length) * expanded_size;
    if (!cache.ple)
        cache.ple.reset(new PleCache);
    if (cache.ple->convolution.empty())
    {
        cache.ple->convolution.assign(state_elements, 0.0f);
        cache.ple->first_slot = 0;
    }
    else if (cache.ple->convolution.size() != state_elements)
        return Error{ErrorCode::InternalError, "invalid PLE convolution state"};
    if (state_length == 0)
        cache.ple->first_slot = 0;
    else if (cache.ple->first_slot >= state_length)
        return Error{ErrorCode::InternalError, "invalid PLE convolution cursor"};

    uint32_t first_slot = cache.ple->first_slot;
    float* state = cache.ple->convolution.data();
    const Span<const uint16_t> convolution_weight = weights.at(plan.convolution_weight).bfloat16_values();
    const bool fast_silu = has_flag(flags, OptimizationCpuFastSilu);
    for (size_t row_index = 0; row_index < input_ids.size(); ++row_index)
    {
        const float* current = convolution_input.row(row_index);
        const float* gated_row = gated.row(row_index);
        float* hidden_row = hidden.row(row_index);
        for (uint32_t channel = 0; channel < expanded_size; ++channel)
        {
            float convolution = 0.0f;
            size_t tap = first_slot;
            for (uint32_t kernel = 0; kernel + 1 < kernel_size; ++kernel)
            {
                const float sample = state[static_cast<size_t>(tap) * expanded_size + channel];
                convolution += sample * bfloat16_to_float(convolution_weight[static_cast<size_t>(channel) * kernel_size + kernel]);
                tap += ngram_size;
                if (tap >= state_length)
                    tap -= state_length;
            }
            convolution += current[channel]
                           * bfloat16_to_float(convolution_weight[static_cast<size_t>(channel) * kernel_size
                                                                  + kernel_size - 1]);
            hidden_row[channel] += gated_row[channel]
                                   + (fast_silu ? float_silu(convolution)
                                                : scaled_silu(convolution, 1.0f, flags));
        }
        if (state_length != 0)
        {
            std::copy_n(current,
                        expanded_size,
                        state + static_cast<size_t>(first_slot) * expanded_size);
            ++first_slot;
            if (first_slot == state_length)
                first_slot = 0;
        }
        cache.ple->first_slot = first_slot;
        if (step_history_per_row)
        {
            history.insert(history.begin(), context_length - history.size(), static_cast<int32_t>(plan.eos_token_id));
            std::move(history.begin() + 1, history.end(), history.begin());
            history.back() = input_ids[row_index];
        }
        record_ple_cache_row(cache);
    }
    return {};
}

} // namespace moe
} // namespace ncnn
