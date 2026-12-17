#include "router.h"

#include "kernels/fastmath.h"
#include "kernels/vector.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace ncnn {
namespace moe {

static bool route_precedes(const RouteCandidate& left, const RouteCandidate& right)
{
    return left.score > right.score || (left.score == right.score && left.expert_id < right.expert_id);
}

static float score_router_logit(float logit, RouterScoreFunction score_function)
{
    if (score_function == RouterScoreFunction::Sigmoid)
        return float_sigmoid(logit);
    return std::sqrt(float_softplus(logit));
}

static float mixer_weight(const float* logits, uint32_t n, uint32_t keep, uint32_t skip, float eps)
{
    float max = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < n; ++i)
        if (i != skip)
            max = std::max(max, logits[i]);
    if (!std::isfinite(max))
        return 0.0f;

    const float lim = 2.0f * eps;
    float sum = 0.0f;
    float chosen = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
    {
        if (i == skip)
            continue;
        const float v = logits[i];
        const float f = std::max(std::abs(v), max);
        if (f > 0.0f && ((max - v) / f) > lim)
            continue;
        const float w = float_approximate_exp(v - max);
        sum += w;
        if (i == keep)
            chosen = w;
    }
    return sum > 0.0f ? chosen / sum : 0.0f;
}

static void router_scores(const float* logits, uint32_t size, RouterScoreFunction score_function, std::vector<float>& scores)
{
    scores.resize(size);
    if (score_function == RouterScoreFunction::Softmax)
    {
        std::copy(logits, logits + size, scores.begin());
        softmax_inplace(scores.data(), 1, size);
        return;
    }

    for (uint32_t index = 0; index < size; ++index)
        scores[index] = score_router_logit(logits[index], score_function);
}

static void insert_route(std::vector<RouteCandidate>& selected, const RouteCandidate& candidate, uint32_t top_k)
{
    if (selected.size() == top_k && route_precedes(selected.back(), candidate))
        return;
    const auto insertion = std::lower_bound(selected.begin(), selected.end(), candidate, route_precedes);
    if (selected.size() == top_k && insertion == selected.end())
        return;
    selected.insert(insertion, candidate);
    if (selected.size() > top_k)
        selected.pop_back();
}

static void select_topk_routes(const float* scores, Span<const float> selection_bias, uint32_t expert_count, uint32_t top_k, std::vector<RouteCandidate>& selected)
{
    selected.clear();
    for (uint32_t expert_id = 0; expert_id < expert_count; ++expert_id)
    {
        insert_route(selected,
                     {expert_id, scores[expert_id] + (selection_bias.empty() ? 0.0f : selection_bias[expert_id])},
                     top_k);
    }
}

static void select_group_topk_routes(const float* scores, Span<const float> selection_bias,
                                     const ExpertDispatchOptions& options,
                                     std::vector<std::pair<float, uint32_t>>& group_scores,
                                     std::vector<RouteCandidate>& selected)
{
    const uint32_t group_count = options.group_count;
    const uint32_t group_size = options.expert_count / group_count;
    group_scores.resize(group_count);
    for (uint32_t group = 0; group < group_count; ++group)
    {
        float first = -std::numeric_limits<float>::infinity();
        float second = first;
        for (uint32_t offset = 0; offset < group_size; ++offset)
        {
            const uint32_t expert_id = group * group_size + offset;
            const float score = scores[expert_id] + (selection_bias.empty() ? 0.0f : selection_bias[expert_id]);
            if (score > first)
            {
                second = first;
                first = score;
            }
            else if (score > second)
                second = score;
        }
        group_scores[group] = {first + second, group};
    }
    const auto group_precedes = [](const std::pair<float, uint32_t>& left, const std::pair<float, uint32_t>& right) {
        return left.first > right.first || (left.first == right.first && left.second < right.second);
    };
    const auto end = group_scores.begin() + options.top_k_groups;
    std::partial_sort(group_scores.begin(), end, group_scores.end(), group_precedes);
    selected.clear();
    for (auto group = group_scores.begin(); group != end; ++group)
    {
        for (uint32_t offset = 0; offset < group_size; ++offset)
        {
            const uint32_t expert_id = group->second * group_size + offset;
            insert_route(selected,
                         {expert_id, scores[expert_id] + (selection_bias.empty() ? 0.0f : selection_bias[expert_id])},
                         options.top_k);
        }
    }
}

void ExpertDispatchPlan::publish(uint32_t expert_count, size_t assignments)
{
    size_t batch_count = 0;
    for (uint32_t expert_id = 0; expert_id < expert_count; ++expert_id)
        batch_count += !route_scratch[expert_id].empty();
    if (batches.size() < batch_count)
        batches.resize(batch_count);
    size_t batch_index = 0;
    for (uint32_t expert_id = 0; expert_id < expert_count; ++expert_id)
    {
        std::vector<ExpertRoute>& routes = route_scratch[expert_id];
        if (routes.empty())
            continue;
        ExpertBatch& batch = batches[batch_index++];
        batch.expert_id = expert_id;
        batch.routes.swap(routes);
    }
    // Keep useful buffers from output slots that disappear after compaction.
    for (size_t index = batch_count; index < batches.size(); ++index)
    {
        ExpertBatch& batch = batches[index];
        if (batch.expert_id < route_scratch.size()
            && batch.routes.capacity() > route_scratch[batch.expert_id].capacity())
            batch.routes.swap(route_scratch[batch.expert_id]);
    }
    batches.resize(batch_count);
    assignment_count = assignments;
}

static Result<void> dispatch_experts_general(Span<const float> router_logits,
                                             uint32_t token_count,
                                             const ExpertDispatchOptions& options,
                                             ExpertDispatchPlan& result)
{
    if (token_count == 0)
        return Error{ErrorCode::InvalidArgument, "expert dispatch requires at least one token"};
    if (options.expert_count == 0 || options.top_k == 0 || options.top_k > options.expert_count)
    {
        return Error{ErrorCode::InvalidArgument, "expert dispatch requires 0 < top_k <= expert_count"};
    }
    if (router_logits.size() / options.expert_count != token_count || router_logits.size() % options.expert_count != 0)
    {
        return Error{ErrorCode::InvalidArgument, "router logits shape does not match token and expert counts"};
    }
    if (!options.selection_bias.empty() && options.selection_bias.size() != options.expert_count)
        return Error{ErrorCode::InvalidArgument, "router selection bias must match expert_count"};
    if (!options.expert_scale.empty() && options.expert_scale.size() != options.expert_count)
        return Error{ErrorCode::InvalidArgument, "router Expert scale must match expert_count"};
    if (options.group_count != 0
        && (options.top_k_groups == 0 || options.top_k_groups > options.group_count
            || options.expert_count % options.group_count != 0
            || options.expert_count / options.group_count < 2
            || options.top_k > options.expert_count / options.group_count * options.top_k_groups))
        return Error{ErrorCode::InvalidArgument, "invalid group-limited routing dimensions"};
    if (!options.explicit_expert_ids.empty() && options.explicit_expert_ids.size() != static_cast<size_t>(token_count) * options.top_k)
        return Error{ErrorCode::InvalidArgument, "explicit expert ids must match token_count * top_k"};
    if (!options.vision_selection_bias.empty() && options.vision_selection_bias.size() != options.expert_count)
        return Error{ErrorCode::InvalidArgument, "vision selection bias size must match expert count"};
    if (!options.token_is_vision.empty() && options.token_is_vision.size() != token_count)
        return Error{ErrorCode::InvalidArgument, "vision token mask size must match token count"};
    if (!std::isfinite(options.routed_scaling_factor) || options.routed_scaling_factor <= 0.0f)
        return Error{ErrorCode::InvalidArgument, "routed scaling factor must be finite and positive"};
    if (options.normalization != RouterNormalization::None && options.normalization != RouterNormalization::SelectedExperts)
        return Error{ErrorCode::InvalidArgument, "router normalization must be None or SelectedExperts"};
    if (options.score_function == RouterScoreFunction::SparseMixer
        && (options.top_k != 2 || !std::isfinite(options.jitter) || options.jitter < 0.0f))
        return Error{ErrorCode::InvalidModel, "sparse mixer requires top_k 2 and a finite non-negative jitter"};
    for (float logit : router_logits)
    {
        if (!std::isfinite(logit))
            return Error{ErrorCode::InvalidArgument, "router logits must be finite"};
    }

    const bool renormalize = options.normalization == RouterNormalization::SelectedExperts;
    const bool softmax_topk = options.score_function == RouterScoreFunction::Softmax
                              && renormalize
                              && options.group_count == 0
                              && options.selection_bias.empty()
                              && options.explicit_expert_ids.empty()
                              && options.token_is_vision.empty();
    const bool explicit_scores = !options.explicit_expert_ids.empty()
                                 && options.score_function != RouterScoreFunction::Softmax
                                 && options.token_is_vision.empty();
    std::vector<float>& scores = result.scores;
    if (!softmax_topk && !explicit_scores)
        scores.reserve(options.expert_count);
    std::vector<RouteCandidate>& selected = result.selected;
    selected.reserve(static_cast<size_t>(options.top_k) + 1);
    std::vector<std::pair<float, uint32_t>> group_scores;

    // Stage by Expert id so a late routing error leaves the published plan intact.
    if (result.route_scratch.size() < options.expert_count)
        result.route_scratch.resize(options.expert_count);
    for (uint32_t expert_id = 0; expert_id < options.expert_count; ++expert_id)
        result.route_scratch[expert_id].clear();

    for (uint32_t token_index = 0; token_index < token_count; ++token_index)
    {
        const float* logits = router_logits.data() + static_cast<size_t>(token_index) * options.expert_count;
        if (options.score_function == RouterScoreFunction::SparseMixer)
        {
            uint32_t id0 = 0;
            uint32_t id1 = 0;
            float max0 = -std::numeric_limits<float>::infinity();
            float max1 = -std::numeric_limits<float>::infinity();
            for (uint32_t i = 0; i < options.expert_count; ++i)
            {
                const float v = logits[i];
                if (!std::isfinite(v))
                    return Error{ErrorCode::InvalidArgument, "router logits must be finite"};
                if (v > max0)
                {
                    max1 = max0;
                    id1 = id0;
                    max0 = v;
                    id0 = i;
                }
                else if (v > max1)
                {
                    max1 = v;
                    id1 = i;
                }
            }
            const float scale0 = options.expert_scale.empty() ? 1.0f : options.expert_scale[id0];
            const float scale1 = options.expert_scale.empty() ? 1.0f : options.expert_scale[id1];
            const float w0 = mixer_weight(logits, options.expert_count, id0, options.expert_count, options.jitter)
                             * options.routed_scaling_factor * scale0;
            const float w1 = mixer_weight(logits, options.expert_count, id1, id0, options.jitter)
                             * options.routed_scaling_factor * scale1;
            result.route_scratch[id0].push_back({token_index, 0, w0});
            result.route_scratch[id1].push_back({token_index, 1, w1});
            continue;
        }
        float selected_sum = 0.0f;
        if (softmax_topk)
        {
            select_topk_routes(logits, options.selection_bias, options.expert_count, options.top_k, selected);
            const float selected_maximum = selected.front().score;
            for (RouteCandidate& candidate : selected)
            {
                candidate.score = float_approximate_exp(candidate.score - selected_maximum);
                selected_sum += candidate.score;
            }
        }
        else
        {
            const bool is_vision = !options.token_is_vision.empty() && options.token_is_vision[token_index] != 0;
            const Span<const float> active_bias = (is_vision && !options.vision_selection_bias.empty())
                                                      ? options.vision_selection_bias
                                                      : options.selection_bias;
            const bool use_explicit = !options.explicit_expert_ids.empty() && !is_vision;
            const bool token_explicit_scores = use_explicit && options.score_function != RouterScoreFunction::Softmax;
            if (!token_explicit_scores)
                router_scores(logits, options.expert_count, options.score_function, scores);
            if (!use_explicit)
            {
                if (options.group_count != 0)
                    select_group_topk_routes(scores.data(), active_bias, options, group_scores, selected);
                else
                    select_topk_routes(scores.data(), active_bias, options.expert_count, options.top_k, selected);
            }
            else
            {
                selected.clear();
                for (uint32_t route_index = 0; route_index < options.top_k; ++route_index)
                {
                    const uint32_t expert_id = options.explicit_expert_ids[static_cast<size_t>(token_index) * options.top_k + route_index];
                    if (expert_id >= options.expert_count)
                        return Error{ErrorCode::InvalidArgument, "explicit expert id is out of range"};
                    const float score = token_explicit_scores ? score_router_logit(logits[expert_id], options.score_function)
                                                              : scores[expert_id];
                    selected.push_back({expert_id, score});
                }
            }
            for (const RouteCandidate& candidate : selected)
                selected_sum += token_explicit_scores ? candidate.score : scores[candidate.expert_id];
        }

        if (renormalize && selected_sum <= 0.0f)
            return Error{ErrorCode::InvalidModel, "selected router weights have a non-positive sum"};
        const bool use_candidate_score = softmax_topk
                                         || (!options.explicit_expert_ids.empty()
                                             && options.score_function != RouterScoreFunction::Softmax
                                             && !(!options.token_is_vision.empty() && options.token_is_vision[token_index] != 0));
        for (uint32_t rank = 0; rank < selected.size(); ++rank)
        {
            const RouteCandidate& candidate = selected[rank];
            const float score = use_candidate_score ? candidate.score : scores[candidate.expert_id];
            float weight = (renormalize ? score / selected_sum : score) * options.routed_scaling_factor;
            if (!options.expert_scale.empty())
                weight *= options.expert_scale[candidate.expert_id];
            result.route_scratch[candidate.expert_id].push_back({token_index, rank, weight});
        }
    }

    result.publish(options.expert_count, static_cast<size_t>(token_count) * options.top_k);
    return {};
}

Result<void> forward_router(Span<const float> router_logits,
                            uint32_t token_count,
                            const ExpertDispatchOptions& options,
                            ExpertDispatchPlan& result)
{
    if (options.score_function == RouterScoreFunction::SparseMixer)
        return dispatch_experts_general(router_logits, token_count, options, result);
    static const uint32_t stack_top_k = 16;
    if (token_count != 1
        || options.top_k > stack_top_k
        || options.group_count != 0
        || !options.token_is_vision.empty())
    {
        return dispatch_experts_general(router_logits, token_count, options, result);
    }
    if (options.expert_count == 0 || options.top_k == 0 || options.top_k > options.expert_count)
    {
        return Error{ErrorCode::InvalidArgument, "expert dispatch requires 0 < top_k <= expert_count"};
    }
    if (router_logits.size() != options.expert_count)
    {
        return Error{ErrorCode::InvalidArgument, "router logits shape does not match token and expert counts"};
    }
    if (!options.selection_bias.empty() && options.selection_bias.size() != options.expert_count)
        return Error{ErrorCode::InvalidArgument, "router selection bias must match expert_count"};
    if (!options.expert_scale.empty() && options.expert_scale.size() != options.expert_count)
        return Error{ErrorCode::InvalidArgument, "router Expert scale must match expert_count"};
    if (!options.explicit_expert_ids.empty() && options.explicit_expert_ids.size() != options.top_k)
        return Error{ErrorCode::InvalidArgument, "explicit expert ids must match token_count * top_k"};
    if (!std::isfinite(options.routed_scaling_factor) || options.routed_scaling_factor <= 0.0f)
        return Error{ErrorCode::InvalidArgument, "routed scaling factor must be finite and positive"};
    if (options.normalization != RouterNormalization::None && options.normalization != RouterNormalization::SelectedExperts)
        return Error{ErrorCode::InvalidArgument, "router normalization must be None or SelectedExperts"};

    const bool renormalize = options.normalization == RouterNormalization::SelectedExperts;
    const bool softmax_topk = options.score_function == RouterScoreFunction::Softmax
                              && renormalize
                              && options.selection_bias.empty()
                              && options.explicit_expert_ids.empty();
    std::array<RouteCandidate, stack_top_k> selected{};
    uint32_t selected_count = 0;
    float maximum = -std::numeric_limits<float>::infinity();
    if (!softmax_topk)
    {
        for (float logit : router_logits)
        {
            if (!std::isfinite(logit))
            {
                return Error{ErrorCode::InvalidArgument, "router logits must be finite"};
            }
            maximum = std::max(maximum, logit);
        }
    }

    float softmax_denominator = 1.0f;
    if (options.score_function == RouterScoreFunction::Softmax && !softmax_topk)
    {
        softmax_denominator = 0.0f;
        for (float logit : router_logits)
            softmax_denominator += float_approximate_exp(logit - maximum);
    }
    const auto score_for_expert = [&](uint32_t expert_id) {
        const float logit = router_logits[expert_id];
        return options.score_function == RouterScoreFunction::Softmax
                   ? float_approximate_exp(logit - maximum) / softmax_denominator
                   : score_router_logit(logit, options.score_function);
    };

    if (!options.explicit_expert_ids.empty())
    {
        for (uint32_t route_index = 0; route_index < options.top_k; ++route_index)
        {
            const uint32_t expert_id = options.explicit_expert_ids[route_index];
            if (expert_id >= options.expert_count)
                return Error{ErrorCode::InvalidArgument, "explicit expert id is out of range"};
            for (uint32_t previous = 0; previous < route_index; ++previous)
            {
                if (options.explicit_expert_ids[previous] == expert_id)
                {
                    return dispatch_experts_general(router_logits, token_count, options, result);
                }
            }
            selected[selected_count++] = {
                expert_id,
                score_for_expert(expert_id),
            };
        }
    }
    else
    {
        for (uint32_t expert_id = 0; expert_id < options.expert_count; ++expert_id)
        {
            const float logit = router_logits[expert_id];
            if (softmax_topk && !std::isfinite(logit))
                return Error{ErrorCode::InvalidArgument, "router logits must be finite"};
            const float score = softmax_topk ? logit : score_for_expert(expert_id);
            const RouteCandidate candidate{
                expert_id,
                score + (options.selection_bias.empty() ? 0.0f : options.selection_bias[expert_id]),
            };
            if (selected_count == options.top_k && route_precedes(selected[selected_count - 1], candidate))
                continue;
            uint32_t insertion = 0;
            while (insertion < selected_count && route_precedes(selected[insertion], candidate))
            {
                ++insertion;
            }
            if (insertion >= options.top_k)
                continue;
            const uint32_t last = std::min(selected_count, options.top_k - 1);
            for (uint32_t index = last; index > insertion; --index)
            {
                selected[index] = selected[index - 1];
            }
            selected[insertion] = candidate;
            selected_count = std::min(options.top_k, selected_count + 1);
        }
    }

    if (softmax_topk)
    {
        const float selected_maximum = selected[0].score;
        for (uint32_t index = 0; index < selected_count; ++index)
            selected[index].score = float_approximate_exp(selected[index].score - selected_maximum);
    }
    else if (options.explicit_expert_ids.empty() && !options.selection_bias.empty())
    {
        for (uint32_t index = 0; index < selected_count; ++index)
            selected[index].score = score_for_expert(selected[index].expert_id);
    }

    float denominator = 0.0f;
    if (renormalize)
    {
        for (uint32_t index = 0; index < selected_count; ++index)
            denominator += selected[index].score;
        if (denominator <= 0.0f)
            return Error{ErrorCode::InvalidModel, "selected router weights have a non-positive sum"};
    }
    for (uint32_t index = 0; index < selected_count; ++index)
        selected[index].rank = index;
    for (uint32_t index = 1; index < selected_count; ++index)
    {
        const RouteCandidate candidate = selected[index];
        uint32_t insertion = index;
        while (insertion > 0 && candidate.expert_id < selected[insertion - 1].expert_id)
        {
            selected[insertion] = selected[insertion - 1];
            --insertion;
        }
        selected[insertion] = candidate;
    }

    result.assignment_count = selected_count;
    for (size_t index = selected_count; index < result.batches.size(); ++index)
    {
        ExpertBatch& batch = result.batches[index];
        if (batch.expert_id < result.route_scratch.size()
            && batch.routes.capacity() > result.route_scratch[batch.expert_id].capacity())
            batch.routes.swap(result.route_scratch[batch.expert_id]);
    }
    result.batches.resize(selected_count);
    for (uint32_t index = 0; index < selected_count; ++index)
    {
        ExpertBatch& batch = result.batches[index];
        batch.expert_id = selected[index].expert_id;
        if (batch.routes.capacity() == 0 && batch.expert_id < result.route_scratch.size())
            batch.routes.swap(result.route_scratch[batch.expert_id]);
        batch.routes.resize(1);
        float weight = (renormalize ? selected[index].score / denominator : selected[index].score)
                       * options.routed_scaling_factor;
        if (!options.expert_scale.empty())
            weight *= options.expert_scale[selected[index].expert_id];
        batch.routes.front() = {
            0,
            selected[index].rank,
            weight,
        };
    }
    return {};
}

} // namespace moe
} // namespace ncnn
