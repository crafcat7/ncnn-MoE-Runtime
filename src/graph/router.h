#ifndef NCNN_MOE_ROUTER_H
#define NCNN_MOE_ROUTER_H

#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

struct ExpertRoute
{
    uint32_t token_index;
    uint32_t rank;
    float weight;
};

struct ExpertBatch
{
    uint32_t expert_id = 0;
    std::vector<ExpertRoute> routes;
};

struct RouteCandidate
{
    uint32_t expert_id;
    float score;
    uint32_t rank;
};

struct ExpertDispatchOptions
{
    uint32_t expert_count = 0;
    uint32_t top_k = 0;
    uint32_t group_count = 0;
    uint32_t top_k_groups = 0;
    RouterScoreFunction score_function = RouterScoreFunction::Softmax;
    RouterNormalization normalization = RouterNormalization::SelectedExperts;
    float routed_scaling_factor = 1.0f;
    float jitter = 0.0f;
    Span<const float> selection_bias;
    // Optional per-token override selection bias and mask for multimodal vision tokens.
    Span<const float> vision_selection_bias;
    Span<const uint8_t> token_is_vision;
    // Applied after top-k normalization, once per selected Expert.
    Span<const float> expert_scale;
    Span<const uint32_t> explicit_expert_ids;
};

struct ExpertDispatchPlan
{
    std::vector<ExpertBatch> batches;
    // Pending routes indexed by Expert id; retain storage across prefill calls.
    std::vector<std::vector<ExpertRoute>> route_scratch;
    std::vector<float> scores;
    std::vector<RouteCandidate> selected;
    std::vector<std::pair<float, uint32_t>> group_scores;
    size_t assignment_count = 0;

    // Publish complete batches in expert order and retain scratch capacity.
    void publish(uint32_t expert_count, size_t assignments);

    // Single-token decode only needs the selected experts and their final weights.
    static const uint32_t single_top_k = 16;
    void publish(Span<RouteCandidate> row);

private:
    void resize_batches(size_t count);
};

// Input rows are token-major. Published batches are ordered by Expert id and
// keep each expert's routes in input order. Reuses caller storage; routing
// errors leave the published batches unchanged.
NCNN_MOE_NODISCARD Result<void> forward_router(Span<const float> router_logits,
                                               uint32_t token_count,
                                               const ExpertDispatchOptions& options,
                                               ExpertDispatchPlan& result);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_ROUTER_H
