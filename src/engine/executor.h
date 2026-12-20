#ifndef NCNN_MOE_EXECUTOR_H
#define NCNN_MOE_EXECUTOR_H

#include "kernels/activationbuffer.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/compat.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ncnn {
namespace moe {

struct SessionStatistics;
struct MultimodalEmbeddingSpan;
struct VulkanStatistics;
struct CompiledModel;
struct BatchWorkspace;
struct LayerState;
struct ExpertScratch;
struct ForwardWorkspace;
struct CompiledLayerPlan;
struct MoeBlockPlan;
struct ExpertDispatchOptions;
class SessionState;

// Select LM Head outputs without skipping state updates for any input token.
enum class LogitsOutput
{
    None,
    Last,
    All
};

// Embeddings use prompt offsets. Positions contain three coordinates per
// row of the current chunk. Both views are borrowed for one forward call.
struct PromptRows
{
    Span<const MultimodalEmbeddingSpan> embeddings;
    Span<const int64_t> positions;
    size_t offset = 0;
};

struct DecodeBatchEntry
{
    int32_t input_id;
    SessionStatistics* statistics;
    SessionState* state;
    uint64_t position_offset;
    // Distinct caller-owned outputs must remain valid during execution; null skips LM output.
    std::vector<float>* logits;
};

struct SpeculativeProposal
{
    // The anchor precedes the sampled draft tokens in verification order.
    std::vector<int32_t> token_ids;
    std::vector<ActivationBuffer> logits;
    std::vector<float> confidence_logits;
    size_t committed_context_rows = 0;
};

typedef Result<int32_t> (*SpeculativeSamplerFunc)(const float* logits, size_t vocab_size, void* userdata);

// Publish the Vulkan interval delta into the session counters.
void record_vulkan_delta(SessionStatistics& stats,
                         const VulkanStatistics& before,
                         const VulkanStatistics& after);

// Fills the router options shared by graph, prediction, and speculative dispatch.
void init_route_options(const CompiledModel& model, const MoeBlockPlan& moe, ExpertDispatchOptions& options);

// Publish either a complete device aggregate or the individual routed outputs.
NCNN_MOE_NODISCARD bool defer_gated_experts(SessionState& state, const MoeBlockPlan& moe, size_t rows, uint32_t columns);

NCNN_MOE_NODISCARD Result<void> router_fwd(const CompiledModel& model, const CompiledLayerPlan& layer,
                                           const ActivationBuffer& input, ForwardWorkspace& work);

NCNN_MOE_NODISCARD Result<void> combine_experts(const CompiledModel& model, const MoeBlockPlan& moe,
                                                LayerState& layer, ExpertScratch& scratch, size_t rows);

// Verification captures target rows but defers draft updates until acceptance.
// Execute the model into the session's reusable logits buffer.  Callers must
// consume state.logits before another execution on the same session.
// Only a chunk accepted by reserve_prefill may supply its host output slot.
NCNN_MOE_NODISCARD Result<void> forward_model(const CompiledModel& model,
                                              Span<const int32_t> input_ids,
                                              SessionStatistics& statistics,
                                              SessionState& state,
                                              uint64_t position_offset,
                                              LogitsOutput logits_output,
                                              bool verify = false,
                                              const PromptRows* prompt = nullptr,
                                              const uint64_t* host_slot = nullptr);

NCNN_MOE_NODISCARD Result<void> forward_decode_batch(const CompiledModel& model,
                                                     Span<const DecodeBatchEntry> entries,
                                                     BatchWorkspace& workspace);

void capture_draft(const CompiledModel& model, Span<const DecodeBatchEntry> entries,
                   const ActivationBuffer& src, uint32_t target);

NCNN_MOE_NODISCARD Result<void> update_speculative_context(const CompiledModel& model,
                                                           SessionStatistics& statistics,
                                                           SessionState& state,
                                                           Span<const int32_t> input_ids);

// Batch MTP verification commit: advances the target recurrent mixer by replaying
// the first `rows` retained verification-window rows.  The window transaction is
// still active; the caller publishes the logical counters afterwards.
NCNN_MOE_NODISCARD Result<void> replay_speculative_verify_rows(const CompiledModel& model,
                                                               SessionState& state,
                                                               size_t rows);

// Reuses logits storage; the proposal is consumed only after a successful result.
NCNN_MOE_NODISCARD Result<void> propose_speculative(const CompiledModel& model,
                                                    int32_t input_id,
                                                    SessionStatistics& statistics,
                                                    SessionState& state,
                                                    uint64_t position_offset,
                                                    SpeculativeProposal& proposal,
                                                    SpeculativeSamplerFunc sampler,
                                                    void* sampler_userdata);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_EXECUTOR_H
