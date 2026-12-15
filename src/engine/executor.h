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
struct VulkanStatistics;
struct CompiledModel;
struct BatchWorkspace;
struct LayerState;
struct MoeBlockPlan;
struct ExpertDispatchOptions;
struct MoeCombineInput_vulkan;
class SessionState;

// Select LM Head outputs without skipping state updates for any input token.
enum class LogitsOutput
{
    None,
    Last,
    All
};

struct DecodeBatchEntry
{
    int32_t input_id = -1;
    SessionStatistics* statistics = nullptr;
    SessionState* state = nullptr;
    uint64_t position_offset = 0;
    // Distinct caller-owned outputs must remain valid during execution; null skips LM output.
    std::vector<float>* logits = nullptr;
};

struct SpeculativeProposal
{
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

// Collects committed routed-Expert outputs for the Vulkan combine stage.
// Returns false when a routed Expert published neither host nor device output.
NCNN_MOE_NODISCARD bool collect_combine_inputs(LayerState& layer_state, std::vector<MoeCombineInput_vulkan>& inputs);

// Replaces the token-table embeddings of a contiguous input row range. Values
// are row-major with hidden_size columns; the range is relative to input_ids.
struct EmbeddingOverride
{
    size_t row_begin = 0;
    uint32_t modality = 0;
    Span<const float> values;
};

// Execute the model into the session's reusable logits buffer.  Callers must
// consume state.logits before another execution on the same session.
// mrope_positions, when non-empty, holds three int64 positions (temporal,
// height, width) per input row for multimodal RoPE; it requires CPU attention.
NCNN_MOE_NODISCARD Result<void> forward_model(const CompiledModel& model,
                                              Span<const int32_t> input_ids,
                                              SessionStatistics& statistics,
                                              SessionState& state,
                                              uint64_t position_offset,
                                              LogitsOutput logits_output,
                                              Span<const EmbeddingOverride> embedding_overrides = {},
                                              Span<const int64_t> mrope_positions = {});

NCNN_MOE_NODISCARD Result<void> forward_decode_batch(const CompiledModel& model,
                                                     Span<const DecodeBatchEntry> entries,
                                                     BatchWorkspace& workspace);

NCNN_MOE_NODISCARD Result<void> update_speculative_context(const CompiledModel& model,
                                                           SessionStatistics& statistics,
                                                           SessionState& state);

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
