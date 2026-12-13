#ifndef NCNN_MOE_SESSION_PRIVATE_H
#define NCNN_MOE_SESSION_PRIVATE_H

#include "ncnn/moe/platform.h"
#include "ncnn/moe/sampler.h"
#include "ncnn/moe/session.h"
#include "ncnn/moe/statistics.h"
#include "graph/compiledmodel.h"
#include "sessionstate.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace ncnn {
namespace moe {

// Holds internal execution state, scratch buffers, and synchronization for Session.
class SessionPrivate
{
public:
    SessionPrivate();
    ~SessionPrivate();

    // Initializes session state for a compiled model and session options.
    void init(std::shared_ptr<const CompiledModel> _compiled, const SessionOptions& opt);

    // Releases session state and resets counters to the empty state.
    void clear();

    // Returns the context length limit configured for the model descriptor.
    static uint32_t context_limit(const MoeModelDescriptor& descriptor) noexcept;

    // Runs prefill while the caller holds mutex.
    Result<void> prefill_unlocked(std::span<const int32_t> input_ids,
                                  const MultimodalPrefill* multimodal = nullptr,
                                  int compute_logits = 1);

    // Runs one decode step while the caller holds mutex.
    Result<void> decode_unlocked(int32_t input_id, int compute_logits = 1);

    // Samples one token while the caller holds mutex.
    Result<SampledToken> sample_unlocked(std::span<const float> logits, const SamplingOptions& opt);

    // Runs prefill and generation loop while the caller holds lock.
    Result<GenerationResult> generate_unlocked(std::span<const int32_t> input_ids,
                                               const GenerationOptions& opt,
                                               const TokenStreamCallback& on_token,
                                               const TokenTextDecoder& decode_text,
                                               std::unique_lock<std::mutex>& lock,
                                               const MultimodalPrefill* multimodal = nullptr);

    // Runs speculative draft/verify generation while the caller holds lock.
    Result<GenerationResult> generate_speculative(const GenerationOptions& opt,
                                                  const TokenStreamCallback& on_token,
                                                  const TokenTextDecoder& decode_text,
                                                  std::unique_lock<std::mutex>& lock);

    // Emits one sampled token to the callback after temporarily releasing lock.
    Result<bool> emit_token(StreamToken& token,
                            const TokenStreamCallback& on_token,
                            const TokenTextDecoder& decode_text,
                            std::unique_lock<std::mutex>& lock);

    // Resets KV caches and execution state while the caller holds mutex.
    int reset_unlocked(char* err_buf, size_t err_cap);

    // Marks the start of a timed generation run.
    void begin_generation(uint64_t input_tokens);

    // Marks the end of a timed generation run.
    void finish_generation() noexcept;

    // Returns a snapshot of session counters combined with shared cache counters.
    SessionStatistics snapshot_stats() const;

    // Publishes staged scratch counters and updates the committed token position.
    void commit_execution(uint64_t prefill_tokens, uint64_t decode_tokens);

    std::shared_ptr<const CompiledModel> compiled;
    uint64_t token_count;
    AtomicUint64 atomic_token_count;
    SessionStatistics stats;
    SessionStatistics stats_scratch;
    SessionState* state;
    Sampler sampler;
    uint32_t prefill_chunk_size;
    bool use_speculative_context;
    bool mrope_active;
    int64_t mrope_next_position;
    RuntimeMetricCounters metrics_base;
    bool metrics_valid;
    bool generation_active;
    uint64_t generation_input_tokens;
    uint64_t generation_output_tokens;
    uint64_t generation_elapsed_microseconds;
    std::chrono::steady_clock::time_point generation_start_time;
    std::chrono::steady_clock::time_point generation_first_token_time;
    mutable std::mutex mutex;
    std::vector<SampledToken> speculative_target_candidates;
    std::vector<SampledToken> speculative_draft_candidates;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_SESSION_PRIVATE_H
