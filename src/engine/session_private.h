#ifndef NCNN_MOE_SESSION_PRIVATE_H
#define NCNN_MOE_SESSION_PRIVATE_H

#include "graph/compiledmodel.h"
#include "ncnn/moe/compat.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/sampler.h"
#include "ncnn/moe/session.h"
#include "ncnn/moe/statistics.h"
#include "sessionstate.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

inline void copy_session_error(char* dst, size_t capacity, const char* src)
{
    if (!dst || capacity == 0)
        return;
    if (!src)
    {
        dst[0] = '\0';
        return;
    }
    size_t len = std::strlen(src);
    if (len >= capacity)
        len = capacity - 1;
    std::memcpy(dst, src, len);
    dst[len] = '\0';
}

inline int error_to_status_code(ErrorCode code)
{
    switch (code)
    {
    case ErrorCode::InvalidArgument:
        return NCNN_MOE_ERR_INVALID_ARG;
    case ErrorCode::IoError:
        return NCNN_MOE_ERR_IO;
    case ErrorCode::InvalidModel:
        return NCNN_MOE_ERR_INVALID_MODEL;
    case ErrorCode::UnsupportedModel:
        return NCNN_MOE_ERR_UNSUPPORTED;
    case ErrorCode::InternalError:
    default:
        return NCNN_MOE_ERR_INTERNAL;
    }
}

// Execution state and scratch owned by Session.
class SessionPrivate
{
public:
    SessionPrivate();
    ~SessionPrivate();

    void init(std::shared_ptr<const CompiledModel> _compiled, const SessionOptions& opt);
    void clear();

    bool try_acquire_busy();
    int acquire(char* error = 0);
    void release_busy();

    void set_error(const char* message);

    Span<const float> logits();
    int extract_logits(float* out, size_t capacity);

    static uint32_t context_limit(const MoeModelDescriptor& descriptor) noexcept;

    Result<void> prefill_unlocked(const int32_t* input_ids,
                                  size_t count,
                                  const MultimodalPrefill* multimodal = 0,
                                  int compute_logits = 1);

    Result<void> decode_unlocked(int32_t input_id, int compute_logits = 1);

    Result<SampledToken> sample_unlocked(const float* logits, size_t vocab_size, const SamplingOptions& opt);

    Result<void> generate_unlocked(const int32_t* input_ids,
                                   size_t count,
                                   const GenerationOptions& opt,
                                   GenerationResult* out_result,
                                   TokenStreamFunc on_token,
                                   void* on_token_userdata,
                                   TokenTextDecodeFunc decode_text,
                                   void* decode_text_userdata,
                                   const MultimodalPrefill* multimodal = 0);

    Result<void> generate_speculative(const GenerationOptions& opt,
                                      GenerationResult* out_result,
                                      TokenStreamFunc on_token,
                                      void* on_token_userdata,
                                      TokenTextDecodeFunc decode_text,
                                      void* decode_text_userdata);

    Result<bool> emit_token(StreamToken& token,
                            TokenStreamFunc on_token,
                            void* on_token_userdata,
                            TokenTextDecodeFunc decode_text,
                            void* decode_text_userdata);

    int reset_unlocked();

    void begin_generation(uint64_t input_tokens);
    void finish_generation() noexcept;

    SessionStatistics snapshot_stats(SessionMetrics* metrics = 0) const;
    void commit_execution(uint64_t prefill_tokens, uint64_t decode_tokens);

    std::shared_ptr<const CompiledModel> compiled;
    uint64_t token_count;
    AtomicUint64 atomic_token_count;
    AtomicInt32 busy;
    // Only the active execution writes stats. Readers snapshot published under the lock.
    SessionStatistics stats;
    mutable Mutex stats_mutex;
    SessionStatistics published;
    SessionState* state;
    Sampler sampler;
    uint32_t prefill_chunk_size;
    bool use_speculative_context;
    bool mrope_active;
    int64_t mrope_next_position;
    RuntimeMetricCounters metrics_base;
    bool metrics_valid;
    AtomicInt32 generation_active;
    AtomicUint64 generation_input_tokens;
    AtomicUint64 generation_output_tokens;
    AtomicUint64 generation_start_us;
    AtomicUint64 generation_first_token_us;
    AtomicUint64 generation_elapsed_us;
    std::vector<SampledToken> speculative_target_candidates;
    std::vector<SampledToken> speculative_draft_candidates;
    char error_message[NCNN_MOE_SESSION_ERROR_CAPACITY];
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_SESSION_PRIVATE_H
