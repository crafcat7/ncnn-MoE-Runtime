#ifndef NCNN_MOE_SESSION_H
#define NCNN_MOE_SESSION_H

#include "ncnn/moe/model.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/sampler.h"
#include "ncnn/moe/statistics.h"
#include "ncnn/moe/compat.h"

#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

// Fixed buffer capacity for session role diagnostic messages.
#define NCNN_MOE_SESSION_ERROR_CAPACITY 160

namespace ncnn {
namespace moe {

class BatchSchedulerPrivate;
struct CompiledModel;
class Session;
class SessionPrivate;

struct PrefillResult
{
    std::vector<float> logits;
    uint32_t processed_tokens = 0;
};

struct DecodeResult
{
    std::vector<float> logits;
    uint64_t sequence_length = 0;
};

struct StreamToken
{
    uint32_t index = 0;
    int32_t token_id = -1;
    float probability = 0.0f;
    std::string text;
    bool is_stop_token = false;
};

// Controls token-ID generation; callers pass Model::stop_tokens() for text.
struct GenerationOptions
{
    uint32_t max_new_tokens = 1;
    SamplingOptions sampling;
    std::vector<int32_t> stop_tokens;
    bool use_speculative = true;
    float speculative_confidence_threshold = 0.5f;
    uint32_t speculative_max_draft_tokens = 0;
};

struct GenerationResult
{
    std::vector<StreamToken> tokens;
    bool stopped_by_stop_token = false;
    bool stopped_by_callback = false;
};

using TokenTextDecoder = std::function<std::string(int32_t token_id)>;
using TokenStreamCallback = std::function<bool(const StreamToken& token)>;

struct SessionOptions
{
    uint64_t sampling_seed = 0;
    // Prompt rows per prefill chunk; zero prefills the whole prompt in one batch.
    uint32_t prefill_chunk_size = 512;
    bool use_speculative_context = true;
};

// Contiguous range of prompt rows replaced by caller-supplied embeddings.
struct MultimodalEmbeddingSpan
{
    uint32_t row_begin = 0;
    Span<const float> values;
    uint32_t modality = 0;
};

// Multimodal prefill payload carrying embedding overrides and mRoPE positions.
struct MultimodalPrefill
{
    Span<const MultimodalEmbeddingSpan> embedding_spans;
    Span<const int64_t> mrope_positions;
};

// Runs prompt prefill on a bound Session and optionally computes final logits.
class Prefill
{
public:
    // Constructs an unbound prefill role.
    Prefill();

    // Binds this prefill role to a target session and clears status.
    void init(Session* session);

    // Unbinds the session and clears cached status and error state.
    void clear();

    // Executes prefill over input_ids[0..count). Computes final logits when compute_logits != 0.
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int run(const int32_t* input_ids,
            size_t count,
            int compute_logits,
            const MultimodalPrefill* multimodal = 0);

    // Returns a pointer to the session logits buffer, or 0 if unavailable.
    const float* logits() const;

    // Returns the number of floats available in logits(), or 0 if unavailable.
    size_t logits_size() const;

    // Copies the last computed logits into out[0..capacity).
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int extract_logits(float* out, size_t capacity) const;

    // Returns the token count processed by the latest successful run().
    uint32_t processed_tokens() const;

    // Returns the latest error message, or an empty string if none.
    const char* last_error() const;

private:
    Session* session;
    uint32_t last_processed_tokens;
    int last_has_logits;
    char error_message[NCNN_MOE_SESSION_ERROR_CAPACITY];
};

// Runs single-token autoregressive decode on a bound Session.
class Decode
{
public:
    // Constructs an unbound decode role.
    Decode();

    // Binds this decode role to a target session and clears status.
    void init(Session* session);

    // Unbinds the session and clears cached status and error state.
    void clear();

    // Advances the session by one token. Computes logits when compute_logits != 0.
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int step(int32_t input_id, int compute_logits = 1);

    // Returns a pointer to the session logits buffer, or 0 if unavailable.
    const float* logits() const;

    // Returns the number of floats available in logits(), or 0 if unavailable.
    size_t logits_size() const;

    // Copies the last computed logits into out[0..capacity).
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int extract_logits(float* out, size_t capacity) const;

    // Returns the current sequence length of the bound session.
    uint64_t sequence_length() const;

    // Returns the latest error message, or an empty string if none.
    const char* last_error() const;

private:
    Session* session;
    int last_has_logits;
    char error_message[NCNN_MOE_SESSION_ERROR_CAPACITY];
};

// Holds per-conversation KV/recurrent state and creates Prefill/Decode roles.
class Session
{
public:
    // Constructs an empty unbound session.
    Session();

    // Releases session state and destroys internal storage.
    ~Session();

    // Returns true if the session is unbound or cleared.
    bool empty() const;

    // Releases KV/recurrent caches and unbinds the model.
    void clear();

    // Resets KV/recurrent caches and execution state while keeping reusable scratch.
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int reset_state();

    // Samples one token from logits[0..vocab_size) into out.
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int sample_token(const float* logits, size_t vocab_size, const SamplingOptions& opt, SampledToken* out);

    // Creates a Prefill role bound to this session.
    Prefill create_prefill();

    // Creates a Decode role bound to this session.
    Decode create_decode();

    // Returns a read-only pointer to the reusable logits buffer, or 0 if empty.
    const float* logits() const;

    // Returns the number of floats currently stored in logits().
    size_t logits_size() const;

    // Runs prefill and returns the final token logits.
    NCNN_MOE_NODISCARD Result<PrefillResult> prefill(Span<const int32_t> input_ids,
                                                     const MultimodalPrefill* multimodal = nullptr);

    // Runs one decode step and returns the token logits.
    NCNN_MOE_NODISCARD Result<DecodeResult> decode(int32_t input_id);

    // Samples one token from logits using the session sampler.
    NCNN_MOE_NODISCARD Result<SampledToken> sample(Span<const float> logits, const SamplingOptions& opt = {});

    // Runs prefill followed by autoregressive or speculative generation.
    NCNN_MOE_NODISCARD Result<GenerationResult> generate(Span<const int32_t> input_ids,
                                                         const GenerationOptions& opt = {},
                                                         TokenStreamCallback on_token = {},
                                                         TokenTextDecoder decode_text = {},
                                                         const MultimodalPrefill* multimodal = nullptr);

    // Resets KV/recurrent caches and execution state while keeping reusable scratch.
    NCNN_MOE_NODISCARD Result<void> reset();

    // Returns the committed token count without acquiring the session mutex.
    NCNN_MOE_NODISCARD uint64_t sequence_length() const noexcept;

    // Returns a snapshot of session and cache statistics.
    NCNN_MOE_NODISCARD SessionStatistics statistics() const;

    // Returns timing and counter metrics for the latest generation.
    NCNN_MOE_NODISCARD SessionMetrics metrics() const;

private:
    explicit Session(std::shared_ptr<const CompiledModel> _compiled, const SessionOptions& opt);
    Session(const Session&);
    Session& operator=(const Session&);

    void init_compiled(const std::shared_ptr<const CompiledModel>& _compiled, const SessionOptions& opt);

    SessionPrivate* const d;

    friend class Prefill;
    friend class Decode;
    friend class Runtime;
    friend class BatchSchedulerPrivate;
};

using SessionPtr = std::shared_ptr<Session>;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_SESSION_H
