#ifndef NCNN_MOE_SESSION_H
#define NCNN_MOE_SESSION_H

#include "ncnn/moe/model.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/sampler.h"
#include "ncnn/moe/statistics.h"

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#define NCNN_MOE_SESSION_ERROR_CAPACITY 160

namespace ncnn {
namespace moe {

class BatchSchedulerPrivate;
class Session;
class SessionPrivate;

struct StreamToken
{
    StreamToken()
        : index(0), token_id(-1), probability(0.0f), is_stop_token(false)
    {
    }

    uint32_t index;
    int32_t token_id;
    float probability;
    std::string text;
    bool is_stop_token;
};

// token-ID generation controls
struct GenerationOptions
{
    GenerationOptions()
        : max_new_tokens(1),
          use_speculative(true),
          speculative_confidence_threshold(0.5f),
          speculative_max_draft_tokens(0)
    {
    }

    uint32_t max_new_tokens;
    SamplingOptions sampling;
    std::vector<int32_t> stop_tokens;
    bool use_speculative;
    float speculative_confidence_threshold;
    uint32_t speculative_max_draft_tokens;
};

struct GenerationResult
{
    GenerationResult()
        : stopped_by_stop_token(false), stopped_by_callback(false)
    {
    }

    std::vector<StreamToken> tokens;
    bool stopped_by_stop_token;
    bool stopped_by_callback;
};

typedef int (*TokenStreamFunc)(const StreamToken* token, void* userdata);
typedef int (*TokenTextDecodeFunc)(int32_t token_id, std::string* out_text, void* userdata);

struct SessionOptions
{
    SessionOptions()
        : sampling_seed(0), prefill_chunk_size(2048), use_speculative_context(true)
    {
    }

    uint64_t sampling_seed;
    // Zero selects automatic GPU chunking or a single CPU batch.
    uint32_t prefill_chunk_size;
    bool use_speculative_context;
};

// Replaces contiguous rows starting at row_begin in this prefill call.
// value_count counts floats. Each row must have hidden_size values.
struct MultimodalEmbeddingSpan
{
    MultimodalEmbeddingSpan()
        : row_begin(0), values(0), value_count(0), modality(0)
    {
    }

    uint32_t row_begin;
    const float* values;
    size_t value_count;
    uint32_t modality;
};

// The caller owns all arrays until run() returns. Later spans overwrite earlier
// rows. Optional M-RoPE positions are (time, height, width) per input token.
struct MultimodalPrefill
{
    MultimodalPrefill()
        : embedding_spans(0), embedding_span_count(0), mrope_positions(0), mrope_position_count(0)
    {
    }

    const MultimodalEmbeddingSpan* embedding_spans;
    size_t embedding_span_count;
    const int64_t* mrope_positions;
    size_t mrope_position_count;
};

// prompt prefill role bound to Session
class Prefill
{
public:
    Prefill();

    // bind target session
    void init(Session* session);

    // unbind session and clear status
    void clear();

    // run prefill over input_ids[0..count); compute final logits when compute_logits != 0
    // return 0 if success
    int run(const int32_t* input_ids,
            size_t count,
            int compute_logits,
            const MultimodalPrefill* multimodal = 0);

    // return read-only logits pointer, or 0 if unavailable
    const float* logits() const;

    // return float count in logits(), or 0 if unavailable
    size_t logits_size() const;

    // copy last computed logits into out[0..capacity)
    // return 0 if success
    int extract_logits(float* out, size_t capacity) const;

    uint32_t processed_tokens() const;

    const char* last_error() const;

private:
    Session* session;
    uint32_t last_processed_tokens;
    int last_has_logits;
    char error_message[NCNN_MOE_SESSION_ERROR_CAPACITY];
};

// single-token decode role bound to Session
class Decode
{
public:
    Decode();

    // bind target session
    void init(Session* session);

    // unbind session and clear status
    void clear();

    // advance session by one token; compute logits when compute_logits != 0
    // return 0 if success
    int step(int32_t input_id, int compute_logits = 1);

    // return read-only logits pointer, or 0 if unavailable
    const float* logits() const;

    // return float count in logits(), or 0 if unavailable
    size_t logits_size() const;

    // copy last computed logits into out[0..capacity)
    // return 0 if success
    int extract_logits(float* out, size_t capacity) const;

    uint64_t sequence_length() const;

    const char* last_error() const;

private:
    Session* session;
    int last_has_logits;
    char error_message[NCNN_MOE_SESSION_ERROR_CAPACITY];
};

// autoregressive / speculative generation loop bound to Session
class Generator
{
public:
    Generator();

    // bind target session
    void init(Session* session);

    // unbind session and clear status
    void clear();

    // run prefill and generation loop
    // return 0 if success
    int run(const int32_t* input_ids,
            size_t count,
            const GenerationOptions& opt,
            GenerationResult* out_result,
            TokenStreamFunc on_token = 0,
            void* on_token_userdata = 0,
            TokenTextDecodeFunc decode_text = 0,
            void* decode_text_userdata = 0,
            const MultimodalPrefill* multimodal = 0);

    const char* last_error() const;

private:
    Session* session;
    char error_message[NCNN_MOE_SESSION_ERROR_CAPACITY];
};

// per-conversation KV/recurrent state container and role factory
class Session
{
public:
    // empty init
    Session();
    // clear and destroy
    ~Session();

    bool empty() const;

    // release caches and unbind model
    void clear();

    // reset KV/recurrent caches while keeping scratch
    // return 0 if success
    int reset();

    // return committed token count without locking
    uint64_t sequence_length() const;

    SessionStatistics statistics() const;

    SessionMetrics metrics() const;

    const char* last_error() const;

    // construct bound execution roles
    Prefill create_prefill();
    Decode create_decode();
    Generator create_generator();

private:
    Session(const Session&);
    Session& operator=(const Session&);

    SessionPrivate* const d;

    friend class Runtime;
    friend class BatchSchedulerPrivate;
    friend struct MemorySnapshot;
    friend class Prefill;
    friend class Decode;
    friend class Generator;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_SESSION_H
