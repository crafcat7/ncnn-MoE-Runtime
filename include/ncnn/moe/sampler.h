#ifndef NCNN_MOE_SAMPLER_H
#define NCNN_MOE_SAMPLER_H

#include "ncnn/moe/platform.h"

#include <stddef.h>
#include <stdint.h>
#include <vector>

// Fixed buffer capacity for sampler diagnostic messages.
#define NCNN_MOE_SAMPLER_ERROR_CAPACITY 128

namespace ncnn {
namespace moe {

// Controls token sampling over model logits.
struct SamplingOptions
{
    SamplingOptions()
        : temperature(1.0f),
          top_k(0),
          top_p(1.0f),
          min_p(0.0f)
    {
    }

    float temperature;
    uint32_t top_k;
    float top_p;
    float min_p;
};

// Represents one sampled token ID and its normalized probability.
struct SampledToken
{
    SampledToken()
        : token_id(-1),
          probability(0.0f)
    {
    }

    SampledToken(int32_t id, float prob)
        : token_id(id),
          probability(prob)
    {
    }

    int32_t token_id;
    float probability;
};

// token sampling over logits with reusable scratch and PRNG state
class Sampler
{
public:
    Sampler();

    // seed deterministic PRNG state and clear error
    void init(uint64_t seed);

    // release scratch buffers and clear PRNG state
    void clear();

    // validate sampling parameters; return 0 if valid
    static int validate_options(const SamplingOptions& opt);

    // validate sampling parameters; return static error string or 0 if valid
    static const char* validate_options_error(const SamplingOptions& opt);

    // sample one token from logits[0..vocab_size); return 0 if success
    int sample(const float* logits, size_t vocab_size, const SamplingOptions& opt, SampledToken* out);

    // build filtered probability distribution; return 0 if success
    int build_distribution(const float* logits,
                           size_t vocab_size,
                           const SamplingOptions& opt,
                           std::vector<SampledToken>& out_candidates,
                           float* normalizer_out);

    // sample from positive residual (target - draft) distribution; return 0 if success
    int sample_residual(const SampledToken* target,
                        size_t target_count,
                        const SampledToken* draft,
                        size_t draft_count,
                        size_t vocab_size,
                        SampledToken* out);

    // lookup token_id probability in candidate list, or 0.0f if absent
    static float candidate_probability(const SampledToken* candidates, size_t count, int32_t token_id);

    // return uniform float in [0.0f, 1.0f)
    float next_unit_float();

    // return last error string, or empty string if none
    const char* last_error() const;

private:
    uint64_t next_u64();
    void set_error(const char* message);

    uint64_t rng_state[4];
    std::vector<int32_t> token_ids;
    std::vector<SampledToken> candidates;
    std::vector<float> residual;
    char error_message[NCNN_MOE_SAMPLER_ERROR_CAPACITY];
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_SAMPLER_H
