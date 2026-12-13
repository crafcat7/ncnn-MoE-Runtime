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

// Selects tokens from logit vectors using explicit scratch buffers and PRNG state.
class Sampler
{
public:
    // Constructs an unseeded sampler with empty scratch buffers.
    Sampler();

    // Seeds the deterministic PRNG state and resets error status.
    void init(uint64_t seed);

    // Releases internal scratch buffers and clears PRNG state.
    void clear();

    // Validates sampling parameters.
    // Returns NCNN_MOE_OK if valid, or NCNN_MOE_ERR_INVALID_ARG on error.
    static int validate_options(const SamplingOptions& opt);

    // Validates sampling parameters and returns a static diagnostic string on error.
    // Returns 0 when options are valid.
    static const char* validate_options_error(const SamplingOptions& opt);

    // Samples one token from logits[0..vocab_size).
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int sample(const float* logits, size_t vocab_size, const SamplingOptions& opt, SampledToken* out);

    // Builds a filtered probability distribution into out_candidates.
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int build_distribution(const float* logits,
                           size_t vocab_size,
                           const SamplingOptions& opt,
                           std::vector<SampledToken>& out_candidates,
                           float* normalizer_out);

    // Samples from the positive residual (target - draft) distribution.
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int sample_residual(const SampledToken* target,
                        size_t target_count,
                        const SampledToken* draft,
                        size_t draft_count,
                        size_t vocab_size,
                        SampledToken* out);

    // Looks up token_id in a candidate list. Returns 0.0f if absent.
    static float candidate_probability(const SampledToken* candidates, size_t count, int32_t token_id);

    // Generates a uniform float in [0.0f, 1.0f).
    float next_unit_float();

    // Returns the latest error message, or an empty string if none.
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
