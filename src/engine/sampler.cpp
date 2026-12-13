#include "ncnn/moe/sampler.h"

#include "kernels/vector.h"

#include <algorithm>
#include <limits>
#include <string.h>

#define NCNN_MOE_SAMPLER_MAX_EXP_CHUNK 16u

namespace ncnn {
namespace moe {

// Orders candidate token indices by descending finite logit, breaking ties by ID.
struct LogitOrder
{
    const float* logits;

    explicit LogitOrder(const float* values)
        : logits(values)
    {
    }

    bool operator()(int32_t left, int32_t right) const
    {
        const float lv = logits[left];
        const float rv = logits[right];
        const bool left_finite = (lv == lv) && (lv > -std::numeric_limits<float>::infinity()) && (lv < std::numeric_limits<float>::infinity());
        const bool right_finite = (rv == rv) && (rv > -std::numeric_limits<float>::infinity()) && (rv < std::numeric_limits<float>::infinity());
        if (left_finite != right_finite)
            return left_finite;
        if (!left_finite)
            return left < right;
        if (lv == rv)
            return left < right;
        return lv > rv;
    }
};

static NCNN_MOE_FORCEINLINE bool is_finite_f32(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static NCNN_MOE_FORCEINLINE uint64_t rotl64(uint64_t x, int k)
{
    return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64(uint64_t* state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void copy_error_string(char* dst, size_t capacity, const char* src)
{
    if (!dst || capacity == 0)
        return;
    if (!src)
    {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= capacity)
        len = capacity - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

Sampler::Sampler()
{
    init(0);
}

void Sampler::init(uint64_t seed)
{
    uint64_t state = seed;
    rng_state[0] = splitmix64(&state);
    rng_state[1] = splitmix64(&state);
    rng_state[2] = splitmix64(&state);
    rng_state[3] = splitmix64(&state);
    if ((rng_state[0] | rng_state[1] | rng_state[2] | rng_state[3]) == 0)
        rng_state[0] = 1ULL;
    error_message[0] = '\0';
}

void Sampler::clear()
{
    std::vector<int32_t>().swap(token_ids);
    std::vector<SampledToken>().swap(candidates);
    std::vector<float>().swap(residual);
    rng_state[0] = 0;
    rng_state[1] = 0;
    rng_state[2] = 0;
    rng_state[3] = 0;
    error_message[0] = '\0';
}

void Sampler::set_error(const char* message)
{
    copy_error_string(error_message, sizeof(error_message), message);
}

const char* Sampler::last_error() const
{
    return error_message;
}

uint64_t Sampler::next_u64()
{
    const uint64_t result = rotl64(rng_state[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng_state[1] << 17;

    rng_state[2] ^= rng_state[0];
    rng_state[3] ^= rng_state[1];
    rng_state[1] ^= rng_state[2];
    rng_state[0] ^= rng_state[3];

    rng_state[2] ^= t;
    rng_state[3] = rotl64(rng_state[3], 45);

    return result;
}

float Sampler::next_unit_float()
{
    return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
}

const char* Sampler::validate_options_error(const SamplingOptions& opt)
{
    if (!is_finite_f32(opt.temperature) || opt.temperature < 0.0f)
        return "temperature must be finite and non-negative";
    if (!is_finite_f32(opt.top_p) || opt.top_p <= 0.0f || opt.top_p > 1.0f)
        return "top_p must be in the range (0, 1]";
    if (!is_finite_f32(opt.min_p) || opt.min_p < 0.0f || opt.min_p > 1.0f)
        return "min_p must be in the range [0, 1]";
    return 0;
}

int Sampler::validate_options(const SamplingOptions& opt)
{
    return validate_options_error(opt) == 0 ? NCNN_MOE_OK : NCNN_MOE_ERR_INVALID_ARG;
}

int Sampler::build_distribution(const float* logits,
                                size_t vocab_size,
                                const SamplingOptions& opt,
                                std::vector<SampledToken>& out_candidates,
                                float* normalizer_out)
{
    out_candidates.clear();
    if (!logits || vocab_size == 0)
    {
        set_error("cannot sample empty logits");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    const char* opt_error = validate_options_error(opt);
    if (opt_error != 0)
    {
        set_error(opt_error);
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (opt.temperature == 0.0f || !normalizer_out)
    {
        set_error("distribution requires positive temperature and valid output normalizer");
        return NCNN_MOE_ERR_INVALID_ARG;
    }

    const LogitOrder logit_order(logits);
    const bool has_top_k = opt.top_k > 0 && opt.top_k < vocab_size;
    const bool needs_order = opt.top_p < 1.0f;
    size_t keep = vocab_size;
    if (has_top_k)
        keep = opt.top_k;
    else if (needs_order)
        keep = std::min(vocab_size, static_cast<size_t>(64));
    const bool indexed = needs_order || keep < vocab_size;

    float maximum_logit = -std::numeric_limits<float>::infinity();
    if (!indexed)
    {
        for (size_t i = 0; i < vocab_size; ++i)
        {
            if (is_finite_f32(logits[i]))
                maximum_logit = std::max(maximum_logit, logits[i]);
        }
    }

    float normalizer = 0.0f;
    for (;;)
    {
        if (indexed)
        {
            token_ids.resize(keep);
            for (size_t i = 0; i < keep; ++i)
                token_ids[i] = static_cast<int32_t>(i);
            if (keep < vocab_size)
            {
                std::make_heap(token_ids.begin(), token_ids.end(), logit_order);
                for (size_t token_id = keep; token_id < vocab_size; ++token_id)
                {
                    const int32_t candidate = static_cast<int32_t>(token_id);
                    if (logit_order(candidate, token_ids.front()))
                    {
                        std::pop_heap(token_ids.begin(), token_ids.end(), logit_order);
                        token_ids.back() = candidate;
                        std::push_heap(token_ids.begin(), token_ids.end(), logit_order);
                    }
                }
            }
            if (needs_order)
                std::sort(token_ids.begin(), token_ids.end(), logit_order);

            maximum_logit = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < token_ids.size(); ++i)
            {
                const float logit = logits[token_ids[i]];
                if (is_finite_f32(logit))
                    maximum_logit = std::max(maximum_logit, logit);
            }
        }
        if (!is_finite_f32(maximum_logit))
        {
            set_error("sampling requires at least one finite logit");
            return NCNN_MOE_ERR_INVALID_ARG;
        }

        const size_t token_count = indexed ? keep : vocab_size;
        const float maximum = maximum_logit / opt.temperature;
        residual.resize(token_count);
        for (size_t token_index = 0; token_index < token_count; ++token_index)
        {
            const int32_t token_id = indexed ? token_ids[token_index] : static_cast<int32_t>(token_index);
            const float logit = logits[token_id];
            residual[token_index] = is_finite_f32(logit)
                                        ? logit / opt.temperature - maximum
                                        : 0.0f;
        }
        const size_t max_exp_count = static_cast<size_t>(std::numeric_limits<uint32_t>::max() - NCNN_MOE_SAMPLER_MAX_EXP_CHUNK);
        for (size_t offset = 0; offset < residual.size();)
        {
            const size_t count = std::min(residual.size() - offset, max_exp_count);
            float_exp_inplace(&residual[offset], static_cast<uint32_t>(count));
            offset += count;
        }

        out_candidates.reserve(token_count);
        normalizer = 0.0f;
        for (size_t token_index = 0; token_index < token_count; ++token_index)
        {
            const int32_t token_id = indexed ? token_ids[token_index] : static_cast<int32_t>(token_index);
            if (!is_finite_f32(logits[token_id]))
                continue;
            const float probability = residual[token_index];
            out_candidates.push_back(SampledToken(token_id, probability));
            normalizer += probability;
        }
        if (out_candidates.empty() || !is_finite_f32(normalizer) || normalizer <= 0.0f)
        {
            set_error("sampling distribution is invalid");
            return NCNN_MOE_ERR_INVALID_ARG;
        }

        if (!needs_order || has_top_k || keep >= vocab_size)
            break;

        const float tail = static_cast<float>(vocab_size - keep) * out_candidates.back().probability;
        if (tail <= (1.0f - opt.top_p) * normalizer)
            break;
        keep = std::min(vocab_size, keep * 2);
    }

    for (size_t i = 0; i < out_candidates.size(); ++i)
        out_candidates[i].probability /= normalizer;

    if (opt.min_p > 0.0f)
    {
        float maximum_probability = 0.0f;
        for (size_t i = 0; i < out_candidates.size(); ++i)
            maximum_probability = std::max(maximum_probability, out_candidates[i].probability);
        const float threshold = maximum_probability * opt.min_p;
        size_t kept = 0;
        for (size_t i = 0; i < out_candidates.size(); ++i)
        {
            if (out_candidates[i].probability >= threshold)
                out_candidates[kept++] = out_candidates[i];
        }
        out_candidates.resize(kept);
    }

    if (opt.top_p < 1.0f)
    {
        float cumulative_probability = 0.0f;
        size_t top_p_count = 0;
        for (size_t i = 0; i < out_candidates.size(); ++i)
        {
            cumulative_probability += out_candidates[i].probability;
            ++top_p_count;
            if (cumulative_probability >= opt.top_p)
                break;
        }
        out_candidates.resize(top_p_count);
    }

    normalizer = 0.0f;
    for (size_t i = 0; i < out_candidates.size(); ++i)
        normalizer += out_candidates[i].probability;
    if (!is_finite_f32(normalizer) || normalizer <= 0.0f)
    {
        set_error("sampling distribution is invalid");
        return NCNN_MOE_ERR_INVALID_ARG;
    }

    *normalizer_out = normalizer;
    error_message[0] = '\0';
    return NCNN_MOE_OK;
}

float Sampler::candidate_probability(const SampledToken* candidates, size_t count, int32_t token_id)
{
    if (!candidates)
        return 0.0f;
    for (size_t i = 0; i < count; ++i)
    {
        if (candidates[i].token_id == token_id)
            return candidates[i].probability;
    }
    return 0.0f;
}

int Sampler::sample_residual(const SampledToken* target,
                             size_t target_count,
                             const SampledToken* draft,
                             size_t draft_count,
                             size_t vocab_size,
                             SampledToken* out)
{
    if (!out || vocab_size == 0)
    {
        set_error("invalid residual sampling arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    residual.assign(vocab_size, 0.0f);
    for (size_t i = 0; i < target_count; ++i)
        residual[target[i].token_id] = target[i].probability;
    for (size_t i = 0; i < draft_count; ++i)
    {
        const int32_t id = draft[i].token_id;
        residual[id] = std::max(0.0f, residual[id] - draft[i].probability);
    }
    float normalizer = 0.0f;
    for (size_t i = 0; i < residual.size(); ++i)
        normalizer += residual[i];
    if (!is_finite_f32(normalizer) || normalizer <= 0.0f)
    {
        set_error("speculative residual distribution is empty");
        return NCNN_MOE_ERR_INTERNAL;
    }

    const float sample_value = next_unit_float() * normalizer;
    float cumulative = 0.0f;
    for (size_t token_id = 0; token_id < residual.size(); ++token_id)
    {
        cumulative += residual[token_id];
        if (sample_value < cumulative)
        {
            out->token_id = static_cast<int32_t>(token_id);
            out->probability = residual[token_id] / normalizer;
            error_message[0] = '\0';
            return NCNN_MOE_OK;
        }
    }
    for (size_t token_id = residual.size(); token_id != 0; --token_id)
    {
        if (residual[token_id - 1] > 0.0f)
        {
            out->token_id = static_cast<int32_t>(token_id - 1);
            out->probability = residual[token_id - 1] / normalizer;
            error_message[0] = '\0';
            return NCNN_MOE_OK;
        }
    }
    set_error("speculative residual sampling failed");
    return NCNN_MOE_ERR_INTERNAL;
}

int Sampler::sample(const float* logits, size_t vocab_size, const SamplingOptions& opt, SampledToken* out)
{
    if (!out)
    {
        set_error("output token pointer cannot be null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (!logits || vocab_size == 0)
    {
        set_error("cannot sample empty logits");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    const char* opt_error = validate_options_error(opt);
    if (opt_error != 0)
    {
        set_error(opt_error);
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (opt.temperature == 0.0f)
    {
        const size_t selected_token = float_argmax(logits, vocab_size);
        if (selected_token == vocab_size || selected_token > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        {
            set_error("sampling requires at least one finite logit");
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        out->token_id = static_cast<int32_t>(selected_token);
        out->probability = 1.0f;
        error_message[0] = '\0';
        return NCNN_MOE_OK;
    }

    float normalizer = 0.0f;
    const int rc = build_distribution(logits, vocab_size, opt, candidates, &normalizer);
    if (rc != NCNN_MOE_OK)
        return rc;

    if (candidates.size() == 1)
    {
        out->token_id = candidates.front().token_id;
        out->probability = 1.0f;
        error_message[0] = '\0';
        return NCNN_MOE_OK;
    }

    const float sample_value = next_unit_float();
    float cumulative_probability = 0.0f;
    for (size_t i = 0; i < candidates.size(); ++i)
    {
        const float probability = candidates[i].probability / normalizer;
        cumulative_probability += probability;
        if (sample_value < cumulative_probability)
        {
            out->token_id = candidates[i].token_id;
            out->probability = probability;
            error_message[0] = '\0';
            return NCNN_MOE_OK;
        }
    }

    const SampledToken& final_candidate = candidates.back();
    out->token_id = final_candidate.token_id;
    out->probability = final_candidate.probability / normalizer;
    error_message[0] = '\0';
    return NCNN_MOE_OK;
}

} // namespace moe
} // namespace ncnn
