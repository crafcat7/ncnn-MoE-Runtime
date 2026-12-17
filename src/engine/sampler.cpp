#include "ncnn/moe/sampler.h"

#include "kernels/vector.h"

#include <algorithm>
#include <limits>
#include <string.h>

namespace ncnn {
namespace moe {

static NCNN_MOE_FORCEINLINE bool is_finite_f32(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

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
        const bool left_finite = is_finite_f32(lv);
        const bool right_finite = is_finite_f32(rv);
        if (left_finite != right_finite)
            return left_finite;
        if (!left_finite)
            return left < right;
        if (lv == rv)
            return left < right;
        return lv > rv;
    }
};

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
    if (!logits || !vocab_size || vocab_size - 1 > INT32_MAX)
    {
        set_error("invalid logits or vocabulary size");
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

    const bool top_k = opt.top_k && opt.top_k < vocab_size;
    const size_t count = top_k ? opt.top_k : vocab_size;
    if (top_k)
    {
        const LogitOrder order(logits);
        token_ids.resize(count);
        for (size_t i = 0; i < count; ++i)
            token_ids[i] = static_cast<int32_t>(i);
        std::make_heap(token_ids.begin(), token_ids.end(), order);
        for (size_t i = count; i < vocab_size; ++i)
        {
            const int32_t id = static_cast<int32_t>(i);
            if (!order(id, token_ids.front()))
                continue;
            std::pop_heap(token_ids.begin(), token_ids.end(), order);
            token_ids.back() = id;
            std::push_heap(token_ids.begin(), token_ids.end(), order);
        }
    }

    // Top-p needs the full mass after top-k, including the unsorted tail.
    float maximum = -std::numeric_limits<float>::infinity();
    residual.resize(count);
    out_candidates.reserve(count);
    for (size_t i = 0; i < count; ++i)
    {
        const int32_t id = top_k ? token_ids[i] : static_cast<int32_t>(i);
        if (!is_finite_f32(logits[id]))
            continue;
        maximum = std::max(maximum, logits[id]);
        residual[out_candidates.size()] = logits[id];
        out_candidates.emplace_back(id, 0.0f);
    }
    if (out_candidates.empty())
    {
        set_error("sampling requires at least one finite logit");
        return NCNN_MOE_ERR_INVALID_ARG;
    }

    residual.resize(out_candidates.size());
    for (float& value : residual)
        value = (value - maximum) / opt.temperature;
    float_exp_inplace(residual.data(), static_cast<uint32_t>(residual.size()));

    double sum = 0.0;
    for (float weight : residual)
        sum += weight;
    if (!(sum > 0.0) || !is_finite_f32(static_cast<float>(sum)))
    {
        set_error("sampling distribution is invalid");
        return NCNN_MOE_ERR_INVALID_ARG;
    }

    const double scale = 1.0 / sum;
    if (opt.top_p == 1.0f && opt.min_p == 0.0f)
    {
        for (size_t i = 0; i < residual.size(); ++i)
            out_candidates[i].probability = static_cast<float>(residual[i] * scale);
        *normalizer_out = 1.0f;
        error_message[0] = '\0';
        return NCNN_MOE_OK;
    }

    // Weights below this bound together carry less than 1 - top_p of the mass.
    // The largest unnormalized weight is exp(0) = 1.
    const double cutoff = std::max<double>(opt.min_p, (1.0 - opt.top_p) * sum / residual.size());
    size_t kept = 0;
    for (size_t i = 0; i < residual.size(); ++i)
    {
        if (residual[i] >= cutoff)
            out_candidates[kept++] = SampledToken(out_candidates[i].token_id, residual[i]);
    }
    if (!kept)
    {
        set_error("sampling distribution is empty");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    out_candidates.resize(kept);
    if (opt.top_p < 1.0f)
    {
        std::sort(out_candidates.begin(), out_candidates.end(), [logits](const SampledToken& a, const SampledToken& b) {
            return logits[a.token_id] == logits[b.token_id] ? a.token_id < b.token_id : logits[a.token_id] > logits[b.token_id];
        });
    }

    const double target = opt.top_p < 1.0f ? opt.top_p * sum : std::numeric_limits<double>::infinity();
    double mass = 0.0;
    size_t n = 0;
    while (n < kept && mass < target)
    {
        SampledToken& token = out_candidates[n++];
        mass += token.probability;
        token.probability = static_cast<float>(token.probability * scale);
    }
    out_candidates.resize(n);
    *normalizer_out = static_cast<float>(mass * scale);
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
    if (!out || !vocab_size || vocab_size - 1 > INT32_MAX || (target_count && !target) || (draft_count && !draft))
    {
        set_error("invalid residual sampling arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    residual.assign(vocab_size, 0.0f);
    for (size_t i = 0; i < target_count; ++i)
    {
        const int32_t id = target[i].token_id;
        if (id < 0 || static_cast<size_t>(id) >= vocab_size)
        {
            set_error("target token id is outside the vocabulary");
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        residual[id] = target[i].probability;
    }
    for (size_t i = 0; i < draft_count; ++i)
    {
        const int32_t id = draft[i].token_id;
        if (id < 0 || static_cast<size_t>(id) >= vocab_size)
        {
            set_error("draft token id is outside the vocabulary");
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        residual[id] = std::max(0.0f, residual[id] - draft[i].probability);
    }
    double normalizer = 0.0;
    for (float weight : residual)
        normalizer += weight;
    if (!is_finite_f32(static_cast<float>(normalizer)) || normalizer <= 0.0)
    {
        set_error("speculative residual distribution is empty");
        return NCNN_MOE_ERR_INTERNAL;
    }

    const double sample_value = next_unit_float() * normalizer;
    double cumulative = 0.0;
    for (size_t token_id = 0; token_id < residual.size(); ++token_id)
    {
        cumulative += residual[token_id];
        if (sample_value < cumulative)
        {
            out->token_id = static_cast<int32_t>(token_id);
            out->probability = static_cast<float>(residual[token_id] / normalizer);
            error_message[0] = '\0';
            return NCNN_MOE_OK;
        }
    }
    for (size_t token_id = residual.size(); token_id != 0; --token_id)
    {
        if (residual[token_id - 1] > 0.0f)
        {
            out->token_id = static_cast<int32_t>(token_id - 1);
            out->probability = static_cast<float>(residual[token_id - 1] / normalizer);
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
    if (opt.temperature == 0.0f)
    {
        if (!logits || !vocab_size || vocab_size - 1 > INT32_MAX)
        {
            set_error("invalid logits or vocabulary size");
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        const char* opt_error = validate_options_error(opt);
        if (opt_error)
        {
            set_error(opt_error);
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        const size_t selected_token = float_argmax(logits, vocab_size);
        if (selected_token == vocab_size)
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

    const double sample_value = static_cast<double>(next_unit_float()) * normalizer;
    double cumulative_probability = 0.0;
    for (size_t i = 0; i < candidates.size(); ++i)
    {
        cumulative_probability += candidates[i].probability;
        if (sample_value < cumulative_probability)
        {
            out->token_id = candidates[i].token_id;
            out->probability = candidates[i].probability / normalizer;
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
