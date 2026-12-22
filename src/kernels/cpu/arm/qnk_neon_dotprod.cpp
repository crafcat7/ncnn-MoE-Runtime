#include "kernels/cpu/arm/arm_internal.h"

#include "kernels/iq_quants.h"
#include "kernels/ops.h"
#include "kernels/qnk.h"
#include "kernels/vector.h"
#include "ncnn/moe/platform.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

static inline float load_f16(const uint8_t* data) noexcept
{
    uint16_t bits = 0;
    std::memcpy(&bits, data, sizeof(bits));
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits))), 0);
}

static inline int8x16_t low_nibbles(uint8x16_t packed) noexcept
{
    return vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(0x0f)));
}

static inline int8x16_t high_nibbles(uint8x16_t packed) noexcept
{
    return vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
}

// Expand the four high-bit bytes of a Q5 block into 0x10 in the matching lane.
static inline uint8x16_t q5_high_bits(const uint8_t* high, uint32_t half) noexcept
{
    alignas(16) static const uint8_t lane_mask[16] = {
        1, 2, 4, 8, 16, 32, 64, static_cast<uint8_t>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<uint8_t>(0x80)};
    const uint8x16_t masks = vld1q_u8(lane_mask);
    const uint8x16_t bytes = vcombine_u8(vdup_n_u8(high[half * 2]),
                                         vdup_n_u8(high[half * 2 + 1]));
    return vandq_u8(vceqq_u8(vandq_u8(bytes, masks), masks), vdupq_n_u8(0x10));
}

static inline int32x4_t dot32_vec(int8x16_t first,
                                  int8x16_t second,
                                  const int8_t* input) noexcept
{
    int32x4_t accumulator = vdupq_n_s32(0);
    accumulator = vdotq_s32(accumulator, first, vld1q_s8(input));
    accumulator = vdotq_s32(accumulator, second, vld1q_s8(input + 16));
    return accumulator;
}

static inline int32_t dot32(int8x16_t first,
                            int8x16_t second,
                            const int8_t* input) noexcept
{
    return vaddvq_s32(dot32_vec(first, second, input));
}

// Q8_K stores a float scale, 256 byte codes and 16 signed sums.
static const size_t q8k_bytes = 4 + 256 + 16 * 2;

// Apply the affine correction once per 256 values using the activation sums.
static inline float dot_k(const uint8_t* w, size_t stride, uint32_t blocks, const uint8_t* x, bool q5) noexcept
{
    float sum = 0.f;
    for (uint32_t b = 0; b < blocks; ++b)
    {
        const uint8_t* p = w + b * stride;
        const uint8_t* a = x + b * q8k_bytes;
        const int8_t* codes = reinterpret_cast<const int8_t*>(a + 4);
        float scale;
        std::memcpy(&scale, a, sizeof(scale));

        // Unpack eight six-bit scales and minima from the 12-byte header.
        uint32_t h[3];
        std::memcpy(h, p + 4, sizeof(h));
        const uint32_t scales[2] = {h[0] & 0x3f3f3f3fu, (h[2] & 0x0f0f0f0fu) | ((h[0] >> 2) & 0x30303030u)};
        const uint32_t mins[2] = {h[1] & 0x3f3f3f3fu, ((h[2] >> 4) & 0x0f0f0f0fu) | ((h[1] >> 2) & 0x30303030u)};
        const uint8_t* s = reinterpret_cast<const uint8_t*>(scales);
        const int16x8_t m = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(reinterpret_cast<const uint8_t*>(mins))));
        const int16x8_t lo = vreinterpretq_s16_u8(vld1q_u8(a + 260));
        const int16x8_t hi = vreinterpretq_s16_u8(vld1q_u8(a + 276));
        const int16x8_t sums = vpaddq_s16(lo, hi);
        int32x4_t corr = vmull_s16(vget_low_s16(m), vget_low_s16(sums));
        corr = vmlal_high_s16(corr, m, sums);

        const uint8_t* q = p + (q5 ? 48 : 16);
        int32x4_t acc = vdupq_n_s32(0);
        for (uint32_t j = 0; j < 4; ++j)
        {
            const uint8x16_t v0 = vld1q_u8(q + 32 * j);
            const uint8x16_t v1 = vld1q_u8(q + 32 * j + 16);
            int8x16_t l0 = low_nibbles(v0);
            int8x16_t l1 = low_nibbles(v1);
            int8x16_t h0 = high_nibbles(v0);
            int8x16_t h1 = high_nibbles(v1);
            if (q5)
            {
                const uint8x16_t bits0 = vld1q_u8(p + 16);
                const uint8x16_t bits1 = vld1q_u8(p + 32);
                const uint8x16_t ml = vdupq_n_u8(1u << (2 * j));
                const uint8x16_t mh = vdupq_n_u8(2u << (2 * j));
                const int8x16_t bit = vdupq_n_s8(16);
                l0 = vorrq_s8(l0, vandq_s8(vreinterpretq_s8_u8(vtstq_u8(bits0, ml)), bit));
                l1 = vorrq_s8(l1, vandq_s8(vreinterpretq_s8_u8(vtstq_u8(bits1, ml)), bit));
                h0 = vorrq_s8(h0, vandq_s8(vreinterpretq_s8_u8(vtstq_u8(bits0, mh)), bit));
                h1 = vorrq_s8(h1, vandq_s8(vreinterpretq_s8_u8(vtstq_u8(bits1, mh)), bit));
            }
            acc = vmlaq_n_s32(acc, dot32_vec(l0, l1, codes + 64 * j), s[2 * j]);
            acc = vmlaq_n_s32(acc, dot32_vec(h0, h1, codes + 64 * j + 32), s[2 * j + 1]);
        }
        sum += scale * (load_f16(p) * vaddvq_s32(acc) - load_f16(p + 2) * vaddvq_s32(corr));
    }
    return sum;
}

// Each pair of sign bytes covers 16 grid values. Fold the odd integer
// multipliers into the dot product and apply both scales once per block.
static NCNN_MOE_FORCEINLINE float dot_iq(DType type, const uint8_t* w, size_t stride,
                                         uint32_t blocks, const uint8_t* x) noexcept
{
    const uint8x8_t bits = vld1_u8(kmask_iq2xs);
    const uint8x16_t mask = vcombine_u8(bits, bits);
    const bool iq3 = type == DType::IQ3XXS || type == DType::IQ3S;
    const float unit = type == DType::IQ3S ? 1.f : (iq3 ? 0.25f : 0.125f);
    float sum = 0.f;
    for (uint32_t b = 0; b < blocks; ++b)
    {
        const uint8_t* p = w + b * stride;
        const uint8_t* a = x + b * q8k_bytes;
        const int8_t* codes = reinterpret_cast<const int8_t*>(a + 4);
        int32x4_t acc = vdupq_n_s32(0);
        for (uint32_t i = 0; i < 16; ++i)
        {
            const uint32_t group = i >> 1;
            const uint32_t shift = (i & 1) * 4;
            uint32_t scale;
            uint8_t s0;
            uint8_t s1;
            int8x16_t v;
            if (type == DType::IQ2XXS || type == DType::IQ3XXS)
            {
                uint32_t ss;
                std::memcpy(&ss, type == DType::IQ2XXS ? p + 6 + 8 * group : p + 66 + 4 * group, sizeof(ss));
                scale = ss >> 28;
                ss >>= 14 * (i & 1);
                s0 = ksigns_iq2xs[ss & 127];
                s1 = ksigns_iq2xs[(ss >> 7) & 127];
            }
            else if (type == DType::IQ3S)
            {
                scale = (p[106 + group / 2] >> (4 * (group & 1))) & 15;
                s0 = p[74 + 2 * i];
                s1 = p[75 + 2 * i];
            }
            else if (type == DType::IQ2S)
            {
                scale = (p[74 + group] >> shift) & 15;
                s0 = p[34 + 2 * i];
                s1 = p[35 + 2 * i];
            }
            else
            {
                uint16_t idx[2];
                std::memcpy(idx, p + 2 + 4 * i, sizeof(idx));
                scale = (p[66 + group] >> shift) & 15;
                s0 = ksigns_iq2xs[idx[0] >> 9];
                s1 = ksigns_iq2xs[idx[1] >> 9];
                v = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(iq2xs_grid[idx[0] & 511]),
                                                      vcreate_u64(iq2xs_grid[idx[1] & 511])));
            }

            if (iq3)
            {
                const uint8_t* q = p + 2 + 4 * i;
                const uint32_t* grid = type == DType::IQ3XXS ? iq3xxs_grid : iq3s_grid;
                const uint32_t h = type == DType::IQ3XXS ? 0 : p[66 + group] >> shift;
                const uint32x4_t values = {grid[q[0] | ((h << 8) & 256)], grid[q[1] | ((h << 7) & 256)],
                                           grid[q[2] | ((h << 6) & 256)], grid[q[3] | ((h << 5) & 256)]};
                v = vreinterpretq_s8_u32(values);
            }
            else if (type != DType::IQ2XS)
            {
                const uint8_t* q = p + 2 + 2 * i + (type == DType::IQ2XXS ? 4 * group : 0);
                const uint64_t* grid = type == DType::IQ2S ? iq2s_grid : iq2xxs_grid;
                const uint32_t h = type == DType::IQ2S ? p[66 + group] >> shift : 0;
                v = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(grid[q[0] | ((h << 8) & 768)]),
                                                      vcreate_u64(grid[q[1] | ((h << 6) & 768)])));
            }
            const uint8x16_t signs = vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1));
            v = vbslq_s8(vtstq_u8(signs, mask), vnegq_s8(v), v);
            const int32x4_t dot = vdotq_s32(vdupq_n_s32(0), v, vld1q_s8(codes + 16 * i));
            acc = vmlaq_n_s32(acc, dot, 2 * scale + 1);
        }
        float scale;
        std::memcpy(&scale, a, sizeof(scale));
        sum += scale * load_f16(p) * unit * vaddvq_s32(acc);
    }
    return sum;
}

float neon_qnk_q8k_row(DType dtype, const uint8_t* w, size_t stride, uint32_t blocks, const uint8_t* x) noexcept
{
    // Keep the format constant inside each block loop.
    switch (dtype)
    {
    case DType::Q4K: return dot_k(w, stride, blocks, x, false);
    case DType::Q5K: return dot_k(w, stride, blocks, x, true);
    case DType::IQ2XXS: return dot_iq(DType::IQ2XXS, w, stride, blocks, x);
    case DType::IQ2XS: return dot_iq(DType::IQ2XS, w, stride, blocks, x);
    case DType::IQ2S: return dot_iq(DType::IQ2S, w, stride, blocks, x);
    case DType::IQ3XXS: return dot_iq(DType::IQ3XXS, w, stride, blocks, x);
    case DType::IQ3S: return dot_iq(DType::IQ3S, w, stride, blocks, x);
    case DType::Q6K: break;
    default: return 0.f;
    }

    // Q6_K stores one signed scale per 16 values.
    float sum = 0.f;
    for (uint32_t b = 0; b < blocks; ++b)
    {
        const uint8_t* p = w + b * stride;
        const uint8_t* a = x + b * q8k_bytes;
        const int8_t* codes = reinterpret_cast<const int8_t*>(a + 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(p + 192);
        float scale;
        std::memcpy(&scale, a, sizeof(scale));
        int32x4_t acc = vdupq_n_s32(0);
        for (uint32_t j = 0; j < 16; ++j)
        {
            const uint8x16_t lo = vld1q_u8(p + (j / 8) * 64 + (j % 4) * 16);
            const uint8x16_t hi = vld1q_u8(p + 128 + (j / 8) * 32 + (j % 2) * 16);
            const uint8x16_t bits = vshlq_u8(hi, vdupq_n_s8(-static_cast<int>(j & 6)));
            const int8x16_t q = low_nibbles(vshlq_u8(lo, vdupq_n_s8(-static_cast<int>(j & 4))));
            const int8x16_t upper = vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(bits, vdupq_n_u8(3)), 4));
            const int8x16_t v = vsubq_s8(vorrq_s8(q, upper), vdupq_n_s8(32));
            const int32x4_t dot = vdotq_s32(vdupq_n_s32(0), v, vld1q_s8(codes + 16 * j));
            acc = vmlaq_n_s32(acc, dot, scales[j]);
        }
        sum += scale * load_f16(p + 208) * vaddvq_s32(acc);
    }
    return sum;
}

static float q8_0_row(const uint8_t* weights,
                      std::size_t block_stride,
                      uint32_t block_count,
                      const int8_t* input,
                      const float* input_scales) noexcept
{
    float32x4_t accumulators[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                   vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    uint32_t block = 0;
    for (; block + 3 < block_count; block += 4)
    {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint8_t* encoded = weights + static_cast<std::size_t>(block + lane) * block_stride;
            const int8_t* block_input = input + static_cast<std::size_t>(block + lane) * 32;
            const int32x4_t dot = dot32_vec(vld1q_s8(reinterpret_cast<const int8_t*>(encoded + 2)),
                                            vld1q_s8(reinterpret_cast<const int8_t*>(encoded + 18)),
                                            block_input);
            accumulators[lane] = vmlaq_n_f32(accumulators[lane], vcvtq_f32_s32(dot),
                                             load_f16(encoded) * input_scales[block + lane]);
        }
    }
    for (; block + 1 < block_count; block += 2)
    {
        const uint8_t* encoded0 = weights + static_cast<std::size_t>(block) * block_stride;
        const uint8_t* encoded1 = encoded0 + block_stride;
        const int8_t* input0 = input + static_cast<std::size_t>(block) * 32;
        const int8_t* input1 = input0 + 32;
        const int32x4_t dot0 = dot32_vec(vld1q_s8(reinterpret_cast<const int8_t*>(encoded0 + 2)),
                                         vld1q_s8(reinterpret_cast<const int8_t*>(encoded0 + 18)),
                                         input0);
        const int32x4_t dot1 = dot32_vec(vld1q_s8(reinterpret_cast<const int8_t*>(encoded1 + 2)),
                                         vld1q_s8(reinterpret_cast<const int8_t*>(encoded1 + 18)),
                                         input1);
        accumulators[0] = vmlaq_n_f32(accumulators[0], vcvtq_f32_s32(dot0),
                                      load_f16(encoded0) * input_scales[block]);
        accumulators[1] = vmlaq_n_f32(accumulators[1], vcvtq_f32_s32(dot1),
                                      load_f16(encoded1) * input_scales[block + 1]);
    }
    for (; block < block_count; ++block)
    {
        const uint8_t* encoded = weights + static_cast<std::size_t>(block) * block_stride;
        const int8_t* block_input = input + static_cast<std::size_t>(block) * 32;
        const int32x4_t dot = dot32_vec(vld1q_s8(reinterpret_cast<const int8_t*>(encoded + 2)),
                                        vld1q_s8(reinterpret_cast<const int8_t*>(encoded + 18)),
                                        block_input);
        accumulators[0] = vmlaq_n_f32(accumulators[0], vcvtq_f32_s32(dot),
                                      load_f16(encoded) * input_scales[block]);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(accumulators[0], accumulators[1]),
                                vaddq_f32(accumulators[2], accumulators[3])));
}

static inline void unpack_q8(DType type, const uint8_t* p, size_t stride, uint32_t count,
                             int8x16_t* lo, int8x16_t* hi, float* scale, float* offset, float* bias) noexcept
{
    const bool affine = type == DType::Q4_1 || type == DType::Q5_1;
    const bool q5 = type == DType::Q5_0 || type == DType::Q5_1;
    const size_t start = affine ? 4 : 2;
    const float zero = affine || type == DType::IQ4NL ? 0.0f : (q5 ? 16.0f : 8.0f);
    for (uint32_t i = 0; i < count; ++i)
    {
        const uint8_t* block = p + i * stride;
        scale[i] = load_f16(block);
        offset[i] = affine ? load_f16(block + 2) : 0.0f;
        bias[i] = zero;
        const uint8x16_t packed = vld1q_u8(block + start + (q5 ? 4 : 0));
        lo[i] = low_nibbles(packed);
        hi[i] = high_nibbles(packed);
    }
    if (q5)
    {
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint8_t* high = p + i * stride + start;
            lo[i] = vorrq_s8(lo[i], vreinterpretq_s8_u8(q5_high_bits(high, 0)));
            hi[i] = vorrq_s8(hi[i], vreinterpretq_s8_u8(q5_high_bits(high, 1)));
        }
    }
    if (type == DType::IQ4NL)
    {
        const int8x16_t table = vld1q_s8(iq4_nl_values);
        for (uint32_t i = 0; i < count; ++i)
        {
            lo[i] = vqtbl1q_s8(table, vreinterpretq_u8_s8(lo[i]));
            hi[i] = vqtbl1q_s8(table, vreinterpretq_u8_s8(hi[i]));
        }
    }
}

static inline float q8_row(DType type, const uint8_t* weights, size_t block_stride, uint32_t block_count,
                           const int8_t* input, const float* input_scales, const int32_t* input_sums) noexcept
{
    float result = 0.0f;
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const uint8_t* encoded = weights + static_cast<std::size_t>(block) * block_stride;
        const int8_t* block_input = input + static_cast<std::size_t>(block) * 32;
        int8x16_t first, second;
        float weight_scale, additive, code_bias;
        unpack_q8(type, encoded, 0, 1, &first, &second, &weight_scale, &additive, &code_bias);
        const int32_t integer_dot = dot32(first, second, block_input);
        const float input_scale = input_scales[block];
        result += weight_scale * input_scale * static_cast<float>(integer_dot)
                  + (additive - weight_scale * code_bias) * input_scale
                        * static_cast<float>(input_sums[block]);
    }
    return result;
}

float neon_qnk_q8_row(DType dtype,
                      const uint8_t* weights,
                      std::size_t block_stride,
                      uint32_t block_count,
                      const int8_t* input,
                      const float* input_scales,
                      const int32_t* input_sums) noexcept
{
    if (!weights || !input || !input_scales || !input_sums || block_count == 0)
        return 0.0f;
    if (dtype == DType::Q8_0)
        return q8_0_row(weights, block_stride, block_count, input, input_scales);
    switch (dtype)
    {
    case DType::Q4_0: return q8_row(DType::Q4_0, weights, block_stride, block_count, input, input_scales, input_sums);
    case DType::Q4_1: return q8_row(DType::Q4_1, weights, block_stride, block_count, input, input_scales, input_sums);
    case DType::Q5_0: return q8_row(DType::Q5_0, weights, block_stride, block_count, input, input_scales, input_sums);
    case DType::Q5_1: return q8_row(DType::Q5_1, weights, block_stride, block_count, input, input_scales, input_sums);
    case DType::IQ4NL: return q8_row(DType::IQ4NL, weights, block_stride, block_count, input, input_scales, input_sums);
    default: return 0.0f;
    }
}

static void prefill_q8_0_rows8(const uint8_t* __restrict weights,
                               std::size_t rows,
                               uint32_t columns,
                               const int8_t* __restrict activation_codes,
                               const float* __restrict activation_scales,
                               std::size_t token_count,
                               float* __restrict output,
                               std::size_t output_stride) noexcept
{
    if (!weights || !activation_codes || !activation_scales || !output
        || rows == 0 || token_count == 0 || columns == 0 || columns % 32 != 0
        || rows % 8 != 0)
        return;
    const uint32_t block_count = columns / 32;
    const std::size_t row_tiles = rows / 8;
    const uint64_t operation_count = static_cast<uint64_t>(rows) * columns * token_count;
    const int team_size = static_cast<int>(std::min<std::size_t>(row_tiles, static_cast<std::size_t>(cpu_linear_team_size(operation_count, DType::Q8_0))));
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
    for (int64_t tile_index = 0; tile_index < static_cast<int64_t>(row_tiles); ++tile_index)
    {
        const std::size_t first_row = static_cast<std::size_t>(tile_index) * 8;
        for (uint32_t block = 0; block < block_count; ++block)
        {
            int8x16_t weight_low[8];
            int8x16_t weight_high[8];
            float weight_scale[8];
            for (uint32_t row = 0; row < 8; ++row)
            {
                const uint8_t* encoded = weights
                                         + ((first_row + row) * static_cast<std::size_t>(block_count) + block) * 34;
                weight_low[row] = vld1q_s8(reinterpret_cast<const int8_t*>(encoded + 2));
                weight_high[row] = vld1q_s8(reinterpret_cast<const int8_t*>(encoded + 18));
                weight_scale[row] = load_f16(encoded);
            }
            for (std::size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const uint32_t token_count_tile = static_cast<uint32_t>(std::min<std::size_t>(4, token_count - first_token));
                if (token_count_tile == 4)
                {
                    for (uint32_t pair = 0; pair < 2; ++pair)
                    {
                        const uint32_t token0 = pair * 2;
                        const uint32_t token1 = token0 + 1;
                        const int8_t* codes0 = activation_codes
                                               + (first_token + token0) * static_cast<std::size_t>(columns)
                                               + static_cast<std::size_t>(block) * 32;
                        const int8_t* codes1 = activation_codes
                                               + (first_token + token1) * static_cast<std::size_t>(columns)
                                               + static_cast<std::size_t>(block) * 32;
                        const int8x16_t activation0_low = vld1q_s8(codes0);
                        const int8x16_t activation0_high = vld1q_s8(codes0 + 16);
                        const int8x16_t activation1_low = vld1q_s8(codes1);
                        const int8x16_t activation1_high = vld1q_s8(codes1 + 16);
                        const float activation0_scale = activation_scales[(first_token + token0) * block_count + block];
                        const float activation1_scale = activation_scales[(first_token + token1) * block_count + block];
                        for (uint32_t group = 0; group < 2; ++group)
                        {
                            const float32x4_t scales = vld1q_f32(weight_scale + group * 4);
                            int32x4_t dot0[4];
                            int32x4_t dot1[4];
                            for (uint32_t row = 0; row < 4; ++row)
                            {
                                const uint32_t index = group * 4 + row;
                                dot0[row] = vdotq_s32(vdupq_n_s32(0), weight_low[index], activation0_low);
                                dot1[row] = vdotq_s32(vdupq_n_s32(0), weight_low[index], activation1_low);
                                dot0[row] = vdotq_s32(dot0[row], weight_high[index], activation0_high);
                                dot1[row] = vdotq_s32(dot1[row], weight_high[index], activation1_high);
                            }
                            const int32x4_t sums0 = vpaddq_s32(vpaddq_s32(dot0[0], dot0[1]),
                                                               vpaddq_s32(dot0[2], dot0[3]));
                            const int32x4_t sums1 = vpaddq_s32(vpaddq_s32(dot1[0], dot1[1]),
                                                               vpaddq_s32(dot1[2], dot1[3]));
                            const float32x4_t value0 = vmulq_f32(vcvtq_f32_s32(sums0),
                                                                 vmulq_n_f32(scales, activation0_scale));
                            const float32x4_t value1 = vmulq_f32(vcvtq_f32_s32(sums1),
                                                                 vmulq_n_f32(scales, activation1_scale));
                            float* destination0 = output + (first_token + token0) * output_stride + first_row + group * 4;
                            float* destination1 = output + (first_token + token1) * output_stride + first_row + group * 4;
                            if (block == 0)
                            {
                                vst1q_f32(destination0, value0);
                                vst1q_f32(destination1, value1);
                            }
                            else
                            {
                                vst1q_f32(destination0, vaddq_f32(vld1q_f32(destination0), value0));
                                vst1q_f32(destination1, vaddq_f32(vld1q_f32(destination1), value1));
                            }
                        }
                    }
                }
                else
                {
                    int8x16_t activation_low[4];
                    int8x16_t activation_high[4];
                    float activation_scale[4];
                    for (uint32_t token = 0; token < token_count_tile; ++token)
                    {
                        const int8_t* codes = activation_codes
                                              + (first_token + token) * static_cast<std::size_t>(columns)
                                              + static_cast<std::size_t>(block) * 32;
                        activation_low[token] = vld1q_s8(codes);
                        activation_high[token] = vld1q_s8(codes + 16);
                        activation_scale[token] = activation_scales[(first_token + token) * block_count + block];
                    }
                    for (uint32_t token = 0; token < token_count_tile; ++token)
                        for (uint32_t row = 0; row < 8; ++row)
                        {
                            int32x4_t dot = vdotq_s32(vdupq_n_s32(0), weight_low[row], activation_low[token]);
                            dot = vdotq_s32(dot, weight_high[row], activation_high[token]);
                            const float value = static_cast<float>(vaddvq_s32(dot))
                                                * weight_scale[row] * activation_scale[token];
                            float& destination = output[(first_token + token) * output_stride + first_row + row];
                            if (block == 0)
                                destination = value;
                            else
                                destination += value;
                        }
                }
            }
        }
    }
}

static void prefill_q8_0(const uint8_t* weights,
                         std::size_t rows,
                         uint32_t columns,
                         const int8_t* activation_codes,
                         const float* activation_scales,
                         std::size_t token_count,
                         float* output,
                         std::size_t output_stride) noexcept
{
    if (!weights || !activation_codes || !activation_scales || !output
        || rows == 0 || token_count == 0 || columns == 0 || columns % 32 != 0)
        return;
    const uint32_t block_count = columns / 32;
    const std::size_t row_tiles = (rows + 3) / 4;
    const uint64_t operation_count = static_cast<uint64_t>(rows) * columns * token_count;
    const int team_size = static_cast<int>(std::min<std::size_t>(row_tiles, static_cast<std::size_t>(cpu_linear_team_size(operation_count, DType::Q8_0))));
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
    for (int64_t tile_index = 0; tile_index < static_cast<int64_t>(row_tiles); ++tile_index)
    {
        const std::size_t first_row = static_cast<std::size_t>(tile_index) * 4;
        const uint32_t row_count = static_cast<uint32_t>(std::min<std::size_t>(4, rows - first_row));
        for (uint32_t block = 0; block < block_count; ++block)
        {
            int8x16_t weight_low[4];
            int8x16_t weight_high[4];
            float weight_scale[4];
            for (uint32_t row = 0; row < row_count; ++row)
            {
                const uint8_t* encoded = weights
                                         + ((first_row + row) * static_cast<std::size_t>(block_count) + block) * 34;
                weight_low[row] = vld1q_s8(reinterpret_cast<const int8_t*>(encoded + 2));
                weight_high[row] = vld1q_s8(reinterpret_cast<const int8_t*>(encoded + 18));
                weight_scale[row] = load_f16(encoded);
            }
            for (std::size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const uint32_t token_count_tile = static_cast<uint32_t>(std::min<std::size_t>(4, token_count - first_token));
                int8x16_t activation_low[4];
                int8x16_t activation_high[4];
                float activation_scale[4];
                for (uint32_t token = 0; token < token_count_tile; ++token)
                {
                    const int8_t* codes = activation_codes
                                          + (first_token + token) * static_cast<std::size_t>(columns)
                                          + static_cast<std::size_t>(block) * 32;
                    activation_low[token] = vld1q_s8(codes);
                    activation_high[token] = vld1q_s8(codes + 16);
                    activation_scale[token] = activation_scales[(first_token + token) * block_count + block];
                }
                if (row_count == 4 && token_count_tile == 4)
                {
                    const float32x4_t scales = vld1q_f32(weight_scale);
                    for (uint32_t pair = 0; pair < 2; ++pair)
                    {
                        const uint32_t token0 = pair * 2;
                        const uint32_t token1 = token0 + 1;
                        int32x4_t dot0[4];
                        int32x4_t dot1[4];
                        for (uint32_t row = 0; row < 4; ++row)
                        {
                            dot0[row] = vdotq_s32(vdupq_n_s32(0), weight_low[row], activation_low[token0]);
                            dot1[row] = vdotq_s32(vdupq_n_s32(0), weight_low[row], activation_low[token1]);
                            dot0[row] = vdotq_s32(dot0[row], weight_high[row], activation_high[token0]);
                            dot1[row] = vdotq_s32(dot1[row], weight_high[row], activation_high[token1]);
                        }
                        const int32x4_t sums0 = vpaddq_s32(vpaddq_s32(dot0[0], dot0[1]),
                                                           vpaddq_s32(dot0[2], dot0[3]));
                        const int32x4_t sums1 = vpaddq_s32(vpaddq_s32(dot1[0], dot1[1]),
                                                           vpaddq_s32(dot1[2], dot1[3]));
                        const float32x4_t value0 = vmulq_f32(vcvtq_f32_s32(sums0),
                                                             vmulq_n_f32(scales, activation_scale[token0]));
                        const float32x4_t value1 = vmulq_f32(vcvtq_f32_s32(sums1),
                                                             vmulq_n_f32(scales, activation_scale[token1]));
                        float* destination0 = output + (first_token + token0) * output_stride + first_row;
                        float* destination1 = output + (first_token + token1) * output_stride + first_row;
                        if (block == 0)
                        {
                            vst1q_f32(destination0, value0);
                            vst1q_f32(destination1, value1);
                        }
                        else
                        {
                            vst1q_f32(destination0, vaddq_f32(vld1q_f32(destination0), value0));
                            vst1q_f32(destination1, vaddq_f32(vld1q_f32(destination1), value1));
                        }
                    }
                }
                else
                {
                    for (uint32_t token = 0; token < token_count_tile; ++token)
                        for (uint32_t row = 0; row < row_count; ++row)
                        {
                            int32x4_t dot = vdotq_s32(vdupq_n_s32(0), weight_low[row], activation_low[token]);
                            dot = vdotq_s32(dot, weight_high[row], activation_high[token]);
                            const float value = static_cast<float>(vaddvq_s32(dot))
                                                * weight_scale[row] * activation_scale[token];
                            float& destination = output[(first_token + token) * output_stride + first_row + row];
                            if (block == 0)
                                destination = value;
                            else
                                destination += value;
                        }
                }
            }
        }
    }
}

static void prefill_q8_rows8(DType dtype, const uint8_t* weights, size_t rows, uint32_t columns,
                             const int8_t* activation_codes, const float* activation_scales,
                             const int32_t* activation_sums, size_t token_count,
                             float* output, size_t output_stride) noexcept
{
    if (!weights || !activation_codes || !activation_scales || !activation_sums || !output
        || rows == 0 || rows % 8 != 0 || token_count == 0 || columns == 0 || columns % 32 != 0)
        return;
    const uint32_t block_count = columns / 32;
    const std::size_t block_bytes = qnk_block_bytes(dtype);
    const std::size_t row_tiles = rows / 8;
    const uint64_t operation_count = static_cast<uint64_t>(rows) * columns * token_count;
    const int team_size = static_cast<int>(std::min<std::size_t>(row_tiles, static_cast<std::size_t>(cpu_linear_team_size(operation_count, dtype))));
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
    for (int64_t tile_index = 0; tile_index < static_cast<int64_t>(row_tiles); ++tile_index)
    {
        const std::size_t first_row = static_cast<std::size_t>(tile_index) * 8;
        for (uint32_t block = 0; block < block_count; ++block)
        {
            int8x16_t weight_low[8];
            int8x16_t weight_high[8];
            float weight_scale[8];
            float weight_additive[8];
            float weight_bias[8];
            const uint8_t* p = weights + (first_row * block_count + block) * block_bytes;
            unpack_q8(dtype, p, block_count * block_bytes, 8, weight_low, weight_high,
                      weight_scale, weight_additive, weight_bias);
            for (std::size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const uint32_t token_count_tile = static_cast<uint32_t>(std::min<std::size_t>(4, token_count - first_token));
                if (token_count_tile == 4)
                {
                    for (uint32_t pair = 0; pair < 2; ++pair)
                    {
                        const uint32_t token0 = pair * 2;
                        const uint32_t token1 = token0 + 1;
                        const int8_t* codes0 = activation_codes
                                               + (first_token + token0) * static_cast<std::size_t>(columns)
                                               + static_cast<std::size_t>(block) * 32;
                        const int8_t* codes1 = activation_codes
                                               + (first_token + token1) * static_cast<std::size_t>(columns)
                                               + static_cast<std::size_t>(block) * 32;
                        const int8x16_t activation0_low = vld1q_s8(codes0);
                        const int8x16_t activation0_high = vld1q_s8(codes0 + 16);
                        const int8x16_t activation1_low = vld1q_s8(codes1);
                        const int8x16_t activation1_high = vld1q_s8(codes1 + 16);
                        const float activation0_scale = activation_scales[(first_token + token0) * block_count + block];
                        const float activation1_scale = activation_scales[(first_token + token1) * block_count + block];
                        const float activation0_sum = static_cast<float>(activation_sums[(first_token + token0) * block_count + block]);
                        const float activation1_sum = static_cast<float>(activation_sums[(first_token + token1) * block_count + block]);
                        for (uint32_t group = 0; group < 2; ++group)
                        {
                            const float32x4_t scales = vld1q_f32(weight_scale + group * 4);
                            const float32x4_t correction = vsubq_f32(vld1q_f32(weight_additive + group * 4),
                                                                     vmulq_f32(scales, vld1q_f32(weight_bias + group * 4)));
                            int32x4_t dot0[4];
                            int32x4_t dot1[4];
                            for (uint32_t row = 0; row < 4; ++row)
                            {
                                const uint32_t index = group * 4 + row;
                                dot0[row] = vdotq_s32(vdupq_n_s32(0), weight_low[index], activation0_low);
                                dot1[row] = vdotq_s32(vdupq_n_s32(0), weight_low[index], activation1_low);
                                dot0[row] = vdotq_s32(dot0[row], weight_high[index], activation0_high);
                                dot1[row] = vdotq_s32(dot1[row], weight_high[index], activation1_high);
                            }
                            const int32x4_t sums0 = vpaddq_s32(vpaddq_s32(dot0[0], dot0[1]),
                                                               vpaddq_s32(dot0[2], dot0[3]));
                            const int32x4_t sums1 = vpaddq_s32(vpaddq_s32(dot1[0], dot1[1]),
                                                               vpaddq_s32(dot1[2], dot1[3]));
                            float32x4_t value0 = vmulq_f32(vcvtq_f32_s32(sums0),
                                                           vmulq_n_f32(scales, activation0_scale));
                            float32x4_t value1 = vmulq_f32(vcvtq_f32_s32(sums1),
                                                           vmulq_n_f32(scales, activation1_scale));
                            value0 = vaddq_f32(value0, vmulq_n_f32(correction,
                                                                   activation0_scale * activation0_sum));
                            value1 = vaddq_f32(value1, vmulq_n_f32(correction,
                                                                   activation1_scale * activation1_sum));
                            float* destination0 = output + (first_token + token0) * output_stride + first_row + group * 4;
                            float* destination1 = output + (first_token + token1) * output_stride + first_row + group * 4;
                            if (block == 0)
                            {
                                vst1q_f32(destination0, value0);
                                vst1q_f32(destination1, value1);
                            }
                            else
                            {
                                vst1q_f32(destination0, vaddq_f32(vld1q_f32(destination0), value0));
                                vst1q_f32(destination1, vaddq_f32(vld1q_f32(destination1), value1));
                            }
                        }
                    }
                }
                else
                {
                    int8x16_t activation_low[4];
                    int8x16_t activation_high[4];
                    float activation_scale[4];
                    int32_t activation_sum[4];
                    for (uint32_t token = 0; token < token_count_tile; ++token)
                    {
                        const int8_t* codes = activation_codes
                                              + (first_token + token) * static_cast<std::size_t>(columns)
                                              + static_cast<std::size_t>(block) * 32;
                        activation_low[token] = vld1q_s8(codes);
                        activation_high[token] = vld1q_s8(codes + 16);
                        activation_scale[token] = activation_scales[(first_token + token) * block_count + block];
                        activation_sum[token] = activation_sums[(first_token + token) * block_count + block];
                    }
                    for (uint32_t token = 0; token < token_count_tile; ++token)
                        for (uint32_t row = 0; row < 8; ++row)
                        {
                            int32x4_t dot = vdotq_s32(vdupq_n_s32(0), weight_low[row], activation_low[token]);
                            dot = vdotq_s32(dot, weight_high[row], activation_high[token]);
                            const float value = weight_scale[row] * activation_scale[token]
                                                    * static_cast<float>(vaddvq_s32(dot))
                                                + (weight_additive[row] - weight_scale[row] * weight_bias[row])
                                                      * activation_scale[token] * static_cast<float>(activation_sum[token]);
                            float& destination = output[(first_token + token) * output_stride + first_row + row];
                            if (block == 0)
                                destination = value;
                            else
                                destination += value;
                        }
                }
            }
        }
    }
}

static void prefill_q8(DType dtype, const uint8_t* weights, size_t rows, uint32_t columns,
                       const int8_t* activation_codes, const float* activation_scales,
                       const int32_t* activation_sums, size_t token_count,
                       float* output, size_t output_stride) noexcept
{
    if (!weights || !activation_codes || !activation_scales || !activation_sums || !output
        || rows == 0 || token_count == 0 || columns == 0 || columns % 32 != 0)
        return;
    const uint32_t block_count = columns / 32;
    const std::size_t block_bytes = qnk_block_bytes(dtype);
    const std::size_t row_tiles = (rows + 3) / 4;
    const uint64_t operation_count = static_cast<uint64_t>(rows) * columns * token_count;
    const int team_size = static_cast<int>(std::min<std::size_t>(row_tiles, static_cast<std::size_t>(cpu_linear_team_size(operation_count, dtype))));
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
    for (int64_t tile_index = 0; tile_index < static_cast<int64_t>(row_tiles); ++tile_index)
    {
        const std::size_t first_row = static_cast<std::size_t>(tile_index) * 4;
        const uint32_t row_count = static_cast<uint32_t>(std::min<std::size_t>(4, rows - first_row));
        for (uint32_t block = 0; block < block_count; ++block)
        {
            int8x16_t weight_low[4];
            int8x16_t weight_high[4];
            float weight_scale[4];
            float weight_additive[4];
            float weight_bias[4];
            const uint8_t* p = weights + (first_row * block_count + block) * block_bytes;
            unpack_q8(dtype, p, block_count * block_bytes, row_count, weight_low, weight_high,
                      weight_scale, weight_additive, weight_bias);
            for (std::size_t first_token = 0; first_token < token_count; first_token += 4)
            {
                const uint32_t token_count_tile = static_cast<uint32_t>(std::min<std::size_t>(4, token_count - first_token));
                int8x16_t activation_low[4];
                int8x16_t activation_high[4];
                float activation_scale[4];
                int32_t activation_sum[4];
                for (uint32_t token = 0; token < token_count_tile; ++token)
                {
                    const int8_t* codes = activation_codes
                                          + (first_token + token) * static_cast<std::size_t>(columns)
                                          + static_cast<std::size_t>(block) * 32;
                    activation_low[token] = vld1q_s8(codes);
                    activation_high[token] = vld1q_s8(codes + 16);
                    activation_scale[token] = activation_scales[(first_token + token) * block_count + block];
                    activation_sum[token] = activation_sums[(first_token + token) * block_count + block];
                }
                if (row_count == 4 && token_count_tile == 4)
                {
                    const float32x4_t scales = vld1q_f32(weight_scale);
                    const float32x4_t correction = vsubq_f32(vld1q_f32(weight_additive),
                                                             vmulq_f32(scales, vld1q_f32(weight_bias)));
                    for (uint32_t token = 0; token < 4; ++token)
                    {
                        int32x4_t dot[4];
                        for (uint32_t row = 0; row < 4; ++row)
                        {
                            dot[row] = vdotq_s32(vdupq_n_s32(0), weight_low[row], activation_low[token]);
                            dot[row] = vdotq_s32(dot[row], weight_high[row], activation_high[token]);
                        }
                        const int32x4_t sums = vpaddq_s32(vpaddq_s32(dot[0], dot[1]),
                                                          vpaddq_s32(dot[2], dot[3]));
                        float32x4_t value = vmulq_f32(vcvtq_f32_s32(sums),
                                                      vmulq_n_f32(scales, activation_scale[token]));
                        value = vaddq_f32(value,
                                          vmulq_n_f32(correction,
                                                      activation_scale[token]
                                                          * static_cast<float>(activation_sum[token])));
                        float* destination = output + (first_token + token) * output_stride + first_row;
                        if (block == 0)
                            vst1q_f32(destination, value);
                        else
                            vst1q_f32(destination, vaddq_f32(vld1q_f32(destination), value));
                    }
                }
                else
                {
                    for (uint32_t token = 0; token < token_count_tile; ++token)
                        for (uint32_t row = 0; row < row_count; ++row)
                        {
                            int32x4_t dot = vdotq_s32(vdupq_n_s32(0), weight_low[row], activation_low[token]);
                            dot = vdotq_s32(dot, weight_high[row], activation_high[token]);
                            const float value = weight_scale[row] * activation_scale[token]
                                                    * static_cast<float>(vaddvq_s32(dot))
                                                + (weight_additive[row] - weight_scale[row] * weight_bias[row])
                                                      * activation_scale[token] * static_cast<float>(activation_sum[token]);
                            float& destination = output[(first_token + token) * output_stride + first_row + row];
                            if (block == 0)
                                destination = value;
                            else
                                destination += value;
                        }
                }
            }
        }
    }
}

void neon_qnk_prefill_q8(DType dtype,
                         const uint8_t* weights,
                         std::size_t rows,
                         uint32_t columns,
                         const int8_t* activation_codes,
                         const float* activation_scales,
                         const int32_t* activation_sums,
                         std::size_t token_count,
                         float* output,
                         std::size_t output_stride) noexcept
{
    if (dtype == DType::Q8_0)
    {
        const auto gemm = rows % 8 ? prefill_q8_0 : prefill_q8_0_rows8;
        gemm(weights, rows, columns, activation_codes, activation_scales, token_count, output, output_stride);
        return;
    }

    const auto gemm = rows % 8 ? prefill_q8 : prefill_q8_rows8;
    gemm(dtype, weights, rows, columns, activation_codes, activation_scales, activation_sums,
         token_count, output, output_stride);
}

} // namespace moe
} // namespace ncnn

#endif
