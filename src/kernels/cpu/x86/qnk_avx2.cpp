#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)

#include "kernels/cpu/x86/x86_internal.h"

#include "kernels/cpu/x86/qnk_dequant_common.h"
#include "kernels/iq_quants.h"
#include "kernels/qnk.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

#define NCNN_MOE_DOT32_LOOP(call)                          \
    for (uint32_t block = 0; block < block_count; ++block) \
    {                                                      \
        sum += call;                                       \
    }                                                      \
    return sum

#define NCNN_MOE_Q8_ROW_LOOP(DECODE_EXPR, SIGNED)                                                     \
    for (uint32_t block = 0; block < block_count; ++block)                                            \
    {                                                                                                 \
        const uint8_t* encoded = weights + static_cast<size_t>(block) * block_stride;                 \
        const int8_t* block_input = input + static_cast<size_t>(block) * 32;                          \
        QnKQ8BlockCodes codes;                                                                        \
        DECODE_EXPR;                                                                                  \
        const __m256i w = _mm256_set_m128i(codes.second, codes.first);                                \
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_input));                \
        if (SIGNED)                                                                                   \
            x = _mm256_sign_epi8(x, _mm256_set_m128i(codes.sign_second, codes.sign_first));           \
        const __m256i isum = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));     \
        const float iscale = input_scales[block];                                                     \
        accumulator = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_set1_ps(codes.scale * iscale), \
                                      accumulator);                                                   \
        if (!SIGNED)                                                                                  \
        {                                                                                             \
            correction += (codes.additive - codes.scale * codes.bias) * iscale                        \
                          * static_cast<float>(input_sums[block]);                                    \
        }                                                                                             \
    }                                                                                                 \
    return horizontal_sum(accumulator) + correction

#define NCNN_MOE_Q8_MULTI_LOOP(DECODE_EXPR, SIGNED)                                                           \
    for (uint32_t block = 0; block < block_count; ++block)                                                    \
    {                                                                                                         \
        const uint8_t* encoded = weights + static_cast<size_t>(block) * block_stride;                         \
        QnKQ8BlockCodes codes;                                                                                \
        DECODE_EXPR;                                                                                          \
        for (size_t token = 0; token < token_count; ++token)                                                  \
        {                                                                                                     \
            const int8_t* block_input = input_rows[token] + static_cast<size_t>(block) * 32;                  \
            const __m256i w = _mm256_set_m128i(codes.second, codes.first);                                    \
            __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_input));                    \
            if (SIGNED)                                                                                       \
                x = _mm256_sign_epi8(x, _mm256_set_m128i(codes.sign_second, codes.sign_first));               \
            const __m256i isum = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));         \
            const float iscale = input_scales[token * block_count + block];                                   \
            accumulators[token] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),                                   \
                                                  _mm256_set1_ps(codes.scale * iscale),                       \
                                                  accumulators[token]);                                       \
            if (!SIGNED)                                                                                      \
            {                                                                                                 \
                corrections[token] += (codes.additive - codes.scale * codes.bias)                             \
                                      * iscale * static_cast<float>(input_sums[token * block_count + block]); \
            }                                                                                                 \
        }                                                                                                     \
    }                                                                                                         \
    for (size_t token = 0; token < token_count; ++token)                                                      \
        output[token * output_stride] = horizontal_sum(accumulators[token]) + corrections[token];             \
    return

#define NCNN_MOE_Q8K_LOOP(fn)                                                \
    for (uint32_t block = 0; block < block_count; ++block)                   \
        sum += fn(weights + static_cast<size_t>(block) * block_stride,       \
                  q8_blocks + static_cast<size_t>(block) * q8k_block_bytes); \
    return sum

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

namespace ncnn {
namespace moe {

static const uint32_t q8k_values_offset = 4;
static const uint32_t q8k_bsums_offset = 260;
static const uint32_t q8k_block_bytes = 292;

static float horizontal_sum(__m256 value) noexcept
{
    const __m128 halves = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    const __m128 pairs = _mm_hadd_ps(halves, halves);
    return _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
}

static float horizontal_sum128(__m128 value) noexcept
{
    const __m128 pairs = _mm_hadd_ps(value, value);
    return _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
}

static float horizontal_max(__m256 value) noexcept
{
    const __m128 halves = _mm_max_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    const __m128 pairs = _mm_max_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_max_ss(pairs, _mm_movehdup_ps(pairs)));
}

static float load_f16(const uint8_t* source) noexcept
{
    return qnk_x86_f16_to_f32(qnk_x86_load_u16(source));
}

static __m128i load_u8x8(const uint8_t* source) noexcept
{
    return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(source));
}

static __m128i lo4(__m128i packed) noexcept
{
    return _mm_and_si128(packed, _mm_set1_epi8(0x0f));
}

static __m128i hi4(__m128i packed) noexcept
{
    return _mm_and_si128(_mm_srli_epi16(packed, 4), _mm_set1_epi8(0x0f));
}

static __m256 u8_to_ps(__m128i values) noexcept
{
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(values));
}

static __m256 i8_to_ps(__m128i values) noexcept
{
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
}

static void get_scale_min_k4(int index, const uint8_t* scales, uint8_t& scale, uint8_t& minimum) noexcept
{
    if (index < 4)
    {
        scale = scales[index] & 63u;
        minimum = scales[index + 4] & 63u;
    }
    else
    {
        scale = static_cast<uint8_t>((scales[index + 4] & 0x0fu) | ((scales[index - 4] >> 6) << 4));
        minimum = static_cast<uint8_t>((scales[index + 4] >> 4) | ((scales[index] >> 6) << 4));
    }
}

static void unpack_k4_scale_min_f32(const uint8_t* packed, float d, float minimum, float scale_min[16]) noexcept
{
    uint32_t unpacked[4];
    qnk_x86_unpack_k4_scales(packed, unpacked);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(unpacked));
    _mm256_store_ps(scale_min, _mm256_mul_ps(u8_to_ps(raw), _mm256_set1_ps(d)));
    _mm256_store_ps(scale_min + 8, _mm256_mul_ps(u8_to_ps(_mm_srli_si128(raw, 8)), _mm256_set1_ps(-minimum)));
}

static float dot_decoded(const float* decoded, const float* input) noexcept
{
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    for (uint32_t offset = 0; offset < qnk_block_elements; offset += 32)
    {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(decoded + offset), _mm256_loadu_ps(input + offset), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(decoded + offset + 8), _mm256_loadu_ps(input + offset + 8), sum1);
        sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(decoded + offset + 16), _mm256_loadu_ps(input + offset + 16), sum2);
        sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(decoded + offset + 24), _mm256_loadu_ps(input + offset + 24), sum3);
    }
    return horizontal_sum(_mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3)));
}

static float dot_affine_u8x8(__m128i values, float scale, float minimum, const float* input) noexcept
{
    const __m256 scaled = _mm256_fmadd_ps(u8_to_ps(values), _mm256_set1_ps(scale), _mm256_set1_ps(-minimum));
    return horizontal_sum(_mm256_mul_ps(scaled, _mm256_loadu_ps(input)));
}

static float dot_affine_i8x8(__m128i values, float scale, float minimum, const float* input) noexcept
{
    const __m256 scaled = _mm256_fmadd_ps(i8_to_ps(values), _mm256_set1_ps(scale), _mm256_set1_ps(-minimum));
    return horizontal_sum(_mm256_mul_ps(scaled, _mm256_loadu_ps(input)));
}

static float dot_q6_u8x8(__m128i values, const float* input) noexcept
{
    const __m256i signed_values = _mm256_sub_epi32(_mm256_cvtepu8_epi32(values), _mm256_set1_epi32(32));
    return horizontal_sum(_mm256_mul_ps(_mm256_cvtepi32_ps(signed_values), _mm256_loadu_ps(input)));
}

static __m128i q5_values(__m128i low_bits, __m128i high_bits, uint8_t mask) noexcept
{
    const __m128i low_nibbles = lo4(low_bits);
    const __m128i selected = _mm_and_si128(high_bits, _mm_set1_epi8(static_cast<char>(mask)));
    const __m128i is_zero = _mm_cmpeq_epi8(selected, _mm_setzero_si128());
    return _mm_add_epi8(low_nibbles, _mm_andnot_si128(is_zero, _mm_set1_epi8(16)));
}

static __m128i q6_values(__m128i low_bits, __m128i high_bits, int low_shift, int high_shift) noexcept
{
    const __m128i low = _mm_and_si128(low_shift == 0 ? low_bits : _mm_srli_epi16(low_bits, low_shift),
                                      _mm_set1_epi8(0x0f));
    const __m128i mask = _mm_set1_epi8(static_cast<char>(0x03u << high_shift));
    const __m128i high = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_and_si128(high_bits, mask), high_shift),
                                                      _mm_set1_epi8(3)),
                                        4);
    return _mm_or_si128(low, high);
}

static __m128i q2_values(__m128i encoded, int shift) noexcept
{
    const __m128i mask = _mm_set1_epi8(static_cast<char>(0x03u << shift));
    return _mm_and_si128(_mm_srli_epi16(_mm_and_si128(encoded, mask), shift), _mm_set1_epi8(3));
}

static __m128i q3_values(__m128i encoded, __m128i high_bits, int shift, uint8_t mask) noexcept
{
    const __m128i values = q2_values(encoded, shift);
    const __m128i is_zero = _mm_cmpeq_epi8(_mm_and_si128(high_bits, _mm_set1_epi8(static_cast<char>(mask))),
                                           _mm_setzero_si128());
    return _mm_sub_epi8(values, _mm_and_si128(is_zero, _mm_set1_epi8(4)));
}

static float dot_q2_block(const uint8_t* block, const float* input) noexcept
{
    const float d = load_f16(block + 80);
    const float minimum = load_f16(block + 82);
    const uint8_t* scales = block;
    const uint8_t* values = block + 16;
    float sum = 0.0f;
    int scale_index = 0;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* half_values = values + half * 32;
        const uint32_t input_half_offset = half * 128;
        for (uint32_t group = 0; group < 4; ++group)
        {
            const uint8_t first_sm = scales[scale_index++];
            const float first_scale = d * static_cast<float>(first_sm & 0x0f);
            const float first_min = minimum * static_cast<float>(first_sm >> 4);
            const uint8_t second_sm = scales[scale_index++];
            const float second_scale = d * static_cast<float>(second_sm & 0x0f);
            const float second_min = minimum * static_cast<float>(second_sm >> 4);
            const int shift = static_cast<int>(group * 2);
            const float* first_input = input + input_half_offset + group * 32;
            const float* second_input = first_input + 16;
            for (uint32_t lane = 0; lane < 16; lane += 8)
            {
                sum += dot_affine_u8x8(q2_values(load_u8x8(half_values + lane), shift),
                                       first_scale, first_min, first_input + lane);
                sum += dot_affine_u8x8(q2_values(load_u8x8(half_values + 16 + lane), shift),
                                       second_scale, second_min, second_input + lane);
            }
        }
    }
    return sum;
}

static float dot_q3_block(const uint8_t* block, const float* input) noexcept
{
    int8_t scales[16] = {};
    qnk_x86_unpack_k3_scales(block + 96, scales);
    const float d = load_f16(block + 108);
    const uint8_t* values = block + 32;
    const uint8_t* high_bits = block;
    float sum = 0.0f;
    int scale_index = 0;
    uint8_t mask = 1;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* half_values = values + half * 32;
        const uint32_t input_half_offset = half * 128;
        for (uint32_t group = 0; group < 4; ++group)
        {
            const float first_scale = d * static_cast<float>(scales[scale_index++] - 32);
            const float second_scale = d * static_cast<float>(scales[scale_index++] - 32);
            const int shift = static_cast<int>(group * 2);
            const float* first_input = input + input_half_offset + group * 32;
            const float* second_input = first_input + 16;
            for (uint32_t lane = 0; lane < 16; lane += 8)
            {
                sum += dot_affine_i8x8(q3_values(load_u8x8(half_values + lane), load_u8x8(high_bits + lane), shift, mask),
                                       first_scale, 0.0f, first_input + lane);
                sum += dot_affine_i8x8(q3_values(load_u8x8(half_values + 16 + lane), load_u8x8(high_bits + 16 + lane), shift, mask),
                                       second_scale, 0.0f, second_input + lane);
            }
            mask = static_cast<uint8_t>(mask << 1);
        }
    }
    return sum;
}

static float dot_q4_block(const uint8_t* block, const float* input) noexcept
{
    const float d = load_f16(block);
    const float minimum = load_f16(block + 2);
    alignas(32) float scale_min[16];
    unpack_k4_scale_min_f32(block + 4, d, minimum, scale_min);
    const uint8_t* values = block + 16;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (uint32_t chunk = 0; chunk < 4; ++chunk)
    {
        const __m128i first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + chunk * 32));
        const __m128i second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + chunk * 32 + 16));
        const __m128i first_low = lo4(first);
        const __m128i second_low = lo4(second);
        const __m128i first_high = hi4(first);
        const __m128i second_high = hi4(second);
        const __m256 scale_low = _mm256_set1_ps(scale_min[chunk * 2]);
        const __m256 off_low = _mm256_set1_ps(scale_min[chunk * 2 + 8]);
        const __m256 scale_high = _mm256_set1_ps(scale_min[chunk * 2 + 1]);
        const __m256 off_high = _mm256_set1_ps(scale_min[chunk * 2 + 9]);
        const float* ci = input + static_cast<size_t>(chunk) * 64;
        acc0 = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(first_low), scale_low, off_low), _mm256_loadu_ps(ci), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(_mm_srli_si128(first_low, 8)), scale_low, off_low), _mm256_loadu_ps(ci + 8), acc1);
        acc0 = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(second_low), scale_low, off_low), _mm256_loadu_ps(ci + 16), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(_mm_srli_si128(second_low, 8)), scale_low, off_low), _mm256_loadu_ps(ci + 24), acc1);
        acc0 = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(first_high), scale_high, off_high), _mm256_loadu_ps(ci + 32), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(_mm_srli_si128(first_high, 8)), scale_high, off_high), _mm256_loadu_ps(ci + 40), acc1);
        acc0 = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(second_high), scale_high, off_high), _mm256_loadu_ps(ci + 48), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(_mm_srli_si128(second_high, 8)), scale_high, off_high), _mm256_loadu_ps(ci + 56), acc1);
    }
    return horizontal_sum(_mm256_add_ps(acc0, acc1));
}

static float dot_q5_block(const uint8_t* block, const float* input) noexcept
{
    const float d = load_f16(block);
    const float minimum = load_f16(block + 2);
    const uint8_t* scales = block + 4;
    const uint8_t* high_bits = block + 16;
    const uint8_t* values = block + 48;
    float sum = 0.0f;
    uint8_t first_mask = 1;
    uint8_t second_mask = 2;
    for (uint32_t chunk = 0; chunk < 4; ++chunk)
    {
        uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
        get_scale_min_k4(static_cast<int>(chunk * 2), scales, s0, m0);
        get_scale_min_k4(static_cast<int>(chunk * 2 + 1), scales, s1, m1);
        const float first_scale = d * static_cast<float>(s0);
        const float first_min = minimum * static_cast<float>(m0);
        const float second_scale = d * static_cast<float>(s1);
        const float second_min = minimum * static_cast<float>(m1);
        const uint32_t input_offset = chunk * 64;
        for (uint32_t lane = 0; lane < 32; lane += 8)
        {
            const __m128i encoded = load_u8x8(values + chunk * 32 + lane);
            const __m128i high = load_u8x8(high_bits + lane);
            const float* first_input = input + input_offset + lane;
            sum += dot_affine_u8x8(q5_values(encoded, high, first_mask), first_scale, first_min, first_input);
            sum += dot_affine_u8x8(q5_values(_mm_srli_epi16(encoded, 4), high, second_mask),
                                   second_scale, second_min, first_input + 32);
        }
        first_mask = static_cast<uint8_t>(first_mask << 2);
        second_mask = static_cast<uint8_t>(second_mask << 2);
    }
    return sum;
}

static float dot_q6_block(const uint8_t* block, const float* input) noexcept
{
    const float d = load_f16(block + 208);
    float sum = 0.0f;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* low_bits = block + half * 64;
        const uint8_t* high_bits = block + 128 + half * 32;
        const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192 + half * 8);
        const float* input_half = input + half * 128;
        for (uint32_t lane = 0; lane < 32; lane += 8)
        {
            const __m128i high = load_u8x8(high_bits + lane);
            const __m128i first_low = load_u8x8(low_bits + lane);
            const __m128i second_low = load_u8x8(low_bits + 32 + lane);
            const float* first_input = input_half + lane;
            sum += d * static_cast<float>(scales[lane / 16]) * dot_q6_u8x8(q6_values(first_low, high, 0, 0), first_input);
            sum += d * static_cast<float>(scales[lane / 16 + 2]) * dot_q6_u8x8(q6_values(second_low, high, 0, 2), first_input + 32);
            sum += d * static_cast<float>(scales[lane / 16 + 4]) * dot_q6_u8x8(q6_values(first_low, high, 4, 4), first_input + 64);
            sum += d * static_cast<float>(scales[lane / 16 + 6]) * dot_q6_u8x8(q6_values(second_low, high, 4, 6), first_input + 96);
        }
    }
    return sum;
}

static float dot_q8_block(const uint8_t* block, const float* input) noexcept
{
    float scale = 0.0f;
    std::memcpy(&scale, block, sizeof(scale));
    const uint8_t* values = block + 4;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    for (uint32_t lane = 0; lane < qnk_block_elements; lane += 32)
    {
        sum0 = _mm256_fmadd_ps(i8_to_ps(load_u8x8(values + lane)), _mm256_loadu_ps(input + lane), sum0);
        sum1 = _mm256_fmadd_ps(i8_to_ps(load_u8x8(values + lane + 8)), _mm256_loadu_ps(input + lane + 8), sum1);
        sum2 = _mm256_fmadd_ps(i8_to_ps(load_u8x8(values + lane + 16)), _mm256_loadu_ps(input + lane + 16), sum2);
        sum3 = _mm256_fmadd_ps(i8_to_ps(load_u8x8(values + lane + 24)), _mm256_loadu_ps(input + lane + 24), sum3);
    }
    return scale * horizontal_sum(_mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3)));
}

static __m256i nvfp4_expand_codes(const __m128i table, const uint8_t* encoded, uint32_t half) noexcept
{
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(encoded + 4 + half * 16));
    const __m128i low_nibbles = lo4(packed);
    const __m128i high_nibbles = hi4(packed);
    const __m128i first = _mm_shuffle_epi8(table, _mm_unpacklo_epi64(low_nibbles, high_nibbles));
    const __m128i second = _mm_shuffle_epi8(table, _mm_unpackhi_epi64(low_nibbles, high_nibbles));
    return _mm256_set_m128i(second, first);
}

static float dot_q4_32(const uint8_t* block, bool affine, const float* input) noexcept
{
    const float scale = load_f16(block);
    const float minimum = affine ? load_f16(block + 2) : 0.0f;
    const uint8_t* values = block + (affine ? 4 : 2);
    const __m256 scale_vec = _mm256_set1_ps(scale);
    const __m256 offset = _mm256_set1_ps(affine ? minimum : -8.0f * scale);
    __m256 low_acc = _mm256_setzero_ps();
    __m256 high_acc = _mm256_setzero_ps();
    for (uint32_t index = 0; index < 16; index += 8)
    {
        const __m128i packed = load_u8x8(values + index);
        low_acc = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(lo4(packed)), scale_vec, offset),
                                  _mm256_loadu_ps(input + index), low_acc);
        high_acc = _mm256_fmadd_ps(_mm256_fmadd_ps(u8_to_ps(hi4(packed)), scale_vec, offset),
                                   _mm256_loadu_ps(input + index + 16), high_acc);
    }
    return horizontal_sum(_mm256_add_ps(low_acc, high_acc));
}

static float dot_q5_32(const uint8_t* block, bool affine, const float* input) noexcept
{
    const float scale = load_f16(block);
    const float minimum = affine ? load_f16(block + 2) : 0.0f;
    const uint8_t* high_bits = block + (affine ? 4 : 2);
    const uint8_t* values = block + (affine ? 8 : 6);
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256 scale_vec = _mm256_set1_ps(scale);
    const __m256 offset = _mm256_set1_ps(affine ? minimum : -16.0f * scale);
    __m256 low_acc = _mm256_setzero_ps();
    __m256 high_acc = _mm256_setzero_ps();
    for (uint32_t index = 0; index < 16; index += 8)
    {
        const uint32_t group = index / 8;
        const __m128i packed = load_u8x8(values + index);
        const __m256i low_high = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(high_bits[group]), lanes), one);
        const __m256i high_high = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(high_bits[group + 2]), lanes), one);
        const __m256i low_vals = _mm256_or_si256(_mm256_cvtepu8_epi32(lo4(packed)), _mm256_slli_epi32(low_high, 4));
        const __m256i high_vals = _mm256_or_si256(_mm256_cvtepu8_epi32(hi4(packed)), _mm256_slli_epi32(high_high, 4));
        low_acc = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_cvtepi32_ps(low_vals), scale_vec, offset),
                                  _mm256_loadu_ps(input + index), low_acc);
        high_acc = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_cvtepi32_ps(high_vals), scale_vec, offset),
                                   _mm256_loadu_ps(input + index + 16), high_acc);
    }
    return horizontal_sum(_mm256_add_ps(low_acc, high_acc));
}

static float dot_q8_32(const uint8_t* block, const int8_t* table, const float* input) noexcept
{
    const float scale = load_f16(block);
    __m256 acc0, acc1, acc2, acc3;
    if (table)
    {
        const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(table));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2));
        const __m128i low = _mm_shuffle_epi8(codes, lo4(packed));
        const __m128i high = _mm_shuffle_epi8(codes, hi4(packed));
        acc0 = _mm256_mul_ps(i8_to_ps(low), _mm256_loadu_ps(input));
        acc1 = _mm256_mul_ps(i8_to_ps(_mm_srli_si128(low, 8)), _mm256_loadu_ps(input + 8));
        acc2 = _mm256_mul_ps(i8_to_ps(high), _mm256_loadu_ps(input + 16));
        acc3 = _mm256_mul_ps(i8_to_ps(_mm_srli_si128(high, 8)), _mm256_loadu_ps(input + 24));
    }
    else
    {
        acc0 = _mm256_mul_ps(i8_to_ps(load_u8x8(block + 2)), _mm256_loadu_ps(input));
        acc1 = _mm256_mul_ps(i8_to_ps(load_u8x8(block + 10)), _mm256_loadu_ps(input + 8));
        acc2 = _mm256_mul_ps(i8_to_ps(load_u8x8(block + 18)), _mm256_loadu_ps(input + 16));
        acc3 = _mm256_mul_ps(i8_to_ps(load_u8x8(block + 26)), _mm256_loadu_ps(input + 24));
    }
    return scale * horizontal_sum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

void avx2_qnk_deq32(DType dtype, const uint8_t* block, float* output) noexcept
{
    if (!block || !output)
        return;
    switch (dtype)
    {
    case DType::Q4_0:
    case DType::Q4_1:
    {
        const bool affine = dtype == DType::Q4_1;
        const float scale = load_f16(block);
        const float minimum = affine ? load_f16(block + 2) : 0.0f;
        const uint8_t* values = block + (affine ? 4 : 2);
        const __m256 scale_vec = _mm256_set1_ps(scale);
        const __m256 offset = _mm256_set1_ps(affine ? minimum : -8.0f * scale);
        for (uint32_t index = 0; index < 16; index += 8)
        {
            const __m128i packed = load_u8x8(values + index);
            _mm256_storeu_ps(output + index, _mm256_fmadd_ps(u8_to_ps(lo4(packed)), scale_vec, offset));
            _mm256_storeu_ps(output + index + 16, _mm256_fmadd_ps(u8_to_ps(hi4(packed)), scale_vec, offset));
        }
        return;
    }
    case DType::Q5_0:
    {
        const float scale = load_f16(block);
        const uint8_t* high_bits = block + 2;
        const uint8_t* values = block + 6;
        const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i one = _mm256_set1_epi32(1);
        const __m256 scale_vec = _mm256_set1_ps(scale);
        const __m256 offset = _mm256_set1_ps(-16.0f * scale);
        for (uint32_t index = 0; index < 16; index += 8)
        {
            const uint32_t group = index / 8;
            const __m128i packed = load_u8x8(values + index);
            const __m256i low_high = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(high_bits[group]), lanes), one);
            const __m256i high_high = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(high_bits[group + 2]), lanes), one);
            const __m256i low_vals = _mm256_or_si256(_mm256_cvtepu8_epi32(lo4(packed)), _mm256_slli_epi32(low_high, 4));
            const __m256i high_vals = _mm256_or_si256(_mm256_cvtepu8_epi32(hi4(packed)), _mm256_slli_epi32(high_high, 4));
            _mm256_storeu_ps(output + index, _mm256_fmadd_ps(_mm256_cvtepi32_ps(low_vals), scale_vec, offset));
            _mm256_storeu_ps(output + index + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(high_vals), scale_vec, offset));
        }
        return;
    }
    case DType::Q5_1:
    {
        const float scale = load_f16(block);
        const float minimum = load_f16(block + 2);
        const uint8_t* high_bits = block + 4;
        const uint8_t* values = block + 8;
        const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i one = _mm256_set1_epi32(1);
        const __m256 scale_vec = _mm256_set1_ps(scale);
        const __m256 minimum_vec = _mm256_set1_ps(minimum);
        for (uint32_t group = 0; group < 4; ++group)
        {
            const __m128i packed = load_u8x8(values + (group % 2) * 8);
            const __m128i nibbles = _mm_and_si128(group < 2 ? packed : _mm_srli_epi16(packed, 4), _mm_set1_epi8(0x0f));
            const __m256i upper = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(high_bits[group]), lanes), one);
            const __m256i decoded = _mm256_or_si256(_mm256_cvtepu8_epi32(nibbles), _mm256_slli_epi32(upper, 4));
            _mm256_storeu_ps(output + group * 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(decoded), scale_vec, minimum_vec));
        }
        return;
    }
    case DType::Q8_0:
    {
        const __m256 scale_vec = _mm256_set1_ps(load_f16(block));
        for (uint32_t index = 0; index < 32; index += 8)
            _mm256_storeu_ps(output + index, _mm256_mul_ps(i8_to_ps(load_u8x8(block + 2 + index)), scale_vec));
        return;
    }
    case DType::IQ4NL:
    {
        const __m256 scale_vec = _mm256_set1_ps(load_f16(block));
        const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_nl_values));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2));
        const __m128i low = _mm_shuffle_epi8(table, lo4(packed));
        const __m128i high = _mm_shuffle_epi8(table, hi4(packed));
        _mm256_storeu_ps(output, _mm256_mul_ps(i8_to_ps(low), scale_vec));
        _mm256_storeu_ps(output + 8, _mm256_mul_ps(i8_to_ps(_mm_srli_si128(low, 8)), scale_vec));
        _mm256_storeu_ps(output + 16, _mm256_mul_ps(i8_to_ps(high), scale_vec));
        _mm256_storeu_ps(output + 24, _mm256_mul_ps(i8_to_ps(_mm_srli_si128(high, 8)), scale_vec));
        return;
    }
    case DType::NvFp4:
    {
        const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nvfp4_values));
        for (uint32_t half = 0; half < 2; ++half)
        {
            const __m256i codes = nvfp4_expand_codes(table, block, half);
            const __m128i low = _mm256_castsi256_si128(codes);
            const __m128i high = _mm256_extracti128_si256(codes, 1);
            const __m256 scale_first = _mm256_set1_ps(qnk_x86_ue4m3_to_f32(block[half * 2]));
            const __m256 scale_second = _mm256_set1_ps(qnk_x86_ue4m3_to_f32(block[half * 2 + 1]));
            float* destination = output + half * 32;
            _mm256_storeu_ps(destination, _mm256_mul_ps(i8_to_ps(low), scale_first));
            _mm256_storeu_ps(destination + 8, _mm256_mul_ps(i8_to_ps(_mm_srli_si128(low, 8)), scale_first));
            _mm256_storeu_ps(destination + 16, _mm256_mul_ps(i8_to_ps(high), scale_second));
            _mm256_storeu_ps(destination + 24, _mm256_mul_ps(i8_to_ps(_mm_srli_si128(high, 8)), scale_second));
        }
        return;
    }
    default:
        return;
    }
}

float avx2_qnk_dot_row(DType dtype,
                       const uint8_t* weights,
                       size_t block_stride,
                       uint32_t block_count,
                       const float* input) noexcept
{
    if (!weights || !input || block_count == 0)
        return 0.0f;
    float sum = 0.0f;
    switch (dtype)
    {
    case DType::Q4_0:
        NCNN_MOE_DOT32_LOOP(dot_q4_32(weights + static_cast<size_t>(block) * block_stride, false, input + static_cast<size_t>(block) * 32));
    case DType::Q4_1:
        NCNN_MOE_DOT32_LOOP(dot_q4_32(weights + static_cast<size_t>(block) * block_stride, true, input + static_cast<size_t>(block) * 32));
    case DType::Q5_0:
        NCNN_MOE_DOT32_LOOP(dot_q5_32(weights + static_cast<size_t>(block) * block_stride, false, input + static_cast<size_t>(block) * 32));
    case DType::Q5_1:
        NCNN_MOE_DOT32_LOOP(dot_q5_32(weights + static_cast<size_t>(block) * block_stride, true, input + static_cast<size_t>(block) * 32));
    case DType::Q8_0:
        NCNN_MOE_DOT32_LOOP(dot_q8_32(weights + static_cast<size_t>(block) * block_stride, nullptr, input + static_cast<size_t>(block) * 32));
    case DType::IQ4NL:
        NCNN_MOE_DOT32_LOOP(dot_q8_32(weights + static_cast<size_t>(block) * block_stride, iq4_nl_values, input + static_cast<size_t>(block) * 32));
    default:
        return 0.0f;
    }
}

// Quantizes 16 floats in [src, src+16) into 16 int8 bytes at dst and returns their sum.
static inline int32_t quant_16_i8(const float* src, int8_t* dst, __m256 inv_scale, __m256 lower, __m256 upper, __m128i ones16) noexcept
{
    const __m256 n0 = _mm256_max_ps(lower, _mm256_min_ps(upper, _mm256_mul_ps(_mm256_loadu_ps(src), inv_scale)));
    const __m256 n1 = _mm256_max_ps(lower, _mm256_min_ps(upper, _mm256_mul_ps(_mm256_loadu_ps(src + 8), inv_scale)));
    const __m256i v0 = _mm256_cvtps_epi32(n0);
    const __m256i v1 = _mm256_cvtps_epi32(n1);
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packs_epi16(p0, p1));
    const __m128i s32 = _mm_add_epi32(_mm_madd_epi16(p0, ones16), _mm_madd_epi16(p1, ones16));
    const __m128i shuf = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(_mm_add_epi32(shuf, _mm_shuffle_epi32(shuf, _MM_SHUFFLE(2, 3, 0, 1))));
}

void avx2_qnk_q8_quant(const float* source,
                       int8_t* values,
                       float* scales,
                       int32_t* sums,
                       uint32_t columns) noexcept
{
    if (!source || !values || !scales || !sums || columns == 0 || columns % 32 != 0)
        return;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 lower = _mm256_set1_ps(-127.0f);
    const __m256 upper = _mm256_set1_ps(127.0f);
    const __m128i ones16 = _mm_set1_epi16(1);
    const uint32_t block_count = columns / 32;
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const float* block_source = source + static_cast<size_t>(block) * 32;
        __m256 maximum_values = _mm256_setzero_ps();
        for (uint32_t index = 0; index < 32; index += 8)
            maximum_values = _mm256_max_ps(maximum_values, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(block_source + index)));
        const float maximum = horizontal_max(maximum_values);
        const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        scales[block] = scale;
        const __m256 inv_scale = _mm256_set1_ps(1.0f / scale);
        int8_t* dst = values + static_cast<size_t>(block) * 32;
        int32_t block_sum = quant_16_i8(block_source, dst, inv_scale, lower, upper, ones16);
        block_sum += quant_16_i8(block_source + 16, dst + 16, inv_scale, lower, upper, ones16);
        sums[block] = block_sum;
    }
}

static __m128i expand_q5_high_bits(uint8_t group) noexcept
{
    const __m128i lanes = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m128i hit = _mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8(static_cast<char>(group)), lanes), lanes);
    return _mm_and_si128(hit, _mm_set1_epi8(16));
}

struct QnKQ8BlockCodes
{
    __m128i first;
    __m128i second;
    __m128i sign_first;
    __m128i sign_second;
    float scale;
    float additive;
    float bias;
};

static inline void decode_q4_q8(const uint8_t* encoded, bool affine, QnKQ8BlockCodes& codes) noexcept
{
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(encoded + (affine ? 4 : 2)));
    codes.first = lo4(packed);
    codes.second = hi4(packed);
    codes.scale = load_f16(encoded);
    codes.additive = affine ? load_f16(encoded + 2) : 0.0f;
    codes.bias = affine ? 0.0f : 8.0f;
}

static inline void decode_q5_q8(const uint8_t* encoded, bool affine, QnKQ8BlockCodes& codes) noexcept
{
    const uint8_t* high_bytes = encoded + (affine ? 4 : 2);
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(encoded + (affine ? 8 : 6)));
    codes.first = _mm_or_si128(lo4(packed), _mm_unpacklo_epi64(expand_q5_high_bits(high_bytes[0]), expand_q5_high_bits(high_bytes[1])));
    codes.second = _mm_or_si128(hi4(packed), _mm_unpacklo_epi64(expand_q5_high_bits(high_bytes[2]), expand_q5_high_bits(high_bytes[3])));
    codes.scale = load_f16(encoded);
    codes.additive = affine ? load_f16(encoded + 2) : 0.0f;
    codes.bias = affine ? 0.0f : 16.0f;
}

static inline void decode_q8_0_q8(const uint8_t* encoded, QnKQ8BlockCodes& codes) noexcept
{
    const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(encoded + 2));
    const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(encoded + 18));
    codes.first = _mm_sign_epi8(w0, w0);
    codes.second = _mm_sign_epi8(w1, w1);
    codes.sign_first = w0;
    codes.sign_second = w1;
    codes.scale = load_f16(encoded);
    codes.additive = 0.0f;
    codes.bias = 0.0f;
}

static inline void decode_iq4nl_q8(const uint8_t* encoded, __m128i iq4_table, QnKQ8BlockCodes& codes) noexcept
{
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(encoded + 2));
    const __m128i v0 = _mm_shuffle_epi8(iq4_table, lo4(packed));
    const __m128i v1 = _mm_shuffle_epi8(iq4_table, hi4(packed));
    codes.first = _mm_sign_epi8(v0, v0);
    codes.second = _mm_sign_epi8(v1, v1);
    codes.sign_first = v0;
    codes.sign_second = v1;
    codes.scale = load_f16(encoded);
    codes.additive = 0.0f;
    codes.bias = 0.0f;
}

static float avx2_nvfp4_q8_row(const uint8_t* weights,
                               size_t block_stride,
                               uint32_t block_count,
                               const int8_t* input,
                               const float* input_scales) noexcept
{
    const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nvfp4_values));
    const __m128i unit = _mm_set1_epi16(1);
    __m256 accumulator = _mm256_setzero_ps();
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const uint8_t* encoded = weights + static_cast<size_t>(block) * block_stride;
        const int8_t* block_input = input + static_cast<size_t>(block) * 64;
        for (uint32_t half = 0; half < 2; ++half)
        {
            const __m256i codes = nvfp4_expand_codes(table, encoded, half);
            const __m256i activations = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_input + half * 32));
            const __m256i pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(codes, codes),
                                                       _mm256_sign_epi8(activations, codes));
            const __m256i products = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            const float input_scale = input_scales[static_cast<size_t>(block) * 2 + half];
            const float scale_first = qnk_x86_ue4m3_to_f32(encoded[half * 2]) * input_scale;
            const float scale_second = qnk_x86_ue4m3_to_f32(encoded[half * 2 + 1]) * input_scale;
            const __m256 scales = _mm256_set_m128(_mm_set1_ps(scale_second), _mm_set1_ps(scale_first));
            accumulator = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(products), accumulator);
        }
    }
    (void)unit;
    return horizontal_sum(accumulator);
}

float avx2_qnk_q8_row(DType dtype,
                      const uint8_t* weights,
                      size_t block_stride,
                      uint32_t block_count,
                      const int8_t* input,
                      const float* input_scales,
                      const int32_t* input_sums) noexcept
{
    if (!weights || !input || !input_scales || !input_sums || block_count == 0)
        return 0.0f;
    if (dtype == DType::NvFp4)
        return avx2_nvfp4_q8_row(weights, block_stride, block_count, input, input_scales);

    const __m128i iq4_table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_nl_values));
    __m256 accumulator = _mm256_setzero_ps();
    float correction = 0.0f;

    switch (dtype)
    {
    case DType::Q4_0: NCNN_MOE_Q8_ROW_LOOP(decode_q4_q8(encoded, false, codes), false);
    case DType::Q4_1: NCNN_MOE_Q8_ROW_LOOP(decode_q4_q8(encoded, true, codes), false);
    case DType::Q5_0: NCNN_MOE_Q8_ROW_LOOP(decode_q5_q8(encoded, false, codes), false);
    case DType::Q5_1: NCNN_MOE_Q8_ROW_LOOP(decode_q5_q8(encoded, true, codes), false);
    case DType::Q8_0: NCNN_MOE_Q8_ROW_LOOP(decode_q8_0_q8(encoded, codes), true);
    case DType::IQ4NL: NCNN_MOE_Q8_ROW_LOOP(decode_iq4nl_q8(encoded, iq4_table, codes), true);
    default: return 0.0f;
    }
}

void avx2_qnk_q8_row_multi(DType dtype,
                           const uint8_t* weights,
                           size_t block_stride,
                           uint32_t block_count,
                           const int8_t* const* input_rows,
                           const float* input_scales,
                           const int32_t* input_sums,
                           size_t token_count,
                           float* output,
                           size_t output_stride) noexcept
{
    if (!weights || !input_rows || !input_scales || !input_sums || !output
        || block_count == 0 || token_count == 0 || token_count > 4)
    {
        return;
    }
    const __m128i iq4_table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_nl_values));
    __m256 accumulators[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps()};
    float corrections[4] = {};

    if (dtype == DType::NvFp4)
    {
        const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nvfp4_values));
        for (uint32_t block = 0; block < block_count; ++block)
        {
            const uint8_t* encoded = weights + static_cast<size_t>(block) * block_stride;
            for (uint32_t half = 0; half < 2; ++half)
            {
                const __m256i codes = nvfp4_expand_codes(table, encoded, half);
                const __m256i absolute = _mm256_sign_epi8(codes, codes);
                const float w_scale0 = qnk_x86_ue4m3_to_f32(encoded[half * 2]);
                const float w_scale1 = qnk_x86_ue4m3_to_f32(encoded[half * 2 + 1]);
                for (size_t token = 0; token < token_count; ++token)
                {
                    const int8_t* block_input = input_rows[token] + static_cast<size_t>(block) * 64 + half * 32;
                    const __m256i activations = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_input));
                    const __m256i pairs = _mm256_maddubs_epi16(absolute, _mm256_sign_epi8(activations, codes));
                    const __m256i products = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                    const float input_scale = input_scales[token * static_cast<size_t>(block_count) * 2
                                                           + static_cast<size_t>(block) * 2 + half];
                    const __m256 scales = _mm256_set_m128(_mm_set1_ps(w_scale1 * input_scale),
                                                          _mm_set1_ps(w_scale0 * input_scale));
                    accumulators[token] = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(products), accumulators[token]);
                }
            }
        }
        for (size_t token = 0; token < token_count; ++token)
            output[token * output_stride] = horizontal_sum(accumulators[token]);
        return;
    }

    switch (dtype)
    {
    case DType::Q4_0: NCNN_MOE_Q8_MULTI_LOOP(decode_q4_q8(encoded, false, codes), false);
    case DType::Q4_1: NCNN_MOE_Q8_MULTI_LOOP(decode_q4_q8(encoded, true, codes), false);
    case DType::Q5_0: NCNN_MOE_Q8_MULTI_LOOP(decode_q5_q8(encoded, false, codes), false);
    case DType::Q5_1: NCNN_MOE_Q8_MULTI_LOOP(decode_q5_q8(encoded, true, codes), false);
    case DType::Q8_0: NCNN_MOE_Q8_MULTI_LOOP(decode_q8_0_q8(encoded, codes), true);
    case DType::IQ4NL: NCNN_MOE_Q8_MULTI_LOOP(decode_iq4nl_q8(encoded, iq4_table, codes), true);
    default: return;
    }
}

// --- AVX2 256-value K-quant & IQ/TQ dequantization ---------------------------

static void avx2_fma_u8x16(float* destination, __m128i codes, __m256 scale, __m256 offset) noexcept
{
    _mm256_storeu_ps(destination, _mm256_fmadd_ps(u8_to_ps(codes), scale, offset));
    _mm256_storeu_ps(destination + 8, _mm256_fmadd_ps(u8_to_ps(_mm_srli_si128(codes, 8)), scale, offset));
}

static void avx2_scale_i8x16(float* destination, __m128i codes, __m256 scale) noexcept
{
    _mm256_storeu_ps(destination, _mm256_mul_ps(i8_to_ps(codes), scale));
    _mm256_storeu_ps(destination + 8, _mm256_mul_ps(i8_to_ps(_mm_srli_si128(codes, 8)), scale));
}

static void avx2_dequant_q2k(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block + 80);
    const float minimum = load_f16(block + 82);
    const uint8_t* scales = block;
    const uint8_t* qs = block + 16;
    const __m128i two_bit = _mm_set1_epi8(0x03);
    int scale_index = 0;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* values = qs + half * 32;
        const uint32_t output_half = half * 128;
        for (uint32_t group = 0; group < 4; ++group)
        {
            const __m128i shift = _mm_cvtsi32_si128(static_cast<int>(group * 2));
            for (uint32_t side = 0; side < 2; ++side)
            {
                const uint8_t scale_min = scales[scale_index++];
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + side * 16));
                const __m128i codes = _mm_and_si128(_mm_srl_epi16(raw, shift), two_bit);
                avx2_fma_u8x16(output + output_half + group * 32 + side * 16, codes,
                               _mm256_set1_ps(d * static_cast<float>(scale_min & 0x0fu)),
                               _mm256_set1_ps(-minimum * static_cast<float>(scale_min >> 4)));
            }
        }
    }
}

static void avx2_dequant_q3k(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block + 108);
    int8_t unscaled[16];
    qnk_x86_unpack_k3_scales(block + 96, unscaled);
    const uint8_t* high_bits = block;
    const uint8_t* qs = block + 32;
    const __m128i two_bit = _mm_set1_epi8(0x03);
    const __m128i four = _mm_set1_epi8(0x04);
    int scale_index = 0;
    uint32_t mask = 1;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* values = qs + half * 32;
        const uint32_t output_half = half * 128;
        for (uint32_t group = 0; group < 4; ++group)
        {
            const __m128i shift = _mm_cvtsi32_si128(static_cast<int>(group * 2));
            for (uint32_t side = 0; side < 2; ++side)
            {
                const float scale = d * static_cast<float>(unscaled[scale_index++] - 32);
                const __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(high_bits + side * 16));
                const __m128i missing = _mm_cmpeq_epi8(_mm_and_si128(high, _mm_set1_epi8(static_cast<char>(mask))),
                                                       _mm_setzero_si128());
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + side * 16));
                const __m128i codes = _mm_and_si128(_mm_srl_epi16(raw, shift), two_bit);
                avx2_scale_i8x16(output + output_half + group * 32 + side * 16,
                                 _mm_sub_epi8(codes, _mm_and_si128(missing, four)),
                                 _mm256_set1_ps(scale));
            }
            mask <<= 1;
        }
    }
}

static void avx2_dequant_q4k(const uint8_t* block, float* output) noexcept
{
    alignas(32) float scale_min[16];
    unpack_k4_scale_min_f32(block + 4, load_f16(block), load_f16(block + 2), scale_min);
    const uint8_t* qs = block + 16;
    for (uint32_t chunk = 0; chunk < 4; ++chunk)
    {
        const __m128i first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32));
        const __m128i second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32 + 16));
        const __m256 scale_low = _mm256_set1_ps(scale_min[chunk * 2]);
        const __m256 off_low = _mm256_set1_ps(scale_min[chunk * 2 + 8]);
        const __m256 scale_high = _mm256_set1_ps(scale_min[chunk * 2 + 1]);
        const __m256 off_high = _mm256_set1_ps(scale_min[chunk * 2 + 9]);
        float* destination = output + static_cast<size_t>(chunk) * 64;
        avx2_fma_u8x16(destination, lo4(first), scale_low, off_low);
        avx2_fma_u8x16(destination + 16, lo4(second), scale_low, off_low);
        avx2_fma_u8x16(destination + 32, hi4(first), scale_high, off_high);
        avx2_fma_u8x16(destination + 48, hi4(second), scale_high, off_high);
    }
}

static void avx2_dequant_q5k(const uint8_t* block, float* output) noexcept
{
    alignas(32) float scale_min[16];
    unpack_k4_scale_min_f32(block + 4, load_f16(block), load_f16(block + 2), scale_min);
    const uint8_t* high_bits = block + 16;
    const uint8_t* qs = block + 48;
    const __m128i sixteen = _mm_set1_epi8(16);
    const __m128i high_first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(high_bits));
    const __m128i high_second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(high_bits + 16));
    for (uint32_t chunk = 0; chunk < 4; ++chunk)
    {
        const __m128i first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32));
        const __m128i second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32 + 16));
        const char low_mask = static_cast<char>(1u << (chunk * 2));
        const char high_mask = static_cast<char>(2u << (chunk * 2));
        const auto expand = [&](__m128i nibbles, __m128i high, char mask) {
            const __m128i missing = _mm_cmpeq_epi8(_mm_and_si128(high, _mm_set1_epi8(mask)), _mm_setzero_si128());
            return _mm_add_epi8(nibbles, _mm_andnot_si128(missing, sixteen));
        };
        const __m256 scale_low = _mm256_set1_ps(scale_min[chunk * 2]);
        const __m256 off_low = _mm256_set1_ps(scale_min[chunk * 2 + 8]);
        const __m256 scale_high = _mm256_set1_ps(scale_min[chunk * 2 + 1]);
        const __m256 off_high = _mm256_set1_ps(scale_min[chunk * 2 + 9]);
        float* destination = output + static_cast<size_t>(chunk) * 64;
        avx2_fma_u8x16(destination, expand(lo4(first), high_first, low_mask), scale_low, off_low);
        avx2_fma_u8x16(destination + 16, expand(lo4(second), high_second, low_mask), scale_low, off_low);
        avx2_fma_u8x16(destination + 32, expand(hi4(first), high_first, high_mask), scale_high, off_high);
        avx2_fma_u8x16(destination + 48, expand(hi4(second), high_second, high_mask), scale_high, off_high);
    }
}

static void avx2_dequant_q6k(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block + 208);
    const int8_t* packed_scales = reinterpret_cast<const int8_t*>(block + 192);
    alignas(32) float scales[16];
    for (uint32_t index = 0; index < 16; ++index)
        scales[index] = d * static_cast<float>(packed_scales[index]);
    const __m128i two_bit = _mm_set1_epi8(0x03);
    const __m256i thirty_two = _mm256_set1_epi32(32);
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* low_bits = block + half * 64;
        const uint8_t* high_bits = block + 128 + half * 32;
        const uint32_t output_half = half * 128;
        for (uint32_t lane = 0; lane < 32; lane += 16)
        {
            const __m128i low_first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(low_bits + lane));
            const __m128i low_second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(low_bits + lane + 32));
            const __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(high_bits + lane));
            const __m128i first = _mm_or_si128(lo4(low_first), _mm_slli_epi16(_mm_and_si128(high, two_bit), 4));
            const __m128i second = _mm_or_si128(lo4(low_second), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(high, 2), two_bit), 4));
            const __m128i third = _mm_or_si128(hi4(low_first), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(high, 4), two_bit), 4));
            const __m128i fourth = _mm_or_si128(hi4(low_second), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(high, 6), two_bit), 4));
            const uint32_t scale_index = half * 8 + lane / 16;
            float* destination = output + output_half + lane;
            const auto store_plane = [&](float* target, __m128i values, uint32_t index) {
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(values), thirty_two));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(values, 8)), thirty_two));
                const __m256 scale = _mm256_set1_ps(scales[index]);
                _mm256_storeu_ps(target, _mm256_mul_ps(f0, scale));
                _mm256_storeu_ps(target + 8, _mm256_mul_ps(f1, scale));
            };
            store_plane(destination, first, scale_index);
            store_plane(destination + 32, second, scale_index + 2);
            store_plane(destination + 64, third, scale_index + 4);
            store_plane(destination + 96, fourth, scale_index + 6);
        }
    }
}

static void avx2_dequant_q8k(const uint8_t* block, float* output) noexcept
{
    float block_scale = 0.0f;
    std::memcpy(&block_scale, block, sizeof(block_scale));
    const __m256 scale = _mm256_set1_ps(block_scale);
    const uint8_t* values = block + 4;
    for (uint32_t index = 0; index < 256; index += 8)
        _mm256_storeu_ps(output + index, _mm256_mul_ps(i8_to_ps(load_u8x8(values + index)), scale));
}

static void avx2_dequant_iq4xs(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint16_t scales_high = qnk_x86_load_u16(block + 2);
    const uint8_t* scales_low = block + 4;
    const uint8_t* values = block + 8;
    const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_nl_values));
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint32_t packed_scale = ((scales_low[group / 2] >> ((group & 1u) * 4)) & 15u)
                                      | (((scales_high >> (group * 2)) & 3u) << 4);
        const __m256 scale = _mm256_set1_ps(d * static_cast<float>(static_cast<int32_t>(packed_scale) - 32));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + group * 16));
        avx2_scale_i8x16(output + group * 32, _mm_shuffle_epi8(table, lo4(packed)), scale);
        avx2_scale_i8x16(output + group * 32 + 16, _mm_shuffle_epi8(table, hi4(packed)), scale);
    }
}

static __m256 iq_sign_mask8(uint32_t signs) noexcept
{
    const __m256i bits = _mm256_set1_epi32(static_cast<int32_t>(signs));
    const __m256i selected = _mm256_and_si256(_mm256_srlv_epi32(bits, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)),
                                              _mm256_set1_epi32(1));
    return _mm256_castsi256_ps(_mm256_sllv_epi32(selected, _mm256_set1_epi32(31)));
}

static void iq_store_grid8(float* destination, const uint8_t* codes, float scale, uint32_t signs) noexcept
{
    const __m256 values = _mm256_mul_ps(u8_to_ps(load_u8x8(codes)), _mm256_set1_ps(scale));
    _mm256_storeu_ps(destination, _mm256_xor_ps(values, iq_sign_mask8(signs)));
}

static void iq_store_signed8(float* destination, const uint8_t* codes, float scale, float delta) noexcept
{
    const __m256 values = _mm256_add_ps(i8_to_ps(load_u8x8(codes)), _mm256_set1_ps(delta));
    _mm256_storeu_ps(destination, _mm256_mul_ps(values, _mm256_set1_ps(scale)));
}

static void avx2_dequant_iq2_xxs(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint8_t* aux = block + 2 + group * 8;
        const uint32_t scale_signs = qnk_x86_load_u32(aux + 4);
        const float db = d * (0.5f + static_cast<float>(scale_signs >> 28)) * 0.25f;
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint64_t grid = iq2xxs_grid[aux[lane]];
            const uint32_t signs = ksigns_iq2xs[(scale_signs >> (7 * lane)) & 127u];
            iq_store_grid8(destination + lane * 8, reinterpret_cast<const uint8_t*>(&grid), db, signs);
        }
    }
}

static void avx2_dequant_iq2_xs(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* scales = block + 66;
    for (uint32_t group = 0; group < 8; ++group)
    {
        const float db0 = d * (0.5f + static_cast<float>(scales[group] & 0x0fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[group] >> 4)) * 0.25f;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint32_t code = qnk_x86_load_u16(qs + (group * 4 + lane) * 2);
            const uint64_t grid = iq2xs_grid[code & 511u];
            iq_store_grid8(output + group * 32 + lane * 8, reinterpret_cast<const uint8_t*>(&grid),
                           lane < 2 ? db0 : db1, ksigns_iq2xs[code >> 9]);
        }
    }
}

static void avx2_dequant_iq2_s(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* signs = qs + 32;
    const uint8_t* qh = block + 66;
    const uint8_t* scales = block + 74;
    for (uint32_t group = 0; group < 8; ++group)
    {
        const float db0 = d * (0.5f + static_cast<float>(scales[group] & 0x0fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[group] >> 4)) * 0.25f;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint32_t code = qs[lane] | ((static_cast<uint32_t>(qh[group]) << (8 - 2 * lane)) & 0x300u);
            const uint64_t grid = iq2s_grid[code];
            iq_store_grid8(output + group * 32 + lane * 8, reinterpret_cast<const uint8_t*>(&grid),
                           lane < 2 ? db0 : db1, signs[lane]);
        }
        qs += 4;
        signs += 4;
    }
}

static void avx2_dequant_iq3_xxs(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* scales_and_signs = qs + 64;
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint32_t packed = qnk_x86_load_u32(scales_and_signs + group * 4);
        const float db = d * (0.5f + static_cast<float>(packed >> 28)) * 0.5f;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint32_t signs = ksigns_iq2xs[(packed >> (7 * lane)) & 127u];
            const uint64_t codes = static_cast<uint64_t>(iq3xxs_grid[qs[group * 8 + lane * 2]])
                                   | (static_cast<uint64_t>(iq3xxs_grid[qs[group * 8 + lane * 2 + 1]]) << 32);
            iq_store_grid8(output + group * 32 + lane * 8, reinterpret_cast<const uint8_t*>(&codes), db, signs);
        }
    }
}

static void avx2_dequant_iq3_s(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 66;
    const uint8_t* signs = block + 74;
    const uint8_t* scales = block + 106;
    for (uint32_t pair = 0; pair < 4; ++pair)
    {
        const float db0 = d * (1.0f + 2.0f * static_cast<float>(scales[pair] & 0x0fu));
        const float db1 = d * (1.0f + 2.0f * static_cast<float>(scales[pair] >> 4));
        for (uint32_t half = 0; half < 2; ++half)
        {
            const uint8_t high = qh[pair * 2 + half];
            const uint8_t* half_qs = qs + pair * 16 + half * 8;
            const uint8_t* half_signs = signs + pair * 8 + half * 4;
            float* destination = output + (pair * 2 + half) * 32;
            for (uint32_t lane = 0; lane < 4; ++lane)
            {
                const uint32_t first = half_qs[lane * 2] | ((static_cast<uint32_t>(high) << (8 - 2 * lane)) & 0x100u);
                const uint32_t second = half_qs[lane * 2 + 1] | ((static_cast<uint32_t>(high) << (7 - 2 * lane)) & 0x100u);
                const uint64_t codes = static_cast<uint64_t>(iq3s_grid[first])
                                       | (static_cast<uint64_t>(iq3s_grid[second]) << 32);
                iq_store_grid8(destination + lane * 8, reinterpret_cast<const uint8_t*>(&codes),
                               half == 0 ? db0 : db1, half_signs[lane]);
            }
        }
    }
}

static void avx2_dequant_iq1_s(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 34;
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint32_t high = qnk_x86_load_u16(qh + group * 2);
        const float dl = d * (2.0f * static_cast<float>((high >> 12) & 7u) + 1.0f);
        const float delta = (high & 0x8000u) != 0 ? -iq1s_delta : iq1s_delta;
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint32_t code = static_cast<uint32_t>(qs[group * 4 + lane])
                                  | ((static_cast<uint32_t>(high >> (3 * lane)) & 7u) << 8);
            const uint64_t grid = iq1s_grid[code];
            iq_store_signed8(destination + lane * 8, reinterpret_cast<const uint8_t*>(&grid), dl, delta);
        }
    }
}

static void avx2_dequant_iq1_m(const uint8_t* block, float* output) noexcept
{
    const uint8_t* qs = block;
    const uint8_t* qh = block + 32;
    const uint8_t* scales = block + 48;
    const uint32_t scale_bits = (qnk_x86_load_u16(scales) >> 12)
                                | ((qnk_x86_load_u16(scales + 2) >> 8) & 0x00f0u)
                                | ((qnk_x86_load_u16(scales + 4) >> 4) & 0x0f00u)
                                | (qnk_x86_load_u16(scales + 6) & 0xf000u);
    const float d = qnk_x86_f16_to_f32(static_cast<uint16_t>(scale_bits));
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint32_t group_scale = qnk_x86_load_u16(scales + (group / 2) * 2);
        const uint32_t shift = (group % 2) * 6;
        const float dl1 = d * (2.0f * static_cast<float>((group_scale >> shift) & 7u) + 1.0f);
        const float dl2 = d * (2.0f * static_cast<float>((group_scale >> (shift + 3)) & 7u) + 1.0f);
        const uint8_t high0 = qh[group * 2];
        const uint8_t high1 = qh[group * 2 + 1];
        const uint8_t* group_qs = qs + group * 4;
        const uint32_t codes[4] = {
            group_qs[0] | ((static_cast<uint32_t>(high0) << 8) & 0x700u),
            group_qs[1] | ((static_cast<uint32_t>(high0) << 4) & 0x700u),
            group_qs[2] | ((static_cast<uint32_t>(high1) << 8) & 0x700u),
            group_qs[3] | ((static_cast<uint32_t>(high1) << 4) & 0x700u)};
        const float deltas[4] = {
            (high0 & 0x08u) != 0 ? -iq1s_delta : iq1s_delta,
            (high0 & 0x80u) != 0 ? -iq1s_delta : iq1s_delta,
            (high1 & 0x08u) != 0 ? -iq1s_delta : iq1s_delta,
            (high1 & 0x80u) != 0 ? -iq1s_delta : iq1s_delta};
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint64_t grid = iq1s_grid[codes[lane]];
            iq_store_signed8(destination + lane * 8, reinterpret_cast<const uint8_t*>(&grid),
                             lane < 2 ? dl1 : dl2, deltas[lane]);
        }
    }
}

static __m256 iq_ternary_digits8(const uint8_t* source, uint32_t multiplier) noexcept
{
    const __m256i bytes = _mm256_cvtepu8_epi32(load_u8x8(source));
    const __m256i product = _mm256_and_si256(_mm256_mullo_epi32(bytes, _mm256_set1_epi32(static_cast<int>(multiplier))),
                                             _mm256_set1_epi32(0xff));
    const __m256i digit = _mm256_srli_epi32(_mm256_mullo_epi32(product, _mm256_set1_epi32(3)), 8);
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(digit, _mm256_set1_epi32(1)));
}

static void avx2_dequant_tq1_0(const uint8_t* block, float* output) noexcept
{
    static const uint32_t pow3[5] = {1, 3, 9, 27, 81};
    const float d = load_f16(block + 52);
    const __m256 scale = _mm256_set1_ps(d);
    float* destination = output;
    for (uint32_t n = 0; n < 5; ++n)
        for (uint32_t group = 0; group < 4; ++group)
        {
            _mm256_storeu_ps(destination, _mm256_mul_ps(iq_ternary_digits8(block + group * 8, pow3[n]), scale));
            destination += 8;
        }
    for (uint32_t n = 0; n < 5; ++n)
        for (uint32_t group = 0; group < 2; ++group)
        {
            _mm256_storeu_ps(destination, _mm256_mul_ps(iq_ternary_digits8(block + 32 + group * 8, pow3[n]), scale));
            destination += 8;
        }
    for (uint32_t n = 0; n < 4; ++n)
        for (uint32_t index = 0; index < 4; ++index)
        {
            const uint32_t product = static_cast<uint8_t>(block[48 + index] * pow3[n]);
            *destination++ = static_cast<float>(static_cast<int>((product * 3u) >> 8) - 1) * d;
        }
}

static void avx2_dequant_tq2_0(const uint8_t* block, float* output) noexcept
{
    const __m256 scale = _mm256_set1_ps(load_f16(block + 64));
    const __m256i mask = _mm256_set1_epi32(3);
    const __m256i bias = _mm256_set1_epi32(1);
    float* destination = output;
    for (uint32_t chunk = 0; chunk < 2; ++chunk)
        for (uint32_t lane = 0; lane < 4; ++lane)
            for (uint32_t group = 0; group < 4; ++group)
            {
                const __m256i bytes = _mm256_cvtepu8_epi32(load_u8x8(block + chunk * 32 + group * 8));
                const __m256i codes = _mm256_and_si256(_mm256_srlv_epi32(bytes, _mm256_set1_epi32(static_cast<int>(lane * 2))), mask);
                _mm256_storeu_ps(destination, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(codes, bias)), scale));
                destination += 8;
            }
}

bool avx2_qnk_dequantize_block_256(DType dtype, const uint8_t* block, float* output) noexcept
{
    if (block == nullptr || output == nullptr)
        return false;
    switch (dtype)
    {
    case DType::Q2K: avx2_dequant_q2k(block, output); return true;
    case DType::Q3K: avx2_dequant_q3k(block, output); return true;
    case DType::Q4K: avx2_dequant_q4k(block, output); return true;
    case DType::Q5K: avx2_dequant_q5k(block, output); return true;
    case DType::Q6K: avx2_dequant_q6k(block, output); return true;
    case DType::Q8K: avx2_dequant_q8k(block, output); return true;
    case DType::IQ4XS: avx2_dequant_iq4xs(block, output); return true;
    case DType::IQ2XXS: avx2_dequant_iq2_xxs(block, output); return true;
    case DType::IQ2XS: avx2_dequant_iq2_xs(block, output); return true;
    case DType::IQ2S: avx2_dequant_iq2_s(block, output); return true;
    case DType::IQ3XXS: avx2_dequant_iq3_xxs(block, output); return true;
    case DType::IQ3S: avx2_dequant_iq3_s(block, output); return true;
    case DType::IQ1S: avx2_dequant_iq1_s(block, output); return true;
    case DType::IQ1M: avx2_dequant_iq1_m(block, output); return true;
    case DType::TQ1_0: avx2_dequant_tq1_0(block, output); return true;
    case DType::TQ2_0: avx2_dequant_tq2_0(block, output); return true;
    default: return false;
    }
}

static float dot_nvfp4(const uint8_t* block, const float* input) noexcept
{
    const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nvfp4_values));
    __m256 accumulator = _mm256_setzero_ps();
    for (uint32_t half = 0; half < 2; ++half)
    {
        const __m256i codes = nvfp4_expand_codes(table, block, half);
        const __m128i low = _mm256_castsi256_si128(codes);
        const __m128i high = _mm256_extracti128_si256(codes, 1);
        const __m256 s0 = _mm256_set1_ps(qnk_x86_ue4m3_to_f32(block[half * 2]));
        const __m256 s1 = _mm256_set1_ps(qnk_x86_ue4m3_to_f32(block[half * 2 + 1]));
        const float* chunk = input + half * 32;
        accumulator = _mm256_fmadd_ps(_mm256_mul_ps(i8_to_ps(low), s0), _mm256_loadu_ps(chunk), accumulator);
        accumulator = _mm256_fmadd_ps(_mm256_mul_ps(i8_to_ps(_mm_srli_si128(low, 8)), s0), _mm256_loadu_ps(chunk + 8), accumulator);
        accumulator = _mm256_fmadd_ps(_mm256_mul_ps(i8_to_ps(high), s1), _mm256_loadu_ps(chunk + 16), accumulator);
        accumulator = _mm256_fmadd_ps(_mm256_mul_ps(i8_to_ps(_mm_srli_si128(high, 8)), s1), _mm256_loadu_ps(chunk + 24), accumulator);
    }
    return horizontal_sum(accumulator);
}

static float dot_iq4xs(const uint8_t* block, const float* input) noexcept
{
    const float d = load_f16(block);
    const uint16_t scales_high = qnk_x86_load_u16(block + 2);
    const uint8_t* scales_low = block + 4;
    const uint8_t* values = block + 8;
    const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_nl_values));
    __m256 accumulator = _mm256_setzero_ps();
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint32_t packed_scale = ((scales_low[group / 2] >> ((group & 1u) * 4)) & 15u)
                                      | (((scales_high >> (group * 2)) & 3u) << 4);
        const __m256 scale = _mm256_set1_ps(d * static_cast<float>(static_cast<int32_t>(packed_scale) - 32));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + group * 16));
        const __m128i low = _mm_shuffle_epi8(table, lo4(packed));
        const __m128i high = _mm_shuffle_epi8(table, hi4(packed));
        const float* group_input = input + group * 32;
        accumulator = _mm256_fmadd_ps(_mm256_mul_ps(i8_to_ps(low), scale), _mm256_loadu_ps(group_input), accumulator);
        accumulator = _mm256_fmadd_ps(_mm256_mul_ps(i8_to_ps(_mm_srli_si128(low, 8)), scale), _mm256_loadu_ps(group_input + 8), accumulator);
        accumulator = _mm256_fmadd_ps(_mm256_mul_ps(i8_to_ps(high), scale), _mm256_loadu_ps(group_input + 16), accumulator);
        accumulator = _mm256_fmadd_ps(_mm256_mul_ps(i8_to_ps(_mm_srli_si128(high, 8)), scale), _mm256_loadu_ps(group_input + 24), accumulator);
    }
    return horizontal_sum(accumulator);
}

float avx2_qnk_dot_block(DType dtype, const uint8_t* block, const float* input) noexcept
{
    if (!block || !input)
        return 0.0f;
    switch (dtype)
    {
    case DType::Q4_0: return dot_q4_32(block, false, input);
    case DType::Q4_1: return dot_q4_32(block, true, input);
    case DType::Q5_0: return dot_q5_32(block, false, input);
    case DType::Q5_1: return dot_q5_32(block, true, input);
    case DType::Q8_0: return dot_q8_32(block, nullptr, input);
    case DType::IQ4NL: return dot_q8_32(block, iq4_nl_values, input);
    case DType::NvFp4: return dot_nvfp4(block, input);
    case DType::IQ4XS: return dot_iq4xs(block, input);
    case DType::Q2K: return dot_q2_block(block, input);
    case DType::Q3K: return dot_q3_block(block, input);
    case DType::Q4K: return dot_q4_block(block, input);
    case DType::Q5K: return dot_q5_block(block, input);
    case DType::Q6K: return dot_q6_block(block, input);
    case DType::Q8K: return dot_q8_block(block, input);
    default:
    {
        alignas(32) float decoded[qnk_block_elements];
        qnk_dequantize_block(dtype, block, decoded);
        return dot_decoded(decoded, input);
    }
    }
}

// --- AVX2 Q8_K quantization & int8 dots -------------------------------------

static float load_q8k_scale(const uint8_t* q8_block) noexcept
{
    float scale = 0.0f;
    std::memcpy(&scale, q8_block, sizeof(scale));
    return scale;
}

static __m256i k4_scale_shuffle(int scale_index) noexcept
{
    return _mm256_set1_epi16(static_cast<int16_t>((scale_index * 2) | ((scale_index * 2 + 1) << 8)));
}

static __m128i q6_scale_shuffle(int scale_pair) noexcept
{
    const uint64_t low = UINT64_C(0x0101010101010101) * static_cast<uint64_t>(scale_pair * 2);
    const uint64_t high = UINT64_C(0x0101010101010101) * static_cast<uint64_t>(scale_pair * 2 + 1);
    return _mm_set_epi64x(static_cast<int64_t>(high), static_cast<int64_t>(low));
}

static __m256i scale_shuffle_k16(int index) noexcept
{
    static const uint8_t shuffle[128] = {
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
        12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shuffle) + index);
}

static float dot_q4k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float q8_scale = load_q8k_scale(q8);
    const float d = q8_scale * load_f16(block);
    const float dmin = -q8_scale * load_f16(block + 2);
    uint32_t utmp[4] = {};
    qnk_x86_unpack_k4_scales(block + 4, utmp);
    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(utmp)));
    const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + q8k_bsums_offset));
    const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
    const __m128i min_products = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
    const float minimum_correction = dmin * horizontal_sum128(_mm_cvtepi32_ps(min_products));

    const __m128i scales128 = _mm256_extracti128_si256(mins_and_scales, 0);
    const __m256i scales = _mm256_set_m128i(scales128, scales128);
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const uint8_t* codes = block + 16;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t group = 0; group < 4; ++group)
    {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
        codes += 32;
        const __m256i low = _mm256_and_si256(packed, nibble_mask);
        const __m256i high = _mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble_mask);
        const __m256i scale_low = _mm256_shuffle_epi8(scales, k4_scale_shuffle(static_cast<int>(group * 2)));
        const __m256i scale_high = _mm256_shuffle_epi8(scales, k4_scale_shuffle(static_cast<int>(group * 2 + 1)));
        const __m256i q8_low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
        activations += 32;
        const __m256i q8_high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
        activations += 32;
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_madd_epi16(scale_low, _mm256_maddubs_epi16(low, q8_low)),
                                                       _mm256_madd_epi16(scale_high, _mm256_maddubs_epi16(high, q8_high))));
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(sumi)) + minimum_correction;
}

static float dot_q5k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float q8_scale = load_q8k_scale(q8);
    const float d = q8_scale * load_f16(block);
    const float dmin = -q8_scale * load_f16(block + 2);
    uint32_t utmp[4] = {};
    qnk_x86_unpack_k4_scales(block + 4, utmp);
    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(utmp)));
    const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + q8k_bsums_offset));
    const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
    const __m128i min_products = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
    const float minimum_correction = dmin * horizontal_sum128(_mm_cvtepi32_ps(min_products));

    const __m128i scales128 = _mm256_extracti128_si256(mins_and_scales, 0);
    const __m256i scales = _mm256_set_m128i(scales128, scales128);
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i sixteen = _mm256_set1_epi8(16);
    const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 16));
    const uint8_t* codes = block + 48;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i high_mask = _mm256_set1_epi8(1);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t group = 0; group < 4; ++group)
    {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
        codes += 32;
        const __m256i low_codes = _mm256_add_epi8(_mm256_and_si256(packed, nibble_mask),
                                                  _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, high_mask), 2 * static_cast<int>(group)), 4), sixteen));
        high_mask = _mm256_slli_epi16(high_mask, 1);
        const __m256i high_codes = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble_mask),
                                                   _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, high_mask), 2 * static_cast<int>(group) + 1), 4), sixteen));
        high_mask = _mm256_slli_epi16(high_mask, 1);
        const __m256i scale_low = _mm256_shuffle_epi8(scales, k4_scale_shuffle(static_cast<int>(group * 2)));
        const __m256i scale_high = _mm256_shuffle_epi8(scales, k4_scale_shuffle(static_cast<int>(group * 2 + 1)));
        const __m256i q8_low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
        activations += 32;
        const __m256i q8_high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
        activations += 32;
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_madd_epi16(scale_low, _mm256_maddubs_epi16(low_codes, q8_low)),
                                                       _mm256_madd_epi16(scale_high, _mm256_maddubs_epi16(high_codes, q8_high))));
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(sumi)) + minimum_correction;
}

static float dot_q6k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16(block + 208);
    const __m256i low_mask = _mm256_set1_epi8(0x0f);
    const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + q8k_bsums_offset));
    const __m128i scales128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 192));
    const __m256i q8_scale_sub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales128)), 5);
    const uint8_t* low_bits = block;
    const uint8_t* high_bits = block + 128;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    int scale_index = 0;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const __m256i pf = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low_bits));
        const __m256i ps = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low_bits + 32));
        low_bits += 64;
        const __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(high_bits));
        high_bits += 32;
        const __m256i c0 = _mm256_or_si256(_mm256_and_si256(pf, low_mask), _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(3)), 4));
        const __m256i c1 = _mm256_or_si256(_mm256_and_si256(ps, low_mask), _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(12)), 2));
        const __m256i c2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(pf, 4), low_mask), _mm256_and_si256(high, _mm256_set1_epi8(48)));
        const __m256i c3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ps, 4), low_mask),
                                           _mm256_srli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(static_cast<char>(0xc0))), 2));
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 32));
        const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 64));
        const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 96));
        activations += 128;
        const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales128, q6_scale_shuffle(scale_index))), _mm256_maddubs_epi16(c0, q0));
        const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales128, q6_scale_shuffle(scale_index + 1))), _mm256_maddubs_epi16(c1, q1));
        const __m256i p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales128, q6_scale_shuffle(scale_index + 2))), _mm256_maddubs_epi16(c2, q2));
        const __m256i p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales128, q6_scale_shuffle(scale_index + 3))), _mm256_maddubs_epi16(c3, q3));
        scale_index += 4;
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(_mm256_sub_epi32(sumi, q8_scale_sub)));
}

static float dot_q8k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    float weight_scale = 0.0f;
    std::memcpy(&weight_scale, block, sizeof(weight_scale));
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t offset = 0; offset < 256; offset += 32)
    {
        const __m256i weights = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 4 + offset));
        const __m256i inputs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + q8k_values_offset + offset));
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(ones, _mm256_maddubs_epi16(_mm256_sign_epi8(weights, weights),
                                                                                   _mm256_sign_epi8(inputs, weights))));
    }
    return weight_scale * load_q8k_scale(q8) * horizontal_sum(_mm256_cvtepi32_ps(sumi));
}

static float dot_q2k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float q8_scale = load_q8k_scale(q8);
    const float d = q8_scale * load_f16(block + 80);
    const float dmin = -q8_scale * load_f16(block + 82);
    const __m128i four_bit = _mm_set1_epi8(0x0f);
    const __m128i sm = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block));
    const __m256i mins = _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(sm, 4), four_bit));
    const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + q8k_bsums_offset));
    __m256 accumulator = _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(_mm256_madd_epi16(mins, bsums)));

    const __m256i all_scales = _mm256_cvtepi8_epi16(_mm_and_si128(sm, four_bit));
    const __m128i lo_s = _mm256_extracti128_si256(all_scales, 0);
    const __m128i hi_s = _mm256_extracti128_si256(all_scales, 1);
    const __m256i scale_halves[2] = {_mm256_set_m128i(lo_s, lo_s), _mm256_set_m128i(hi_s, hi_s)};
    const __m256i two_bit = _mm256_set1_epi8(3);
    const uint8_t* codes = block + 16;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t group = 0; group < 2; ++group)
    {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
        codes += 32;
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 32));
        const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 64));
        const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 96));
        activations += 128;
        const __m256i p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scale_halves[group], scale_shuffle_k16(0)),
                                             _mm256_maddubs_epi16(_mm256_and_si256(packed, two_bit), q0));
        const __m256i p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scale_halves[group], scale_shuffle_k16(1)),
                                             _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(packed, 2), two_bit), q1));
        const __m256i p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scale_halves[group], scale_shuffle_k16(2)),
                                             _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(packed, 4), two_bit), q2));
        const __m256i p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scale_halves[group], scale_shuffle_k16(3)),
                                             _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(packed, 6), two_bit), q3));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
    }
    return horizontal_sum(_mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accumulator));
}

static float dot_q3k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16(block + 108);
    int8_t unpacked[16];
    qnk_x86_unpack_k3_scales(block + 96, unpacked);
    const __m128i scales = _mm_sub_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(unpacked)), _mm_set1_epi8(32));
    const __m256i all_scales = _mm256_cvtepi8_epi16(scales);
    const __m128i lo_s = _mm256_extracti128_si256(all_scales, 0);
    const __m128i hi_s = _mm256_extracti128_si256(all_scales, 1);
    const __m256i scale_halves[2] = {_mm256_set_m128i(lo_s, lo_s), _mm256_set_m128i(hi_s, hi_s)};

    const __m256i two_bit = _mm256_set1_epi8(3);
    const __m256i one = _mm256_set1_epi8(1);
    const __m256i high_bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block));
    const uint8_t* codes = block + 32;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    uint32_t bit = 0;
    for (uint32_t group = 0; group < 2; ++group)
    {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
        codes += 32;
        const auto high_corr = [&](uint32_t shift) {
            return _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(high_bits, _mm256_slli_epi16(one, static_cast<int>(shift))), static_cast<int>(shift)), 2);
        };
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 32));
        const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 64));
        const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 96));
        activations += 128;
        __m256i p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(packed, two_bit), q0), _mm256_maddubs_epi16(high_corr(bit), q0));
        __m256i p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(packed, 2), two_bit), q1), _mm256_maddubs_epi16(high_corr(bit + 1), q1));
        __m256i p2 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(packed, 4), two_bit), q2), _mm256_maddubs_epi16(high_corr(bit + 2), q2));
        __m256i p3 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(packed, 6), two_bit), q3), _mm256_maddubs_epi16(high_corr(bit + 3), q3));
        bit += 4;
        p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scale_halves[group], scale_shuffle_k16(0)), p0);
        p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scale_halves[group], scale_shuffle_k16(1)), p1);
        p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scale_halves[group], scale_shuffle_k16(2)), p2);
        p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scale_halves[group], scale_shuffle_k16(3)), p3);
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(sumi));
}

static float dot_iq4xs_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_nl_values));
    const float d = load_q8k_scale(q8) * load_f16(block);
    uint16_t high_scales = qnk_x86_load_u16(block + 2);
    const uint8_t* low_scales = block + 4;
    const uint8_t* codes = block + 8;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi0 = _mm256_setzero_si256();
    __m256i sumi1 = _mm256_setzero_si256();
    for (uint32_t group = 0; group < 8; group += 2)
    {
        const __m128i pf = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
        const __m128i ps = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16));
        codes += 32;
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations + 32));
        activations += 64;
        const __m256i c0 = _mm256_set_m128i(_mm_shuffle_epi8(values, hi4(pf)), _mm_shuffle_epi8(values, lo4(pf)));
        const __m256i c1 = _mm256_set_m128i(_mm_shuffle_epi8(values, hi4(ps)), _mm_shuffle_epi8(values, lo4(ps)));
        const int32_t s0 = static_cast<int32_t>(((low_scales[group / 2] & 0x0f) | ((high_scales << 4) & 0x30))) - 32;
        const int32_t s1 = static_cast<int32_t>(((low_scales[group / 2] >> 4) | ((high_scales << 2) & 0x30))) - 32;
        high_scales = static_cast<uint16_t>(high_scales >> 4);
        sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_set1_epi16(static_cast<int16_t>(s0)),
                                                          _mm256_maddubs_epi16(_mm256_sign_epi8(c0, c0), _mm256_sign_epi8(a0, c0))));
        sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_set1_epi16(static_cast<int16_t>(s1)),
                                                          _mm256_maddubs_epi16(_mm256_sign_epi8(c1, c1), _mm256_sign_epi8(a1, c1))));
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(_mm256_add_epi32(sumi0, sumi1)));
}

static __m256i expand_sign_bits32(uint32_t sign_bits32) noexcept
{
    const __m256i byte_shuffle = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_masks = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
    const __m256i s_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(sign_bits32)), byte_shuffle);
    return _mm256_cmpeq_epi8(_mm256_and_si256(s_bytes, bit_masks), bit_masks);
}

static __m256i iq_dot32(__m256i grid_vec, uint32_t sign_bits32, const int8_t* activations) noexcept
{
    const __m256i q8_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
    const __m256i signed_q8 = _mm256_blendv_epi8(q8_vec, _mm256_subs_epi8(_mm256_setzero_si256(), q8_vec),
                                                 expand_sign_bits32(sign_bits32));
    return _mm256_maddubs_epi16(grid_vec, signed_q8);
}

static uint32_t pack_ksigns4(uint32_t packed) noexcept
{
    return static_cast<uint32_t>(ksigns_iq2xs[packed & 127u])
           | (static_cast<uint32_t>(ksigns_iq2xs[(packed >> 7) & 127u]) << 8)
           | (static_cast<uint32_t>(ksigns_iq2xs[(packed >> 14) & 127u]) << 16)
           | (static_cast<uint32_t>(ksigns_iq2xs[(packed >> 21) & 127u]) << 24);
}

static float dot_iq2xxs_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16(block) * 0.125f;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint8_t* aux = block + 2 + group * 8;
        const uint32_t ss = qnk_x86_load_u32(aux + 4);
        const int16_t db = static_cast<int16_t>(2u * (ss >> 28) + 1u);
        const __m256i grid_vec = _mm256_set_epi64x(static_cast<int64_t>(iq2xxs_grid[aux[3]]), static_cast<int64_t>(iq2xxs_grid[aux[2]]),
                                                   static_cast<int64_t>(iq2xxs_grid[aux[1]]), static_cast<int64_t>(iq2xxs_grid[aux[0]]));
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(iq_dot32(grid_vec, pack_ksigns4(ss), activations), _mm256_set1_epi16(db)));
        activations += 32;
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(sumi));
}

static float dot_iq2xs_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16(block) * 0.125f;
    const uint8_t* qs = block + 2;
    const uint8_t* scales = block + 66;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t group = 0; group < 8; ++group)
    {
        const int16_t db0 = static_cast<int16_t>(2u * (scales[group] & 0x0fu) + 1u);
        const int16_t db1 = static_cast<int16_t>(2u * (scales[group] >> 4) + 1u);
        const uint16_t c0 = qnk_x86_load_u16(qs + (group * 4 + 0) * 2);
        const uint16_t c1 = qnk_x86_load_u16(qs + (group * 4 + 1) * 2);
        const uint16_t c2 = qnk_x86_load_u16(qs + (group * 4 + 2) * 2);
        const uint16_t c3 = qnk_x86_load_u16(qs + (group * 4 + 3) * 2);
        const uint32_t s32 = static_cast<uint32_t>(ksigns_iq2xs[c0 >> 9]) | (static_cast<uint32_t>(ksigns_iq2xs[c1 >> 9]) << 8)
                             | (static_cast<uint32_t>(ksigns_iq2xs[c2 >> 9]) << 16) | (static_cast<uint32_t>(ksigns_iq2xs[c3 >> 9]) << 24);
        const __m256i grid_vec = _mm256_set_epi64x(static_cast<int64_t>(iq2xs_grid[c3 & 511u]), static_cast<int64_t>(iq2xs_grid[c2 & 511u]),
                                                   static_cast<int64_t>(iq2xs_grid[c1 & 511u]), static_cast<int64_t>(iq2xs_grid[c0 & 511u]));
        const __m256i scale_vec = _mm256_set_m128i(_mm_set1_epi16(db1), _mm_set1_epi16(db0));
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(iq_dot32(grid_vec, s32, activations), scale_vec));
        activations += 32;
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(sumi));
}

static float dot_iq2s_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16(block) * 0.125f;
    const uint8_t* qs = block + 2;
    const uint8_t* signs = block + 34;
    const uint8_t* qh = block + 66;
    const uint8_t* scales = block + 74;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t group = 0; group < 8; ++group)
    {
        const int16_t db0 = static_cast<int16_t>(2u * (scales[group] & 0x0fu) + 1u);
        const int16_t db1 = static_cast<int16_t>(2u * (scales[group] >> 4) + 1u);
        const uint32_t qh_val = qh[group];
        const uint32_t c0 = qs[0] | ((qh_val << 8) & 0x300u);
        const uint32_t c1 = qs[1] | ((qh_val << 6) & 0x300u);
        const uint32_t c2 = qs[2] | ((qh_val << 4) & 0x300u);
        const uint32_t c3 = qs[3] | ((qh_val << 2) & 0x300u);
        const uint32_t s32 = qnk_x86_load_u32(signs);
        qs += 4;
        signs += 4;
        const __m256i grid_vec = _mm256_set_epi64x(static_cast<int64_t>(iq2s_grid[c3]), static_cast<int64_t>(iq2s_grid[c2]),
                                                   static_cast<int64_t>(iq2s_grid[c1]), static_cast<int64_t>(iq2s_grid[c0]));
        const __m256i scale_vec = _mm256_set_m128i(_mm_set1_epi16(db1), _mm_set1_epi16(db0));
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(iq_dot32(grid_vec, s32, activations), scale_vec));
        activations += 32;
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(sumi));
}

static float dot_iq3xxs_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16(block) * 0.25f;
    const uint8_t* qs = block + 2;
    const uint8_t* scales_and_signs = block + 66;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint32_t packed = qnk_x86_load_u32(scales_and_signs + group * 4);
        const int16_t db = static_cast<int16_t>(2u * (packed >> 28) + 1u);
        const uint8_t* gqs = qs + group * 8;
        const __m256i grid_vec = _mm256_set_epi32(static_cast<int>(iq3xxs_grid[gqs[7]]), static_cast<int>(iq3xxs_grid[gqs[6]]),
                                                  static_cast<int>(iq3xxs_grid[gqs[5]]), static_cast<int>(iq3xxs_grid[gqs[4]]),
                                                  static_cast<int>(iq3xxs_grid[gqs[3]]), static_cast<int>(iq3xxs_grid[gqs[2]]),
                                                  static_cast<int>(iq3xxs_grid[gqs[1]]), static_cast<int>(iq3xxs_grid[gqs[0]]));
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(iq_dot32(grid_vec, pack_ksigns4(packed), activations), _mm256_set1_epi16(db)));
        activations += 32;
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(sumi));
}

static float dot_iq3s_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 66;
    const uint8_t* signs = block + 74;
    const uint8_t* scales = block + 106;
    const int8_t* activations = reinterpret_cast<const int8_t*>(q8 + q8k_values_offset);
    __m256i sumi = _mm256_setzero_si256();
    for (uint32_t pair = 0; pair < 4; ++pair)
    {
        const int16_t dbs[2] = {
            static_cast<int16_t>(1u + 2u * (scales[pair] & 0x0fu)),
            static_cast<int16_t>(1u + 2u * (scales[pair] >> 4))};
        for (uint32_t half = 0; half < 2; ++half)
        {
            const uint32_t high = qh[pair * 2 + half];
            const uint8_t* hqs = qs + pair * 16 + half * 8;
            const uint32_t s32 = qnk_x86_load_u32(signs + pair * 8 + half * 4);
            const __m256i grid_vec = _mm256_set_epi32(static_cast<int>(iq3s_grid[hqs[7] | ((high << 1) & 0x100u)]),
                                                      static_cast<int>(iq3s_grid[hqs[6] | ((high << 2) & 0x100u)]),
                                                      static_cast<int>(iq3s_grid[hqs[5] | ((high << 3) & 0x100u)]),
                                                      static_cast<int>(iq3s_grid[hqs[4] | ((high << 4) & 0x100u)]),
                                                      static_cast<int>(iq3s_grid[hqs[3] | ((high << 5) & 0x100u)]),
                                                      static_cast<int>(iq3s_grid[hqs[2] | ((high << 6) & 0x100u)]),
                                                      static_cast<int>(iq3s_grid[hqs[1] | ((high << 7) & 0x100u)]),
                                                      static_cast<int>(iq3s_grid[hqs[0] | ((high << 8) & 0x100u)]));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(iq_dot32(grid_vec, s32, activations), _mm256_set1_epi16(dbs[half])));
            activations += 32;
        }
    }
    return d * horizontal_sum(_mm256_cvtepi32_ps(sumi));
}

void avx2_qnk_q8k_quantize(const float* source, uint8_t* output, uint32_t columns) noexcept
{
    const uint32_t block_count = columns / qnk_block_elements;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 lower = _mm256_set1_ps(-127.0f);
    const __m256 upper = _mm256_set1_ps(127.0f);
    const __m128i ones16 = _mm_set1_epi16(1);
    for (uint32_t block_index = 0; block_index < block_count; ++block_index)
    {
        const float* values = source + static_cast<size_t>(block_index) * qnk_block_elements;
        uint8_t* encoded = output + static_cast<size_t>(block_index) * q8k_block_bytes;
        __m256 maximum_values = _mm256_setzero_ps();
        for (uint32_t index = 0; index < qnk_block_elements; index += 8)
            maximum_values = _mm256_max_ps(maximum_values, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(values + index)));
        const float maximum = horizontal_max(maximum_values);
        if (maximum == 0.0f)
        {
            std::memset(encoded, 0, q8k_block_bytes);
            continue;
        }
        float signed_maximum = 0.0f;
        const __m256 max_vec = _mm256_set1_ps(maximum);
        for (uint32_t index = 0; index < qnk_block_elements; index += 8)
        {
            const __m256 cur = _mm256_loadu_ps(values + index);
            const int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign_mask, cur), max_vec, _CMP_EQ_OQ));
            if (mask != 0)
            {
                for (uint32_t lane = 0; lane < 8; ++lane)
                {
                    if ((mask & (1 << lane)) != 0)
                    {
                        signed_maximum = values[index + lane];
                        break;
                    }
                }
                break;
            }
        }
        const float inverse_scale_value = -127.0f / signed_maximum;
        const float scale = 1.0f / inverse_scale_value;
        std::memcpy(encoded, &scale, sizeof(scale));
        int8_t* quantized = reinterpret_cast<int8_t*>(encoded + q8k_values_offset);
        const __m256 inv_scale = _mm256_set1_ps(inverse_scale_value);
        for (uint32_t index = 0; index < qnk_block_elements; index += 16)
        {
            const int16_t bsum = static_cast<int16_t>(quant_16_i8(values + index, quantized + index, inv_scale, lower, upper, ones16));
            std::memcpy(encoded + q8k_bsums_offset + (index / 16) * sizeof(int16_t), &bsum, sizeof(bsum));
        }
    }
}

float avx2_qnk_q8k_row(DType dtype,
                       const uint8_t* weights,
                       size_t block_stride,
                       uint32_t block_count,
                       const uint8_t* q8_blocks) noexcept
{
    if (!weights || !q8_blocks || block_count == 0)
        return 0.0f;
    float sum = 0.0f;
    switch (dtype)
    {
    case DType::Q2K: NCNN_MOE_Q8K_LOOP(dot_q2k_q8k);
    case DType::Q3K: NCNN_MOE_Q8K_LOOP(dot_q3k_q8k);
    case DType::Q4K: NCNN_MOE_Q8K_LOOP(dot_q4k_q8k);
    case DType::Q5K: NCNN_MOE_Q8K_LOOP(dot_q5k_q8k);
    case DType::Q6K: NCNN_MOE_Q8K_LOOP(dot_q6k_q8k);
    case DType::Q8K: NCNN_MOE_Q8K_LOOP(dot_q8k_q8k);
    case DType::IQ4XS: NCNN_MOE_Q8K_LOOP(dot_iq4xs_q8k);
    case DType::IQ2XXS: NCNN_MOE_Q8K_LOOP(dot_iq2xxs_q8k);
    case DType::IQ2XS: NCNN_MOE_Q8K_LOOP(dot_iq2xs_q8k);
    case DType::IQ2S: NCNN_MOE_Q8K_LOOP(dot_iq2s_q8k);
    case DType::IQ3XXS: NCNN_MOE_Q8K_LOOP(dot_iq3xxs_q8k);
    case DType::IQ3S: NCNN_MOE_Q8K_LOOP(dot_iq3s_q8k);
    default: return 0.0f;
    }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif

void avx2_q8_0_gemm(const uint8_t* weights, size_t rows, uint32_t cols,
                    const int8_t* codes, const float* scales, size_t tokens,
                    float* output, size_t stride) noexcept
{
    const size_t blocks = cols / 32;
    for (size_t r = 0; r < rows; ++r)
    {
        const uint8_t* row = weights + r * blocks * 34;
        size_t t = 0;
        for (; t + 4 <= tokens; t += 4)
        {
            __m256 sum[4] = {};
            for (size_t b = 0; b < blocks; ++b)
            {
                const uint8_t* p = row + b * 34;
                const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
                const __m256i mag = _mm256_abs_epi8(w);
                const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(qnk_x86_load_u16(p))));
                for (size_t j = 0; j < 4; ++j)
                {
                    const size_t k = (t + j) * blocks + b;
                    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + k * 32));
                    const __m256i pairs = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(x, w));
                    const __m256i dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                    sum[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(d * scales[k]), sum[j]);
                }
            }
            for (size_t j = 0; j < 4; ++j)
                output[(t + j) * stride + r] = horizontal_sum(sum[j]);
        }
        for (; t < tokens; ++t)
        {
            __m256 sum = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks; ++b)
            {
                const uint8_t* p = row + b * 34;
                const size_t k = t * blocks + b;
                const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + k * 32));
                const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
                const __m256i dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(qnk_x86_load_u16(p))));
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(d * scales[k]), sum);
            }
            output[t * stride + r] = horizontal_sum(sum);
        }
    }
}

} // namespace moe
} // namespace ncnn

#undef NCNN_MOE_Q8K_LOOP
#undef NCNN_MOE_Q8_MULTI_LOOP
#undef NCNN_MOE_Q8_ROW_LOOP
#undef NCNN_MOE_DOT32_LOOP

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif
