#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)

#include "kernels/cpu/x86/qnk_dequant_common.h"
#include "kernels/cpu/x86/x86_internal.h"
#include "kernels/qnk.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

#define NCNN_MOE_AVX512_Q8K_LOOP(fn)                                             \
    do                                                                           \
    {                                                                            \
        float sum = 0.0f;                                                        \
        for (uint32_t block = 0; block < block_count; ++block)                   \
        {                                                                        \
            sum += fn(weights + static_cast<size_t>(block) * block_stride,       \
                      q8_blocks + static_cast<size_t>(block) * q8_block_stride); \
        }                                                                        \
        return sum;                                                              \
    } while (0)

namespace ncnn {
namespace moe {

enum QnKAvx512Layout : uint32_t
{
    kQ8kValuesOffset = 4,
    kQ8kBsumsOffset = 260,
    kQ8kBlockBytes = 292,
    kRepackRowsPerTile = 16,
    kRepackQ8kx4BlockBytes = 1168,
    kRepackQ8kx4ValuesOffset = 16,
    kRepackQ8kx4BsumsOffset = 1040,
};

struct QnKRepackAct
{
    float scale[4];
    int32_t bsum[4][8];
};

static inline int32_t load_i32(const uint8_t* source) noexcept
{
    int32_t value = 0;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

static inline float load_q8k_scale(const uint8_t* q8_block) noexcept
{
    float scale = 0.0f;
    std::memcpy(&scale, q8_block, sizeof(scale));
    return scale;
}

// AVX-512F/BW/VL kernels (available on non-VNNI AVX-512 hosts).
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl")
#endif

static inline float horizontal_sum(__m512 value) noexcept
{
    const __m256 halves = _mm256_add_ps(_mm512_castps512_ps256(value), _mm512_extractf32x8_ps(value, 1));
    const __m128 low = _mm256_castps256_ps128(halves);
    const __m128 high = _mm256_extractf128_ps(halves, 1);
    const __m128 pairs = _mm_add_ps(low, high);
    const __m128 shuffled = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
    return _mm_cvtss_f32(_mm_add_ss(shuffled, _mm_movehdup_ps(shuffled)));
}

static inline float load_f16(const uint8_t* source) noexcept
{
    const __m256i half_vec = _mm256_set1_epi16(static_cast<short>(qnk_x86_load_u16(source)));
    return _mm_cvtss_f32(_mm512_castps512_ps128(_mm512_cvtph_ps(half_vec)));
}

static inline __m128i load_u8x16(const uint8_t* source) noexcept
{
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(source));
}

static inline void unpack_k4_scale_min(const uint8_t* block, float scale_min[16]) noexcept
{
    const float d = load_f16(block);
    const float minimum = load_f16(block + 2);
    uint32_t packed_scales[4] = {};
    qnk_x86_unpack_k4_scales(block + 4, packed_scales);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_scales));
    const __m512i values = _mm512_cvtepu8_epi32(raw);
    const __m512 factors = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(d), _mm512_set1_ps(-minimum));
    _mm512_store_ps(scale_min, _mm512_mul_ps(_mm512_cvtepi32_ps(values), factors));
}

static void dequant_q2k(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block + 80);
    const float minimum = load_f16(block + 82);
    const uint8_t* scales = block;
    const uint8_t* qs = block + 16;
    const __m512i two_bit = _mm512_set1_epi32(3);
    int scale_index = 0;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* values = qs + half * 32;
        const uint32_t output_half = half * 128;
        for (uint32_t group = 0; group < 4; ++group)
        {
            const __m512i shift = _mm512_set1_epi32(static_cast<int>(group * 2));
            for (uint32_t side = 0; side < 2; ++side)
            {
                const uint8_t scale_min = scales[scale_index++];
                const float scale = d * static_cast<float>(scale_min & 0x0fu);
                const float offset = -minimum * static_cast<float>(scale_min >> 4);
                const __m128i raw = load_u8x16(values + side * 16);
                const __m512i codes = _mm512_and_si512(_mm512_srlv_epi32(_mm512_cvtepu8_epi32(raw), shift), two_bit);
                _mm512_storeu_ps(output + output_half + group * 32 + side * 16,
                                 _mm512_fmadd_ps(_mm512_cvtepi32_ps(codes), _mm512_set1_ps(scale), _mm512_set1_ps(offset)));
            }
        }
    }
}

static void dequant_q3k(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block + 108);
    int8_t unpacked[16];
    qnk_x86_unpack_k3_scales(block + 96, unpacked);
    const uint8_t* high_bits = block;
    const uint8_t* qs = block + 32;
    const __m512i two_bit = _mm512_set1_epi32(3);
    const __m512i four = _mm512_set1_epi32(4);
    int scale_index = 0;
    uint32_t mask = 1;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* values = qs + half * 32;
        const uint32_t output_half = half * 128;
        for (uint32_t group = 0; group < 4; ++group)
        {
            const __m512i shift = _mm512_set1_epi32(static_cast<int>(group * 2));
            for (uint32_t side = 0; side < 2; ++side)
            {
                const float scale = d * static_cast<float>(unpacked[scale_index++] - 32);
                const __m512i high = _mm512_and_si512(_mm512_cvtepu8_epi32(load_u8x16(high_bits + side * 16)),
                                                      _mm512_set1_epi32(static_cast<int>(mask)));
                const __mmask16 missing = _mm512_cmpeq_epi32_mask(high, _mm512_setzero_si512());
                const __m128i raw = load_u8x16(values + side * 16);
                __m512i codes = _mm512_and_si512(_mm512_srlv_epi32(_mm512_cvtepu8_epi32(raw), shift), two_bit);
                codes = _mm512_mask_sub_epi32(codes, missing, codes, four);
                _mm512_storeu_ps(output + output_half + group * 32 + side * 16,
                                 _mm512_mul_ps(_mm512_cvtepi32_ps(codes), _mm512_set1_ps(scale)));
            }
            mask <<= 1;
        }
    }
}

static void dequant_q4k(const uint8_t* block, float* output) noexcept
{
    alignas(64) float scale_min[16];
    unpack_k4_scale_min(block, scale_min);
    const __m512i nibble = _mm512_set1_epi32(0x0f);
    const uint8_t* qs = block + 16;
    for (uint32_t chunk = 0; chunk < 4; ++chunk)
    {
        const __m512i first = _mm512_cvtepu8_epi32(load_u8x16(qs + chunk * 32));
        const __m512i second = _mm512_cvtepu8_epi32(load_u8x16(qs + chunk * 32 + 16));
        const __m512 scale_low = _mm512_set1_ps(scale_min[chunk * 2]);
        const __m512 offset_low = _mm512_set1_ps(scale_min[chunk * 2 + 8]);
        const __m512 scale_high = _mm512_set1_ps(scale_min[chunk * 2 + 1]);
        const __m512 offset_high = _mm512_set1_ps(scale_min[chunk * 2 + 9]);
        float* destination = output + static_cast<size_t>(chunk) * 64;
        _mm512_storeu_ps(destination, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(first, nibble)), scale_low, offset_low));
        _mm512_storeu_ps(destination + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(second, nibble)), scale_low, offset_low));
        _mm512_storeu_ps(destination + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(first, 4), nibble)), scale_high, offset_high));
        _mm512_storeu_ps(destination + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(second, 4), nibble)), scale_high, offset_high));
    }
}

static void dequant_q5k(const uint8_t* block, float* output) noexcept
{
    alignas(64) float scale_min[16];
    unpack_k4_scale_min(block, scale_min);
    const __m512i nibble = _mm512_set1_epi32(0x0f);
    const __m512i one = _mm512_set1_epi32(1);
    const uint8_t* high_bits = block + 16;
    const uint8_t* qs = block + 48;
    const __m512i high_first = _mm512_cvtepu8_epi32(load_u8x16(high_bits));
    const __m512i high_second = _mm512_cvtepu8_epi32(load_u8x16(high_bits + 16));
    for (uint32_t chunk = 0; chunk < 4; ++chunk)
    {
        const __m512i first = _mm512_cvtepu8_epi32(load_u8x16(qs + chunk * 32));
        const __m512i second = _mm512_cvtepu8_epi32(load_u8x16(qs + chunk * 32 + 16));
        const __m512i low_shift = _mm512_set1_epi32(static_cast<int>(chunk * 2));
        const __m512i high_shift = _mm512_set1_epi32(static_cast<int>(chunk * 2 + 1));
        const __m512 scale_low = _mm512_set1_ps(scale_min[chunk * 2]);
        const __m512 offset_low = _mm512_set1_ps(scale_min[chunk * 2 + 8]);
        const __m512 scale_high = _mm512_set1_ps(scale_min[chunk * 2 + 1]);
        const __m512 offset_high = _mm512_set1_ps(scale_min[chunk * 2 + 9]);
        const __m512i low_first = _mm512_add_epi32(_mm512_and_si512(first, nibble),
                                                   _mm512_slli_epi32(_mm512_and_si512(_mm512_srlv_epi32(high_first, low_shift), one), 4));
        const __m512i low_second = _mm512_add_epi32(_mm512_and_si512(second, nibble),
                                                    _mm512_slli_epi32(_mm512_and_si512(_mm512_srlv_epi32(high_second, low_shift), one), 4));
        const __m512i high_first_val = _mm512_add_epi32(_mm512_and_si512(_mm512_srli_epi32(first, 4), nibble),
                                                        _mm512_slli_epi32(_mm512_and_si512(_mm512_srlv_epi32(high_first, high_shift), one), 4));
        const __m512i high_second_val = _mm512_add_epi32(_mm512_and_si512(_mm512_srli_epi32(second, 4), nibble),
                                                         _mm512_slli_epi32(_mm512_and_si512(_mm512_srlv_epi32(high_second, high_shift), one), 4));
        float* destination = output + static_cast<size_t>(chunk) * 64;
        _mm512_storeu_ps(destination, _mm512_fmadd_ps(_mm512_cvtepi32_ps(low_first), scale_low, offset_low));
        _mm512_storeu_ps(destination + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(low_second), scale_low, offset_low));
        _mm512_storeu_ps(destination + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(high_first_val), scale_high, offset_high));
        _mm512_storeu_ps(destination + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(high_second_val), scale_high, offset_high));
    }
}

static void dequant_q6k(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block + 208);
    const int8_t* packed_scales = reinterpret_cast<const int8_t*>(block + 192);
    alignas(64) float scales[16];
    for (uint32_t index = 0; index < 16; ++index)
        scales[index] = d * static_cast<float>(packed_scales[index]);
    const __m512i nibble = _mm512_set1_epi32(0x0f);
    const __m512i two_bit = _mm512_set1_epi32(3);
    const __m512i offset = _mm512_set1_epi32(32);
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* low_bits = block + half * 64;
        const uint8_t* high_bits = block + 128 + half * 32;
        const uint32_t output_half = half * 128;
        for (uint32_t lane = 0; lane < 32; lane += 16)
        {
            const __m512i low_first = _mm512_cvtepu8_epi32(load_u8x16(low_bits + lane));
            const __m512i low_second = _mm512_cvtepu8_epi32(load_u8x16(low_bits + lane + 32));
            const __m512i high = _mm512_cvtepu8_epi32(load_u8x16(high_bits + lane));
            const __m512i first = _mm512_or_si512(_mm512_and_si512(low_first, nibble),
                                                  _mm512_slli_epi32(_mm512_and_si512(high, two_bit), 4));
            const __m512i second = _mm512_or_si512(_mm512_and_si512(low_second, nibble),
                                                   _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(high, 2), two_bit), 4));
            const __m512i third = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(low_first, 4), nibble),
                                                  _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(high, 4), two_bit), 4));
            const __m512i fourth = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(low_second, 4), nibble),
                                                   _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(high, 6), two_bit), 4));
            const uint32_t scale_index = half * 8 + lane / 16;
            float* destination = output + output_half + lane;
            _mm512_storeu_ps(destination,
                             _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(first, offset)), _mm512_set1_ps(scales[scale_index])));
            _mm512_storeu_ps(destination + 32,
                             _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(second, offset)), _mm512_set1_ps(scales[scale_index + 2])));
            _mm512_storeu_ps(destination + 64,
                             _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(third, offset)), _mm512_set1_ps(scales[scale_index + 4])));
            _mm512_storeu_ps(destination + 96,
                             _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(fourth, offset)), _mm512_set1_ps(scales[scale_index + 6])));
        }
    }
}

static void dequant_q8k(const uint8_t* block, float* output) noexcept
{
    const __m512 scale = _mm512_set1_ps(load_q8k_scale(block));
    const uint8_t* values = block + kQ8kValuesOffset;
    for (uint32_t index = 0; index < qnk_block_elements; index += 16)
    {
        const __m512i codes = _mm512_cvtepi8_epi32(load_u8x16(values + index));
        _mm512_storeu_ps(output + index, _mm512_mul_ps(_mm512_cvtepi32_ps(codes), scale));
    }
}

static inline float dot_affine_u8x16(__m128i values,
                                     float scale,
                                     float minimum,
                                     const float* input) noexcept
{
    const __m512 value_float = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(values));
    const __m512 scaled = _mm512_fmadd_ps(value_float,
                                          _mm512_set1_ps(scale),
                                          _mm512_set1_ps(-minimum));
    return horizontal_sum(_mm512_mul_ps(scaled, _mm512_loadu_ps(input)));
}

static inline float dot_q6_u8x16(__m128i values, const float* input) noexcept
{
    const __m512i offset = _mm512_set1_epi32(32);
    const __m512i signed_values = _mm512_sub_epi32(_mm512_cvtepu8_epi32(values), offset);
    return horizontal_sum(_mm512_mul_ps(_mm512_cvtepi32_ps(signed_values),
                                        _mm512_loadu_ps(input)));
}

static inline __m128i q5_values(__m128i low_bits, __m128i high_bits, uint8_t mask) noexcept
{
    const __m128i low_nibbles = _mm_and_si128(low_bits, _mm_set1_epi8(0x0f));
    const __m128i selected = _mm_and_si128(high_bits, _mm_set1_epi8(static_cast<char>(mask)));
    const __m128i is_zero = _mm_cmpeq_epi8(selected, _mm_setzero_si128());
    return _mm_add_epi8(low_nibbles, _mm_andnot_si128(is_zero, _mm_set1_epi8(16)));
}

static inline __m128i q6_values(__m128i low_bits, __m128i high_bits, int low_shift, int high_shift) noexcept
{
    const __m128i low = _mm_and_si128(low_shift == 0 ? low_bits : _mm_srli_epi16(low_bits, low_shift),
                                      _mm_set1_epi8(0x0f));
    const __m128i high = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(high_bits, high_shift), _mm_set1_epi8(3)), 4);
    return _mm_or_si128(low, high);
}

static float dot_q4k_block(const uint8_t* block, const float* input) noexcept
{
    alignas(64) float scale_min[16];
    unpack_k4_scale_min(block, scale_min);
    const uint8_t* values = block + 16;
    const __m512i nibble_mask = _mm512_set1_epi32(0x0f);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (uint32_t chunk = 0; chunk < 4; ++chunk)
    {
        const __m512i first = _mm512_cvtepu8_epi32(load_u8x16(values + chunk * 32));
        const __m512i second = _mm512_cvtepu8_epi32(load_u8x16(values + chunk * 32 + 16));
        const __m512 scale_low = _mm512_set1_ps(scale_min[chunk * 2]);
        const __m512 offset_low = _mm512_set1_ps(scale_min[chunk * 2 + 8]);
        const __m512 scale_high = _mm512_set1_ps(scale_min[chunk * 2 + 1]);
        const __m512 offset_high = _mm512_set1_ps(scale_min[chunk * 2 + 9]);
        const float* chunk_input = input + static_cast<size_t>(chunk) * 64;
        const __m512 low_first = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(first, nibble_mask)), scale_low, offset_low);
        const __m512 low_second = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(second, nibble_mask)), scale_low, offset_low);
        const __m512 high_first = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(first, 4), nibble_mask)), scale_high, offset_high);
        const __m512 high_second = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(second, 4), nibble_mask)), scale_high, offset_high);
        acc0 = _mm512_fmadd_ps(low_first, _mm512_loadu_ps(chunk_input), acc0);
        acc1 = _mm512_fmadd_ps(low_second, _mm512_loadu_ps(chunk_input + 16), acc1);
        acc0 = _mm512_fmadd_ps(high_first, _mm512_loadu_ps(chunk_input + 32), acc0);
        acc1 = _mm512_fmadd_ps(high_second, _mm512_loadu_ps(chunk_input + 48), acc1);
    }
    return horizontal_sum(_mm512_add_ps(acc0, acc1));
}

static float dot_q5k_block(const uint8_t* block, const float* input) noexcept
{
    const float d = load_f16(block);
    const float minimum = load_f16(block + 2);
    uint32_t packed_scales[4] = {};
    qnk_x86_unpack_k4_scales(block + 4, packed_scales);
    const uint8_t* scale_bytes = reinterpret_cast<const uint8_t*>(packed_scales);
    const uint8_t* high_bits = block + 16;
    const uint8_t* values = block + 48;
    float sum = 0.0f;
    uint8_t first_mask = 1;
    uint8_t second_mask = 2;
    for (uint32_t chunk = 0; chunk < 4; ++chunk)
    {
        const float first_scale = d * static_cast<float>(scale_bytes[chunk * 2]);
        const float first_minimum = minimum * static_cast<float>(scale_bytes[8 + chunk * 2]);
        const float second_scale = d * static_cast<float>(scale_bytes[chunk * 2 + 1]);
        const float second_minimum = minimum * static_cast<float>(scale_bytes[8 + chunk * 2 + 1]);
        const uint32_t input_offset = chunk * 64;
        for (uint32_t lane = 0; lane < 32; lane += 16)
        {
            const __m128i encoded = load_u8x16(values + chunk * 32 + lane);
            const __m128i high = load_u8x16(high_bits + lane);
            const float* first_input = input + input_offset + lane;
            const float* second_input = first_input + 32;
            sum += dot_affine_u8x16(q5_values(encoded, high, first_mask), first_scale, first_minimum, first_input);
            sum += dot_affine_u8x16(q5_values(_mm_srli_epi16(encoded, 4), high, second_mask), second_scale, second_minimum, second_input);
        }
        first_mask = static_cast<uint8_t>(first_mask << 2);
        second_mask = static_cast<uint8_t>(second_mask << 2);
    }
    return sum;
}

static float dot_q6k_block(const uint8_t* block, const float* input) noexcept
{
    const float d = load_f16(block + 208);
    float sum = 0.0f;
    for (uint32_t half = 0; half < 2; ++half)
    {
        const uint8_t* low_bits = block + half * 64;
        const uint8_t* high_bits = block + 128 + half * 32;
        const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192 + half * 8);
        const float* input_half = input + half * 128;
        for (uint32_t lane = 0; lane < 32; lane += 16)
        {
            const __m128i high = load_u8x16(high_bits + lane);
            const __m128i first_low = load_u8x16(low_bits + lane);
            const __m128i second_low = load_u8x16(low_bits + 32 + lane);
            const float* first_input = input_half + lane;
            const size_t scale_base = lane / 16;
            sum += d * static_cast<float>(scales[scale_base]) * dot_q6_u8x16(q6_values(first_low, high, 0, 0), first_input);
            sum += d * static_cast<float>(scales[scale_base + 2]) * dot_q6_u8x16(q6_values(second_low, high, 0, 2), first_input + 32);
            sum += d * static_cast<float>(scales[scale_base + 4]) * dot_q6_u8x16(q6_values(first_low, high, 4, 4), first_input + 64);
            sum += d * static_cast<float>(scales[scale_base + 6]) * dot_q6_u8x16(q6_values(second_low, high, 4, 6), first_input + 96);
        }
    }
    return sum;
}

float avx512_qnk_dot_block(DType dtype, const uint8_t* block, const float* input) noexcept
{
    if (!block || !input)
        return 0.0f;
    switch (dtype)
    {
    case DType::Q4K: return dot_q4k_block(block, input);
    case DType::Q5K: return dot_q5k_block(block, input);
    case DType::Q6K: return dot_q6k_block(block, input);
    default: return avx2_qnk_dot_block(dtype, block, input);
    }
}

bool avx512_qnk_dequantize_block_256(DType dtype, const uint8_t* block, float* output) noexcept
{
    if (block == nullptr || output == nullptr)
        return false;
    switch (dtype)
    {
    case DType::Q2K: dequant_q2k(block, output); return true;
    case DType::Q3K: dequant_q3k(block, output); return true;
    case DType::Q4K: dequant_q4k(block, output); return true;
    case DType::Q5K: dequant_q5k(block, output); return true;
    case DType::Q6K: dequant_q6k(block, output); return true;
    case DType::Q8K: dequant_q8k(block, output); return true;
    default: return avx2_qnk_dequantize_block_256(dtype, block, output);
    }
}

void avx512_qnk_q8k_quantize(const float* source, uint8_t* output, uint32_t columns) noexcept
{
    const uint32_t block_count = columns / qnk_block_elements;
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 lower = _mm512_set1_ps(-127.0f);
    const __m512 upper = _mm512_set1_ps(127.0f);
    for (uint32_t block_index = 0; block_index < block_count; ++block_index)
    {
        const float* values = source + static_cast<size_t>(block_index) * qnk_block_elements;
        uint8_t* encoded = output + static_cast<size_t>(block_index) * kQ8kBlockBytes;
        __m512 maximum_values = _mm512_setzero_ps();
        for (uint32_t index = 0; index < qnk_block_elements; index += 16)
        {
            const __m512 current = _mm512_loadu_ps(values + index);
            maximum_values = _mm512_max_ps(maximum_values, _mm512_andnot_ps(sign_mask, current));
        }
        const float maximum = _mm512_reduce_max_ps(maximum_values);
        if (maximum == 0.0f)
        {
            std::memset(encoded, 0, kQ8kBlockBytes);
            continue;
        }
        float signed_maximum = 0.0f;
        for (uint32_t index = 0; index < qnk_block_elements; ++index)
        {
            if (std::fabs(values[index]) == maximum)
            {
                signed_maximum = values[index];
                break;
            }
        }
        const float inverse_scale_value = -127.0f / signed_maximum;
        const float scale = 1.0f / inverse_scale_value;
        std::memcpy(encoded, &scale, sizeof(scale));
        int8_t* quantized = reinterpret_cast<int8_t*>(encoded + kQ8kValuesOffset);
        int16_t* bsums = reinterpret_cast<int16_t*>(encoded + kQ8kBsumsOffset);
        const __m512 inverse_scale = _mm512_set1_ps(inverse_scale_value);
        for (uint32_t index = 0; index < qnk_block_elements; index += 16)
        {
            __m512 normalized = _mm512_mul_ps(_mm512_loadu_ps(values + index), inverse_scale);
            normalized = _mm512_max_ps(lower, _mm512_min_ps(upper, normalized));
            const __m512i converted = _mm512_cvtps_epi32(normalized);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(quantized + index),
                             _mm512_cvtepi32_epi8(converted));
            const int16_t sum = static_cast<int16_t>(_mm512_reduce_add_epi32(converted));
            std::memcpy(bsums + index / 16, &sum, sizeof(sum));
        }
    }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

// AVX-512 VNNI kernels (selected only when CPUID reports AVX512-VNNI).
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")
#endif

static inline float load_f16_vnni(const uint8_t* source) noexcept
{
    const __m256i half_vec = _mm256_set1_epi16(static_cast<short>(qnk_x86_load_u16(source)));
    return _mm_cvtss_f32(_mm512_castps512_ps128(_mm512_cvtph_ps(half_vec)));
}

// Keep the same eight FP32 lanes per output as the AVX2 kernel.
static inline float sum8(__m256 v) noexcept
{
    const __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 pairs = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
}

static inline __m512 dot8(__m512 sum, __m512i w, __m512i base, __m512 d, const int8_t* x, float scale) noexcept
{
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m512i u = _mm512_xor_si512(_mm512_broadcast_i64x4(a), _mm512_set1_epi8(-128));
    const __m512i dot = _mm512_dpbusd_epi32(base, u, w);
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), _mm512_mul_ps(d, _mm512_set1_ps(scale)), sum);
}

static inline void store2(float* dst, __m512 sum) noexcept
{
    dst[0] = sum8(_mm512_castps512_ps256(sum));
    dst[1] = sum8(_mm512_extractf32x8_ps(sum, 1));
}

// Decode two adjacent GGUF blocks together. Apply the scales in block
// order so the eight FP32 accumulators round exactly as in the AVX2 path.
static inline __m256 dot2(__m256 sum, const uint8_t* p, const int8_t* x, const float* scales) noexcept
{
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 36));
    const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __m512i a = _mm512_loadu_si512(x);
    const __m512i bias = _mm512_set1_epi8(-128);
    const __m512i offset = _mm512_dpbusd_epi32(_mm512_setzero_si512(), bias, a);
    const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(w, bias), a);
    const __m512 v = _mm512_cvtepi32_ps(_mm512_sub_epi32(dot, offset));
    sum = _mm256_fmadd_ps(_mm512_castps512_ps256(v), _mm256_set1_ps(load_f16_vnni(p) * scales[0]), sum);
    return _mm256_fmadd_ps(_mm512_extractf32x8_ps(v, 1), _mm256_set1_ps(load_f16_vnni(p + 34) * scales[1]), sum);
}

void avx512_q8_0_gemm(const uint8_t* weights, size_t rows, uint32_t cols,
                      const int8_t* codes, const float* scales, size_t tokens,
                      float* output, size_t stride) noexcept
{
    const size_t blocks = cols / 32;
    if (tokens == 1 && blocks % 4 == 0)
    {
        for (size_t r = 0; r < rows; ++r)
        {
            __m256 sum = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks; b += 4)
            {
                const uint8_t* p = weights + (r * blocks + b) * 34;
                sum = dot2(sum, p, codes + b * 32, scales + b);
                sum = dot2(sum, p + 68, codes + b * 32 + 64, scales + b + 2);
            }
            output[r] = sum8(sum);
        }
        return;
    }

    const size_t bulk = tokens / 8 * 8;
    const size_t pairs = rows / 2 * 2;
    for (size_t r = 0; r < pairs; r += 2)
    {
        for (size_t t = 0; t < bulk; t += 8)
        {
            __m512 s0 = _mm512_setzero_ps();
            __m512 s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
            for (size_t b = 0; b < blocks; ++b)
            {
                const uint8_t* p = weights + (r * blocks + b) * 34;
                const uint8_t* q = p + blocks * 34;
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 2));
                const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                const __m512 d = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(load_f16_vnni(p)),
                                                      _mm512_set1_ps(load_f16_vnni(q)));
                // VPDPBUSD consumes unsigned activations. Subtract the bias once per weight pair.
                const __m512i bias = _mm512_set1_epi8(-128);
                const __m512i offset = _mm512_dpbusd_epi32(_mm512_setzero_si512(), bias, w);
                const __m512i base = _mm512_sub_epi32(_mm512_setzero_si512(), offset);
                const int8_t* x = codes + t * cols + b * 32;
                const float* a = scales + t * blocks + b;
                s0 = dot8(s0, w, base, d, x + 0 * cols, a[0 * blocks]);
                s1 = dot8(s1, w, base, d, x + 1 * cols, a[1 * blocks]);
                s2 = dot8(s2, w, base, d, x + 2 * cols, a[2 * blocks]);
                s3 = dot8(s3, w, base, d, x + 3 * cols, a[3 * blocks]);
                s4 = dot8(s4, w, base, d, x + 4 * cols, a[4 * blocks]);
                s5 = dot8(s5, w, base, d, x + 5 * cols, a[5 * blocks]);
                s6 = dot8(s6, w, base, d, x + 6 * cols, a[6 * blocks]);
                s7 = dot8(s7, w, base, d, x + 7 * cols, a[7 * blocks]);
            }
            float* dst = output + t * stride + r;
            store2(dst + 0 * stride, s0);
            store2(dst + 1 * stride, s1);
            store2(dst + 2 * stride, s2);
            store2(dst + 3 * stride, s3);
            store2(dst + 4 * stride, s4);
            store2(dst + 5 * stride, s5);
            store2(dst + 6 * stride, s6);
            store2(dst + 7 * stride, s7);
        }
    }
    if (rows != pairs && bulk)
        avx2_q8_0_gemm(weights + pairs * blocks * 34, 1, cols, codes, scales, bulk, output + pairs, stride);
    if (tokens != bulk)
        avx2_q8_0_gemm(weights, rows, cols, codes + bulk * cols, scales + bulk * blocks,
                       tokens - bulk, output + bulk * stride, stride);
}

// Unsigned Q4/Q5 codes pair directly with signed Q8 activations. Accumulate
// the affine correction separately in the same block order as AVX2.
void avx512_qnk_q8_row_multi(DType dtype, const uint8_t* weights, size_t block_stride,
                             uint32_t block_count, const int8_t* const* input_rows,
                             const float* input_scales, const int32_t* input_sums,
                             size_t token_count, float* output, size_t output_stride) noexcept
{
    const bool q5 = dtype == DType::Q5_0 || dtype == DType::Q5_1;
    if (token_count != 4 || (!q5 && dtype != DType::Q4_0 && dtype != DType::Q4_1)
        || !weights || !input_rows || !input_scales || !input_sums || !output || !block_count)
    {
        avx2_qnk_q8_row_multi(dtype, weights, block_stride, block_count, input_rows,
                              input_scales, input_sums, token_count, output, output_stride);
        return;
    }
    const bool affine = dtype == DType::Q4_1 || dtype == DType::Q5_1;
    const size_t start = affine ? 4 : 2;
    const size_t offset = start + (q5 ? 4 : 0);
    const float bias = affine ? 0.0f : (q5 ? 16.0f : 8.0f);
    const uint32_t high_mask = q5 ? 0xffffffffu : 0u;
    const __m128i mask = _mm_set1_epi8(15);
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    __m128 fix = _mm_setzero_ps();
    for (size_t b = 0; b < block_count; ++b)
    {
        const uint8_t* p = weights + b * block_stride;
        const __m128i u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + offset));
        const __m128i lo = _mm_and_si128(u, mask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(u, 4), mask);
        const uint32_t high = qnk_x86_load_u32(p + start) & high_mask;
        const __m256i w = _mm256_or_si256(_mm256_set_m128i(hi, lo), _mm256_maskz_set1_epi8(high, 16));
        const float d = load_f16_vnni(p);
        const float m = affine ? load_f16_vnni(p + 2) : 0.0f;
        const float* x = input_scales + b;
        const int32_t* z = input_sums + b;
        const __m128 a = _mm_setr_ps(x[0], x[block_count], x[2 * block_count], x[3 * block_count]);
        const __m128i sums = _mm_setr_epi32(z[0], z[block_count], z[2 * block_count], z[3 * block_count]);
        const __m128 correction = _mm_mul_ps(_mm_set1_ps(m - d * bias), a);
        fix = _mm_add_ps(fix, _mm_mul_ps(correction, _mm_cvtepi32_ps(sums)));
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_rows[0] + b * 32));
        const __m256i v0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x0);
        s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v0), _mm256_set1_ps(d * x[0 * block_count]), s0);
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_rows[1] + b * 32));
        const __m256i v1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x1);
        s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v1), _mm256_set1_ps(d * x[1 * block_count]), s1);
        const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_rows[2] + b * 32));
        const __m256i v2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x2);
        s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v2), _mm256_set1_ps(d * x[2 * block_count]), s2);
        const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_rows[3] + b * 32));
        const __m256i v3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x3);
        s3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v3), _mm256_set1_ps(d * x[3 * block_count]), s3);
    }
    float delta[4];
    _mm_storeu_ps(delta, fix);
    output[0] = sum8(s0) + delta[0];
    output[output_stride] = sum8(s1) + delta[1];
    output[2 * output_stride] = sum8(s2) + delta[2];
    output[3 * output_stride] = sum8(s3) + delta[3];
}

static inline float hsum_ps_vnni(__m512 value) noexcept
{
    const __m256 halves = _mm256_add_ps(_mm512_castps512_ps256(value), _mm512_extractf32x8_ps(value, 1));
    const __m128 low = _mm256_castps256_ps128(halves);
    const __m128 high = _mm256_extractf128_ps(halves, 1);
    const __m128 pairs = _mm_add_ps(low, high);
    const __m128 shuffled = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
    return _mm_cvtss_f32(_mm_add_ss(shuffled, _mm_movehdup_ps(shuffled)));
}

static inline int32_t hsum_epi32(__m256i value) noexcept
{
    const __m128i low = _mm256_castsi256_si128(value);
    const __m128i high = _mm256_extracti128_si256(value, 1);
    const __m128i pairs = _mm_add_epi32(low, high);
    const __m128i shuffled = _mm_add_epi32(pairs, _mm_shuffle_epi32(pairs, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(_mm_add_epi32(shuffled, _mm_shuffle_epi32(shuffled, _MM_SHUFFLE(2, 3, 0, 1))));
}

static inline __m512i pair_epi32(__m256i low, __m256i high) noexcept
{
    return _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1);
}

static inline uint32_t iq_sign_u32(uint32_t packed_signs, uint32_t base_shift) noexcept
{
    return static_cast<uint32_t>(ksigns_iq2xs[(packed_signs >> base_shift) & 127u])
           | (static_cast<uint32_t>(ksigns_iq2xs[(packed_signs >> (base_shift + 7u)) & 127u]) << 8)
           | (static_cast<uint32_t>(ksigns_iq2xs[(packed_signs >> (base_shift + 14u)) & 127u]) << 16)
           | (static_cast<uint32_t>(ksigns_iq2xs[(packed_signs >> (base_shift + 21u)) & 127u]) << 24);
}

static inline float k4_minimum(const uint8_t* mins, const uint8_t* q8, float dmin) noexcept
{
    const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + kQ8kBsumsOffset));
    const __m256i bsum32 = _mm256_madd_epi16(bsums, _mm256_set1_epi16(1));
    const __m256i mins32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mins)));
    return dmin * static_cast<float>(hsum_epi32(_mm256_mullo_epi32(bsum32, mins32)));
}

static float dot_q4k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float q8_scale = load_q8k_scale(q8);
    const float d = q8_scale * load_f16_vnni(block);
    const float dmin = -q8_scale * load_f16_vnni(block + 2);
    uint32_t packed_scales[4] = {};
    qnk_x86_unpack_k4_scales(block + 4, packed_scales);
    const uint8_t* scale_bytes = reinterpret_cast<const uint8_t*>(packed_scales);
    const float minimum_correction = k4_minimum(scale_bytes + 8, q8, dmin);

    alignas(64) float scales[8];
    _mm256_store_ps(scales,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scale_bytes)))),
                                  _mm256_set1_ps(d)));

    const uint8_t* codes = block + 16;
    const uint8_t* activations = q8 + kQ8kValuesOffset;
    __m512 accumulator = _mm512_setzero_ps();
    for (uint32_t group = 0; group < 4; ++group)
    {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
        codes += 32;
        const __m256i low = _mm256_and_si256(packed, _mm256_set1_epi8(0x0f));
        const __m256i high = _mm256_and_si256(_mm256_srli_epi16(packed, 4), _mm256_set1_epi8(0x0f));
        const __m512i input_codes = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;
        const __m512i products = _mm512_dpbusd_epi32(_mm512_setzero_si512(), pair_epi32(low, high), input_codes);
        const __m512 scale_low = _mm512_set1_ps(scales[group * 2]);
        const __m512 scale_high = _mm512_set1_ps(scales[group * 2 + 1]);
        accumulator = _mm512_fmadd_ps(_mm512_mask_blend_ps(0xff00, scale_low, scale_high),
                                      _mm512_cvtepi32_ps(products),
                                      accumulator);
    }
    return hsum_ps_vnni(accumulator) + minimum_correction;
}

static float dot_q5k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float q8_scale = load_q8k_scale(q8);
    const float d = q8_scale * load_f16_vnni(block);
    const float dmin = -q8_scale * load_f16_vnni(block + 2);
    uint32_t packed_scales[4] = {};
    qnk_x86_unpack_k4_scales(block + 4, packed_scales);
    const uint8_t* scale_bytes = reinterpret_cast<const uint8_t*>(packed_scales);
    const float minimum_correction = k4_minimum(scale_bytes + 8, q8, dmin);

    alignas(64) float scales[8];
    _mm256_store_ps(scales,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scale_bytes)))),
                                  _mm256_set1_ps(d)));

    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i bit_mask = _mm256_set1_epi8(16);
    const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 16));
    const uint8_t* codes = block + 48;
    const uint8_t* activations = q8 + kQ8kValuesOffset;
    __m512 accumulator = _mm512_setzero_ps();
    for (uint32_t group = 0; group < 4; ++group)
    {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
        codes += 32;
        const int low_bit = static_cast<int>(2 * group);
        const __m256i low_mask = _mm256_set1_epi8(static_cast<char>(1u << low_bit));
        const __m256i high_mask = _mm256_set1_epi8(static_cast<char>(1u << (low_bit + 1)));
        const __m256i low_high = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, low_mask), low_bit), 4),
                                                  bit_mask);
        const __m256i high_high = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, high_mask), low_bit + 1), 4),
                                                   bit_mask);
        const __m256i low_codes = _mm256_add_epi8(_mm256_and_si256(packed, nibble_mask), low_high);
        const __m256i high_codes = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble_mask), high_high);
        const __m512i input_codes = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;
        const __m512i products = _mm512_dpbusd_epi32(_mm512_setzero_si512(), pair_epi32(low_codes, high_codes), input_codes);
        const __m512 scale_low = _mm512_set1_ps(scales[group * 2]);
        const __m512 scale_high = _mm512_set1_ps(scales[group * 2 + 1]);
        accumulator = _mm512_fmadd_ps(_mm512_mask_blend_ps(0xff00, scale_low, scale_high),
                                      _mm512_cvtepi32_ps(products),
                                      accumulator);
    }
    return hsum_ps_vnni(accumulator) + minimum_correction;
}

static float dot_q6k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float q8_scale = load_q8k_scale(q8);
    const float d = q8_scale * load_f16_vnni(block + 208);

    const __m128i scales128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 192));
    const __m512i scales32 = _mm512_cvtepi8_epi32(scales128);
    const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + kQ8kBsumsOffset));
    const __m512i bsums32 = _mm512_cvtepi16_epi32(q8sums);
    const __m512i bias_products = _mm512_mullo_epi32(scales32, bsums32);
    // Codes carry a +32 bias: subtract 32 * sum(scale_g * bsum_g).
    const int32_t bias = _mm512_reduce_add_epi32(_mm512_slli_epi32(bias_products, 5));
    const float bias_correction = -d * static_cast<float>(bias);

    const __m512i scale_indices = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1,
                                                    2, 2, 2, 2, 3, 3, 3, 3);
    alignas(64) float block_scales[16];
    _mm512_store_ps(block_scales, _mm512_mul_ps(_mm512_cvtepi32_ps(scales32), _mm512_set1_ps(d)));

    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const uint8_t* low_bits = block;
    const uint8_t* high_bits = block + 128;
    const uint8_t* activations = q8 + kQ8kValuesOffset;
    __m512 accumulator = _mm512_setzero_ps();
    for (uint32_t half = 0; half < 2; ++half)
    {
        const __m256i packed_first = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low_bits));
        const __m256i packed_second = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low_bits + 32));
        low_bits += 64;
        const __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(high_bits));
        high_bits += 32;

        const __m256i high_0 = _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(3)), 4);
        const __m256i high_1 = _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(12)), 2);
        const __m256i high_2 = _mm256_and_si256(high, _mm256_set1_epi8(48));
        const __m256i high_3 = _mm256_srli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(static_cast<char>(0xc0))), 2);

        const __m256i codes_0 = _mm256_or_si256(_mm256_and_si256(packed_first, nibble_mask), high_0);
        const __m256i codes_1 = _mm256_or_si256(_mm256_and_si256(packed_second, nibble_mask), high_1);
        const __m256i codes_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(packed_first, 4), nibble_mask), high_2);
        const __m256i codes_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(packed_second, 4), nibble_mask), high_3);

        const __m512i input_first = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;
        const __m512i input_second = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;

        const __m512i products_first = _mm512_dpbusd_epi32(_mm512_setzero_si512(), pair_epi32(codes_0, codes_1), input_first);
        const __m512i products_second = _mm512_dpbusd_epi32(_mm512_setzero_si512(), pair_epi32(codes_2, codes_3), input_second);

        const int first_scale = static_cast<int>(half * 8);
        const __m512 scale_first = _mm512_permutexvar_ps(_mm512_add_epi32(scale_indices, _mm512_set1_epi32(first_scale)),
                                                         _mm512_load_ps(block_scales));
        const __m512 scale_second = _mm512_permutexvar_ps(_mm512_add_epi32(scale_indices, _mm512_set1_epi32(first_scale + 4)),
                                                          _mm512_load_ps(block_scales));
        accumulator = _mm512_fmadd_ps(scale_first, _mm512_cvtepi32_ps(products_first), accumulator);
        accumulator = _mm512_fmadd_ps(scale_second, _mm512_cvtepi32_ps(products_second), accumulator);
    }
    return hsum_ps_vnni(accumulator) + bias_correction;
}

static float dot_q8k_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    __m512i accumulator = _mm512_setzero_si512();
    for (uint32_t offset = 0; offset < qnk_block_elements; offset += 64)
    {
        const __m512i weights = _mm512_loadu_si512(reinterpret_cast<const void*>(block + 4 + offset));
        const __m512i inputs = _mm512_loadu_si512(reinterpret_cast<const void*>(q8 + kQ8kValuesOffset + offset));
        const __m512i absolute = _mm512_abs_epi8(weights);
        const __m512i negated_inputs = _mm512_sub_epi8(_mm512_setzero_si512(), inputs);
        const __m512i signed_inputs = _mm512_mask_blend_epi8(_mm512_movepi8_mask(weights),
                                                             inputs,
                                                             negated_inputs);
        accumulator = _mm512_dpbusd_epi32(accumulator, absolute, signed_inputs);
    }
    return load_q8k_scale(block) * load_q8k_scale(q8)
           * static_cast<float>(_mm512_reduce_add_epi32(accumulator));
}

static float dot_iq2xxs_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16_vnni(block) * 0.125f;
    const uint8_t* activations = q8 + kQ8kValuesOffset;
    const __m512i zero = _mm512_setzero_si512();
    __m512i sumi = zero;
    for (uint32_t pair = 0; pair < 4; ++pair)
    {
        const uint8_t* aux0 = block + 2 + (pair * 2 + 0) * 8;
        const uint8_t* aux1 = block + 2 + (pair * 2 + 1) * 8;
        const uint32_t ss0 = qnk_x86_load_u32(aux0 + 4);
        const uint32_t ss1 = qnk_x86_load_u32(aux1 + 4);
        const int32_t db0 = static_cast<int32_t>(2u * (ss0 >> 28) + 1u);
        const int32_t db1 = static_cast<int32_t>(2u * (ss1 >> 28) + 1u);
        const __mmask64 mask64 = static_cast<__mmask64>(static_cast<uint64_t>(iq_sign_u32(ss0, 0)) | (static_cast<uint64_t>(iq_sign_u32(ss1, 0)) << 32));
        const __m512i grid64 = _mm512_set_epi64(static_cast<int64_t>(iq2xxs_grid[aux1[3]]), static_cast<int64_t>(iq2xxs_grid[aux1[2]]),
                                                static_cast<int64_t>(iq2xxs_grid[aux1[1]]), static_cast<int64_t>(iq2xxs_grid[aux1[0]]),
                                                static_cast<int64_t>(iq2xxs_grid[aux0[3]]), static_cast<int64_t>(iq2xxs_grid[aux0[2]]),
                                                static_cast<int64_t>(iq2xxs_grid[aux0[1]]), static_cast<int64_t>(iq2xxs_grid[aux0[0]]));
        const __m512i q8_64 = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;
        const __m512i signed_q8 = _mm512_mask_subs_epi8(q8_64, mask64, zero, q8_64);
        const __m512i prod32 = _mm512_dpbusd_epi32(zero, grid64, signed_q8);
        const __m512i scale_vec = _mm512_mask_blend_epi32(0xff00u, _mm512_set1_epi32(db0), _mm512_set1_epi32(db1));
        sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(prod32, scale_vec));
    }
    return d * static_cast<float>(_mm512_reduce_add_epi32(sumi));
}

static float dot_iq2xs_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16_vnni(block) * 0.125f;
    const uint8_t* qs = block + 2;
    const uint8_t* scales = block + 66;
    const uint8_t* activations = q8 + kQ8kValuesOffset;
    const __m512i zero = _mm512_setzero_si512();
    __m512i sumi = zero;
    for (uint32_t pair = 0; pair < 4; ++pair)
    {
        const uint32_t g0 = pair * 2;
        const uint32_t g1 = g0 + 1;
        const int32_t db0 = static_cast<int32_t>(2u * (scales[g0] & 0x0fu) + 1u);
        const int32_t db1 = static_cast<int32_t>(2u * (scales[g0] >> 4) + 1u);
        const int32_t db2 = static_cast<int32_t>(2u * (scales[g1] & 0x0fu) + 1u);
        const int32_t db3 = static_cast<int32_t>(2u * (scales[g1] >> 4) + 1u);
        const uint16_t c0 = qnk_x86_load_u16(qs + (g0 * 4 + 0) * 2);
        const uint16_t c1 = qnk_x86_load_u16(qs + (g0 * 4 + 1) * 2);
        const uint16_t c2 = qnk_x86_load_u16(qs + (g0 * 4 + 2) * 2);
        const uint16_t c3 = qnk_x86_load_u16(qs + (g0 * 4 + 3) * 2);
        const uint16_t c4 = qnk_x86_load_u16(qs + (g1 * 4 + 0) * 2);
        const uint16_t c5 = qnk_x86_load_u16(qs + (g1 * 4 + 1) * 2);
        const uint16_t c6 = qnk_x86_load_u16(qs + (g1 * 4 + 2) * 2);
        const uint16_t c7 = qnk_x86_load_u16(qs + (g1 * 4 + 3) * 2);
        const uint32_t s0 = static_cast<uint32_t>(ksigns_iq2xs[c0 >> 9])
                            | (static_cast<uint32_t>(ksigns_iq2xs[c1 >> 9]) << 8)
                            | (static_cast<uint32_t>(ksigns_iq2xs[c2 >> 9]) << 16)
                            | (static_cast<uint32_t>(ksigns_iq2xs[c3 >> 9]) << 24);
        const uint32_t s1 = static_cast<uint32_t>(ksigns_iq2xs[c4 >> 9])
                            | (static_cast<uint32_t>(ksigns_iq2xs[c5 >> 9]) << 8)
                            | (static_cast<uint32_t>(ksigns_iq2xs[c6 >> 9]) << 16)
                            | (static_cast<uint32_t>(ksigns_iq2xs[c7 >> 9]) << 24);
        const __mmask64 mask64 = static_cast<__mmask64>(static_cast<uint64_t>(s0) | (static_cast<uint64_t>(s1) << 32));
        const __m512i grid64 = _mm512_set_epi64(static_cast<int64_t>(iq2xs_grid[c7 & 511u]), static_cast<int64_t>(iq2xs_grid[c6 & 511u]),
                                                static_cast<int64_t>(iq2xs_grid[c5 & 511u]), static_cast<int64_t>(iq2xs_grid[c4 & 511u]),
                                                static_cast<int64_t>(iq2xs_grid[c3 & 511u]), static_cast<int64_t>(iq2xs_grid[c2 & 511u]),
                                                static_cast<int64_t>(iq2xs_grid[c1 & 511u]), static_cast<int64_t>(iq2xs_grid[c0 & 511u]));
        const __m512i q8_64 = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;
        const __m512i signed_q8 = _mm512_mask_subs_epi8(q8_64, mask64, zero, q8_64);
        const __m512i prod32 = _mm512_dpbusd_epi32(zero, grid64, signed_q8);
        const __m512i scale_low = _mm512_mask_blend_epi32(0x00f0u, _mm512_set1_epi32(db0), _mm512_set1_epi32(db1));
        const __m512i scale_high = _mm512_mask_blend_epi32(0xf000u, _mm512_set1_epi32(db2), _mm512_set1_epi32(db3));
        const __m512i scale_vec = _mm512_mask_blend_epi32(0xff00u, scale_low, scale_high);
        sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(prod32, scale_vec));
    }
    return d * static_cast<float>(_mm512_reduce_add_epi32(sumi));
}

static float dot_iq2s_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16_vnni(block) * 0.125f;
    const uint8_t* qs = block + 2;
    const uint8_t* signs = block + 34;
    const uint8_t* qh = block + 66;
    const uint8_t* scales = block + 74;
    const uint8_t* activations = q8 + kQ8kValuesOffset;
    const __m512i zero = _mm512_setzero_si512();
    __m512i sumi = zero;
    for (uint32_t pair = 0; pair < 4; ++pair)
    {
        const uint32_t g0 = pair * 2;
        const uint32_t g1 = g0 + 1;
        const int32_t db0 = static_cast<int32_t>(2u * (scales[g0] & 0x0fu) + 1u);
        const int32_t db1 = static_cast<int32_t>(2u * (scales[g0] >> 4) + 1u);
        const int32_t db2 = static_cast<int32_t>(2u * (scales[g1] & 0x0fu) + 1u);
        const int32_t db3 = static_cast<int32_t>(2u * (scales[g1] >> 4) + 1u);
        const uint32_t qh0 = qh[g0];
        const uint32_t qh1 = qh[g1];
        const uint32_t c0 = qs[0] | ((qh0 << 8) & 0x300u);
        const uint32_t c1 = qs[1] | ((qh0 << 6) & 0x300u);
        const uint32_t c2 = qs[2] | ((qh0 << 4) & 0x300u);
        const uint32_t c3 = qs[3] | ((qh0 << 2) & 0x300u);
        const uint32_t c4 = qs[4] | ((qh1 << 8) & 0x300u);
        const uint32_t c5 = qs[5] | ((qh1 << 6) & 0x300u);
        const uint32_t c6 = qs[6] | ((qh1 << 4) & 0x300u);
        const uint32_t c7 = qs[7] | ((qh1 << 2) & 0x300u);
        qs += 8;
        uint64_t mask64 = 0;
        std::memcpy(&mask64, signs, sizeof(mask64));
        signs += 8;
        const __m512i grid64 = _mm512_set_epi64(static_cast<int64_t>(iq2s_grid[c7]), static_cast<int64_t>(iq2s_grid[c6]),
                                                static_cast<int64_t>(iq2s_grid[c5]), static_cast<int64_t>(iq2s_grid[c4]),
                                                static_cast<int64_t>(iq2s_grid[c3]), static_cast<int64_t>(iq2s_grid[c2]),
                                                static_cast<int64_t>(iq2s_grid[c1]), static_cast<int64_t>(iq2s_grid[c0]));
        const __m512i q8_64 = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;
        const __m512i signed_q8 = _mm512_mask_subs_epi8(q8_64, static_cast<__mmask64>(mask64), zero, q8_64);
        const __m512i prod32 = _mm512_dpbusd_epi32(zero, grid64, signed_q8);
        const __m512i scale_low = _mm512_mask_blend_epi32(0x00f0u, _mm512_set1_epi32(db0), _mm512_set1_epi32(db1));
        const __m512i scale_high = _mm512_mask_blend_epi32(0xf000u, _mm512_set1_epi32(db2), _mm512_set1_epi32(db3));
        const __m512i scale_vec = _mm512_mask_blend_epi32(0xff00u, scale_low, scale_high);
        sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(prod32, scale_vec));
    }
    return d * static_cast<float>(_mm512_reduce_add_epi32(sumi));
}

static float dot_iq3xxs_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16_vnni(block) * 0.25f;
    const uint8_t* qs = block + 2;
    const uint8_t* scales_and_signs = block + 66;
    const uint8_t* activations = q8 + kQ8kValuesOffset;
    const __m512i zero = _mm512_setzero_si512();
    __m512i sumi = zero;
    for (uint32_t pair = 0; pair < 4; ++pair)
    {
        const uint32_t p0 = qnk_x86_load_u32(scales_and_signs + (pair * 2 + 0) * 4);
        const uint32_t p1 = qnk_x86_load_u32(scales_and_signs + (pair * 2 + 1) * 4);
        const int32_t db0 = static_cast<int32_t>(2u * (p0 >> 28) + 1u);
        const int32_t db1 = static_cast<int32_t>(2u * (p1 >> 28) + 1u);
        const __mmask64 mask64 = static_cast<__mmask64>(static_cast<uint64_t>(iq_sign_u32(p0, 0)) | (static_cast<uint64_t>(iq_sign_u32(p1, 0)) << 32));
        const uint8_t* gqs = qs + pair * 16;
        const __m512i grid64 = _mm512_set_epi32(static_cast<int>(iq3xxs_grid[gqs[15]]), static_cast<int>(iq3xxs_grid[gqs[14]]),
                                                static_cast<int>(iq3xxs_grid[gqs[13]]), static_cast<int>(iq3xxs_grid[gqs[12]]),
                                                static_cast<int>(iq3xxs_grid[gqs[11]]), static_cast<int>(iq3xxs_grid[gqs[10]]),
                                                static_cast<int>(iq3xxs_grid[gqs[9]]), static_cast<int>(iq3xxs_grid[gqs[8]]),
                                                static_cast<int>(iq3xxs_grid[gqs[7]]), static_cast<int>(iq3xxs_grid[gqs[6]]),
                                                static_cast<int>(iq3xxs_grid[gqs[5]]), static_cast<int>(iq3xxs_grid[gqs[4]]),
                                                static_cast<int>(iq3xxs_grid[gqs[3]]), static_cast<int>(iq3xxs_grid[gqs[2]]),
                                                static_cast<int>(iq3xxs_grid[gqs[1]]), static_cast<int>(iq3xxs_grid[gqs[0]]));
        const __m512i q8_64 = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;
        const __m512i signed_q8 = _mm512_mask_subs_epi8(q8_64, mask64, zero, q8_64);
        const __m512i prod32 = _mm512_dpbusd_epi32(zero, grid64, signed_q8);
        const __m512i scale_vec = _mm512_mask_blend_epi32(0xff00u, _mm512_set1_epi32(db0), _mm512_set1_epi32(db1));
        sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(prod32, scale_vec));
    }
    return d * static_cast<float>(_mm512_reduce_add_epi32(sumi));
}

static float dot_iq3s_q8k(const uint8_t* block, const uint8_t* q8) noexcept
{
    const float d = load_q8k_scale(q8) * load_f16_vnni(block);
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 66;
    const uint8_t* signs = block + 74;
    const uint8_t* scales = block + 106;
    const uint8_t* activations = q8 + kQ8kValuesOffset;
    const __m512i zero = _mm512_setzero_si512();
    __m512i sumi = zero;
    for (uint32_t pair = 0; pair < 4; ++pair)
    {
        const int32_t db0 = static_cast<int32_t>(1u + 2u * (scales[pair] & 0x0fu));
        const int32_t db1 = static_cast<int32_t>(1u + 2u * (scales[pair] >> 4));
        const uint32_t high0 = qh[pair * 2];
        const uint32_t high1 = qh[pair * 2 + 1];
        const uint8_t* pqs = qs + pair * 16;
        uint64_t mask64 = 0;
        std::memcpy(&mask64, signs + pair * 8, sizeof(mask64));
        const __m512i grid64 = _mm512_set_epi32(static_cast<int>(iq3s_grid[pqs[15] | ((high1 << 1) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[14] | ((high1 << 2) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[13] | ((high1 << 3) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[12] | ((high1 << 4) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[11] | ((high1 << 5) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[10] | ((high1 << 6) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[9] | ((high1 << 7) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[8] | ((high1 << 8) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[7] | ((high0 << 1) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[6] | ((high0 << 2) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[5] | ((high0 << 3) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[4] | ((high0 << 4) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[3] | ((high0 << 5) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[2] | ((high0 << 6) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[1] | ((high0 << 7) & 0x100u)]),
                                                static_cast<int>(iq3s_grid[pqs[0] | ((high0 << 8) & 0x100u)]));
        const __m512i q8_64 = _mm512_loadu_si512(reinterpret_cast<const void*>(activations));
        activations += 64;
        const __m512i signed_q8 = _mm512_mask_subs_epi8(q8_64, static_cast<__mmask64>(mask64), zero, q8_64);
        const __m512i prod32 = _mm512_dpbusd_epi32(zero, grid64, signed_q8);
        const __m512i scale_vec = _mm512_mask_blend_epi32(0xff00u, _mm512_set1_epi32(db0), _mm512_set1_epi32(db1));
        sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(prod32, scale_vec));
    }
    return d * static_cast<float>(_mm512_reduce_add_epi32(sumi));
}

static float row_q8k_strided(DType dtype,
                             const uint8_t* weights,
                             size_t block_stride,
                             uint32_t block_count,
                             const uint8_t* q8_blocks,
                             size_t q8_block_stride) noexcept
{
    switch (dtype)
    {
    case DType::Q4K: NCNN_MOE_AVX512_Q8K_LOOP(dot_q4k_q8k);
    case DType::Q5K: NCNN_MOE_AVX512_Q8K_LOOP(dot_q5k_q8k);
    case DType::Q6K: NCNN_MOE_AVX512_Q8K_LOOP(dot_q6k_q8k);
    case DType::Q8K: NCNN_MOE_AVX512_Q8K_LOOP(dot_q8k_q8k);
    case DType::IQ2XXS: NCNN_MOE_AVX512_Q8K_LOOP(dot_iq2xxs_q8k);
    case DType::IQ2XS: NCNN_MOE_AVX512_Q8K_LOOP(dot_iq2xs_q8k);
    case DType::IQ2S: NCNN_MOE_AVX512_Q8K_LOOP(dot_iq2s_q8k);
    case DType::IQ3XXS: NCNN_MOE_AVX512_Q8K_LOOP(dot_iq3xxs_q8k);
    case DType::IQ3S: NCNN_MOE_AVX512_Q8K_LOOP(dot_iq3s_q8k);
    default:
        // Q2_K/Q3_K/IQ4_XS keep AVX2 maddubs kernels: VNNI has no throughput gain here.
        if (q8_block_stride == kQ8kBlockBytes)
            return avx2_qnk_q8k_row(dtype, weights, block_stride, block_count, q8_blocks);
        float sum = 0.0f;
        for (uint32_t block = 0; block < block_count; ++block)
        {
            sum += avx2_qnk_q8k_row(dtype, weights + static_cast<size_t>(block) * block_stride,
                                    block_stride, 1, q8_blocks + static_cast<size_t>(block) * q8_block_stride);
        }
        return sum;
    }
}

static void row_q4k_q8k_batch4(const uint8_t* weights,
                               size_t block_stride,
                               uint32_t block_count,
                               const uint8_t* const* q8_rows,
                               size_t q8_block_stride,
                               float* output,
                               size_t output_stride) noexcept
{
    __m512 accumulators[4];
    __m512 block_sums[4];
    float corrections[4] = {};
    for (int token = 0; token < 4; ++token)
    {
        accumulators[token] = _mm512_setzero_ps();
        block_sums[token] = _mm512_setzero_ps();
    }
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const uint8_t* encoded = weights + static_cast<size_t>(block) * block_stride;
        const float d = load_f16_vnni(encoded);
        const float dmin = load_f16_vnni(encoded + 2);
        uint32_t packed_scales[4] = {};
        qnk_x86_unpack_k4_scales(encoded + 4, packed_scales);
        const uint8_t* scale_bytes = reinterpret_cast<const uint8_t*>(packed_scales);
        const __m256i mins32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scale_bytes + 8)));
        alignas(64) float scales[8];
        _mm256_store_ps(scales, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scale_bytes)))),
                                              _mm256_set1_ps(d)));

        const uint8_t* q8_values[4];
        float q8_scales[4];
        for (int token = 0; token < 4; ++token)
        {
            const uint8_t* q8_row = q8_rows[token] + static_cast<size_t>(block) * q8_block_stride;
            q8_values[token] = q8_row + kQ8kValuesOffset;
            q8_scales[token] = load_q8k_scale(q8_row);
            const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_row + kQ8kBsumsOffset));
            const __m256i products = _mm256_mullo_epi32(_mm256_madd_epi16(bsums, ones16), mins32);
            corrections[token] += -dmin * q8_scales[token] * static_cast<float>(hsum_epi32(products));
        }

        const uint8_t* codes = encoded + 16;
        for (uint32_t group = 0; group < 4; ++group)
        {
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
            codes += 32;
            const __m256i low = _mm256_and_si256(packed, nibble_mask);
            const __m256i high = _mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble_mask);
            const __m512i weight_codes = pair_epi32(low, high);
            const __m512 weight_scale = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(scales[group * 2]),
                                                             _mm512_set1_ps(scales[group * 2 + 1]));
            for (int token = 0; token < 4; ++token)
            {
                const __m512i input_codes = _mm512_loadu_si512(reinterpret_cast<const void*>(q8_values[token] + group * 64));
                const __m512i products = _mm512_dpbusd_epi32(_mm512_setzero_si512(), weight_codes, input_codes);
                block_sums[token] = _mm512_fmadd_ps(weight_scale, _mm512_cvtepi32_ps(products), block_sums[token]);
            }
        }
        for (int token = 0; token < 4; ++token)
        {
            accumulators[token] = _mm512_fmadd_ps(_mm512_set1_ps(q8_scales[token]), block_sums[token], accumulators[token]);
            block_sums[token] = _mm512_setzero_ps();
        }
    }
    for (uint32_t token = 0; token < 4; ++token)
        output[static_cast<size_t>(token) * output_stride] = hsum_ps_vnni(accumulators[token]) + corrections[token];
}

static void row_q5k_q8k_batch4(const uint8_t* weights,
                               size_t block_stride,
                               uint32_t block_count,
                               const uint8_t* const* q8_rows,
                               size_t q8_block_stride,
                               float* output,
                               size_t output_stride) noexcept
{
    __m512 accumulators[4];
    __m512 block_sums[4];
    float corrections[4] = {};
    for (int token = 0; token < 4; ++token)
    {
        accumulators[token] = _mm512_setzero_ps();
        block_sums[token] = _mm512_setzero_ps();
    }
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i bit_mask = _mm256_set1_epi8(16);
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const uint8_t* encoded = weights + static_cast<size_t>(block) * block_stride;
        const float d = load_f16_vnni(encoded);
        const float dmin = load_f16_vnni(encoded + 2);
        uint32_t packed_scales[4] = {};
        qnk_x86_unpack_k4_scales(encoded + 4, packed_scales);
        const uint8_t* scale_bytes = reinterpret_cast<const uint8_t*>(packed_scales);
        const __m256i mins32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scale_bytes + 8)));
        alignas(64) float scales[8];
        _mm256_store_ps(scales, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scale_bytes)))),
                                              _mm256_set1_ps(d)));

        const uint8_t* q8_values[4];
        float q8_scales[4];
        for (int token = 0; token < 4; ++token)
        {
            const uint8_t* q8_row = q8_rows[token] + static_cast<size_t>(block) * q8_block_stride;
            q8_values[token] = q8_row + kQ8kValuesOffset;
            q8_scales[token] = load_q8k_scale(q8_row);
            const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_row + kQ8kBsumsOffset));
            const __m256i products = _mm256_mullo_epi32(_mm256_madd_epi16(bsums, ones16), mins32);
            corrections[token] += -dmin * q8_scales[token] * static_cast<float>(hsum_epi32(products));
        }

        const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(encoded + 16));
        const uint8_t* codes = encoded + 48;
        for (uint32_t group = 0; group < 4; ++group)
        {
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
            codes += 32;
            const int bit = static_cast<int>(2 * group);
            const __m256i low_mask = _mm256_set1_epi8(static_cast<char>(1u << bit));
            const __m256i high_mask = _mm256_set1_epi8(static_cast<char>(1u << (bit + 1)));
            const __m256i low_high = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, low_mask), bit), 4),
                                                      bit_mask);
            const __m256i high_high = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, high_mask), bit + 1), 4),
                                                       bit_mask);
            const __m256i low_codes = _mm256_add_epi8(_mm256_and_si256(packed, nibble_mask), low_high);
            const __m256i high_codes = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble_mask), high_high);
            const __m512i weight_codes = pair_epi32(low_codes, high_codes);
            const __m512 weight_scale = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(scales[group * 2]),
                                                             _mm512_set1_ps(scales[group * 2 + 1]));
            for (int token = 0; token < 4; ++token)
            {
                const __m512i input_codes = _mm512_loadu_si512(reinterpret_cast<const void*>(q8_values[token] + group * 64));
                const __m512i products = _mm512_dpbusd_epi32(_mm512_setzero_si512(), weight_codes, input_codes);
                block_sums[token] = _mm512_fmadd_ps(weight_scale, _mm512_cvtepi32_ps(products), block_sums[token]);
            }
        }
        for (int token = 0; token < 4; ++token)
        {
            accumulators[token] = _mm512_fmadd_ps(_mm512_set1_ps(q8_scales[token]), block_sums[token], accumulators[token]);
            block_sums[token] = _mm512_setzero_ps();
        }
    }
    for (uint32_t token = 0; token < 4; ++token)
        output[static_cast<size_t>(token) * output_stride] = hsum_ps_vnni(accumulators[token]) + corrections[token];
}

static void row_q6k_q8k_batch4(const uint8_t* weights,
                               size_t block_stride,
                               uint32_t block_count,
                               const uint8_t* const* q8_rows,
                               size_t q8_block_stride,
                               float* output,
                               size_t output_stride) noexcept
{
    __m512 accumulators[4];
    __m512 block_sums[4];
    float corrections[4] = {};
    for (int token = 0; token < 4; ++token)
    {
        accumulators[token] = _mm512_setzero_ps();
        block_sums[token] = _mm512_setzero_ps();
    }
    const __m512i scale_indices = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1,
                                                    2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const uint8_t* encoded = weights + static_cast<size_t>(block) * block_stride;
        const float d = load_f16_vnni(encoded + 208);
        const __m128i scales128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(encoded + 192));
        const __m512i scales32 = _mm512_cvtepi8_epi32(scales128);
        alignas(64) float block_scales[16];
        _mm512_store_ps(block_scales, _mm512_mul_ps(_mm512_cvtepi32_ps(scales32), _mm512_set1_ps(d)));

        const uint8_t* q8_values[4];
        float q8_scales[4];
        for (int token = 0; token < 4; ++token)
        {
            const uint8_t* q8_row = q8_rows[token] + static_cast<size_t>(block) * q8_block_stride;
            q8_values[token] = q8_row + kQ8kValuesOffset;
            q8_scales[token] = load_q8k_scale(q8_row);
            const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_row + kQ8kBsumsOffset));
            const __m512i bsums32 = _mm512_cvtepi16_epi32(bsums);
            const __m512i products = _mm512_mullo_epi32(scales32, bsums32);
            corrections[token] += -d * q8_scales[token] * 32.0f
                                  * static_cast<float>(_mm512_reduce_add_epi32(products));
        }

        const uint8_t* low_bits = encoded;
        const uint8_t* high_bits = encoded + 128;
        for (uint32_t half = 0; half < 2; ++half)
        {
            const __m256i packed_first = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low_bits));
            const __m256i packed_second = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low_bits + 32));
            low_bits += 64;
            const __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(high_bits));
            high_bits += 32;

            const __m256i high_0 = _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(3)), 4);
            const __m256i high_1 = _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(12)), 2);
            const __m256i high_2 = _mm256_and_si256(high, _mm256_set1_epi8(48));
            const __m256i high_3 = _mm256_srli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(static_cast<char>(0xc0))), 2);

            const __m256i codes_0 = _mm256_or_si256(_mm256_and_si256(packed_first, nibble_mask), high_0);
            const __m256i codes_1 = _mm256_or_si256(_mm256_and_si256(packed_second, nibble_mask), high_1);
            const __m256i codes_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(packed_first, 4), nibble_mask), high_2);
            const __m256i codes_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(packed_second, 4), nibble_mask), high_3);

            const __m512i weight_codes_first = pair_epi32(codes_0, codes_1);
            const __m512i weight_codes_second = pair_epi32(codes_2, codes_3);
            const int first_scale = static_cast<int>(half * 8);
            const __m512 scale_first = _mm512_permutexvar_ps(_mm512_add_epi32(scale_indices, _mm512_set1_epi32(first_scale)),
                                                             _mm512_load_ps(block_scales));
            const __m512 scale_second = _mm512_permutexvar_ps(_mm512_add_epi32(scale_indices, _mm512_set1_epi32(first_scale + 4)),
                                                              _mm512_load_ps(block_scales));
            for (int token = 0; token < 4; ++token)
            {
                const __m512i input_first = _mm512_loadu_si512(reinterpret_cast<const void*>(q8_values[token] + half * 128));
                const __m512i input_second = _mm512_loadu_si512(reinterpret_cast<const void*>(q8_values[token] + half * 128 + 64));
                const __m512i products_first = _mm512_dpbusd_epi32(_mm512_setzero_si512(), weight_codes_first, input_first);
                const __m512i products_second = _mm512_dpbusd_epi32(_mm512_setzero_si512(), weight_codes_second, input_second);
                block_sums[token] = _mm512_fmadd_ps(scale_first, _mm512_cvtepi32_ps(products_first), block_sums[token]);
                block_sums[token] = _mm512_fmadd_ps(scale_second, _mm512_cvtepi32_ps(products_second), block_sums[token]);
            }
        }
        for (int token = 0; token < 4; ++token)
        {
            accumulators[token] = _mm512_fmadd_ps(_mm512_set1_ps(q8_scales[token]), block_sums[token], accumulators[token]);
            block_sums[token] = _mm512_setzero_ps();
        }
    }
    for (uint32_t token = 0; token < 4; ++token)
        output[static_cast<size_t>(token) * output_stride] = hsum_ps_vnni(accumulators[token]) + corrections[token];
}

static inline void repack_k4_scale_min(const uint8_t* packed0,
                                       const uint8_t* packed1,
                                       __m512 d,
                                       __m512 dmin,
                                       __m512& scale,
                                       __m512& minimum) noexcept
{
    uint32_t unpacked0[4] = {};
    uint32_t unpacked1[4] = {};
    qnk_x86_unpack_k4_scales(packed0, unpacked0);
    qnk_x86_unpack_k4_scales(packed1, unpacked1);
    const uint8_t* bytes0 = reinterpret_cast<const uint8_t*>(unpacked0);
    const uint8_t* bytes1 = reinterpret_cast<const uint8_t*>(unpacked1);
    int64_t low = 0;
    int64_t high = 0;
    std::memcpy(&low, bytes0, sizeof(low));
    std::memcpy(&high, bytes1, sizeof(high));
    scale = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x(high, low))), d);
    std::memcpy(&low, bytes0 + 8, sizeof(low));
    std::memcpy(&high, bytes1 + 8, sizeof(high));
    minimum = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x(high, low))), dmin);
}

static inline __m512 load_repack_f16x16(const uint8_t* base0, const uint8_t* base1, uint32_t offset) noexcept
{
    const __m256i bits = _mm256_set_m128i(_mm_loadu_si128(reinterpret_cast<const __m128i*>(base1 + offset)),
                                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(base0 + offset)));
    return _mm512_cvtph_ps(bits);
}

static inline void repack_store(float* destination, __m512 value, uint32_t valid_rows) noexcept
{
    if (valid_rows >= kRepackRowsPerTile)
        _mm512_storeu_ps(destination, value);
    else
        _mm512_mask_storeu_ps(destination, static_cast<__mmask16>((1u << valid_rows) - 1u), value);
}

static inline void load_repack_activation(const uint8_t* act, QnKRepackAct& header) noexcept
{
    std::memcpy(header.scale, act, sizeof(header.scale));
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t token = 0; token < 4; ++token)
    {
        const __m256i bsums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act + kRepackQ8kx4BsumsOffset + token * 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(header.bsum[token]), _mm256_madd_epi16(bsums, ones));
    }
}

static void repack_q4k_tile16x4(const uint8_t* base0,
                                const uint8_t* base1,
                                size_t block_stride,
                                uint32_t block_count,
                                const uint8_t* act,
                                uint32_t valid_tokens,
                                uint32_t valid_rows,
                                float* output,
                                size_t output_stride) noexcept
{
    const __m512i nibble_mask = _mm512_set1_epi8(0x0f);
    const __m512i even_index = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd_index = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    __m512 totals[4];
    for (uint32_t token = 0; token < 4; ++token)
        totals[token] = _mm512_setzero_ps();
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const uint8_t* block0 = base0 + static_cast<size_t>(block) * block_stride;
        const uint8_t* block1 = base1 + static_cast<size_t>(block) * block_stride;
        const uint8_t* act_block = act + static_cast<size_t>(block) * kRepackQ8kx4BlockBytes;
        const __m512 d = load_repack_f16x16(block0, block1, 0);
        const __m512 dmin = load_repack_f16x16(block0, block1, 16);
        QnKRepackAct header{};
        load_repack_activation(act_block, header);
        __m512 block_totals[4];
        for (uint32_t token = 0; token < 4; ++token)
            block_totals[token] = _mm512_setzero_ps();
        for (uint32_t group = 0; group < 4; ++group)
        {
            __m512i acc_low[4];
            __m512i acc_high[4];
            for (uint32_t token = 0; token < 4; ++token)
            {
                acc_low[token] = _mm512_setzero_si512();
                acc_high[token] = _mm512_setzero_si512();
            }
            for (uint32_t chunk = 0; chunk < 4; ++chunk)
            {
                const uint32_t index = group * 4 + chunk;
                const __m512i packed0 = _mm512_loadu_si512(reinterpret_cast<const void*>(block0 + 128 + index * 64));
                const __m512i packed1 = _mm512_loadu_si512(reinterpret_cast<const void*>(block1 + 128 + index * 64));
                const __m512i low0 = _mm512_and_si512(packed0, nibble_mask);
                const __m512i low1 = _mm512_and_si512(packed1, nibble_mask);
                const __m512i high0 = _mm512_and_si512(_mm512_srli_epi16(packed0, 4), nibble_mask);
                const __m512i high1 = _mm512_and_si512(_mm512_srli_epi16(packed1, 4), nibble_mask);
                const __m512i codes_low_even = _mm512_permutex2var_epi32(low0, even_index, low1);
                const __m512i codes_low_odd = _mm512_permutex2var_epi32(low0, odd_index, low1);
                const __m512i codes_high_even = _mm512_permutex2var_epi32(high0, even_index, high1);
                const __m512i codes_high_odd = _mm512_permutex2var_epi32(high0, odd_index, high1);
                const uint32_t value = group * 64 + chunk * 8;
                for (uint32_t token = 0; token < 4; ++token)
                {
                    const uint8_t* values = act_block + kRepackQ8kx4ValuesOffset + token * 4;
                    acc_low[token] = _mm512_dpbusd_epi32(acc_low[token], codes_low_even,
                                                         _mm512_set1_epi32(load_i32(values + value * 4)));
                    acc_low[token] = _mm512_dpbusd_epi32(acc_low[token], codes_low_odd,
                                                         _mm512_set1_epi32(load_i32(values + (value + 4) * 4)));
                    acc_high[token] = _mm512_dpbusd_epi32(acc_high[token], codes_high_even,
                                                          _mm512_set1_epi32(load_i32(values + (value + 32) * 4)));
                    acc_high[token] = _mm512_dpbusd_epi32(acc_high[token], codes_high_odd,
                                                          _mm512_set1_epi32(load_i32(values + (value + 36) * 4)));
                }
            }
            for (uint32_t sub = 0; sub < 2; ++sub)
            {
                const uint32_t sub_block = group * 2 + sub;
                __m512 scale = _mm512_setzero_ps();
                __m512 minimum = _mm512_setzero_ps();
                repack_k4_scale_min(block0 + 32 + sub_block * 12, block1 + 32 + sub_block * 12,
                                    d, dmin, scale, minimum);
                for (uint32_t token = 0; token < 4; ++token)
                {
                    const __m512i partial = sub == 0 ? acc_low[token] : acc_high[token];
                    block_totals[token] = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(partial), block_totals[token]);
                    block_totals[token] = _mm512_fnmadd_ps(minimum,
                                                           _mm512_set1_ps(static_cast<float>(header.bsum[token][sub_block])),
                                                           block_totals[token]);
                }
            }
        }
        for (uint32_t token = 0; token < 4; ++token)
            totals[token] = _mm512_fmadd_ps(block_totals[token], _mm512_set1_ps(header.scale[token]), totals[token]);
    }
    for (uint32_t token = 0; token < valid_tokens; ++token)
        repack_store(output + static_cast<size_t>(token) * output_stride, totals[token], valid_rows);
}

static void repack_q5k_tile16x4(const uint8_t* base0,
                                const uint8_t* base1,
                                size_t block_stride,
                                uint32_t block_count,
                                const uint8_t* act,
                                uint32_t valid_tokens,
                                uint32_t valid_rows,
                                float* output,
                                size_t output_stride) noexcept
{
    const __m512i nibble_mask = _mm512_set1_epi8(0x0f);
    const __m512i bit_mask = _mm512_set1_epi16(0x0101);
    const __m512i even_index = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd_index = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    __m512 totals[4];
    for (uint32_t token = 0; token < 4; ++token)
        totals[token] = _mm512_setzero_ps();
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const uint8_t* block0 = base0 + static_cast<size_t>(block) * block_stride;
        const uint8_t* block1 = base1 + static_cast<size_t>(block) * block_stride;
        const uint8_t* act_block = act + static_cast<size_t>(block) * kRepackQ8kx4BlockBytes;
        const __m512 d = load_repack_f16x16(block0, block1, 0);
        const __m512 dmin = load_repack_f16x16(block0, block1, 16);
        QnKRepackAct header{};
        load_repack_activation(act_block, header);
        __m512 block_totals[4];
        for (uint32_t token = 0; token < 4; ++token)
            block_totals[token] = _mm512_setzero_ps();
        for (uint32_t group = 0; group < 4; ++group)
        {
            __m512i acc_low[4];
            __m512i acc_high[4];
            for (uint32_t token = 0; token < 4; ++token)
            {
                acc_low[token] = _mm512_setzero_si512();
                acc_high[token] = _mm512_setzero_si512();
            }
            const int low_bit = static_cast<int>(group * 2);
            const int high_bit = low_bit + 1;
            for (uint32_t chunk = 0; chunk < 4; ++chunk)
            {
                const uint32_t index = group * 4 + chunk;
                const __m512i packed0 = _mm512_loadu_si512(reinterpret_cast<const void*>(block0 + 384 + index * 64));
                const __m512i packed1 = _mm512_loadu_si512(reinterpret_cast<const void*>(block1 + 384 + index * 64));
                const __m512i high_bits0 = _mm512_loadu_si512(reinterpret_cast<const void*>(block0 + 128 + chunk * 64));
                const __m512i high_bits1 = _mm512_loadu_si512(reinterpret_cast<const void*>(block1 + 128 + chunk * 64));
                const __m512i high_add0 = _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(high_bits0, low_bit), bit_mask), 4);
                const __m512i high_add1 = _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(high_bits1, low_bit), bit_mask), 4);
                const __m512i high_add_high0 = _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(high_bits0, high_bit), bit_mask), 4);
                const __m512i high_add_high1 = _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(high_bits1, high_bit), bit_mask), 4);
                const __m512i low0 = _mm512_add_epi8(_mm512_and_si512(packed0, nibble_mask), high_add0);
                const __m512i low1 = _mm512_add_epi8(_mm512_and_si512(packed1, nibble_mask), high_add1);
                const __m512i high0 = _mm512_add_epi8(_mm512_and_si512(_mm512_srli_epi16(packed0, 4), nibble_mask), high_add_high0);
                const __m512i high1 = _mm512_add_epi8(_mm512_and_si512(_mm512_srli_epi16(packed1, 4), nibble_mask), high_add_high1);
                const __m512i codes_low_even = _mm512_permutex2var_epi32(low0, even_index, low1);
                const __m512i codes_low_odd = _mm512_permutex2var_epi32(low0, odd_index, low1);
                const __m512i codes_high_even = _mm512_permutex2var_epi32(high0, even_index, high1);
                const __m512i codes_high_odd = _mm512_permutex2var_epi32(high0, odd_index, high1);
                const uint32_t value = group * 64 + chunk * 8;
                for (uint32_t token = 0; token < 4; ++token)
                {
                    const uint8_t* values = act_block + kRepackQ8kx4ValuesOffset + token * 4;
                    acc_low[token] = _mm512_dpbusd_epi32(acc_low[token], codes_low_even,
                                                         _mm512_set1_epi32(load_i32(values + value * 4)));
                    acc_low[token] = _mm512_dpbusd_epi32(acc_low[token], codes_low_odd,
                                                         _mm512_set1_epi32(load_i32(values + (value + 4) * 4)));
                    acc_high[token] = _mm512_dpbusd_epi32(acc_high[token], codes_high_even,
                                                          _mm512_set1_epi32(load_i32(values + (value + 32) * 4)));
                    acc_high[token] = _mm512_dpbusd_epi32(acc_high[token], codes_high_odd,
                                                          _mm512_set1_epi32(load_i32(values + (value + 36) * 4)));
                }
            }
            for (uint32_t sub = 0; sub < 2; ++sub)
            {
                const uint32_t sub_block = group * 2 + sub;
                __m512 scale = _mm512_setzero_ps();
                __m512 minimum = _mm512_setzero_ps();
                repack_k4_scale_min(block0 + 32 + sub_block * 12, block1 + 32 + sub_block * 12,
                                    d, dmin, scale, minimum);
                for (uint32_t token = 0; token < 4; ++token)
                {
                    const __m512i partial = sub == 0 ? acc_low[token] : acc_high[token];
                    block_totals[token] = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(partial), block_totals[token]);
                    block_totals[token] = _mm512_fnmadd_ps(minimum,
                                                           _mm512_set1_ps(static_cast<float>(header.bsum[token][sub_block])),
                                                           block_totals[token]);
                }
            }
        }
        for (uint32_t token = 0; token < 4; ++token)
            totals[token] = _mm512_fmadd_ps(block_totals[token], _mm512_set1_ps(header.scale[token]), totals[token]);
    }
    for (uint32_t token = 0; token < valid_tokens; ++token)
        repack_store(output + static_cast<size_t>(token) * output_stride, totals[token], valid_rows);
}

static void repack_q6k_tile16x4(const uint8_t* base0,
                                const uint8_t* base1,
                                size_t block_stride,
                                uint32_t block_count,
                                const uint8_t* act,
                                uint32_t valid_tokens,
                                uint32_t valid_rows,
                                float* output,
                                size_t output_stride) noexcept
{
    const __m512i nibble_mask = _mm512_set1_epi8(0x0f);
    const __m512i bit_mask = _mm512_set1_epi16(0x0303);
    const __m512i even_index = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd_index = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    __m512 totals[4];
    for (uint32_t token = 0; token < 4; ++token)
        totals[token] = _mm512_setzero_ps();
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const uint8_t* block0 = base0 + static_cast<size_t>(block) * block_stride;
        const uint8_t* block1 = base1 + static_cast<size_t>(block) * block_stride;
        const uint8_t* act_block = act + static_cast<size_t>(block) * kRepackQ8kx4BlockBytes;
        const __m512 d = load_repack_f16x16(block0, block1, 0);
        float q8_scale[4] = {};
        std::memcpy(q8_scale, act_block, sizeof(q8_scale));
        // 16-value bsums pre-multiplied by the +32 code bias.
        int32_t bsums16[4][16] = {};
        for (uint32_t token = 0; token < 4; ++token)
        {
            const __m256i values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_block + kRepackQ8kx4BsumsOffset + token * 32));
            alignas(64) int32_t lanes[16];
            _mm512_store_si512(reinterpret_cast<__m512i*>(lanes),
                               _mm512_slli_epi32(_mm512_cvtepi16_epi32(values), 5));
            std::memcpy(bsums16[token], lanes, sizeof(lanes));
        }
        __m512 block_totals[4];
        for (uint32_t token = 0; token < 4; ++token)
            block_totals[token] = _mm512_setzero_ps();
        for (uint32_t quarter = 0; quarter < 8; ++quarter)
        {
            const uint32_t chunk_base = (quarter / 4) * 8 + (quarter % 2) * 4;
            const int shift = static_cast<int>((quarter % 4) * 2);
            const bool high_nibble = (quarter % 4) >= 2;
            __m512i acc_first[4];
            __m512i acc_second[4];
            for (uint32_t token = 0; token < 4; ++token)
            {
                acc_first[token] = _mm512_setzero_si512();
                acc_second[token] = _mm512_setzero_si512();
            }
            for (uint32_t chunk = 0; chunk < 4; ++chunk)
            {
                const uint32_t index = chunk_base + chunk;
                const __m512i packed0 = _mm512_loadu_si512(reinterpret_cast<const void*>(block0 + 144 + index * 64));
                const __m512i packed1 = _mm512_loadu_si512(reinterpret_cast<const void*>(block1 + 144 + index * 64));
                const uint32_t high_index = (index / 8) * 4 + (index % 4);
                const __m512i high_bits0 = _mm512_loadu_si512(reinterpret_cast<const void*>(block0 + 1168 + high_index * 64));
                const __m512i high_bits1 = _mm512_loadu_si512(reinterpret_cast<const void*>(block1 + 1168 + high_index * 64));
                const __m512i high_add0 = _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(high_bits0, shift), bit_mask), 4);
                const __m512i high_add1 = _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(high_bits1, shift), bit_mask), 4);
                const __m512i codes0 = _mm512_or_si512(_mm512_and_si512(high_nibble ? _mm512_srli_epi16(packed0, 4) : packed0, nibble_mask),
                                                       high_add0);
                const __m512i codes1 = _mm512_or_si512(_mm512_and_si512(high_nibble ? _mm512_srli_epi16(packed1, 4) : packed1, nibble_mask),
                                                       high_add1);
                const __m512i codes_even = _mm512_permutex2var_epi32(codes0, even_index, codes1);
                const __m512i codes_odd = _mm512_permutex2var_epi32(codes0, odd_index, codes1);
                const uint32_t value = quarter * 32 + chunk * 8;
                for (uint32_t token = 0; token < 4; ++token)
                {
                    const uint8_t* values = act_block + kRepackQ8kx4ValuesOffset + token * 4;
                    __m512i& accumulator = chunk < 2 ? acc_first[token] : acc_second[token];
                    accumulator = _mm512_dpbusd_epi32(accumulator, codes_even,
                                                      _mm512_set1_epi32(load_i32(values + value * 4)));
                    accumulator = _mm512_dpbusd_epi32(accumulator, codes_odd,
                                                      _mm512_set1_epi32(load_i32(values + (value + 4) * 4)));
                }
            }
            for (uint32_t sub = 0; sub < 2; ++sub)
            {
                const uint32_t group = quarter * 2 + sub;
                int64_t low = 0;
                int64_t high = 0;
                std::memcpy(&low, block0 + 16 + group * 8, sizeof(low));
                std::memcpy(&high, block1 + 16 + group * 8, sizeof(high));
                const __m512 scale = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi64x(high, low))), d);
                for (uint32_t token = 0; token < 4; ++token)
                {
                    const __m512i partial = sub == 0 ? acc_first[token] : acc_second[token];
                    const __m512i adjusted = _mm512_sub_epi32(partial, _mm512_set1_epi32(bsums16[token][group]));
                    block_totals[token] = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(adjusted), block_totals[token]);
                }
            }
        }
        for (uint32_t token = 0; token < 4; ++token)
            totals[token] = _mm512_fmadd_ps(block_totals[token], _mm512_set1_ps(q8_scale[token]), totals[token]);
    }
    for (uint32_t token = 0; token < valid_tokens; ++token)
        repack_store(output + static_cast<size_t>(token) * output_stride, totals[token], valid_rows);
}

float avx512_qnk_q8k_row(DType dtype,
                         const uint8_t* weights,
                         size_t block_stride,
                         uint32_t block_count,
                         const uint8_t* q8_blocks) noexcept
{
    if (!weights || !q8_blocks || block_count == 0)
        return 0.0f;
    return row_q8k_strided(dtype, weights, block_stride, block_count, q8_blocks, kQ8kBlockBytes);
}

void avx512_qnk_q8k_row_multi(DType dtype,
                              const uint8_t* weights,
                              size_t block_stride,
                              uint32_t block_count,
                              const uint8_t* const* q8_rows,
                              size_t q8_block_stride,
                              size_t token_count,
                              float* output,
                              size_t output_stride) noexcept
{
    if (!weights || !q8_rows || !output || block_count == 0 || token_count == 0 || token_count > 4)
        return;
    if (token_count == 4 && (dtype == DType::Q4K || dtype == DType::Q5K || dtype == DType::Q6K))
    {
        if (dtype == DType::Q4K)
            row_q4k_q8k_batch4(weights, block_stride, block_count, q8_rows, q8_block_stride, output, output_stride);
        else if (dtype == DType::Q5K)
            row_q5k_q8k_batch4(weights, block_stride, block_count, q8_rows, q8_block_stride, output, output_stride);
        else
            row_q6k_q8k_batch4(weights, block_stride, block_count, q8_rows, q8_block_stride, output, output_stride);
        return;
    }
    for (size_t token = 0; token < token_count; ++token)
        output[token * output_stride] = row_q8k_strided(dtype, weights, block_stride, block_count, q8_rows[token], q8_block_stride);
}

void avx512_qnk_repack_tile16x4(DType dtype,
                                const uint8_t* weights,
                                size_t block_stride,
                                size_t tile_stride,
                                uint32_t block_count,
                                const uint8_t* q8k_x4,
                                uint32_t valid_tokens,
                                uint32_t valid_rows,
                                float* output,
                                size_t output_stride) noexcept
{
    if (!weights || !q8k_x4 || !output || block_count == 0 || valid_tokens == 0 || valid_rows == 0)
        return;
    const uint8_t* base0 = weights;
    const uint8_t* base1 = weights + tile_stride;
    switch (dtype)
    {
    case DType::Q4K:
        repack_q4k_tile16x4(base0, base1, block_stride, block_count, q8k_x4, valid_tokens, valid_rows, output, output_stride);
        break;
    case DType::Q5K:
        repack_q5k_tile16x4(base0, base1, block_stride, block_count, q8k_x4, valid_tokens, valid_rows, output, output_stride);
        break;
    case DType::Q6K:
        repack_q6k_tile16x4(base0, base1, block_stride, block_count, q8k_x4, valid_tokens, valid_rows, output, output_stride);
        break;
    default:
        break;
    }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

} // namespace moe
} // namespace ncnn

#undef NCNN_MOE_AVX512_Q8K_LOOP

#endif
