#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)

#include "kernels/cpu/x86/vector_x86_internal.h"

#include "kernels/cpu/gemm_tile.h"
#include "kernels/bfloat16.h"
#include "kernels/fastmath.h"
#include "ncnn/moe/platform.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <immintrin.h>
#include <limits>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

namespace ncnn {
namespace moe {

static __m256 avx2_expf(__m256 value) noexcept
{
    // Preserve scalar boundary and non-finite behavior outside the fast range.

    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), value),
                                         _mm256_set1_ps(80.0f), _CMP_NLT_UQ))
        != 0)
    {
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, value);
        for (float& lane : lanes)
            lane = float_approximate_exp(lane);
        return _mm256_load_ps(lanes);
    }

    const __m256 rounding = _mm256_set1_ps(12582912.0f);
    const __m256 scaled = _mm256_fmadd_ps(value, _mm256_set1_ps(1.44269502f), rounding);
    const __m256 exponent = _mm256_sub_ps(scaled, rounding);
    const __m256 remainder = _mm256_fnmadd_ps(exponent, _mm256_set1_ps(1.42860677e-06f),
                                              _mm256_fnmadd_ps(exponent, _mm256_set1_ps(0.693145752f), value));
    const __m256i exponent_bits = _mm256_slli_epi32(_mm256_castps_si256(scaled), 23);
    const __m256 power = _mm256_castsi256_ps(_mm256_add_epi32(exponent_bits, _mm256_castps_si256(_mm256_set1_ps(1.0f))));
    const __m256 remainder_squared = _mm256_mul_ps(remainder, remainder);
    const __m256 polynomial = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0.00824739039f), remainder,
                                                                              _mm256_set1_ps(0.0418997668f)),
                                                              remainder_squared,
                                                              _mm256_fmadd_ps(_mm256_set1_ps(0.166683957f), remainder,
                                                                              _mm256_set1_ps(0.499991268f))),
                                              remainder_squared,
                                              _mm256_mul_ps(_mm256_set1_ps(0.999999404f), remainder));
    return _mm256_fmadd_ps(polynomial, power, power);
}

void avx2_float_sigmoid_mul(float* output,
                            const float* gate,
                            const float* input,
                            uint32_t count) noexcept
{
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 gate_values = _mm256_loadu_ps(gate + index);
        const __m256 sigmoid = _mm256_div_ps(one,
                                             _mm256_add_ps(one, avx2_expf(_mm256_sub_ps(zero, gate_values))));
        _mm256_storeu_ps(output + index,
                         _mm256_mul_ps(sigmoid, _mm256_loadu_ps(input + index)));
    }
    for (; index < count; ++index)
        output[index] = input[index] / (1.0f + float_approximate_exp(-gate[index]));
}

void avx2_float_silu_mul(float* output, const float* gate, const float* up,
                         float sigmoid_scale, float up_offset, uint32_t count) noexcept
{
    const __m256 scale = _mm256_set1_ps(sigmoid_scale);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    uint32_t index = 0;
    if (up_offset == 0.0f)
    {
        for (; index + 8 <= count; index += 8)
        {
            const __m256 gate_values = _mm256_loadu_ps(gate + index);
            const __m256 silu = _mm256_div_ps(gate_values,
                                              _mm256_add_ps(one, avx2_expf(_mm256_sub_ps(zero, _mm256_mul_ps(scale, gate_values)))));
            _mm256_storeu_ps(output + index, _mm256_mul_ps(silu, _mm256_loadu_ps(up + index)));
        }
        for (; index < count; ++index)
        {
            const float gate_value = gate[index];
            output[index] = gate_value / (1.0f + float_approximate_exp(-sigmoid_scale * gate_value)) * up[index];
        }
        return;
    }
    const __m256 offset = _mm256_set1_ps(up_offset);
    for (; index + 8 <= count; index += 8)
    {
        const __m256 gate_values = _mm256_loadu_ps(gate + index);
        const __m256 silu = _mm256_div_ps(gate_values,
                                          _mm256_add_ps(one, avx2_expf(_mm256_sub_ps(zero, _mm256_mul_ps(scale, gate_values)))));
        const __m256 biased_up = _mm256_add_ps(_mm256_loadu_ps(up + index), offset);
        _mm256_storeu_ps(output + index, _mm256_mul_ps(silu, biased_up));
    }
    for (; index < count; ++index)
    {
        const float gate_value = gate[index];
        output[index] = gate_value / (1.0f + float_approximate_exp(-sigmoid_scale * gate_value))
                        * (up[index] + up_offset);
    }
}

void avx2_float_silu_inplace(float* values, uint32_t count) noexcept
{
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 input = _mm256_loadu_ps(values + index);
        const __m256 silu = _mm256_div_ps(input,
                                          _mm256_add_ps(one, avx2_expf(_mm256_sub_ps(zero, input))));
        _mm256_storeu_ps(values + index, silu);
    }
    for (; index < count; ++index)
    {
        const float value = values[index];
        values[index] = value / (1.0f + float_approximate_exp(-value));
    }
}

float avx2_float_dot(const float* left, const float* right, uint32_t count) noexcept
{
    __m256 accumulator0 = _mm256_setzero_ps();
    __m256 accumulator1 = _mm256_setzero_ps();
    __m256 accumulator2 = _mm256_setzero_ps();
    __m256 accumulator3 = _mm256_setzero_ps();
    uint32_t index = 0;
    for (; index + 32 <= count; index += 32)
    {
        accumulator0 = _mm256_fmadd_ps(_mm256_loadu_ps(left + index), _mm256_loadu_ps(right + index), accumulator0);
        accumulator1 = _mm256_fmadd_ps(_mm256_loadu_ps(left + index + 8), _mm256_loadu_ps(right + index + 8), accumulator1);
        accumulator2 = _mm256_fmadd_ps(_mm256_loadu_ps(left + index + 16), _mm256_loadu_ps(right + index + 16), accumulator2);
        accumulator3 = _mm256_fmadd_ps(_mm256_loadu_ps(left + index + 24), _mm256_loadu_ps(right + index + 24), accumulator3);
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(accumulator0, accumulator1), _mm256_add_ps(accumulator2, accumulator3));
    __m128 low = _mm256_castps256_ps128(sum);
    __m128 high = _mm256_extractf128_ps(sum, 1);
    low = _mm_add_ps(low, high);
    low = _mm_add_ps(low, _mm_movehl_ps(low, low));
    low = _mm_add_ss(low, _mm_movehdup_ps(low));
    float result = _mm_cvtss_f32(low);
    for (; index < count; ++index)
        result += left[index] * right[index];
    return result;
}

static float avx2_horizontal_sum(__m256 values) noexcept
{
    __m128 low = _mm256_castps256_ps128(values);
    __m128 high = _mm256_extractf128_ps(values, 1);
    low = _mm_add_ps(low, high);
    low = _mm_add_ps(low, _mm_movehl_ps(low, low));
    low = _mm_add_ss(low, _mm_movehdup_ps(low));
    return _mm_cvtss_f32(low);
}

void avx2_float_l2_scale_inplace(float* values, float epsilon, uint32_t count) noexcept
{
    if (count == 0)
        return;
    const float square_sum = avx2_float_dot(values, values, count);
    const float inverse_norm = 1.0f / std::sqrt(square_sum + epsilon);
    const __m256 scale = _mm256_set1_ps(inverse_norm);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
        _mm256_storeu_ps(values + index, _mm256_mul_ps(_mm256_loadu_ps(values + index), scale));
    for (; index < count; ++index)
        values[index] *= inverse_norm;
}

void avx2_float_rms_scale_inplace(float* values, float epsilon, uint32_t count) noexcept
{
    if (count == 0)
        return;
    const float square_sum = avx2_float_dot(values, values, count);
    const float inverse_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(count) + epsilon);
    const __m256 scale = _mm256_set1_ps(inverse_rms);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
        _mm256_storeu_ps(values + index, _mm256_mul_ps(_mm256_loadu_ps(values + index), scale));
    for (; index < count; ++index)
        values[index] *= inverse_rms;
}

void avx2_float_rms_norm(float* output,
                         const float* input,
                         const float* weight,
                         float epsilon,
                         float weight_offset,
                         uint32_t count) noexcept
{
    if (count == 0)
        return;
    const float square_sum = avx2_float_dot(input, input, count);
    const float inverse_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(count) + epsilon);
    const __m256 inverse_values = _mm256_set1_ps(inverse_rms);
    const __m256 offset_values = _mm256_set1_ps(weight_offset);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 normalized = _mm256_mul_ps(_mm256_loadu_ps(input + index), inverse_values);
        const __m256 weighted = _mm256_add_ps(_mm256_loadu_ps(weight + index), offset_values);
        _mm256_storeu_ps(output + index, _mm256_mul_ps(normalized, weighted));
    }
    for (; index < count; ++index)
        output[index] = input[index] * inverse_rms * (weight[index] + weight_offset);
}

void avx2_float_layer_norm(float* output,
                           const float* input,
                           const float* weight,
                           const float* bias,
                           float epsilon,
                           uint32_t count) noexcept
{
    if (count == 0)
        return;
    __m256 sum_values = _mm256_setzero_ps();
    __m256 square_sum_values = _mm256_setzero_ps();
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 values = _mm256_loadu_ps(input + index);
        sum_values = _mm256_add_ps(sum_values, values);
        square_sum_values = _mm256_fmadd_ps(values, values, square_sum_values);
    }
    alignas(32) float sum_lanes[8];
    alignas(32) float square_sum_lanes[8];
    _mm256_store_ps(sum_lanes, sum_values);
    _mm256_store_ps(square_sum_lanes, square_sum_values);
    float sum = 0.0f;
    float square_sum = 0.0f;
    for (uint32_t lane = 0; lane < 8; ++lane)
    {
        sum += sum_lanes[lane];
        square_sum += square_sum_lanes[lane];
    }
    for (; index < count; ++index)
    {
        const float value = input[index];
        sum += value;
        square_sum += value * value;
    }
    const float mean = sum / static_cast<float>(count);
    const float variance = square_sum / static_cast<float>(count) - mean * mean;
    const float inverse_std = 1.0f / std::sqrt(variance + epsilon);
    const __m256 mean_values = _mm256_set1_ps(mean);
    const __m256 inverse_std_values = _mm256_set1_ps(inverse_std);
    index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 normalized = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(input + index), mean_values),
                                                inverse_std_values);
        const __m256 weighted = _mm256_mul_ps(normalized, _mm256_loadu_ps(weight + index));
        _mm256_storeu_ps(output + index, _mm256_add_ps(weighted, _mm256_loadu_ps(bias + index)));
    }
    for (; index < count; ++index)
        output[index] = (input[index] - mean) * inverse_std * weight[index] + bias[index];
}

void avx2_bfloat16_layer_norm(float* output,
                              const float* input,
                              const uint16_t* weight,
                              const uint16_t* bias,
                              float epsilon,
                              uint32_t count) noexcept
{
    if (count == 0)
        return;
    __m256 sum_values = _mm256_setzero_ps();
    __m256 square_sum_values = _mm256_setzero_ps();
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 values = _mm256_loadu_ps(input + index);
        sum_values = _mm256_add_ps(sum_values, values);
        square_sum_values = _mm256_fmadd_ps(values, values, square_sum_values);
    }
    alignas(32) float sum_lanes[8];
    alignas(32) float square_sum_lanes[8];
    _mm256_store_ps(sum_lanes, sum_values);
    _mm256_store_ps(square_sum_lanes, square_sum_values);
    float sum = 0.0f;
    float square_sum = 0.0f;
    for (uint32_t lane = 0; lane < 8; ++lane)
    {
        sum += sum_lanes[lane];
        square_sum += square_sum_lanes[lane];
    }
    for (; index < count; ++index)
    {
        const float value = input[index];
        sum += value;
        square_sum += value * value;
    }
    const float mean = sum / static_cast<float>(count);
    const float variance = square_sum / static_cast<float>(count) - mean * mean;
    const float inverse_std = 1.0f / std::sqrt(variance + epsilon);
    const __m256 mean_values = _mm256_set1_ps(mean);
    const __m256 inverse_std_values = _mm256_set1_ps(inverse_std);
    index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 normalized = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(input + index), mean_values),
                                                inverse_std_values);
        const __m256i weight_bits = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + index)));
        const __m256i bias_bits = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bias + index)));
        const __m256 weight_values = _mm256_castsi256_ps(_mm256_slli_epi32(weight_bits, 16));
        const __m256 bias_values = _mm256_castsi256_ps(_mm256_slli_epi32(bias_bits, 16));
        _mm256_storeu_ps(output + index,
                         _mm256_fmadd_ps(normalized, weight_values, bias_values));
    }
    for (; index < count; ++index)
        output[index] = (input[index] - mean) * inverse_std * bfloat16_to_float(weight[index])
                        + bfloat16_to_float(bias[index]);
}

void avx2_bfloat16_rms_norm(float* output,
                            const float* input,
                            const uint16_t* weight,
                            float epsilon,
                            float weight_offset,
                            uint32_t count) noexcept
{
    if (count == 0)
        return;
    const float square_sum = avx2_float_dot(input, input, count);
    const float inverse_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(count) + epsilon);
    const __m256 inverse_values = _mm256_set1_ps(inverse_rms);
    const __m256 offset_values = _mm256_set1_ps(weight_offset);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        __m256i weight_bits = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + index)));
        weight_bits = _mm256_slli_epi32(weight_bits, 16);
        const __m256 normalized = _mm256_mul_ps(_mm256_loadu_ps(input + index), inverse_values);
        const __m256 weighted = _mm256_add_ps(_mm256_castsi256_ps(weight_bits), offset_values);
        _mm256_storeu_ps(output + index, _mm256_mul_ps(normalized, weighted));
    }
    for (; index < count; ++index)
    {
        const float weight_value = bit_cast_u32_to_f32(static_cast<uint32_t>(weight[index]) << 16);
        output[index] = input[index] * inverse_rms * (weight_value + weight_offset);
    }
}

void avx2_float_rope_inplace(float* values,
                             const float* cosine,
                             const float* sine,
                             uint32_t dimension) noexcept
{
    const uint32_t half_dimension = dimension / 2;
    uint32_t index = 0;
    for (; index + 8 <= half_dimension; index += 8)
    {
        const __m256 first = _mm256_loadu_ps(values + index);
        const __m256 second = _mm256_loadu_ps(values + half_dimension + index);
        const __m256 cosine_values = _mm256_loadu_ps(cosine + index);
        const __m256 sine_values = _mm256_loadu_ps(sine + index);
        const __m256 first_result = _mm256_fmsub_ps(first, cosine_values, _mm256_mul_ps(second, sine_values));
        const __m256 second_result = _mm256_fmadd_ps(second, cosine_values, _mm256_mul_ps(first, sine_values));
        _mm256_storeu_ps(values + index, first_result);
        _mm256_storeu_ps(values + half_dimension + index, second_result);
    }
    for (; index < half_dimension; ++index)
    {
        const float first = values[index];
        const float second = values[half_dimension + index];
        values[index] = first * cosine[index] - second * sine[index];
        values[half_dimension + index] = second * cosine[index] + first * sine[index];
    }
}

void avx2_float_hc_pre_4(float* output,
                         const float* input,
                         float scale0,
                         float scale1,
                         float scale2,
                         float scale3,
                         uint32_t hidden_size) noexcept
{
    const float* input1 = input + hidden_size;
    const float* input2 = input1 + hidden_size;
    const float* input3 = input2 + hidden_size;
    const __m256 scale0_values = _mm256_set1_ps(scale0);
    const __m256 scale1_values = _mm256_set1_ps(scale1);
    const __m256 scale2_values = _mm256_set1_ps(scale2);
    const __m256 scale3_values = _mm256_set1_ps(scale3);
    uint32_t index = 0;
    for (; index + 8 <= hidden_size; index += 8)
    {
        __m256 result = _mm256_mul_ps(_mm256_loadu_ps(input + index), scale0_values);
        result = _mm256_fmadd_ps(_mm256_loadu_ps(input1 + index), scale1_values, result);
        result = _mm256_fmadd_ps(_mm256_loadu_ps(input2 + index), scale2_values, result);
        result = _mm256_fmadd_ps(_mm256_loadu_ps(input3 + index), scale3_values, result);
        _mm256_storeu_ps(output + index, result);
    }
    for (; index < hidden_size; ++index)
        output[index] = input[index] * scale0
                        + input1[index] * scale1
                        + input2[index] * scale2
                        + input3[index] * scale3;
}

void avx2_float_hc_post_4(float* output,
                          const float* branch,
                          const float* residual,
                          const float* post,
                          const float* combine,
                          uint32_t hidden_size) noexcept
{
    const float* residual1 = residual + hidden_size;
    const float* residual2 = residual1 + hidden_size;
    const float* residual3 = residual2 + hidden_size;
    const __m256 post_values[4] = {
        _mm256_set1_ps(post[0]), _mm256_set1_ps(post[1]),
        _mm256_set1_ps(post[2]), _mm256_set1_ps(post[3])};
    const __m256 combine_values[4][4] = {
        {_mm256_set1_ps(combine[0]), _mm256_set1_ps(combine[1]),
         _mm256_set1_ps(combine[2]), _mm256_set1_ps(combine[3])},
        {_mm256_set1_ps(combine[4]), _mm256_set1_ps(combine[5]),
         _mm256_set1_ps(combine[6]), _mm256_set1_ps(combine[7])},
        {_mm256_set1_ps(combine[8]), _mm256_set1_ps(combine[9]),
         _mm256_set1_ps(combine[10]), _mm256_set1_ps(combine[11])},
        {_mm256_set1_ps(combine[12]), _mm256_set1_ps(combine[13]),
         _mm256_set1_ps(combine[14]), _mm256_set1_ps(combine[15])}};
    uint32_t index = 0;
    for (; index + 8 <= hidden_size; index += 8)
    {
        const __m256 branch_values = _mm256_loadu_ps(branch + index);
        const __m256 residual_values[4] = {
            _mm256_loadu_ps(residual + index), _mm256_loadu_ps(residual1 + index),
            _mm256_loadu_ps(residual2 + index), _mm256_loadu_ps(residual3 + index)};
        for (uint32_t output_index = 0; output_index < 4; ++output_index)
        {
            __m256 result = _mm256_mul_ps(branch_values, post_values[output_index]);
            result = _mm256_fmadd_ps(residual_values[0], combine_values[0][output_index], result);
            result = _mm256_fmadd_ps(residual_values[1], combine_values[1][output_index], result);
            result = _mm256_fmadd_ps(residual_values[2], combine_values[2][output_index], result);
            result = _mm256_fmadd_ps(residual_values[3], combine_values[3][output_index], result);
            _mm256_storeu_ps(output + static_cast<size_t>(output_index) * hidden_size + index, result);
        }
    }
    for (; index < hidden_size; ++index)
    {
        for (uint32_t output_index = 0; output_index < 4; ++output_index)
        {
            float result = branch[index] * post[output_index];
            result += residual[index] * combine[output_index];
            result += residual1[index] * combine[4 + output_index];
            result += residual2[index] * combine[8 + output_index];
            result += residual3[index] * combine[12 + output_index];
            output[static_cast<size_t>(output_index) * hidden_size + index] = result;
        }
    }
}

static void avx2_gemm_4x2_exact(const float* weights,
                                size_t weight_stride,
                                const float* input,
                                size_t input_stride,
                                uint32_t input_columns,
                                float* output,
                                size_t output_stride) noexcept
{
    const float* w0 = weights;
    const float* w1 = weights + weight_stride;
    const float* in0 = input;
    const float* in1 = input + input_stride;
    const float* in2 = input + 2 * input_stride;
    const float* in3 = input + 3 * input_stride;

    // 8 YMM accumulators + 4 inputs + 2 weights = 14 YMMs, fitting within 16 YMM registers.
    __m256 a00 = _mm256_setzero_ps();
    __m256 a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps();
    __m256 a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps();
    __m256 a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps();
    __m256 a31 = _mm256_setzero_ps();

    uint32_t column = 0;
    for (; column + 8 <= input_columns; column += 8)
    {
        const __m256 x0 = _mm256_loadu_ps(in0 + column);
        const __m256 x1 = _mm256_loadu_ps(in1 + column);
        const __m256 x2 = _mm256_loadu_ps(in2 + column);
        const __m256 x3 = _mm256_loadu_ps(in3 + column);
        const __m256 v0 = _mm256_loadu_ps(w0 + column);
        const __m256 v1 = _mm256_loadu_ps(w1 + column);
        a00 = _mm256_fmadd_ps(x0, v0, a00);
        a01 = _mm256_fmadd_ps(x0, v1, a01);
        a10 = _mm256_fmadd_ps(x1, v0, a10);
        a11 = _mm256_fmadd_ps(x1, v1, a11);
        a20 = _mm256_fmadd_ps(x2, v0, a20);
        a21 = _mm256_fmadd_ps(x2, v1, a21);
        a30 = _mm256_fmadd_ps(x3, v0, a30);
        a31 = _mm256_fmadd_ps(x3, v1, a31);
    }

    float r00 = avx2_horizontal_sum(a00);
    float r01 = avx2_horizontal_sum(a01);
    float r10 = avx2_horizontal_sum(a10);
    float r11 = avx2_horizontal_sum(a11);
    float r20 = avx2_horizontal_sum(a20);
    float r21 = avx2_horizontal_sum(a21);
    float r30 = avx2_horizontal_sum(a30);
    float r31 = avx2_horizontal_sum(a31);

    for (; column < input_columns; ++column)
    {
        const float x0 = in0[column];
        const float x1 = in1[column];
        const float x2 = in2[column];
        const float x3 = in3[column];
        const float v0 = w0[column];
        const float v1 = w1[column];
        r00 += x0 * v0;
        r01 += x0 * v1;
        r10 += x1 * v0;
        r11 += x1 * v1;
        r20 += x2 * v0;
        r21 += x2 * v1;
        r30 += x3 * v0;
        r31 += x3 * v1;
    }

    float* out0 = output;
    float* out1 = output + output_stride;
    float* out2 = output + 2 * output_stride;
    float* out3 = output + 3 * output_stride;
    out0[0] = r00;
    out0[1] = r01;
    out1[0] = r10;
    out1[1] = r11;
    out2[0] = r20;
    out2[1] = r21;
    out3[0] = r30;
    out3[1] = r31;
}

static void avx2_gemv_1x8_exact(const float* weights,
                                size_t weight_stride,
                                const float* input,
                                uint32_t input_columns,
                                float* output) noexcept
{
    const float* w0 = weights;
    const float* w1 = weights + weight_stride;
    const float* w2 = weights + 2 * weight_stride;
    const float* w3 = weights + 3 * weight_stride;
    const float* w4 = weights + 4 * weight_stride;
    const float* w5 = weights + 5 * weight_stride;
    const float* w6 = weights + 6 * weight_stride;
    const float* w7 = weights + 7 * weight_stride;

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();

    uint32_t column = 0;
    for (; column + 8 <= input_columns; column += 8)
    {
        const __m256 x = _mm256_loadu_ps(input + column);
        a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w0 + column), a0);
        a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w1 + column), a1);
        a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w2 + column), a2);
        a3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w3 + column), a3);
        a4 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w4 + column), a4);
        a5 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w5 + column), a5);
        a6 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w6 + column), a6);
        a7 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w7 + column), a7);
    }

    float r0 = avx2_horizontal_sum(a0);
    float r1 = avx2_horizontal_sum(a1);
    float r2 = avx2_horizontal_sum(a2);
    float r3 = avx2_horizontal_sum(a3);
    float r4 = avx2_horizontal_sum(a4);
    float r5 = avx2_horizontal_sum(a5);
    float r6 = avx2_horizontal_sum(a6);
    float r7 = avx2_horizontal_sum(a7);

    for (; column < input_columns; ++column)
    {
        const float x = input[column];
        r0 += x * w0[column];
        r1 += x * w1[column];
        r2 += x * w2[column];
        r3 += x * w3[column];
        r4 += x * w4[column];
        r5 += x * w5[column];
        r6 += x * w6[column];
        r7 += x * w7[column];
    }

    output[0] = r0;
    output[1] = r1;
    output[2] = r2;
    output[3] = r3;
    output[4] = r4;
    output[5] = r5;
    output[6] = r6;
    output[7] = r7;
}

static void avx2_float_gemm_tile_4x4(const float* weights,
                                     size_t weight_stride,
                                     const float* input,
                                     size_t input_stride,
                                     uint32_t input_columns,
                                     uint32_t output_count,
                                     uint32_t token_count,
                                     float* output,
                                     size_t output_stride) noexcept
{
    if (token_count == 0 || output_count == 0)
        return;
    assert(token_count <= 4 && output_count <= 4);
    if (token_count > 4 || output_count > 4)
        std::abort();
    if (token_count == 4 && output_count == 4)
    {
        avx2_gemm_4x2_exact(weights, weight_stride, input, input_stride,
                            input_columns, output, output_stride);
        avx2_gemm_4x2_exact(weights + 2 * weight_stride, weight_stride, input, input_stride,
                            input_columns, output + 2, output_stride);
        return;
    }
    __m256 accumulators[4][4] = {};
    uint32_t column = 0;
    for (; column + 8 <= input_columns; column += 8)
    {
        __m256 input_values[4] = {};
        for (uint32_t token = 0; token < token_count; ++token)
        {
            input_values[token] = _mm256_loadu_ps(input + static_cast<size_t>(token) * input_stride + column);
        }
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
        {
            const __m256 weight_values = _mm256_loadu_ps(weights + static_cast<size_t>(output_index) * weight_stride + column);
            for (uint32_t token = 0; token < token_count; ++token)
            {
                accumulators[token][output_index] = _mm256_fmadd_ps(input_values[token],
                                                                    weight_values,
                                                                    accumulators[token][output_index]);
            }
        }
    }

    float results[4][4] = {};
    for (uint32_t token = 0; token < token_count; ++token)
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
            results[token][output_index] = avx2_horizontal_sum(accumulators[token][output_index]);

    for (; column < input_columns; ++column)
    {
        for (uint32_t token = 0; token < token_count; ++token)
        {
            const float value = input[static_cast<size_t>(token) * input_stride + column];
            for (uint32_t output_index = 0; output_index < output_count; ++output_index)
            {
                results[token][output_index] += value
                                                * weights[static_cast<size_t>(output_index) * weight_stride + column];
            }
        }
    }
    for (uint32_t token = 0; token < token_count; ++token)
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
            output[static_cast<size_t>(token) * output_stride + output_index] = results[token][output_index];
}

static void avx2_float_gemm_tile_4x8(const float* weights,
                                     size_t weight_stride,
                                     const float* input,
                                     size_t input_stride,
                                     uint32_t input_columns,
                                     uint32_t output_count,
                                     uint32_t token_count,
                                     float* output,
                                     size_t output_stride) noexcept
{
    if (token_count == 0 || output_count == 0)
        return;
    assert(token_count <= 4 && output_count <= 8);
    if (token_count > 4 || output_count > 8)
        std::abort();
    if (token_count == 4 && output_count == 8)
    {
        avx2_gemm_4x2_exact(weights, weight_stride, input, input_stride,
                            input_columns, output, output_stride);
        avx2_gemm_4x2_exact(weights + 2 * weight_stride, weight_stride, input, input_stride,
                            input_columns, output + 2, output_stride);
        avx2_gemm_4x2_exact(weights + 4 * weight_stride, weight_stride, input, input_stride,
                            input_columns, output + 4, output_stride);
        avx2_gemm_4x2_exact(weights + 6 * weight_stride, weight_stride, input, input_stride,
                            input_columns, output + 6, output_stride);
        return;
    }
    if (token_count == 1 && output_count == 8)
    {
        avx2_gemv_1x8_exact(weights, weight_stride, input, input_columns, output);
        return;
    }
    __m256 accumulators[4][8] = {};
    uint32_t column = 0;
    for (; column + 8 <= input_columns; column += 8)
    {
        __m256 input_values[4] = {};
        for (uint32_t token = 0; token < token_count; ++token)
            input_values[token] = _mm256_loadu_ps(input + static_cast<size_t>(token) * input_stride + column);
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
        {
            const __m256 weight_values = _mm256_loadu_ps(weights + static_cast<size_t>(output_index) * weight_stride + column);
            for (uint32_t token = 0; token < token_count; ++token)
                accumulators[token][output_index] = _mm256_fmadd_ps(input_values[token], weight_values,
                                                                    accumulators[token][output_index]);
        }
    }

    float results[4][8] = {};
    for (uint32_t token = 0; token < token_count; ++token)
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
            results[token][output_index] = avx2_horizontal_sum(accumulators[token][output_index]);

    for (; column < input_columns; ++column)
    {
        for (uint32_t token = 0; token < token_count; ++token)
        {
            const float value = input[static_cast<size_t>(token) * input_stride + column];
            for (uint32_t output_index = 0; output_index < output_count; ++output_index)
                results[token][output_index] += value
                                                * weights[static_cast<size_t>(output_index) * weight_stride + column];
        }
    }
    for (uint32_t token = 0; token < token_count; ++token)
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
            output[static_cast<size_t>(token) * output_stride + output_index] = results[token][output_index];
}

static NCNN_MOE_FORCEINLINE void avx2_bf16_tile(const uint16_t* weights,
                                                size_t weight_stride,
                                                const float* input,
                                                size_t input_stride,
                                                uint32_t input_columns,
                                                uint32_t output_count,
                                                uint32_t token_count,
                                                float* output,
                                                size_t output_stride) noexcept
{
    if (token_count == 0 || output_count == 0)
        return;
    assert(token_count <= 4 && output_count <= 8);
    if (token_count > 4 || output_count > 8)
        std::abort();
    __m256 accumulators[4][8] = {};
    uint32_t column = 0;
    for (; column + 8 <= input_columns; column += 8)
    {
        __m256 input_values[4] = {};
        for (uint32_t token = 0; token < token_count; ++token)
            input_values[token] = _mm256_loadu_ps(input + static_cast<size_t>(token) * input_stride + column);
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
        {
            const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + static_cast<size_t>(output_index) * weight_stride + column));
            const __m256 w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16));
            for (uint32_t token = 0; token < token_count; ++token)
                accumulators[token][output_index] = _mm256_fmadd_ps(input_values[token], w,
                                                                    accumulators[token][output_index]);
        }
    }

    float results[4][8] = {};
    for (uint32_t token = 0; token < token_count; ++token)
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
            results[token][output_index] = avx2_horizontal_sum(accumulators[token][output_index]);

    for (; column < input_columns; ++column)
    {
        for (uint32_t token = 0; token < token_count; ++token)
        {
            const float value = input[static_cast<size_t>(token) * input_stride + column];
            for (uint32_t output_index = 0; output_index < output_count; ++output_index)
            {
                const float weight = bit_cast_u32_to_f32(static_cast<uint32_t>(weights[static_cast<size_t>(output_index) * weight_stride + column])
                                                         << 16);
                results[token][output_index] += value * weight;
            }
        }
    }
    for (uint32_t token = 0; token < token_count; ++token)
        for (uint32_t output_index = 0; output_index < output_count; ++output_index)
            output[static_cast<size_t>(token) * output_stride + output_index] = results[token][output_index];
}

// Fixed tile sizes let the compiler keep accumulators in registers.
static void avx2_bfloat16_gemm_tile_4x8(const uint16_t* weights,
                                        size_t weight_stride,
                                        const float* input,
                                        size_t input_stride,
                                        uint32_t input_columns,
                                        uint32_t output_count,
                                        uint32_t token_count,
                                        float* output,
                                        size_t output_stride) noexcept
{
    if (token_count == 1 && output_count == 8)
    {
        avx2_bf16_tile(weights, weight_stride, input, input_stride, input_columns,
                       8, 1, output, output_stride);
        return;
    }
    if (token_count == 4 && output_count == 8)
    {
        for (size_t i = 0; i < 8; i += 2)
            avx2_bf16_tile(weights + i * weight_stride, weight_stride, input, input_stride,
                           input_columns, 2, 4, output + i, output_stride);
        return;
    }
    avx2_bf16_tile(weights, weight_stride, input, input_stride, input_columns,
                   output_count, token_count, output, output_stride);
}

void avx2_float_gemm_4x4(const float* weights,
                         size_t weight_stride,
                         const float* input,
                         size_t input_stride,
                         uint32_t input_columns,
                         uint32_t output_count,
                         uint32_t token_count,
                         float* output,
                         size_t output_stride) noexcept
{
    run_tiled_float_gemm(4u, 4u, avx2_float_gemm_tile_4x4, weights, weight_stride, input, input_stride,
                         input_columns, output_count, token_count, output, output_stride);
}

void avx2_float_gemm_4x8(const float* weights,
                         size_t weight_stride,
                         const float* input,
                         size_t input_stride,
                         uint32_t input_columns,
                         uint32_t output_count,
                         uint32_t token_count,
                         float* output,
                         size_t output_stride) noexcept
{
    run_tiled_float_gemm(4u, 8u, avx2_float_gemm_tile_4x8, weights, weight_stride, input, input_stride,
                         input_columns, output_count, token_count, output, output_stride);
}

void avx2_bfloat16_gemm_4x8(const uint16_t* weights,
                            size_t weight_stride,
                            const float* input,
                            size_t input_stride,
                            uint32_t input_columns,
                            uint32_t output_count,
                            uint32_t token_count,
                            float* output,
                            size_t output_stride) noexcept
{
    run_tiled_bfloat16_gemm(4u, 8u, avx2_bfloat16_gemm_tile_4x8, weights, weight_stride, input, input_stride,
                            input_columns, output_count, token_count, output, output_stride);
}

void avx2_float_exp_inplace(float* values, uint32_t count) noexcept
{
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
        _mm256_storeu_ps(values + index, avx2_expf(_mm256_loadu_ps(values + index)));
    for (; index < count; ++index)
        values[index] = float_approximate_exp(values[index]);
}

float avx2_f32_scale_max(float* values, float scale, uint32_t count) noexcept
{
    const __m256 scale_values = _mm256_set1_ps(scale);
    __m256 maximum = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(values + index), scale_values);
        _mm256_storeu_ps(values + index, scaled);
        maximum = _mm256_max_ps(maximum, scaled);
    }
    alignas(32) float maximum_lanes[8];
    _mm256_store_ps(maximum_lanes, maximum);
    float result = -std::numeric_limits<float>::infinity();
    for (float lane : maximum_lanes)
        result = std::max(result, lane);
    for (; index < count; ++index)
    {
        const float scaled = values[index] * scale;
        values[index] = scaled;
        result = std::max(result, scaled);
    }
    return result;
}

float avx2_f32_softmax(float* values, uint32_t count, float maximum) noexcept
{
    const __m256 maximum_values = _mm256_set1_ps(maximum);
    __m256 sum_values = _mm256_setzero_ps();
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 exponential = avx2_expf(_mm256_sub_ps(_mm256_loadu_ps(values + index), maximum_values));
        _mm256_storeu_ps(values + index, exponential);
        sum_values = _mm256_add_ps(sum_values, exponential);
    }
    alignas(32) float sum_lanes[8];
    _mm256_store_ps(sum_lanes, sum_values);
    float sum = 0.0f;
    for (float lane : sum_lanes)
        sum += lane;
    for (; index < count; ++index)
    {
        const float exponential = float_approximate_exp(values[index] - maximum);
        values[index] = exponential;
        sum += exponential;
    }
    return sum;
}

float avx2_int8_float_dot(const int8_t* left,
                          const float* right,
                          uint32_t count) noexcept
{
    __m256 accumulator0 = _mm256_setzero_ps();
    __m256 accumulator1 = _mm256_setzero_ps();
    __m256 accumulator2 = _mm256_setzero_ps();
    __m256 accumulator3 = _mm256_setzero_ps();
    uint32_t index = 0;
    for (; index + 32 <= count; index += 32)
    {
        accumulator0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(left + index)))),
                                       _mm256_loadu_ps(right + index),
                                       accumulator0);
        accumulator1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(left + index + 8)))),
                                       _mm256_loadu_ps(right + index + 8),
                                       accumulator1);
        accumulator2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(left + index + 16)))),
                                       _mm256_loadu_ps(right + index + 16),
                                       accumulator2);
        accumulator3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(left + index + 24)))),
                                       _mm256_loadu_ps(right + index + 24),
                                       accumulator3);
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(accumulator0, accumulator1),
                               _mm256_add_ps(accumulator2, accumulator3));
    for (; index + 8 <= count; index += 8)
    {
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(left + index)))),
                              _mm256_loadu_ps(right + index),
                              sum);
    }
    float result = avx2_horizontal_sum(sum);
    for (; index < count; ++index)
        result += static_cast<float>(left[index]) * right[index];
    return result;
}

void avx2_float_scale_inplace(float* values, float scale, uint32_t count) noexcept
{
    const __m256 scale_values = _mm256_set1_ps(scale);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
        _mm256_storeu_ps(values + index, _mm256_mul_ps(_mm256_loadu_ps(values + index), scale_values));
    for (; index < count; ++index)
        values[index] *= scale;
}

void avx2_float_scaled_add(float* output, const float* input, float scale, uint32_t count) noexcept
{
    const __m256 scale_values = _mm256_set1_ps(scale);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 product = _mm256_mul_ps(scale_values, _mm256_loadu_ps(input + index));
        const __m256 sum = _mm256_add_ps(_mm256_loadu_ps(output + index), product);
        _mm256_storeu_ps(output + index, sum);
    }
    for (; index < count; ++index)
        output[index] += scale * input[index];
}

void avx2_float_scale_add(float* output,
                          float output_scale,
                          const float* input,
                          float input_scale,
                          uint32_t count) noexcept
{
    const __m256 output_scale_values = _mm256_set1_ps(output_scale);
    const __m256 input_scale_values = _mm256_set1_ps(input_scale);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 scaled_output = _mm256_mul_ps(_mm256_loadu_ps(output + index), output_scale_values);
        const __m256 scaled_input = _mm256_mul_ps(_mm256_loadu_ps(input + index), input_scale_values);
        _mm256_storeu_ps(output + index, _mm256_add_ps(scaled_output, scaled_input));
    }
    for (; index < count; ++index)
        output[index] = output[index] * output_scale + input[index] * input_scale;
}

void avx2_float_scale_inplace_and_scaled_add(float* values,
                                             float value_scale,
                                             float* output,
                                             float output_scale,
                                             uint32_t count) noexcept
{
    const __m256 value_scale_values = _mm256_set1_ps(value_scale);
    const __m256 output_scale_values = _mm256_set1_ps(output_scale);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 scaled_values = _mm256_mul_ps(_mm256_loadu_ps(values + index), value_scale_values);
        _mm256_storeu_ps(values + index, scaled_values);
        const __m256 product = _mm256_mul_ps(scaled_values, output_scale_values);
        _mm256_storeu_ps(output + index,
                         _mm256_add_ps(_mm256_loadu_ps(output + index), product));
    }
    for (; index < count; ++index)
    {
        values[index] *= value_scale;
        output[index] += output_scale * values[index];
    }
}

void avx2_float_scaled_add_and_accumulate(float* values,
                                          const float* input,
                                          float input_scale,
                                          float* output,
                                          float output_scale,
                                          uint32_t count) noexcept
{
    const __m256 input_scale_values = _mm256_set1_ps(input_scale);
    const __m256 output_scale_values = _mm256_set1_ps(output_scale);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 input_values = _mm256_mul_ps(_mm256_loadu_ps(input + index), input_scale_values);
        const __m256 updated_values = _mm256_add_ps(_mm256_loadu_ps(values + index), input_values);
        _mm256_storeu_ps(values + index, updated_values);
        _mm256_storeu_ps(output + index,
                         _mm256_add_ps(_mm256_loadu_ps(output + index),
                                       _mm256_mul_ps(updated_values, output_scale_values)));
    }
    for (; index < count; ++index)
    {
        const float product = input[index] * input_scale;
        values[index] += product;
        output[index] += output_scale * values[index];
    }
}

void avx2_float_weighted_scale(float* output, const float* input, const float* weight, float scale, float weight_offset, uint32_t count) noexcept
{
    const __m256 scale_values = _mm256_set1_ps(scale);
    const __m256 offset_values = _mm256_set1_ps(weight_offset);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(input + index), scale_values);
        const __m256 weighted = _mm256_add_ps(_mm256_loadu_ps(weight + index), offset_values);
        _mm256_storeu_ps(output + index, _mm256_mul_ps(scaled, weighted));
    }
    for (; index < count; ++index)
        output[index] = input[index] * scale * (weight[index] + weight_offset);
}

void avx2_bfloat16_weighted_scale(float* output, const float* input, const uint16_t* weight, float scale, float weight_offset, uint32_t count) noexcept
{
    const __m256 scale_values = _mm256_set1_ps(scale);
    const __m256 offset_values = _mm256_set1_ps(weight_offset);
    uint32_t index = 0;
    for (; index + 8 <= count; index += 8)
    {
        __m256i weight_bits = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + index)));
        weight_bits = _mm256_slli_epi32(weight_bits, 16);
        const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(input + index), scale_values);
        const __m256 weighted = _mm256_add_ps(_mm256_castsi256_ps(weight_bits), offset_values);
        _mm256_storeu_ps(output + index, _mm256_mul_ps(scaled, weighted));
    }
    for (; index < count; ++index)
    {
        const float value = bit_cast_u32_to_f32(static_cast<uint32_t>(weight[index]) << 16);
        output[index] = input[index] * scale * (value + weight_offset);
    }
}

size_t avx2_float_argmax(const float* values, size_t count) noexcept
{
    if (count == 0)
        return 0;

    const __m256 negative_infinity = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 maxima = negative_infinity;
    size_t index = 0;
    for (; count - index >= 8; index += 8)
    {
        const __m256 current = _mm256_loadu_ps(values + index);
        const __m256i exponent = _mm256_and_si256(_mm256_castps_si256(current),
                                                  _mm256_set1_epi32(0x7f800000));
        const __m256i nonfinite = _mm256_cmpeq_epi32(exponent, _mm256_set1_epi32(0x7f800000));
        const __m256i finite = _mm256_andnot_si256(nonfinite, _mm256_set1_epi32(-1));
        const __m256 sanitized = _mm256_blendv_ps(negative_infinity, current,
                                                  _mm256_castsi256_ps(finite));
        maxima = _mm256_max_ps(maxima, sanitized);
    }

    const __m128 low = _mm256_castps256_ps128(maxima);
    const __m128 high = _mm256_extractf128_ps(maxima, 1);
    alignas(16) float lanes[4];
    _mm_store_ps(lanes, _mm_max_ps(low, high));
    float maximum = lanes[0];
    for (size_t lane = 1; lane < 4; ++lane)
        if (lanes[lane] > maximum)
            maximum = lanes[lane];
    for (; index < count; ++index)
    {
        const float current = values[index];
        if (std::isfinite(current) && current > maximum)
            maximum = current;
    }
    if (maximum == -std::numeric_limits<float>::infinity())
        return count;

    const __m256 target = _mm256_set1_ps(maximum);
    index = 0;
    for (; count - index >= 8; index += 8)
    {
        const __m256 current = _mm256_loadu_ps(values + index);
        const __m256 equal = _mm256_cmp_ps(current, target, _CMP_EQ_OQ);
        const unsigned lanes_equal = static_cast<unsigned>(_mm256_movemask_ps(equal));
        if (lanes_equal != 0)
            return index + static_cast<size_t>(countr_zero_u32(lanes_equal));
    }
    for (; index < count; ++index)
        if (values[index] == maximum)
            return index;
    return count;
}

} // namespace moe
} // namespace ncnn

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif // x86
