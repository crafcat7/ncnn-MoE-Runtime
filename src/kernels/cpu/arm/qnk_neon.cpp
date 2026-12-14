#if defined(__aarch64__) || defined(_M_ARM64)

#include "kernels/cpu/arm/arm_internal.h"

#include "kernels/ops.h"
#include "kernels/qnk.h"
#include "ncnn/moe/platform.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

void neon_qnk_q8k_quantize(const float* source, uint8_t* output, uint32_t columns) noexcept
{
    const uint32_t block_count = columns / qnk_block_elements;
    for (uint32_t block_index = 0; block_index < block_count; ++block_index)
    {
        const float* values = source + static_cast<size_t>(block_index) * qnk_block_elements;
        uint8_t* encoded = output + static_cast<size_t>(block_index) * qnk_block_bytes(DType::Q8K);
        float maximum = 0.0f;
        float signed_maximum = 0.0f;
        bool finite = true;
        for (uint32_t index = 0; index < qnk_block_elements; ++index)
        {
            const float value = values[index];
            finite = finite && std::isfinite(value);
            const float absolute = std::fabs(value);
            if (absolute > maximum)
            {
                maximum = absolute;
                signed_maximum = value;
            }
        }
        if (maximum == 0.0f)
        {
            std::memset(encoded, 0, qnk_block_bytes(DType::Q8K));
            continue;
        }
        const float inverse_scale = -127.0f / signed_maximum;
        const float scale = 1.0f / inverse_scale;
        std::memcpy(encoded, &scale, sizeof(scale));
        int8_t* quantized = reinterpret_cast<int8_t*>(encoded + 4);
        if (finite && std::isfinite(inverse_scale))
        {
            const int32x4_t minimum_value = vdupq_n_s32(-127);
            const int32x4_t maximum_value = vdupq_n_s32(127);
            for (uint32_t index = 0; index < qnk_block_elements; index += 16)
            {
                const int32x4_t q0 = vcvtq_s32_f32(vrndxq_f32(vmulq_n_f32(vld1q_f32(values + index), inverse_scale)));
                const int32x4_t q1 = vcvtq_s32_f32(vrndxq_f32(vmulq_n_f32(vld1q_f32(values + index + 4), inverse_scale)));
                const int32x4_t q2 = vcvtq_s32_f32(vrndxq_f32(vmulq_n_f32(vld1q_f32(values + index + 8), inverse_scale)));
                const int32x4_t q3 = vcvtq_s32_f32(vrndxq_f32(vmulq_n_f32(vld1q_f32(values + index + 12), inverse_scale)));
                const int32x4_t c0 = vmaxq_s32(vminq_s32(q0, maximum_value), minimum_value);
                const int32x4_t c1 = vmaxq_s32(vminq_s32(q1, maximum_value), minimum_value);
                const int32x4_t c2 = vmaxq_s32(vminq_s32(q2, maximum_value), minimum_value);
                const int32x4_t c3 = vmaxq_s32(vminq_s32(q3, maximum_value), minimum_value);
                const int16x8_t c01 = vcombine_s16(vmovn_s32(c0), vmovn_s32(c1));
                const int16x8_t c23 = vcombine_s16(vmovn_s32(c2), vmovn_s32(c3));
                const int8x16_t packed = vcombine_s8(vmovn_s16(c01), vmovn_s16(c23));
                vst1q_s8(quantized + index, packed);
                const int16_t sum = vaddlvq_s8(packed);
                std::memcpy(encoded + 260 + index / 16 * sizeof(sum), &sum, sizeof(sum));
            }
        }
        else
        {
            for (uint32_t index = 0; index < qnk_block_elements; ++index)
            {
                const long rounded = std::lrintf(inverse_scale * values[index]);
                quantized[index] = static_cast<int8_t>(clamp_i64(rounded, -127, 127));
            }
            for (uint32_t sum_index = 0; sum_index < qnk_block_elements / 16; ++sum_index)
            {
                int16_t sum = 0;
                for (uint32_t lane = 0; lane < 16; ++lane)
                    sum = static_cast<int16_t>(sum + quantized[sum_index * 16 + lane]);
                std::memcpy(encoded + 260 + sum_index * sizeof(int16_t), &sum, sizeof(sum));
            }
        }
    }
}

static void neon_qnk_q8_quant_pack4_group(const float* source,
                                          std::size_t group,
                                          uint32_t columns,
                                          int8_t* pack,
                                          float* scales) noexcept
{
    const uint32_t block_count = columns / 32;
    for (uint32_t block = 0; block < block_count; ++block)
    {
        int8_t* destination = pack + (group * block_count + block) * 128;
        for (uint32_t token = 0; token < 4; ++token)
        {
            const float* values = source
                                  + (group * 4 + token) * static_cast<std::size_t>(columns)
                                  + static_cast<std::size_t>(block) * 32;
            float32x4_t maxima = vabsq_f32(vld1q_f32(values));
            maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(values + 4)));
            maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(values + 8)));
            maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(values + 12)));
            maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(values + 16)));
            maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(values + 20)));
            maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(values + 24)));
            maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(values + 28)));
            const float maximum = vmaxvq_f32(maxima);
            const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
            scales[(group * 4 + token) * block_count + block] = scale;
            const float32x4_t inverse = vdupq_n_f32(1.0f / scale);
            for (uint32_t chunk = 0; chunk < 4; ++chunk)
            {
                const uint32_t index = chunk * 8;
                float32x4_t first = vmulq_f32(vld1q_f32(values + index), inverse);
                float32x4_t second = vmulq_f32(vld1q_f32(values + index + 4), inverse);
                first = vmaxq_f32(vdupq_n_f32(-127.0f), vminq_f32(vdupq_n_f32(127.0f), first));
                second = vmaxq_f32(vdupq_n_f32(-127.0f), vminq_f32(vdupq_n_f32(127.0f), second));
                const int32x4_t first_int = vcvtnq_s32_f32(first);
                const int32x4_t second_int = vcvtnq_s32_f32(second);
                const int16x8_t narrow = vcombine_s16(vqmovn_s32(first_int), vqmovn_s32(second_int));
                vst1_s8(destination + chunk * 32 + token * 8, vqmovn_s16(narrow));
            }
        }
    }
}

void neon_qnk_q8_quant_pack4(const float* source,
                             std::size_t tokens,
                             uint32_t columns,
                             int8_t* pack,
                             float* scales) noexcept
{
    if (!source || !pack || !scales || tokens == 0 || tokens % 4 != 0
        || columns == 0 || columns % 32 != 0)
        return;
    const std::size_t groups = tokens / 4;
#if defined(_OPENMP)
    const int team_size = omp_in_parallel() != 0
                              ? 1
                              : static_cast<int>(std::min<std::size_t>(groups, static_cast<std::size_t>(cpu_linear_num_threads())));
#else
    const int team_size = 1;
#endif
#pragma omp parallel for schedule(static) num_threads(team_size) if (team_size > 1)
    for (int64_t group = 0; group < static_cast<int64_t>(groups); ++group)
        neon_qnk_q8_quant_pack4_group(source, static_cast<std::size_t>(group), columns, pack, scales);
}

void neon_qnk_q8_quant(const float* source,
                       int8_t* values,
                       float* scales,
                       int32_t* sums,
                       uint32_t columns) noexcept
{
    if (!source || !values || !scales || !sums || columns == 0 || columns % 32 != 0)
        return;
    const uint32_t block_count = columns / 32;
    const float32x4_t lower = vdupq_n_f32(-127.0f);
    const float32x4_t upper = vdupq_n_f32(127.0f);
    for (uint32_t block = 0; block < block_count; ++block)
    {
        const float* block_source = source + static_cast<std::size_t>(block) * 32;
        float32x4_t maxima = vabsq_f32(vld1q_f32(block_source));
        maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(block_source + 4)));
        maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(block_source + 8)));
        maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(block_source + 12)));
        maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(block_source + 16)));
        maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(block_source + 20)));
        maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(block_source + 24)));
        maxima = vmaxq_f32(maxima, vabsq_f32(vld1q_f32(block_source + 28)));
        const float maximum = vmaxvq_f32(maxima);
        const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        scales[block] = scale;
        const float32x4_t inverse = vdupq_n_f32(1.0f / scale);
        int8_t* block_values = values + static_cast<std::size_t>(block) * 32;
        int32x4_t sum_vector = vdupq_n_s32(0);
        for (uint32_t index = 0; index < 32; index += 8)
        {
            float32x4_t first = vmulq_f32(vld1q_f32(block_source + index), inverse);
            float32x4_t second = vmulq_f32(vld1q_f32(block_source + index + 4), inverse);
            first = vmaxq_f32(lower, vminq_f32(upper, first));
            second = vmaxq_f32(lower, vminq_f32(upper, second));
            const int32x4_t first_int = vcvtnq_s32_f32(first);
            const int32x4_t second_int = vcvtnq_s32_f32(second);
            sum_vector = vaddq_s32(sum_vector, vaddq_s32(first_int, second_int));
            const int16x8_t narrow = vcombine_s16(vqmovn_s32(first_int), vqmovn_s32(second_int));
            vst1_s8(block_values + index, vqmovn_s16(narrow));
        }
        sums[block] = vaddvq_s32(sum_vector);
    }
}

} // namespace moe
} // namespace ncnn

#endif
