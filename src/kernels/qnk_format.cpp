#include "qnk.h"

#include "iq_quants.h"
#include "kernels/cpu/cpu_ops.h"
#include "vector.h"
#include "ncnn/moe/runtime.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace ncnn {
namespace moe {

static uint16_t load_u16(const uint8_t* source) noexcept
{
    uint16_t value = 0;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

static float load_f16(const uint8_t* source) noexcept
{
    return f16_to_f32(load_u16(source));
}

static uint32_t load_u32(const uint8_t* source) noexcept
{
    uint32_t value = 0;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

struct QnKOutput
{
    float* output;
    const float* input;
#if defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t sum0;
    float32x4_t sum1;
    float32x4_t sum2;
    float32x4_t sum3;
#endif
};

static void get_scale_min_k4(int index,
                             const uint8_t* scales,
                             uint8_t& scale,
                             uint8_t& minimum) noexcept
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

#if defined(__aarch64__) || defined(_M_ARM64)
static inline void qnk_i8_to_f32(int8x8_t values,
                                 float scale,
                                 float minimum,
                                 bool affine,
                                 QnKOutput& output,
                                 uint32_t index) noexcept
{
    const int16x8_t wide = vmovl_s8(values);
    float32x4_t low = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))), scale);
    float32x4_t high = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wide))), scale);
    if (affine)
    {
        const float32x4_t min_values = vdupq_n_f32(minimum);
        low = vsubq_f32(low, min_values);
        high = vsubq_f32(high, min_values);
    }
    if (!output.input)
    {
        vst1q_f32(output.output + index, low);
        vst1q_f32(output.output + index + 4, high);
    }
    else if ((index & 8u) == 0)
    {
        output.sum0 = vfmaq_f32(output.sum0, low, vld1q_f32(output.input + index));
        output.sum1 = vfmaq_f32(output.sum1, high, vld1q_f32(output.input + index + 4));
    }
    else
    {
        output.sum2 = vfmaq_f32(output.sum2, low, vld1q_f32(output.input + index));
        output.sum3 = vfmaq_f32(output.sum3, high, vld1q_f32(output.input + index + 4));
    }
}
#endif

static void dequantize_q2(const uint8_t* block, QnKOutput& output) noexcept
{
    const float d = load_f16(block + 80);
    const float minimum = load_f16(block + 82);
    const uint8_t* scales = block;
    const uint8_t* q = block + 16;
    int scale_index = 0;
    for (uint32_t n = 0; n < qnk_block_elements; n += 128)
    {
        int shift = 0;
        for (int group = 0; group < 4; ++group)
        {
            for (int half = 0; half < 2; ++half)
            {
                const uint8_t scale_min = scales[scale_index++];
                const float dl = d * (scale_min & 0x0fu);
                const float ml = minimum * (scale_min >> 4);
                const uint8_t* source = q + n / 4 + half * 16;
                const uint32_t index = n + group * 32 + half * 16;
#if defined(__aarch64__) || defined(_M_ARM64)
                for (int lane = 0; lane < 16; lane += 8)
                {
                    const int8x8_t shift_count = vdup_n_s8(static_cast<int8_t>(-shift));
                    const uint8x8_t values = vand_u8(vshl_u8(vld1_u8(source + lane), shift_count),
                                                     vdup_n_u8(3));
                    qnk_i8_to_f32(vreinterpret_s8_u8(values), dl, ml, true,
                                  output, index + lane);
                }
#else
                for (int lane = 0; lane < 16; ++lane)
                    output.output[index + lane] = dl * static_cast<float>((source[lane] >> shift) & 3u) - ml;
#endif
            }
            shift += 2;
        }
    }
}

static void dequantize_q3(const uint8_t* block, QnKOutput& output) noexcept
{
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t auxiliary[4] = {};
    std::memcpy(auxiliary, block + 96, 12);
    const uint32_t temporary = auxiliary[2];
    auxiliary[2] = ((auxiliary[0] >> 4) & kmask2) | (((temporary >> 4) & kmask1) << 4);
    auxiliary[3] = ((auxiliary[1] >> 4) & kmask2) | (((temporary >> 6) & kmask1) << 4);
    auxiliary[0] = (auxiliary[0] & kmask2) | (((temporary >> 0) & kmask1) << 4);
    auxiliary[1] = (auxiliary[1] & kmask2) | (((temporary >> 2) & kmask1) << 4);
    int8_t scales[16] = {};
    std::memcpy(scales, auxiliary, sizeof(scales));
    const float d = load_f16(block + 108);
    const uint8_t* q = block + 32;
    const uint8_t* high_bits = block;
    uint8_t mask = 1;
    int scale_index = 0;
    for (uint32_t n = 0; n < qnk_block_elements; n += 128)
    {
        int shift = 0;
        for (int group = 0; group < 4; ++group)
        {
            for (int half = 0; half < 2; ++half)
            {
                const float scale = d * static_cast<float>(scales[scale_index++] - 32);
#if defined(__aarch64__) || defined(_M_ARM64)
                for (int lane = 0; lane < 16; lane += 8)
                {
                    const uint8_t* source = q + n / 4 + half * 16 + lane;
                    const uint8x8_t values = vand_u8(vshl_u8(vld1_u8(source),
                                                             vdup_n_s8(static_cast<int8_t>(-shift))),
                                                     vdup_n_u8(3));
                    const uint8x8_t bits = vand_u8(vld1_u8(high_bits + half * 16 + lane),
                                                   vdup_n_u8(mask));
                    const uint8x8_t high = vand_u8(vceq_u8(bits, vdup_n_u8(0)),
                                                   vdup_n_u8(4));
                    qnk_i8_to_f32(vreinterpret_s8_u8(vsub_u8(values, high)),
                                  scale, 0.0f, false,
                                  output, n + group * 32 + half * 16 + lane);
                }
#else
                for (int lane = 0; lane < 16; ++lane)
                {
                    const int high = (high_bits[half * 16 + lane] & mask) != 0 ? 0 : 4;
                    const int value = static_cast<int>((q[n / 4 + half * 16 + lane] >> shift) & 3u) - high;
                    output.output[n + group * 32 + half * 16 + lane] = scale * value;
                }
#endif
            }
            shift += 2;
            mask = static_cast<uint8_t>(mask << 1);
        }
    }
}

static void dequantize_q4(const uint8_t* block, QnKOutput& output) noexcept
{
    const float d = load_f16(block);
    const float minimum = load_f16(block + 2);
    const uint8_t* scales = block + 4;
    const uint8_t* q = block + 16;
    int scale_index = 0;
    for (uint32_t n = 0; n < qnk_block_elements; n += 64)
    {
        const uint8_t* source = q + n / 2;
        for (int half = 0; half < 2; ++half)
        {
            uint8_t scale_value = 0;
            uint8_t min_value = 0;
            get_scale_min_k4(scale_index++, scales, scale_value, min_value);
            const float scale = d * scale_value;
            const float minimum_value = minimum * min_value;
            const uint32_t index = n + half * 32;
#if defined(__aarch64__) || defined(_M_ARM64)
            for (int lane = 0; lane < 32; lane += 8)
            {
                const uint8x8_t packed = vld1_u8(source + lane);
                const uint8x8_t values = half == 0 ? vand_u8(packed, vdup_n_u8(0x0fu)) : vshr_n_u8(packed, 4);
                qnk_i8_to_f32(vreinterpret_s8_u8(values), scale, minimum_value, true, output, index + lane);
            }
#else
            for (int lane = 0; lane < 32; ++lane)
            {
                const uint8_t packed = source[lane];
                const uint8_t value = half == 0 ? packed & 0x0fu : packed >> 4;
                output.output[index + lane] = scale * static_cast<float>(value) - minimum_value;
            }
#endif
        }
    }
}

static void dequantize_q5(const uint8_t* block, QnKOutput& output) noexcept
{
    const float d = load_f16(block);
    const float minimum = load_f16(block + 2);
    const uint8_t* scales = block + 4;
    const uint8_t* high_bits = block + 16;
    const uint8_t* low_bits = block + 48;
    int scale_index = 0;
    uint8_t first_mask = 1;
    uint8_t second_mask = 2;
    for (uint32_t n = 0; n < qnk_block_elements; n += 64)
    {
        for (int half = 0; half < 2; ++half)
        {
            uint8_t scale_value = 0;
            uint8_t min_value = 0;
            get_scale_min_k4(scale_index++, scales, scale_value, min_value);
            const float scale = d * scale_value;
            const float minimum_value = minimum * min_value;
            const uint8_t mask = half == 0 ? first_mask : second_mask;
            const uint32_t index = n + half * 32;
#if defined(__aarch64__) || defined(_M_ARM64)
            for (int lane = 0; lane < 32; lane += 8)
            {
                const uint8x8_t low = vld1_u8(low_bits + n / 2 + lane);
                const uint8x8_t high = vld1_u8(high_bits + lane);
                const uint8x8_t unpacked = half == 0 ? vand_u8(low, vdup_n_u8(0x0fu)) : vshr_n_u8(low, 4);
                const uint8x8_t high_value = vand_u8(vcgt_u8(vand_u8(high, vdup_n_u8(mask)),
                                                             vdup_n_u8(0)),
                                                     vdup_n_u8(16));
                qnk_i8_to_f32(vreinterpret_s8_u8(vadd_u8(unpacked, high_value)),
                              scale, minimum_value, true, output, index + lane);
            }
#else
            for (int lane = 0; lane < 32; ++lane)
            {
                const uint8_t low = low_bits[n / 2 + lane];
                const int high = (high_bits[lane] & mask) != 0 ? 16 : 0;
                const uint8_t value = half == 0 ? low & 0x0fu : low >> 4;
                output.output[index + lane] = scale * static_cast<float>(value + high) - minimum_value;
            }
#endif
        }
        first_mask = static_cast<uint8_t>(first_mask << 2);
        second_mask = static_cast<uint8_t>(second_mask << 2);
    }
}

// Keep the decoder in the caller so fused accumulators remain local.
#if defined(_MSC_VER) && defined(_M_ARM64)
static __forceinline void dequantize_q6(const uint8_t* block, QnKOutput& output) noexcept
#else
#if defined(__aarch64__)
__attribute__((always_inline))
#endif
static inline void dequantize_q6(const uint8_t* block, QnKOutput& output) noexcept
#endif
{
    const float d = load_f16(block + 208);
    const uint8_t* low_bits = block;
    const uint8_t* high_bits = block + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
    for (uint32_t n = 0; n < qnk_block_elements; n += 128)
    {
        const uint8_t* low = low_bits + n / 2;
        const uint8_t* high = high_bits + n / 4;
        const int scale_base = static_cast<int>(n / 16);
#if defined(__aarch64__) || defined(_M_ARM64)
        for (int quarter = 0; quarter < 4; ++quarter)
        {
            for (int lane = 0; lane < 32; lane += 8)
            {
                const uint8x8_t packed_low = vld1_u8(low + (quarter & 1) * 32 + lane);
                const uint8x8_t low_value = quarter < 2
                                                ? vand_u8(packed_low, vdup_n_u8(0x0fu))
                                                : vshr_n_u8(packed_low, 4);
                const uint8x8_t high_value = vand_u8(vshl_u8(vld1_u8(high + lane),
                                                             vdup_n_s8(static_cast<int8_t>(-2 * quarter))),
                                                     vdup_n_u8(3));
                const uint8x8_t value = vsub_u8(vorr_u8(low_value, vshl_n_u8(high_value, 4)), vdup_n_u8(32));
                const float scale = d * scales[scale_base + 2 * quarter + lane / 16];
                qnk_i8_to_f32(vreinterpret_s8_u8(value), scale, 0.0f, false, output,
                              n + quarter * 32 + lane);
            }
        }
#else
        for (int lane = 0; lane < 32; ++lane)
        {
            const int q1 = static_cast<int>((low[lane] & 0x0fu) | (((high[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((low[lane + 32] & 0x0fu) | (((high[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((low[lane] >> 4) | (((high[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((low[lane + 32] >> 4) | (((high[lane] >> 6) & 3u) << 4)) - 32;
            output.output[n + lane] = d * scales[scale_base + lane / 16] * q1;
            output.output[n + lane + 32] = d * scales[scale_base + lane / 16 + 2] * q2;
            output.output[n + lane + 64] = d * scales[scale_base + lane / 16 + 4] * q3;
            output.output[n + lane + 96] = d * scales[scale_base + lane / 16 + 6] * q4;
        }
#endif
    }
}

static void dequantize_q8(const uint8_t* block, QnKOutput& output) noexcept
{
    float scale = 0.0f;
    std::memcpy(&scale, block, sizeof(scale));
    const int8_t* values = reinterpret_cast<const int8_t*>(block + 4);
#if defined(__aarch64__) || defined(_M_ARM64)
    for (uint32_t index = 0; index < qnk_block_elements; index += 16)
    {
        const int8x16_t packed = vld1q_s8(values + index);
        qnk_i8_to_f32(vget_low_s8(packed), scale, 0.0f, false, output, index);
        qnk_i8_to_f32(vget_high_s8(packed), scale, 0.0f, false, output, index + 8);
    }
#else
    for (uint32_t index = 0; index < qnk_block_elements; ++index)
        output.output[index] = scale * static_cast<float>(values[index]);
#endif
}

static void dequantize_q8_0(const uint8_t* block, QnKOutput& output) noexcept
{
    const float scale = load_f16(block);
    const int8_t* values = reinterpret_cast<const int8_t*>(block + 2);
#if defined(__aarch64__) || defined(_M_ARM64)
    for (uint32_t index = 0; index < 32; index += 16)
    {
        const int8x16_t packed = vld1q_s8(values + index);
        qnk_i8_to_f32(vget_low_s8(packed), scale, 0.0f, false, output, index);
        qnk_i8_to_f32(vget_high_s8(packed), scale, 0.0f, false, output, index + 8);
    }
#else
    for (uint32_t index = 0; index < 32; ++index)
        output.output[index] = scale * static_cast<float>(values[index]);
#endif
}

static float ue4m3_to_float(uint8_t value) noexcept
{
    if (value == 0 || value == 0x7fu)
        return 0.0f;
    const uint32_t exponent = (value >> 3) & 15u;
    const uint32_t mantissa = value & 7u;
    if (exponent == 0)
        return static_cast<float>(mantissa) * 0.0009765625f;
    const uint32_t bits = (exponent + 119u) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return scale * (1.0f + static_cast<float>(mantissa) * 0.125f);
}

static void dequantize_nvfp4(const uint8_t* block, QnKOutput& output) noexcept
{
    static constexpr float doubled_e2m1[16] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
                                               -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};
    for (uint32_t subblock = 0; subblock < 4; ++subblock)
    {
        const float scale = ue4m3_to_float(block[subblock]);
        const uint8_t* codes = block + 4 + subblock * 8;
        float* decoded = output.output + subblock * 16;
        for (uint32_t index = 0; index < 8; ++index)
        {
            const uint8_t byte = codes[index];
            const float low = doubled_e2m1[byte & 15u];
            const float high = doubled_e2m1[byte >> 4];
            decoded[index] = std::copysign(std::fabs(low) * scale, low);
            decoded[index + 8] = std::copysign(std::fabs(high) * scale, high);
        }
    }
}

static void dequantize_q4(DType dtype, const uint8_t* block, QnKOutput& output) noexcept
{
    const bool affine = dtype == DType::Q4_1;
    const float scale = load_f16(block);
    const float minimum = affine ? -load_f16(block + 2) : 0.0f;
    const uint8_t* values = block + (affine ? 4 : 2);
#if defined(__aarch64__) || defined(_M_ARM64)
    std::array<int8_t, 16> low;
    std::array<int8_t, 16> high;
    for (uint32_t index = 0; index < 16; ++index)
    {
        low[index] = static_cast<int8_t>(static_cast<int>(values[index] & 15u) - (affine ? 0 : 8));
        high[index] = static_cast<int8_t>(static_cast<int>(values[index] >> 4) - (affine ? 0 : 8));
    }
    for (uint32_t index = 0; index < 16; index += 8)
    {
        qnk_i8_to_f32(vld1_s8(low.data() + index), scale, minimum, affine, output, index);
        qnk_i8_to_f32(vld1_s8(high.data() + index), scale, minimum, affine, output, index + 16);
    }
#else
    for (uint32_t index = 0; index < 16; ++index)
    {
        const int low = static_cast<int>(values[index] & 15u) - (affine ? 0 : 8);
        const int high = static_cast<int>(values[index] >> 4) - (affine ? 0 : 8);
        output.output[index] = scale * static_cast<float>(low) - minimum;
        output.output[index + 16] = scale * static_cast<float>(high) - minimum;
    }
#endif
}

static void dequantize_q5_0(const uint8_t* block, QnKOutput& output) noexcept
{
    const float scale = load_f16(block);
    const uint32_t high_bits = load_u32(block + 2);
    const uint8_t* values = block + 6;
#if defined(__aarch64__) || defined(_M_ARM64)
    std::array<int8_t, 16> low;
    std::array<int8_t, 16> high;
    for (uint32_t index = 0; index < 16; ++index)
    {
        low[index] = static_cast<int8_t>(static_cast<int>((values[index] & 15u) | (((high_bits >> index) & 1u) << 4)) - 16);
        high[index] = static_cast<int8_t>(static_cast<int>((values[index] >> 4) | (((high_bits >> (index + 16)) & 1u) << 4)) - 16);
    }
    for (uint32_t index = 0; index < 16; index += 8)
    {
        qnk_i8_to_f32(vld1_s8(low.data() + index), scale, 0.0f, false, output, index);
        qnk_i8_to_f32(vld1_s8(high.data() + index), scale, 0.0f, false, output, index + 16);
    }
#else
    for (uint32_t index = 0; index < 16; ++index)
    {
        const int low = static_cast<int>((values[index] & 15u) | (((high_bits >> index) & 1u) << 4)) - 16;
        const int high = static_cast<int>((values[index] >> 4) | (((high_bits >> (index + 16)) & 1u) << 4)) - 16;
        output.output[index] = scale * static_cast<float>(low);
        output.output[index + 16] = scale * static_cast<float>(high);
    }
#endif
}

static void dequantize_iq4_nl(const uint8_t* block, QnKOutput& output) noexcept
{
    const float scale = load_f16(block);
    const uint8_t* values = block + 2;
#if defined(__aarch64__) || defined(_M_ARM64)
    const int8x16_t table = vld1q_s8(iq4_nl_values);
    const uint8x16_t packed = vld1q_u8(values);
    const int8x16_t low = vqtbl1q_s8(table, vandq_u8(packed, vdupq_n_u8(15)));
    const int8x16_t high = vqtbl1q_s8(table, vshrq_n_u8(packed, 4));
    qnk_i8_to_f32(vget_low_s8(low), scale, 0.0f, false, output, 0);
    qnk_i8_to_f32(vget_high_s8(low), scale, 0.0f, false, output, 8);
    qnk_i8_to_f32(vget_low_s8(high), scale, 0.0f, false, output, 16);
    qnk_i8_to_f32(vget_high_s8(high), scale, 0.0f, false, output, 24);
#else
    for (uint32_t index = 0; index < 16; ++index)
    {
        output.output[index] = scale * static_cast<float>(iq4_nl_values[values[index] & 15u]);
        output.output[index + 16] = scale * static_cast<float>(iq4_nl_values[values[index] >> 4]);
    }
#endif
}

static void dequantize_iq4_xs(const uint8_t* block, QnKOutput& output) noexcept
{
    const float scale = load_f16(block);
    const uint16_t scales_high = load_u16(block + 2);
    const uint8_t* scales_low = block + 4;
    const uint8_t* values = block + 8;
    for (uint32_t group = 0; group < 8; ++group)
    {
        const uint32_t packed_scale = ((scales_low[group / 2] >> ((group & 1u) * 4)) & 15u)
                                      | (((scales_high >> (group * 2)) & 3u) << 4);
        const float group_scale = scale * static_cast<float>(static_cast<int>(packed_scale) - 32);
        const uint8_t* packed = values + group * 16;
        for (uint32_t index = 0; index < 16; ++index)
        {
            output.output[group * 32 + index] = group_scale * iq4_nl_values[packed[index] & 15u];
            output.output[group * 32 + index + 16] = group_scale * iq4_nl_values[packed[index] >> 4];
        }
    }
}

static void dequantize_q5_1(const uint8_t* block, QnKOutput& output) noexcept
{
    const float scale = load_f16(block);
    const float minimum = load_f16(block + 2);
    const uint32_t high = load_u32(block + 4);
    const uint8_t* values = block + 8;
#if defined(__aarch64__) || defined(_M_ARM64)
    std::array<int8_t, 32> decoded;
    for (uint32_t index = 0; index < 32; ++index)
        decoded[index] = static_cast<int8_t>(((values[index % 16] >> (index / 16 * 4)) & 15u)
                                             | (((high >> index) & 1u) << 4));
    for (uint32_t index = 0; index < 32; index += 8)
        qnk_i8_to_f32(vld1_s8(decoded.data() + index), scale, -minimum, true, output, index);
#else
    for (uint32_t index = 0; index < 32; ++index)
    {
        const uint32_t value = ((values[index % 16] >> (index / 16 * 4)) & 15u)
                               | (((high >> index) & 1u) << 4);
        output.output[index] = scale * static_cast<float>(value) + minimum;
    }
#endif
}

// IQ1/IQ2/IQ3, TQ1_0/TQ2_0, and Q1_0/Q2_0 block decoders using the codebooks in iq_quants.h.
static bool is_extended_qnk_dtype(DType dtype) noexcept
{
    switch (dtype)
    {
    case DType::IQ2XXS:
    case DType::IQ2XS:
    case DType::IQ2S:
    case DType::IQ3XXS:
    case DType::IQ3S:
    case DType::IQ1S:
    case DType::IQ1M:
    case DType::TQ1_0:
    case DType::TQ2_0:
    case DType::Q1_0:
    case DType::Q2_0:
        return true;
    default:
        return false;
    }
}

// Grid entries pack eight byte codes into one little-endian 64-bit word.
static uint8_t grid_u64_byte(uint64_t entry, uint32_t index) noexcept
{
    return static_cast<uint8_t>(entry >> (index * 8));
}

static int8_t grid_u64_signed_byte(uint64_t entry, uint32_t index) noexcept
{
    return static_cast<int8_t>(static_cast<uint8_t>(entry >> (index * 8)));
}

static uint8_t grid_u32_byte(uint32_t entry, uint32_t index) noexcept
{
    return static_cast<uint8_t>(entry >> (index * 8));
}

// dequantize_row_iq2_xxs: 2.0625 bpw, 32 blocks of 8 values, grid index in the
// four low bytes and scale/signs in the high half of each 8-byte group.
static void dequantize_iq2_xxs(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    for (uint32_t group = 0; group < qnk_block_elements / 32; ++group)
    {
        const uint8_t* aux = block + 2 + group * 8;
        const uint32_t scale_signs = load_u32(aux + 4);
        const float db = d * (0.5f + static_cast<float>(scale_signs >> 28)) * 0.25f;
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint64_t grid = iq2xxs_grid[aux[lane]];
            const uint8_t signs = ksigns_iq2xs[(scale_signs >> (7 * lane)) & 127u];
            for (uint32_t index = 0; index < 8; ++index)
            {
                const float value = db * static_cast<float>(grid_u64_byte(grid, index));
                destination[lane * 8 + index] = (signs & kmask_iq2xs[index]) != 0 ? -value : value;
            }
        }
    }
}

// dequantize_row_iq2_xs: 2.3125 bpw, one 9-bit grid index and 7 sign bits per
// 8-value group; two groups share the nibble scale of their 32-value block.
static void dequantize_iq2_xs(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* scales = block + 66;
    for (uint32_t group = 0; group < qnk_block_elements / 32; ++group)
    {
        const float db0 = d * (0.5f + static_cast<float>(scales[group] & 0x0fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[group] >> 4)) * 0.25f;
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint16_t code = load_u16(qs + (group * 4 + lane) * 2);
            const uint64_t grid = iq2xs_grid[code & 511u];
            const uint8_t signs = ksigns_iq2xs[code >> 9];
            const float db = lane < 2 ? db0 : db1;
            for (uint32_t index = 0; index < 8; ++index)
            {
                const float value = db * static_cast<float>(grid_u64_byte(grid, index));
                destination[lane * 8 + index] = (signs & kmask_iq2xs[index]) != 0 ? -value : value;
            }
        }
    }
}

// dequantize_row_iq2_s: 2.5625 bpw, 8-bit grid index with the two high bits in
// the block's qh byte and explicit sign bytes after the 32 grid indices.
static void dequantize_iq2_s(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* signs = qs + 32;
    const uint8_t* qh = block + 66;
    const uint8_t* scales = block + 74;
    for (uint32_t group = 0; group < qnk_block_elements / 32; ++group)
    {
        const float db0 = d * (0.5f + static_cast<float>(scales[group] & 0x0fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[group] >> 4)) * 0.25f;
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint32_t code = qs[lane] | ((static_cast<uint32_t>(qh[group]) << (8 - 2 * lane)) & 0x300u);
            const uint64_t grid = iq2s_grid[code];
            const uint8_t sign_bits = signs[lane];
            const float db = lane < 2 ? db0 : db1;
            for (uint32_t index = 0; index < 8; ++index)
            {
                const float value = db * static_cast<float>(grid_u64_byte(grid, index));
                destination[lane * 8 + index] = (sign_bits & kmask_iq2xs[index]) != 0 ? -value : value;
            }
        }
        qs += 4;
        signs += 4;
    }
}

// dequantize_row_iq3_xxs: 3.0625 bpw, two 8-bit grid lookups (4 values each)
// and one 7-bit sign mask per 8-value group.
static void dequantize_iq3_xxs(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* scales_and_signs = qs + 64;
    for (uint32_t group = 0; group < qnk_block_elements / 32; ++group)
    {
        const uint32_t packed = load_u32(scales_and_signs + group * 4);
        const float db = d * (0.5f + static_cast<float>(packed >> 28)) * 0.5f;
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint8_t signs = ksigns_iq2xs[(packed >> (7 * lane)) & 127u];
            const uint32_t grid1 = iq3xxs_grid[qs[group * 8 + lane * 2]];
            const uint32_t grid2 = iq3xxs_grid[qs[group * 8 + lane * 2 + 1]];
            for (uint32_t index = 0; index < 4; ++index)
            {
                const float first = db * static_cast<float>(grid_u32_byte(grid1, index));
                const float second = db * static_cast<float>(grid_u32_byte(grid2, index));
                destination[lane * 8 + index] = (signs & kmask_iq2xs[index]) != 0 ? -first : first;
                destination[lane * 8 + index + 4] = (signs & kmask_iq2xs[index + 4]) != 0 ? -second : second;
            }
        }
    }
}

// dequantize_row_iq3_s: 3.4375 bpw, a 9-bit grid index (8 bits in qs plus one
// qh bit per lookup) and explicit sign bytes; the 4-bit scales are shared by
// two consecutive 32-value groups.
static void dequantize_iq3_s(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 66;
    const uint8_t* signs = block + 74;
    const uint8_t* scales = block + 106;
    for (uint32_t pair = 0; pair < qnk_block_elements / 64; ++pair)
    {
        const float db0 = d * (1.0f + 2.0f * static_cast<float>(scales[pair] & 0x0fu));
        const float db1 = d * (1.0f + 2.0f * static_cast<float>(scales[pair] >> 4));
        const uint8_t qh0 = qh[pair * 2];
        const uint8_t qh1 = qh[pair * 2 + 1];
        for (uint32_t half = 0; half < 2; ++half)
        {
            const uint8_t high = half == 0 ? qh0 : qh1;
            const uint8_t* half_qs = qs + pair * 16 + half * 8;
            const uint8_t* half_signs = signs + pair * 8 + half * 4;
            const float db = half == 0 ? db0 : db1;
            float* destination = output + (pair * 2 + half) * 32;
            for (uint32_t lane = 0; lane < 4; ++lane)
            {
                const uint32_t code1 = half_qs[lane * 2] | ((static_cast<uint32_t>(high) << (8 - 2 * lane)) & 0x100u);
                const uint32_t code2 = half_qs[lane * 2 + 1] | ((static_cast<uint32_t>(high) << (7 - 2 * lane)) & 0x100u);
                const uint32_t grid1 = iq3s_grid[code1];
                const uint32_t grid2 = iq3s_grid[code2];
                const uint8_t sign_bits = half_signs[lane];
                for (uint32_t index = 0; index < 4; ++index)
                {
                    const float first = db * static_cast<float>(grid_u32_byte(grid1, index));
                    const float second = db * static_cast<float>(grid_u32_byte(grid2, index));
                    destination[lane * 8 + index] = (sign_bits & kmask_iq2xs[index]) != 0 ? -first : first;
                    destination[lane * 8 + index + 4] = (sign_bits & kmask_iq2xs[index + 4]) != 0 ? -second : second;
                }
            }
        }
    }
}

// dequantize_row_iq1_s: 1.5625 bpw, one 11-bit grid index and a sign bit per
// 8-value group; the delta shifts the {-1,0,1} grid values.
static void dequantize_iq1_s(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 34;
    for (uint32_t group = 0; group < qnk_block_elements / 32; ++group)
    {
        const uint16_t high = load_u16(qh + group * 2);
        const float dl = d * (2.0f * static_cast<float>((high >> 12) & 7u) + 1.0f);
        const float delta = (high & 0x8000u) != 0 ? -iq1s_delta : iq1s_delta;
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint32_t code = static_cast<uint32_t>(qs[group * 4 + lane])
                                  | ((static_cast<uint32_t>(high >> (3 * lane)) & 7u) << 8);
            const uint64_t grid = iq1s_grid[code];
            for (uint32_t index = 0; index < 8; ++index)
                destination[lane * 8 + index] = dl * (static_cast<float>(grid_u64_signed_byte(grid, index)) + delta);
        }
    }
}

// dequantize_row_iq1_m: 1.75 bpw, same grid family with 3-bit scales packed in
// four 16-bit words and the sign bits at the low/high bit of each qh pair.
static void dequantize_iq1_m(const uint8_t* block, float* output) noexcept
{
    const uint8_t* qs = block;
    const uint8_t* qh = block + 32;
    const uint8_t* scales = block + 48;
    const uint16_t scale0 = load_u16(scales);
    const uint16_t scale1 = load_u16(scales + 2);
    const uint16_t scale2 = load_u16(scales + 4);
    const uint16_t scale3 = load_u16(scales + 6);
    const uint16_t scale_bits = static_cast<uint16_t>((scale0 >> 12) | ((scale1 >> 8) & 0x00f0u)
                                                      | ((scale2 >> 4) & 0x0f00u) | (scale3 & 0xf000u));
    const float d = f16_to_f32(scale_bits);
    for (uint32_t group = 0; group < qnk_block_elements / 32; ++group)
    {
        const uint16_t group_scale = load_u16(scales + (group / 2) * 2);
        const uint32_t shift = (group % 2) * 6;
        const float dl1 = d * (2.0f * static_cast<float>((group_scale >> shift) & 7u) + 1.0f);
        const float dl2 = d * (2.0f * static_cast<float>((group_scale >> (shift + 3)) & 7u) + 1.0f);
        const uint8_t high0 = qh[group * 2];
        const uint8_t high1 = qh[group * 2 + 1];
        uint32_t codes[4];
        codes[0] = qs[group * 4] | ((static_cast<uint32_t>(high0) << 8) & 0x700u);
        codes[1] = qs[group * 4 + 1] | ((static_cast<uint32_t>(high0) << 4) & 0x700u);
        codes[2] = qs[group * 4 + 2] | ((static_cast<uint32_t>(high1) << 8) & 0x700u);
        codes[3] = qs[group * 4 + 3] | ((static_cast<uint32_t>(high1) << 4) & 0x700u);
        float deltas[4];
        deltas[0] = (high0 & 0x08u) != 0 ? -iq1s_delta : iq1s_delta;
        deltas[1] = (high0 & 0x80u) != 0 ? -iq1s_delta : iq1s_delta;
        deltas[2] = (high1 & 0x08u) != 0 ? -iq1s_delta : iq1s_delta;
        deltas[3] = (high1 & 0x80u) != 0 ? -iq1s_delta : iq1s_delta;
        float* destination = output + group * 32;
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            const uint64_t grid = iq1s_grid[codes[lane]];
            const float dl = lane < 2 ? dl1 : dl2;
            for (uint32_t index = 0; index < 8; ++index)
                destination[lane * 8 + index] = dl * (static_cast<float>(grid_u64_signed_byte(grid, index)) + deltas[lane]);
        }
    }
}

// dequantize_row_tq1_0: 1.6875 bpw ternary. Five base-3 digits are packed per
// qs byte via the mod-256 multiply trick (3^5 = 243 < 256); four more digits
// per qh byte come after the 240 qs values.
static void dequantize_tq1_0(const uint8_t* block, float* output) noexcept
{
    static constexpr uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    const float d = load_f16(block + 52);
    float* destination = output;
    for (uint32_t n = 0; n < 5; ++n)
    {
        for (uint32_t index = 0; index < 32; ++index)
        {
            const uint8_t code = static_cast<uint8_t>(block[index] * pow3[n]);
            const uint32_t digit = (static_cast<uint32_t>(code) * 3u) >> 8;
            *destination++ = static_cast<float>(static_cast<int32_t>(digit) - 1) * d;
        }
    }
    for (uint32_t n = 0; n < 5; ++n)
    {
        for (uint32_t index = 0; index < 16; ++index)
        {
            const uint8_t code = static_cast<uint8_t>(block[32 + index] * pow3[n]);
            const uint32_t digit = (static_cast<uint32_t>(code) * 3u) >> 8;
            *destination++ = static_cast<float>(static_cast<int32_t>(digit) - 1) * d;
        }
    }
    for (uint32_t n = 0; n < 4; ++n)
    {
        for (uint32_t index = 0; index < 4; ++index)
        {
            const uint8_t code = static_cast<uint8_t>(block[48 + index] * pow3[n]);
            const uint32_t digit = (static_cast<uint32_t>(code) * 3u) >> 8;
            *destination++ = static_cast<float>(static_cast<int32_t>(digit) - 1) * d;
        }
    }
}

// dequantize_row_tq2_0: 2.0625 bpw ternary, four 2-bit codes per byte.
static void dequantize_tq2_0(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block + 64);
    float* destination = output;
    for (uint32_t chunk = 0; chunk < 2; ++chunk)
    {
        for (uint32_t lane = 0; lane < 4; ++lane)
        {
            for (uint32_t index = 0; index < 32; ++index)
            {
                const uint32_t code = (block[chunk * 32 + index] >> (lane * 2)) & 3u;
                *destination++ = static_cast<float>(static_cast<int32_t>(code) - 1) * d;
            }
        }
    }
}

// dequantize_row_q1_0: 128 values per block, one sign bit per value.
static void dequantize_q1_0(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    for (uint32_t index = 0; index < 128; ++index)
    {
        const uint8_t bit = static_cast<uint8_t>((block[2 + index / 8] >> (index % 8)) & 1u);
        output[index] = bit != 0 ? d : -d;
    }
}

// dequantize_row_q2_0: 64 values per block, four 2-bit codes per byte.
static void dequantize_q2_0(const uint8_t* block, float* output) noexcept
{
    const float d = load_f16(block);
    for (uint32_t index = 0; index < 64; ++index)
    {
        const uint32_t code = (block[2 + index / 4] >> ((index % 4) * 2)) & 3u;
        output[index] = static_cast<float>(static_cast<int32_t>(code) - 1) * d;
    }
}

static void dequantize_extended_qnk(DType dtype, const uint8_t* block, float* output) noexcept
{
    switch (dtype)
    {
    case DType::IQ2XXS: dequantize_iq2_xxs(block, output); break;
    case DType::IQ2XS: dequantize_iq2_xs(block, output); break;
    case DType::IQ2S: dequantize_iq2_s(block, output); break;
    case DType::IQ3XXS: dequantize_iq3_xxs(block, output); break;
    case DType::IQ3S: dequantize_iq3_s(block, output); break;
    case DType::IQ1S: dequantize_iq1_s(block, output); break;
    case DType::IQ1M: dequantize_iq1_m(block, output); break;
    case DType::TQ1_0: dequantize_tq1_0(block, output); break;
    case DType::TQ2_0: dequantize_tq2_0(block, output); break;
    case DType::Q1_0: dequantize_q1_0(block, output); break;
    case DType::Q2_0: dequantize_q2_0(block, output); break;
    default: break;
    }
}

// First block of one weight row plus the byte distance to the next block.
// Packed tiles interleave eight rows, so their blocks are eight slots apart.
uint32_t qnk_block_size(DType dtype) noexcept
{
    if (dtype == DType::NvFp4)
        return 64;
    if (dtype == DType::MxFp4)
        return 32;
    if (dtype == DType::Q1_0)
        return 128;
    if (dtype == DType::Q2_0)
        return 64;
    if (dtype == DType::IQ2XXS || dtype == DType::IQ2XS || dtype == DType::IQ2S
        || dtype == DType::IQ3XXS || dtype == DType::IQ3S
        || dtype == DType::IQ1S || dtype == DType::IQ1M
        || dtype == DType::TQ1_0 || dtype == DType::TQ2_0)
        return 256;
    return dtype == DType::Q8_0 || dtype == DType::IQ4NL || dtype == DType::Q5_1
                   || dtype == DType::Q4_0 || dtype == DType::Q4_1 || dtype == DType::Q5_0
               ? 32
               : (is_qnk_dtype(dtype) ? qnk_block_elements : 0);
}

uint32_t qnk_shader_type(DType dtype) noexcept
{
    // Ids 0..5 are the native K-quants in DType order (Q2K..Q8K); 6..16 add
    // INT4/BF16/F32/32-value/FP4 slots; 18..28 are the IQ/TQ/legacy families.
    if (dtype == DType::Int4)
        return 6u;
    if (dtype == DType::BFloat16)
        return 7u;
    if (dtype == DType::Float32)
        return 8u;
    if (dtype == DType::Q8_0)
        return 9u;
    if (dtype == DType::IQ4NL)
        return 10u;
    if (dtype == DType::Q5_1)
        return 11u;
    if (dtype == DType::Q4_0)
        return 12u;
    if (dtype == DType::Q4_1)
        return 13u;
    if (dtype == DType::Q5_0)
        return 14u;
    if (dtype == DType::IQ4XS)
        return 15u;
    if (dtype == DType::NvFp4)
        return 16u;
    if (dtype == DType::MxFp4)
        return 17u;
    if (dtype == DType::IQ2XXS)
        return 18u;
    if (dtype == DType::IQ2XS)
        return 19u;
    if (dtype == DType::IQ2S)
        return 20u;
    if (dtype == DType::IQ3XXS)
        return 21u;
    if (dtype == DType::IQ3S)
        return 22u;
    if (dtype == DType::IQ1S)
        return 23u;
    if (dtype == DType::IQ1M)
        return 24u;
    if (dtype == DType::TQ1_0)
        return 25u;
    if (dtype == DType::TQ2_0)
        return 26u;
    if (dtype == DType::Q1_0)
        return 27u;
    if (dtype == DType::Q2_0)
        return 28u;
    return static_cast<uint32_t>(dtype) - static_cast<uint32_t>(DType::Q2K);
}

size_t qnk_block_bytes(DType dtype) noexcept
{
    switch (dtype)
    {
    case DType::Q2K: return 84;
    case DType::Q3K: return 110;
    case DType::Q4K: return 144;
    case DType::Q5K: return 176;
    case DType::Q6K: return 210;
    case DType::Q8K: return 292;
    case DType::Q8_0: return 34;
    case DType::IQ4NL: return 18;
    case DType::Q5_1: return 24;
    case DType::Q4_0: return 18;
    case DType::Q4_1: return 20;
    case DType::Q5_0: return 22;
    case DType::IQ4XS: return 136;
    case DType::MxFp4: return 17;
    case DType::NvFp4: return 36;
    case DType::IQ2XXS: return 66;
    case DType::IQ2XS: return 74;
    case DType::IQ2S: return 82;
    case DType::IQ3XXS: return 98;
    case DType::IQ3S: return 110;
    case DType::IQ1S: return 50;
    case DType::IQ1M: return 56;
    case DType::TQ1_0: return 54;
    case DType::TQ2_0: return 66;
    case DType::Q1_0: return 18;
    case DType::Q2_0: return 18;
    default: return 0;
    }
}

uint64_t qnk_storage_bytes(DType dtype, size_t rows, uint32_t columns) noexcept
{
    if (!qnk_shape_supported(dtype, rows, columns))
        return 0;
    const uint64_t row_blocks = static_cast<uint64_t>(columns / qnk_block_size(dtype));
    const uint64_t bytes_per_block = qnk_block_bytes(dtype);
    if (row_blocks != 0 && bytes_per_block > std::numeric_limits<uint64_t>::max() / row_blocks)
        return 0;
    const uint64_t row_bytes = row_blocks * bytes_per_block;
    if (rows != 0 && row_bytes > std::numeric_limits<uint64_t>::max() / rows)
        return 0;
    return row_bytes * rows;
}

uint64_t qnk_packed_storage_bytes(DType dtype, size_t rows, uint32_t columns) noexcept
{
    if (!qnk_shape_supported(dtype, rows, columns)
        || rows > std::numeric_limits<size_t>::max() - 7)
    {
        return 0;
    }
    const uint64_t padded_rows = (rows + 7) / 8 * 8;
    const uint64_t block_count = columns / qnk_block_size(dtype);
    const uint64_t block_bytes = qnk_block_bytes(dtype);
    if (padded_rows > std::numeric_limits<uint64_t>::max() / block_count
        || padded_rows * block_count > std::numeric_limits<uint64_t>::max() / block_bytes)
    {
        return 0;
    }
    return padded_rows * block_count * block_bytes;
}

bool qnk_shape_supported(DType dtype, size_t rows, uint32_t columns) noexcept
{
    return is_qnk_dtype(dtype) && rows != 0 && columns != 0 && columns % qnk_block_size(dtype) == 0
           && qnk_block_bytes(dtype) != 0;
}

static inline float forward_qnk(DType dtype,
                                const uint8_t* block,
                                const float* input,
                                float* output) noexcept
{
    if (is_extended_qnk_dtype(dtype))
    {
        // The grid-family decoders are scalar and write exactly
        // qnk_block_size() values (256, 128 or 64); their dot product uses the
        // shared float kernel because there is no fused per-ISA variant yet.
        alignas(64) float decoded[qnk_block_elements];
        const uint32_t block_size = qnk_block_size(dtype);
        float* destination = output != nullptr ? output : decoded;
        dequantize_extended_qnk(dtype, block, destination);
        if (input != nullptr)
            return float_dot(destination, input, block_size);
        return 0.0f;
    }

    QnKOutput local;
    local.output = output;
    local.input = input;
#if defined(__aarch64__) || defined(_M_ARM64)
    if (local.input)
    {
        local.sum0 = vdupq_n_f32(0.0f);
        local.sum1 = vdupq_n_f32(0.0f);
        local.sum2 = vdupq_n_f32(0.0f);
        local.sum3 = vdupq_n_f32(0.0f);
    }
#endif
    switch (dtype)
    {
    case DType::Q2K: dequantize_q2(block, local); break;
    case DType::Q3K: dequantize_q3(block, local); break;
    case DType::Q4K: dequantize_q4(block, local); break;
    case DType::Q5K: dequantize_q5(block, local); break;
    case DType::Q6K: dequantize_q6(block, local); break;
    case DType::Q8K: dequantize_q8(block, local); break;
    case DType::Q8_0: dequantize_q8_0(block, local); break;
    case DType::IQ4NL: dequantize_iq4_nl(block, local); break;
    case DType::Q5_1: dequantize_q5_1(block, local); break;
    case DType::Q4_0:
    case DType::Q4_1: dequantize_q4(dtype, block, local); break;
    case DType::Q5_0: dequantize_q5_0(block, local); break;
    case DType::IQ4XS: dequantize_iq4_xs(block, local); break;
    case DType::NvFp4: dequantize_nvfp4(block, local); break;
    default:
        if (output)
            std::fill_n(output, qnk_block_elements, 0.0f);
        return 0.0f;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    if (local.input)
    {
        local.sum0 = vaddq_f32(vaddq_f32(local.sum0, local.sum1),
                               vaddq_f32(local.sum2, local.sum3));
        return vaddvq_f32(local.sum0);
    }
#endif
    return 0.0f;
}

void qnk_dequantize_block(DType dtype, const uint8_t* block, float* output) noexcept
{
    if (!block || !output || !is_qnk_dtype(dtype))
        return;
    if (qnk_block_size(dtype) == 32
        && (cpu_backend_caps().active_isa_flags & (CpuIsaX86Avx2Fma | CpuIsaX86Avx512)) != 0)
    {
        // The small-block decoders are installed by the AVX2 registration; an
        // AVX-512-only dispatch table can leave the slot empty, so fall through
        // to the scalar decoder instead of calling a null pointer.
        if (cpu_micro_ops().qnk_dequantize_block_32 != nullptr)
        {
            cpu_micro_ops().qnk_dequantize_block_32(dtype, block, output);
            return;
        }
    }
    if (qnk_block_size(dtype) == qnk_block_elements)
    {
        const CpuMicroOps& ops = cpu_micro_ops();
        if (ops.qnk_dequantize_block_256 != nullptr && ops.qnk_dequantize_block_256(dtype, block, output))
            return;
    }
    if (dtype == DType::Q6K)
    {
        QnKOutput destination;
        destination.output = output;
        destination.input = nullptr;
        dequantize_q6(block, destination);
        return;
    }
    forward_qnk(dtype, block, nullptr, output);
}

float qnk_dot_block(DType dtype, const uint8_t* block, const float* input) noexcept
{
    if (!block || !input || !is_qnk_dtype(dtype))
        return 0.0f;
    const CpuBackendCaps& caps = cpu_backend_caps();
    const CpuMicroOps& ops = cpu_micro_ops();
    const bool has_x86_simd = (caps.active_isa_flags & (CpuIsaX86Avx2Fma | CpuIsaX86Avx512)) != 0;
    const bool has_arm_neon = (caps.active_isa_flags & CpuIsaArmNeon) != 0;
    if (dtype == DType::NvFp4)
    {
        // The fused AVX2 kernel keeps the E2M1 expansion in registers instead
        // of decoding a 64-float tile per block.
        if (has_x86_simd && ops.qnk_dot_block != nullptr)
            return ops.qnk_dot_block(dtype, block, input);
        std::array<float, 64> decoded;
        qnk_dequantize_block(dtype, block, decoded.data());
        return float_dot(decoded.data(), input, static_cast<uint32_t>(decoded.size()));
    }
    if (qnk_block_size(dtype) == 32)
    {
        if (has_x86_simd && ops.qnk_dot_row != nullptr)
            return ops.qnk_dot_row(dtype, block, 0, 1, input);
        if (has_arm_neon)
            return forward_qnk(dtype, block, input, nullptr);
        if (ops.qnk_dot_block != nullptr)
            return ops.qnk_dot_block(dtype, block, input);
    }
    else if (qnk_block_size(dtype) == qnk_block_elements && has_x86_simd)
    {
        // Every native 256-value format now has a fused float dot; the block
        // decoders still handle anything an older dispatch table left out.
        if (ops.qnk_dot_block != nullptr)
            return ops.qnk_dot_block(dtype, block, input);
    }
    if (has_arm_neon
        && (dtype == DType::Q2K || dtype == DType::Q3K || dtype == DType::Q4K
            || dtype == DType::Q5K || dtype == DType::Q6K || dtype == DType::Q8K))
    {
        return forward_qnk(dtype, block, input, nullptr);
    }
    // Q1_0 (128) and Q2_0 (64) have narrower blocks than the 256-value scratch
    // tile; both the decode destination and the dot length follow the dtype.
    const uint32_t block_size = qnk_block_size(dtype);
    alignas(64) float decoded[qnk_block_elements];
    qnk_dequantize_block(dtype, block, decoded);
    return float_dot(decoded, input, block_size);
}

void qnk_q8k_quantize(const float* source, uint8_t* output, uint32_t columns) noexcept
{
    if (!source || !output || columns == 0 || columns % qnk_block_elements != 0)
        return;
    if (cpu_micro_ops().qnk_q8k_quantize != nullptr)
        cpu_micro_ops().qnk_q8k_quantize(source, output, columns);
}

} // namespace moe
} // namespace ncnn
