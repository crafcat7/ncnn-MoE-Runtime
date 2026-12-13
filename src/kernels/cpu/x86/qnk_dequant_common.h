#ifndef NCNN_MOE_KERNELS_CPU_X86_QNK_DEQUANT_COMMON_H
#define NCNN_MOE_KERNELS_CPU_X86_QNK_DEQUANT_COMMON_H

#include "kernels/iq_quants.h"

#include <cstdint>
#include <cstring>

namespace ncnn {
namespace moe {

// Converts NVFP4 UE4M3 (unsigned E4M3 without NaN payload) sub-block scale to float32.
static inline float qnk_x86_ue4m3_to_f32(uint8_t value) noexcept
{
    if (value == 0 || value == 0x7fu)
        return 0.0f;
    const uint32_t exponent = (value >> 3) & 15u;
    const uint32_t mantissa = value & 7u;
    if (exponent == 0)
        return static_cast<float>(mantissa) * 0.0009765625f;
    const uint32_t bits = (exponent + 119u) << 23;
    float scale = 0.0f;
    std::memcpy(&scale, &bits, sizeof(scale));
    return scale * (1.0f + static_cast<float>(mantissa) * 0.125f);
}

static inline uint16_t qnk_x86_load_u16(const uint8_t* source) noexcept
{
    uint16_t value = 0;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

static inline uint32_t qnk_x86_load_u32(const uint8_t* source) noexcept
{
    uint32_t value = 0;
    std::memcpy(&value, source, sizeof(value));
    return value;
}

static inline float qnk_x86_f16_to_f32(uint16_t value) noexcept
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16;
    uint32_t exponent = (value >> 10) & 0x1Fu;
    uint32_t mantissa = value & 0x3FFu;
    uint32_t bits = 0;
    if (exponent == 0)
    {
        if (mantissa == 0)
        {
            bits = sign;
        }
        else
        {
            exponent = 127 - 15 + 1;
            while ((mantissa & 0x400u) == 0)
            {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x3FFu;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    }
    else if (exponent == 0x1Fu)
    {
        bits = sign | 0x7F800000u | (mantissa << 13);
    }
    else
    {
        bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

// Expands 12 packed Q4_K/Q5_K scale bytes into [scale0..7][min0..7].
static inline void qnk_x86_unpack_k4_scales(const uint8_t* packed, uint32_t output[4]) noexcept
{
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    std::memcpy(output, packed, 12);
    output[3] = ((output[2] >> 4) & kmask2) | (((output[1] >> 6) & kmask3) << 4);
    const uint32_t scales = output[1] & kmask1;
    output[1] = (output[2] & kmask2) | (((output[0] >> 6) & kmask3) << 4);
    output[2] = scales;
    output[0] &= kmask1;
}

// Expands 12 packed Q3_K scale bytes into 16 signed 6-bit scales.
static inline void qnk_x86_unpack_k3_scales(const uint8_t* packed, int8_t output[16]) noexcept
{
    constexpr uint32_t kmask1 = 0x03030303;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t auxiliary[4] = {};
    std::memcpy(auxiliary, packed, 12);
    const uint32_t temporary = auxiliary[2];
    auxiliary[2] = ((auxiliary[0] >> 4) & kmask2) | (((temporary >> 4) & kmask1) << 4);
    auxiliary[3] = ((auxiliary[1] >> 4) & kmask2) | (((temporary >> 6) & kmask1) << 4);
    auxiliary[0] = (auxiliary[0] & kmask2) | (((temporary >> 0) & kmask1) << 4);
    auxiliary[1] = (auxiliary[1] & kmask2) | (((temporary >> 2) & kmask1) << 4);
    std::memcpy(output, auxiliary, 16);
}

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_KERNELS_CPU_X86_QNK_DEQUANT_COMMON_H
