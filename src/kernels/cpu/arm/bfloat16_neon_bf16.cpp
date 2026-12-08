#include "kernels/cpu/arm/arm_internal.h"
#include "kernels/cpu/scalar/scalar_internal.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>

#include <cstring>

namespace ncnn {
namespace moe {

// Converts FP32 elements to BF16 using ARMv8.6 round-to-nearest-even.
void neon_bf16_f32_to_bf16(uint16_t* dst, const float* src, uint32_t n) noexcept
{
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        const bfloat16x4_t b0 = vcvt_bf16_f32(vld1q_f32(src + i));
        const bfloat16x4_t b1 = vcvt_bf16_f32(vld1q_f32(src + i + 4));
        const bfloat16x4_t b2 = vcvt_bf16_f32(vld1q_f32(src + i + 8));
        const bfloat16x4_t b3 = vcvt_bf16_f32(vld1q_f32(src + i + 12));
        vst1q_u16(dst + i, vreinterpretq_u16_bf16(vcombine_bf16(b0, b1)));
        vst1q_u16(dst + i + 8, vreinterpretq_u16_bf16(vcombine_bf16(b2, b3)));
    }
    for (; i + 4 <= n; i += 4)
    {
        vst1_u16(dst + i, vreinterpret_u16_bf16(vcvt_bf16_f32(vld1q_f32(src + i))));
    }
    for (; i < n; ++i)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, src + i, sizeof(bits));
        const uint32_t rnd = 0x7fffu + ((bits >> 16) & 1u);
        dst[i] = static_cast<uint16_t>((bits + rnd) >> 16);
    }
}

Bf16Status neon_bf16_f32_to_bf16_checked(uint16_t* dst,
                                         const float* src,
                                         size_t n) noexcept
{
    const uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
    const uint32x4_t max_bf16 = vdupq_n_u32(0x7f7f7fffu);
    uint32x4_t bad = vdupq_n_u32(0);
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        const float32x4_t v0 = vld1q_f32(src + i);
        const float32x4_t v1 = vld1q_f32(src + i + 4);
        const float32x4_t v2 = vld1q_f32(src + i + 8);
        const float32x4_t v3 = vld1q_f32(src + i + 12);
        bad = vorrq_u32(bad, vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(v0), abs_mask), max_bf16));
        bad = vorrq_u32(bad, vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(v1), abs_mask), max_bf16));
        bad = vorrq_u32(bad, vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(v2), abs_mask), max_bf16));
        bad = vorrq_u32(bad, vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(v3), abs_mask), max_bf16));
        vst1q_u16(dst + i, vreinterpretq_u16_bf16(vcombine_bf16(vcvt_bf16_f32(v0), vcvt_bf16_f32(v1))));
        vst1q_u16(dst + i + 8, vreinterpretq_u16_bf16(vcombine_bf16(vcvt_bf16_f32(v2), vcvt_bf16_f32(v3))));
    }
    for (; i + 4 <= n; i += 4)
    {
        const float32x4_t v = vld1q_f32(src + i);
        bad = vorrq_u32(bad, vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(v), abs_mask), max_bf16));
        vst1_u16(dst + i, vreinterpret_u16_bf16(vcvt_bf16_f32(v)));
    }
    if (vmaxvq_u32(bad) != 0)
        return scalar_f32_to_bf16_checked(dst, src, i);
    return scalar_f32_to_bf16_checked(dst + i, src + i, n - i);
}

} // namespace moe
} // namespace ncnn

#endif
