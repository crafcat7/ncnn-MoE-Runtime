#include "kernels/cpu/arm/arm_internal.h"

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

} // namespace moe
} // namespace ncnn

#endif
