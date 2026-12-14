#include "ops.h"

#include "activation.h"
#include "fastmath.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ops_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ncnn {
namespace moe {

float exact_scaled_silu(float value, float sigmoid_scale) noexcept
{
    return value / (1.0f + float_approximate_exp(-sigmoid_scale * value));
}

float scaled_silu(float value,
                  float sigmoid_scale,
                  uint64_t optimization_flags) noexcept
{
    return has_flag(optimization_flags, OptimizationCpuFastSilu)
               ? float_silu(value, sigmoid_scale)
               : exact_scaled_silu(value, sigmoid_scale);
}

const char* scaled_silu_kernel_name(uint64_t optimization_flags) noexcept
{
    return has_flag(optimization_flags, OptimizationCpuFastSilu)
               ? "polynomial"
               : "ncnn-fast-exp";
}

float expert_activation(float value,
                        ExpertActivation activation,
                        float limit,
                        uint64_t optimization_flags) noexcept
{
    switch (activation)
    {
    case ExpertActivation::Relu: return std::max(0.0f, value);
    case ExpertActivation::Silu:
        return scaled_silu(value, 1.0f, optimization_flags);
    case ExpertActivation::Gelu:
        return 0.5f * value
               * (1.0f + std::erf(value / std::sqrt(2.0f)));
    case ExpertActivation::GeluTanh:
        // TODO: scalar std::tanh only. Silu has a vectorized float_silu_mul
        // counterpart; add an AVX/NEON GELU-tanh kernel before CPU-only
        // GELU-tanh dense/MoE FFNs become a throughput target.
        return gelu_tanh(value);
    case ExpertActivation::ClampedSilu:
    {
        const float clamped = limit > 0.0f ? clamp_f32(value, -limit, limit) : value;
        return scaled_silu(clamped, 1.0f, optimization_flags);
    }
    case ExpertActivation::DeepSeekSwiGlu:
    {
        const float clamped = limit > 0.0f ? std::min(value, limit) : value;
        return scaled_silu(clamped, 1.0f, optimization_flags);
    }
    case ExpertActivation::GptOssSwiGlu: return value;
    case ExpertActivation::Relu2:
    {
        const float rect = std::max(0.0f, value);
        return rect * rect;
    }
    }
    return value;
}

} // namespace moe
} // namespace ncnn
