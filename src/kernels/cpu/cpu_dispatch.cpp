#include "kernels/cpu/cpu_ops.h"

#include "engine/cpu.h"
#include "kernels/cpu/ncnn/ncnn_macro.h"
#include "ncnn/moe/runtime.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

struct CpuDispatchState
{
    CpuMicroOps ops;
    CpuMacroOps macro_ops;
    CpuBackendCaps caps;
};

static std::string read_env_var(const char* name) noexcept
{
#if defined(_MSC_VER)
    char* raw = nullptr;
    size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || !raw)
        return {};
    std::unique_ptr<char, decltype(&std::free)> holder(raw, &std::free);
    return std::string(raw);
#else
    const char* raw = std::getenv(name);
    return raw ? std::string(raw) : std::string();
#endif
}

static uint64_t resolve_enabled_isa(uint64_t detected, const std::string& mode) noexcept
{
    if (mode.empty() || mode == "auto")
        return detected;
    if (mode == "scalar" || mode == "none")
        return 0;
    if (mode == "avx2")
        return detected & CpuIsaX86Avx2Fma;
    if (mode == "avx512")
        return detected & (CpuIsaX86Avx2Fma | CpuIsaX86Avx512 | CpuIsaX86Avx512Vnni | CpuIsaX86Avx512Bf16);
    constexpr uint64_t kArmFp16 = CpuIsaArmNeon | CpuIsaArmFp16;
    constexpr uint64_t kArmDot = kArmFp16 | CpuIsaArmDotProd;
    constexpr uint64_t kArmBf16 = kArmDot | CpuIsaArmBf16;
    constexpr uint64_t kArmI8mm = kArmBf16 | CpuIsaArmI8mm;
    constexpr uint64_t kArmSve2 = kArmI8mm | CpuIsaArmSve | CpuIsaArmSve2;
    if (mode == "neon")
        return detected & CpuIsaArmNeon;
    if (mode == "neon-fp16" || mode == "fp16")
        return detected & kArmFp16;
    if (mode == "dotprod" || mode == "neon-dotprod")
        return detected & kArmDot;
    if (mode == "bf16" || mode == "neon-bf16")
        return detected & kArmBf16;
    if (mode == "i8mm" || mode == "neon-i8mm")
        return detected & kArmI8mm;
    if (mode == "sve2" || mode == "arm-sve2")
        return detected & kArmSve2;
    return detected;
}

static bool ncnn_macro_enabled(const std::string& isa_mode) noexcept
{
    const std::string provider = read_env_var("NCNN_MOE_CPU_PROVIDER");
    if (provider == "ncnn" || provider == "1")
        return true;
    if (provider == "native" || provider == "0")
        return false;
    // Non-auto ISA overrides default to native unless NCNN_MOE_CPU_PROVIDER=ncnn.
    return isa_mode.empty() || isa_mode == "auto";
}

static int row_team_size(size_t rows) noexcept
{
#if defined(_OPENMP)
    if (omp_in_parallel() != 0)
        return 1;
    const int64_t n = static_cast<int64_t>(rows);
    const int64_t limit = static_cast<int64_t>(cpu_openmp_thread_limit());
    return static_cast<int>(std::min(std::max<int64_t>(1, n), std::max<int64_t>(1, limit)));
#else
    (void)rows;
    return 1;
#endif
}

bool native_rms_norm(const float* in,
                     size_t rows,
                     uint32_t cols,
                     const TensorData& w,
                     float eps,
                     float offset,
                     float* out)
{
    const CpuMicroOps& micro = cpu_micro_ops();
    const int team = row_team_size(rows);
    const int64_t n = static_cast<int64_t>(rows);
    if (w.dtype == DType::Float32)
    {
        const float* wp = w.float32_values().data();
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
        for (int64_t r = 0; r < n; ++r)
        {
            const size_t off = static_cast<size_t>(r) * cols;
            micro.float_rms_norm(out + off, in + off, wp, eps, offset, cols);
        }
        return true;
    }
    if (w.dtype == DType::BFloat16)
    {
        const uint16_t* wp = w.bfloat16_values().data();
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
        for (int64_t r = 0; r < n; ++r)
        {
            const size_t off = static_cast<size_t>(r) * cols;
            micro.bfloat16_rms_norm(out + off, in + off, wp, eps, offset, cols);
        }
        return true;
    }
    return false;
}

bool native_layer_norm(const float* in,
                       size_t rows,
                       uint32_t cols,
                       const TensorData& w,
                       const TensorData& b,
                       float eps,
                       float* out)
{
    const CpuMicroOps& micro = cpu_micro_ops();
    const int team = row_team_size(rows);
    const int64_t n = static_cast<int64_t>(rows);
    if (w.dtype == DType::Float32 && b.dtype == DType::Float32)
    {
        const float* wp = w.float32_values().data();
        const float* bp = b.float32_values().data();
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
        for (int64_t r = 0; r < n; ++r)
        {
            const size_t off = static_cast<size_t>(r) * cols;
            micro.float_layer_norm(out + off, in + off, wp, bp, eps, cols);
        }
        return true;
    }
    if (w.dtype == DType::BFloat16 && b.dtype == DType::BFloat16)
    {
        const uint16_t* wp = w.bfloat16_values().data();
        const uint16_t* bp = b.bfloat16_values().data();
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
        for (int64_t r = 0; r < n; ++r)
        {
            const size_t off = static_cast<size_t>(r) * cols;
            micro.bfloat16_layer_norm(out + off, in + off, wp, bp, eps, cols);
        }
        return true;
    }
    return false;
}

void native_softmax(float* v, uint32_t rows, uint32_t cols) noexcept
{
    const CpuMicroOps& micro = cpu_micro_ops();
    const int team = row_team_size(rows);
    const int64_t n = static_cast<int64_t>(rows);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
    for (int64_t r = 0; r < n; ++r)
    {
        float* row = v + static_cast<size_t>(r) * cols;
        const float maxv = micro.f32_scale_max(row, 1.0f, cols);
        if (!std::isfinite(maxv))
        {
            const float uniform = 1.0f / static_cast<float>(cols);
            for (uint32_t c = 0; c < cols; ++c)
                row[c] = uniform;
            continue;
        }
        const float sum = micro.f32_softmax(row, cols, maxv);
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        micro.float_scale_inplace(row, inv, cols);
    }
}

static const CpuDispatchState& cpu_dispatch_state() noexcept
{
    static const CpuDispatchState state = []() {
        CpuDispatchState init;
        const std::string isa_mode = read_env_var("NCNN_MOE_CPU_ISA");
        const uint64_t detected = cpu_isa_flags();
        const uint64_t enabled_isa = resolve_enabled_isa(detected, isa_mode);
        const bool macro_enabled = ncnn_macro_enabled(isa_mode);
        init.caps.detected_isa_flags = detected;
        init.caps.ncnn_arch = ncnn_cpu_arch_name();
        init.caps.ncnn_version = ncnn_version_string();
        init.caps.ncnn_macro_active = macro_enabled;

        register_scalar_micro_ops(init.ops, init.caps);
        register_x86_micro_ops(init.ops, init.caps, enabled_isa);
        register_arm_micro_ops(init.ops, init.caps, enabled_isa);
        if (macro_enabled)
            register_ncnn_micro_ops(init.ops, enabled_isa);

        // Register scalar baselines, layer ncnn base ops, then override with
        // faster native SIMD whole-op paths where benchmarks favor native.
        register_scalar_macro_ops(init.macro_ops);
        if (macro_enabled)
            register_ncnn_macro_ops(init.macro_ops);
        register_x86_macro_ops(init.macro_ops, enabled_isa);
        register_arm_macro_ops(init.macro_ops, enabled_isa);

        return init;
    }();
    return state;
}

const CpuMicroOps& cpu_micro_ops() noexcept
{
    return cpu_dispatch_state().ops;
}

const CpuMacroOps& cpu_macro_ops() noexcept
{
    return cpu_dispatch_state().macro_ops;
}

const CpuBackendCaps& cpu_backend_caps() noexcept
{
    return cpu_dispatch_state().caps;
}

} // namespace moe
} // namespace ncnn
