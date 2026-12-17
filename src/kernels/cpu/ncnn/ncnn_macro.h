#ifndef NCNN_MOE_KERNELS_CPU_NCNN_MACRO_H
#define NCNN_MOE_KERNELS_CPU_NCNN_MACRO_H

#include "kernels/cpu/cpu_macro_ops.h"
#include "ncnn/moe/platform.h"

namespace ncnn {
namespace moe {

struct CpuMicroOps;

// Registers ncnn-backed CPU whole-operator kernels into `ops`. Callers may
// override individual slots afterwards with faster native SIMD paths.
void register_ncnn_macro_ops(CpuMacroOps& ops) noexcept;

// Overrides scalar or ARM64 NEON SiLU/SwiGLU micro-ops with ncnn::Swish
// above benchmarked size thresholds while preserving exact native fallbacks
// for small vectors, parameterized variants, and aliased outputs.
void register_ncnn_micro_ops(CpuMicroOps& ops, uint64_t enabled_isa) noexcept;

// Queries ncnn base CPU capability, version, and KMP blocktime state without
// exposing `<cpu.h>` or `<platform.h>` outside `src/kernels/cpu/ncnn/`.
NCNN_MOE_NODISCARD const char* ncnn_cpu_arch_name() noexcept;
NCNN_MOE_NODISCARD const char* ncnn_version_string() noexcept;
NCNN_MOE_NODISCARD int ncnn_kmp_blocktime() noexcept;
void ncnn_set_kmp_blocktime(int blocktime) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_KERNELS_CPU_NCNN_MACRO_H
