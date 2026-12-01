#ifndef NCNN_MOE_KERNELS_CPU_NCNN_MACRO_H
#define NCNN_MOE_KERNELS_CPU_NCNN_MACRO_H

#include "kernels/cpu/cpu_macro_ops.h"

namespace ncnn {
namespace moe {

struct CpuMicroOps;

// Registers ncnn-backed CPU whole-operator kernels into `ops`. Callers may
// override individual slots afterwards with faster native SIMD paths.
void register_ncnn_macro_ops(CpuMacroOps& ops) noexcept;

// Overrides scalar-only SwiGLU with ncnn::Swish when no native SIMD ISA is
// enabled in nmr. Per-head RoPE stays native because per-call ncnn::Mat setup
// outweighs SIMD gains on head_dim=128.
void register_ncnn_scalar_micro_ops(CpuMicroOps& ops) noexcept;

// Queries ncnn base CPU capability, version, and KMP blocktime state without
// exposing `<cpu.h>` or `<platform.h>` outside `src/kernels/cpu/ncnn/`.
[[nodiscard]] const char* ncnn_cpu_arch_name() noexcept;
[[nodiscard]] const char* ncnn_version_string() noexcept;
[[nodiscard]] int ncnn_kmp_blocktime() noexcept;
void ncnn_set_kmp_blocktime(int blocktime) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_KERNELS_CPU_NCNN_MACRO_H
