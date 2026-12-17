#include "ncnn/moe/platform.h"
#ifndef NCNN_MOE_BACKENDS_DISPATCH_H
#define NCNN_MOE_BACKENDS_DISPATCH_H

namespace ncnn {
namespace moe {

class ActivationBuffer;
enum class ExecutionBackend;
struct CompiledOperator;

// Vulkan macro-operator dispatch boundary, symmetric to CpuMacroOps on CPU:
// - Base: ncnn CPU/Vulkan layers (InnerProduct, LayerNorm, Gemm, Softmax, SDPA).
// - Micro-kernels: CPU ISA primitives (CpuMicroOps) / Vulkan shaders (.comp).
// - Macro-operators: CPU whole-ops (CpuMacroOps) / Vulkan operators dispatched here.
NCNN_MOE_NODISCARD bool has_vulkan_linear_operator(const CompiledOperator* op) noexcept;
NCNN_MOE_NODISCARD bool has_vulkan_float8_or_linear_operator(const CompiledOperator* op) noexcept;

NCNN_MOE_NODISCARD bool dispatch_vulkan_linear(const CompiledOperator* op,
                                               const ActivationBuffer& input,
                                               ActivationBuffer& output,
                                               ExecutionBackend backend);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_BACKENDS_DISPATCH_H
