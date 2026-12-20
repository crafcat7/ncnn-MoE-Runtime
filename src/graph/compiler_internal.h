#ifndef NCNN_MOE_COMPILER_INTERNAL_H
#define NCNN_MOE_COMPILER_INTERNAL_H

#include "compiledmodel.h"
#include "ncnn/moe/platform.h"

#include <cstdint>
#include <string>

namespace ncnn {
namespace moe {

// Attention, PLE, and residual helpers implemented in `compiler_attention.cpp`.
NCNN_MOE_NODISCARD Result<void> compile_gated_residual_plan(const WeightStore& weights,
                                                            const std::string& prefix,
                                                            const MoeModelDescriptor& descriptor,
                                                            bool with_injection,
                                                            GatedResidualPlan& plan);

NCNN_MOE_NODISCARD Result<void> compile_ple_plan(CompiledModel& compiled,
                                                 const std::string& layer_name,
                                                 const PleDescriptor& descriptor,
                                                 PleBlockPlan& plan);

NCNN_MOE_NODISCARD Result<void> compile_attention(const WeightStore& weights, const std::string& layer_name,
                                                  const MoeModelDescriptor& descriptor, const LayerDescriptor& layer,
                                                  AttentionBlockPlan& plan);

// Bind a target or draft layer from its canonical weights.
NCNN_MOE_NODISCARD Result<void> compile_layer(CompiledModel& compiled, const std::string& layer_name,
                                              const LayerDescriptor& layer, CompiledLayerPlan& layer_plan, uint32_t flags);

NCNN_MOE_NODISCARD Result<void> compile_moe_layer(CompiledModel& compiled,
                                                  const std::string& layer_name,
                                                  const LayerDescriptor& layer,
                                                  CompiledLayerPlan& layer_plan,
                                                  bool use_file_backed_experts);

NCNN_MOE_NODISCARD Result<void> compile_dense_layer(CompiledModel& compiled,
                                                    const std::string& layer_name,
                                                    const LayerDescriptor& layer,
                                                    CompiledLayerPlan& layer_plan,
                                                    bool use_vulkan_experts);

// Speculative model compilation implemented in `compiler_speculative.cpp`.
NCNN_MOE_NODISCARD Result<void> compile_speculative_model(CompiledModel& compiled, uint32_t flags);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_COMPILER_INTERNAL_H
