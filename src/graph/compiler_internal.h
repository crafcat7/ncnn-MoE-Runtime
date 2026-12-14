#ifndef NCNN_MOE_COMPILER_INTERNAL_H
#define NCNN_MOE_COMPILER_INTERNAL_H

#include "compiledmodel.h"
#include "ncnn/moe/platform.h"

#include <cstdint>
#include <initializer_list>
#include <string>

namespace ncnn {
namespace moe {

// Shared tensor-binding helpers implemented in `compiler.cpp`.
NCNN_MOE_NODISCARD Result<void> assign_required_tensor(const WeightStore& weights,
                                                       const std::string& name,
                                                       std::initializer_list<uint32_t> shape,
                                                       DType dtype,
                                                       TensorHandle& destination);

NCNN_MOE_NODISCARD Result<TensorHandle> require_linear_tensor(const WeightStore& weights,
                                                              const std::string& name,
                                                              std::initializer_list<uint32_t> shape,
                                                              DType dtype);

NCNN_MOE_NODISCARD Result<void> bind_linear_tensor(const WeightStore& weights,
                                                   const std::string& name,
                                                   std::initializer_list<uint32_t> shape,
                                                   DType dtype,
                                                   TensorHandle& destination);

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

NCNN_MOE_NODISCARD Result<void> compile_latent_attention(const WeightStore& weights,
                                                         const std::string& layer_name,
                                                         const MoeModelDescriptor& descriptor,
                                                         const AttentionDescriptor& attention,
                                                         AttentionBlockPlan& plan);

NCNN_MOE_NODISCARD Result<void> compile_gated_delta_attention(const WeightStore& weights,
                                                              const std::string& layer_name,
                                                              const MoeModelDescriptor& descriptor,
                                                              const AttentionDescriptor& attention,
                                                              AttentionBlockPlan& plan);

NCNN_MOE_NODISCARD Result<void> compile_mamba2(const WeightStore& weights,
                                               const std::string& layer_name,
                                               const MoeModelDescriptor& descriptor,
                                               const AttentionDescriptor& attention,
                                               AttentionBlockPlan& plan);

NCNN_MOE_NODISCARD Result<void> compile_standard_attention(const WeightStore& weights,
                                                           const std::string& layer_name,
                                                           const MoeModelDescriptor& descriptor,
                                                           const LayerDescriptor& layer,
                                                           AttentionBlockPlan& plan);

// Dense FFN and MoE expert helpers implemented in `compiler_ffn.cpp`.
NCNN_MOE_NODISCARD Result<void> compile_shared_expert(const WeightStore& weights,
                                                      const std::string& layer_name,
                                                      const MoeModelDescriptor& descriptor,
                                                      const MoeDescriptor& moe,
                                                      ExpertPlan& shared);

NCNN_MOE_NODISCARD Result<void> finalize_expert(WeightStore& weights,
                                                ExpertPlan& expert,
                                                const std::string& prefix,
                                                const MoeDescriptor& moe,
                                                bool use_file_backed_experts);

NCNN_MOE_NODISCARD Result<void> compile_moe_layer(CompiledModel& compiled,
                                                  const std::string& layer_name,
                                                  const LayerDescriptor& layer,
                                                  CompiledLayerPlan& layer_plan,
                                                  bool use_file_backed_experts);

NCNN_MOE_NODISCARD Result<void> compile_dense_layer(CompiledModel& compiled,
                                                    const std::string& layer_name,
                                                    const LayerDescriptor& layer,
                                                    CompiledLayerPlan& layer_plan,
                                                    bool use_vulkan_experts,
                                                    bool parallel_ffn = false);

// Speculative model compilation implemented in `compiler_speculative.cpp`.
NCNN_MOE_NODISCARD Result<void> compile_speculative_model(CompiledModel& compiled,
                                                          bool use_file_backed_experts);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_COMPILER_INTERNAL_H
