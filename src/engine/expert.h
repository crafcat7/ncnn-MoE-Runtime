#ifndef NCNN_MOE_EXPERT_H
#define NCNN_MOE_EXPERT_H

#include "kernels/activationbuffer.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstddef>
#include <cstdint>

namespace ncnn {
namespace moe {

class WeightStore;
struct CompiledLayerPlan;
struct CompiledModel;
struct ExpertScratch;
struct ExpertWorkspace;
struct ExpertPlan;
struct ExpertVictimExecutionMetadata;
struct LayerState;
struct MoeBlockPlan;
struct SessionStatistics;
struct TensorData;
enum class ExecutionBackend;

// Input and output must be distinct; existing output capacity is reused.
NCNN_MOE_NODISCARD Result<void> forward_dense_ffn(const CompiledModel& model,
                                                  const ExpertPlan& ffn,
                                                  const ActivationBuffer& input,
                                                  ActivationBuffer& output,
                                                  ExpertWorkspace& workspace,
                                                  ExecutionBackend backend);

bool support_vulkan_expert(const ExpertPlan& expert,
                           const TensorData& gate_up,
                           const TensorData& down,
                           uint64_t optimization_flags,
                           const TensorData* up = nullptr);

NCNN_MOE_NODISCARD bool support_vulkan_experts(const WeightStore& weights,
                                               const MoeBlockPlan& moe,
                                               uint64_t optimization_flags) noexcept;

ExpertVictimExecutionMetadata victim_metadata(const CompiledModel& model,
                                              const ExpertPlan& expert,
                                              size_t token_count);

// Transfer dispatched routes into reusable execution slots and record demand.
void prepare_experts(const MoeBlockPlan& moe,
                     LayerState& layer_state,
                     SessionStatistics* stats);

// True when the routed Expert group of `moe` must execute from host payloads on
// the CPU (expert_host_layers placement) instead of the device Expert cache.
// Placement covers the first `expert_host_layers` main-graph layers in hybrid
// mode; speculative (MTP draft) Expert groups are never host-placed.
NCNN_MOE_NODISCARD bool is_host_expert_layer(const CompiledModel& model,
                                             const MoeBlockPlan& moe,
                                             uint32_t residency_group) noexcept;

NCNN_MOE_NODISCARD Result<void> forward_moe(const CompiledModel& model,
                                            const MoeBlockPlan& moe,
                                            LayerState& layer_state,
                                            SessionStatistics* stats,
                                            ExpertScratch& scratch,
                                            uint32_t residency_group,
                                            ExecutionBackend backend,
                                            bool prefetch,
                                            const CompiledLayerPlan* shared = nullptr);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_EXPERT_H
