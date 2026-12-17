#ifndef NCNN_MOE_BACKENDS_VULKAN_EXPERT_HOST_OFFLOAD_H
#define NCNN_MOE_BACKENDS_VULKAN_EXPERT_HOST_OFFLOAD_H

#include "ncnn/moe/types.h"

#include <cstddef>
#include <cstdint>

namespace ncnn {
namespace moe {

struct CompiledModel;
struct ExpertScratch;
struct LayerState;
struct MoeBlockPlan;

// True when a host-placed MoE layer in this model/batch is eligible for
// bounded-slab GPU execution instead of CPU fallback.
NCNN_MOE_NODISCARD bool host_expert_gpu_offload_eligible(const CompiledModel& model,
                                                         const MoeBlockPlan& moe,
                                                         size_t token_rows,
                                                         uint32_t residency_group) noexcept;

// Executes all active experts of a host-placed MoE layer on Vulkan using a
// bounded ping-pong weight slab and grouped-wave dispatch.
// Returns true on completion (publishing layer_state.combined_device or
// scratch.backend_aggregated_output); returns false cleanly on ineligible or
// transient allocation failure so the caller can fall back to CPU.
NCNN_MOE_NODISCARD bool forward_moe_host_layer_vulkan(const CompiledModel& model,
                                                      const MoeBlockPlan& moe,
                                                      LayerState& layer_state,
                                                      ExpertScratch& scratch,
                                                      uint32_t residency_group);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_BACKENDS_VULKAN_EXPERT_HOST_OFFLOAD_H
