#ifndef NCNN_MOE_EXPERT_H
#define NCNN_MOE_EXPERT_H

#include "kernels/activationbuffer.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ncnn {
namespace moe {

class DeviceTensor_vulkan;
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

NCNN_MOE_NODISCARD Result<void> forward_shared_expert(const CompiledModel& model,
                                                      const MoeBlockPlan& moe,
                                                      const ActivationBuffer& input,
                                                      ActivationBuffer& output,
                                                      ExpertWorkspace& workspace,
                                                      const std::shared_ptr<const DeviceTensor_vulkan>& device_input = {},
                                                      std::shared_ptr<const DeviceTensor_vulkan>* device_output = nullptr,
                                                      bool require_device_execution = false,
                                                      bool require_gpu_execution = false);

bool support_vulkan_expert(const ExpertPlan& expert,
                           const TensorData& gate_up,
                           const TensorData& down,
                           uint64_t optimization_flags,
                           const TensorData* up = nullptr);

ExpertVictimExecutionMetadata victim_metadata(const CompiledModel& model,
                                              const ExpertPlan& expert,
                                              size_t token_count);

// Transfer dispatched routes into reusable execution slots and record demand.
void prepare_experts(const MoeBlockPlan& moe,
                     LayerState& layer_state,
                     SessionStatistics* stats);

// Submit exact reads without waiting or acquiring compute-time leases.
NCNN_MOE_NODISCARD Result<void> request_experts(const CompiledModel& model,
                                                const MoeBlockPlan& moe,
                                                const LayerState& layer_state,
                                                ExpertScratch& scratch,
                                                uint32_t residency_group);

// Direct overlap callback: runs at most once, after a demand ticket begins and
// before its wait. Callers retain the normal graph-node fallback if it never
// runs. Host-placed Expert groups run it on the HostOverlapLane below so it
// overlaps the routed CPU wave; the other paths run it inline.
struct MoEOverlap
{
    void* context = nullptr;
    void (*run)(void*) = nullptr;
};

// Reusable background lane for host-layer overlap work. While the calling
// thread runs the routed CPU Expert wave, a caller-supplied callback (the
// layer's GPU Shared Expert, or any device work that only depends on the
// router/attention output) runs on the owning execution thread's persistent
// worker instead of blocking in front of the CPU wave. The worker is
// thread-local, created on first use and reused across layers and tokens, so no
// thread is created per token. wait() must be called before the layer
// publishes its Combine inputs: the callback writes caller-owned overlap state
// (the SharedOverlap result), and the layer publishes host Expert outputs right
// after. When the worker is busy or cannot be started the callback runs inline
// and the original serialized semantics are kept.
class HostOverlapLane
{
public:
    HostOverlapLane();
    ~HostOverlapLane();

    HostOverlapLane(const HostOverlapLane&) = delete;
    HostOverlapLane& operator=(const HostOverlapLane&) = delete;

    // Queue `overlap` on the worker. Returns true when running asynchronously,
    // false when there is no work or the callback ran inline.
    NCNN_MOE_NODISCARD bool start(MoEOverlap overlap);
    void wait();

private:
    class Executor;
    Executor* executor = nullptr;
    bool queued = false;
};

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
                                            MoEOverlap overlap = {});

// Consume a committed aggregate, or initialize a zeroed CPU accumulator.
bool init_moe_output(ExpertScratch& scratch,
                     size_t rows,
                     uint32_t columns,
                     ActivationBuffer& output);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_EXPERT_H
