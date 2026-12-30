#ifndef NCNN_MOE_GRAPHRESOURCES_H
#define NCNN_MOE_GRAPHRESOURCES_H

#include "graph/memoryplan.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/result.h"

#include <cstdint>
#include <memory>

namespace ncnn {
namespace moe {

struct CompiledModel;
class VulkanContext;

#if NCNN_MOE_WITH_VULKAN
// Kept separately so pending writes never retain a model, session or GPU.
struct SnapshotBudget
{
    Mutex mutex;
    uint64_t live_bytes = 0;
    uint64_t peak_bytes = 0;
};
#endif

// Shape growth retains the selected backends and existing device allocations.
// The shared state belongs to the model, including all of its Sessions.
class GraphResources
{
public:
    GraphResources()
    {
        resident_submission_rows.init(0);
    }

    Mutex mutex;
    ConditionVariable ready;
    bool growing = false;
    uint64_t generation = 0;
    uint64_t rejections = 0;
    std::string last_rejection;
#if NCNN_MOE_WITH_VULKAN
    std::shared_ptr<SnapshotBudget> snapshot_budget = std::make_shared<SnapshotBudget>();
    // The runtime holds weak references. Keep the selected devices alive.
    std::vector<std::shared_ptr<VulkanContext>> contexts;
#endif
    ModelGraphMemoryPlan plan;
    GraphMemoryScratch scratch;
    AtomicInt32 resident_submission_rows;

    NCNN_MOE_NODISCARD Result<void> reserve(const CompiledModel& model, const ModelGraphMemoryPlan& next,
                                            bool& allocation_started, std::vector<GpuResourcePlan>* initial = nullptr);
};

NCNN_MOE_NODISCARD Result<void> prepare_graph(CompiledModel& model, uint32_t prefill_rows);

// Static capability/capacity rejection retains the existing GPU streaming
// plan. Once full banks are selected, allocation/upload failures are errors.
NCNN_MOE_NODISCARD Result<void> prepare_expert_banks(CompiledModel& model, uint32_t prefill_rows,
                                                     uint64_t expert_budget);

// Reserves the requested shape and returns the host output slot size in bytes.
NCNN_MOE_NODISCARD Result<uint64_t> reserve_graph(const CompiledModel& model, uint64_t rows,
                                                  uint64_t context_tokens, uint32_t sequence_count = 1,
                                                  PrefillMode prefill = PrefillMode::LastLogits);

// Return the accepted chunk size and its host output capacity together.
NCNN_MOE_NODISCARD Result<size_t> reserve_prefill(const CompiledModel& model, size_t rows,
                                                  uint64_t context_tokens, PrefillMode prefill = PrefillMode::LastLogits,
                                                  uint64_t* host_slot = nullptr);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GRAPHRESOURCES_H
