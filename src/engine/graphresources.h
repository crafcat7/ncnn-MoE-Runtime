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
    ModelGraphMemoryPlan plan;
    AtomicInt32 resident_submission_rows;
    std::vector<std::shared_ptr<void>> contexts;
};

NCNN_MOE_NODISCARD Result<void> prepare_graph(CompiledModel& model, uint32_t prefill_rows);

// Static capability/capacity rejection retains the existing GPU streaming
// plan. Once full banks are selected, allocation/upload failures are errors.
NCNN_MOE_NODISCARD Result<void> prepare_model_expert_banks(CompiledModel& model, uint32_t prefill_rows,
                                                           uint64_t expert_budget);

// Returns the admitted host output slot size.
NCNN_MOE_NODISCARD Result<uint64_t> ensure_graph(const CompiledModel& model,
                                                 uint64_t rows, uint64_t context_tokens, uint32_t sequence_count = 1);

// Steps down prefill chunk rows if the requested row count cannot fit in the
// remaining device memory budget. Returns the admitted chunk row count (>= 1).
NCNN_MOE_NODISCARD Result<size_t> admit_prefill_chunk(const CompiledModel& model,
                                                      size_t requested_rows,
                                                      uint64_t required_context);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GRAPHRESOURCES_H
