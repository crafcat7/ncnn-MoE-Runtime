#ifndef NCNN_MOE_GATEDDELTANET_H
#define NCNN_MOE_GATEDDELTANET_H

#include "kernels/activationbuffer.h"
#include "graph/layerplan.h"
#include "graph/graph.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"
#include "storage/weightstore.h"
#include "ncnn/moe/compat.h"

#include <vector>

namespace ncnn {
namespace moe {

class CompiledOperatorTable;
struct GatedDeltaBatchEntry_vulkan;
struct GatedDeltaScratch
{
    ActivationBuffer normalized;
    ActivationBuffer fused_input;
    ActivationBuffer qkv;
    ActivationBuffer z;
    ActivationBuffer beta;
    ActivationBuffer alpha;
    ActivationBuffer recurrent_output;
    ActivationBuffer projected;
    ActivationBuffer output;
    std::vector<float> recurrent_memory;
    std::vector<float> recurrent_delta;
};

struct LayerCache;

struct GatedDeltaBatchEntry
{
    const ActivationBuffer* hidden = nullptr;
    GatedDeltaScratch* scratch = nullptr;
    LayerCache* cache = nullptr;
    ActivationBuffer* output = nullptr;
};

NCNN_MOE_NODISCARD Result<void> forward_gated_delta(const WeightStore& weights,
                                                    const CompiledOperatorTable& operators,
                                                    const AttentionBlockPlan& plan,
                                                    ExecutionBackend backend,
                                                    LayerCache& cache,
                                                    GatedDeltaScratch& scratch,
                                                    const ActivationBuffer& hidden,
                                                    ActivationBuffer& output,
                                                    uint64_t optimization_flags);

bool forward_gated_delta_batch(const WeightStore& weights,
                               const CompiledOperatorTable& operators,
                               const AttentionBlockPlan& plan,
                               ExecutionBackend backend,
                               Span<GatedDeltaBatchEntry> entries,
                               std::vector<GatedDeltaBatchEntry_vulkan>& device_entries,
                               uint64_t optimization_flags);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GATEDDELTANET_H
