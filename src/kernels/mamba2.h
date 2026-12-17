#ifndef NCNN_MOE_MAMBA2_H
#define NCNN_MOE_MAMBA2_H

#include "graph/graph.h"
#include "graph/layerplan.h"
#include "kernels/activationbuffer.h"
#include "kernels/statecache.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"
#include "storage/weightstore.h"

#include <cstdint>

namespace ncnn {
namespace moe {

class CompiledOperatorTable;

struct Mamba2Scratch
{
    ActivationBuffer normalized;
    ActivationBuffer in_proj;
    ActivationBuffer y_norm;
    ActivationBuffer parameters;
    ActivationBuffer projected;
    ActivationBuffer output;
};

NCNN_MOE_NODISCARD Result<void> forward_mamba2(const WeightStore& weights,
                                               const CompiledOperatorTable& operators,
                                               const AttentionBlockPlan& plan,
                                               ExecutionBackend backend,
                                               LayerCache& cache,
                                               Mamba2Scratch& scratch,
                                               const ActivationBuffer& hidden,
                                               ActivationBuffer& output,
                                               uint64_t optimization_flags);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MAMBA2_H
