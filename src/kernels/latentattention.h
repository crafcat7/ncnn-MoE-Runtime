#ifndef NCNN_MOE_LATENTATTENTION_H
#define NCNN_MOE_LATENTATTENTION_H

#include "activationbuffer.h"

#include "graph/layerplan.h"
#include "graph/graph.h"
#include "ncnn/moe/result.h"
#include "storage/weightstore.h"
#include "ncnn/moe/compat.h"

#include <cstdint>

namespace ncnn {
namespace moe {

class CompiledOperatorTable;
struct LayerCache;
struct AttentionScratch;

void record_latent_cache_transaction_row(LayerCache& cache,
                                         const AttentionBlockPlan& plan,
                                         uint64_t position);

void begin_latent_cache_transaction(Span<LayerCache> caches);

NCNN_MOE_NODISCARD Result<void> finish_latent_cache_transaction(Span<LayerCache> caches,
                                                                size_t committed_rows);

// Outputs are caller-owned. They may be scratch.output, but must not alias
// the input or another scratch slot. Scratch is exclusive to one forward call.
NCNN_MOE_NODISCARD Result<void> forward_latent_attention(const WeightStore& weights,
                                                         const CompiledOperatorTable& operators,
                                                         const AttentionBlockPlan& plan,
                                                         ExecutionBackend backend,
                                                         uint64_t position_offset,
                                                         LayerCache& cache,
                                                         AttentionScratch& scratch,
                                                         const ActivationBuffer& input,
                                                         ActivationBuffer& output,
                                                         uint64_t optimization_flags);

NCNN_MOE_NODISCARD Result<void> forward_latent_batch(const WeightStore& weights,
                                                     const CompiledOperatorTable& operators,
                                                     const AttentionBlockPlan& plan,
                                                     ExecutionBackend backend,
                                                     Span<const uint64_t> positions,
                                                     Span<LayerCache* const> caches,
                                                     AttentionScratch& scratch,
                                                     const ActivationBuffer& input,
                                                     ActivationBuffer& output,
                                                     uint64_t optimization_flags);

// The input must not alias scratch.key, which owns the reusable projected keys.
NCNN_MOE_NODISCARD Result<void> append_dspark_attention_context(const WeightStore& weights,
                                                                const CompiledOperatorTable& operators,
                                                                const AttentionBlockPlan& plan,
                                                                ExecutionBackend backend,
                                                                uint64_t position_offset,
                                                                LayerCache& cache,
                                                                AttentionScratch& scratch,
                                                                const ActivationBuffer& input,
                                                                uint64_t optimization_flags);

NCNN_MOE_NODISCARD Result<void> forward_dspark_attention(const WeightStore& weights,
                                                         const CompiledOperatorTable& operators,
                                                         const AttentionBlockPlan& plan,
                                                         ExecutionBackend backend,
                                                         uint64_t position_offset,
                                                         const LayerCache& cache,
                                                         AttentionScratch& scratch,
                                                         const ActivationBuffer& input,
                                                         ActivationBuffer& output,
                                                         uint64_t optimization_flags);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LATENTATTENTION_H
