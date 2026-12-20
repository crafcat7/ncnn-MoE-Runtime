#ifndef NCNN_MOE_ATTENTION_H
#define NCNN_MOE_ATTENTION_H

#include "activationbuffer.h"

#include "graph/layerplan.h"
#include "kernels/qnk.h"
#include "ncnn/moe/result.h"
#include "storage/weightstore.h"
#include "ncnn/moe/compat.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class CompiledOperatorTable;
struct LayerCache;

struct LatentAttentionRowContext
{
    uint64_t window_begin = 0;
    uint32_t window_count = 0;
    uint32_t compressed_count = 0;
    bool selected_compressed_indices = false;
    std::vector<uint32_t> compressed_indices;
    std::vector<float> logits;
    std::vector<float> rope_cosines;
    std::vector<float> rope_sines;
};

struct QsaScratch
{
    ActivationBuffer query_key;
    std::vector<size_t> offsets;
    std::vector<uint32_t> indices;
    std::vector<std::pair<float, uint32_t>> scores;
};

struct LatentScratch
{
    std::vector<std::pair<float, uint32_t>> scores;
    ActivationBuffer compressor_values;
    ActivationBuffer compressor_scores;
    ActivationBuffer index_compressor_values;
    ActivationBuffer index_compressor_scores;
    ActivationBuffer token_input;
    ActivationBuffer token_rank;
    ActivationBuffer index_query;
    ActivationBuffer index_projected_weights;
    std::vector<float> compressor_pooled;
    std::vector<float> compressor_exponentials;
    std::vector<LatentAttentionRowContext> row_contexts;
    std::vector<std::pair<const LayerCache*, uint32_t>> projected_compressed_counts;
    std::vector<uint64_t> positions;
    std::vector<LayerCache*> caches;
};

// Scratch storage is exclusive to one in-flight attention call.
struct AttentionScratch
{
    ActivationBuffer normalized;
    ActivationBuffer query;
    ActivationBuffer key;
    ActivationBuffer value;
    ActivationBuffer fused_qkv;
    ActivationBuffer attention;
    ActivationBuffer gate;
    ActivationBuffer projected;
    ActivationBuffer output;
    ActivationBuffer quantized_input;
    std::vector<float> key_cache;
    std::vector<float> value_cache;
    std::vector<float> logits;
    std::vector<float> flash_partial_max;
    std::vector<float> flash_partial_sum;
    std::vector<float> flash_partial_output;
    std::vector<float> workspace;
    // FP16 flash: KV window converted once per forward, FP16 QK/PV dots.
    std::vector<uint16_t> f16_key;
    std::vector<uint16_t> f16_val;
    std::vector<uint16_t> f16_work;
    std::vector<float> rope_cosine;
    std::vector<float> rope_sine;
    // Reused by every layer of a forward: cos/sin depend only on position.
    std::vector<float> rope_cosine_cache;
    std::vector<float> rope_sine_cache;
    uint64_t rope_cache_position = ~uint64_t(0);
    uint32_t rope_cache_rows = 0;
    uint32_t rope_cache_half_dim = 0;
    uint32_t rope_cache_active = 0;
    uint32_t rope_cache_context = 0;
    float rope_cache_theta = 0.0f;
    float rope_cache_factor = 0.0f;
    float rope_cache_ntk_alpha = 0.0f;
    float rope_cache_ntk_beta = 0.0f;
    QnkQ8Input q8;

    std::unique_ptr<QsaScratch> qsa;
    std::unique_ptr<LatentScratch> mla;

    // Drop references to layer caches before another session uses this scratch.
    void clear_latent_rows()
    {
        if (mla)
        {
            mla->projected_compressed_counts.clear();
            mla->caches.clear();
        }
    }
};

NCNN_MOE_NODISCARD Result<void> forward_attention(const WeightStore& weights,
                                                  const CompiledOperatorTable& operators,
                                                  const AttentionBlockPlan& plan,
                                                  ExecutionBackend backend,
                                                  uint64_t position_offset,
                                                  LayerCache& cache,
                                                  AttentionScratch& scratch,
                                                  const ActivationBuffer& hidden,
                                                  ActivationBuffer& output,
                                                  uint64_t optimization_flags,
                                                  Span<const int64_t> rope_positions = {});

NCNN_MOE_NODISCARD Result<void> append_attention_context(const WeightStore& weights,
                                                         const CompiledOperatorTable& operators,
                                                         const AttentionBlockPlan& plan,
                                                         ExecutionBackend backend,
                                                         uint64_t position_offset,
                                                         LayerCache& cache,
                                                         AttentionScratch& scratch,
                                                         const ActivationBuffer& hidden,
                                                         uint64_t optimization_flags);

// Resolves the rotary coefficient tables of a compiled attention plan. Plans
// must be initialized once before prefill or decode uses their rope fields.
void build_rope_plan(AttentionBlockPlan& plan);

// Multimodal RoPE coefficients for one token with separate temporal/height/
// width positions. plan.mrope_section must sum to the active half dimension.
void prepare_mrope_coefficients(uint32_t dimension,
                                int64_t temporal_position,
                                int64_t height_position,
                                int64_t width_position,
                                const AttentionBlockPlan& plan,
                                float* cosine,
                                float* sine) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_ATTENTION_H
