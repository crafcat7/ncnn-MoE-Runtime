#ifndef NCNN_MOE_MODELDESCRIPTOR_H
#define NCNN_MOE_MODELDESCRIPTOR_H

#include "ncnn/moe/multimodal.h"
#include "ncnn/moe/types.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#define NCNN_MOE_ATTN_BIAS_BIT         0
#define NCNN_MOE_ATTN_SINK_BIT         1
#define NCNN_MOE_ATTN_QK_NORM_BIT      2
#define NCNN_MOE_ATTN_OUTPUT_GATE_BIT  3
#define NCNN_MOE_ATTN_QSA_BIT          4
#define NCNN_MOE_ATTN_SIGMOID_GATE_BIT 5
#define NCNN_MOE_ATTN_LATENT_VALUE_BIT 6
#define NCNN_MOE_ATTN_DELTA_GATE_BIT   7
#define NCNN_MOE_ATTN_VALUE_NORM_BIT   8
#define NCNN_MOE_ATTN_POST_NORM_BIT    9
#define NCNN_MOE_ATTN_NO_ROPE_BIT      10
#define NCNN_MOE_ATTN_MROPE_BIT        11

#define NCNN_MOE_DESC_ROUTER_BIAS_BIT      0
#define NCNN_MOE_DESC_PROJECTION_BIAS_BIT  1
#define NCNN_MOE_DESC_SHARED_GATE_BIT      2
#define NCNN_MOE_DESC_FILE_BACKED_BIT      3
#define NCNN_MOE_DESC_PARALLEL_FFN_BIT     4
#define NCNN_MOE_DESC_ROUTER_NORM_BIT      5
#define NCNN_MOE_DESC_PER_EXPERT_SCALE_BIT 6

namespace ncnn {
namespace moe {

enum AttentionDescriptorFlag : uint32_t
{
    AttentionDescriptorBias = UINT32_C(1) << NCNN_MOE_ATTN_BIAS_BIT,
    AttentionDescriptorSinks = UINT32_C(1) << NCNN_MOE_ATTN_SINK_BIT,
    AttentionDescriptorQueryKeyNorm = UINT32_C(1) << NCNN_MOE_ATTN_QK_NORM_BIT,
    AttentionDescriptorOutputGate = UINT32_C(1) << NCNN_MOE_ATTN_OUTPUT_GATE_BIT,
    AttentionDescriptorQsa = UINT32_C(1) << NCNN_MOE_ATTN_QSA_BIT,
    AttentionDescriptorSigmoidGate = UINT32_C(1) << NCNN_MOE_ATTN_SIGMOID_GATE_BIT,
    // DeepSeek-V2/V3-style MLA: a separate value projection expands the
    // cached KV latent instead of reusing it as the value vector.
    AttentionDescriptorLatentValue = UINT32_C(1) << NCNN_MOE_ATTN_LATENT_VALUE_BIT,
    // Bounded per-channel DeltaNet decay: lower_bound * sigmoid(exp(A) * (f + dt_bias)).
    AttentionDescriptorDeltaGate = UINT32_C(1) << NCNN_MOE_ATTN_DELTA_GATE_BIT,
    // Weight-less value RMS normalization applied per KV head before RoPE.
    AttentionDescriptorValueNorm = UINT32_C(1) << NCNN_MOE_ATTN_VALUE_NORM_BIT,
    // RMS normalization of the attention output before the residual add.
    AttentionDescriptorPostNorm = UINT32_C(1) << NCNN_MOE_ATTN_POST_NORM_BIT,
    // Standard attention without rotary position embeddings (NoPE).
    AttentionDescriptorNoRope = UINT32_C(1) << NCNN_MOE_ATTN_NO_ROPE_BIT,
    // Multimodal RoPE: the active rotary dimension is split over T/H/W axes.
    AttentionDescriptorMrope = UINT32_C(1) << NCNN_MOE_ATTN_MROPE_BIT
};

enum class AttentionKind
{
    Standard = 0,
    GatedDeltaNet = 1,
    MultiHeadLatent = 2,
    None = 3,
    Mamba2 = 4
};

struct AttentionDescriptor
{
    AttentionKind kind = AttentionKind::None;
    uint32_t head_count = 0;
    uint32_t kv_head_count = 0;
    uint32_t head_dimension = 0;
    uint32_t sliding_window = 0;
    uint32_t initial_context_length = 0;
    uint32_t max_context_length = 0;
    uint32_t query_lora_rank = 0;
    uint32_t kv_lora_rank = 0;
    uint32_t qk_nope_head_dimension = 0;
    uint32_t qk_rope_head_dimension = 0;
    // Number of rotary dimensions with non-zero frequencies; zero rotates all.
    uint32_t rope_active = 0;
    uint32_t value_head_dimension = 0;
    uint32_t output_lora_rank = 0;
    uint32_t output_group_count = 0;
    uint32_t compression_ratio = 0;
    uint32_t index_head_count = 0;
    uint32_t index_head_dimension = 0;
    uint32_t index_top_k = 0;
    uint32_t index_token_budget = 0;
    uint32_t convolution_kernel_size = 0;

    float rope_theta = 10000.0f;
    float compressed_rope_theta = 10000.0f;
    float rope_scaling_factor = 1.0f;
    float rope_ntk_alpha = 1.0f;
    float rope_ntk_beta = 32.0f;
    float delta_lower_bound = 0.0f;
    // Bounds of the Mamba2 selective-scan timestep, exposed by configs as
    // time_step_limit.
    float dt_min = 0.0f;
    float dt_max = std::numeric_limits<float>::infinity();
    // Zero keeps the conventional 1/sqrt(head_dimension) attention scale.
    float attn_scale = 0.0f;
    // mRoPE frequency split over (temporal, height, width). The sections must
    // sum to the active rotary half dimension. Interleaved maps T/H/W to
    // consecutive indices [T,H,W,T,H,W,...]; otherwise the sections are chunked.
    uint32_t mrope_section[3] = {0, 0, 0};
    uint32_t mrope_interleaved = 0;
    DType projection_weight_dtype = DType::Float32;
    uint32_t flags = 0;
};

enum MoeDescriptorFlag : uint32_t
{
    MoeDescriptorRouterBias = UINT32_C(1) << NCNN_MOE_DESC_ROUTER_BIAS_BIT,
    MoeDescriptorProjectionBias = UINT32_C(1) << NCNN_MOE_DESC_PROJECTION_BIAS_BIT,
    MoeDescriptorSharedExpertGate = UINT32_C(1) << NCNN_MOE_DESC_SHARED_GATE_BIT,
    MoeDescriptorFileBackedExperts = UINT32_C(1) << NCNN_MOE_DESC_FILE_BACKED_BIT,
    // This MoE block runs beside a dense FFN branch in the same layer.
    MoeDescriptorParallelFfn = UINT32_C(1) << NCNN_MOE_DESC_PARALLEL_FFN_BIT,
    // Route through a scale-free RMSNorm before the router projection.
    MoeDescriptorRouterNorm = UINT32_C(1) << NCNN_MOE_DESC_ROUTER_NORM_BIT,
    // Multiply selected route weights by a per-Expert scale vector.
    MoeDescriptorPerExpertScale = UINT32_C(1) << NCNN_MOE_DESC_PER_EXPERT_SCALE_BIT
};

struct MoeDescriptor
{
    uint32_t expert_count = 0;
    uint32_t top_k = 0;
    uint32_t intermediate_size = 0;
    uint32_t shared_expert_count = 0;
    uint32_t shared_intermediate_size = 0;
    uint32_t router_group_count = 0;
    uint32_t router_top_k_groups = 0;

    RouterScoreFunction score_function = RouterScoreFunction::Softmax;
    RouterNormalization normalization = RouterNormalization::SelectedExperts;
    ExpertActivation activation = ExpertActivation::Silu;
    ExpertLayout layout = ExpertLayout::GateUpDown;
    ExpertLayout shared_expert_layout = ExpertLayout::GateUpDown;
    DType expert_weight_dtype = DType::Float32;
    DType shared_expert_weight_dtype = DType::Float32;

    float activation_limit = 0.0f;
    float routed_scaling_factor = 1.0f;
    // Sparse-mixer relative mask threshold.
    float jitter = 0.0f;
    uint32_t flags = 0;
};

struct DenseDescriptor
{
    uint32_t intermediate_size = 0;
    DType gate_weight_dtype = DType::Float32;
    DType up_weight_dtype = DType::Float32;
    DType down_weight_dtype = DType::Float32;
    ExpertActivation activation = ExpertActivation::Silu;
    ExpertLayout layout = ExpertLayout::GateUpDown;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return intermediate_size != 0;
    }
};

struct PleDescriptor
{
    uint32_t embedding_dimension = 0;
    uint32_t convolution_kernel_size = 0;
    uint32_t ngram_size = 0;
    uint32_t heads_per_ngram = 0;
    uint32_t embedding_shard_count = 0;
    uint64_t embedding_row_count = 0;
    uint32_t eos_token_id = 0;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return embedding_dimension != 0;
    }
};

struct LayerDescriptor
{
    AttentionDescriptor attention;
    MoeDescriptor moe;
    DenseDescriptor dense;
    PleDescriptor ple;

    NormType pre_attention_norm = NormType::None;
    NormType pre_ffn_norm = NormType::RmsNorm;
};

enum class SpeculativeModelKind
{
    None,
    DSpark,
    Mtp
};

enum class HyperConnectionKind
{
    None,
    Sinkhorn,
    GatedResidual
};

struct MoeModelDescriptor
{
    std::string model_type;

    uint32_t vocabulary_size = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t attention_head_count = 0;
    uint32_t kv_head_count = 0;
    uint32_t head_dimension = 0;

    uint32_t expert_count = 0;
    uint32_t experts_per_token = 0;

    DType activation_dtype = DType::Float32;
    DType kv_cache_dtype = DType::Float32;
    float norm_epsilon = 1e-5f;
    float norm_weight_offset = 0.0f;
    NormType final_norm = NormType::RmsNorm;
    HyperConnectionKind hyper_connection_kind = HyperConnectionKind::None;
    uint32_t hyper_connection_multiplier = 1;
    uint32_t hyper_connection_low_rank = 0;
    uint32_t hyper_connection_iterations = 0;
    float hyper_connection_epsilon = 1e-6f;
    uint32_t hash_routing_layer_count = 0;
    // Layers may use different head_dimension / kv_head_count values; the
    // per-layer AttentionDescriptor fields win over the model-level defaults.
    bool varied_attn = false;
    float embed_scale = 1.0f;
    float logit_softcap = 0.0f;
    // None requires zero speculative layers and no target layer IDs.
    SpeculativeModelKind speculative_kind = SpeculativeModelKind::None;
    uint32_t speculative_layer_count = 0;
    uint32_t speculative_block_size = 0;
    uint32_t speculative_noise_token_id = 0;
    uint32_t speculative_markov_rank = 0;

    std::vector<LayerDescriptor> layers;
    // DSpark target layers are unique main-layer indices in projection order.
    std::vector<uint32_t> speculative_target_layer_ids;
    // Model-level summary and internal multimodal configuration.
    MmInfo mm_info;
    std::shared_ptr<const MmCfg> mm_cfg;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELDESCRIPTOR_H
