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
    // Separate value projection expanding the cached KV latent.
    AttentionDescriptorLatentValue = UINT32_C(1) << NCNN_MOE_ATTN_LATENT_VALUE_BIT,
    // Bounded per-channel DeltaNet decay.
    AttentionDescriptorDeltaGate = UINT32_C(1) << NCNN_MOE_ATTN_DELTA_GATE_BIT,
    // Per-KV-head value RMS normalization before RoPE.
    AttentionDescriptorValueNorm = UINT32_C(1) << NCNN_MOE_ATTN_VALUE_NORM_BIT,
    // Post-attention RMS normalization before residual add.
    AttentionDescriptorPostNorm = UINT32_C(1) << NCNN_MOE_ATTN_POST_NORM_BIT,
    // Standard attention without RoPE.
    AttentionDescriptorNoRope = UINT32_C(1) << NCNN_MOE_ATTN_NO_ROPE_BIT,
    // Multimodal RoPE split over T/H/W axes.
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
    AttentionDescriptor()
        : kind(AttentionKind::None),
          head_count(0),
          kv_head_count(0),
          head_dimension(0),
          sliding_window(0),
          initial_context_length(0),
          max_context_length(0),
          query_lora_rank(0),
          kv_lora_rank(0),
          qk_nope_head_dimension(0),
          qk_rope_head_dimension(0),
          rope_active(0),
          value_head_dimension(0),
          output_lora_rank(0),
          output_group_count(0),
          compression_ratio(0),
          index_head_count(0),
          index_head_dimension(0),
          index_top_k(0),
          index_token_budget(0),
          convolution_kernel_size(0),
          rope_theta(10000.0f),
          compressed_rope_theta(10000.0f),
          rope_scaling_factor(1.0f),
          rope_ntk_alpha(1.0f),
          rope_ntk_beta(32.0f),
          delta_lower_bound(0.0f),
          dt_min(0.0f),
          dt_max(std::numeric_limits<float>::infinity()),
          attn_scale(0.0f),
          mrope_interleaved(0),
          projection_weight_dtype(DType::Float32),
          flags(0)
    {
        mrope_section[0] = 0;
        mrope_section[1] = 0;
        mrope_section[2] = 0;
    }

    AttentionKind kind;
    uint32_t head_count;
    uint32_t kv_head_count;
    uint32_t head_dimension;
    uint32_t sliding_window;
    uint32_t initial_context_length;
    uint32_t max_context_length;
    uint32_t query_lora_rank;
    uint32_t kv_lora_rank;
    uint32_t qk_nope_head_dimension;
    uint32_t qk_rope_head_dimension;
    // Active rotary dimensions; zero rotates all.
    uint32_t rope_active;
    uint32_t value_head_dimension;
    uint32_t output_lora_rank;
    uint32_t output_group_count;
    uint32_t compression_ratio;
    uint32_t index_head_count;
    uint32_t index_head_dimension;
    uint32_t index_top_k;
    uint32_t index_token_budget;
    uint32_t convolution_kernel_size;

    float rope_theta;
    float compressed_rope_theta;
    float rope_scaling_factor;
    float rope_ntk_alpha;
    float rope_ntk_beta;
    float delta_lower_bound;
    // Bounds of the Mamba2 selective-scan timestep.
    float dt_min;
    float dt_max;
    // Zero keeps 1/sqrt(head_dimension).
    float attn_scale;
    // mRoPE T/H/W frequency split; interleaved or chunked.
    uint32_t mrope_section[3];
    uint32_t mrope_interleaved;
    DType projection_weight_dtype;
    uint32_t flags;
};

enum MoeDescriptorFlag : uint32_t
{
    MoeDescriptorRouterBias = UINT32_C(1) << NCNN_MOE_DESC_ROUTER_BIAS_BIT,
    MoeDescriptorProjectionBias = UINT32_C(1) << NCNN_MOE_DESC_PROJECTION_BIAS_BIT,
    MoeDescriptorSharedExpertGate = UINT32_C(1) << NCNN_MOE_DESC_SHARED_GATE_BIT,
    MoeDescriptorFileBackedExperts = UINT32_C(1) << NCNN_MOE_DESC_FILE_BACKED_BIT,
    // MoE block running beside a dense FFN branch.
    MoeDescriptorParallelFfn = UINT32_C(1) << NCNN_MOE_DESC_PARALLEL_FFN_BIT,
    // Scale-free RMSNorm before the router projection.
    MoeDescriptorRouterNorm = UINT32_C(1) << NCNN_MOE_DESC_ROUTER_NORM_BIT,
    // Per-expert route weight multiplier vector.
    MoeDescriptorPerExpertScale = UINT32_C(1) << NCNN_MOE_DESC_PER_EXPERT_SCALE_BIT
};

struct MoeDescriptor
{
    MoeDescriptor()
        : expert_count(0),
          top_k(0),
          intermediate_size(0),
          shared_expert_count(0),
          shared_intermediate_size(0),
          router_group_count(0),
          router_top_k_groups(0),
          score_function(RouterScoreFunction::Softmax),
          normalization(RouterNormalization::SelectedExperts),
          activation(ExpertActivation::Silu),
          layout(ExpertLayout::GateUpDown),
          shared_expert_layout(ExpertLayout::GateUpDown),
          expert_weight_dtype(DType::Float32),
          shared_expert_weight_dtype(DType::Float32),
          activation_limit(0.0f),
          routed_scaling_factor(1.0f),
          jitter(0.0f),
          flags(0)
    {
    }

    uint32_t expert_count;
    uint32_t top_k;
    uint32_t intermediate_size;
    uint32_t shared_expert_count;
    uint32_t shared_intermediate_size;
    uint32_t router_group_count;
    uint32_t router_top_k_groups;

    RouterScoreFunction score_function;
    RouterNormalization normalization;
    ExpertActivation activation;
    ExpertLayout layout;
    ExpertLayout shared_expert_layout;
    DType expert_weight_dtype;
    DType shared_expert_weight_dtype;

    float activation_limit;
    float routed_scaling_factor;
    // Sparse-mixer relative mask threshold.
    float jitter;
    uint32_t flags;
};

struct DenseDescriptor
{
    DenseDescriptor()
        : intermediate_size(0),
          gate_weight_dtype(DType::Float32),
          up_weight_dtype(DType::Float32),
          down_weight_dtype(DType::Float32),
          activation(ExpertActivation::Silu),
          layout(ExpertLayout::GateUpDown)
    {
    }

    uint32_t intermediate_size;
    DType gate_weight_dtype;
    DType up_weight_dtype;
    DType down_weight_dtype;
    ExpertActivation activation;
    ExpertLayout layout;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return intermediate_size != 0;
    }
};

struct PleDescriptor
{
    PleDescriptor()
        : embedding_dimension(0),
          convolution_kernel_size(0),
          ngram_size(0),
          heads_per_ngram(0),
          embedding_shard_count(0),
          embedding_row_count(0),
          eos_token_id(0)
    {
    }

    uint32_t embedding_dimension;
    uint32_t convolution_kernel_size;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t embedding_shard_count;
    uint64_t embedding_row_count;
    uint32_t eos_token_id;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return embedding_dimension != 0;
    }
};

struct LayerDescriptor
{
    LayerDescriptor()
        : pre_attention_norm(NormType::None),
          pre_ffn_norm(NormType::RmsNorm)
    {
    }

    AttentionDescriptor attention;
    MoeDescriptor moe;
    DenseDescriptor dense;
    PleDescriptor ple;

    NormType pre_attention_norm;
    NormType pre_ffn_norm;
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
    MoeModelDescriptor()
        : vocabulary_size(0),
          hidden_size(0),
          intermediate_size(0),
          attention_head_count(0),
          kv_head_count(0),
          head_dimension(0),
          expert_count(0),
          experts_per_token(0),
          activation_dtype(DType::Float32),
          kv_cache_dtype(DType::Float32),
          norm_epsilon(1e-5f),
          norm_weight_offset(0.0f),
          final_norm(NormType::RmsNorm),
          hyper_connection_kind(HyperConnectionKind::None),
          hyper_connection_multiplier(1),
          hyper_connection_low_rank(0),
          hyper_connection_iterations(0),
          hyper_connection_epsilon(1e-6f),
          hash_routing_layer_count(0),
          varied_attn(false),
          embed_scale(1.0f),
          logit_softcap(0.0f),
          speculative_kind(SpeculativeModelKind::None),
          speculative_layer_count(0),
          speculative_block_size(0),
          speculative_noise_token_id(0),
          speculative_markov_rank(0)
    {
    }

    std::string model_type;

    uint32_t vocabulary_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t attention_head_count;
    uint32_t kv_head_count;
    uint32_t head_dimension;

    uint32_t expert_count;
    uint32_t experts_per_token;

    DType activation_dtype;
    DType kv_cache_dtype;
    float norm_epsilon;
    float norm_weight_offset;
    NormType final_norm;
    HyperConnectionKind hyper_connection_kind;
    uint32_t hyper_connection_multiplier;
    uint32_t hyper_connection_low_rank;
    uint32_t hyper_connection_iterations;
    float hyper_connection_epsilon;
    uint32_t hash_routing_layer_count;
    // True when per-layer attention geometry overrides model-level defaults.
    bool varied_attn;
    float embed_scale;
    float logit_softcap;
    SpeculativeModelKind speculative_kind;
    uint32_t speculative_layer_count;
    uint32_t speculative_block_size;
    uint32_t speculative_noise_token_id;
    uint32_t speculative_markov_rank;

    std::vector<LayerDescriptor> layers;
    std::vector<uint32_t> speculative_target_layer_ids;
    MmInfo mm_info;
    std::shared_ptr<const MmCfg> mm_cfg;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELDESCRIPTOR_H
