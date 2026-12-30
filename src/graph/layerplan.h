#ifndef NCNN_MOE_LAYERPLAN_H
#define NCNN_MOE_LAYERPLAN_H

#include "executionbackend.h"
#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/types.h"
#include "storage/weightstore.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#define NCNN_MOE_ATTN_PLAN_SINK_BIT       0
#define NCNN_MOE_ATTN_PLAN_QK_NORM_BIT    1
#define NCNN_MOE_ATTN_PLAN_GATE_BIT       2
#define NCNN_MOE_ATTN_PLAN_QSA_BIT        3
#define NCNN_MOE_ATTN_PLAN_EXTERNAL_BIT   4
#define NCNN_MOE_ATTN_PLAN_SIGMOID_BIT    5
#define NCNN_MOE_ATTN_PLAN_LATENT_BIT     6
#define NCNN_MOE_ATTN_PLAN_DELTA_BIT      7
#define NCNN_MOE_ATTN_PLAN_VALUE_NORM_BIT 8
#define NCNN_MOE_ATTN_PLAN_POST_NORM_BIT  9
#define NCNN_MOE_ATTN_PLAN_NO_ROPE_BIT    10
#define NCNN_MOE_ATTN_PLAN_MROPE_BIT      11

namespace ncnn {
namespace moe {

typedef uint32_t CompiledOperatorHandle;
static const CompiledOperatorHandle invalid_compiled_operator_handle = 0xffffffffu;

// Model-local handle. Cache entries own a copy of the bytes. Requests borrow
// them from the immutable plan, including after a layer is copied.
struct ExpertKey
{
    TensorHandle id = invalid_tensor_handle;

    bool empty() const noexcept
    { return id == invalid_tensor_handle; }
    size_t size() const noexcept
    { return empty() ? 0 : sizeof(id); }
    const char* data() const noexcept
    { return reinterpret_cast<const char*>(&id); }
    operator StringView() const noexcept
    { return StringView(data(), size()); }
};

struct ExpertPlan
{
    ExpertPairSize cache_size;
    ExpertKey cache_key;
    TensorHandle gate_weight = invalid_tensor_handle;
    TensorHandle up_weight = invalid_tensor_handle;
    TensorHandle gate_up_weight = invalid_tensor_handle;
    TensorHandle down_weight = invalid_tensor_handle;
    TensorHandle gate_bias = invalid_tensor_handle;
    TensorHandle up_bias = invalid_tensor_handle;
    TensorHandle gate_up_bias = invalid_tensor_handle;
    TensorHandle down_bias = invalid_tensor_handle;
    CompiledOperatorHandle vulkan_operator = invalid_compiled_operator_handle;
    ExpertActivation activation = ExpertActivation::Silu;
    ExpertLayout layout = ExpertLayout::GateUpDown;
    float activation_limit = 0.0f;
    uint64_t weight_size = 0;
    uint32_t residency_group = 0;
    bool use_gpu_cache = false;
};

// First projection of an FFN. UpDown keeps its only projection in up_weight,
// GateUpDown keeps the gate in gate_weight, and packed layouts keep gate_up.
NCNN_MOE_NODISCARD inline TensorHandle ffn_gate_weight(const ExpertPlan& ffn) noexcept
{
    if (ffn.gate_up_weight != invalid_tensor_handle)
        return ffn.gate_up_weight;
    return ffn.gate_weight != invalid_tensor_handle ? ffn.gate_weight : ffn.up_weight;
}

NCNN_MOE_NODISCARD inline TensorHandle ffn_gate_bias(const ExpertPlan& ffn) noexcept
{
    if (ffn.gate_up_weight != invalid_tensor_handle)
        return ffn.gate_up_bias;
    return ffn.gate_weight != invalid_tensor_handle ? ffn.gate_bias : ffn.up_bias;
}

// Separate ungated projection of a gated FFN; null for fused and UpDown layouts.
NCNN_MOE_NODISCARD inline TensorHandle ffn_up_weight(const ExpertPlan& ffn) noexcept
{
    return ffn.gate_up_weight == invalid_tensor_handle && ffn.gate_weight != invalid_tensor_handle
               ? ffn.up_weight
               : invalid_tensor_handle;
}

// Weight pair the Expert cache can page: only fused and UpDown experts keep both
// projections behind one cacheable primary handle.
NCNN_MOE_NODISCARD inline TensorHandle ffn_cache_primary_weight(const ExpertPlan& ffn) noexcept
{
    if (ffn.gate_up_weight != invalid_tensor_handle)
        return ffn.gate_up_weight;
    return ffn.gate_weight == invalid_tensor_handle ? ffn.up_weight : invalid_tensor_handle;
}

enum AttentionBlockFlag : uint32_t
{
    AttentionBlockSink = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_SINK_BIT,
    AttentionBlockQueryKeyNorm = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_QK_NORM_BIT,
    AttentionBlockOutputGate = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_GATE_BIT,
    AttentionBlockQsa = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_QSA_BIT,
    AttentionBlockExternalResidual = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_EXTERNAL_BIT,
    AttentionBlockSigmoidGate = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_SIGMOID_BIT,
    AttentionBlockLatentValue = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_LATENT_BIT,
    AttentionBlockDeltaGate = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_DELTA_BIT,
    AttentionBlockValueNorm = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_VALUE_NORM_BIT,
    AttentionBlockPostNorm = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_POST_NORM_BIT,
    AttentionBlockNoRope = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_NO_ROPE_BIT,
    AttentionBlockMrope = UINT32_C(1) << NCNN_MOE_ATTN_PLAN_MROPE_BIT
};

// Only ratio 4 uses overlapping windows and an indexer.
inline bool valid_latent_ratio(uint32_t ratio) noexcept
{
    return ratio == 0 || ratio == 4 || ratio == 96 || ratio == 128;
}

struct AttentionBlockPlan
{
    // Compiled operators.
    CompiledOperatorHandle vulkan_attention_operator = invalid_compiled_operator_handle;
    CompiledOperatorHandle fused_qkv_operator = invalid_compiled_operator_handle;
    CompiledOperatorHandle fused_qkv_gate_bfloat16_operator = invalid_compiled_operator_handle;
    CompiledOperatorHandle fused_delta_input_operator = invalid_compiled_operator_handle;
    CompiledOperatorHandle gated_delta_vulkan_operator = invalid_compiled_operator_handle;
    CompiledOperatorHandle mamba_vulkan_operator = invalid_compiled_operator_handle;

    // Projection and normalization weights.
    TensorHandle pre_attention_norm_weight = invalid_tensor_handle;
    TensorHandle pre_attention_norm_bias = invalid_tensor_handle;
    TensorHandle query_weight = invalid_tensor_handle;
    TensorHandle query_bias = invalid_tensor_handle;
    TensorHandle query_norm_weight = invalid_tensor_handle;
    TensorHandle key_weight = invalid_tensor_handle;
    TensorHandle key_bias = invalid_tensor_handle;
    TensorHandle key_norm_weight = invalid_tensor_handle;
    TensorHandle value_weight = invalid_tensor_handle;
    TensorHandle value_bias = invalid_tensor_handle;
    TensorHandle v_norm = invalid_tensor_handle;
    TensorHandle output_weight = invalid_tensor_handle;
    TensorHandle output_bias = invalid_tensor_handle;
    TensorHandle output_gate_weight = invalid_tensor_handle;
    TensorHandle attn_post_norm = invalid_tensor_handle;
    TensorHandle sinks = invalid_tensor_handle;

    // Gated DeltaNet weights.
    TensorHandle delta_qkv_weight = invalid_tensor_handle;
    TensorHandle delta_z_weight = invalid_tensor_handle;
    TensorHandle delta_beta_weight = invalid_tensor_handle;
    TensorHandle delta_alpha_weight = invalid_tensor_handle;
    TensorHandle delta_convolution_weight = invalid_tensor_handle;
    TensorHandle delta_time_bias = invalid_tensor_handle;
    TensorHandle delta_decay_log = invalid_tensor_handle;
    TensorHandle delta_norm_weight = invalid_tensor_handle;
    TensorHandle mamba_in_proj_weight = invalid_tensor_handle;
    TensorHandle mamba_conv_weight = invalid_tensor_handle;
    TensorHandle mamba_conv_bias = invalid_tensor_handle;
    TensorHandle mamba_a_log = invalid_tensor_handle;
    TensorHandle mamba_d = invalid_tensor_handle;
    TensorHandle mamba_dt_bias = invalid_tensor_handle;
    TensorHandle mamba_norm_weight = invalid_tensor_handle;
    uint32_t delta_gate_channels = 1;
    float delta_lower_bound = 0.0f;
    float mamba_dt_min = 0.0f;
    float mamba_dt_max = std::numeric_limits<float>::infinity();

    // Latent attention and compressed index weights.
    TensorHandle query_a_weight = invalid_tensor_handle;
    TensorHandle query_b_weight = invalid_tensor_handle;
    TensorHandle query_b_absorbed_weight = invalid_tensor_handle;
    TensorHandle key_value_weight = invalid_tensor_handle;
    TensorHandle key_value_norm_weight = invalid_tensor_handle;
    TensorHandle key_value_b_weight = invalid_tensor_handle;
    TensorHandle output_a_weight = invalid_tensor_handle;
    TensorHandle output_b_weight = invalid_tensor_handle;
    TensorHandle compressor_position = invalid_tensor_handle;
    TensorHandle compressor_norm_weight = invalid_tensor_handle;
    TensorHandle compressor_key_value_weight = invalid_tensor_handle;
    TensorHandle compressor_gate_weight = invalid_tensor_handle;
    TensorHandle indexer_compressor_position = invalid_tensor_handle;
    TensorHandle indexer_compressor_norm_weight = invalid_tensor_handle;
    TensorHandle indexer_compressor_key_value_weight = invalid_tensor_handle;
    TensorHandle indexer_compressor_gate_weight = invalid_tensor_handle;
    TensorHandle indexer_query_weight = invalid_tensor_handle;
    TensorHandle indexer_weights_weight = invalid_tensor_handle;

    // QSA weights.
    TensorHandle qsa_query_key_weight = invalid_tensor_handle;
    TensorHandle qsa_query_norm_weight = invalid_tensor_handle;
    TensorHandle qsa_key_norm_weight = invalid_tensor_handle;

    // Model parameters.
    uint32_t head_count = 0;
    uint32_t kv_head_count = 0;
    uint32_t head_dimension = 0;
    uint32_t value_head_dimension = 0;
    uint32_t sliding_window = 0;
    uint32_t initial_context_length = 0;
    uint32_t query_lora_rank = 0;
    uint32_t qk_head_dimension = 0;
    uint32_t kv_lora_rank = 0;
    uint32_t qk_nope_head_dimension = 0;
    uint32_t rope_head_dimension = 0;
    uint32_t rope_active = 0;
    uint32_t output_lora_rank = 0;
    uint32_t output_group_count = 0;
    uint32_t compression_ratio = 0;
    uint32_t index_head_count = 0;
    uint32_t index_head_dimension = 0;
    uint32_t index_top_k = 0;
    uint32_t convolution_kernel_size = 0;
    float rope_theta = 10000.0f;
    float compressed_rope_theta = 10000.0f;
    float rope_scaling_factor = 1.0f;
    float rope_ntk_alpha = 1.0f;
    float rope_ntk_beta = 32.0f;
    // Zero keeps the conventional 1/sqrt(head_dimension) attention scale.
    float attn_scale = 0.0f;
    // mRoPE sections over (temporal, height, width); sum to the active half
    // dimension. Interleaved repeats T,H,W across consecutive indices.
    uint32_t mrope_section[3] = {0, 0, 0};
    uint32_t mrope_interleaved = 0;
    // Rotary coefficients for the active half dimension, resolved once at
    // compile time. mrope_axis maps each active pair to T/H/W (0/1/2).
    std::vector<float> rope_inv_freq;
    std::vector<float> rope_conc;
    std::vector<uint8_t> mrope_axis;
    float norm_weight_offset = 0.0f;
    float norm_epsilon = 1e-5f;
    DType kv_cache_dtype = DType::Float32;
    AttentionKind kind = AttentionKind::None;
    uint32_t flags = 0;
};

struct Mamba2PlanSize
{
    uint32_t inner = 0;
    uint32_t conv = 0;
    uint32_t in_proj_rows = 0;
};

// Mamba2 projection geometry shared by the compiler, the memory planner, and
// the CPU and Vulkan kernels.
NCNN_MOE_NODISCARD inline Mamba2PlanSize mamba2_plan_size(uint32_t head_count,
                                                          uint32_t kv_head_count,
                                                          uint32_t head_dimension,
                                                          uint32_t value_head_dimension) noexcept
{
    Mamba2PlanSize size;
    size.inner = head_count * value_head_dimension;
    size.conv = size.inner + 2 * kv_head_count * head_dimension;
    size.in_proj_rows = size.inner + size.conv + head_count;
    return size;
}

NCNN_MOE_NODISCARD inline Mamba2PlanSize mamba2_plan_size(const AttentionBlockPlan& mamba) noexcept
{
    return mamba2_plan_size(mamba.head_count,
                            mamba.kv_head_count,
                            mamba.head_dimension,
                            mamba.value_head_dimension);
}

struct HyperConnectionPlan
{
    TensorHandle attention_function = invalid_tensor_handle;
    TensorHandle attention_base = invalid_tensor_handle;
    TensorHandle attention_scale = invalid_tensor_handle;
    TensorHandle ffn_function = invalid_tensor_handle;
    TensorHandle ffn_base = invalid_tensor_handle;
    TensorHandle ffn_scale = invalid_tensor_handle;
};

struct GatedResidualPlan
{
    TensorHandle norm_weight = invalid_tensor_handle;
    TensorHandle mix_down_weight = invalid_tensor_handle;
    TensorHandle mix_up_weight = invalid_tensor_handle;
    TensorHandle inject_weight = invalid_tensor_handle;
};

struct PleBlockPlan
{
    TensorHandle key_weight = invalid_tensor_handle;
    TensorHandle value_weight = invalid_tensor_handle;
    TensorHandle key_norm_weight = invalid_tensor_handle;
    TensorHandle query_norm_weight = invalid_tensor_handle;
    TensorHandle convolution_norm_weight = invalid_tensor_handle;
    TensorHandle convolution_weight = invalid_tensor_handle;
    TensorHandle hash_multipliers = invalid_tensor_handle;
    TensorHandle head_vocabulary_sizes = invalid_tensor_handle;
    TensorHandle head_offsets = invalid_tensor_handle;
    std::vector<TensorHandle> embedding_shards;
    // Cumulative shard row counts; computed once by the compiler for row lookup.
    std::vector<uint64_t> shard_ends;
    uint32_t embedding_dimension = 0;
    uint32_t convolution_kernel_size = 0;
    uint32_t ngram_size = 0;
    uint32_t heads_per_ngram = 0;
    uint32_t eos_token_id = 0;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return embedding_dimension != 0;
    }
};

struct MoeBlockPlan
{
    TensorHandle pre_ffn_norm_weight = invalid_tensor_handle;
    TensorHandle pre_ffn_norm_bias = invalid_tensor_handle;
    TensorHandle router_weight = invalid_tensor_handle;
    TensorHandle router_bias = invalid_tensor_handle;
    TensorHandle router_selection_bias = invalid_tensor_handle;
    TensorHandle router_selection_bias_vl = invalid_tensor_handle;
    TensorHandle router_norm = invalid_tensor_handle;
    TensorHandle expert_scale = invalid_tensor_handle;
    TensorHandle token_experts = invalid_tensor_handle;
    TensorHandle shared_expert_gate_weight = invalid_tensor_handle;
    CompiledOperatorHandle fused_shared_input_bfloat16_operator = invalid_compiled_operator_handle;
    std::vector<ExpertPlan> experts;
    ExpertPlan shared_expert;

    uint32_t top_k = 0;
    uint32_t router_group_count = 0;
    uint32_t router_top_k_groups = 0;
    RouterScoreFunction score_function = RouterScoreFunction::Softmax;
    RouterNormalization normalization = RouterNormalization::SelectedExperts;
    float routed_scaling_factor = 1.0f;
    float jitter = 0.0f;
    bool has_shared_expert = false;
    // Dense FFN branch running beside the routed MoE block.
    bool parallel_ffn = false;
    TensorHandle dense_post_norm = invalid_tensor_handle;
    TensorHandle route_post_norm = invalid_tensor_handle;
    TensorHandle post_norm = invalid_tensor_handle;
    TensorHandle output_scale = invalid_tensor_handle;
};

struct CompiledLayerPlan
{
    uint32_t layer_id = 0;
    // Column group in the DSpark input projection, in checkpoint order.
    uint32_t capture_index = UINT32_MAX;
    uint32_t vulkan_device_index = automatic_vulkan_device_index;
    ExecutionBackend attention_backend = ExecutionBackend::Cpu;
    ExecutionBackend dense_backend = ExecutionBackend::Cpu;
    ExecutionBackend expert_backend = ExecutionBackend::Cpu;
    ExecutionBackend shared_backend = ExecutionBackend::Cpu;
    // Record the next attention and router or the output head in this submission.
    bool continue_gpu = false;
    AttentionBlockPlan attention;
    HyperConnectionPlan hyper_connection;
    GatedResidualPlan attention_gated_residual;
    GatedResidualPlan ffn_gated_residual;
    PleBlockPlan ple;
    MoeBlockPlan moe;
    TensorHandle dense_pre_ffn_norm_weight = invalid_tensor_handle;
    TensorHandle dense_pre_ffn_norm_bias = invalid_tensor_handle;
    ExpertPlan dense_ffn;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LAYERPLAN_H
