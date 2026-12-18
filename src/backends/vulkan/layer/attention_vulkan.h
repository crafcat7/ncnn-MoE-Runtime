#ifndef NCNN_MOE_ATTENTION_VULKAN_H
#define NCNN_MOE_ATTENTION_VULKAN_H

#include "kernels/activationbuffer.h"
#include "backends/vulkan/linear/dense_projection.h"
#include "graph/compiledoperator.h"

#include "ncnn/moe/types.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/compat.h"

#if NCNN_MOE_WITH_VULKAN
#include <mat.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#define NCNN_MOE_VULKAN_ATTN_SINK_BIT        0
#define NCNN_MOE_VULKAN_ATTN_QK_NORM_BIT     1
#define NCNN_MOE_VULKAN_ATTN_OUTPUT_GATE_BIT 2
#define NCNN_MOE_VULKAN_ATTN_VALUE_NORM_BIT  3
#define NCNN_MOE_VULKAN_ATTN_POST_NORM_BIT   4
#define NCNN_MOE_VULKAN_ATTN_NO_ROPE_BIT     5

namespace ncnn {
#if NCNN_MOE_WITH_VULKAN
class VkCompute;
class Option;
#endif
namespace moe {

struct VkWorkspace;

struct LayerCache;
class Linear;
class Bfloat16Linear_vulkan;
class QnkLinear_vulkan;
class Float8Linear_vulkan;
class VulkanContext;

// KV ranges a one-row split decode actually scans. The split kernel rounds each
// range up to 16 keys, so a wide hint can leave trailing ranges empty; those
// never write their partial row, and merging uninitialized partials would
// corrupt the result. `splits` counts non-empty ranges only.
struct AttnSplitRange
{
    uint64_t splits = 0;
    uint64_t tokens = 0;
};

NCNN_MOE_NODISCARD AttnSplitRange split_range(uint64_t destination_count, bool available) noexcept;

class AttentionWork_vulkan
{
public:
    AttentionWork_vulkan();
    ~AttentionWork_vulkan();
    NCNN_MOE_NODISCARD bool commit() noexcept;
    void mark_submit_failed() noexcept;
    // The owner has drained/reset every referencing command and handled cache
    // publication or failure. Release all operands now, retain empty CPU slots.
    // As with recording, the caller holds the Context command mutex.
    void retire() noexcept;
#if NCNN_MOE_WITH_VULKAN
    // After the attention fence, keep the cache ticket for commit or abort.
    void release_scratch() noexcept;
#endif

private:
    AttentionWork_vulkan(const AttentionWork_vulkan&);
    AttentionWork_vulkan& operator=(const AttentionWork_vulkan&);
    friend class Attention_vulkan;
    class Implementation;
    std::unique_ptr<Implementation> d;
};

#if NCNN_MOE_WITH_VULKAN
class AttentionCache_vulkan
{
public:
    // Double-written rows keep wrapped cache views contiguous.
    ncnn::VkMat key;
    ncnn::VkMat value;
};
#else
class AttentionCache_vulkan;
#endif

enum AttentionFlag : uint32_t
{
    AttentionSink = UINT32_C(1) << NCNN_MOE_VULKAN_ATTN_SINK_BIT,
    AttentionQueryKeyNorm = UINT32_C(1) << NCNN_MOE_VULKAN_ATTN_QK_NORM_BIT,
    AttentionOutputGate = UINT32_C(1) << NCNN_MOE_VULKAN_ATTN_OUTPUT_GATE_BIT,
    // Weight-less per-KV-head RMS normalization of the value projection output.
    AttentionValueNorm = UINT32_C(1) << NCNN_MOE_VULKAN_ATTN_VALUE_NORM_BIT,
    // Learned RMS normalization of the attention output before the residual add.
    AttentionPostNorm = UINT32_C(1) << NCNN_MOE_VULKAN_ATTN_POST_NORM_BIT,
    AttentionNoRope = UINT32_C(1) << NCNN_MOE_VULKAN_ATTN_NO_ROPE_BIT
};

struct AttentionConfig_vulkan
{
    uint32_t hidden_size = 0;
    uint32_t head_count = 0;
    uint32_t kv_head_count = 0;
    uint32_t head_dimension = 0;
    uint32_t rope_head_dimension = 0;
    uint32_t sliding_window = 0;
    uint32_t initial_context_length = 0;
    float norm_epsilon = 1e-5f;
    float norm_weight_offset = 0.0f;
    float rope_theta = 10000.0f;
    float rope_scaling_factor = 1.0f;
    float rope_ntk_alpha = 1.0f;
    float rope_ntk_beta = 32.0f;
    // Effective attention logit scale, already resolved from the plan.
    float attn_scale = 1.0f;
    // Number of rotary dimensions with non-zero frequencies; zero rotates all.
    uint32_t rope_active = 0;
    DType activation_dtype = DType::Float32;
    DType kv_cache_dtype = DType::Float32;
    // Device storage; Float16 when the device cannot store BF16.
    DType kv_dtype = DType::Float32;
    uint32_t flags = 0;
    uint64_t optimization_flags = OptimizationDefaultFlags;
    bool has_norm_bias = false;
};

// Cache rows reserved for a context. Sliding-window caches use a power-of-two
// ring; contiguous caches only add a small growth margin.
NCNN_MOE_NODISCARD inline uint64_t kv_capacity(bool sliding, uint64_t tokens) noexcept
{
    if (tokens == 0)
        return 1;
    if (sliding)
    {
        uint64_t capacity = 16;
        while (capacity < tokens && capacity <= static_cast<uint64_t>(std::numeric_limits<int>::max()) / 2)
            capacity *= 2;
        return capacity < tokens ? tokens : capacity;
    }
    // Contiguous caches never wrap; add a small margin for generated tokens.
    const uint64_t margin = std::max<uint64_t>(1024, tokens / 64);
    return tokens > std::numeric_limits<uint64_t>::max() - margin ? std::numeric_limits<uint64_t>::max()
                                                                  : tokens + margin;
}

enum class AttentionBatchResult_vulkan
{
    NotExecuted,
    Executed,
    Failed
};

struct AttentionBatchEntry_vulkan
{
    uint64_t position_offset;
    LayerCache* cache;
    const ActivationBuffer* input;
    ActivationBuffer* output;
};

enum class VkWorkspaceMode
{
    Dynamic,
    Packed,
    Split
};

class Attention_vulkan
{
public:
    NCNN_MOE_NODISCARD static uint64_t fused_columns(uint64_t query, uint64_t key, bool gate) noexcept;
    // Metadata-only private FP32 allocation sizes; excludes graph outputs,
    // projection-owned clones, cache/state and decode_workspace_bytes().
    // direct_ring may be true only when the prepared recorder proves support.
    NCNN_MOE_NODISCARD static std::vector<uint64_t> scratch_elements(const AttentionConfig_vulkan& config, uint32_t rows,
                                                                     uint32_t context_tokens, uint32_t sequence_count,
                                                                     uint64_t kv_element_size, bool direct_ring = false,
                                                                     bool flash = false, VkWorkspaceMode mode = VkWorkspaceMode::Dynamic, uint64_t alignment = 0);
    // True when the prefill flash pipeline was created for this operator.
    NCNN_MOE_NODISCARD bool flash_ok() const noexcept;
    NCNN_MOE_NODISCARD bool uses_packed_qkv(size_t rows) const noexcept;
    ~Attention_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<Attention_vulkan> create(const TensorData& norm_weight, const TensorData* sinks,
                                                                       std::shared_ptr<Linear> fused_qkv,
                                                                       std::shared_ptr<Linear> output_projection,
                                                                       const AttentionConfig_vulkan& config,
                                                                       const TensorData* norm_bias = nullptr);
    NCNN_MOE_NODISCARD static std::shared_ptr<Attention_vulkan> create(const TensorData& norm_weight, const TensorData* sinks,
                                                                       std::shared_ptr<Bfloat16Linear_vulkan> fused_qkv,
                                                                       std::shared_ptr<Bfloat16Linear_vulkan> output_projection,
                                                                       const AttentionConfig_vulkan& config,
                                                                       const TensorData* norm_bias = nullptr);
    NCNN_MOE_NODISCARD static std::shared_ptr<Attention_vulkan> create(const TensorData& norm_weight,
                                                                       const TensorData& query_norm_weight,
                                                                       const TensorData& key_norm_weight,
                                                                       const TensorData* sinks,
                                                                       std::shared_ptr<Bfloat16Linear_vulkan> fused_qkv_gate,
                                                                       std::shared_ptr<Bfloat16Linear_vulkan> output_projection,
                                                                       const AttentionConfig_vulkan& config,
                                                                       const TensorData* norm_bias = nullptr);
    NCNN_MOE_NODISCARD static std::shared_ptr<Attention_vulkan> create_native(const TensorData& norm_weight,
                                                                              const TensorData* query_norm_weight,
                                                                              const TensorData* key_norm_weight,
                                                                              const TensorData* sinks,
                                                                              // Q, K, V, output projection, and optional output gate.
                                                                              const std::array<DenseProjection, 5>& projections,
                                                                              const AttentionConfig_vulkan& config,
                                                                              std::shared_ptr<QnkLinear_vulkan> fused_native_qkv = {},
                                                                              const TensorData* norm_bias = nullptr,
                                                                              const TensorData* attn_post_norm = nullptr,
                                                                              // One-row decode may keep the block-quantized payload and
                                                                              // stream it instead of the BF16 expansion.
                                                                              const std::array<DenseProjection, 5>* projections_q8 = nullptr,
                                                                              std::shared_ptr<QnkLinear_vulkan> fused_qkv_q8 = {});
    // One upload, one submission, and one download per Attention block.
    NCNN_MOE_NODISCARD bool forward(uint64_t position_offset, LayerCache& cache, const ActivationBuffer& input, ActivationBuffer& output) const;
    // Materializes an otherwise valid device KV ring into the CPU cache.  This
    // is the recovery boundary used when a new Vulkan dispatch cannot be
    // committed but the previous device ring is still authoritative.
    NCNN_MOE_NODISCARD bool materialize_device_cache(LayerCache& cache) const;
    // Independent one-row Session caches recorded into one queue submission.
    NCNN_MOE_NODISCARD AttentionBatchResult_vulkan forward_batch(Span<const AttentionBatchEntry_vulkan> entries) const;
#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
    NCNN_MOE_NODISCARD bool uses_qkv_ring(size_t token_count) const noexcept;
    // First input height whose unused Attended slice covers both converted
    // operands for the entire admitted context. UINT64_MAX disables reuse.
    NCNN_MOE_NODISCARD static uint64_t sdpa_slot_rows(const AttentionConfig_vulkan& config, uint32_t context_tokens,
                                                      uint64_t alignment) noexcept;
    // FP32 conversion buffers for general SDPA, retained through the same fence.
    NCNN_MOE_NODISCARD static bool create_sdpa_scratch(int w, int h, int c, ncnn::VkAllocator* allocator,
                                                       ncnn::VkMat& key, ncnn::VkMat& value, VkWorkspace* scratch = nullptr);
    // Upper bound for the selected decode path's retained private workspace.
    NCNN_MOE_NODISCARD bool decode_workspace_bytes(uint32_t context_tokens, uint64_t& bytes) const noexcept;
    // Caller owns the command lock and retains work through its fence. The
    // branch-only form lets a generic residual operator compose the block.
    NCNN_MOE_NODISCARD bool record_forward(uint64_t position_offset, LayerCache& cache,
                                           const ncnn::VkMat& input, ncnn::VkMat& output,
                                           ncnn::VkCompute& command, AttentionWork_vulkan& work,
                                           bool add_residual = true, VkWorkspace* scratch = nullptr) const;
#endif

private:
    class Implementation;

#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD bool record_decode(const ncnn::VkMat& query, const ncnn::VkMat& key,
                                          const ncnn::VkMat& value, uint64_t destination_count,
                                          ncnn::VkMat& output, ncnn::VkCompute& command,
                                          std::vector<ncnn::VkMat>& workspace) const;
    NCNN_MOE_NODISCARD bool support_qkv_rope(size_t token_count) const noexcept;

    NCNN_MOE_NODISCARD bool record_native_qkv(const ncnn::VkMat& input,
                                              ncnn::VkMat& output,
                                              ncnn::VkCompute& command,
                                              std::vector<ncnn::VkMat>& workspace) const;

    NCNN_MOE_NODISCARD bool record_qkv_rope(const ncnn::VkMat& fused_qkv,
                                            const ncnn::VkMat& cosine,
                                            const ncnn::VkMat& sine,
                                            size_t token_count,
                                            uint64_t position_offset,
                                            bool device_rope,
                                            const AttentionCache_vulkan* ring,
                                            uint64_t ring_capacity,
                                            uint64_t destination_start,
                                            ncnn::VkMat& query,
                                            ncnn::VkMat& key,
                                            ncnn::VkMat& value,
                                            ncnn::VkCompute& cmd) const;

    NCNN_MOE_NODISCARD bool record_qkv_norm_rope(const ncnn::VkMat& fused_qkv,
                                                 const ncnn::VkMat& cosine,
                                                 const ncnn::VkMat& sine,
                                                 size_t token_count,
                                                 uint64_t position_offset,
                                                 bool device_rope,
                                                 const AttentionCache_vulkan* ring,
                                                 uint64_t ring_capacity,
                                                 uint64_t destination_start,
                                                 ncnn::VkMat& query,
                                                 ncnn::VkMat& key,
                                                 ncnn::VkMat& value,
                                                 ncnn::VkMat& gate,
                                                 ncnn::VkCompute& cmd) const;
#endif

    Attention_vulkan();
    NCNN_MOE_NODISCARD static std::shared_ptr<Attention_vulkan> create_impl(const TensorData& norm_weight,
                                                                            const TensorData* query_norm_weight,
                                                                            const TensorData* key_norm_weight,
                                                                            const TensorData* sinks,
                                                                            std::shared_ptr<Linear> fused_qkv,
                                                                            std::shared_ptr<Linear> output_projection,
                                                                            std::shared_ptr<Bfloat16Linear_vulkan> fused_qkv_gate,
                                                                            std::shared_ptr<Bfloat16Linear_vulkan> output_projection_bfloat16,
                                                                            std::array<DenseProjection, 5> native_projections,
                                                                            const AttentionConfig_vulkan& config,
                                                                            std::shared_ptr<QnkLinear_vulkan> fused_native_qkv = {},
                                                                            const TensorData* norm_bias = nullptr,
                                                                            const TensorData* attn_post_norm = nullptr,
                                                                            const std::array<DenseProjection, 5>* projections_q8 = nullptr,
                                                                            std::shared_ptr<QnkLinear_vulkan> fused_qkv_q8 = {});
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_ATTENTION_VULKAN_H
