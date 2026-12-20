#ifndef NCNN_MOE_LATENTATTENTION_VULKAN_H
#define NCNN_MOE_LATENTATTENTION_VULKAN_H

#include "kernels/activationbuffer.h"
#include "graph/layerplan.h"
#include "ncnn/moe/compat.h"

#if NCNN_MOE_WITH_VULKAN
#include <mat.h>
namespace ncnn {
class VkCompute;
class Option;
} // namespace ncnn
#endif

#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

struct LayerCache;
struct LatentAttentionRowContext;
struct CompiledOperator;
class Float8Linear_vulkan;
class DeviceTensor_vulkan;
class VulkanContext;
class WeightStore;
class CompiledOperatorTable;

class LatentCache_vulkan
{
public:
#if NCNN_MOE_WITH_VULKAN
    std::shared_ptr<VulkanContext> context;
    ncnn::VkMat window;
    ncnn::VkMat compressed;
    uint64_t token_count = 0;
    uint32_t compressed_count = 0;
    uint32_t compressed_capacity = 0;
    uint32_t dimension = 0;
    uint32_t window_capacity = 0;
    ncnn::VkMat compressor_state;
    ncnn::VkMat index_compressor_state;
    ncnn::VkMat index_compressed;
    bool complete_state = false;
#endif
    NCNN_MOE_NODISCARD uint64_t allocated_bytes() const noexcept;
};

class LatentValueWork_vulkan
{
public:
    LatentValueWork_vulkan() = default;
    LatentValueWork_vulkan(LatentValueWork_vulkan&&) = default;
    // Publish the appended latent rows only after the segment fence.
    NCNN_MOE_NODISCARD bool commit() noexcept;
    void reset() noexcept;

private:
    friend class LatentAttention_vulkan;
#if NCNN_MOE_WITH_VULKAN
    // The live prefix stays readable until the segment publishes this append.
    LayerCache* cache = nullptr;
    uint32_t previous_tokens = 0;
    uint32_t rows = 0;
    std::shared_ptr<LatentCache_vulkan> state;
    ncnn::VkMat grown;
    ncnn::VkMat rope_staging;
#endif
};

class LatentAttentionWork_vulkan
{
public:
    LatentAttentionWork_vulkan();
    ~LatentAttentionWork_vulkan();
    // Publish cache shadows only after the caller has successfully waited.
    NCNN_MOE_NODISCARD bool commit();

private:
    LatentAttentionWork_vulkan(const LatentAttentionWork_vulkan&);
    LatentAttentionWork_vulkan& operator=(const LatentAttentionWork_vulkan&);
    friend class LatentAttention_vulkan;
    class Implementation;
    std::unique_ptr<Implementation> d;
};

class LatentAttention_vulkan
{
public:
    // Private FP32 buffers retained through the fence, one element count per
    // allocation. Cache/state and the logical output are planned separately.
    NCNN_MOE_NODISCARD static std::vector<uint64_t> scratch_elements(const AttentionBlockPlan& plan, uint32_t hidden,
                                                                     uint32_t rows, uint32_t context_tokens);
    ~LatentAttention_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<LatentAttention_vulkan> create(const AttentionBlockPlan& plan,
                                                                             const TensorData* sinks,
                                                                             std::shared_ptr<Float8Linear_vulkan> output_a,
                                                                             std::shared_ptr<Float8Linear_vulkan> output_b);
    NCNN_MOE_NODISCARD static std::shared_ptr<LatentAttention_vulkan> create(const AttentionBlockPlan& plan,
                                                                             const TensorData* sinks,
                                                                             const CompiledOperator& output_a,
                                                                             const CompiledOperator& output_b);
    // CPU caches have already committed the current row. Mirrors are optional
    // and may be discarded without affecting fallback or speculative undo.
    NCNN_MOE_NODISCARD bool forward_batch(Span<const uint64_t> positions,
                                          Span<LayerCache* const> caches,
                                          Span<const LatentAttentionRowContext> contexts,
                                          const ActivationBuffer& query,
                                          const DeviceTensor_vulkan* device_query,
                                          ActivationBuffer& output) const;

    // Expanded-value MLA: query and key_value already carry the absorbed
    // representation, norm, and RoPE. gate is the per-head output gate logit.
    NCNN_MOE_NODISCARD bool forward_value_batch(Span<const uint64_t> positions,
                                                Span<LayerCache* const> caches,
                                                const ActivationBuffer& query,
                                                const ActivationBuffer& key_value,
                                                const ActivationBuffer& gate,
                                                ActivationBuffer& output) const;

    NCNN_MOE_NODISCARD bool forward_projected_batch(const ActivationBuffer& input,
                                                    Span<const uint64_t> positions,
                                                    Span<LayerCache* const> caches,
                                                    ActivationBuffer& output) const;

    NCNN_MOE_NODISCARD bool prepare(const WeightStore& weights, const CompiledOperatorTable& operators, uint64_t optimization_flags);
    // Expanded-value MLA keeps activations on the device for the resident
    // command graph. The caller supplies the pre-attention normalized input.
    NCNN_MOE_NODISCARD bool prepare_value(const WeightStore& weights, const CompiledOperatorTable& operators);
#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD bool record_value_forward(const ncnn::VkMat& input,
                                                 uint64_t start, LayerCache& cache, size_t rows,
                                                 ncnn::VkMat& output,
                                                 ncnn::VkCompute& cmd,
                                                 LatentValueWork_vulkan& work,
                                                 std::vector<ncnn::VkMat>& storage) const;
    NCNN_MOE_NODISCARD bool can_record() const noexcept;
    // The caller owns the recorder and holds the context command lock.
    NCNN_MOE_NODISCARD bool record_batch(const ncnn::VkMat& input,
                                         Span<const uint64_t> positions,
                                         Span<LayerCache* const> caches,
                                         ncnn::VkMat& output,
                                         ncnn::VkCompute& cmd,
                                         LatentAttentionWork_vulkan& work) const;
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
#endif

private:
    class Implementation;
    LatentAttention_vulkan();
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LATENTATTENTION_VULKAN_H
