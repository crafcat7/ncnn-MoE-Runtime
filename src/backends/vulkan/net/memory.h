#ifndef NCNN_MOE_NET_MEMORY_H
#define NCNN_MOE_NET_MEMORY_H

#include "graph/memoryplan.h"
#include "graph/resourceplan.h"
#include "storage/weightstore.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace ncnn {
namespace moe {

class CompiledOperatorTable;
struct AttentionBlockPlan;
struct AttentionConfig_vulkan;
struct CompiledLayerPlan;
struct CompiledModel;
struct CompiledOperator;
struct VkWorkspacePlans;
struct CompilerOption;

// One model-wide ledger shared by persistent preparation and Expert caching.
// Shape-specific operators supply requests; policy is independent of family.
class ResourcePlanner
{
public:
    ResourcePlanner(CompiledModel& model, const CompilerOption& opt);

    NCNN_MOE_NODISCARD bool check_budget(uint32_t device, GpuResourceRequest request) const;
    NCNN_MOE_NODISCARD bool check_allocation(uint32_t device, GpuResourceRequest request) const;
    NCNN_MOE_NODISCARD bool explicit_cache_reserve(uint32_t device) const;
    void refresh_expert_reserve(uint32_t device);
    void commit(uint32_t device, GpuResourceRequest request);

private:
    NCNN_MOE_NODISCARD GpuResourcePlan* find(uint32_t device) const;

    CompiledModel& model;
    std::vector<uint32_t> explicit_devices;
};

NCNN_MOE_NODISCARD uint64_t gpu_buffer_alignment(const CompiledModel& compiled,
                                                 uint32_t device_index);

NCNN_MOE_NODISCARD bool bf16_projection_supported(const CompiledModel& compiled,
                                                  const TensorData& matrix,
                                                  uint64_t alignment,
                                                  uint32_t device_index);

NCNN_MOE_NODISCARD uint64_t bf16_fused_storage_size(const CompiledModel& compiled,
                                                    std::initializer_list<TensorHandle> handles,
                                                    uint64_t alignment,
                                                    uint32_t device_index) noexcept;

NCNN_MOE_NODISCARD uint64_t projection_storage(const CompiledModel& model,
                                               TensorHandle weight,
                                               uint64_t alignment,
                                               uint32_t device,
                                               TensorHandle bias = invalid_tensor_handle);

NCNN_MOE_NODISCARD uint64_t constant_storage(const CompiledModel& model,
                                             std::initializer_list<TensorHandle> handles,
                                             uint64_t alignment);

NCNN_MOE_NODISCARD bool uses_vulkan_dense_operator(const CompiledOperator& executable) noexcept;

NCNN_MOE_NODISCARD bool attention_vulkan_supported(const CompiledOperatorTable& operators,
                                                   const AttentionBlockPlan& attention) noexcept;

NCNN_MOE_NODISCARD bool attn_bf16_fusion(const CompiledModel& compiled,
                                         const AttentionBlockPlan& attention,
                                         uint64_t alignment,
                                         uint32_t device_index);

NCNN_MOE_NODISCARD bool attn_needs_native(const CompiledModel& compiled,
                                          const AttentionBlockPlan& attention,
                                          uint32_t device_index);

NCNN_MOE_NODISCARD bool attn_native(const CompiledModel& compiled,
                                    const AttentionBlockPlan& attention) noexcept;

NCNN_MOE_NODISCARD AttentionConfig_vulkan attn_vk_config(const CompiledModel& compiled,
                                                         const AttentionBlockPlan& plan,
                                                         uint32_t device_index);

struct GpuExpertSize
{
    uint64_t entry = 0; // Largest executable expert.
    uint64_t min_dense = UINT64_MAX;
    uint64_t payload = 0;
    uint64_t reserve = 0;
    uint64_t workspace = 0;
};

NCNN_MOE_NODISCARD uint64_t gpu_expert_layer_reserve(const CompiledModel& model, const CompiledLayerPlan& layer);
NCNN_MOE_NODISCARD GpuExpertSize gpu_expert_size(const CompiledModel& model, uint32_t device);

NCNN_MOE_NODISCARD GpuResourceRequest gated_residual_resources(const CompiledModel& compiled,
                                                               uint32_t device_index) noexcept;

NCNN_MOE_NODISCARD Result<GpuResourceRequest> attention_resource_request(const CompiledModel& model,
                                                                         const CompiledLayerPlan& layer);

NCNN_MOE_NODISCARD GpuResourceRequest ffn_resource_request(const CompiledModel& model,
                                                           const CompiledLayerPlan& layer,
                                                           bool shared);

typedef Result<void> (*ResourcePrepareFunc)(void* userdata);
typedef bool (*ResourceSupportedFunc)(void* userdata);

// Backend products are published as a complete group. A failed creation or a
// driver-budget change must preserve both the CPU weights and earlier groups.
NCNN_MOE_NODISCARD Result<bool> prepare_resource_group(CompiledModel& model,
                                                       ResourcePlanner& resources,
                                                       uint32_t device,
                                                       GpuResourceRequest request,
                                                       CompiledLayerPlan* layer,
                                                       const std::string& operation,
                                                       ResourcePrepareFunc prepare,
                                                       ResourceSupportedFunc supported,
                                                       void* userdata,
                                                       bool allow_budget_fallback = false);

NCNN_MOE_NODISCARD uint64_t attn_vk_size(const CompiledModel& compiled,
                                         const CompiledLayerPlan& layer,
                                         uint64_t alignment,
                                         uint32_t device_index = automatic_vulkan_device_index) noexcept;

NCNN_MOE_NODISCARD uint64_t dense_weight_size(const CompiledModel& compiled,
                                              const TensorData& matrix,
                                              uint64_t alignment,
                                              uint32_t device_index = automatic_vulkan_device_index,
                                              bool has_bias = false) noexcept;

NCNN_MOE_NODISCARD uint64_t dense_pending_size(const CompiledModel& compiled,
                                               uint32_t device_index) noexcept;

// Measure the already scheduled placement for representative prefill and
// decode execution. Persistent KV/recurrent state is reported separately from
// reusable graph buffers. Zero context_tokens uses prefill_rows.
// The loader keeps both fixed layouts for the first recording. With scratch,
// only device peaks are published. Standalone plans retain all placements.
NCNN_MOE_NODISCARD Result<ModelGraphMemoryPlan> plan_model_graph_memory(const CompiledModel& compiled,
                                                                        uint32_t prefill_rows,
                                                                        uint32_t sequence_count = 1,
                                                                        uint32_t context_tokens = 0,
                                                                        uint32_t submission_rows_override = 0,
                                                                        PrefillMode prefill = PrefillMode::LastLogits,
                                                                        VkWorkspacePlans* layouts = nullptr,
                                                                        GraphMemoryScratch* scratch = nullptr);

#if NCNN_MOE_WITH_VULKAN
// Diagnostic per-layer demand, excluding shared growth margins. Contiguous
// KV has a sizing estimate here even though it reserves no graph storage.
NCNN_MOE_NODISCARD Result<uint64_t> vulkan_layer_bytes(const CompiledModel& model, const CompiledLayerPlan& layer,
                                                       bool dense, uint32_t rows, uint32_t context_tokens,
                                                       uint32_t sequence_count);
#endif

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_NET_MEMORY_H
