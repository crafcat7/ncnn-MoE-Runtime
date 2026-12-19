#ifndef NCNN_MOE_LINEAR_QNK_H
#define NCNN_MOE_LINEAR_QNK_H

#include "backends/vulkan/linear/core.h"
#include "ncnn/moe/compat.h"

namespace ncnn {
namespace moe {

struct VkWorkspace;
struct VkFfnWorkspace;
struct VkFfnPlan;

// Rebuilds a block-quantized view aliasing the retained payload on an expanded dense tensor.
// Valid only while matrix remains alive.
NCNN_MOE_NODISCARD TensorData qnk_view(const TensorData& matrix);

class QnkLinear_vulkan
{
public:
    ~QnkLinear_vulkan();

    NCNN_MOE_NODISCARD static uint64_t storage_bytes(const TensorData& matrix, uint64_t alignment) noexcept;
    // Standalone projections may unpack low-bit codes at load time; experts keep native blocks.
    NCNN_MOE_NODISCARD static uint64_t projection_storage_bytes(const TensorData& matrix, uint64_t alignment) noexcept;
    NCNN_MOE_NODISCARD static bool can_fuse(Span<const TensorData* const> matrices,
                                            uint64_t alignment = 256,
                                            uint64_t storage_limit = UINT64_C(0x7fffffff)) noexcept;
    NCNN_MOE_NODISCARD static std::shared_ptr<QnkLinear_vulkan> create_fused(Span<const TensorData* const> matrices,
                                                                             Span<const TensorData* const> biases,
                                                                             uint32_t vulkan_device_index,
                                                                             const VulkanRuntimePtr& vulkan_runtime,
                                                                             uint64_t optimization_flags,
                                                                             bool fp32_tile = false);
    NCNN_MOE_NODISCARD static std::shared_ptr<QnkLinear_vulkan> create(const TensorData& matrix,
                                                                       const TensorData* bias,
                                                                       uint32_t vulkan_device_index,
                                                                       const VulkanRuntimePtr& vulkan_runtime,
                                                                       uint64_t optimization_flags,
                                                                       uint32_t input_group_count = 1);

    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD DType dtype() const noexcept;
    NCNN_MOE_NODISCARD uint32_t input_columns() const noexcept;
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept;
    NCNN_MOE_NODISCARD uint64_t device_bytes() const noexcept;

private:
    friend class GpuSegment_vulkan;
    friend class GpuSegmentContinuation_vulkan;
    friend class QnkExpert_vulkan;
    // Reads the prepared weight storage and its bias segment for the grouped
    // routed-Expert dispatch.
    friend class VulkanExpertBackend;
    friend class GatedDeltaNet_vulkan;
    friend class HyperConnection_vulkan;
    friend class LayerHead_vulkan;
    friend class Attention_vulkan;
    friend class QsaAttention_vulkan;
    friend class GatedResidualLayer_vulkan;
    friend class GatedResidual_vulkan;
    friend class LatentAttention_vulkan;
    friend class Mamba2_vulkan;
    friend class DenseProjection;

public:
    NCNN_MOE_NODISCARD bool record_forward(const ncnn::VkMat& input, ncnn::VkMat& output,
                                           ncnn::VkCompute& command) const;
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;

private:
    NCNN_MOE_NODISCARD bool use_cm2() const noexcept;
    void record(const ncnn::VkMat& input, ncnn::VkMat& output, ncnn::VkCompute& command,
                uint32_t output_column_offset = 0) const;
    void record(const ncnn::VkMat& input, ncnn::VkMat& output, ncnn::VkCompute& command,
                uint32_t output_column_offset, std::vector<ncnn::VkMat>& bindings,
                std::vector<ncnn::vk_constant_type>& constants, const ncnn::VkMat* res = nullptr,
                bool* res_fused = nullptr, bool bf16_out = false) const;

    NCNN_MOE_NODISCARD static std::shared_ptr<QnkLinear_vulkan> create_with_allocator(const TensorData& matrix,
                                                                                      const TensorData* bias,
                                                                                      uint32_t vulkan_device_index,
                                                                                      ncnn::VkAllocator* weight_allocator,
                                                                                      ncnn::VkAllocator* staging_allocator,
                                                                                      const VulkanRuntimePtr& vulkan_runtime,
                                                                                      uint64_t optimization_flags,
                                                                                      uint32_t input_group_count = 1,
                                                                                      const TensorData* extra = nullptr,
                                                                                      VkWeightBatch* upload_batch = nullptr,
                                                                                      bool allow_decode_prefill = false,
                                                                                      bool fp32_tile = false);

    class Implementation;

    QnkLinear_vulkan();
    std::unique_ptr<Implementation> d;
};

class QnkExpert_vulkan
{
public:
    ~QnkExpert_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<QnkExpert_vulkan> create(const TensorData& gate_up,
                                                                       const TensorData* gate_up_bias,
                                                                       const TensorData& down,
                                                                       const TensorData* down_bias,
                                                                       float activation_limit,
                                                                       uint32_t vulkan_device_index,
                                                                       ExpertActivation activation,
                                                                       const VulkanRuntimePtr& vulkan_runtime,
                                                                       uint64_t optimization_flags,
                                                                       bool allow_decode_prefill = false);
    NCNN_MOE_NODISCARD static std::shared_ptr<QnkExpert_vulkan> create_separate(const TensorData& gate,
                                                                                const TensorData* gate_bias,
                                                                                const TensorData& up,
                                                                                const TensorData* up_bias,
                                                                                const TensorData& down,
                                                                                const TensorData* down_bias,
                                                                                float activation_limit,
                                                                                uint32_t vulkan_device_index,
                                                                                ExpertActivation activation,
                                                                                const VulkanRuntimePtr& vulkan_runtime,
                                                                                uint64_t optimization_flags,
                                                                                bool allow_decode_prefill = false);
    NCNN_MOE_NODISCARD static std::vector<uint64_t> scratch_elements(uint32_t intermediate_columns,
                                                                     uint32_t output_columns,
                                                                     bool separate_up,
                                                                     bool router_gate,
                                                                     uint64_t rows);

    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD bool forward_device(const DeviceTensor_vulkan& input, DeviceTensor_vulkan& output) const;
    NCNN_MOE_NODISCARD bool prepare_router_gate(const TensorData& weight);
    NCNN_MOE_NODISCARD bool has_router_gate() const noexcept;
    NCNN_MOE_NODISCARD bool materialize(const DeviceTensor_vulkan& input, ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD uint64_t device_bytes() const noexcept;
    NCNN_MOE_NODISCARD uint32_t input_columns() const noexcept;
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept;
    NCNN_MOE_NODISCARD uint32_t int4_operations() const noexcept;
    NCNN_MOE_NODISCARD uint32_t record_dispatches() const noexcept;
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD bool use_cm2() const noexcept;

    // Caller holds context lock and retains operands until completion.
    NCNN_MOE_NODISCARD bool record(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& command, std::vector<ncnn::VkMat>& workspace,
                                   std::vector<ncnn::VkMat>& bindings,
                                   std::vector<ncnn::vk_constant_type>& constants,
                                   const ncnn::VkMat* res = nullptr,
                                   bool* res_fused = nullptr,
                                   const ncnn::VkMat* router_logits = nullptr,
                                   VkFfnWorkspace* packed = nullptr) const;

#if NCNN_MOE_WITH_VULKAN
    void create_workspace_plan();
    NCNN_MOE_NODISCARD const VkFfnPlan* workspace_plan(uint32_t rows) const noexcept;

    struct PhaseScratch
    {
        ncnn::VkMat gate_gpu;
        ncnn::VkMat up_gpu;
        ncnn::VkMat intermediate_gpu;
        bool use_bf16_inter = false;
        bool use_bf16_gate_up = false;
        uint32_t rows = 0;
    };

    NCNN_MOE_NODISCARD bool record_gate_up(const ncnn::VkMat& input, PhaseScratch& ps,
                                           ncnn::VkCompute& command, std::vector<ncnn::VkMat>& workspace,
                                           std::vector<ncnn::VkMat>& bindings,
                                           std::vector<ncnn::vk_constant_type>& constants,
                                           VkFfnWorkspace* packed = nullptr) const;
    void record_swiglu(const PhaseScratch& ps, ncnn::VkCompute& command,
                       std::vector<ncnn::VkMat>& bindings,
                       std::vector<ncnn::vk_constant_type>& constants) const;
    NCNN_MOE_NODISCARD bool record_down(const ncnn::VkMat& input, const PhaseScratch& ps,
                                        ncnn::VkMat& output, ncnn::VkCompute& command,
                                        std::vector<ncnn::VkMat>& workspace,
                                        std::vector<ncnn::VkMat>& bindings,
                                        std::vector<ncnn::vk_constant_type>& constants,
                                        const ncnn::VkMat* res = nullptr,
                                        bool* res_fused = nullptr,
                                        const ncnn::VkMat* router_logits = nullptr) const;
#endif

private:
    friend class VulkanExpertBackend;

    NCNN_MOE_NODISCARD static std::shared_ptr<QnkExpert_vulkan> create_impl(const TensorData& gate,
                                                                            const TensorData* gate_bias,
                                                                            const TensorData* up,
                                                                            const TensorData* up_bias,
                                                                            const TensorData& down,
                                                                            const TensorData* down_bias,
                                                                            float activation_limit,
                                                                            uint32_t vulkan_device_index,
                                                                            ncnn::VkAllocator* weight_allocator,
                                                                            ncnn::VkAllocator* staging_allocator,
                                                                            ExpertActivation activation,
                                                                            const VulkanRuntimePtr& vulkan_runtime,
                                                                            uint64_t optimization_flags,
                                                                            bool interleaved_gate_up_rows = false,
                                                                            VkWeightBatch* upload_batch = nullptr,
                                                                            bool allow_decode_prefill = false);
    NCNN_MOE_NODISCARD static bool forward_batch(Span<const QnkExpert_vulkan*> experts,
                                                 Span<const ActivationBuffer*> inputs,
                                                 Span<ActivationBuffer*> outputs);

    class Implementation;

    QnkExpert_vulkan();
    std::unique_ptr<Implementation> d;
};

#if NCNN_MOE_WITH_VULKAN
// Each recorded layer owns independent ncnn barrier state until its fence.
struct VkFfnWorkspace
{
    VkWorkspace* submission = nullptr;
    ncnn::VkBufferMemory bindings[3];
};

// Offsets are relative to one exclusive graph range. Gate, optional up
// and activation are live together. The residual/output may escape it.
struct VkFfnPlan
{
    NCNN_MOE_NODISCARD bool create(uint64_t alignment, uint32_t width, bool separate_up, bool up_down);
    NCNN_MOE_NODISCARD bool bind(ncnn::VkAllocator* allocator, VkFfnWorkspace& packed,
                                 QnkExpert_vulkan::PhaseScratch& scratch, std::vector<ncnn::VkMat>& retained) const;
    NCNN_MOE_NODISCARD uint32_t elements() const noexcept
    { return total_elems; }
    NCNN_MOE_NODISCARD int gate_columns() const noexcept
    { return slices[0].columns; }
    NCNN_MOE_NODISCARD int up_columns() const noexcept
    { return num_slices == 3 ? slices[1].columns : 0; }
    NCNN_MOE_NODISCARD int activation_columns() const noexcept
    { return slices[num_slices - 1].columns; }

private:
    uint32_t total_elems = 0;
    uint32_t num_slices = 0;
    struct Slice
    {
        size_t offset;
        int columns;
    } slices[3];
};
#endif

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LINEAR_QNK_H
