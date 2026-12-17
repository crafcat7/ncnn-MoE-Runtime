#ifndef NCNN_MOE_LINEAR_BF16_H
#define NCNN_MOE_LINEAR_BF16_H

#include "backends/vulkan/linear/core.h"
#include "ncnn/moe/compat.h"

namespace ncnn {
namespace moe {

class Bfloat16Linear_vulkan
{
public:
    ~Bfloat16Linear_vulkan();

    NCNN_MOE_NODISCARD static uint64_t storage_bytes(const TensorData& matrix, uint64_t alignment = 256) noexcept;
    // Device BF16 byte estimate for an unallocated INT8 expansion of the given
    // shape, so memory planning can select the operator before it exists.
    NCNN_MOE_NODISCARD static uint64_t shape_storage_bytes(uint32_t output_columns,
                                                           uint32_t input_columns,
                                                           uint64_t alignment) noexcept;
    // Validates one INT8 weight matrix with one scale per output row and
    // reports the logical projection shape.
    NCNN_MOE_NODISCARD static bool int8_compatible(const TensorData& matrix,
                                                   uint32_t& input_columns,
                                                   uint32_t& output_columns) noexcept;
    // Device BF16 byte estimate for a validated INT8 matrix.
    NCNN_MOE_NODISCARD static uint64_t int8_storage_bytes(const TensorData& matrix, uint64_t alignment = 256) noexcept;
    NCNN_MOE_NODISCARD static std::shared_ptr<Bfloat16Linear_vulkan> create(const TensorData& matrix,
                                                                            const TensorData* bias,
                                                                            uint32_t vulkan_device_index,
                                                                            const VulkanRuntimePtr& vulkan_runtime,
                                                                            uint64_t optimization_flags);
    NCNN_MOE_NODISCARD static std::shared_ptr<Bfloat16Linear_vulkan> create_fused(const std::vector<const TensorData*>& matrices,
                                                                                  const std::vector<const TensorData*>& biases,
                                                                                  uint32_t vulkan_device_index,
                                                                                  const VulkanRuntimePtr& vulkan_runtime,
                                                                                  uint64_t optimization_flags);
    // INT8 dense weights are dequantized into BF16 device storage so the dense
    // Vulkan path reuses the BF16 projection kernels while the CPU keeps the
    // original quantized payload. Scales are per output row, matching the
    // forward_linear() INT8 convention.
    NCNN_MOE_NODISCARD static std::shared_ptr<Bfloat16Linear_vulkan> create_int8(const TensorData& matrix,
                                                                                 const TensorData* bias,
                                                                                 uint32_t vulkan_device_index,
                                                                                 const VulkanRuntimePtr& vulkan_runtime,
                                                                                 uint64_t optimization_flags);
    NCNN_MOE_NODISCARD static std::shared_ptr<Bfloat16Linear_vulkan> create_fused_int8(const std::vector<const TensorData*>& matrices,
                                                                                       const std::vector<const TensorData*>& biases,
                                                                                       uint32_t vulkan_device_index,
                                                                                       const VulkanRuntimePtr& vulkan_runtime,
                                                                                       uint64_t optimization_flags);
    NCNN_MOE_NODISCARD static std::vector<uint64_t> swiglu_scratch_elements(uint32_t intermediate_columns,
                                                                            bool router_gate, uint64_t rows);

    NCNN_MOE_NODISCARD bool prepare_rms_norm(const TensorData& weight, float epsilon, float weight_offset = 0.0f);
    NCNN_MOE_NODISCARD bool has_rms_norm_chain() const noexcept;
    NCNN_MOE_NODISCARD bool prepare_input_rms_norm(const TensorData& weight, float epsilon, float weight_offset = 0.0f);
    NCNN_MOE_NODISCARD bool prepare_output_rms_norm(const TensorData& weight, float epsilon);

    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;
    // Records a device projection; caller holds context lock and retains operands until completion.
    NCNN_MOE_NODISCARD int forward(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& cmd, const ncnn::Option& opt) const;
    NCNN_MOE_NODISCARD bool forward_parallel(const ActivationBuffer& input,
                                             const Bfloat16Linear_vulkan& parallel_operator,
                                             ActivationBuffer& output,
                                             ActivationBuffer& parallel_output) const;
    NCNN_MOE_NODISCARD bool forward_rms_norm_chain(const ActivationBuffer& input, ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD bool forward_swiglu_chain(const ActivationBuffer& input,
                                                 const Bfloat16Linear_vulkan& down_operator,
                                                 uint32_t intermediate_columns,
                                                 ExpertActivation activation,
                                                 float activation_limit,
                                                 bool apply_router_gate,
                                                 ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD bool forward_swiglu_chain_device(const DeviceTensor_vulkan& input,
                                                        const Bfloat16Linear_vulkan& down_operator,
                                                        uint32_t intermediate_columns,
                                                        ExpertActivation activation,
                                                        float activation_limit,
                                                        bool apply_router_gate,
                                                        DeviceTensor_vulkan& output) const;
    NCNN_MOE_NODISCARD bool materialize(const DeviceTensor_vulkan& input, ActivationBuffer& output) const;

#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD bool record_rms_norm_chain(const ncnn::VkMat& input, ncnn::VkMat& output,
                                                  ncnn::VkCompute& command) const;
    NCNN_MOE_NODISCARD bool record_input_normalization(const ncnn::VkMat& input, ncnn::VkMat& output,
                                                       ncnn::VkCompute& cmd) const;
    NCNN_MOE_NODISCARD bool record_rms_norm_chain_parallel(const ncnn::VkMat& input,
                                                           const Bfloat16Linear_vulkan& next,
                                                           const Bfloat16Linear_vulkan& parallel,
                                                           ncnn::VkMat& query,
                                                           ncnn::VkMat& kv,
                                                           ncnn::VkMat& query_rank,
                                                           ncnn::VkCompute& cmd,
                                                           std::vector<ncnn::VkMat>& workspace) const;
#endif

    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
    NCNN_MOE_NODISCARD uint32_t input_columns() const noexcept;
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept;

    NCNN_MOE_NODISCARD static std::shared_ptr<Bfloat16Linear_vulkan> create_with_allocator(const TensorData& matrix,
                                                                                           const TensorData* bias,
                                                                                           uint32_t vulkan_device_index,
                                                                                           ncnn::VkAllocator* weight_allocator,
                                                                                           const VulkanRuntimePtr& vulkan_runtime,
                                                                                           uint64_t optimization_flags,
                                                                                           VkWeightBatch* upload_batch = nullptr);

private:
    friend class Float8Linear_vulkan;
    friend class LatentAttention_vulkan;
    friend class LayerHead_vulkan;
    friend class GatedDeltaNet_vulkan;
    friend class Mamba2_vulkan;
    friend class Attention_vulkan;
    friend class Bfloat16Expert_vulkan;
    friend class SharedFfn_vulkan;
    friend class GpuSegment_vulkan;
    friend class GpuSegmentContinuation_vulkan;

    // Shared construction path: BF16 word-pair packed weights, an optional
    // host copy for the cooperative Gemm, and FP32 bias.
    NCNN_MOE_NODISCARD static std::shared_ptr<Bfloat16Linear_vulkan> create_from_packed(uint32_t input_columns,
                                                                                        uint32_t output_columns,
                                                                                        ncnn::Mat& packed,
                                                                                        const TensorData* bias,
                                                                                        Span<const uint16_t> cooperative_weights,
                                                                                        uint32_t vulkan_device_index,
                                                                                        ncnn::VkAllocator* weight_allocator,
                                                                                        const VulkanRuntimePtr& vulkan_runtime,
                                                                                        uint64_t optimization_flags,
                                                                                        VkWeightBatch* upload_batch,
                                                                                        uint64_t device_storage_bytes);

#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD bool use_cm2() const noexcept;
    NCNN_MOE_NODISCARD bool record_swiglu_chain(const ncnn::VkMat& input,
                                                const Bfloat16Linear_vulkan& down,
                                                uint32_t intermediate_columns, ExpertActivation activation,
                                                float activation_limit, bool apply_router_gate,
                                                ncnn::VkMat& output, ncnn::VkCompute& command,
                                                std::vector<ncnn::VkMat>& workspace,
                                                FfnRecordStatistics_vulkan& statistics,
                                                const ncnn::VkMat* res = nullptr,
                                                bool* res_fused = nullptr) const;
#endif

    void record_scalar_projection(const ncnn::VkMat& input, ncnn::VkMat& output, ncnn::VkCompute& cmd) const;
    void record_norm_projection(const ncnn::VkMat& input, ncnn::VkMat& output, ncnn::VkCompute& cmd,
                                ncnn::VkMat* row_scale_workspace = nullptr) const;
    // Replaces output with the Gemm layer buffer on success; returns false without recording on fallback.
    NCNN_MOE_NODISCARD bool record_coop(const ncnn::VkMat& input, ncnn::VkMat& output,
                                        ncnn::VkCompute& cmd, bool normalize = false) const;
    void record_rms_norm_projection(const ncnn::VkMat& input, ncnn::VkMat& output, ncnn::VkCompute& cmd,
                                    ncnn::VkMat* row_scale_workspace = nullptr) const;

public:
    class Implementation;

    Bfloat16Linear_vulkan();
    std::unique_ptr<Implementation> d;
};

class Bfloat16Expert_vulkan
{
public:
    ~Bfloat16Expert_vulkan();

    NCNN_MOE_NODISCARD static std::vector<uint64_t> scratch_elements(uint32_t gate_output_columns, uint64_t rows);
    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;

private:
    friend class VulkanExpertBackend;

    NCNN_MOE_NODISCARD static std::shared_ptr<Bfloat16Expert_vulkan> create_with_allocator(const TensorData& gate_up,
                                                                                           const TensorData* gate_up_bias,
                                                                                           const TensorData& down,
                                                                                           const TensorData* down_bias,
                                                                                           float activation_limit,
                                                                                           uint32_t vulkan_device_index,
                                                                                           ncnn::VkAllocator* weight_allocator,
                                                                                           ExpertActivation activation,
                                                                                           const VulkanRuntimePtr& vulkan_runtime,
                                                                                           uint64_t optimization_flags,
                                                                                           VkWeightBatch* upload_batch = nullptr,
                                                                                           bool interleaved_gate_up_rows = false);
    NCNN_MOE_NODISCARD static bool forward_batch(Span<const Bfloat16Expert_vulkan*> experts,
                                                 Span<const ActivationBuffer*> inputs,
                                                 Span<ActivationBuffer*> outputs);
    NCNN_MOE_NODISCARD bool record(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& command, std::vector<ncnn::VkMat>& workspace,
                                   std::vector<ncnn::VkMat>& bindings,
                                   std::vector<ncnn::vk_constant_type>& constants) const;
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept;

    class Implementation;

    Bfloat16Expert_vulkan();
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LINEAR_BF16_H
