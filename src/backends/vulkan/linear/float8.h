#ifndef NCNN_MOE_LINEAR_FLOAT8_H
#define NCNN_MOE_LINEAR_FLOAT8_H

#include "backends/vulkan/linear/core.h"
#include "ncnn/moe/compat.h"

namespace ncnn {
class Pipeline;

namespace moe {

class Bfloat16Linear_vulkan;
class Float8Linear_vulkan
{
public:
    ~Float8Linear_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<Float8Linear_vulkan> create(const TensorData& matrix,
                                                                          const TensorData* bias,
                                                                          uint32_t input_group_count,
                                                                          uint32_t vulkan_device_index,
                                                                          const VulkanRuntimePtr& vulkan_runtime,
                                                                          uint64_t optimization_flags);
    // Resident storage the executor allocates for one FP8 matrix, aligned to the
    // device buffer offset requirement. Used by Expert cache accounting.
    NCNN_MOE_NODISCARD static uint64_t storage_bytes(const TensorData& matrix, uint64_t alignment) noexcept;
    NCNN_MOE_NODISCARD static uint64_t storage_bytes(uint32_t output_columns, uint32_t input_columns,
                                                     uint32_t scale_row_size, uint64_t alignment) noexcept;
    NCNN_MOE_NODISCARD static std::vector<uint64_t> scratch_elements(uint32_t input_columns, uint64_t rows);
    NCNN_MOE_NODISCARD static std::vector<uint64_t> swiglu_scratch_elements(uint32_t input_columns,
                                                                            uint32_t intermediate_columns,
                                                                            uint64_t rows,
                                                                            bool device_input = true);

    NCNN_MOE_NODISCARD bool prepare_rms_norm(const TensorData& weight, float epsilon);
    NCNN_MOE_NODISCARD bool prepare_input_rms_norm(const TensorData& weight, float epsilon);

    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD bool forward_chain(const ActivationBuffer& input, const Float8Linear_vulkan& next,
                                          ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD bool forward_rms_norm_chain(const ActivationBuffer& input, const Float8Linear_vulkan& next,
                                                   ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD bool forward_rms_norm_chain_parallel(const ActivationBuffer& input,
                                                            const Float8Linear_vulkan& next,
                                                            const Float8Linear_vulkan& parallel,
                                                            ActivationBuffer& output,
                                                            ActivationBuffer& parallel_output,
                                                            DeviceTensor_vulkan* retained_output = nullptr) const;
    NCNN_MOE_NODISCARD bool forward_input_rms_norm_chain_parallel(const ActivationBuffer& input,
                                                                  const Float8Linear_vulkan& next,
                                                                  const Float8Linear_vulkan& parallel,
                                                                  ActivationBuffer& output,
                                                                  ActivationBuffer& parallel_output,
                                                                  DeviceTensor_vulkan* retained_output = nullptr) const;
    NCNN_MOE_NODISCARD bool forward_rms_norm_chain_parallel_bfloat16(const ActivationBuffer& input,
                                                                     const Float8Linear_vulkan& next,
                                                                     const Float8Linear_vulkan& parallel,
                                                                     Span<const Bfloat16Linear_vulkan*> extra_operators,
                                                                     Span<ActivationBuffer*> extra_outputs,
                                                                     ActivationBuffer& output,
                                                                     ActivationBuffer& parallel_output,
                                                                     DeviceTensor_vulkan* retained_output = nullptr) const;
    NCNN_MOE_NODISCARD bool forward_swiglu_chain(const ActivationBuffer& input,
                                                 const Float8Linear_vulkan& up,
                                                 const Float8Linear_vulkan& down,
                                                 ExpertActivation activation,
                                                 float activation_limit,
                                                 ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD bool forward_swiglu_chain_device(const DeviceTensor_vulkan& input,
                                                        const Float8Linear_vulkan& up,
                                                        const Float8Linear_vulkan& down,
                                                        ExpertActivation activation,
                                                        float activation_limit,
                                                        DeviceTensor_vulkan& output) const;

#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD bool record_input_normalization(const ncnn::VkMat& input, ncnn::VkMat& output,
                                                       ncnn::VkCompute& cmd) const;
    NCNN_MOE_NODISCARD bool record_rms_norm_chain_parallel(const ncnn::VkMat& input,
                                                           const Float8Linear_vulkan& next,
                                                           const Float8Linear_vulkan& parallel,
                                                           ncnn::VkMat& query,
                                                           ncnn::VkMat& kv,
                                                           ncnn::VkMat& query_rank,
                                                           ncnn::VkCompute& cmd,
                                                           std::vector<ncnn::VkMat>& workspace) const;
#endif

    NCNN_MOE_NODISCARD bool materialize(const DeviceTensor_vulkan& input, ActivationBuffer& output) const;

private:
    friend class Attention_vulkan;
    friend class GpuSegment_vulkan;
    friend class GpuSegmentContinuation_vulkan;
    friend class LatentAttention_vulkan;
    friend class LayerHead_vulkan;
    friend class SharedFfn_vulkan;
    friend class Float8Expert_vulkan;
    // Architecture-specific FP32-activation projections select the FP8 macro
    // operator per weight dtype and record it directly into their command.
    friend class QsaAttention_vulkan;
    friend class GatedDeltaNet_vulkan;
    friend class GatedResidualLayer_vulkan;
    friend class DenseProjection;
    friend class Mamba2_vulkan;

    NCNN_MOE_NODISCARD static std::shared_ptr<Float8Linear_vulkan> create_with_allocator(const TensorData& matrix,
                                                                                         const TensorData* bias,
                                                                                         uint32_t input_group_count,
                                                                                         uint32_t vulkan_device_index,
                                                                                         ncnn::VkAllocator* weight_allocator,
                                                                                         const VulkanRuntimePtr& vulkan_runtime,
                                                                                         uint64_t optimization_flags,
                                                                                         VkWeightBatch* upload_batch = nullptr);

#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD bool record_swiglu_chain(const ncnn::VkMat& input,
                                                const Float8Linear_vulkan& up, const Float8Linear_vulkan& down,
                                                ExpertActivation activation, float activation_limit,
                                                ncnn::VkMat& output, ncnn::VkCompute& command,
                                                std::vector<ncnn::VkMat>& workspace,
                                                FfnRecordStatistics_vulkan& statistics) const;
    // Shared-Expert variant: the gate/up/SwiGLU/down chain is additionally
    // scaled by sigmoid(router_gate(input)), matching the Qn_K shared Expert
    // router fusion. router_scale_pipeline is the qnk_swiglu ACTIVATION=2 pass.
    NCNN_MOE_NODISCARD bool record_swiglu_chain_router_gate(const ncnn::VkMat& input,
                                                            const Float8Linear_vulkan& up,
                                                            const Float8Linear_vulkan& down,
                                                            const Float8Linear_vulkan& router_gate,
                                                            ExpertActivation activation, float activation_limit,
                                                            const ncnn::Pipeline& router_scale_pipeline,
                                                            ncnn::VkMat& output, ncnn::VkCompute& command,
                                                            std::vector<ncnn::VkMat>& workspace,
                                                            FfnRecordStatistics_vulkan& statistics) const;
#endif

public:
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
    NCNN_MOE_NODISCARD uint32_t input_columns() const noexcept;
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept;
    NCNN_MOE_NODISCARD bool record_forward(const ncnn::VkMat& input, ncnn::VkMat& output,
                                           ncnn::VkCompute& command, std::vector<ncnn::VkMat>& workspace,
                                           uint32_t output_column_offset = 0,
                                           uint32_t output_stride = 0) const;

private:
    class Implementation;

    NCNN_MOE_NODISCARD bool prepare_rms_norm_weight(const TensorData& weight, uint32_t expected_columns,
                                                    float epsilon, ncnn::VkMat& destination);
    NCNN_MOE_NODISCARD bool forward_rms_norm_chain_parallel_impl(const ActivationBuffer& input,
                                                                 const Float8Linear_vulkan& next,
                                                                 const Float8Linear_vulkan& parallel,
                                                                 ActivationBuffer& output,
                                                                 ActivationBuffer& parallel_output,
                                                                 bool normalize_input,
                                                                 DeviceTensor_vulkan* retained_output) const;

    Float8Linear_vulkan();
    std::unique_ptr<Implementation> d;
};

// Whole-operator routed-Expert FFN over three blockwise FP8 projections. The
// gate/up/SwiGLU/down chain is recorded from the shared Float8Linear macro
// operators, so the expert path reuses the same micro shaders as dense FP8.
class Float8Expert_vulkan
{
public:
    ~Float8Expert_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<Float8Expert_vulkan> create(const TensorData& gate,
                                                                          const TensorData& up,
                                                                          const TensorData& down,
                                                                          float activation_limit,
                                                                          uint32_t vulkan_device_index,
                                                                          ExpertActivation activation,
                                                                          const VulkanRuntimePtr& vulkan_runtime,
                                                                          uint64_t optimization_flags);
    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;

private:
    friend class VulkanExpertBackend;

    NCNN_MOE_NODISCARD static std::shared_ptr<Float8Expert_vulkan> create_with_allocator(const TensorData& gate,
                                                                                         const TensorData& up,
                                                                                         const TensorData& down,
                                                                                         float activation_limit,
                                                                                         uint32_t vulkan_device_index,
                                                                                         ncnn::VkAllocator* weight_allocator,
                                                                                         ExpertActivation activation,
                                                                                         const VulkanRuntimePtr& vulkan_runtime,
                                                                                         uint64_t optimization_flags,
                                                                                         VkWeightBatch* upload_batch = nullptr);
    NCNN_MOE_NODISCARD static bool forward_batch(Span<const Float8Expert_vulkan*> experts,
                                                 Span<const ActivationBuffer*> inputs,
                                                 Span<ActivationBuffer*> outputs);
#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD bool record(const ncnn::VkMat& input, ncnn::VkMat& output,
                                   ncnn::VkCompute& command,
                                   std::vector<ncnn::VkMat>& workspace) const;
#endif
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept;
    class Implementation;

    Float8Expert_vulkan();
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LINEAR_FLOAT8_H
