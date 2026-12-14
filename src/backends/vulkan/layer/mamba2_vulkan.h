#ifndef NCNN_MOE_MAMBA2_VULKAN_H
#define NCNN_MOE_MAMBA2_VULKAN_H

#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/platform.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
class Option;
class VkMat;
class VkCompute;

namespace moe {

class ActivationBuffer;
class Bfloat16Linear_vulkan;
class Float8Linear_vulkan;
class Linear;
class QnkLinear_vulkan;
class VulkanContext;
struct LayerCache;
struct TensorData;

class Mamba2_vulkan
{
public:
    ~Mamba2_vulkan();

    // in/out projection operators are selected mutually exclusively: BF16 fast
    // path, native Qn_K/INT4/MXFP4 decode chain, blockwise FP8, or FP32.
    NCNN_MOE_NODISCARD static std::shared_ptr<Mamba2_vulkan> create(const std::shared_ptr<Bfloat16Linear_vulkan>& bf16_in,
                                                                    const std::shared_ptr<Bfloat16Linear_vulkan>& bf16_out,
                                                                    const std::shared_ptr<Linear>& fp32_in,
                                                                    const std::shared_ptr<Linear>& fp32_out,
                                                                    const std::shared_ptr<QnkLinear_vulkan>& qnk_in,
                                                                    const std::shared_ptr<QnkLinear_vulkan>& qnk_out,
                                                                    const std::shared_ptr<Float8Linear_vulkan>& fp8_in,
                                                                    const std::shared_ptr<Float8Linear_vulkan>& fp8_out,
                                                                    const TensorData& conv_weight,
                                                                    const TensorData* conv_bias,
                                                                    const TensorData& a_log,
                                                                    const TensorData& d_param,
                                                                    const TensorData& dt_bias,
                                                                    const TensorData& norm_weight,
                                                                    uint32_t head_count,
                                                                    uint32_t kv_head_count,
                                                                    uint32_t head_dimension,
                                                                    uint32_t value_head_dimension,
                                                                    uint32_t convolution_kernel_size,
                                                                    float norm_epsilon,
                                                                    float dt_min,
                                                                    float dt_max,
                                                                    uint32_t vulkan_device_index,
                                                                    const VulkanRuntimePtr& vulkan_runtime,
                                                                    uint64_t optimization_flags);

    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input,
                                    LayerCache& cache,
                                    ActivationBuffer& projected,
                                    bool input_rms_norm) const;
    NCNN_MOE_NODISCARD bool has_input_rms_norm() const noexcept;

    NCNN_MOE_NODISCARD static std::vector<uint64_t> scratch_elements(uint32_t head_count,
                                                                     uint32_t kv_head_count,
                                                                     uint32_t head_dimension,
                                                                     uint32_t value_head_dimension,
                                                                     uint32_t output_columns,
                                                                     uint32_t rows);

#if NCNN_MOE_WITH_VULKAN
    // The caller holds the context command lock; only the dispatched row count
    // changes the cached push-constant block.
    NCNN_MOE_NODISCARD bool record_forward(const ncnn::VkMat& input,
                                           LayerCache& cache,
                                           size_t token_count,
                                           ncnn::VkMat& projected,
                                           ncnn::VkCompute& command,
                                           RecurrentWork_vulkan& work,
                                           bool apply_input_rms_norm = false) const;
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
#endif

private:
    class Implementation;

    Mamba2_vulkan();
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MAMBA2_VULKAN_H
