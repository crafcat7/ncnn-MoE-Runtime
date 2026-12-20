#ifndef NCNN_MOE_LINEAR_MXFP4_H
#define NCNN_MOE_LINEAR_MXFP4_H

#include "backends/vulkan/linear/core.h"
#include "kernels/ops.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cstring>

namespace ncnn {
namespace moe {

// Packs MXFP4 blocks, scales, and float/BF16 bias into one device-ready buffer.
// Caller validates segment sizes and float alignment of the bias offset.
inline void pack_mxfp4_weight_storage(Span<uint8_t> storage,
                                      size_t packed_segment_size, size_t scales_segment_size,
                                      Span<const uint8_t> blocks, Span<const uint8_t> scales,
                                      Span<const float> float_bias, Span<const uint16_t> bfloat16_bias) noexcept
{
    std::memcpy(storage.data(), blocks.data(), blocks.size());
    std::memset(storage.data() + blocks.size(), 0, packed_segment_size - blocks.size());
    uint8_t* scale_values = storage.data() + packed_segment_size;
    std::memcpy(scale_values, scales.data(), scales.size());
    std::memset(scale_values + scales.size(), 0, scales_segment_size - scales.size());

    const size_t bias_offset = packed_segment_size + scales_segment_size;
    float* bias_values = reinterpret_cast<float*>(storage.data() + bias_offset);
    if (!float_bias.empty())
        std::copy(float_bias.begin(), float_bias.end(), bias_values);
    else
        for (size_t index = 0; index < bfloat16_bias.size(); ++index)
            bias_values[index] = bfloat16_to_float(bfloat16_bias[index]);
    const size_t bias_size = (float_bias.size() + bfloat16_bias.size()) * sizeof(float);
    std::memset(storage.data() + bias_offset + bias_size, 0, storage.size() - bias_offset - bias_size);
}

class Mxfp4Linear_vulkan
{
public:
    ~Mxfp4Linear_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<Mxfp4Linear_vulkan> create(const TensorData& matrix, const TensorData* bias,
                                                                         uint32_t vulkan_device_index,
                                                                         const VulkanRuntimePtr& vulkan_runtime,
                                                                         uint64_t optimization_flags);
    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;
    NCNN_MOE_NODISCARD uint32_t input_columns() const noexcept;
    NCNN_MOE_NODISCARD uint32_t output_columns() const noexcept;

private:
    friend class Mxfp4Expert_vulkan;
    friend class VulkanExpertBackend;

    NCNN_MOE_NODISCARD static std::shared_ptr<Mxfp4Linear_vulkan> create_with_allocator(const TensorData& matrix,
                                                                                        const TensorData* bias,
                                                                                        uint32_t vulkan_device_index,
                                                                                        ncnn::VkAllocator* weight_allocator,
                                                                                        const VulkanRuntimePtr& vulkan_runtime,
                                                                                        uint64_t optimization_flags,
                                                                                        VkWeightBatch* upload_batch = nullptr,
                                                                                        std::shared_ptr<Mxfp4Linear_vulkan> result = {});
    class Implementation;

    Mxfp4Linear_vulkan();
    std::unique_ptr<Implementation> d;
};

struct Mxfp4DeviceMatrixView_vulkan
{
    uint32_t output_columns;
    uint32_t input_columns;
    uint64_t packed_size;
    uint64_t scales_size;
    size_t packed_offset;
    size_t scales_offset;
};

class Mxfp4Expert_vulkan
{
public:
    ~Mxfp4Expert_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<Mxfp4Expert_vulkan> create(const TensorData& gate_up,
                                                                         const TensorData* gate_up_bias,
                                                                         const TensorData& down,
                                                                         const TensorData* down_bias,
                                                                         float activation_limit,
                                                                         uint32_t vulkan_device_index,
                                                                         ExpertActivation activation,
                                                                         const VulkanRuntimePtr& vulkan_runtime,
                                                                         uint64_t optimization_flags);
    NCNN_MOE_NODISCARD static std::shared_ptr<Mxfp4Expert_vulkan> create_from_device_storage(const Mxfp4DeviceMatrixView_vulkan& gate_up,
                                                                                             const TensorData* gate_up_bias,
                                                                                             const Mxfp4DeviceMatrixView_vulkan& down,
                                                                                             const TensorData* down_bias,
                                                                                             float activation_limit,
                                                                                             uint32_t vulkan_device_index,
                                                                                             const ncnn::VkMat& storage,
                                                                                             ExpertActivation activation,
                                                                                             const VulkanRuntimePtr& vulkan_runtime,
                                                                                             uint64_t optimization_flags);
    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& input, ActivationBuffer& output) const;

private:
    friend class VulkanExpertBackend;

    void release_weights();

    // Caller owns scratch vectors and retains bound VkMats until submit.
    void record(const ncnn::VkMat& input, ncnn::VkMat& intermediate, ncnn::VkMat& output,
                ncnn::VkCompute& cmd, std::vector<ncnn::VkMat>& bindings,
                std::vector<ncnn::vk_constant_type>& constants) const;

    NCNN_MOE_NODISCARD static std::shared_ptr<Mxfp4Expert_vulkan> create_with_allocator(const TensorData& gate_up,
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
                                                                                        std::shared_ptr<Mxfp4Expert_vulkan> result = {});

    class Implementation;

    static bool init_pipelines(Implementation& impl, uint64_t optimization_flags, bool hold_lock);

    Mxfp4Expert_vulkan();
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LINEAR_MXFP4_H
