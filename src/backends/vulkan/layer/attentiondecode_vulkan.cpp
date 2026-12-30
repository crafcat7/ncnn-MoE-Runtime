#include "backends/vulkan/layer/attentiondecode_vulkan.h"

#include "kernels/vulkan/attention_gqa_matrix.comp.hex.h"
#include "kernels/vulkan/attention_gqa_reduce.comp.hex.h"

#include <algorithm>

namespace ncnn {
namespace moe {

static bool supports_matrix_shape(const ncnn::GpuInfo& info, uint32_t m, uint32_t n, uint32_t k)
{
    for (const auto& prop : info.queryCooperativeMatrixFlexibleDimensionsSubPropertiesNV())
    {
        if (prop.scope == VK_SCOPE_WORKGROUP_KHR && prop.workgroupInvocations == 256
            && prop.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR
            && prop.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR
            && prop.CType == VK_COMPONENT_TYPE_FLOAT32_KHR
            && prop.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
            && prop.MGranularity != 0 && prop.NGranularity != 0 && prop.KGranularity != 0
            && m % prop.MGranularity == 0 && n % prop.NGranularity == 0 && k % prop.KGranularity == 0)
            return true;
    }
    return false;
}

AttentionDecodeCapabilities query_attention_decode_capabilities(const VulkanContext& context)
{
    const auto& info = context.device()->info;
    AttentionDecodeCapabilities capabilities;
    capabilities.device_parallelism = context.device_parallelism();
    capabilities.max_workgroups_x = info.max_workgroup_count_x();
    capabilities.max_workgroups_y = info.max_workgroup_count_y();
    capabilities.max_workgroups_z = info.max_workgroup_count_z();
    capabilities.subgroup_size = info.subgroup_size();
    capabilities.bfloat16_matrix = info.support_VK_KHR_cooperative_matrix()
                                   && info.support_VK_KHR_shader_bfloat16()
                                   && info.support_bf16_storage()
                                   && info.support_bf16_cooperative_matrix();
    if (!capabilities.bfloat16_matrix || !info.support_VK_NV_cooperative_matrix2())
        return capabilities;

    const auto& features = info.queryCooperativeMatrix2FeaturesNV();
    const auto& props = info.queryCooperativeMatrix2PropertiesNV();
    capabilities.workgroup_matrix = features.cooperativeMatrixWorkgroupScope
                                    && features.cooperativeMatrixFlexibleDimensions
                                    && features.cooperativeMatrixReductions
                                    && features.cooperativeMatrixConversions
                                    && features.cooperativeMatrixPerElementOperations
                                    && features.cooperativeMatrixTensorAddressing
                                    && props.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize >= 256
                                    && props.cooperativeMatrixWorkgroupScopeReservedSharedMemory <= info.max_shared_memory_size()
                                    && info.max_workgroup_invocations() >= 256
                                    && info.max_workgroup_size_x() >= 256
                                    && (info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0;
    if (!capabilities.workgroup_matrix || !supports_matrix_shape(info, 32, 32, 32))
        return capabilities;

    for (uint32_t dim = 16; dim <= 128; dim += 16)
    {
        if (props.cooperativeMatrixFlexibleDimensionsMaxDimension >= std::max(32u, dim)
            && supports_matrix_shape(info, 32, 32, dim)
            && supports_matrix_shape(info, 32, dim, 32)
            && supports_matrix_shape(info, dim, 32, 32))
            capabilities.supported_head_dimensions |= 1u << (dim / 16 - 1);
    }
    return capabilities;
}

bool create_attention_decode(const std::shared_ptr<VulkanContext>& context,
                             const ncnn::Option& option, const AttentionDecodePlan& plan,
                             std::shared_ptr<ncnn::Pipeline>& matrix,
                             std::shared_ptr<ncnn::Pipeline>& reduce)
{
    ncnn::Option compile_opt = option;
    compile_opt.use_bf16_storage = true;

    const uint64_t variant = static_cast<uint64_t>(plan.shape.head_dimension)
                             | (static_cast<uint64_t>(plan.query_tile) << 8)
                             | (static_cast<uint64_t>(plan.kv_tile) << 16)
                             | (static_cast<uint64_t>(plan.subgroup_size) << 24)
                             | (static_cast<uint64_t>(plan.workgroup_size) << 40)
                             | (static_cast<uint64_t>(plan.shape.kv_storage_bfloat16) << 56);

    ncnn::vk_specialization_type specs[4] = {};
    specs[0].u32 = plan.query_tile;
    specs[1].u32 = plan.kv_tile;
    specs[2].u32 = plan.shape.head_dimension;
    specs[3].u32 = plan.shape.kv_storage_bfloat16 ? 1 : 0;

    return create_pipeline(context, attention_gqa_matrix_shader,
                           static_cast<int>(sizeof(attention_gqa_matrix_shader) - 1),
                           compile_opt, 0, variant, static_cast<int>(plan.workgroup_size),
                           matrix, specs, static_cast<int>(plan.subgroup_size))
           && create_pipeline(context, attention_gqa_reduce_shader,
                              static_cast<int>(sizeof(attention_gqa_reduce_shader) - 1),
                              option, 0, 0, 128, reduce);
}

} // namespace moe
} // namespace ncnn
