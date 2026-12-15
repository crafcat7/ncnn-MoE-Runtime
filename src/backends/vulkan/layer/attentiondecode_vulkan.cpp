#include "backends/vulkan/layer/attentiondecode_vulkan.h"

#include "kernels/vulkan/attention_gqa_matrix.comp.hex.h"
#include "kernels/vulkan/attention_gqa_reduce.comp.hex.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace ncnn {
namespace moe {

struct ShaderSmProperties
{
    ShaderSmProperties()
        : sType(static_cast<VkStructureType>(1000154001)), pNext(0), shaderSMCount(0), shaderWarpsPerSM(0)
    {
    }

    VkStructureType sType;
    void* pNext;
    uint32_t shaderSMCount;
    uint32_t shaderWarpsPerSM;
};

struct ShaderCoreProperties
{
    ShaderCoreProperties()
        : sType(static_cast<VkStructureType>(1000227000)), pNext(0), shaderCoreFeatures(0), activeComputeUnitCount(0)
    {
    }

    VkStructureType sType;
    void* pNext;
    VkFlags shaderCoreFeatures;
    uint32_t activeComputeUnitCount;
};

static bool has_extension(const ncnn::GpuInfo& info, const char* name)
{
    const std::vector<VkExtensionProperties>& extensions = info.deviceExtensionProperties();
    for (size_t i = 0; i < extensions.size(); ++i)
    {
        if (std::strcmp(extensions[i].extensionName, name) == 0)
            return true;
    }
    return false;
}

uint32_t query_attention_device_parallelism(const ncnn::GpuInfo& info)
{
    ShaderSmProperties sm;
    ShaderCoreProperties cores;

    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    if (has_extension(info, "VK_NV_shader_sm_builtins"))
    {
        sm.pNext = properties.pNext;
        properties.pNext = &sm;
    }
    if (has_extension(info, "VK_AMD_shader_core_properties2"))
    {
        cores.pNext = properties.pNext;
        properties.pNext = &cores;
    }
    if (properties.pNext && ncnn::vkGetPhysicalDeviceProperties2KHR)
        ncnn::vkGetPhysicalDeviceProperties2KHR(info.physicalDevice(), &properties);

    if (sm.shaderSMCount != 0)
        return sm.shaderSMCount;
    if (cores.activeComputeUnitCount != 0)
        return cores.activeComputeUnitCount;

    // Fallback scheduling target when core-count properties are unavailable.
    return 32;
}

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

AttentionDecodeCapabilities query_attention_decode_capabilities(const ncnn::GpuInfo& info)
{
    AttentionDecodeCapabilities capabilities;
    capabilities.device_parallelism = query_attention_device_parallelism(info);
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

bool AttentionDecodeVulkan::create(const std::shared_ptr<VulkanContext>& requested_context,
                                   const ncnn::Option& option,
                                   const AttentionDecodePlan& plan)
{
    context = requested_context;
    pipeline_plan = plan;

    ncnn::Option compile_opt = option;
    compile_opt.vulkan_device_index = context->device()->info.device_index();
    compile_opt.use_fp16_packed = false;
    compile_opt.use_fp16_storage = false;
    compile_opt.use_fp16_arithmetic = false;
    compile_opt.use_bf16_packed = false;
    compile_opt.use_bf16_storage = true;

    const uint64_t variant = static_cast<uint64_t>(plan.shape.head_dimension)
                             | (static_cast<uint64_t>(plan.query_tile) << 8)
                             | (static_cast<uint64_t>(plan.kv_tile) << 16)
                             | (static_cast<uint64_t>(plan.subgroup_size) << 24)
                             | (static_cast<uint64_t>(plan.workgroup_size) << 40)
                             | (static_cast<uint64_t>(plan.shape.kv_storage_bfloat16) << 56);

    std::vector<ncnn::vk_specialization_type> specs(4);
    specs[0].u32 = plan.query_tile;
    specs[1].u32 = plan.kv_tile;
    specs[2].u32 = plan.shape.head_dimension;
    specs[3].u32 = plan.shape.kv_storage_bfloat16 ? 1 : 0;

    if (!matrix_pipeline
        && !create_pipeline(context, attention_gqa_matrix_shader,
                            static_cast<int>(sizeof(attention_gqa_matrix_shader) - 1),
                            compile_opt, 0, variant, static_cast<int>(plan.workgroup_size),
                            matrix_pipeline, specs, static_cast<int>(plan.subgroup_size)))
        return false;

    compile_opt.use_bf16_storage = false;
    return reduce_pipeline
           || create_pipeline(context, attention_gqa_reduce_shader,
                              static_cast<int>(sizeof(attention_gqa_reduce_shader) - 1),
                              compile_opt, 0, 0, 128, reduce_pipeline);
}

bool AttentionDecodeVulkan::record(const AttentionDecodePlan& plan,
                                   const ncnn::VkMat& query,
                                   const ncnn::VkMat& key,
                                   const ncnn::VkMat& value,
                                   const ncnn::VkMat& sinks,
                                   bool attention_sink,
                                   float scale,
                                   ncnn::VkMat& output,
                                   ncnn::VkCompute& command,
                                   ncnn::VkAllocator* allocator,
                                   std::vector<ncnn::VkMat>& workspace) const
{
    const auto& shape = plan.shape;
    ncnn::VkMat partial;
    partial.create(static_cast<int>(plan.scratch_elements), sizeof(float), 1, allocator);
    output.create(static_cast<int>(static_cast<uint64_t>(shape.query_heads) * shape.head_dimension),
                  1, sizeof(float), 1, allocator);
    if (partial.empty() || output.empty())
        return false;
    workspace.push_back(partial);

    std::vector<ncnn::vk_constant_type> constants(11);
    constants[0].u32 = shape.head_dimension;
    constants[1].u32 = shape.kv_tokens;
    constants[2].u32 = shape.query_heads;
    constants[3].u32 = shape.kv_heads;
    constants[4].u32 = static_cast<uint32_t>(query.cstep);
    constants[5].u32 = static_cast<uint32_t>(key.cstep);
    constants[6].u32 = static_cast<uint32_t>(value.cstep);
    constants[7].u32 = attention_sink ? 1 : 0;
    constants[8].f = scale;
    constants[9].u32 = plan.split_count;
    constants[10].u32 = plan.split_tokens;

    ncnn::VkMat dispatch;
    dispatch.w = static_cast<int>(plan.split_count * plan.workgroup_size);
    dispatch.h = static_cast<int>(plan.query_groups);
    dispatch.c = static_cast<int>(shape.kv_heads);
    command.record_pipeline_readonly(matrix_pipeline.get(), {query, key, value, sinks, partial},
                                     {1, 1, 1, 1, 0}, constants, dispatch);

    constants.resize(3);
    constants[0].u32 = shape.head_dimension;
    constants[1].u32 = shape.query_heads;
    constants[2].u32 = plan.split_count;
    dispatch.w = static_cast<int>(shape.query_heads * 128);
    dispatch.h = 1;
    dispatch.c = 1;
    command.record_pipeline_readonly(reduce_pipeline.get(), {partial, output}, {1, 0}, constants, dispatch);
    return true;
}

} // namespace moe
} // namespace ncnn
