#include "backends/vulkan/core/context.h"

#include "backends/vulkan/core/kv_alloc.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/transfer.h"
#include "kernels/activationbuffer.h"
#include "kernels/iq_quants.h"
#include "kernels/vulkan/pack_half_probe.comp.hex.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <layer.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace ncnn {
namespace moe {

// ncnn's minimal Vulkan headers omit these vendor property structures.
struct ShaderSmProperties
{
    VkStructureType sType;
    void* pNext;
    uint32_t shaderSMCount;
    uint32_t shaderWarpsPerSM;
};

struct ShaderCoreProperties
{
    VkStructureType sType;
    void* pNext;
    VkFlags shaderCoreFeatures;
    uint32_t activeComputeUnitCount;
};

// Require a 16x16x16 subgroup tile with FP32 accumulation.
bool supports_cm16(const ncnn::GpuInfo& info, VkComponentTypeKHR type,
                   uint32_t shared_bytes) noexcept
{
    if (type == VK_COMPONENT_TYPE_BFLOAT16_KHR
        && (!info.support_bf16_storage() || !info.support_VK_KHR_shader_bfloat16() || !info.support_bf16_cooperative_matrix()))
        return false;
    if (!info.support_VK_KHR_cooperative_matrix() || !info.queryCooperativeMatrixFeatures().cooperativeMatrix
        || !supports_subgroup_32(info, 128)
        || !(info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_BASIC_BIT)
        || shared_bytes > info.max_shared_memory_size())
        return false;

    // Several tile shapes can have zero padding. Match the actual shader
    // instead of relying on the first equally sized candidate.
    for (const auto& m : info.queryCooperativeMatrixSubProperties())
    {
        if (m.scope == VK_SCOPE_SUBGROUP_KHR && m.MSize == 16 && m.NSize == 16 && m.KSize == 16
            && m.AType == type && m.BType == type && m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR
            && m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && !m.saturatingAccumulation)
            return true;
    }
    return false;
}

static uint32_t query_parallelism(const ncnn::GpuInfo& info)
{
    ShaderSmProperties sm = {static_cast<VkStructureType>(1000154001), nullptr, 0, 0};
    ShaderCoreProperties cores = {static_cast<VkStructureType>(1000227000), nullptr, 0, 0};
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    for (const auto& ext : info.deviceExtensionProperties())
    {
        if (std::strcmp(ext.extensionName, "VK_NV_shader_sm_builtins") == 0)
        {
            sm.pNext = props.pNext;
            props.pNext = &sm;
        }
        else if (std::strcmp(ext.extensionName, "VK_AMD_shader_core_properties2") == 0)
        {
            cores.pNext = props.pNext;
            props.pNext = &cores;
        }
    }
    if (props.pNext && ncnn::vkGetPhysicalDeviceProperties2KHR)
        ncnn::vkGetPhysicalDeviceProperties2KHR(info.physicalDevice(), &props);

    // Use a conservative scheduling target if the driver reports no count.
    const uint32_t count = std::max(sm.shaderSMCount, cores.activeComputeUnitCount);
    return count ? count : 32;
}

struct VulkanContext::RetiredCallbackNode
{
    VulkanContext::RetireFunc fn;
    void* userdata;
    RetiredCallbackNode* next;
};

struct RetiredLayerData
{
    ncnn::Layer* layer;
    ncnn::Option opt;
};

static void destroy_retired_pipeline(void* userdata)
{
    delete static_cast<std::shared_ptr<ncnn::Pipeline>*>(userdata);
}

static void destroy_retired_layer(void* userdata)
{
    RetiredLayerData* data = static_cast<RetiredLayerData*>(userdata);
    data->layer->destroy_pipeline(data->opt);
    delete data->layer;
    delete data;
}

static ncnn::Option source_act_opt(const ncnn::Option& opt, DType src_dtype)
{
    ncnn::Option src_opt = opt;
    if (src_dtype == DType::BFloat16)
    {
        src_opt.use_fp16_storage = false;
        src_opt.use_fp16_packed = false;
        src_opt.use_bf16_storage = true;
        src_opt.use_bf16_packed = true;
    }
    else if (src_dtype == DType::Float16)
    {
        src_opt.use_bf16_storage = false;
        src_opt.use_bf16_packed = false;
        src_opt.use_fp16_storage = true;
        src_opt.use_fp16_packed = true;
    }
    return src_opt;
}

bool prepare_staging_batch(ncnn::VkMat& buf, size_t rows, uint32_t cols,
                           ncnn::VkAllocator* alloc, size_t elem_size)
{
    buf.create(static_cast<int>(cols), static_cast<int>(rows), elem_size, alloc);
    if (!buf.empty())
        return buf.mapped_ptr() != nullptr;

    // VkMat::create() keeps the requested shape on allocation failure.
    buf.release();
    return false;
}

ncnn::VkMat aligned_row_view(const ncnn::VkMat& source,
                             size_t first_row, size_t rows,
                             ncnn::VkCompute& command,
                             const ncnn::Option& option,
                             const std::shared_ptr<VulkanContext>& context,
                             std::vector<ncnn::VkMat>& retained,
                             size_t reserve_size)
{
    // Storage descriptors may require stricter offset alignment than row byte stride.
    ncnn::VkMat view = row_view(source, first_row, rows);
    const size_t alignment = std::max<size_t>(4, context->device()->info.buffer_offset_alignment());
    if (view.empty() || view.buffer_offset() % alignment == 0)
        return view;
    if (view.buffer_offset() % 4 != 0 || view.buffer_capacity() % 4 != 0)
        return {};
    if (retained.capacity() == 0 && reserve_size != 0)
        retained.reserve(reserve_size);

    ncnn::VkMat aligned;
    command.record_clone(view, aligned, option);
    if (aligned.empty())
        return {};
    retained.push_back(aligned);
    return aligned;
}

bool record_row_copy(const ncnn::VkMat& source, ncnn::VkMat& destination,
                     ncnn::VkCompute& command, const ncnn::Option& option)
{
    if (source.empty() || destination.empty() || source.buffer_offset() % 4 != 0
        || destination.buffer_offset() % 4 != 0 || destination.buffer_capacity() % 4 != 0)
        return false;

    // Bind blob_vkallocator to destination.allocator so record_clone writes in place.
    ncnn::Option copy_opt = option;
    copy_opt.blob_vkallocator = destination.allocator;
    const VkBuffer buffer = destination.buffer();
    const size_t offset = destination.buffer_offset();
    command.record_clone(source, destination, copy_opt);
    return !destination.empty() && destination.buffer() == buffer && destination.buffer_offset() == offset;
}

bool record_mapped_upload(ncnn::VkMat& staging, ncnn::VkMat& dst,
                          ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    cmd.record_clone(bind_host_in(staging), dst, opt);
    return !dst.empty();
}

bool record_mapped_act_upload(ncnn::VkMat& staging, ncnn::VkMat& dst,
                              ncnn::VkCompute& cmd, ncnn::VulkanDevice* device,
                              const ncnn::Option& opt, DType src_dtype)
{
    bind_host_in(staging);

    if (activation_variant(opt) == 0)
    {
        if (src_dtype == DType::Float32)
        {
            device->convert_packing(staging, dst, 1, 1, cmd, opt);
            return !dst.empty();
        }

        const ncnn::Option src_opt = source_act_opt(opt, src_dtype);
        const int dst_pack = staging.h % 4 == 0 ? 4 : 1;
        device->convert_packing(staging, dst, dst_pack, 1, cmd, src_opt);
        return !dst.empty();
    }

    const int cast_type = opt.use_bf16_storage ? 5 : 2;
    const ncnn::Option src_opt = source_act_opt(opt, src_dtype);
    device->convert_packing(staging, dst, 1, cast_type, cmd, src_opt);
    return !dst.empty();
}

bool fill_staging_upload(const ActivationBuffer& input, ncnn::VkMat& staging,
                         ncnn::VkAllocator* alloc)
{
    const size_t elem_size = input.element_size();
    if (!prepare_staging_batch(staging, input.rows(), input.columns(), alloc, elem_size))
        return false;

    const auto bytes = input.bytes();
    std::memcpy(staging.mapped_ptr(), bytes.data(), bytes.size());

    bind_host_in(staging);
    return true;
}

bool fill_staging_values(const void* src, size_t count, size_t elem_size,
                         ncnn::VkMat& staging, ncnn::VkAllocator* alloc)
{
    if (!prepare_staging_batch(staging, 1, static_cast<uint32_t>(count), alloc, elem_size))
        return false;

    std::memcpy(staging.mapped_ptr(), src, count * elem_size);

    bind_host_in(staging);
    return true;
}

bool record_prepared_staging_upload(const ncnn::VkMat& staging, size_t rows,
                                    ncnn::VkMat& dst, ncnn::VkCompute& cmd,
                                    ncnn::VulkanDevice* device, const ncnn::Option& opt,
                                    DType src_dtype)
{
    const int packed_rows = static_cast<int>(rows);
    const int dst_pack = packed_rows % 4 == 0 && (opt.use_packing_layout || packed_rows <= 4) ? 4 : 1;

    int cast_type = src_dtype == DType::Float32 ? 0 : 1;
    if (opt.use_bf16_storage || opt.use_bf16_packed)
        cast_type = 5;
    else if (opt.use_fp16_storage || opt.use_fp16_packed)
        cast_type = 2;
    else if (device->info.type() != 0)
        cast_type = 1;

    const ncnn::Option src_opt = source_act_opt(opt, src_dtype);
    device->convert_packing(staging, dst, dst_pack, cast_type, cmd, src_opt);
    return !dst.empty();
}

bool record_staging_download(const ncnn::VkMat& src, size_t rows, uint32_t cols,
                             ncnn::VkMat& staging, ncnn::VkCompute& cmd,
                             ncnn::VulkanDevice* device, const ncnn::Option& opt,
                             DType dst_dtype)
{
    const size_t dst_elem_size = dst_dtype == DType::Float32 ? sizeof(float) : sizeof(uint16_t);
    const bool direct_fp32 = activation_variant(opt) == 0
                             && dst_dtype == DType::Float32
                             && src.dims == 2
                             && src.w == static_cast<int>(cols)
                             && src.h == static_cast<int>(rows)
                             && src.elempack == 1
                             && src.elemsize == sizeof(float);

    ncnn::Option staging_opt = opt;
    staging_opt.blob_vkallocator = staging.allocator;
    staging_opt.workspace_vkallocator = staging.allocator;
    staging_opt.staging_vkallocator = staging.allocator;

    if (direct_fp32)
    {
        cmd.record_clone(src, staging, staging_opt);
        return !staging.empty();
    }

    staging.create(static_cast<int>(cols), static_cast<int>(rows), dst_elem_size, staging.allocator);
    if (staging.empty() || !staging.mapped_ptr())
        return false;

    const int cast_type = dst_dtype == DType::Float32 ? 1 : (dst_dtype == DType::Float16 ? 2 : 5);
    device->convert_packing(src, staging, 1, cast_type, cmd, staging_opt);
    return !staging.empty();
}

bool copy_staging_to_cpu_batch(ncnn::VkMat& staging, ActivationBuffer& output)
{
    const size_t elem_size = output.element_size();
    if (staging.empty() || !staging.allocator || !staging.data || elem_size == 0
        || staging.elemsize != elem_size || staging.w <= 0 || staging.h <= 0
        || output.columns() != static_cast<uint32_t>(staging.w)
        || output.rows() != static_cast<size_t>(staging.h))
        return false;

    staging.allocator->invalidate(staging.data);

    const ncnn::Mat mapped = staging.mapped();
    const size_t row_bytes = static_cast<size_t>(output.columns()) * elem_size;
    if (mapped.empty() || !mapped.data || output.bytes().size() != row_bytes * output.rows())
        return false;

    std::memcpy(output.mutable_bytes().data(), mapped.data, row_bytes * output.rows());

    staging.data->access_flags = VK_ACCESS_HOST_READ_BIT;
    staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    return true;
}

bool copy_staging_to_cpu_batches(ncnn::VkMat& staging,
                                 Span<const ActivationBuffer*> inputs,
                                 Span<ActivationBuffer*> outputs,
                                 uint32_t cols)
{
    if (inputs.empty() || inputs.size() != outputs.size() || cols == 0
        || staging.empty() || !staging.allocator || !staging.data || !outputs.front())
    {
        return false;
    }

    const DType dst_dtype = outputs.front()->dtype();
    const size_t elem_size = outputs.front()->element_size();
    if (elem_size == 0 || static_cast<size_t>(cols) > std::numeric_limits<size_t>::max() / elem_size)
        return false;

    const size_t row_bytes = static_cast<size_t>(cols) * elem_size;
    size_t total_rows = 0;

    for (size_t i = 0; i < inputs.size(); ++i)
    {
        const ActivationBuffer* in = inputs[i];
        ActivationBuffer* out = outputs[i];
        if (!in || !out || in->rows() == 0 || out->dtype() != dst_dtype
            || in->rows() > std::numeric_limits<size_t>::max() / row_bytes
            || total_rows > std::numeric_limits<size_t>::max() - in->rows())
        {
            return false;
        }

        // Reject duplicate outputs and cross-index input/output aliasing before mutating outputs.
        for (size_t j = 0; j < i; ++j)
            if (out == outputs[j])
                return false;

        for (size_t j = 0; j < inputs.size(); ++j)
            if (j != i && out == inputs[j])
                return false;

        total_rows += in->rows();
    }

    if (total_rows > static_cast<size_t>(std::numeric_limits<int>::max())
        || cols > static_cast<uint32_t>(std::numeric_limits<int>::max())
        || staging.dims != 2
        || staging.w != static_cast<int>(cols)
        || staging.h != static_cast<int>(total_rows)
        || staging.elemsize != elem_size
        || staging.elempack != 1)
    {
        return false;
    }

    staging.allocator->invalidate(staging.data);
    const ncnn::Mat mapped = staging.mapped();

    for (size_t i = 0; i < outputs.size(); ++i)
        outputs[i]->reset(inputs[i]->rows(), cols, false);

    const auto* src = static_cast<const uint8_t*>(mapped.data);
    size_t row_offset = 0;
    for (size_t i = 0; i < outputs.size(); ++i)
    {
        ActivationBuffer& out = *outputs[i];
        const size_t bytes = out.rows() * row_bytes;
        std::memcpy(out.mutable_bytes().data(), src + row_offset * row_bytes, bytes);
        row_offset += out.rows();
    }

    staging.data->access_flags = VK_ACCESS_HOST_READ_BIT;
    staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    return true;
}

bool prepare_float_upload(const TensorData& src, ncnn::Mat& dst)
{
    const size_t count = src.element_count();
    if (count == 0 || count > static_cast<size_t>(std::numeric_limits<int>::max()))
        return false;

    dst.create(static_cast<int>(count), sizeof(float));
    if (dst.empty())
        return false;

    float* out = static_cast<float*>(dst.data);
    if (src.dtype == DType::Float32)
    {
        const auto vals = src.float32_values();
        if (vals.size() != count)
            return false;
        std::copy(vals.begin(), vals.end(), out);
        return true;
    }

    if (src.dtype == DType::BFloat16)
    {
        const auto vals = src.bfloat16_values();
        if (vals.size() != count)
            return false;
        for (size_t i = 0; i < count; ++i)
            out[i] = ncnn::bfloat16_to_float32(vals[i]);
        return true;
    }

    return false;
}

void record_pipeline(ncnn::VkCompute& cmd,
                     const ncnn::Pipeline* pipeline,
                     std::initializer_list<ncnn::VkMat> values,
                     std::initializer_list<unsigned char> flags,
                     Span<const ncnn::vk_constant_type> constants,
                     int w, int h, int c)
{
    ncnn::VkMat dispatcher;
    dispatcher.w = w;
    dispatcher.h = h;
    dispatcher.c = c;
    cmd.record_pipeline_readonly(pipeline, values.begin(), static_cast<int>(values.size()),
                                 flags.begin(), static_cast<int>(flags.size()),
                                 constants.data(), static_cast<int>(constants.size()), dispatcher);
}

int wait_cmd(ncnn::VkCompute& cmd, const ncnn::VulkanDevice* probe_device,
             VkQueue borrowed_queue)
{
    // ncnn collapses fence wait errors to -1; retry until completion or confirmed device loss.
    for (;;)
    {
        const int ret = cmd.wait();
        if (ret == 0)
            return 0;

        VkResult probe = VK_SUCCESS;
        if (borrowed_queue)
        {
            probe = vkQueueWaitIdle(borrowed_queue);
        }
        else if (probe_device)
        {
            const uint32_t family = probe_device->info.compute_queue_family_index();
            const VkQueue queue = probe_device->acquire_queue(family);
            if (queue)
            {
                probe = vkQueueWaitIdle(queue);
                probe_device->reclaim_queue(family, queue);
            }
        }

        if (probe == VK_ERROR_DEVICE_LOST)
            return ret;

        sleep_ms(1);
    }
}

int submit_wait(ncnn::VkCompute& cmd, const ncnn::VulkanDevice* probe_device)
{
    const int ret = cmd.submit();
    return ret == 0 ? wait_cmd(cmd, probe_device) : ret;
}

void drain_queue_family(const ncnn::VulkanDevice* device, uint32_t family,
                        Span<VkQueue> queues) noexcept
{
    for (VkQueue& q : queues)
    {
        while (!(q = device->acquire_queue(family)))
            sleep_ms(1);
    }

    for (VkQueue q : queues)
    {
        for (VkResult res = vkQueueWaitIdle(q);
             res != VK_SUCCESS && res != VK_ERROR_DEVICE_LOST;
             res = vkQueueWaitIdle(q))
        {
            sleep_ms(1);
        }
    }

    for (VkQueue& q : queues)
    {
        device->reclaim_queue(family, q);
        q = VK_NULL_HANDLE;
    }
}

std::string prefix_shader(const char* src, int len, const char* defines)
{
    const char* line = static_cast<const char*>(std::memchr(src, '\n', len));
    if (!line)
        return {};
    const size_t header = line + 1 - src;
    std::string out;
    out.reserve(len + std::strlen(defines));
    out.append(src, header);
    out.append(defines);
    out.append(src + header, len - header);
    return out;
}

bool create_pipeline(const std::shared_ptr<VulkanContext>& ctx,
                     const char* src,
                     int len,
                     const ncnn::Option& opt,
                     uint64_t shader_variant,
                     uint64_t pipe_variant,
                     int lx,
                     std::shared_ptr<ncnn::Pipeline>& dst,
                     Span<const ncnn::vk_specialization_type> params,
                     int subgroup_size,
                     int ly,
                     int lz,
                     bool lock_create)
{
    dst = ctx->find_pipeline(src, pipe_variant);
    if (dst)
        return true;

    const auto spirv = ctx->shader_binary(src, len, opt, shader_variant);
    if (!spirv || spirv->empty())
        return false;

    std::unique_ptr<ncnn::Pipeline> pipe(new ncnn::Pipeline(ctx->device()));
    if (subgroup_size > 0)
        pipe->set_subgroup_size(subgroup_size);
    pipe->set_local_size_xyz(lx, ly, lz);
    std::vector<ncnn::vk_specialization_type> specs;
    if (!params.empty())
        specs.assign(params.begin(), params.end());

    if (lock_create)
    {
        Mutex& cmd_mutex = ctx->command_mutex();
        cmd_mutex.lock();
        try
        {
            dst = ctx->find_pipeline(src, pipe_variant);
            if (dst)
            {
                cmd_mutex.unlock();
                return true;
            }
            if (pipe->create(spirv->data(), spirv->size() * sizeof(uint32_t), specs) != 0)
            {
                cmd_mutex.unlock();
                return false;
            }
        }
        catch (...)
        {
            cmd_mutex.unlock();
            throw;
        }
        cmd_mutex.unlock();
    }
    else
    {
        if (pipe->create(spirv->data(), spirv->size() * sizeof(uint32_t), specs) != 0)
            return false;
    }

    dst = ctx->cache_pipeline(src, pipe_variant, std::shared_ptr<ncnn::Pipeline>(pipe.release()));
    return true;
}

bool create_pipeline_prefixed(const std::shared_ptr<VulkanContext>& ctx,
                              const char* base_src,
                              int base_len,
                              const char* defines,
                              const ncnn::Option& opt,
                              uint64_t pipe_variant,
                              int lx,
                              std::shared_ptr<ncnn::Pipeline>& dst,
                              Span<const ncnn::vk_specialization_type> params,
                              int subgroup_size,
                              int ly,
                              int lz)
{
    dst = ctx->find_pipeline(base_src, pipe_variant);
    if (dst)
        return true;

    const std::string prefixed = prefix_shader(base_src, base_len, defines);
    if (prefixed.empty())
        return false;

    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(prefixed.c_str(), static_cast<int>(prefixed.size()), opt, spirv) != 0
        || spirv.empty())
    {
        return false;
    }

    std::unique_ptr<ncnn::Pipeline> pipe(new ncnn::Pipeline(ctx->device()));
    if (subgroup_size > 0)
        pipe->set_subgroup_size(subgroup_size);
    pipe->set_local_size_xyz(lx, ly, lz);
    std::vector<ncnn::vk_specialization_type> specs;
    if (!params.empty())
        specs.assign(params.begin(), params.end());

    if (pipe->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs) != 0)
        return false;

    dst = ctx->cache_pipeline(base_src, pipe_variant, std::shared_ptr<ncnn::Pipeline>(pipe.release()));
    return true;
}

std::shared_ptr<ncnn::Layer> own_vk_layer(const std::shared_ptr<VulkanContext>& ctx,
                                          ncnn::Layer* layer,
                                          const ncnn::Option& opt)
{
    if (!layer)
        return {};
    std::shared_ptr<VulkanContext> owner = ctx;
    return std::shared_ptr<ncnn::Layer>(layer, [owner, opt](ncnn::Layer* l) mutable {
        try
        {
            RetiredLayerData* data = new RetiredLayerData{l, opt};
            owner->retire(&destroy_retired_layer, data);
        }
        catch (...)
        {
            l->destroy_pipeline(opt);
            delete l;
        }
        owner.reset();
    });
}

void compute_yarn_inv_freq(uint32_t rope_dim, uint32_t active_dim, float theta,
                           float scale, float ntk_alpha, float ntk_beta,
                           uint32_t orig_ctx, float* out) noexcept
{
    const uint32_t half = rope_dim / 2;
    const uint32_t active_half = (active_dim > 0 && active_dim < rope_dim) ? (active_dim / 2) : half;
    const bool yarn = scale > 1.0f && orig_ctx > 0;

    float low = 0.0f;
    float high = 0.0f;
    if (yarn)
    {
        const float two_pi = 2.0f * 3.14159265358979323846f;
        const float log_theta = std::log(theta);
        low = std::floor(static_cast<float>(rope_dim)
                         * std::log(static_cast<float>(orig_ctx) / (ntk_beta * two_pi))
                         / (2.0f * log_theta));
        high = std::ceil(static_cast<float>(rope_dim)
                         * std::log(static_cast<float>(orig_ctx) / (ntk_alpha * two_pi))
                         / (2.0f * log_theta));
        low = std::max(low, 0.0f);
        high = std::min(high, static_cast<float>(rope_dim - 1));
        if (low == high)
            high += 0.001f;
    }

    for (uint32_t i = 0; i < half; ++i)
    {
        if (i >= active_half)
        {
            out[i] = 0.0f;
            continue;
        }

        const float exponent = static_cast<float>(2 * i) / static_cast<float>(rope_dim);
        const float freq_extra = 1.0f / std::pow(theta, exponent);
        if (!yarn)
        {
            out[i] = freq_extra;
            continue;
        }

        const float freq_inter = freq_extra / scale;
        const float linear = (static_cast<float>(i) - low) / (high - low);
        const float ramp = clamp_f32(linear, 0.0f, 1.0f);
        out[i] = freq_inter * ramp + freq_extra * (1.0f - ramp);
    }
}

// --- VkTransferLease / VulkanContext -----------------------------------------

VkTransferLease::VkTransferLease(VkTransferSlot& slot)
    : transfer_slot(&slot)
{
}

VkTransferLease::~VkTransferLease()
{
    release();
}

VkTransferLease::VkTransferLease(VkTransferLease&& other) noexcept
    : transfer_slot(other.transfer_slot)
{
    other.transfer_slot = 0;
}

VkTransferLease& VkTransferLease::operator=(VkTransferLease&& other) noexcept
{
    if (this != &other)
    {
        release();
        transfer_slot = other.transfer_slot;
        other.transfer_slot = 0;
    }
    return *this;
}

void VkTransferLease::release() noexcept
{
    if (transfer_slot)
    {
        transfer_slot->in_use.store(0);
        transfer_slot = 0;
    }
}

VulkanContext::VulkanContext(ncnn::VulkanDevice* device, VulkanRuntimePtr _runtime, uint64_t opt_flags)
    : vkdev(device),
      parallelism(query_parallelism(device->info)),
      vulkan_runtime(std::move(_runtime)),
      flags(opt_flags)
{
    next_transfer_slot.init(0);
    retired_head.init(0);
    try
    {
        weight_transfer_pool = std::unique_ptr<VkTransferPool>(new VkTransferPool(device));
        graph_allocator = std::unique_ptr<VkGraphAllocator>(new VkGraphAllocator(device));
        kv_alloc = std::unique_ptr<VkKvAllocator>(new VkKvAllocator(device));
        staging_alloc = device->acquire_staging_allocator();

        for (VkTransferSlot& slot : transfer_slots)
            slot.staging_allocator = device->acquire_staging_allocator();
        for (VkTransferSlot& slot : transfer_slots)
            slot.command = new ncnn::VkCompute(device);
        load_iq_grids();
    }
    catch (...)
    {
        release_resources();
        throw;
    }
}

VulkanContext::~VulkanContext()
{
    command_lock.lock();
    release_resources();
    command_lock.unlock();
}

void VulkanContext::release_resources() noexcept
{
    // Destroy commands before tensors, and tensors before their allocators.
    host_offload_pool.reset();
    ordered_commands.clear();
    weight_transfer_pool.reset();

    for (VkTransferSlot& slot : transfer_slots)
    {
        delete slot.command;
        slot.command = nullptr;
    }

    // Destroy deferred resources and cached pipelines before releasing allocators.
    drain_retired();
    pipeline_cache_mutex.lock();
    pipelines.clear();
    pipeline_cache_mutex.unlock();

    for (VkTransferSlot& slot : transfer_slots)
    {
        slot.upload.release();
        slot.download.release();
        slot.expert_slots.release();
        slot.expert_row_offsets.release();
        slot.route_offsets.release();
        slot.route_rows.release();
        slot.route_weights.release();
        slot.zero_mask.release();
        slot.attention_cache_key.release();
        slot.attention_cache_value.release();
    }

    for (VkTransferSlot& slot : transfer_slots)
    {
        if (slot.staging_allocator)
        {
            vkdev->reclaim_staging_allocator(slot.staging_allocator);
            slot.staging_allocator = nullptr;
        }
    }

    mask_staging.release();
    if (staging_alloc)
    {
        vkdev->reclaim_staging_allocator(staging_alloc);
        staging_alloc = nullptr;
    }

    cm2_scratch_buffer.release();
    bf16_weight_scratch_buffer.release();
    bf16_weight_alloc.reset();
    iq_grid_buffer.release();
    kv_alloc.reset();
    graph_allocator.reset();
}

// One-time lazy upload of the IQ1/IQ2/IQ3 grid codebooks packed from iq_quants.h.
static uint32_t pack_iq1s_entry(uint64_t grid_entry) noexcept
{
    uint32_t packed = 0;
    for (uint32_t j = 0; j < 8; ++j)
        packed |= static_cast<uint32_t>((grid_entry >> (j * 8)) & 3u) << (j * 2);
    return packed;
}

static void write_u64_words(uint32_t* dst, const uint64_t* src, size_t count) noexcept
{
    for (size_t i = 0; i < count; ++i)
    {
        dst[i * 2] = static_cast<uint32_t>(src[i]);
        dst[i * 2 + 1] = static_cast<uint32_t>(src[i] >> 32);
    }
}

void VulkanContext::load_iq_grids() noexcept
{
    try
    {
        const size_t total_words = 5376;
        if (!kv_alloc || !staging_alloc)
            return;

        ncnn::Mat host(static_cast<int>(total_words), sizeof(uint32_t));
        if (host.empty())
            return;
        uint32_t* words = static_cast<uint32_t*>(host.data);
        for (size_t i = 0; i < 1024; ++i)
            words[i] = pack_iq1s_entry(iq1s_grid[i * 2]) | (pack_iq1s_entry(iq1s_grid[i * 2 + 1]) << 16);
        write_u64_words(words + 1024, iq2xxs_grid, 256);
        write_u64_words(words + 1536, iq2xs_grid, 512);
        write_u64_words(words + 2560, iq2s_grid, 1024);
        std::memcpy(words + 4608, iq3xxs_grid, 256 * sizeof(uint32_t));
        std::memcpy(words + 4864, iq3s_grid, 512 * sizeof(uint32_t));

        ncnn::Option opt = make_vk_opt(*this);
        opt.blob_vkallocator = kv_alloc.get();
        opt.workspace_vkallocator = kv_alloc.get();
        opt.staging_vkallocator = staging_alloc;

        ncnn::VkMat uploaded;
        // The pool uses concurrent buffers when queue families differ.
        // A compute-queue copy needs no ownership release or acquire.
        ncnn::VkCompute transfer(vkdev);
        transfer.record_clone(host, uploaded, opt);
        if (uploaded.empty() || transfer.submit_and_wait() != 0)
        {
            uploaded.release();
            return;
        }
        iq_grid_buffer = uploaded;
        rearm_read(iq_grid_buffer);
    }
    catch (...)
    {
        iq_grid_buffer.release();
    }
}

uint32_t VulkanContext::arithmetic()
{
    if (arithmetic_flags >= 0)
        return static_cast<uint32_t>(arithmetic_flags);

    arithmetic_flags = 0;
    const int count = 128;
    if (!supports_workgroup(vkdev->info, count))
        return 0;
    const ncnn::Option opt = make_vk_opt(*this);
    const auto code = shader_binary(pack_half_probe_shader, sizeof(pack_half_probe_shader) - 1, opt, 0);
    if (!code || code->empty())
        return 0;
    ncnn::Pipeline pipeline(vkdev);
    pipeline.set_local_size_xyz(count, 1, 1);
    if (pipeline.create(code->data(), code->size() * sizeof(uint32_t), {}) != 0)
        return 0;

    ncnn::VkMat result(count, sizeof(uint32_t), blob_allocator());
    if (result.empty())
        return 0;
    ncnn::Mat host;
    ncnn::VkCompute cmd(vkdev);
    record_pipeline(cmd, &pipeline, {result}, {0}, {}, count);
    cmd.record_clone(result, host, opt);
    if (submit_wait(cmd, vkdev) != 0 || host.empty())
        return 0;
    const uint32_t* flags = static_cast<const uint32_t*>(host.data);
    uint32_t common = flags[0];
    for (int i = 1; i < count; ++i)
    {
        if ((common >> 1) != (flags[i] >> 1))
            common &= 1u;
        common &= flags[i];
    }
    arithmetic_flags = static_cast<int>(common);
    return common;
}

ncnn::VkMat VulkanContext::cm2_scratch(ncnn::VkCompute& command, int w, int h, size_t elemsize)
{
    const uint64_t elements = h > 0 ? static_cast<uint64_t>(w) * static_cast<uint64_t>(h)
                                    : static_cast<uint64_t>(w);
    const uint64_t bytes = elements * elemsize;
    if (elements > static_cast<uint64_t>(std::numeric_limits<int>::max())
        || bytes > static_cast<uint64_t>(std::numeric_limits<int>::max()))
    {
        return {};
    }

    if (cm2_scratch_buffer.empty() || cm2_scratch_buffer.buffer_capacity() < bytes)
    {
        ncnn::VkMat next(static_cast<int>(bytes), sizeof(uint8_t), 1, kv_alloc.get());
        if (next.empty())
            return {};
        cm2_scratch_buffer = next;
    }

    // A later projection can grow the scratch before this command is submitted.
    // Descriptors reference the original allocation until the fence signals.
    command.retain_buffer(cm2_scratch_buffer);
    ncnn::VkMat view = cm2_scratch_buffer;
    view.dims = h > 0 ? 2 : 1;
    view.w = w;
    view.h = h > 0 ? h : 1;
    view.d = 1;
    view.c = 1;
    view.elemsize = elemsize;
    view.elempack = 1;
    view.cstep = static_cast<size_t>(elements);
#if NCNN_BATCH
    view.n = 1;
    view.nstep = static_cast<size_t>(elements);
#endif
    return view;
}

ncnn::VkMat VulkanContext::bf16_weight_scratch(uint64_t bytes)
{
    // One fixed allocation serves every decoded dense projection: a projection
    // larger than the scratch keeps the scalar path, and the buffer never grows
    // or gets freed mid-session (releasing a buffer the command buffer references
    // produced VK_ERROR_DEVICE_LOST, and freeing/reallocating the block between
    // generations collapsed Q4 prefill on the 16 GB card).
    const uint64_t kScratchBytes = bf16_weight_scratch_capacity();
    if (bytes == 0 || bytes > kScratchBytes)
        return {};
    if (bf16_weight_scratch_buffer.empty())
    {
        bf16_weight_alloc.reset(new VkWeightAllocator(device(), kScratchBytes));
        bf16_weight_scratch_buffer.create(static_cast<int>(kScratchBytes), sizeof(uint8_t), 1,
                                          bf16_weight_alloc.get());
        if (bf16_weight_scratch_buffer.empty())
        {
            bf16_weight_alloc.reset();
            return {};
        }
    }
    ncnn::VkMat view = bf16_weight_scratch_buffer;
    view.dims = 1;
    view.w = static_cast<int>(bytes / sizeof(uint32_t));
    view.h = 1;
    view.d = 1;
    view.c = 1;
    view.elemsize = sizeof(uint32_t);
    view.elempack = 1;
    view.cstep = static_cast<size_t>(view.w);
#if NCNN_BATCH
    view.n = 1;
    view.nstep = static_cast<size_t>(view.w);
#endif
    return view;
}

ncnn::VkAllocator* VulkanContext::state_allocator() const noexcept
{
    return flags & OptimizationVulkanPackedSubmission ? graph_allocator->state_allocator() : blob_allocator();
}

std::shared_ptr<VulkanContext> VulkanContext::find(uint32_t requested_device,
                                                   const VulkanRuntimePtr& runtime,
                                                   uint64_t opt_flags)
{
    if (!runtime)
        return {};

    const uint32_t device_index = requested_device == automatic_vulkan_device_index
                                      ? static_cast<uint32_t>(ncnn::get_default_gpu_index())
                                      : requested_device;

    const VulkanContextKey key{device_index, opt_flags};

    runtime->ctx_mutex.lock();
    std::unordered_map<VulkanContextKey, std::weak_ptr<VulkanContext>, VulkanContextKeyHash>::const_iterator it = runtime->contexts.find(key);
    std::shared_ptr<VulkanContext> found = it == runtime->contexts.end() ? std::shared_ptr<VulkanContext>() : it->second.lock();
    runtime->ctx_mutex.unlock();
    return found;
}

std::shared_ptr<VulkanContext> VulkanContext::acquire(uint32_t requested_device,
                                                      const VulkanRuntimePtr& runtime,
                                                      uint64_t opt_flags)
{
    if (!runtime)
        return {};

    int32_t init = runtime->init_state.load();
    if (init == 0)
    {
        runtime->init_mutex.lock();
        init = runtime->init_state.load();
        if (init == 0)
        {
#if defined(__APPLE__) && defined(NCNN_MOE_MOLTENVK_LIBRARY_PATH)
            const bool ready = ncnn::create_gpu_instance(NCNN_MOE_MOLTENVK_LIBRARY_PATH) == 0 && ncnn::get_gpu_count() > 0;
#else
            const bool ready = ncnn::create_gpu_instance() == 0 && ncnn::get_gpu_count() > 0;
#endif
            init = ready ? 1 : -1;
            runtime->init_state.store(init);
        }
        runtime->init_mutex.unlock();
    }

    if (init != 1)
        return {};

    const uint32_t device_index = requested_device == automatic_vulkan_device_index
                                      ? static_cast<uint32_t>(ncnn::get_default_gpu_index())
                                      : requested_device;
    if (device_index >= static_cast<uint32_t>(ncnn::get_gpu_count()))
        return {};

    ncnn::VulkanDevice* device = ncnn::get_gpu_device(static_cast<int>(device_index));
    if (!device)
        return {};

    const VulkanContextKey key{device_index, opt_flags};
    runtime->ctx_mutex.lock();
    std::shared_ptr<VulkanContext> ctx;
    try
    {
        std::unordered_map<VulkanContextKey, std::weak_ptr<VulkanContext>, VulkanContextKeyHash>::iterator it = runtime->contexts.find(key);
        if (it != runtime->contexts.end())
        {
            std::shared_ptr<VulkanContext> existing = it->second.lock();
            if (existing)
            {
                runtime->ctx_mutex.unlock();
                return existing;
            }
            runtime->contexts.erase(it);
        }

        ctx = std::shared_ptr<VulkanContext>(new VulkanContext(device, runtime, opt_flags));
        runtime->contexts.emplace(key, ctx);
    }
    catch (...)
    {
        runtime->ctx_mutex.unlock();
        throw;
    }
    runtime->ctx_mutex.unlock();
    return ctx;
}

std::shared_ptr<const std::vector<uint32_t>> VulkanContext::shader_binary(const char* src,
                                                                          int len,
                                                                          const ncnn::Option& opt,
                                                                          uint64_t variant)
{
    const ShaderKey key{src, variant};
    pipeline_cache_mutex.lock();
    std::shared_ptr<const std::vector<uint32_t>> result;
    try
    {
        std::unordered_map<ShaderKey, std::shared_ptr<const std::vector<uint32_t>>, ShaderKeyHash>::const_iterator it = shader_binaries.find(key);
        if (it != shader_binaries.end())
        {
            result = it->second;
            pipeline_cache_mutex.unlock();
            return result;
        }

        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(src, len, opt, spirv) != 0 || spirv.empty())
        {
            result = std::make_shared<const std::vector<uint32_t>>();
            shader_binaries.emplace(key, result);
            pipeline_cache_mutex.unlock();
            return result;
        }

        result = std::make_shared<const std::vector<uint32_t>>(std::move(spirv));
        shader_binaries.emplace(key, result);
    }
    catch (...)
    {
        pipeline_cache_mutex.unlock();
        throw;
    }
    pipeline_cache_mutex.unlock();
    return result;
}

std::shared_ptr<ncnn::Pipeline> VulkanContext::find_pipeline(const char* src, uint64_t variant) const
{
    const ShaderKey key{src, variant};

    pipeline_cache_mutex.lock();
    std::shared_ptr<ncnn::Pipeline> found;
    try
    {
        std::unordered_map<ShaderKey, std::shared_ptr<ncnn::Pipeline>, ShaderKeyHash>::const_iterator it = pipelines.find(key);
        found = it == pipelines.end() ? std::shared_ptr<ncnn::Pipeline>() : it->second;
    }
    catch (...)
    {
        pipeline_cache_mutex.unlock();
        throw;
    }
    pipeline_cache_mutex.unlock();
    return found;
}

std::shared_ptr<ncnn::Pipeline> VulkanContext::cache_pipeline(const char* src, uint64_t variant,
                                                              std::shared_ptr<ncnn::Pipeline> pipe)
{
    std::shared_ptr<ncnn::Pipeline> out;
    pipeline_cache_mutex.lock();
    try
    {
        const ShaderKey key{src, variant};
        std::unordered_map<ShaderKey, std::shared_ptr<ncnn::Pipeline>, ShaderKeyHash>::iterator existing = pipelines.find(key);
        if (existing != pipelines.end())
        {
            out = existing->second;
        }
        else
        {
            std::pair<std::unordered_map<ShaderKey, std::shared_ptr<ncnn::Pipeline>, ShaderKeyHash>::iterator, bool> inserted = pipelines.emplace(key, std::move(pipe));
            out = inserted.first->second;
        }
    }
    catch (...)
    {
        pipeline_cache_mutex.unlock();
        throw;
    }
    pipeline_cache_mutex.unlock();
    if (pipe)
    {
        try
        {
            std::shared_ptr<ncnn::Pipeline>* holder = new std::shared_ptr<ncnn::Pipeline>(std::move(pipe));
            retire(&destroy_retired_pipeline, holder);
        }
        catch (...)
        {
        }
    }
    return out;
}

void VulkanContext::retire(RetireFunc fn, void* userdata) noexcept
{
    if (!fn)
        return;
    try
    {
        RetiredCallbackNode* node = new RetiredCallbackNode{fn, userdata, 0};
        void* head = retired_head.load();
        for (;;)
        {
            node->next = static_cast<RetiredCallbackNode*>(head);
            if (retired_head.compare_exchange(&head, node))
                break;
        }
    }
    catch (...)
    {
        fn(userdata);
    }
}

void VulkanContext::drain_retired() noexcept
{
    if (retired_head.load() == 0)
        return;
    RetiredCallbackNode* node = static_cast<RetiredCallbackNode*>(retired_head.exchange(0));
    RetiredCallbackNode* ordered = 0;
    while (node != 0)
    {
        RetiredCallbackNode* next = node->next;
        node->next = ordered;
        ordered = node;
        node = next;
    }
    while (ordered != 0)
    {
        RetiredCallbackNode* next = ordered->next;
        try
        {
            ordered->fn(ordered->userdata);
        }
        catch (...)
        {
        }
        delete ordered;
        ordered = next;
    }
}

VkTransferLease VulkanContext::acquire_transfer_slot()
{
    const size_t n = transfer_slots.size();
    const size_t start = static_cast<size_t>(next_transfer_slot.fetch_add(1)) % n;
    for (;;)
    {
        for (size_t attempt = 0; attempt < n; ++attempt)
        {
            VkTransferSlot& slot = transfer_slots[(start + attempt) % n];
            int32_t expected = 0;
            if (slot.in_use.compare_exchange(&expected, 1))
                return VkTransferLease(slot);
        }
        cpu_pause();
    }
}

// --- Public vulkan.h entry points --------------------------------------------

VulkanRuntimePtr create_vulkan_runtime()
{
    return std::make_shared<VulkanRuntime>();
}

uint32_t get_gpu_count() noexcept
{
    if (ncnn::create_gpu_instance() != 0)
        return 0;
    return static_cast<uint32_t>(ncnn::get_gpu_count());
}

uint32_t get_default_gpu_index() noexcept
{
    if (ncnn::create_gpu_instance() != 0 || ncnn::get_gpu_count() == 0)
        return 0;
    return static_cast<uint32_t>(ncnn::get_default_gpu_index());
}

std::vector<GpuInfo> get_gpu_infos()
{
    std::vector<GpuInfo> infos;
    if (ncnn::create_gpu_instance() != 0)
        return infos;

    const int count = ncnn::get_gpu_count();
    infos.reserve(static_cast<size_t>(count));

    for (int i = 0; i < count; ++i)
    {
        const ncnn::GpuInfo& src = ncnn::get_gpu_info(i);
        GpuInfo info;
        info.device_index = static_cast<uint32_t>(i);
        info.vendor_id = src.vendor_id();
        info.device_id = src.device_id();
        info.device_name = src.device_name();
        info.rough_score = src.rough_score();
        info.compute_queue_count = src.compute_queue_count();
        info.transfer_queue_count = src.transfer_queue_count();

        switch (src.type())
        {
        case 0: info.type = VulkanDeviceType::Discrete; break;
        case 1: info.type = VulkanDeviceType::Integrated; break;
        case 2: info.type = VulkanDeviceType::Virtual; break;
        case 3: info.type = VulkanDeviceType::Cpu; break;
        default: info.type = VulkanDeviceType::Unknown; break;
        }

        if (src.support_fp16_storage()) info.flags |= VulkanDeviceFp16Storage;
        if (src.support_fp16_arithmetic()) info.flags |= VulkanDeviceFp16Arithmetic;
        if (src.support_bf16_storage()) info.flags |= VulkanDeviceBf16Storage;
        if (src.support_int8_storage()) info.flags |= VulkanDeviceInt8Storage;
        if (src.support_int8_arithmetic()) info.flags |= VulkanDeviceInt8Arithmetic;
        if (src.support_VK_KHR_shader_integer_dot_product()) info.flags |= VulkanDeviceIntegerDotProduct;
        if (src.support_subgroup_ops() != 0) info.flags |= VulkanDeviceSubgroupOperations;
        if (src.support_cooperative_matrix()) info.flags |= VulkanDeviceCooperativeMatrix;
        if (src.support_int8_cooperative_matrix()) info.flags |= VulkanDeviceInt8CooperativeMatrix;
        if (src.unified_compute_transfer_queue()) info.flags |= VulkanDeviceUnifiedComputeTransfer;
        if (src.resizable_bar_enabled()) info.flags |= VulkanDeviceResizableBar;

        if (ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(i))
        {
            info.heap_budget = static_cast<uint64_t>(vkdev->get_heap_budget()) * 1024 * 1024;
            info.heap_usage = static_cast<uint64_t>(vkdev->get_heap_usage()) * 1024 * 1024;
            info.heap_available = info.heap_usage < info.heap_budget ? info.heap_budget - info.heap_usage : 0;
        }

        infos.push_back(std::move(info));
    }

    return infos;
}

uint64_t get_vulkan_dispatches(const VulkanRuntimePtr& runtime) noexcept
{
    return runtime ? runtime->state.dispatches.load() : 0;
}

VulkanStatistics get_vulkan_statistics(const VulkanRuntimePtr& runtime) noexcept
{
    if (!runtime)
        return {};

    const auto& s = runtime->state;
    VulkanStatistics out;
    out.dispatches = s.dispatches.load();
    out.int4_dispatches = s.int4_dispatches.load();
    out.attention_blocks = s.attention_blocks.load();
    out.compute_submissions = s.compute_submissions.load();
    out.batch_uploads = s.batch_uploads.load();
    out.batch_downloads = s.batch_downloads.load();
    out.weight_upload_bytes = s.weight_upload_bytes.load();
    out.weight_transfer_submissions = s.weight_transfer_submissions.load();
    out.resident_graph_submissions = s.resident_graph_submissions.load();
    out.attention_qkv_rope_fusions = s.attention_qkv_rope_fusions.load();
    out.attention_device_rope_fusions = s.attention_device_rope_fusions.load();
    out.attention_qkv_ring_fusions = s.attention_qkv_ring_fusions.load();
    out.attention_decode_sdpa_fusions = s.attention_decode_sdpa_fusions.load();
    out.attention_cpu_fallbacks = s.attention_cpu_fallbacks.load();
    out.shared_expert_swiglu_fusions = s.shared_expert_swiglu_fusions.load();
    out.recurrent_fusions = s.recurrent_fusions.load();
    out.recurrent_submissions = s.recurrent_submissions.load();
    out.kv_ring_appends = s.kv_ring_appends.load();
    out.kv_ring_resizes = s.kv_ring_resizes.load();
    out.kv_ring_wrapped_views = s.kv_ring_wrapped_views.load();
    return out;
}

} // namespace moe
} // namespace ncnn
