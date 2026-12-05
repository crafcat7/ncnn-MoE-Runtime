#include "backends/vulkan/layer/mamba2_vulkan.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/linear/linear.h"
#include "kernels/statecache.h"
#include "kernels/vulkan/mamba2_conv.comp.hex.h"
#include "kernels/vulkan/mamba2_group_norm.comp.hex.h"
#include "kernels/vulkan/mamba2_ssm.comp.hex.h"

#include <allocator.h>
#include <command.h>
#include <gpu.h>
#include <mat.h>
#include <pipeline.h>

#include <cmath>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class Mamba2_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> vulkan_context;
    ncnn::Option opt;
    std::shared_ptr<Bfloat16Linear_vulkan> bf16_in;
    std::shared_ptr<Bfloat16Linear_vulkan> bf16_out;
    std::shared_ptr<Linear> fp32_in;
    std::shared_ptr<Linear> fp32_out;
    std::unique_ptr<ncnn::VkWeightAllocator> weight_allocator;
    std::unique_ptr<ncnn::VkWeightStagingAllocator> weight_staging_allocator;
    std::shared_ptr<ncnn::Pipeline> conv_pipe;
    std::shared_ptr<ncnn::Pipeline> ssm_pipe;
    std::shared_ptr<ncnn::Pipeline> norm_pipe;
    ncnn::VkMat conv_weight;
    ncnn::VkMat conv_bias;
    ncnn::VkMat a_log;
    ncnn::VkMat d_param;
    ncnn::VkMat dt_bias;
    ncnn::VkMat norm_weight;
    uint32_t output_columns = 0;
    uint32_t head_count = 0;
    uint32_t kv_head_count = 0;
    uint32_t head_dimension = 0;
    uint32_t value_head_dimension = 0;
    uint32_t convolution_kernel_size = 0;
    uint32_t d_inner = 0;
    uint32_t conv_dim = 0;
    uint32_t in_proj_rows = 0;
    uint32_t group_size = 0;
    float norm_epsilon = 1e-5f;
    float dt_min = 0.0f;
    float dt_max = std::numeric_limits<float>::max();
    // Shader ABI constants reused by the three scan stages; only the dispatched
    // row count changes between decoded tokens.
    std::vector<ncnn::vk_constant_type> conv_constants;
    std::vector<ncnn::vk_constant_type> ssm_constants;
    std::vector<ncnn::vk_constant_type> norm_constants;
};

Mamba2_vulkan::Mamba2_vulkan()
    : d(new Implementation)
{
}

Mamba2_vulkan::~Mamba2_vulkan() = default;

std::vector<uint64_t> Mamba2_vulkan::scratch_elements(uint32_t head_count,
                                                      uint32_t kv_head_count,
                                                      uint32_t head_dimension,
                                                      uint32_t value_head_dimension,
                                                      uint32_t output_columns,
                                                      uint32_t rows)
{
    const uint64_t d_inner = saturating_multiply_u64(head_count, value_head_dimension);
    const uint64_t bc_dim = saturating_multiply_u64(kv_head_count, head_dimension);
    const uint64_t conv_dim = saturating_add_u64(d_inner, saturating_multiply_u64(bc_dim, 2));
    const uint64_t in_proj_rows = saturating_add_u64(saturating_add_u64(d_inner, conv_dim), head_count);
    const uint64_t in_proj_el = saturating_multiply_u64(in_proj_rows, rows);
    const uint64_t conv_el = saturating_multiply_u64(conv_dim, rows);
    const uint64_t y_el = saturating_multiply_u64(d_inner, rows);
    const uint64_t output_el = saturating_multiply_u64(output_columns, rows);
    if (in_proj_el == UINT64_MAX || conv_el == UINT64_MAX || y_el == UINT64_MAX || output_el == UINT64_MAX)
        return {UINT64_MAX};
    return {in_proj_el, conv_el, y_el, output_el};
}

std::shared_ptr<Mamba2_vulkan> Mamba2_vulkan::create(const std::shared_ptr<Bfloat16Linear_vulkan>& bf16_in,
                                                     const std::shared_ptr<Bfloat16Linear_vulkan>& bf16_out,
                                                     const std::shared_ptr<Linear>& fp32_in,
                                                     const std::shared_ptr<Linear>& fp32_out,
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
                                                     uint64_t optimization_flags)
{
    const bool use_bf16 = bf16_in && bf16_out;
    const bool use_fp32 = fp32_in && fp32_out;
    if ((!use_bf16 && !use_fp32)
        || head_count == 0 || kv_head_count == 0 || head_count % kv_head_count != 0
        || head_dimension == 0 || value_head_dimension == 0 || convolution_kernel_size == 0)
    {
        return {};
    }

    const uint64_t d_inner = saturating_multiply_u64(head_count, value_head_dimension);
    const uint64_t bc_dim = saturating_multiply_u64(kv_head_count, head_dimension);
    const uint64_t conv_dim = saturating_add_u64(d_inner, saturating_multiply_u64(bc_dim, 2));
    const uint64_t in_proj_rows = saturating_add_u64(saturating_add_u64(d_inner, conv_dim), head_count);
    const uint64_t int_max = static_cast<uint64_t>(std::numeric_limits<int>::max());
    if (d_inner > int_max || conv_dim > int_max || in_proj_rows > int_max
        || d_inner % kv_head_count != 0)
    {
        return {};
    }

    const uint32_t in_out_cols = use_bf16 ? bf16_in->output_columns() : fp32_in->output_columns();
    const uint32_t out_in_cols = use_bf16 ? bf16_out->input_columns() : fp32_out->input_columns();
    const uint32_t out_cols = use_bf16 ? bf16_out->output_columns() : fp32_out->output_columns();
    if (in_out_cols != in_proj_rows || out_in_cols != d_inner)
        return {};

    const uint64_t conv_elements = saturating_multiply_u64(conv_dim, convolution_kernel_size);
    if (conv_weight.element_count() != conv_elements
        || a_log.element_count() != head_count
        || d_param.element_count() != head_count
        || dt_bias.element_count() != head_count
        || norm_weight.element_count() != d_inner
        || (conv_bias && conv_bias->element_count() != conv_dim))
    {
        return {};
    }

    std::shared_ptr<VulkanContext> context = VulkanContext::acquire(vulkan_device_index, vulkan_runtime, optimization_flags);
    const auto& in_ctx = use_bf16 ? bf16_in->context() : fp32_in->context();
    const auto& out_ctx = use_bf16 ? bf16_out->context() : fp32_out->context();
    if (!context || in_ctx != context || out_ctx != context)
        return {};

    std::shared_ptr<Mamba2_vulkan> result(new Mamba2_vulkan);
    Implementation& impl = *result->d;
    impl.vulkan_context = std::move(context);
    impl.opt = use_bf16 ? bf16_in->option() : fp32_in->option();
    impl.bf16_in = bf16_in;
    impl.bf16_out = bf16_out;
    impl.fp32_in = fp32_in;
    impl.fp32_out = fp32_out;
    impl.output_columns = out_cols;
    impl.head_count = head_count;
    impl.kv_head_count = kv_head_count;
    impl.head_dimension = head_dimension;
    impl.value_head_dimension = value_head_dimension;
    impl.convolution_kernel_size = convolution_kernel_size;
    impl.d_inner = static_cast<uint32_t>(d_inner);
    impl.conv_dim = static_cast<uint32_t>(conv_dim);
    impl.in_proj_rows = static_cast<uint32_t>(in_proj_rows);
    impl.group_size = impl.d_inner / kv_head_count;
    impl.norm_epsilon = norm_epsilon;
    impl.dt_min = dt_min;
    impl.dt_max = std::isfinite(dt_max) ? dt_max : std::numeric_limits<float>::max();
    impl.conv_constants.resize(5);
    impl.ssm_constants.resize(10);
    impl.norm_constants.resize(5);

    {
        const std::lock_guard<std::mutex> lock(impl.vulkan_context->command_mutex());
        if (!create_pipeline(impl.vulkan_context, mamba2_conv_shader,
                             static_cast<int>(sizeof(mamba2_conv_shader) - 1),
                             impl.opt, 0, 0, 64, impl.conv_pipe)
            || !create_pipeline(impl.vulkan_context, mamba2_ssm_shader,
                                static_cast<int>(sizeof(mamba2_ssm_shader) - 1),
                                impl.opt, 0, 0, 64, impl.ssm_pipe)
            || !create_pipeline(impl.vulkan_context, mamba2_group_norm_shader,
                                static_cast<int>(sizeof(mamba2_group_norm_shader) - 1),
                                impl.opt, 0, 0, 64, impl.norm_pipe))
        {
            return {};
        }
    }

    impl.weight_allocator.reset(new ncnn::VkWeightAllocator(impl.vulkan_context->device(),
                                                            static_cast<size_t>(vulkan_weight_block_size)));
    impl.weight_staging_allocator.reset(new ncnn::VkWeightStagingAllocator(impl.vulkan_context->device()));

    ncnn::Mat conv_model;
    ncnn::Mat conv_bias_model;
    ncnn::Mat a_model;
    ncnn::Mat d_model;
    ncnn::Mat dt_model;
    ncnn::Mat norm_model;
    if (!prepare_float_upload(conv_weight, conv_model)
        || !prepare_float_upload(a_log, a_model)
        || !prepare_float_upload(d_param, d_model)
        || !prepare_float_upload(dt_bias, dt_model)
        || !prepare_float_upload(norm_weight, norm_model))
    {
        return {};
    }
    if (conv_bias)
    {
        if (!prepare_float_upload(*conv_bias, conv_bias_model))
            return {};
    }
    else
    {
        conv_bias_model.create(1, sizeof(float));
        if (conv_bias_model.empty())
            return {};
        *static_cast<float*>(conv_bias_model.data) = 0.0f;
    }

    ncnn::Option upload_option = impl.opt;
    upload_option.blob_vkallocator = impl.weight_allocator.get();
    upload_option.workspace_vkallocator = impl.weight_allocator.get();
    upload_option.staging_vkallocator = impl.weight_staging_allocator.get();
    {
        const std::lock_guard<std::mutex> lock(impl.vulkan_context->command_mutex());
        ncnn::VkTransfer cmd(impl.vulkan_context->device());
        cmd.record_upload(conv_model, impl.conv_weight, upload_option);
        cmd.record_upload(conv_bias_model, impl.conv_bias, upload_option);
        cmd.record_upload(a_model, impl.a_log, upload_option);
        cmd.record_upload(d_model, impl.d_param, upload_option);
        cmd.record_upload(dt_model, impl.dt_bias, upload_option);
        cmd.record_upload(norm_model, impl.norm_weight, upload_option);
        if (impl.conv_weight.empty() || impl.conv_bias.empty() || impl.a_log.empty()
            || impl.d_param.empty() || impl.dt_bias.empty() || impl.norm_weight.empty()
            || cmd.submit_and_wait() != 0)
        {
            return {};
        }
    }
    rearm_read(impl.conv_weight);
    rearm_read(impl.conv_bias);
    rearm_read(impl.a_log);
    rearm_read(impl.d_param);
    rearm_read(impl.dt_bias);
    rearm_read(impl.norm_weight);
    impl.weight_staging_allocator.reset();
    return result;
}

bool Mamba2_vulkan::has_input_rms_norm() const noexcept
{
    return d && d->bf16_in && d->bf16_in->has_rms_norm_chain();
}

const std::shared_ptr<VulkanContext>& Mamba2_vulkan::context() const noexcept
{
    return d->vulkan_context;
}

const ncnn::Option& Mamba2_vulkan::option() const noexcept
{
    return d->opt;
}

bool Mamba2_vulkan::record_forward(const ncnn::VkMat& input,
                                   LayerCache& cache,
                                   size_t token_count,
                                   ncnn::VkMat& projected,
                                   ncnn::VkCompute& command,
                                   RecurrentWork_vulkan& work,
                                   bool apply_input_rms_norm) const
{
    const Implementation& impl = *d;
    if (token_count == 0)
        return false;

    ncnn::VkMat conv_state_mat;
    ncnn::VkMat ssm_state_mat;
    if (!RecurrentState_vulkan::prepare_recording(impl.vulkan_context,
                                                  impl.opt,
                                                  cache,
                                                  impl.conv_dim,
                                                  impl.convolution_kernel_size,
                                                  impl.head_count,
                                                  impl.head_dimension,
                                                  impl.value_head_dimension,
                                                  token_count,
                                                  command,
                                                  work,
                                                  conv_state_mat,
                                                  ssm_state_mat))
    {
        return false;
    }

    ncnn::VkAllocator* blob = impl.vulkan_context->blob_allocator();
    ncnn::VkMat in_proj_gpu(static_cast<int>(impl.in_proj_rows), static_cast<int>(token_count),
                            sizeof(float), blob);
    ncnn::VkMat act_xbc_gpu(static_cast<int>(impl.conv_dim), static_cast<int>(token_count),
                            sizeof(float), blob);
    ncnn::VkMat y_gpu(static_cast<int>(impl.d_inner), static_cast<int>(token_count),
                      sizeof(float), blob);
    ncnn::VkMat out_proj_gpu(static_cast<int>(impl.output_columns), static_cast<int>(token_count),
                             sizeof(float), blob);
    if (in_proj_gpu.empty() || act_xbc_gpu.empty() || y_gpu.empty() || out_proj_gpu.empty())
        return false;

    ncnn::VkMat row_scale;
    if (impl.bf16_in)
    {
        if (apply_input_rms_norm && has_input_rms_norm())
            impl.bf16_in->record_norm_projection(input, in_proj_gpu, command, &row_scale);
        else
            impl.bf16_in->record_scalar_projection(input, in_proj_gpu, command);
    }
    else
    {
        if (impl.fp32_in->forward(input, in_proj_gpu, command, impl.opt) != 0)
            return false;
    }

    const uint32_t rows = static_cast<uint32_t>(token_count);
    std::vector<ncnn::vk_constant_type>& conv_constants = d->conv_constants;
    conv_constants[0].u32 = rows;
    conv_constants[1].u32 = impl.d_inner;
    conv_constants[2].u32 = impl.conv_dim;
    conv_constants[3].u32 = impl.in_proj_rows;
    conv_constants[4].u32 = impl.convolution_kernel_size;
    record_dispatch(command, impl.conv_pipe,
                    {in_proj_gpu, impl.conv_weight, impl.conv_bias, conv_state_mat, act_xbc_gpu},
                    {1, 1, 1, 0, 0}, conv_constants, (impl.conv_dim + 63u) / 64u);

    std::vector<ncnn::vk_constant_type>& ssm_constants = d->ssm_constants;
    ssm_constants[0].u32 = rows;
    ssm_constants[1].u32 = impl.head_count;
    ssm_constants[2].u32 = impl.value_head_dimension;
    ssm_constants[3].u32 = impl.kv_head_count;
    ssm_constants[4].u32 = impl.head_dimension;
    ssm_constants[5].u32 = impl.d_inner;
    ssm_constants[6].u32 = impl.conv_dim;
    ssm_constants[7].u32 = impl.in_proj_rows;
    ssm_constants[8].f = impl.dt_min;
    ssm_constants[9].f = impl.dt_max;
    record_dispatch(command, impl.ssm_pipe,
                    {in_proj_gpu, act_xbc_gpu, impl.a_log, impl.d_param, impl.dt_bias, ssm_state_mat, y_gpu},
                    {1, 1, 1, 1, 1, 0, 0}, ssm_constants, (impl.d_inner + 63u) / 64u);

    std::vector<ncnn::vk_constant_type>& norm_constants = d->norm_constants;
    norm_constants[0].u32 = rows;
    norm_constants[1].u32 = impl.d_inner;
    norm_constants[2].u32 = impl.kv_head_count;
    norm_constants[3].u32 = impl.group_size;
    norm_constants[4].f = impl.norm_epsilon;
    record_dispatch(command, impl.norm_pipe,
                    {y_gpu, impl.norm_weight},
                    {0, 1}, norm_constants, impl.kv_head_count, rows);

    if (impl.bf16_out)
        impl.bf16_out->record_scalar_projection(y_gpu, out_proj_gpu, command);
    else if (impl.fp32_out->forward(y_gpu, out_proj_gpu, command, impl.opt) != 0)
        return false;

    std::vector<ncnn::VkMat> retained = {input, in_proj_gpu, act_xbc_gpu, y_gpu, out_proj_gpu, row_scale};
    if (!RecurrentState_vulkan::finish_recording(command, work, 5u, std::move(retained)))
        return false;
    projected = out_proj_gpu;
    return true;
}

bool Mamba2_vulkan::forward(const ActivationBuffer& input,
                            LayerCache& cache,
                            ActivationBuffer& projected,
                            bool input_rms_norm) const
{
    if (input_rms_norm && !has_input_rms_norm())
        return false;

    const Implementation& impl = *d;
    VkTransferLease transfer_lease = impl.vulkan_context->acquire_transfer_slot();
    VkTransferSlot& transfer_slot = transfer_lease.slot();
    const bool direct_host_input = activation_variant(impl.opt) == 0
                                   && impl.vulkan_context->support_direct_host_buffer(input.rows() * input.columns() * sizeof(float), input.dtype());
    if (!fill_staging_upload(input, transfer_slot.upload, transfer_slot.staging_allocator)
        || !prepare_staging_batch(transfer_slot.download, input.rows(), impl.output_columns,
                                  transfer_slot.staging_allocator))
    {
        return false;
    }

    const DType projected_dtype = projected.dtype();
    projected.reset(input.rows(), impl.output_columns, false);
    RecurrentWork_vulkan work;
    {
        const std::lock_guard<std::mutex> lock(impl.vulkan_context->command_mutex());
        ncnn::VkCompute& command = *transfer_slot.command;
        if (transfer_slot.command_used && command.reset() != 0)
            return false;
        transfer_slot.command_used = true;

        ncnn::VkMat input_gpu;
        if (direct_host_input)
            input_gpu = bind_host_in(transfer_slot.upload);
        else if (!record_mapped_upload(transfer_slot.upload, input_gpu, command, impl.opt))
            return false;

        ncnn::VkMat output_gpu;
        if (!record_forward(input_gpu, cache, input.rows(), output_gpu, command, work, input_rms_norm)
            || !record_staging_download(output_gpu, input.rows(), impl.output_columns,
                                        transfer_slot.download, command, impl.vulkan_context->device(),
                                        impl.opt, projected_dtype))
        {
            return false;
        }
        if (submit_wait(command, impl.vulkan_context->device()) != 0)
        {
            work.mark_submit_failed();
            return false;
        }
    }

    if (!work.commit())
        return false;
    if (!copy_staging_to_cpu_batch(transfer_slot.download, projected))
        return false;

    VulkanRuntimeState& runtime = impl.vulkan_context->runtime_state();
    ++runtime.compute_submissions;
    ++runtime.batch_uploads;
    ++runtime.batch_downloads;
    return true;
}

} // namespace moe
} // namespace ncnn
