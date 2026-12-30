#include "backends/vulkan/layer/mamba2_vulkan.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/linear/linear.h"
#include "graph/layerplan.h"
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
    std::shared_ptr<QnkLinear_vulkan> qnk_in;
    std::shared_ptr<QnkLinear_vulkan> qnk_out;
    std::shared_ptr<Float8Linear_vulkan> fp8_in;
    std::shared_ptr<Float8Linear_vulkan> fp8_out;
    std::unique_ptr<ncnn::VkWeightAllocator> weight_allocator;
    std::unique_ptr<ncnn::VkWeightStagingAllocator> weight_staging_allocator;
    std::shared_ptr<ncnn::Pipeline> conv_pipe;
    std::shared_ptr<ncnn::Pipeline> ssm_pipe;
    std::shared_ptr<ncnn::Pipeline> ssm_prefill;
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
    float dt_min = 0.f;
    float dt_max = 0.f;
    ncnn::vk_constant_type norm[3];
};

Mamba2_vulkan::Mamba2_vulkan()
    : d(new Implementation)
{
}

Mamba2_vulkan::~Mamba2_vulkan()
{
}

std::vector<uint64_t> Mamba2_vulkan::scratch_elements(uint32_t head_count,
                                                      uint32_t kv_head_count,
                                                      uint32_t head_dimension,
                                                      uint32_t value_head_dimension,
                                                      uint32_t output_columns,
                                                      uint32_t rows)
{
    const Mamba2PlanSize mamba = mamba2_plan_size(head_count, kv_head_count, head_dimension, value_head_dimension);
    const uint64_t in_proj_el = saturating_multiply_u64(mamba.in_proj_rows, rows);
    const uint64_t conv_el = saturating_multiply_u64(mamba.conv, rows);
    const uint64_t y_el = saturating_multiply_u64(mamba.inner, rows);
    const uint64_t output_el = saturating_multiply_u64(output_columns, rows);
    if (in_proj_el == UINT64_MAX || conv_el == UINT64_MAX || y_el == UINT64_MAX || output_el == UINT64_MAX)
        return {UINT64_MAX};
    return {in_proj_el, conv_el, y_el, output_el};
}

std::shared_ptr<Mamba2_vulkan> Mamba2_vulkan::create(const std::shared_ptr<Bfloat16Linear_vulkan>& bf16_in,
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
                                                     uint64_t optimization_flags)
{
    // prepare_mamba2_ops() only calls this factory after the compiler bound the
    // weights to the plan geometry and created one in/out operator pair.
    const Mamba2PlanSize mamba = mamba2_plan_size(head_count, kv_head_count, head_dimension, value_head_dimension);
    const uint64_t d_inner = mamba.inner;
    const uint64_t conv_dim = mamba.conv;
    const uint64_t in_proj_rows = mamba.in_proj_rows;
    uint32_t out_cols = 0;
    if (bf16_out)
        out_cols = bf16_out->output_columns();
    else if (fp32_out)
        out_cols = fp32_out->output_columns();
    else if (qnk_out)
        out_cols = qnk_out->output_columns();
    else if (fp8_out)
        out_cols = fp8_out->output_columns();
    const bool has_input = bf16_in || fp32_in || qnk_in || fp8_in;
    if (out_cols == 0 || !has_input)
        return {};

    std::shared_ptr<VulkanContext> context = VulkanContext::acquire(vulkan_device_index, vulkan_runtime, optimization_flags);
    if (!context)
        return {};

    std::shared_ptr<Mamba2_vulkan> result(new Mamba2_vulkan);
    Implementation& impl = *result->d;
    impl.vulkan_context = std::move(context);
    // Every projection operator shares this device context; keep the option
    // family of the first available operator so activation variants agree.
    if (bf16_in)
        impl.opt = bf16_in->option();
    else if (fp32_in)
        impl.opt = fp32_in->option();
    else if (qnk_in)
        impl.opt = qnk_in->option();
    else
        impl.opt = fp8_in->option();
    impl.bf16_in = bf16_in;
    impl.bf16_out = bf16_out;
    impl.fp32_in = fp32_in;
    impl.fp32_out = fp32_out;
    impl.qnk_in = qnk_in;
    impl.qnk_out = qnk_out;
    impl.fp8_in = fp8_in;
    impl.fp8_out = fp8_out;
    impl.output_columns = out_cols;
    impl.head_count = head_count;
    impl.kv_head_count = kv_head_count;
    impl.head_dimension = head_dimension;
    impl.value_head_dimension = value_head_dimension;
    impl.convolution_kernel_size = convolution_kernel_size;
    impl.d_inner = mamba.inner;
    impl.conv_dim = mamba.conv;
    impl.in_proj_rows = mamba.in_proj_rows;

    impl.dt_min = dt_min;
    impl.dt_max = std::isfinite(dt_max) ? dt_max : std::numeric_limits<float>::max();
    impl.norm[0].u32 = mamba.inner;
    impl.norm[1].u32 = mamba.inner / kv_head_count;
    impl.norm[2].f = norm_epsilon;

    {
        Mutex& cmd_mutex = impl.vulkan_context->command_mutex();
        cmd_mutex.lock();
        bool pipelines_ok = false;
        try
        {
            ncnn::vk_specialization_type state[1] = {};
            pipelines_ok = create_pipeline(impl.vulkan_context, mamba2_conv_shader,
                                           static_cast<int>(sizeof(mamba2_conv_shader) - 1),
                                           impl.opt, 0, 0, 64, impl.conv_pipe)
                           && create_pipeline(impl.vulkan_context, mamba2_ssm_shader,
                                              static_cast<int>(sizeof(mamba2_ssm_shader) - 1),
                                              impl.opt, 0, 0, 64, impl.ssm_pipe, state)
                           && create_pipeline(impl.vulkan_context, mamba2_group_norm_shader,
                                              static_cast<int>(sizeof(mamba2_group_norm_shader) - 1),
                                              impl.opt, 0, 0, 64, impl.norm_pipe);
            const ncnn::GpuInfo& info = impl.vulkan_context->device()->info;
            if (pipelines_ok && info.vendor_id() == 0x10de && head_dimension > 0 && head_dimension <= 128
                && supports_workgroup(info, 64, 64 * head_dimension * sizeof(float)))
            {
                state[0].u32 = head_dimension;
                (void)create_pipeline(impl.vulkan_context, mamba2_ssm_shader,
                                      static_cast<int>(sizeof(mamba2_ssm_shader) - 1),
                                      impl.opt, 0, head_dimension, 64, impl.ssm_prefill, state);
            }
        }
        catch (...)
        {
            cmd_mutex.unlock();
            throw;
        }
        cmd_mutex.unlock();
        if (!pipelines_ok)
            return {};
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
        Mutex& cmd_mutex = impl.vulkan_context->command_mutex();
        cmd_mutex.lock();
        bool upload_ok = false;
        try
        {
            ncnn::VkTransfer cmd(impl.vulkan_context->device());
            cmd.record_upload(conv_model, impl.conv_weight, upload_option);
            cmd.record_upload(conv_bias_model, impl.conv_bias, upload_option);
            cmd.record_upload(a_model, impl.a_log, upload_option);
            cmd.record_upload(d_model, impl.d_param, upload_option);
            cmd.record_upload(dt_model, impl.dt_bias, upload_option);
            cmd.record_upload(norm_model, impl.norm_weight, upload_option);
            upload_ok = !impl.conv_weight.empty() && !impl.conv_bias.empty() && !impl.a_log.empty()
                        && !impl.d_param.empty() && !impl.dt_bias.empty() && !impl.norm_weight.empty()
                        && cmd.submit_and_wait() == 0;
        }
        catch (...)
        {
            cmd_mutex.unlock();
            throw;
        }
        cmd_mutex.unlock();
        if (!upload_ok)
            return {};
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
                                                  // Mamba2 has no speculative window; the live
                                                  // recurrent state is always committed.
                                                  false,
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
        if (apply_input_rms_norm)
            impl.bf16_in->record_norm_projection(input, in_proj_gpu, command, &row_scale);
        else
            impl.bf16_in->record_scalar_projection(input, in_proj_gpu, command);
    }
    else if (impl.qnk_in)
    {
        if (!impl.qnk_in->record_forward(input, in_proj_gpu, command))
            return false;
    }
    else if (impl.fp8_in)
    {
        if (!impl.fp8_in->record_forward(input, in_proj_gpu, command))
            return false;
    }
    else
    {
        if (impl.fp32_in->forward(input, in_proj_gpu, command, impl.opt) != 0)
            return false;
    }

    const uint32_t rows = static_cast<uint32_t>(token_count);
    ncnn::vk_constant_type conv[5];
    conv[0].u32 = rows;
    conv[1].u32 = impl.d_inner;
    conv[2].u32 = impl.conv_dim;
    conv[3].u32 = impl.in_proj_rows;
    conv[4].u32 = impl.convolution_kernel_size;
    record_dispatch(command, impl.conv_pipe,
                    {in_proj_gpu, impl.conv_weight, impl.conv_bias, conv_state_mat, act_xbc_gpu},
                    {1, 1, 1, 0, 0}, conv, (impl.conv_dim + 63u) / 64u);

    ncnn::vk_constant_type scan[10];
    scan[0].u32 = rows;
    scan[1].u32 = impl.head_count;
    scan[2].u32 = impl.value_head_dimension;
    scan[3].u32 = impl.kv_head_count;
    scan[4].u32 = impl.head_dimension;
    scan[5].u32 = impl.d_inner;
    scan[6].u32 = impl.conv_dim;
    scan[7].u32 = impl.in_proj_rows;
    scan[8].f = impl.dt_min;
    scan[9].f = impl.dt_max;
    const auto& ssm = rows >= 4 && impl.ssm_prefill ? impl.ssm_prefill : impl.ssm_pipe;
    record_dispatch(command, ssm,
                    {in_proj_gpu, act_xbc_gpu, impl.a_log, impl.d_param, impl.dt_bias, ssm_state_mat, y_gpu},
                    {1, 1, 1, 1, 1, 0, 0}, scan, (impl.d_inner + 63u) / 64u);

    record_dispatch(command, impl.norm_pipe,
                    {y_gpu, impl.norm_weight},
                    {0, 1}, impl.norm, impl.kv_head_count, rows);

    if (impl.bf16_out)
        impl.bf16_out->record_scalar_projection(y_gpu, out_proj_gpu, command);
    else if (impl.qnk_out)
    {
        if (!impl.qnk_out->record_forward(y_gpu, out_proj_gpu, command))
            return false;
    }
    else if (impl.fp8_out)
    {
        if (!impl.fp8_out->record_forward(y_gpu, out_proj_gpu, command))
            return false;
    }
    else if (impl.fp32_out->forward(y_gpu, out_proj_gpu, command, impl.opt) != 0)
        return false;

    command.retain_buffer(input);
    command.retain_buffer(in_proj_gpu);
    command.retain_buffer(act_xbc_gpu);
    command.retain_buffer(y_gpu);
    command.retain_buffer(out_proj_gpu);
    command.retain_buffer(row_scale);
    if (!RecurrentState_vulkan::finish_recording(command, work, 5u))
        return false;
    projected = out_proj_gpu;
    return true;
}

static bool record_mamba2(const void* layer,
                          const ncnn::VkMat& input,
                          LayerCache& cache,
                          size_t token_count,
                          ncnn::VkMat& projected,
                          ncnn::VkCompute& command,
                          RecurrentWork_vulkan& work,
                          bool apply_input_rms_norm)
{
    return static_cast<const Mamba2_vulkan*>(layer)->record_forward(input, cache, token_count,
                                                                    projected, command, work,
                                                                    apply_input_rms_norm);
}

bool Mamba2_vulkan::forward(const ActivationBuffer& input,
                            LayerCache& cache,
                            ActivationBuffer& projected,
                            bool input_rms_norm) const
{
    return forward_recurrent(d->vulkan_context, d->opt, input, cache, projected,
                             d->output_columns, input_rms_norm, &record_mamba2, this);
}

} // namespace moe
} // namespace ncnn
