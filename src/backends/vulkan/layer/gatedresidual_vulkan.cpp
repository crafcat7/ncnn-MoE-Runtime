#include "backends/vulkan/layer/gatedresidual_vulkan.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/linear/linear.h"
#include "backends/vulkan/linear/internal.h"
#include "kernels/vulkan/gated_residual_post_norm.comp.hex.h"
#include "kernels/vulkan/gated_residual_up_gate.comp.hex.h"
#include "kernels/vulkan/residual_ple.comp.hex.h"
#include "storage/weightstore.h"

#include <command.h>
#include <pipeline.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace ncnn {
namespace moe {

std::shared_ptr<ncnn::Pipeline> residual_pipeline(const std::shared_ptr<VulkanContext>& context,
                                                  const ncnn::Option& opt,
                                                  uint32_t ple_encoding)
{
    // residual_ple.comp declares six operand buffers plus the IQ grid codebook.
    const auto& limits = context->device()->info.physicalDeviceProperties().limits;
    if (limits.maxPerStageDescriptorStorageBuffers < 7 || limits.maxDescriptorSetStorageBuffers < 7)
        return {};
    ncnn::vk_specialization_type specs[1] = {};
    specs[0].u32 = ple_encoding;
    std::shared_ptr<ncnn::Pipeline> pipe;
    (void)create_pipeline(context, residual_ple_shader,
                          static_cast<int>(sizeof(residual_ple_shader) - 1),
                          opt, 0, static_cast<uint64_t>(ple_encoding), 128, pipe, specs);
    return pipe;
}

void residual_record(const ncnn::Pipeline* pipeline, uint32_t mode, uint32_t hidden, uint32_t copies,
                     uint32_t rows, uint32_t columns, float epsilon, float offset,
                     std::initializer_list<ncnn::VkMat> values, ncnn::VkCompute& cmd,
                     uint32_t kernel, uint32_t ngram, uint32_t length, uint32_t slot,
                     uint32_t input_columns, uint32_t input_offset)
{
    static thread_local std::vector<ncnn::VkMat> bindings(7);
    static thread_local std::vector<ncnn::vk_constant_type> constants(13);
    try
    {
        bindings.assign(values.begin(), values.end());
        if (bindings.size() == 6)
            bindings.push_back(bindings[0]);
        constants[0].u32 = mode;
        constants[1].u32 = hidden;
        constants[2].u32 = copies;
        constants[3].u32 = rows;
        constants[4].u32 = columns;
        constants[5].u32 = kernel;
        constants[6].u32 = ngram;
        constants[7].u32 = length;
        constants[8].u32 = slot;
        constants[9].f = epsilon;
        constants[10].f = offset;
        constants[11].u32 = input_columns;
        constants[12].u32 = input_offset;

        ncnn::VkMat dispatch;
        dispatch.w = static_cast<int>((mode == 0 || mode == 5) ? copies * 128 : columns);
        dispatch.h = static_cast<int>((mode == 6 && rows == 1) ? 1 : (mode == 8 && length != 0 ? std::min(rows, length) : rows));
        dispatch.c = 1;
        cmd.record_pipeline(pipeline, bindings, constants, dispatch);
    }
    catch (...)
    {
        bindings.clear();
        throw;
    }
    bindings.clear();
}

bool residual_allocate(ncnn::VkMat& value, uint32_t columns, int rows,
                       const std::shared_ptr<VulkanContext>& context)
{
    value.create(static_cast<int>(columns), rows, sizeof(float), context->blob_allocator());
    return !value.empty();
}

bool residual_float_weight(const TensorData& tensor, ncnn::VkMat& value,
                           ncnn::VkCompute& command, const ncnn::Option& opt)
{
    ncnn::Mat host;
    if (!prepare_float_upload(tensor, host))
        return false;
    command.record_upload(host, value, opt);
    return !value.empty();
}

class GatedResidual_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    ncnn::Option opt;
    std::shared_ptr<QnkLinear_vulkan> down;
    std::shared_ptr<QnkLinear_vulkan> up;
    std::shared_ptr<QnkLinear_vulkan> inject;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    std::shared_ptr<ncnn::Pipeline> post_norm;
    std::shared_ptr<ncnn::Pipeline> up_gate;
    std::shared_ptr<ncnn::Pipeline> up_gate_gemm;
    ncnn::VkMat norm;
    uint32_t hidden = 0;
    uint32_t copies = 0;
    uint32_t down_columns = 0;
    float epsilon = 0.0f;
    float offset = 0.0f;
};

GatedResidual_vulkan::GatedResidual_vulkan()
    : d(new Implementation)
{
}

GatedResidual_vulkan::~GatedResidual_vulkan()
{
    if (d->context)
    {
        Mutex& cmd_mutex = d->context->command_mutex();
        cmd_mutex.lock();
        d->norm.release();
        cmd_mutex.unlock();
    }
}

std::shared_ptr<GatedResidual_vulkan> GatedResidual_vulkan::create(const WeightStore& weights,
                                                                   const GatedResidualPlan& plan,
                                                                   const MoeModelDescriptor& descriptor,
                                                                   uint32_t device,
                                                                   const VulkanRuntimePtr& runtime,
                                                                   uint64_t flags)
{
    auto result = std::shared_ptr<GatedResidual_vulkan>(new GatedResidual_vulkan);
    auto& impl = *result->d;
    const TensorData& down_weight = weights.at(plan.mix_down_weight);
    impl.down_columns = down_weight.shape.empty() ? 0 : down_weight.shape[0];
    if (plan.inject_weight != invalid_tensor_handle)
    {
        const TensorData* matrices[] = {&down_weight, &weights.at(plan.inject_weight)};
        const TensorData* biases[] = {nullptr, nullptr};
        impl.down = QnkLinear_vulkan::create_fused(matrices, biases, device, runtime, flags);
    }
    if (!impl.down)
    {
        impl.down = QnkLinear_vulkan::create(down_weight, nullptr, device, runtime, flags);
        if (!impl.down)
            return {};
        if (plan.inject_weight != invalid_tensor_handle)
        {
            impl.inject = QnkLinear_vulkan::create(weights.at(plan.inject_weight), nullptr, device, runtime, flags);
            if (!impl.inject)
                return {};
        }
    }
    impl.up = QnkLinear_vulkan::create(weights.at(plan.mix_up_weight), nullptr, device, runtime, flags);
    if (!impl.up)
        return {};

    impl.context = impl.down->context();
    impl.opt = impl.down->option();
    impl.hidden = descriptor.hidden_size;
    impl.copies = descriptor.hyper_connection_multiplier;
    impl.epsilon = descriptor.norm_epsilon;
    impl.offset = descriptor.norm_weight_offset;

    Mutex& cmd_mutex = impl.context->command_mutex();
    cmd_mutex.lock();
    bool ok = false;
    try
    {
        impl.pipeline = residual_pipeline(impl.context, impl.opt, 0xfffffffeU);
        const auto& info = impl.context->device()->info;
        const uint32_t ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        if (info.subgroup_size() == 32 && (info.support_subgroup_ops() & ops) == ops)
        {
            const auto& limits = info.physicalDeviceProperties().limits;
            const uint32_t threads = std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]);
            const char* shader = gated_residual_post_norm_shader;
            const int len = static_cast<int>(sizeof(gated_residual_post_norm_shader) - 1);
            if (threads >= 512)
            {
                static const char* const defines[] = {
                    "#define NCNN_POST_NORM_THREADS 512\n",
                    "#define NCNN_POST_NORM_THREADS 512\n#define NCNN_POST_NORM_VEC4\n",
                    "#define NCNN_POST_NORM_THREADS 512\n#define NCNN_POST_NORM_VEC4\n#define NCNN_POST_NORM_SMEM\n"};
                const uint32_t variant = impl.hidden % 4 != 0 ? 0 : (impl.hidden > 2048 ? 1 : 2);
                (void)create_pipeline_prefixed(impl.context, shader, len, defines[variant],
                                               impl.opt, variant + 1, 512, impl.post_norm);
            }
            if (!impl.post_norm && threads >= 256)
                (void)create_pipeline(impl.context, shader, len, impl.opt, 0, 0, 256, impl.post_norm);

            const auto& up = *impl.up->d;
            if (impl.copies == 4 && impl.down_columns == 256
                && impl.down->output_columns() == impl.down_columns + impl.copies
                && up.dtype == DType::Q8_0 && up.input_columns == impl.down_columns
                && up.output_columns == impl.hidden * impl.copies && up.block_count == 8
                && (up.block_size == 34 || up.block_size == 32) && up.input_group_count == 1 && up.columns_offset == 0
                && !up.has_nonzero_bias && !up.storage.empty())
            {
                ncnn::Option opt = impl.opt;
                opt.use_subgroup_ops = true;
                const int len = static_cast<int>(sizeof(gated_residual_up_gate_shader) - 1);
                if (up.block_size == 32)
                {
                    impl.up_gate_gemm = up.create_up_gate();
                    (void)create_pipeline_prefixed(impl.context, gated_residual_up_gate_shader, len,
                                                   "#define NCNN_Q8_PLANAR\n", opt, 1, 128, impl.up_gate);
                }
                else
                    (void)create_pipeline(impl.context, gated_residual_up_gate_shader, len, opt, 0, 0, 128, impl.up_gate);
            }
        }
        if (impl.pipeline)
        {
            ncnn::VkCompute cmd(impl.context->device());
            if (residual_float_weight(weights.at(plan.norm_weight), impl.norm, cmd, impl.opt)
                && submit_wait(cmd, impl.context->device()) == 0
                && static_cast<uint64_t>(impl.norm.w) * impl.norm.elempack == static_cast<uint64_t>(impl.hidden) * impl.copies
                && impl.norm.elemsize == sizeof(float) * impl.norm.elempack)
            {
                ok = true;
            }
        }
    }
    catch (...)
    {
        cmd_mutex.unlock();
        throw;
    }
    cmd_mutex.unlock();
    if (!ok)
        return {};

    return result;
}

const std::shared_ptr<VulkanContext>& GatedResidual_vulkan::context() const noexcept
{
    return d->context;
}

const ncnn::Option& GatedResidual_vulkan::option() const noexcept
{
    return d->opt;
}

bool GatedResidual_vulkan::record_pre(const ncnn::VkMat& input, ncnn::VkMat& reduced,
                                      ncnn::VkMat& injection, ncnn::VkCompute& cmd,
                                      std::vector<ncnn::VkMat>& storage, ncnn::VkMat normalized) const
{
    const auto& impl = *d;
    const int rows = input.h;
    if (normalized.empty())
    {
        if (!residual_allocate(normalized, input.w, rows, impl.context))
            return false;
        rearm_read(impl.norm);
        residual_record(impl.pipeline.get(), 0, impl.hidden, impl.copies, rows, input.w,
                        impl.epsilon, impl.offset, {input, impl.norm, input, input, input, normalized, input}, cmd);
    }

    ncnn::VkMat projected, activated, mixed, raw_inject;
    if (!residual_allocate(reduced, impl.hidden, rows, impl.context)
        || !impl.down->record_forward(normalized, projected, cmd))
        return false;

    // Fused projections append the injection weights to the low-rank rows.
    const bool fused = static_cast<uint32_t>(projected.w) > impl.down_columns;
    const bool has_inject = fused || impl.inject;
    if (has_inject && !residual_allocate(injection, impl.copies, rows, impl.context))
        return false;
    storage.push_back(normalized);
    storage.push_back(projected);
    if (impl.up_gate && rows == 1 && normalized.w == static_cast<int>(impl.hidden * impl.copies))
    {
        ncnn::vk_constant_type constants[5];
        constants[0].u32 = impl.hidden;
        constants[1].u32 = impl.down_columns;
        constants[2].u32 = impl.copies;
        constants[3].u32 = 1;
        constants[4].u32 = projected.w / 4;
        record_dispatch(cmd, impl.up_gate, {impl.up->d->storage, projected, normalized, injection, reduced},
                        {1, 1, 1, 0, 0}, constants, (impl.hidden + 3u) / 4u);
        return true;
    }

    if (!residual_allocate(activated, impl.down_columns, rows, impl.context))
        return false;
    const bool inject_tail = fused && rows > 1 && impl.down_columns >= impl.copies;
    residual_record(impl.pipeline.get(), inject_tail ? 10 : 1, impl.hidden, impl.copies, rows, impl.down_columns,
                    0, 0, {projected, projected, projected, projected, inject_tail ? injection : projected, activated, projected}, cmd,
                    0, 0, 0, 0, projected.w, 0);
    if (impl.inject)
    {
        if (!impl.inject->record_forward(normalized, raw_inject, cmd))
            return false;
        storage.push_back(raw_inject);
    }
    if (has_inject && !inject_tail)
    {
        const auto& src = fused ? projected : raw_inject;
        residual_record(impl.pipeline.get(), 2, impl.hidden, impl.copies, rows, impl.copies,
                        0, 0, {src, src, src, src, src, injection, src}, cmd,
                        0, 0, 0, 0, src.w, fused ? impl.down_columns : 0);
    }

    // Each subgroup combines the four gate fragments before writing the
    // reduced row. Keep the projection and reduction separate for small batches.
    if (rows >= 512 && impl.up_gate_gemm && normalized.w == static_cast<int>(impl.hidden * impl.copies))
    {
        ncnn::vk_constant_type c[8] = {};
        c[0].u32 = normalized.w;
        c[1].u32 = rows;
        c[2].u32 = c[3].u32 = c[4].u32 = impl.down_columns;
        c[5].u32 = impl.hidden;
        c[7].u32 = impl.copies;
        record_dispatch(cmd, impl.up_gate_gemm, {impl.up->d->quantized, activated, reduced, normalized},
                        {1, 1, 0, 1}, c, impl.hidden / 16, (rows + 63) / 64);
        storage.push_back(activated);
        return true;
    }
    if (!impl.up->record_forward(activated, mixed, cmd))
        return false;
    residual_record(impl.pipeline.get(), 3, impl.hidden, impl.copies, normalized.h, impl.hidden,
                    0, 0, {normalized, mixed, mixed, mixed, mixed, reduced, normalized}, cmd);

    storage.push_back(activated);
    storage.push_back(mixed);
    return true;
}

bool GatedResidual_vulkan::record_post(const ncnn::VkMat& branch, const ncnn::VkMat& residual,
                                       const ncnn::VkMat& injection, ncnn::VkMat& output,
                                       ncnn::VkCompute& cmd, const GatedResidual_vulkan* next,
                                       ncnn::VkMat& normalized) const
{
    const auto& impl = *d;
    if (branch.h != residual.h || branch.w != static_cast<int>(impl.hidden)
        || residual.w != static_cast<int>(impl.hidden * impl.copies)
        || injection.h != residual.h || injection.w != static_cast<int>(impl.copies)
        || !residual_allocate(output, residual.w, residual.h, impl.context))
        return false;

    if (!impl.post_norm || !next || next->d->hidden != impl.hidden || next->d->copies != impl.copies
        || !residual_allocate(normalized, residual.w, residual.h, impl.context))
    {
        residual_record(impl.pipeline.get(), 4, impl.hidden, impl.copies, residual.h, residual.w,
                        0, 0, {residual, branch, injection, residual, residual, output, residual}, cmd);
        return true;
    }

    const auto& next_impl = *next->d;
    rearm_read(next_impl.norm);
    ncnn::vk_constant_type constants[5];
    constants[0].u32 = impl.hidden;
    constants[1].u32 = impl.copies;
    constants[2].u32 = static_cast<uint32_t>(residual.h);
    constants[3].f = next_impl.epsilon;
    constants[4].f = next_impl.offset;

    record_dispatch(cmd, impl.post_norm, {residual, branch, injection, next_impl.norm, output, normalized},
                    {1, 1, 1, 1, 0, 0}, constants, impl.copies, residual.h);
    return true;
}

} // namespace moe
} // namespace ncnn
