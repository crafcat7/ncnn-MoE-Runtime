#include "backends/vulkan/layer/moecombine_vulkan.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "kernels/vulkan/moe_combine.comp.hex.h"
#include "kernels/vulkan/moe_combine_single_row.comp.hex.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <new>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class MoeCombinePending_vulkan::Implementation
{
public:
    struct Input
    {
        ActivationBuffer host;
        std::shared_ptr<const DeviceTensor_vulkan> device;
        ExpertRoute single_route;
        std::vector<ExpertRoute> routes;
    };

    std::shared_ptr<VulkanContext> context;
    std::vector<Input> inputs;
    ActivationBuffer shared_host;
    std::shared_ptr<const DeviceTensor_vulkan> shared_device;
    size_t rows = 0;
    uint32_t columns = 0;
};

MoeCombinePending_vulkan::MoeCombinePending_vulkan()
    : d(new Implementation)
{
}

MoeCombinePending_vulkan::~MoeCombinePending_vulkan()
{
}

size_t MoeCombinePending_vulkan::rows() const noexcept
{
    return d->rows;
}

uint32_t MoeCombinePending_vulkan::columns() const noexcept
{
    return d->columns;
}

class MoeCombine_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    ncnn::Option opt;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    std::shared_ptr<ncnn::Pipeline> single_row_pipeline;
};

MoeCombine_vulkan::MoeCombine_vulkan()
    : d(new Implementation)
{
}

MoeCombine_vulkan::~MoeCombine_vulkan()
{
}

std::shared_ptr<MoeCombine_vulkan> MoeCombine_vulkan::create(std::shared_ptr<VulkanContext> context)
{
    if (!context)
        return {};

    // Declare the owner before locking: on failure its pipeline deleter must
    // run after the command lock is released.
    auto result = std::shared_ptr<MoeCombine_vulkan>(new MoeCombine_vulkan);
    auto& impl = *result->d;
    impl.context = std::move(context);
    impl.opt = make_vk_opt(*impl.context);

    Mutex& cmd_mutex = impl.context->command_mutex();
    cmd_mutex.lock();
    bool ok = false;
    try
    {
        if (create_pipeline(impl.context, moe_combine_shader,
                            static_cast<int>(sizeof(moe_combine_shader) - 1),
                            impl.opt, 0, 0, 128, impl.pipeline))
        {
            ok = true;
            // The compact shader binds four sources and one output. Limits are cached
            // device properties; unsupported devices retain the existing GPU CSR plan.
            const auto& limits = impl.context->device()->info.physicalDeviceProperties().limits;
            if (limits.maxPerStageDescriptorStorageBuffers >= 5
                && limits.maxDescriptorSetStorageBuffers >= 5)
            {
                if (!create_pipeline(impl.context, moe_combine_single_row_shader,
                                     static_cast<int>(sizeof(moe_combine_single_row_shader) - 1),
                                     impl.opt, 0, 0, 128, impl.single_row_pipeline))
                    ok = false;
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

bool MoeCombine_vulkan::supports_grouped_single_row() const noexcept
{
    return static_cast<bool>(d->single_row_pipeline);
}

const std::shared_ptr<ncnn::Pipeline>& MoeCombine_vulkan::pipeline() const noexcept
{
    return d->pipeline;
}

bool MoeCombine_vulkan::forward(Span<const MoeCombineInput_vulkan> inputs,
                                size_t rows, uint32_t columns,
                                const ActivationBuffer* shared_host,
                                std::shared_ptr<const DeviceTensor_vulkan> shared_device,
                                std::shared_ptr<DeviceTensor_vulkan>& output)
{
    std::shared_ptr<VulkanContext> context;
    if (shared_device && !shared_device->empty())
        context = shared_device->context();
    for (const auto& input : inputs)
    {
        if (!input.device || input.device->empty())
            continue;
        if (context && context != input.device->context())
            return false;
        context = input.device->context();
    }
    if (!context)
        return false;

    const auto prepared = create(std::move(context));
    return prepared && prepared->combine(inputs, rows, columns, shared_host, std::move(shared_device), output);
}

bool MoeCombine_vulkan::record_inputs(Span<const MoeCombineInput_vulkan> inputs,
                                      size_t rows, uint32_t columns,
                                      const ActivationBuffer* shared_host,
                                      const std::shared_ptr<const DeviceTensor_vulkan>& shared_device,
                                      ncnn::VkMat& combined, ncnn::VkCompute& cmd,
                                      std::vector<ncnn::VkMat>& temporaries, uint64_t& uploads) const
{
    const auto& context = d->context;
    const auto& opt = d->opt;
    const bool has_shared_device = shared_device && !shared_device->empty();
    const bool has_shared_host = shared_host && shared_host->rows() != 0;
    if (inputs.empty() && !has_shared_device && !has_shared_host)
        return false;

    temporaries.reserve(temporaries.size() + inputs.size() * 2 + 2);
    std::vector<ncnn::VkMat> uploaded_inputs;
    uploaded_inputs.reserve(inputs.size());
    for (const auto& input : inputs)
    {
        if (input.device && !input.device->empty())
        {
            input.device->prepare_read();
            uploaded_inputs.push_back(*input.device->value());
        }
        else
        {
            if (!input.host)
                return false;
            temporaries.emplace_back();
            auto& staging = temporaries.back();
            ncnn::VkMat source;
            if (!fill_staging_upload(*input.host, staging, context->staging_allocator())
                || !record_mapped_upload(staging, source, cmd, opt))
                return false;
            temporaries.push_back(source);
            uploaded_inputs.push_back(std::move(source));
            ++uploads;
        }
    }

    std::vector<MoeCombineDeviceInput_vulkan> device_views;
    device_views.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i)
        device_views.push_back({&uploaded_inputs[i], inputs[i].routes});

    ncnn::VkMat shared_mat;
    if (has_shared_device)
    {
        shared_device->prepare_read();
        shared_mat = *shared_device->value();
    }
    else if (has_shared_host)
    {
        temporaries.emplace_back();
        auto& staging = temporaries.back();
        if (!fill_staging_upload(*shared_host, staging, context->staging_allocator())
            || !record_mapped_upload(staging, shared_mat, cmd, opt))
            return false;
        temporaries.push_back(shared_mat);
        ++uploads;
    }

    return record_device_inputs(device_views, rows, columns, combined, cmd, temporaries,
                                (has_shared_device || has_shared_host) ? &shared_mat : nullptr, nullptr);
}

bool MoeCombine_vulkan::record(const MoeCombinePending_vulkan& pending, ncnn::VkMat& output,
                               ncnn::VkCompute& command, std::vector<ncnn::VkMat>& storage,
                               uint64_t& uploads) const
{
    std::vector<MoeCombineInput_vulkan> views;
    views.reserve(pending.d->inputs.size());
    for (const auto& input : pending.d->inputs)
    {
        const Span<const ExpertRoute> routes = input.routes.empty()
                                                   ? Span<const ExpertRoute>(&input.single_route, 1)
                                                   : Span<const ExpertRoute>(input.routes);
        views.push_back({&input.host, input.device, routes});
    }

    return record_inputs(views, pending.rows(), pending.columns(), &pending.d->shared_host,
                         pending.d->shared_device, output, command, storage, uploads);
}

bool MoeCombine_vulkan::record_device_inputs(Span<const MoeCombineDeviceInput_vulkan> inputs,
                                             size_t rows, uint32_t columns, ncnn::VkMat& output,
                                             ncnn::VkCompute& command, std::vector<ncnn::VkMat>& storage,
                                             const ncnn::VkMat* shared, uint64_t* recorded_dispatches) const
{
    output.create(static_cast<int>(columns), static_cast<int>(rows), sizeof(float), d->context->blob_allocator());
    if (output.empty())
        return false;

    const bool single_row = rows == 1 && !inputs.empty() && d->single_row_pipeline
                            && std::all_of(inputs.begin(), inputs.end(), [](const MoeCombineDeviceInput_vulkan& input) {
                                   return input.routes.size() == 1 && input.routes.front().token_index == 0;
                               });
    if (single_row)
    {
        std::vector<ncnn::vk_constant_type> constants(7);
        constants[0].u32 = columns;
        ncnn::VkMat dispatcher;
        dispatcher.w = static_cast<int>(columns);
        dispatcher.h = 1;
        dispatcher.c = 1;

        uint64_t dispatches = 0;
        for (size_t first = 0; first < inputs.size(); first += 4)
        {
            const size_t count = std::min(size_t(4), inputs.size() - first);
            std::vector<ncnn::VkMat> bindings(5);
            for (size_t slot = 0; slot < 4; ++slot)
            {
                // Unused descriptors still bind a valid read-only source.
                bindings[slot] = *inputs[first + std::min(slot, count - 1)].value;
                constants[3 + slot].f = slot < count ? inputs[first + slot].routes.front().weight : 0.0f;
            }
            bindings[4] = output;
            constants[1].u32 = static_cast<uint32_t>(count);
            constants[2].u32 = static_cast<uint32_t>(first == 0);
            command.record_pipeline_readonly(d->single_row_pipeline.get(), bindings, {1, 1, 1, 1, 0}, constants, dispatcher);
            ++dispatches;
        }

        if (shared)
        {
            std::vector<ncnn::vk_constant_type> shared_constants(5);
            shared_constants[0].u32 = columns;
            shared_constants[1].u32 = 1;
            shared_constants[2].u32 = 0;
            shared_constants[3].u32 = 1;
            shared_constants[4].u32 = 0;
            command.record_pipeline_readonly(d->pipeline.get(), {*shared, *shared, output}, {1, 1, 0}, shared_constants, dispatcher);
            ++dispatches;
        }

        if (recorded_dispatches)
            *recorded_dispatches = dispatches;
        return true;
    }

    ncnn::VkMat dispatcher;
    dispatcher.w = static_cast<int>(columns);
    dispatcher.h = static_cast<int>(std::min(rows, size_t(65535)));
    dispatcher.c = static_cast<int>((rows + 65534) / 65535);

    // Fast path: every routed Expert output is a row view of one contiguous wave
    // buffer. Build one global-route CSR (pairs hold the global source row) and
    // combine all Experts with a single dispatch instead of one per Expert.
    if (rows > 1 && inputs.size() > 1)
    {
        const size_t row_bytes = static_cast<size_t>(columns) * sizeof(float);
        const ncnn::VkMat* first_value = inputs.front().value;
        bool contiguous = row_bytes != 0 && first_value != nullptr && !first_value->empty()
                          && first_value->dims == 2 && first_value->w == static_cast<int>(columns)
                          && first_value->elemsize == sizeof(float) && first_value->elempack == 1;
        std::vector<size_t> row_offsets(inputs.size());
        size_t total_source_rows = 0;
        size_t total_routes = 0;
        if (contiguous)
        {
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                const ncnn::VkMat* value = inputs[i].value;
                if (value == nullptr || value->empty() || value->data != first_value->data
                    || value->dims != 2 || value->w != static_cast<int>(columns) || value->h <= 0
                    || value->h != static_cast<int>(inputs[i].routes.size())
                    || (value->offset % row_bytes) != 0)
                {
                    contiguous = false;
                    break;
                }
                row_offsets[i] = value->offset / row_bytes;
                total_source_rows = std::max(total_source_rows, row_offsets[i] + static_cast<size_t>(value->h));
                total_routes += inputs[i].routes.size();
            }
        }
        if (contiguous && total_source_rows >= rows)
        {
            const size_t offset_words = rows + 1;
            ncnn::VkMat staging;
            staging.create(static_cast<int>(offset_words + total_routes * 2), sizeof(uint32_t),
                           d->context->staging_allocator());
            if (staging.empty() || !staging.mapped_ptr())
                return false;
            uint32_t* values = static_cast<uint32_t*>(staging.mapped_ptr());
            std::fill_n(values, offset_words, uint32_t(0));
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                const MoeCombineDeviceInput_vulkan& input = inputs[i];
                for (size_t j = 0; j < input.routes.size(); ++j)
                    ++values[input.routes[j].token_index + 1];
            }
            for (size_t row = 1; row <= rows; ++row)
                values[row] += values[row - 1];
            std::vector<uint32_t> next(rows);
            std::copy_n(values, rows, next.begin());
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                for (size_t index = 0; index < inputs[i].routes.size(); ++index)
                {
                    const ExpertRoute& route = inputs[i].routes[index];
                    // Stable insertion keeps the per-token summation order
                    // identical to the per-Expert dispatch sequence.
                    const size_t destination = offset_words + next[route.token_index]++ * size_t(2);
                    values[destination] = static_cast<uint32_t>(row_offsets[i] + index);
                    values[destination + 1] = bit_cast_f32_to_u32(route.weight);
                }
            }
            ncnn::VkMat routes;
            if (!record_mapped_upload(staging, routes, command, d->opt))
                return false;
            storage.push_back(staging);
            storage.push_back(routes);

            ncnn::VkMat source = *first_value;
            source.offset = 0;
            source.h = static_cast<int>(total_source_rows);
            source.cstep = static_cast<size_t>(source.w) * total_source_rows;
#if NCNN_BATCH
            source.nstep = source.cstep;
#endif
            std::vector<ncnn::VkMat> bindings(3);
            bindings[0] = source;
            bindings[1] = routes;
            bindings[2] = output;
            std::vector<unsigned char> readonly(3, 1);
            readonly[2] = 0;
            std::vector<ncnn::vk_constant_type> constants(5);
            constants[0].u32 = columns;
            constants[1].u32 = static_cast<uint32_t>(rows);
            constants[2].u32 = static_cast<uint32_t>(total_routes);
            constants[3].u32 = 2;
            constants[4].u32 = 1;
            command.record_pipeline_readonly(d->pipeline.get(), bindings, readonly, constants, dispatcher);
            uint64_t dispatches = 1;
            if (shared)
            {
                constants[2].u32 = 0;
                constants[3].u32 = 1;
                constants[4].u32 = 0;
                command.record_pipeline_readonly(d->pipeline.get(), {*shared, *shared, output}, {1, 1, 0},
                                                 constants, dispatcher);
                ++dispatches;
            }
            if (recorded_dispatches)
                *recorded_dispatches = dispatches;
            return true;
        }
    }

    storage.reserve(storage.size() + inputs.size() * 2);
    std::vector<ncnn::vk_constant_type> constants(5);
    constants[0].u32 = columns;
    constants[1].u32 = static_cast<uint32_t>(rows);
    // Mode 2 routes are stable per-token CSR: offsets[rows + 1], followed
    // by (source row, weight) pairs. Each output visits only its own routes.
    constants[3].u32 = 2;

    // Pack every input's CSR route table into one host staging buffer and upload
    // it with a single clone: the per-Expert upload used to record one extra copy
    // dispatch per active Expert (~125/layer in prefill).
    const size_t offset_words = rows + 1;
    std::vector<size_t> route_offsets(inputs.size());
    size_t total_words = 0;
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        route_offsets[i] = total_words;
        total_words += offset_words + inputs[i].routes.size() * 2;
    }
    ncnn::VkMat all_staging;
    all_staging.create(static_cast<int>(total_words), sizeof(uint32_t), d->context->staging_allocator());
    if (all_staging.empty() || !all_staging.mapped_ptr())
        return false;
    auto* all_values = static_cast<uint32_t*>(all_staging.mapped_ptr());
    std::vector<uint32_t> next(rows);
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        const MoeCombineDeviceInput_vulkan& input = inputs[i];
        uint32_t* values = all_values + route_offsets[i];
        std::fill_n(values, offset_words, uint32_t(0));
        for (const auto& route : input.routes)
            ++values[route.token_index + 1];
        for (size_t row = 1; row <= rows; ++row)
            values[row] += values[row - 1];
        std::copy_n(values, rows, next.begin());
        for (size_t index = 0; index < input.routes.size(); ++index)
        {
            // Stable insertion preserves repeated routes' original summation
            // order within this Expert, even when token ids are unsorted.
            const size_t destination = offset_words + next[input.routes[index].token_index]++ * size_t(2);
            values[destination] = static_cast<uint32_t>(index);
            values[destination + 1] = bit_cast_f32_to_u32(input.routes[index].weight);
        }
    }
    ncnn::VkMat all_routes;
    if (!record_mapped_upload(all_staging, all_routes, command, d->opt))
        return false;
    storage.push_back(all_staging);
    storage.push_back(all_routes);

    bool initialize = true;
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        ncnn::VkMat routes = all_routes;
        routes.offset += route_offsets[i] * sizeof(uint32_t);
        constants[2].u32 = static_cast<uint32_t>(inputs[i].routes.size());
        constants[4].u32 = static_cast<uint32_t>(initialize);
        command.record_pipeline_readonly(d->pipeline.get(), {*inputs[i].value, routes, output}, {1, 1, 0},
                                         constants, dispatcher);
        initialize = false;
    }

    if (shared)
    {
        // Match the CPU order: all routed Experts, then the Shared Expert.
        constants[2].u32 = 0;
        constants[3].u32 = 1;
        constants[4].u32 = static_cast<uint32_t>(initialize);
        command.record_pipeline_readonly(d->pipeline.get(), {*shared, *shared, output}, {1, 1, 0}, constants, dispatcher);
    }

    if (recorded_dispatches)
        *recorded_dispatches = inputs.size() + static_cast<uint64_t>(shared != nullptr);
    return true;
}

std::shared_ptr<MoeCombinePending_vulkan> MoeCombine_vulkan::prepare(Span<const MoeCombineInput_vulkan> inputs,
                                                                     size_t rows, uint32_t columns,
                                                                     const ActivationBuffer* shared_host,
                                                                     std::shared_ptr<const DeviceTensor_vulkan> shared_device) const
{
    try
    {
        auto pending = std::shared_ptr<MoeCombinePending_vulkan>(new MoeCombinePending_vulkan);
        pending->d->context = d->context;
        pending->d->rows = rows;
        pending->d->columns = columns;
        pending->d->inputs.reserve(inputs.size());
        for (const auto& input : inputs)
        {
            pending->d->inputs.emplace_back();
            auto& owned = pending->d->inputs.back();
            if (input.routes.size() == 1)
                owned.single_route = input.routes.front();
            else
                owned.routes.assign(input.routes.begin(), input.routes.end());

            if (input.device && !input.device->empty())
                owned.device = input.device;
            else
                owned.host = *input.host;
        }

        if (shared_device && !shared_device->empty())
            pending->d->shared_device = std::move(shared_device);
        else if (shared_host && shared_host->rows() != 0)
            pending->d->shared_host = *shared_host;

        return pending;
    }
    catch (const std::bad_alloc&)
    {
        return {};
    }
}

bool MoeCombine_vulkan::combine(Span<const MoeCombineInput_vulkan> inputs,
                                size_t rows, uint32_t columns,
                                const ActivationBuffer* shared_host,
                                std::shared_ptr<const DeviceTensor_vulkan> shared_device,
                                std::shared_ptr<DeviceTensor_vulkan>& output) const
{
    VkTransferLease lease = d->context->acquire_transfer_slot();
    VkTransferSlot& slot = lease.slot();
    VulkanRuntimeState& state = d->context->runtime_state();
    Mutex& cmd_mutex = d->context->command_mutex();
    cmd_mutex.lock();
    bool ok = false;
    try
    {
        if (!slot.command_used || slot.command->reset() == 0)
        {
            slot.command_used = true;

            ncnn::VkCompute& cmd = *slot.command;
            ncnn::VkMat combined;
            std::vector<ncnn::VkMat> storage;
            uint64_t uploads = 0;
            if (record_inputs(inputs, rows, columns, shared_host, shared_device,
                              combined, cmd, storage, uploads)
                && submit_wait(cmd, d->context->device()) == 0)
            {
                auto completed = std::make_shared<DeviceTensor_vulkan>();
                if (completed->assign_completed(combined, d->context))
                {
                    ++state.compute_submissions;
                    state.batch_uploads += uploads;
                    output = std::move(completed);
                    ok = true;
                }
            }
        }
    }
    catch (...)
    {
        cmd_mutex.unlock();
        throw;
    }
    cmd_mutex.unlock();
    return ok;
}

bool MoeCombine_vulkan::materialize(const DeviceTensor_vulkan& input, ActivationBuffer& output)
{
    return input.materialize(output);
}

} // namespace moe
} // namespace ncnn
