#include "backends/vulkan/layer/moecombine_vulkan.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "kernels/vulkan/moe_combine.comp.hex.h"
#include "kernels/vulkan/moe_combine_single_row.comp.hex.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <climits>
#include <new>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class MoeCombinePending_vulkan::Implementation
{
public:
    std::vector<MoeCombineInput_vulkan> inputs;
    std::vector<ExpertRoute> routes;
    std::vector<ActivationBuffer> host;
    std::vector<DeviceTensor_vulkan> device;
    ActivationBuffer shared_host;
    std::shared_ptr<const DeviceTensor_vulkan> shared_device;
    size_t rows = 0;
    uint32_t columns = 0;
};

MoeCombinePending_vulkan::MoeCombinePending_vulkan() = default;
MoeCombinePending_vulkan::~MoeCombinePending_vulkan() = default;

bool MoeCombinePending_vulkan::empty() const noexcept
{
    return !d || !d->rows;
}

void MoeCombinePending_vulkan::reset()
{
    if (!d) return;
    d->inputs.clear();
    d->device.clear();
    d->shared_device.reset();
    // Retain single-token slots without pinning an entire prefill.
    if (d->rows > 1)
    {
        d->host.clear();
        d->shared_host = {};
        d->routes.clear();
    }
    else
        d->shared_host.clear();
    d->rows = 0;
}

class MoeCombine_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    ncnn::Option opt;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    std::shared_ptr<ncnn::Pipeline> single_row_pipeline;
    std::vector<MoeCombineDeviceInput_vulkan> views;

    struct Batch
    {
        size_t end;
        size_t rows;
        size_t routes;
    };
    std::vector<Batch> batches;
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
        ok = create_pipeline(impl.context, moe_combine_shader,
                             static_cast<int>(sizeof(moe_combine_shader) - 1),
                             impl.opt, 0, 0, 128, impl.pipeline);
        // The CSR pipeline also handles single rows if the compact shader is unavailable.
        const auto& limits = impl.context->device()->info.physicalDeviceProperties().limits;
        if (ok && limits.maxPerStageDescriptorStorageBuffers >= 5 && limits.maxDescriptorSetStorageBuffers >= 5)
        {
            (void)create_pipeline(impl.context, moe_combine_single_row_shader,
                                  static_cast<int>(sizeof(moe_combine_single_row_shader) - 1),
                                  impl.opt, 0, 0, 128, impl.single_row_pipeline);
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

    const size_t start = temporaries.size();
    auto& views = d->views;
    views.clear();
    views.reserve(inputs.size());
    for (const auto& input : inputs)
    {
        if (input.device && !input.device->empty())
        {
            const auto* value = input.device->value();
            if (!value || input.device->context() != context)
                return false;
            rearm_read(*value);
            views.push_back({value, input.routes});
            continue;
        }
        if (!input.host)
            return false;
        // Keep uploaded views stable. A device-only batch needs no staging slots.
        if (temporaries.size() == start)
            temporaries.reserve(temporaries.size() + inputs.size() * 2 + 2);
        temporaries.emplace_back();
        auto& staging = temporaries.back();
        temporaries.emplace_back();
        auto& source = temporaries.back();
        if (!fill_staging_upload(*input.host, staging, context->staging_allocator())
            || !record_mapped_upload(staging, source, cmd, opt))
            return false;
        views.push_back({&source, input.routes});
        ++uploads;
    }

    ncnn::VkMat shared_mat;
    if (has_shared_device)
    {
        const auto* value = shared_device->value();
        if (!value || shared_device->context() != context)
            return false;
        rearm_read(*value);
        shared_mat = *value;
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

    return record_device_inputs(views, rows, columns, combined, cmd,
                                (has_shared_device || has_shared_host) ? &shared_mat : nullptr, nullptr);
}

bool MoeCombine_vulkan::record(const MoeCombinePending_vulkan& pending, ncnn::VkMat& output,
                               ncnn::VkCompute& command, std::vector<ncnn::VkMat>& storage,
                               uint64_t& uploads) const
{
    if (pending.empty()) return false;
    const auto& batch = *pending.d;
    return record_inputs(batch.inputs, batch.rows, batch.columns, &batch.shared_host,
                         batch.shared_device, output, command, storage, uploads);
}

bool MoeCombine_vulkan::record_device_inputs(Span<const MoeCombineDeviceInput_vulkan> inputs,
                                             size_t rows, uint32_t columns, ncnn::VkMat& output,
                                             ncnn::VkCompute& command, const ncnn::VkMat* shared,
                                             uint64_t* recorded_dispatches) const
{
    if (!rows || rows > INT_MAX || !columns || columns > INT_MAX
        || (shared && (shared == &output || !fp32_matrix(*shared, columns, true) || static_cast<size_t>(shared->h) != rows)))
        return false;
    if (recorded_dispatches)
        *recorded_dispatches = 0;
    if (inputs.empty())
    {
        if (!shared)
            return false;
        output = *shared;
        return true;
    }

    bool single = rows == 1 && d->single_row_pipeline;
    for (const auto& input : inputs)
    {
        if (!input.value || input.value == &output || !fp32_matrix(*input.value, columns, true)
            || static_cast<size_t>(input.value->h) != input.routes.size())
            return false;
        single = single && input.routes.size() == 1 && input.routes.front().token_index == 0;
    }

    if (!shared && inputs.size() == 1 && inputs.front().value->dims == 2 && inputs.front().routes.size() == rows)
    {
        bool identity = true;
        for (size_t row = 0; row < inputs[0].routes.size(); ++row)
        {
            if (inputs[0].routes[row].token_index != static_cast<uint32_t>(row)
                || inputs[0].routes[row].weight != 1.0f)
            {
                identity = false;
                break;
            }
        }
        if (identity)
        {
            output = *inputs[0].value;
            return true;
        }
    }

    // An earlier identity result can still share the expert's storage.
    if (output.data && (!output.refcount || NCNN_XADD(output.refcount, 0) != 1))
        output.release();
    output.create(static_cast<int>(columns), static_cast<int>(rows), sizeof(float), d->context->blob_allocator());
    if (output.empty())
        return false;

    const uint32_t groups = (columns + 127u) / 128u;
    if (single)
    {
        ncnn::vk_constant_type constants[12] = {};
        constants[0].u32 = columns;

        // Grouped decode returns eight views of one allocation. Keep route
        // order even if the cache returned the rows in a different order.
        const size_t row_bytes = static_cast<size_t>(columns) * sizeof(float);
        const auto* first_row = inputs.front().value;
        if (inputs.size() == 8 && row_bytes <= first_row->data->capacity / 8
            && row_bytes <= d->context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange / 8)
        {
            uint32_t order = 0;
            size_t i = 0;
            for (; i < 8; ++i)
            {
                const auto* src = inputs[i].value;
                if (src->data != first_row->data || src->offset % row_bytes || src->offset / row_bytes >= 8)
                    break;
                order |= static_cast<uint32_t>(src->offset / row_bytes) << (3 * i);
                constants[3 + i].f = inputs[i].routes.front().weight;
            }
            if (i == 8)
            {
                ncnn::VkMat src = *first_row;
                src.offset = 0;
                src.h = 8;
                src.cstep = 8 * static_cast<size_t>(columns);
#if NCNN_BATCH
                src.nstep = src.cstep;
#endif
                constants[1].u32 = 8;
                constants[2].u32 = shared != nullptr;
                constants[11].u32 = order;
                record_dispatch(command, d->single_row_pipeline, {src, shared ? *shared : src, src, src, output},
                                {1, 1, 1, 1, 0}, constants, groups);
                if (recorded_dispatches) *recorded_dispatches = 1;
                return true;
            }
        }

        uint64_t dispatches = 0;
        for (size_t first = 0; first < inputs.size(); first += 4)
        {
            const size_t count = std::min(size_t(4), inputs.size() - first);
            constants[1].u32 = static_cast<uint32_t>(count);
            constants[2].u32 = static_cast<uint32_t>(first == 0);
            // Bind a valid buffer even for unused descriptors.
            const ncnn::VkMat* src[4];
            for (size_t slot = 0; slot < 4; ++slot)
            {
                const auto& input = inputs[first + std::min(slot, count - 1)];
                src[slot] = input.value;
                constants[3 + slot].f = input.routes.front().weight;
            }
            record_dispatch(command, d->single_row_pipeline, {*src[0], *src[1], *src[2], *src[3], output},
                            {1, 1, 1, 1, 0}, constants, groups);
            ++dispatches;
        }

        if (shared)
        {
            constants[1].u32 = 1;
            constants[2].u32 = 0;
            constants[3].u32 = 1;
            constants[4].u32 = 0;
            record_dispatch(command, d->pipeline, {*shared, *shared, output}, {1, 1, 0}, {constants, 5}, groups);
            ++dispatches;
        }

        if (recorded_dispatches)
            *recorded_dispatches = dispatches;
        return true;
    }

    // Each wave owns its output buffer. Merge adjacent views of the same
    // allocation without reordering the contributions to any token.
    const size_t range = d->context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    const size_t row_bytes = static_cast<size_t>(columns) * sizeof(float);
    auto& batches = d->batches;
    batches.clear();
    batches.reserve(inputs.size());
    const ncnn::VkBufferMemory* prev = nullptr;
    size_t route_count = 0;
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        const auto& input = inputs[i];
        const auto* value = input.value;
        const bool packed = rows > 1 && value->offset % row_bytes == 0
                            && value->offset <= range && input.routes.size() <= (range - value->offset) / row_bytes;
        if (!packed || prev != value->data)
            batches.push_back({0, 0, 0});
        auto& batch = batches.back();
        batch.end = i + 1;
        batch.rows = std::max(batch.rows, value->offset / row_bytes + input.routes.size());
        batch.routes += input.routes.size();
        route_count += input.routes.size();
        prev = packed ? value->data : nullptr;
    }

    const size_t offsets = rows + 1;
    const size_t words = batches.size() * offsets + 2 * route_count;
    if (words > range / sizeof(uint32_t))
        return false;
    ncnn::VkMat staging, routes;
    if (!prepare_staging_batch(staging, 1, static_cast<uint32_t>(words), d->context->staging_allocator(), sizeof(uint32_t)))
        return false;
    auto* table = static_cast<uint32_t*>(staging.mapped_ptr());
    size_t first = 0;
    for (const auto& group : batches)
    {
        const auto batch = inputs.subspan(first, group.end - first);
        std::fill_n(table, offsets, 0u);
        for (const auto& input : batch)
        {
            for (const auto& route : input.routes)
            {
                if (route.token_index >= rows)
                    return false;
                ++table[route.token_index + 1];
            }
        }

        // The cursor for each row becomes its end offset after stable insertion.
        uint32_t count = 0;
        for (size_t row = 1; row <= rows; ++row)
        {
            const uint32_t n = table[row];
            table[row] = count;
            count += n;
        }
        for (const auto& input : batch)
        {
            uint32_t index = batch.size() > 1 ? static_cast<uint32_t>(input.value->offset / row_bytes) : 0;
            for (const auto& route : input.routes)
            {
                const size_t pos = offsets + 2 * table[route.token_index + 1]++;
                table[pos] = index++;
                table[pos + 1] = bit_cast_f32_to_u32(route.weight);
            }
        }
        table += offsets + 2 * count;
        first = group.end;
    }
    if (!record_table(staging, routes, command, d->opt, *d->context))
        return false;

    // Keep the descriptor aligned by passing the table offset in words.
    const uint32_t height = static_cast<uint32_t>(std::min(rows, size_t(65535)));
    const uint32_t depth = static_cast<uint32_t>((rows + 65534) / 65535);
    ncnn::vk_constant_type constants[5];
    constants[0].u32 = columns;
    constants[1].u32 = static_cast<uint32_t>(rows);
    constants[2].u32 = 0;
    constants[3].u32 = 0;
    first = 0;
    for (const auto& group : batches)
    {
        ncnn::VkMat source = *inputs[first].value;
        if (group.end > first + 1)
        {
            source.offset = 0;
            source.h = static_cast<int>(group.rows);
            source.cstep = static_cast<size_t>(columns) * group.rows;
#if NCNN_BATCH
            source.nstep = source.cstep;
#endif
        }
        constants[4].u32 = first == 0;
        record_dispatch(command, d->pipeline, {source, routes, output}, {1, 1, 0}, constants, groups, height, depth);
        constants[2].u32 += static_cast<uint32_t>(offsets + 2 * group.routes);
        first = group.end;
    }
    if (shared)
    {
        constants[3].u32 = 1;
        constants[4].u32 = 0;
        record_dispatch(command, d->pipeline, {*shared, *shared, output}, {1, 1, 0}, constants, groups, height, depth);
    }
    command.retain_buffer(staging);
    command.retain_buffer(routes);
    if (recorded_dispatches)
        *recorded_dispatches = batches.size() + static_cast<uint64_t>(shared != nullptr);
    return true;
}

bool MoeCombinePending_vulkan::prepare(Span<const MoeCombineInput_vulkan> inputs,
                                       size_t rows, uint32_t columns, const ActivationBuffer* shared_host,
                                       std::shared_ptr<const DeviceTensor_vulkan> shared_device)
{
    if (!empty() || !rows || !columns) return false;

    size_t count = 0;
    size_t hosts = 0;
    for (const auto& input : inputs)
    {
        if (input.routes.empty() || input.routes.size() > SIZE_MAX - count)
            return false;
        count += input.routes.size();
        if (!input.device || input.device->empty())
        {
            if (!input.host || !input.host->rows()) return false;
            ++hosts;
        }
    }

    try
    {
        if (!d) d.reset(new Implementation);
        d->rows = rows;
        d->columns = columns;
        d->inputs.reserve(inputs.size());
        d->device.reserve(inputs.size() - hosts);
        if (d->host.size() < hosts) d->host.resize(hosts);
        d->routes.resize(count);

        // Keep all backing arrays stable until the command retires.
        size_t offset = 0;
        size_t host = 0;
        for (const auto& input : inputs)
        {
            const size_t n = input.routes.size();
            std::copy_n(input.routes.data(), n, d->routes.data() + offset);
            const Span<const ExpertRoute> routes(d->routes.data() + offset, n);
            if (input.device && !input.device->empty())
            {
                d->device.emplace_back(*input.device);
                d->inputs.push_back({nullptr, &d->device.back(), routes});
            }
            else
            {
                d->host[host] = *input.host;
                d->inputs.push_back({&d->host[host++], nullptr, routes});
            }
            offset += n;
        }
        if (shared_device && !shared_device->empty())
            d->shared_device = std::move(shared_device);
        else if (shared_host && shared_host->rows())
            d->shared_host = *shared_host;
        return true;
    }
    catch (const std::bad_alloc&)
    {
        reset();
        return false;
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
        (void)slot.command->reset();
        cmd_mutex.unlock();
        throw;
    }
    if (!ok)
        (void)slot.command->reset();
    cmd_mutex.unlock();
    return ok;
}

bool MoeCombine_vulkan::materialize(const DeviceTensor_vulkan& input, ActivationBuffer& output)
{
    return input.materialize(output);
}

} // namespace moe
} // namespace ncnn
