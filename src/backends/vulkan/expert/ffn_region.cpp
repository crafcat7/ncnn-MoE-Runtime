#include "backends/vulkan/expert/ffn_region.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/net/segment.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace ncnn {
namespace moe {

class ResidentFfnRegion_vulkan::Implementation
{
public:
    bool reject_wave() noexcept
    {
        if (continuation)
        {
            continuation->abort();
            failed = true;
        }
        return false;
    }

    std::shared_ptr<VulkanContext> context;
    std::shared_ptr<MoeCombine_vulkan> combiner;
    std::shared_ptr<const DeviceTensor_vulkan> source_device;
    std::shared_ptr<const DeviceTensor_vulkan> device_output;
    std::shared_ptr<GpuSegmentContinuation_vulkan> continuation;
    ActivationBuffer source;
    ActivationBuffer aggregate;
    ncnn::VkMat input;
    ncnn::VkMat pending_input;
    ncnn::VkMat input_staging;
    ncnn::VkMat combined;
    ncnn::VkMat download;
    std::vector<MoeCombineDeviceInput_vulkan> inputs;
    std::vector<ncnn::VkMat> slots;
    Span<const Output> pending;
    size_t committed = 0;
    std::vector<ncnn::VkMat> storage;
    size_t rows = 0;
    uint32_t input_columns = 0;
    uint32_t output_columns = 0;
    bool completed = false;
    bool failed = false;
    bool recording = false;

    void clear_wave() noexcept
    {
        pending = {};
        pending_input.release();
        input_staging.release();
        combined.release();
        download.release();
        storage.clear();
        recording = false;
    }
};

ResidentFfnRegion_vulkan::ResidentFfnRegion_vulkan()
    : d(new Implementation)
{
}

ResidentFfnRegion_vulkan::~ResidentFfnRegion_vulkan()
{
    if (d->continuation) d->continuation->abort();
}

bool ResidentFfnRegion_vulkan::begin(const ActivationBuffer& host, const std::shared_ptr<const DeviceTensor_vulkan>& device,
                                     size_t expert_count, uint32_t output_columns)
{
    const size_t rows = device ? device->rows() : host.rows();
    const uint32_t cols = device ? device->columns() : host.columns();
    const uint32_t limit = std::numeric_limits<int>::max();
    if (d->completed || !d->inputs.empty() || !expert_count || !rows || rows > limit
        || !cols || cols > limit || !output_columns || output_columns > limit)
        return false;

    if (device)
    {
        const ncnn::VkMat* value = device->value();
        if (!value || !device->context() || value->dims != 2 || value->elempack != 1 || value->elemsize != sizeof(float)
            || value->w != static_cast<int>(cols) || value->h != static_cast<int>(rows))
            return false;
        d->context = device->context();
        d->source_device = device;
    }
    else
    {
        if (host.dtype() != DType::Float32)
            return false;
        d->source = host;
    }
    d->rows = rows;
    d->input_columns = cols;
    d->output_columns = output_columns;
    d->inputs.resize(expert_count);
    return true;
}

size_t ResidentFfnRegion_vulkan::rows() const noexcept
{
    return d->rows;
}

uint32_t ResidentFfnRegion_vulkan::columns() const noexcept
{
    return d->input_columns;
}

bool ResidentFfnRegion_vulkan::set_continuation(std::shared_ptr<GpuSegmentContinuation_vulkan> continuation)
{
    if (!continuation || d->continuation || d->failed
        || !d->source_device || !d->context
        || continuation->context() != d->context || d->committed || d->recording || d->completed)
        return false;

    d->continuation = std::move(continuation);
    return true;
}

bool ResidentFfnRegion_vulkan::finish(ActivationBuffer& host, std::shared_ptr<const DeviceTensor_vulkan>& device)
{
    if (!d->completed || d->failed)
        return false;
    if (d->source_device)
    {
        if (!d->continuation && !d->device_output)
            return false;
        device = std::move(d->device_output);
        d->source_device.reset();
        d->continuation.reset();
    }
    else
    {
        if (d->aggregate.rows() != d->rows || d->aggregate.columns() != d->output_columns)
            return false;
        host.swap(d->aggregate);
        d->aggregate.clear();
        // A long prefill should not pin a second copy of the prompt.
        if (d->rows == 1)
            d->source.clear();
        else
            d->source = {};
    }

    d->combiner.reset();
    d->context.reset();
    d->completed = false;
    d->committed = 0;
    return true;
}

bool ResidentFfnRegion_vulkan::bind_context(const std::shared_ptr<VulkanContext>& context,
                                            const std::shared_ptr<MoeCombine_vulkan>& combiner)
{
    if (!context || !combiner || (d->context && d->context != context))
        return d->reject_wave();

    d->context = context;
    d->combiner = combiner;
    return true;
}

bool ResidentFfnRegion_vulkan::record_input(ncnn::VkMat& input, ncnn::VkCompute& command,
                                            const ncnn::Option& option, bool& uploaded)
{
    uploaded = false;
    if (!d->context || d->completed || d->recording || d->failed)
        return d->reject_wave();

    d->recording = true;

    if (d->source_device)
    {
        if (d->source_device->context() != d->context || !d->source_device->value())
            return d->reject_wave();
        d->source_device->prepare_read();
        input = *d->source_device->value();
        return true;
    }

    if (!d->input.empty())
    {
        rearm_read(d->input);
        input = d->input;
        return true;
    }

    if (!fill_staging_upload(d->source, d->input_staging, option.staging_vkallocator)
        || !record_mapped_upload(d->input_staging, d->pending_input, command, option))
        return d->reject_wave();

    input = d->pending_input;
    uploaded = true;
    return true;
}

bool ResidentFfnRegion_vulkan::submit(Span<const Output> outputs, ncnn::VkCompute& command,
                                      const ncnn::Option& option, bool& downloaded)
{
    downloaded = false;
    if (!d->recording || outputs.empty() || !d->pending.empty() || !d->combiner || d->failed)
        return d->reject_wave();

    // Index directly in canonical expert order. An occupied slot also
    // detects duplicate experts within or across waves.
    d->pending = outputs;
    for (const Output& output : outputs)
    {
        if (output.index >= d->inputs.size() || d->inputs[output.index].value
            || output.value.empty() || output.value.h <= 0 || static_cast<size_t>(output.value.h) != output.routes.size())
            return d->reject_wave();
        for (const ExpertRoute& route : output.routes)
            if (route.token_index >= d->rows)
                return d->reject_wave();
        d->inputs[output.index] = {&output.value, output.routes};
    }

    const bool last = d->committed + outputs.size() == d->inputs.size();
    uint64_t dispatches = 0;
    if (last)
    {
        if (!d->combiner->record_device_inputs(d->inputs, d->rows, d->output_columns, d->combined,
                                               command, d->storage, nullptr, &dispatches)
            || d->combined.empty() || d->combined.w != static_cast<int>(d->output_columns)
            || d->combined.h != static_cast<int>(d->rows))
            return d->reject_wave();

        if (d->continuation)
        {
            if (!d->continuation->record(d->combined, command, option))
                return d->reject_wave();
            d->continuation->mark_submit_attempted();
        }
        else if (!d->source_device)
        {
            if (!prepare_staging_batch(d->download, d->rows, d->output_columns, option.staging_vkallocator)
                || !record_staging_download(d->combined, d->rows, d->output_columns, d->download,
                                            command, d->context->device(), option))
                return d->reject_wave();
            downloaded = true;
        }
    }

    if (submit_wait(command, d->context->device()) != 0)
        return d->reject_wave();

    if (last)
    {
        if (d->continuation)
        {
            if (!d->continuation->mark_completed()) return d->reject_wave();
        }
        else if (downloaded)
        {
            d->aggregate.reset(d->rows, d->output_columns, false);
            if (!copy_staging_to_cpu_batch(d->download, d->aggregate))
                return d->reject_wave();
        }
        else
        {
            auto completed = std::make_shared<DeviceTensor_vulkan>();
            if (!completed->assign_completed(d->combined, d->context))
                return d->reject_wave();
            d->device_output = std::move(completed);
        }
        d->context->runtime_state().dispatches += dispatches;
        d->input.release();
        d->inputs.clear();
        d->slots.clear();
    }
    else
    {
        if (!d->pending_input.empty())
            d->input = d->pending_input;
        // Only earlier waves need to retain a view beyond this fence.
        d->slots.resize(d->inputs.size());
        for (const Output& output : d->pending)
        {
            auto& value = d->slots[output.index];
            value = output.value;
            rearm_read(value);
            d->inputs[output.index].value = &value;
        }
        d->committed += d->pending.size();
    }
    d->completed = last;
    d->clear_wave();
    return true;
}

void ResidentFfnRegion_vulkan::abort_wave() noexcept
{
    (void)d->reject_wave();
    for (const Output& output : d->pending)
        if (output.index < d->inputs.size() && d->inputs[output.index].value == &output.value)
            d->inputs[output.index] = {};
    d->clear_wave();
}

} // namespace moe
} // namespace ncnn
