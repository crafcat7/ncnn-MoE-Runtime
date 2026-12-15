#include "backends/vulkan/expert/backend.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/expert/ffn_region.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/linear/internal.h"
#include "kernels/qnk.h"
#include "kernels/vulkan/expert_gather.comp.hex.h"
#include "kernels/vulkan/mxfp4_indexed.comp.hex.h"
#include "kernels/vulkan/mxfp4_route_aggregation.comp.hex.h"
#include "kernels/vulkan/qnk_expert_grouped.comp.hex.h"
#include "kernels/vulkan/qnk_swiglu_grouped.comp.hex.h"
#include "ncnn/moe/compat.h"

#include <command.h>
#include <gpu.h>
#include <mat.h>
#include <pipeline.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace ncnn {
namespace moe {

static const uint32_t grouped_expert_chunk = 8;
static const uint32_t grouped_expert_slots = 8;
static const uint32_t grouped_expert_tile_rows = 8;
static const uint32_t grouped_shader_unsupported = 0xffffffffu;

struct GroupedExpertPass
{
    std::shared_ptr<ncnn::Pipeline> pipeline;
    uint32_t weight_type = 0;
    uint32_t block_count = 0;
    uint32_t block_bytes = 0;
    uint32_t bias_offset = 0;
    uint32_t input_columns = 0;
    uint32_t output_columns = 0;
};

struct GroupedExpertSlot
{
    ncnn::VkMat weight_storage;
    QnkExpert_vulkan* expert = 0;
    uint32_t request_index = 0;
    uint32_t rows = 0;
};

struct GroupedSwiGLUPass
{
    std::shared_ptr<ncnn::Pipeline> pipeline;
    uint32_t intermediate_columns = 0;
    uint32_t packed_mode = 0;
    float activation_limit = 0.0f;
};

struct GroupedExpertWave
{
    GroupedExpertPass gate_up;
    GroupedExpertPass down;
    GroupedSwiGLUPass swiglu;
    std::vector<GroupedExpertSlot> gate_slots;
    std::vector<GroupedExpertSlot> down_slots;
    std::vector<uint32_t> order;
    std::vector<uint32_t> chunk_rows;
    uint32_t intermediate_columns = 0;
    uint64_t dispatch_count = 0;
    bool active = false;
};

static bool can_share_row(size_t available_rows, size_t request_count,
                          Span<const uint32_t> input_rows)
{
    if (available_rows != 1 || request_count == 0 || input_rows.size() != request_count)
        return false;
    for (size_t i = 0; i < input_rows.size(); ++i)
    {
        if (input_rows[i] != 0)
            return false;
    }
    return true;
}

static bool create_indexed_pipeline(const std::shared_ptr<VulkanContext>& context,
                                    const ncnn::Option& option,
                                    std::shared_ptr<ncnn::Pipeline>& destination)
{
    const auto spirv = context->shader_binary(mxfp4_indexed_shader,
                                              static_cast<int>(sizeof(mxfp4_indexed_shader) - 1),
                                              option, 0);
    if (!spirv || spirv->empty())
        return false;

    const uint64_t key = option.use_subgroup_ops ? 1u : 0u;
    destination = context->find_pipeline(mxfp4_indexed_shader, key);
    if (destination)
        return true;

    std::unique_ptr<ncnn::Pipeline> pipe(new ncnn::Pipeline(context->device()));
    pipe->set_optimal_local_size_xyz(32, 1, 1);
    std::vector<ncnn::vk_specialization_type> specs(1);
    specs[0].u32 = pipe->local_size_x() * pipe->local_size_y() * pipe->local_size_z();
    if (pipe->create(spirv->data(), spirv->size() * sizeof(uint32_t), specs) != 0)
        return false;

    destination = context->cache_pipeline(mxfp4_indexed_shader, key, std::shared_ptr<ncnn::Pipeline>(pipe.release()));
    return true;
}

bool VulkanExpertBackend::forward_batch(Span<const ExpertRequest> requests,
                                        Span<const Selection> selected)
{
    if (selected.empty())
        return true;

    const Mxfp4Expert_vulkan::Implementation& first_expert = *selected.front().entry->operation->d;
    const Mxfp4Linear_vulkan::Implementation& first_gate = *first_expert.gate_up->d;
    const Mxfp4Linear_vulkan::Implementation& first_down = *first_expert.down->d;

    const uint32_t input_columns = first_gate.input_columns;
    const uint32_t output_columns = first_down.output_columns;
    const auto region = requests[selected.front().request_index].region;
    if (region)
    {
        if (!resident_combiner)
            resident_combiner = MoeCombine_vulkan::create(first_gate.vulkan_context);
        if (!region->bind_context(first_gate.vulkan_context, resident_combiner))
            return false;
    }

    const uint32_t first_intermediate_columns = first_down.input_columns;
    bool use_indexed = has_flag(optimization_flags, OptimizationVulkanIndexedExperts)
                       && selected.size() >= 4
                       && selected.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())
                       && input_columns != 0 && first_intermediate_columns != 0 && output_columns != 0
                       && first_gate.indexed_storage && first_down.indexed_storage
                       && !first_gate.storage.empty() && !first_down.storage.empty();

    VulkanRuntimeState& state = first_gate.vulkan_context->runtime_state();
    bool retain_output = false;
    bool download_output = false;
    size_t total_rows = 0;
    size_t maximum_request_rows = 0;

    for (const Selection& selection : selected)
    {
        const ExpertRequest& request = requests[selection.request_index];
        const auto& expert = *selection.entry->operation->d;
        const auto& gate = *expert.gate_up->d;
        const auto& down = *expert.down->d;
        if (request.rows() > static_cast<size_t>(std::numeric_limits<int>::max()) - total_rows)
            return false;

        if (use_indexed)
        {
            if (expert.activation != first_expert.activation
                || expert.activation_limit != first_expert.activation_limit
                || !gate.indexed_storage || !down.indexed_storage
                || gate.storage.empty() || down.storage.empty()
                || gate.output_columns != first_gate.output_columns
                || gate.block_count != first_gate.block_count
                || down.block_count != first_down.block_count
                || gate.indexed_scales_word_offset != first_gate.indexed_scales_word_offset
                || gate.indexed_bias_word_offset != first_gate.indexed_bias_word_offset
                || down.indexed_scales_word_offset != first_down.indexed_scales_word_offset
                || down.indexed_bias_word_offset != first_down.indexed_bias_word_offset)
            {
                use_indexed = false;
            }
            else
            {
                maximum_request_rows = std::max(maximum_request_rows, request.rows());
            }
        }

        retain_output = retain_output || request.device_output != nullptr;
        download_output = download_output || request.device_output == nullptr;
        total_rows += request.rows();
    }

    bool use_tiled_indexed = false;
    size_t indexed_chunk_count = 0;
    if (use_indexed)
    {
        use_tiled_indexed = maximum_request_rows >= 2;
        indexed_chunk_count = (selected.size() + indexed_max_experts - 1) / indexed_max_experts;

        // Only enable indexed dispatch when batch chunking offsets its slot-switch overhead.
        const uint64_t regular_dispatches = static_cast<uint64_t>(selected.size()) * 2;
        const uint64_t indexed_dispatches = static_cast<uint64_t>(indexed_chunk_count) * 2;
        const uint64_t overhead_factor = use_tiled_indexed ? 4 : 6;
        if (indexed_dispatches == 0 || regular_dispatches <= indexed_dispatches * overhead_factor)
        {
            use_indexed = false;
            use_tiled_indexed = false;
            indexed_chunk_count = 0;
        }
    }

    if (use_indexed && !indexed_pipeline)
    {
        Mutex& command_mutex = first_gate.vulkan_context->command_mutex();
        command_mutex.lock();
        if (!create_indexed_pipeline(first_gate.vulkan_context, first_gate.option, indexed_pipeline))
        {
            use_indexed = false;
            use_tiled_indexed = false;
            indexed_chunk_count = 0;
        }
        command_mutex.unlock();
    }

    if (use_indexed && indexed_pipeline)
    {
        const uint64_t lx = indexed_pipeline->local_size_x();
        const uint64_t max_w = static_cast<uint64_t>(std::numeric_limits<int>::max());
        if (lx == 0 || lx > max_w
            || static_cast<uint64_t>(first_intermediate_columns) > (max_w - (lx - 1)) / lx
            || static_cast<uint64_t>(output_columns) > (max_w - (lx - 1)) / lx)
        {
            use_indexed = false;
            use_tiled_indexed = false;
            indexed_chunk_count = 0;
        }
    }

    std::vector<uint32_t> expert_row_offsets;
    std::vector<uint32_t> row_slots;
    if (use_indexed)
    {
        expert_row_offsets.resize(selected.size() + 1);
        row_slots.resize(total_rows);
    }

    ActivationBuffer* aggregated_output = nullptr;
    uint32_t aggregated_token_count = 0;
    const bool use_route_agg = !retain_output
                               && route_aggregation_enabled(requests, selected, output_columns,
                                                            aggregated_output, aggregated_token_count,
                                                            optimization_flags);
    std::vector<uint32_t> route_offsets;
    std::vector<uint32_t> route_rows;
    std::vector<float> route_weights;
    if (use_route_agg && !build_ra_meta(requests, selected, route_offsets, route_rows, route_weights))
        return false;

    const auto retained_input = requests[selected.front().request_index].device_input;
    const ncnn::VkMat* retained_value = retained_input ? retained_input->value() : nullptr;
    const uint32_t input_pack = region ? 1 : (retained_value ? static_cast<uint32_t>(retained_value->elempack) : 0);
    const uint64_t input_rows_available = region ? region->rows()
                                                 : (retained_value && retained_value->h > 0
                                                        ? static_cast<uint64_t>(retained_value->h) * input_pack
                                                        : 0);
    bool use_device_input = region
                            || (retained_value && retained_input->context() == first_gate.vulkan_context
                                && retained_value->dims == 2
                                && retained_value->w == static_cast<int>(input_columns)
                                && (input_pack == 1 || input_pack == 4)
                                && retained_value->elemsize == sizeof(float) * input_pack
                                && retained_input->columns() == input_columns
                                && retained_input->rows() == input_rows_available);
    std::vector<uint32_t> input_rows;
    if (use_device_input)
    {
        input_rows.reserve(total_rows);
        for (const Selection& selection : selected)
        {
            const ExpertRequest& request = requests[selection.request_index];
            if (!region && request.device_input != retained_input)
            {
                use_device_input = false;
                break;
            }
            for (const ExpertRoute& route : request.device_routes)
            {
                if (route.token_index >= input_rows_available)
                {
                    use_device_input = false;
                    break;
                }
                input_rows.push_back(route.token_index);
            }
            if (!use_device_input)
                break;
        }
    }

    const bool shared_single_row = use_device_input && !use_indexed
                                   && can_share_row(input_rows_available, selected.size(), input_rows);
    if (use_device_input && !shared_single_row && !input_gather_pipeline)
    {
        use_device_input = create_pipeline(first_gate.vulkan_context, expert_gather_shader,
                                           static_cast<int>(sizeof(expert_gather_shader) - 1),
                                           first_gate.option, 0, 0, 128, input_gather_pipeline,
                                           {}, 0, 1, 1, true);
    }

    if (region && !use_device_input)
        return false;

    if (!use_device_input)
    {
        for (const Selection& selection : selected)
        {
            if (!requests[selection.request_index].has_host_input())
                return false;
        }
    }

    VkTransferLease transfer_lease = first_gate.vulkan_context->acquire_transfer_slot();
    VkTransferSlot& slot = transfer_lease.slot();
    ncnn::VkMat input_rows_staging;
    if (use_device_input && !shared_single_row
        && !fill_staging_values(input_rows.data(), input_rows.size(), sizeof(uint32_t),
                                input_rows_staging, slot.staging_allocator))
        return false;

    if (!use_device_input
        && !prepare_staging_batch(slot.upload, total_rows, input_columns,
                                  slot.staging_allocator, sizeof(float)))
        return false;

    ncnn::Mat mapped_input;
    if (!use_device_input)
        mapped_input = slot.upload.mapped();

    size_t row_offset = 0;
    auto* mapped_input_data = static_cast<uint8_t*>(mapped_input.data);
    for (size_t i = 0; i < selected.size(); ++i)
    {
        const ExpertRequest& request = requests[selected[i].request_index];
        if (use_indexed)
            expert_row_offsets[i] = static_cast<uint32_t>(row_offset);
        if (!use_device_input)
        {
            const ActivationBuffer& input = *request.input;
            std::memcpy(mapped_input_data + row_offset * static_cast<size_t>(input_columns) * sizeof(float),
                        input.bytes().data(), input.bytes().size());
        }
        if (use_indexed)
        {
            std::fill(row_slots.begin() + static_cast<std::ptrdiff_t>(row_offset),
                      row_slots.begin() + static_cast<std::ptrdiff_t>(row_offset + request.rows()),
                      static_cast<uint32_t>(i));
        }
        row_offset += request.rows();
    }
    if (use_indexed)
        expert_row_offsets[selected.size()] = static_cast<uint32_t>(row_offset);

    const size_t descriptor_alignment = std::max<size_t>(4, first_gate.vulkan_context->device()->info.buffer_offset_alignment());
    const bool align_output_rows = selected.size() > 1
                                   && (static_cast<size_t>(output_columns) * sizeof(float)) % descriptor_alignment != 0;
    const bool direct_in = !use_device_input
                           && first_gate.vulkan_context->support_direct_host_buffer(total_rows * input_columns * sizeof(float), DType::Float32);
    const bool direct_out = download_output && !retain_output && !use_route_agg && !align_output_rows
                            && first_gate.vulkan_context->support_direct_host_buffer(total_rows * output_columns * sizeof(float), DType::Float32);
    const size_t download_rows = use_route_agg ? aggregated_token_count : total_rows;
    if ((download_output || use_route_agg)
        && !prepare_staging_batch(slot.download, download_rows, output_columns, slot.staging_allocator))
        return false;

    if (use_indexed)
    {
        if (!fill_staging_values(row_slots.data(), row_slots.size(), sizeof(uint32_t),
                                 slot.expert_slots, slot.staging_allocator))
            return false;
        if (use_tiled_indexed
            && !fill_staging_values(expert_row_offsets.data(), expert_row_offsets.size(), sizeof(uint32_t),
                                    slot.expert_row_offsets, slot.staging_allocator))
            return false;
    }

    if (use_route_agg)
    {
        if (!fill_staging_values(route_offsets.data(), route_offsets.size(), sizeof(uint32_t),
                                 slot.route_offsets, slot.staging_allocator)
            || !fill_staging_values(route_rows.data(), route_rows.size(), sizeof(uint32_t),
                                    slot.route_rows, slot.staging_allocator)
            || !fill_staging_values(route_weights.data(), route_weights.size(), sizeof(float),
                                    slot.route_weights, slot.staging_allocator))
            return false;
    }

    const bool use_direct_output = download_output && !use_route_agg && selected.size() == 1;
    ActivationBuffer combined_output;
    ActivationBuffer& host_output = use_direct_output ? *requests[selected.front().request_index].output
                                                      : combined_output;
    if (download_output && !use_route_agg && !use_direct_output)
        host_output.reset(total_rows, output_columns, false);

    bool region_uploaded = false;
    bool region_downloaded = false;
    Mutex& command_mutex = first_gate.vulkan_context->command_mutex();
    command_mutex.lock();
    bool successful = false;
    const bool command_ok = [&]() -> bool {
        ncnn::VkCompute& cmd = *slot.command;
        if (slot.command_used && cmd.reset() != 0)
            return false;
        slot.command_used = true;

        ncnn::VkMat input_gpu;
        ncnn::VkMat input_rows_gpu;
        ncnn::VkMat region_input;
        ncnn::VkMat output_gpu;
        ncnn::VkMat expert_ids_gpu;
        ncnn::VkMat expert_row_offsets_gpu;
        ncnn::VkMat intermediate_gpu;
        std::vector<ncnn::VkMat> intermediates;
        std::vector<ncnn::VkMat> aligned_inputs;
        std::vector<ncnn::VkMat> aligned_outputs(align_output_rows ? selected.size() : 0);
        std::vector<ResidentFfnRegion_vulkan::Output> region_outputs;

        const bool inner_ok = [&]() -> bool {
            if (use_device_input)
            {
                if (region)
                {
                    if (!region->record_input(region_input, cmd, first_gate.option, region_uploaded))
                        return false;
                    retained_value = &region_input;
                }
                else
                {
                    retained_input->prepare_read();
                }

                if (shared_single_row)
                {
                    input_gpu = aligned_row_view(*retained_value, 0, 1, cmd, first_gate.option,
                                                 first_gate.vulkan_context, aligned_inputs, selected.size());
                    if (input_gpu.empty())
                        return false;
                }
                else
                {
                    if (!record_mapped_upload(input_rows_staging, input_rows_gpu, cmd, first_gate.option))
                        return false;
                    input_gpu.create(static_cast<int>(input_columns), static_cast<int>(total_rows),
                                     sizeof(float), first_gate.vulkan_context->blob_allocator());
                    if (input_gpu.empty())
                        return false;

                    std::vector<ncnn::vk_constant_type> constants(3);
                    constants[0].u32 = input_columns;
                    constants[1].u32 = static_cast<uint32_t>(total_rows);
                    constants[2].u32 = input_pack;

                    ncnn::VkMat dispatch;
                    dispatch.w = static_cast<int>(input_columns);
                    dispatch.h = static_cast<int>(std::min(total_rows, size_t(65535)));
                    dispatch.c = static_cast<int>((total_rows + 65534) / 65535);
                    cmd.record_pipeline_readonly(input_gather_pipeline.get(),
                                                 {*retained_value, input_rows_gpu, input_gpu},
                                                 {1, 1, 0}, constants, dispatch);
                }
            }
            else if (direct_in)
            {
                input_gpu = bind_host_in(slot.upload);
            }
            else
            {
                slot.upload.allocator->flush(slot.upload.data);
                slot.upload.data->access_flags = VK_ACCESS_HOST_WRITE_BIT;
                slot.upload.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
                if (!record_mapped_upload(slot.upload, input_gpu, cmd, first_gate.option))
                    return false;
            }

            if (direct_out)
                output_gpu = bind_host_out(slot.download);
            else
                output_gpu.create(static_cast<int>(output_columns), static_cast<int>(total_rows),
                                  sizeof(float), first_gate.vulkan_context->blob_allocator());
            if (output_gpu.empty())
                return false;

            if (use_indexed)
            {
                if (!record_mapped_upload(slot.expert_slots, expert_ids_gpu, cmd, first_gate.option))
                    return false;
                if (use_tiled_indexed
                    && !record_mapped_upload(slot.expert_row_offsets, expert_row_offsets_gpu, cmd, first_gate.option))
                    return false;

                intermediate_gpu.create(static_cast<int>(first_intermediate_columns),
                                        static_cast<int>(total_rows),
                                        sizeof(float), first_gate.vulkan_context->blob_allocator());
                if (intermediate_gpu.empty())
                    return false;

                std::vector<ncnn::VkMat> bindings(indexed_max_experts + 3);
                std::vector<unsigned char> readonly(bindings.size(), 1);
                readonly.back() = 0;

                std::vector<ncnn::vk_constant_type> constants(20);
                constants[0].u32 = first_gate.input_columns;
                constants[1].u32 = first_gate.output_columns;
                constants[2].u32 = first_down.input_columns;
                constants[3].u32 = first_down.output_columns;
                constants[4].u32 = first_gate.block_count;
                constants[5].u32 = first_down.block_count;
                constants[6].u32 = static_cast<uint32_t>(total_rows);
                constants[9].u32 = first_gate.indexed_scales_word_offset;
                constants[10].u32 = first_gate.indexed_bias_word_offset;
                constants[12].u32 = first_down.indexed_scales_word_offset;
                constants[13].u32 = first_down.indexed_bias_word_offset;
                constants[15].u32 = first_expert.activation == ExpertActivation::GptOssSwiGlu ? 0u
                                    : first_expert.activation == ExpertActivation::Relu2      ? 2u
                                    : first_expert.activation == ExpertActivation::GeluTanh   ? 3u
                                                                                              : 1u;
                constants[16].f = first_expert.activation_limit;

                for (size_t chunk_begin = 0; chunk_begin < selected.size(); chunk_begin += indexed_max_experts)
                {
                    const size_t chunk_end = std::min(selected.size(), chunk_begin + static_cast<size_t>(indexed_max_experts));
                    const uint32_t chunk_count = static_cast<uint32_t>(chunk_end - chunk_begin);
                    const uint32_t row_base = expert_row_offsets[chunk_begin];
                    const uint32_t row_end = expert_row_offsets[chunk_end];
                    const uint32_t chunk_rows = row_end - row_base;
                    uint32_t chunk_max_rows = 0;
                    for (size_t s = chunk_begin; s < chunk_end; ++s)
                        chunk_max_rows = std::max(chunk_max_rows, static_cast<uint32_t>(requests[selected[s].request_index].rows()));

                    const uint32_t chunk_tile_mode = use_tiled_indexed && chunk_max_rows >= 2 ? 1u : 0u;
                    bindings[0] = input_gpu;
                    for (uint32_t s = 0; s < indexed_max_experts; ++s)
                    {
                        if (s < chunk_count)
                            bindings[s + 1] = selected[chunk_begin + s].entry->operation->d->gate_up->d->storage;
                        else
                            bindings[s + 1].release();
                    }
                    bindings[indexed_max_experts + 1] = chunk_tile_mode != 0 ? expert_row_offsets_gpu : expert_ids_gpu;
                    bindings.back() = intermediate_gpu;
                    constants[7].u32 = chunk_count;
                    constants[14].u32 = 0;
                    constants[17].u32 = chunk_tile_mode;
                    constants[18].u32 = row_base;
                    constants[19].u32 = static_cast<uint32_t>(chunk_begin);

                    ncnn::VkMat gate_dispatch;
                    gate_dispatch.w = static_cast<int>(static_cast<uint64_t>(first_intermediate_columns)
                                                       * indexed_pipeline->local_size_x());
                    gate_dispatch.h = static_cast<int>(chunk_tile_mode != 0 ? (chunk_max_rows + 1) / 2 : chunk_rows);
                    gate_dispatch.c = static_cast<int>(chunk_tile_mode != 0 ? chunk_count : 1);
                    cmd.record_pipeline_readonly(indexed_pipeline.get(), bindings, readonly, constants, gate_dispatch);

                    bindings[0] = intermediate_gpu;
                    for (uint32_t s = 0; s < indexed_max_experts; ++s)
                    {
                        if (s < chunk_count)
                            bindings[s + 1] = selected[chunk_begin + s].entry->operation->d->down->d->storage;
                        else
                            bindings[s + 1].release();
                    }
                    bindings.back() = output_gpu;
                    constants[14].u32 = 1;

                    ncnn::VkMat down_dispatch;
                    down_dispatch.w = static_cast<int>(static_cast<uint64_t>(output_columns)
                                                       * indexed_pipeline->local_size_x());
                    down_dispatch.h = gate_dispatch.h;
                    down_dispatch.c = gate_dispatch.c;
                    cmd.record_pipeline_readonly(indexed_pipeline.get(), bindings, readonly, constants, down_dispatch);
                }
            }
            else
            {
                intermediates.reserve(selected.size());
                std::vector<ncnn::VkMat> bindings(5);
                std::vector<ncnn::vk_constant_type> constants(7);
                row_offset = 0;

                for (size_t s = 0; s < selected.size(); ++s)
                {
                    const Selection& selection = selected[s];
                    const ExpertRequest& request = requests[selection.request_index];
                    const auto& expert = *selection.entry->operation->d;
                    const uint32_t intermediate_columns = expert.down->d->input_columns;

                    ncnn::VkMat input_view = aligned_row_view(input_gpu, shared_single_row ? 0 : row_offset,
                                                              request.rows(), cmd, first_gate.option,
                                                              first_gate.vulkan_context, aligned_inputs, selected.size());
                    ncnn::VkMat output_view = row_view(output_gpu, row_offset, request.rows());
                    if (input_view.empty() || output_view.empty())
                        return false;

                    if (align_output_rows)
                    {
                        aligned_outputs[s].create(output_view.w, output_view.h, sizeof(float),
                                                  first_gate.vulkan_context->blob_allocator());
                        output_view = aligned_outputs[s];
                        if (output_view.empty())
                            return false;
                    }

                    intermediates.emplace_back();
                    ncnn::VkMat& intermediate = intermediates.back();
                    intermediate.create(static_cast<int>(intermediate_columns), static_cast<int>(request.rows()),
                                        sizeof(float), first_gate.vulkan_context->blob_allocator());
                    if (intermediate.empty())
                        return false;

                    selection.entry->operation->record(input_view, intermediate, output_view, cmd, bindings, constants);
                    if (align_output_rows)
                    {
                        ncnn::VkMat dst = row_view(output_gpu, row_offset, request.rows());
                        if (!record_row_copy(output_view, dst, cmd, first_gate.option))
                            return false;
                    }
                    row_offset += request.rows();
                }
            }

            if (align_output_rows && retain_output && use_indexed)
            {
                row_offset = 0;
                for (size_t s = 0; s < selected.size(); ++s)
                {
                    const auto& request = requests[selected[s].request_index];
                    if (request.device_output)
                    {
                        ncnn::VkMat src = row_view(output_gpu, row_offset, request.rows());
                        cmd.record_clone(src, aligned_outputs[s], first_gate.option);
                    }
                    row_offset += request.rows();
                }
            }

            if (region)
            {
                region_outputs.reserve(selected.size());
                row_offset = 0;
                for (size_t s = 0; s < selected.size(); ++s)
                {
                    const auto& request = requests[selected[s].request_index];
                    const ncnn::VkMat val = align_output_rows ? aligned_outputs[s]
                                                              : row_view(output_gpu, row_offset, request.rows());
                    if (val.empty())
                        return false;
                    region_outputs.push_back({request.region_index, val, request.device_routes});
                    row_offset += request.rows();
                }
                if (!region->record_outputs(region_outputs, cmd, first_gate.option, region_downloaded))
                    return false;
            }

            if (use_route_agg)
            {
                ncnn::VkMat route_offsets_gpu;
                ncnn::VkMat route_rows_gpu;
                ncnn::VkMat route_weights_gpu;
                if (!record_mapped_upload(slot.route_offsets, route_offsets_gpu, cmd, first_gate.option)
                    || !record_mapped_upload(slot.route_rows, route_rows_gpu, cmd, first_gate.option)
                    || !record_mapped_upload(slot.route_weights, route_weights_gpu, cmd, first_gate.option))
                    return false;

                if (!route_aggregation_pipeline
                    && !create_pipeline(first_gate.vulkan_context, mxfp4_route_aggregation_shader,
                                        static_cast<int>(sizeof(mxfp4_route_aggregation_shader) - 1),
                                        first_gate.option, 0, 0, 128, route_aggregation_pipeline))
                    return false;

                ncnn::VkMat aggregated_gpu(static_cast<int>(output_columns), static_cast<int>(aggregated_token_count),
                                           sizeof(float), first_gate.vulkan_context->blob_allocator());
                if (aggregated_gpu.empty())
                    return false;

                std::vector<ncnn::VkMat> agg_bindings = {output_gpu, route_offsets_gpu, route_rows_gpu,
                                                         route_weights_gpu, aggregated_gpu};
                std::vector<ncnn::vk_constant_type> agg_constants(2);
                agg_constants[0].u32 = output_columns;
                agg_constants[1].u32 = aggregated_token_count;

                ncnn::VkMat agg_dispatch;
                agg_dispatch.w = static_cast<int>(output_columns * 128);
                agg_dispatch.h = static_cast<int>(aggregated_token_count);
                agg_dispatch.c = 1;
                cmd.record_pipeline(route_aggregation_pipeline.get(), agg_bindings, agg_constants, agg_dispatch);

                if (!record_staging_download(aggregated_gpu, aggregated_token_count, output_columns,
                                             slot.download, cmd, first_down.vulkan_context->device(),
                                             first_down.option, aggregated_output->dtype())
                    || submit_wait(cmd, first_gate.vulkan_context->device()) != 0
                    || !copy_staging_to_cpu_batch(slot.download, *aggregated_output))
                    return false;
            }
            else
            {
                if (download_output && !direct_out
                    && !record_staging_download(output_gpu, total_rows, output_columns,
                                                slot.download, cmd, first_down.vulkan_context->device(),
                                                first_down.option, host_output.dtype()))
                    return false;

                if (region)
                    region->mark_submit_attempted();
                if (submit_wait(cmd, first_gate.vulkan_context->device()) != 0)
                    return false;
                if (use_direct_output)
                    host_output.reset(total_rows, output_columns, false);
                if (download_output && !copy_staging_to_cpu_batch(slot.download, host_output))
                    return false;
            }

            if (region && !region->complete_wave())
                return false;

            if (retain_output)
            {
                row_offset = 0;
                for (size_t s = 0; s < selected.size(); ++s)
                {
                    const auto& request = requests[selected[s].request_index];
                    if (request.device_output)
                    {
                        auto completed = std::make_shared<DeviceTensor_vulkan>();
                        const ncnn::VkMat val = align_output_rows ? aligned_outputs[s]
                                                                  : row_view(output_gpu, row_offset, request.rows());
                        if (!completed->assign_completed(val, first_gate.vulkan_context))
                            return false;
                        *request.device_output = std::move(completed);
                    }
                    row_offset += request.rows();
                }
            }

            // Release temporary device buffers while still holding the shared blob allocator lock.
            region_outputs.clear();
            aligned_outputs.clear();
            aligned_inputs.clear();
            intermediates.clear();
            intermediate_gpu.release();
            expert_row_offsets_gpu.release();
            expert_ids_gpu.release();
            output_gpu.release();
            input_rows_gpu.release();
            input_gpu.release();
            region_input.release();
            return true;
        }();
        if (!inner_ok)
        {
            (void)cmd.reset();
            if (region)
                region->abort_wave();
            return false;
        }
        successful = true;
        return true;
    }();
    command_mutex.unlock();
    if (!command_ok || !successful)
        return false;

    if (use_route_agg)
    {
        for (const Selection& selection : selected)
        {
            const ExpertRequest& request = requests[selection.request_index];
            if (request.route_aggregation.completed)
                *request.route_aggregation.completed = 1;
        }
    }
    else if (download_output && !use_direct_output)
    {
        row_offset = 0;
        for (const Selection& selection : selected)
        {
            const ExpertRequest& request = requests[selection.request_index];
            if (request.device_output)
            {
                row_offset += request.rows();
                continue;
            }
            request.output->reset(request.rows(), output_columns, false);
            for (size_t row = 0; row < request.rows(); ++row)
                std::copy_n(combined_output.row(row_offset + row), output_columns, request.output->row(row));
            row_offset += request.rows();
        }
    }

    const uint64_t proj_dispatches = use_indexed ? static_cast<uint64_t>(indexed_chunk_count) * 2
                                                 : static_cast<uint64_t>(selected.size()) * 2;
    state.dispatches += proj_dispatches + static_cast<uint64_t>(use_route_agg)
                        + static_cast<uint64_t>(use_device_input && !shared_single_row)
                        + (region && region->complete() ? region->completed_combine_dispatches() : 0);
    ++state.compute_submissions;
    if (!use_device_input || region_uploaded)
        ++state.batch_uploads;
    if (download_output || use_route_agg || region_downloaded)
        ++state.batch_downloads;
    return true;
}

// --- Grouped routed-Expert wave ---------------------------------------------
// One dispatch covers up to eight Experts: gl_WorkGroupID.z selects the slot,
// grouped expert dispatch types are declared at the top of the namespace

static uint32_t grouped_expert_at(const GroupedExpertWave& wave, uint32_t position)
{
    return wave.order.empty() ? position : wave.order[position];
}

// qnk_expert_grouped.comp weight-type slot for a dtype, or the unsupported
// sentinel when the grouped decoder cannot reproduce the per-Expert result.
static uint32_t grouped_shader_type(DType dtype) noexcept
{
    switch (dtype)
    {
    case DType::IQ2S:
    case DType::IQ3XXS:
    case DType::IQ3S:
    case DType::Q4K:
    case DType::Q5K:
    case DType::Q6K:
    case DType::IQ4XS:
        return qnk_shader_type(dtype);
    default:
        return grouped_shader_unsupported;
    }
}

static bool create_grouped_expert_pipeline(const std::shared_ptr<VulkanContext>& context,
                                           const ncnn::Option& option,
                                           uint32_t weight_type,
                                           std::shared_ptr<ncnn::Pipeline>& destination)
{
    std::vector<ncnn::vk_specialization_type> specialization(1);
    specialization[0].u32 = weight_type;
    return create_pipeline(context, qnk_expert_grouped_shader,
                           static_cast<int>(sizeof(qnk_expert_grouped_shader) - 1),
                           option, 0, 0x100u + weight_type, 128, destination, specialization);
}

// Grouped gated activation: one dispatch covers every Expert slot of a chunk.
static bool create_grouped_swiglu_pipeline(const std::shared_ptr<VulkanContext>& context,
                                           const ncnn::Option& option,
                                           uint32_t activation,
                                           bool has_limit,
                                           uint32_t packed_mode,
                                           std::shared_ptr<ncnn::Pipeline>& destination)
{
    std::vector<ncnn::vk_specialization_type> specialization(3);
    specialization[0].u32 = activation;
    specialization[1].u32 = has_limit ? 1u : 0u;
    specialization[2].u32 = packed_mode;
    const uint64_t variant = static_cast<uint64_t>(activation)
                             | (has_limit ? 8ull : 0ull)
                             | (static_cast<uint64_t>(packed_mode) << 4);
    return create_pipeline(context, qnk_swiglu_grouped_shader,
                           static_cast<int>(sizeof(qnk_swiglu_grouped_shader) - 1),
                           option, 0, 0x2000000000000000ull | variant, 128, destination, specialization);
}

// Fills the wave row table. Gate/up entries point at the gathered activation
// rows, down entries at each chunk's intermediate buffer, so both passes share
// one upload and select their half with the row_table_base push constant.
static void build_grouped_row_table(const GroupedExpertWave& wave,
                                    bool shared_single_row,
                                    std::vector<uint32_t>& table)
{
    const uint32_t count = static_cast<uint32_t>(wave.gate_slots.size());
    const uint32_t down_base = (count + grouped_expert_chunk - 1) / grouped_expert_chunk * grouped_expert_chunk;
    table.assign(static_cast<size_t>(down_base + down_base) * 2u, 0u);

    // The gathered activation rows stay in selection order, so the gate/up
    // ranges are resolved per selection index and then written at the chunk
    // position each Expert was assigned to. A shared single-row wave binds one
    // gathered row that every Expert reads.
    std::vector<uint32_t> input_row(count, 0);
    if (!shared_single_row)
    {
        uint32_t row_begin = 0;
        for (uint32_t index = 0; index < count; ++index)
        {
            input_row[index] = row_begin;
            row_begin += wave.gate_slots[index].rows;
        }
    }
    for (uint32_t position = 0; position < count; ++position)
    {
        const uint32_t expert = wave.order.empty() ? position : wave.order[position];
        const uint32_t rows = wave.gate_slots[expert].rows;
        table[position * 2u] = input_row[expert];
        table[position * 2u + 1u] = input_row[expert] + rows;
        const uint32_t slot_row = (position % grouped_expert_chunk) * wave.chunk_rows[position / grouped_expert_chunk];
        table[(down_base + position) * 2u] = slot_row;
        table[(down_base + position) * 2u + 1u] = slot_row + rows;
    }
}

static bool record_grouped_expert_wave(GroupedExpertWave& wave,
                                       const ncnn::VkMat& input_gpu,
                                       Span<const ExpertRequest> requests,
                                       bool has_region,
                                       bool shared_single_row,
                                       const std::shared_ptr<VulkanContext>& context,
                                       const ncnn::Option& option,
                                       ncnn::VkCompute& cmd,
                                       VkTransferSlot& transfer,
                                       std::vector<ncnn::VkMat>& retained,
                                       std::vector<ncnn::VkMat>& outputs,
                                       std::vector<ResidentFfnRegion_vulkan::Output>& region_outputs)
{
    const uint32_t expert_count = static_cast<uint32_t>(wave.gate_slots.size());
    const uint32_t chunk_count = (expert_count + grouped_expert_chunk - 1) / grouped_expert_chunk;
    const uint32_t down_base = (expert_count + grouped_expert_chunk - 1) / grouped_expert_chunk * grouped_expert_chunk;
    const ncnn::VkMat& iq_grid_ref = context->iq_grids();
    const ncnn::VkMat& iq_grids = iq_grid_ref.empty() ? input_gpu : iq_grid_ref;

    std::vector<uint32_t> table;
    build_grouped_row_table(wave, shared_single_row, table);
    ncnn::VkMat table_staging;
    if (!fill_staging_values(table.data(), table.size(), sizeof(uint32_t), table_staging,
                             transfer.staging_allocator))
        return false;
    retained.push_back(table_staging);
    ncnn::VkMat row_table_gpu;
    if (!record_mapped_upload(table_staging, row_table_gpu, cmd, option))
        return false;
    retained.push_back(row_table_gpu);

    std::vector<ncnn::VkMat> bindings(grouped_expert_slots + 4);
    std::vector<unsigned char> readonly(bindings.size(), 1);
    readonly[grouped_expert_slots + 2] = 0;
    std::vector<ncnn::vk_constant_type> constants(9);
    // record_swiglu resizes its scratch vectors, so it must not share the
    // grouped dispatch's binding list.
    std::vector<ncnn::VkMat> swiglu_bindings;
    std::vector<ncnn::vk_constant_type> swiglu_constants;
    std::vector<QnkExpert_vulkan::PhaseScratch> scratches(grouped_expert_slots);
    // Chunks run in the sorted order, so slot results land back in selection
    // order for the downstream combine.
    if (outputs.size() < expert_count)
        outputs.resize(expert_count);

    for (uint32_t chunk = 0; chunk < chunk_count; ++chunk)
    {
        const uint32_t first = chunk * grouped_expert_chunk;
        const uint32_t count = std::min(grouped_expert_chunk, expert_count - first);
        const uint32_t rows_per_slot = wave.chunk_rows[chunk];
        const uint32_t tile_groups = (rows_per_slot + grouped_expert_tile_rows - 1) / grouped_expert_tile_rows;
        const int chunk_rows = static_cast<int>(rows_per_slot * count);

        ncnn::VkMat gate_chunk;
        ncnn::VkMat intermediate_chunk;
        ncnn::VkMat output_chunk;
        gate_chunk.create(static_cast<int>(wave.gate_up.output_columns), chunk_rows, sizeof(float),
                          context->blob_allocator());
        intermediate_chunk.create(static_cast<int>(wave.intermediate_columns), chunk_rows, sizeof(float),
                                  context->blob_allocator());
        output_chunk.create(static_cast<int>(wave.down.output_columns), chunk_rows, sizeof(float),
                            context->blob_allocator());
        if (gate_chunk.empty() || intermediate_chunk.empty() || output_chunk.empty())
            return false;
        retained.push_back(gate_chunk);
        retained.push_back(intermediate_chunk);
        retained.push_back(output_chunk);

        // Grouped gate/up projection into the chunk-contiguous scratch.
        bindings.resize(grouped_expert_slots + 4);
        bindings[0] = input_gpu;
        for (uint32_t slot = 0; slot < grouped_expert_slots; ++slot)
        {
            if (slot < count)
                bindings[1 + slot] = wave.gate_slots[grouped_expert_at(wave, first + slot)].weight_storage;
            else
                bindings[1 + slot].release();
        }
        bindings[grouped_expert_slots + 1] = row_table_gpu;
        bindings[grouped_expert_slots + 2] = gate_chunk;
        bindings[grouped_expert_slots + 3] = iq_grids;

        constants[0].u32 = wave.gate_up.input_columns;
        constants[1].u32 = wave.gate_up.output_columns;
        constants[2].u32 = wave.gate_up.block_count;
        constants[3].u32 = wave.gate_up.block_bytes;
        constants[4].u32 = count;
        constants[5].u32 = static_cast<uint32_t>(input_gpu.h);
        constants[6].u32 = wave.gate_up.bias_offset;
        constants[7].u32 = rows_per_slot;
        // The table is indexed by global Expert position, so each chunk selects
        // its own window of gate/up entries.
        constants[8].u32 = first;

        ncnn::VkMat dispatch;
        dispatch.w = static_cast<int>(((wave.gate_up.output_columns + 3u) / 4u) * 128u);
        dispatch.h = static_cast<int>(tile_groups);
        dispatch.c = static_cast<int>(count);
        cmd.record_pipeline_readonly(wave.gate_up.pipeline.get(), bindings, readonly, constants, dispatch);

        if (wave.swiglu.pipeline)
        {
            swiglu_bindings.resize(4);
            swiglu_bindings[0] = gate_chunk;
            swiglu_bindings[1] = intermediate_chunk;
            swiglu_bindings[2] = gate_chunk;
            swiglu_bindings[3] = row_table_gpu;
            swiglu_constants.resize(5);
            swiglu_constants[0].u32 = wave.swiglu.intermediate_columns;
            swiglu_constants[1].u32 = rows_per_slot;
            swiglu_constants[2].f = wave.swiglu.activation_limit;
            swiglu_constants[3].u32 = first;
            swiglu_constants[4].u32 = count;
            ncnn::VkMat swiglu_dispatch;
            swiglu_dispatch.w = static_cast<int>(wave.swiglu.intermediate_columns);
            swiglu_dispatch.h = static_cast<int>(rows_per_slot);
            swiglu_dispatch.c = static_cast<int>(count);
            cmd.record_pipeline_readonly(wave.swiglu.pipeline.get(), swiglu_bindings,
                                         {1, 0, 1, 1}, swiglu_constants, swiglu_dispatch);
        }
        // Per-Expert SwiGLU keeps the activation and packing of the existing
        // chain; the slot views are the only difference.
        for (uint32_t slot = 0; slot < count && !wave.swiglu.pipeline; ++slot)
        {
            QnkExpert_vulkan::PhaseScratch& ps = scratches[slot];
            const GroupedExpertSlot& expert_slot = wave.gate_slots[grouped_expert_at(wave, first + slot)];
            const uint32_t rows = expert_slot.rows;
            ps.gate_gpu = row_view(gate_chunk, static_cast<size_t>(slot) * rows_per_slot, rows);
            ps.intermediate_gpu = row_view(intermediate_chunk,
                                           static_cast<size_t>(slot) * rows_per_slot, rows);
            ps.up_gpu = ncnn::VkMat();
            ps.use_bf16_inter = false;
            ps.use_bf16_gate_up = false;
            ps.rows = rows;
            if (ps.gate_gpu.empty() || ps.intermediate_gpu.empty())
                return false;
            expert_slot.expert->record_swiglu(ps, cmd, swiglu_bindings, swiglu_constants);
        }

        // Grouped down projection of the chunk intermediate buffer.
        bindings[0] = intermediate_chunk;
        for (uint32_t slot = 0; slot < grouped_expert_slots; ++slot)
        {
            if (slot < count)
                bindings[1 + slot] = wave.down_slots[grouped_expert_at(wave, first + slot)].weight_storage;
            else
                bindings[1 + slot].release();
        }
        bindings[grouped_expert_slots + 1] = row_table_gpu;
        bindings[grouped_expert_slots + 2] = output_chunk;
        bindings[grouped_expert_slots + 3] = iq_grids;

        constants[0].u32 = wave.down.input_columns;
        constants[1].u32 = wave.down.output_columns;
        constants[2].u32 = wave.down.block_count;
        constants[3].u32 = wave.down.block_bytes;
        constants[4].u32 = count;
        constants[5].u32 = static_cast<uint32_t>(intermediate_chunk.h);
        constants[6].u32 = wave.down.bias_offset;
        constants[7].u32 = rows_per_slot;
        constants[8].u32 = down_base + first;
        dispatch.w = static_cast<int>(((wave.down.output_columns + 3u) / 4u) * 128u);
        dispatch.h = static_cast<int>(tile_groups);
        dispatch.c = static_cast<int>(count);
        cmd.record_pipeline_readonly(wave.down.pipeline.get(), bindings, readonly, constants, dispatch);

        for (uint32_t slot = 0; slot < count; ++slot)
        {
            const uint32_t expert_index = grouped_expert_at(wave, first + slot);
            const GroupedExpertSlot& expert_slot = wave.down_slots[expert_index];
            const ExpertRequest& request = requests[expert_slot.request_index];
            ncnn::VkMat output_view = row_view(output_chunk,
                                               static_cast<size_t>(slot) * rows_per_slot,
                                               expert_slot.rows);
            if (output_view.empty())
                return false;
            outputs[expert_index] = output_view;
            if (has_region)
                region_outputs.push_back({request.region_index, output_view, request.device_routes});
        }
    }

    wave.dispatch_count = static_cast<uint64_t>(chunk_count) * 2u
                          + (wave.swiglu.pipeline ? static_cast<uint64_t>(chunk_count)
                                                  : static_cast<uint64_t>(expert_count));
    return true;
}

bool VulkanExpertBackend::forward_device_batch(Span<const ExpertRequest> requests,
                                               Span<const Selection> selected)
{
    if (selected.empty())
        return true;

    auto valid_entry = [](const Entry* entry) {
        return entry && (entry->qnk_operation || entry->bfloat16_operation || entry->float8_operation || entry->operation);
    };
    if (!valid_entry(selected.front().entry.get()) || selected.front().request_index >= requests.size())
        return false;

    const auto& first = *selected.front().entry;
    const auto context = first.qnk_operation        ? first.qnk_operation->d->vulkan_context
                         : first.bfloat16_operation ? first.bfloat16_operation->d->vulkan_context
                         : first.float8_operation   ? first.float8_operation->d->vulkan_context
                                                    : first.operation->d->gate_up->d->vulkan_context;
    const auto& option = first.qnk_operation        ? first.qnk_operation->d->option
                         : first.bfloat16_operation ? first.bfloat16_operation->d->option
                         : first.float8_operation   ? first.float8_operation->d->option
                                                    : first.operation->d->gate_up->d->option;
    if (!context || activation_variant(option) != 0)
        return false;

    const uint32_t input_columns = first.qnk_operation        ? first.qnk_operation->d->gate_up->input_columns()
                                   : first.bfloat16_operation ? first.bfloat16_operation->d->input_columns
                                   : first.float8_operation   ? first.float8_operation->d->input_columns
                                                              : first.operation->d->gate_up->d->input_columns;
    const uint32_t output_columns = first.qnk_operation        ? first.qnk_operation->d->output_columns
                                    : first.bfloat16_operation ? first.bfloat16_operation->d->output_columns
                                    : first.float8_operation   ? first.float8_operation->d->output_columns
                                                               : first.operation->d->down->d->output_columns;

    const auto& first_request = requests[selected.front().request_index];
    const auto region = first_request.region;
    const auto retained_input = first_request.device_input;
    const ncnn::VkMat* source = retained_input ? retained_input->value() : nullptr;
    size_t available_rows = 0;

    if (region)
    {
        if (region->columns() != input_columns || region->rows() == 0)
            return false;
        available_rows = region->rows();
        if (!resident_combiner)
            resident_combiner = MoeCombine_vulkan::create(context);
        if (!region->bind_context(context, resident_combiner))
            return false;
    }
    else
    {
        if (!source || source->dims != 2 || source->w != static_cast<int>(input_columns)
            || source->h <= 0 || (source->elempack != 1 && source->elempack != 4)
            || source->elemsize != sizeof(float) * static_cast<size_t>(source->elempack)
            || retained_input->context() != context)
            return false;
        available_rows = static_cast<size_t>(source->h) * source->elempack;
        if (retained_input->rows() != available_rows || retained_input->columns() != input_columns)
            return false;
    }

    size_t total_rows = 0;
    uint64_t dispatches = 0;
    uint64_t int4_dispatches = 0;
    std::vector<uint32_t> input_rows;

    for (const Selection& selection : selected)
    {
        if (selection.request_index >= requests.size() || !valid_entry(selection.entry.get()))
            return false;

        const auto& request = requests[selection.request_index];
        const auto* qnk = selection.entry->qnk_operation.get();
        const auto* bf16 = selection.entry->bfloat16_operation.get();
        const auto* fp8 = selection.entry->float8_operation.get();
        const auto* mxfp4 = selection.entry->operation.get();
        const auto& expert_ctx = qnk    ? qnk->d->vulkan_context
                                 : bf16 ? bf16->d->vulkan_context
                                 : fp8  ? fp8->d->vulkan_context
                                        : mxfp4->d->gate_up->d->vulkan_context;
        const uint32_t expert_in = qnk    ? qnk->d->gate_up->input_columns()
                                   : bf16 ? bf16->d->input_columns
                                   : fp8  ? fp8->d->input_columns
                                          : mxfp4->d->gate_up->d->input_columns;
        const uint32_t expert_out = qnk    ? qnk->d->output_columns
                                    : bf16 ? bf16->d->output_columns
                                    : fp8  ? fp8->d->output_columns
                                           : mxfp4->d->down->d->output_columns;

        if (!request.output || !request.device_output || request.region != region
            || (!region && request.device_input != retained_input)
            || request.rows() == 0 || request.rows() != request.device_routes.size()
            || request.columns() != input_columns || expert_ctx != context
            || expert_in != input_columns || expert_out != output_columns
            || request.rows() > context->device()->info.max_workgroup_count_y()
            || request.rows() > static_cast<size_t>(std::numeric_limits<int>::max()) - total_rows)
            return false;

        for (const ExpertRoute& route : request.device_routes)
        {
            if (route.token_index >= available_rows)
                return false;
            input_rows.push_back(route.token_index);
        }

        total_rows += request.rows();
        if (qnk)
        {
            dispatches += (qnk->d->up ? 4u : 3u) + (qnk->d->router_gate ? 2u : 0u);
            int4_dispatches += qnk->d->gate_up->dtype() == DType::Int4 ? 1u : 0u;
            int4_dispatches += qnk->d->down->dtype() == DType::Int4 ? 1u : 0u;
            int4_dispatches += qnk->d->up && qnk->d->up->dtype() == DType::Int4 ? 1u : 0u;
        }
        else if (fp8)
        {
            // Input quantization, gate, up, gated quantization, down.
            dispatches += 5;
        }
        else
        {
            dispatches += 2;
        }
    }

    const bool shared_single_row = can_share_row(available_rows, selected.size(), input_rows);
    dispatches += !shared_single_row;

    VkTransferLease transfer_lease = context->acquire_transfer_slot();
    VkTransferSlot& slot = transfer_lease.slot();
    ncnn::VkMat rows_staging;
    if (!shared_single_row
        && !fill_staging_values(input_rows.data(), input_rows.size(), sizeof(uint32_t),
                                rows_staging, slot.staging_allocator))
        return false;

    Mutex& command_mutex = context->command_mutex();
    command_mutex.lock();
    const bool wave_ok = [&]() -> bool {
        if (!shared_single_row && !input_gather_pipeline
            && !create_pipeline(context, expert_gather_shader,
                                static_cast<int>(sizeof(expert_gather_shader) - 1),
                                option, 0, 0, 128, input_gather_pipeline))
            return false;

        if (slot.command_used && slot.command->reset() != 0)
            return false;
        slot.command_used = true;
        ncnn::VkCompute& cmd = *slot.command;

        ncnn::VkMat region_input;
        ncnn::VkMat rows_gpu;
        ncnn::VkMat input_gpu;
        std::vector<ncnn::VkMat> workspace;
        std::vector<ncnn::VkMat> aligned_inputs;
        std::vector<ncnn::VkMat> bindings;
        std::vector<ncnn::VkMat> outputs;
        std::vector<ncnn::vk_constant_type> constants(3);
        std::vector<ResidentFfnRegion_vulkan::Output> region_outputs;
        outputs.reserve(selected.size());
        region_outputs.reserve(selected.size());

        bool uploaded = false;
        bool downloaded = false;
        const bool inner_ok = [&]() -> bool {
            if (region)
            {
                if (!region->record_input(region_input, cmd, option, uploaded))
                    return false;
                source = &region_input;
            }
            else
            {
                retained_input->prepare_read();
            }

            if (shared_single_row)
            {
                input_gpu = aligned_row_view(*source, 0, 1, cmd, option, context, aligned_inputs, selected.size());
                if (input_gpu.empty())
                    return false;
            }
            else
            {
                if (!record_mapped_upload(rows_staging, rows_gpu, cmd, option))
                    return false;
                input_gpu.create(static_cast<int>(input_columns), static_cast<int>(total_rows),
                                 sizeof(float), context->blob_allocator());
                if (input_gpu.empty())
                    return false;

                constants[0].u32 = input_columns;
                constants[1].u32 = static_cast<uint32_t>(total_rows);
                constants[2].u32 = static_cast<uint32_t>(source->elempack);
                ncnn::VkMat dispatch;
                dispatch.w = static_cast<int>(input_columns);
                dispatch.h = static_cast<int>(std::min(total_rows, size_t(65535)));
                dispatch.c = static_cast<int>((total_rows + 65534) / 65535);
                cmd.record_pipeline_readonly(input_gather_pipeline.get(), {*source, rows_gpu, input_gpu},
                                             {1, 1, 0}, constants, dispatch);
            }

            const bool phased_qnk = selected.size() > 1
                                    && std::all_of(selected.begin(), selected.end(), [](const Selection& selection) {
                                           return selection.entry->qnk_operation != nullptr
                                                  && !selection.entry->qnk_operation->has_router_gate();
                                       });

            // Prefill waves write every routed Expert into one contiguous output
            // buffer so the deferred MoeCombine can consume them as a single
            // dispatch instead of one dispatch per active Expert.
            ncnn::VkMat wave_output_storage;
            if (phased_qnk && !shared_single_row && !region && total_rows != 0)
            {
                wave_output_storage.create(static_cast<int>(output_columns), static_cast<int>(total_rows),
                                           sizeof(float), context->blob_allocator());
                if (wave_output_storage.empty())
                    return false;
            }

            GroupedExpertWave grouped;

            // Plan one grouped pass from a prepared projection. Anything the grouped
            // shader cannot reproduce bit for bit keeps the wave on the old path.
            const auto plan_grouped_pass = [&](const QnkLinear_vulkan& linear,
                                               GroupedExpertPass& plan) -> bool {
                const QnkLinear_vulkan::Implementation& implementation = *linear.d;
                const uint32_t weight_type = grouped_shader_type(implementation.dtype);
                const uint32_t block_elements = qnk_block_size(implementation.dtype);
                const uint32_t block_bytes = static_cast<uint32_t>(qnk_block_bytes(implementation.dtype));
                if (weight_type == grouped_shader_unsupported || block_elements == 0 || block_bytes == 0
                    || implementation.input_group_count != 1 || implementation.columns_offset != 0
                    || implementation.group_size != 0 || implementation.block_count == 0
                    || implementation.block_size != block_bytes
                    || implementation.input_columns % block_elements != 0
                    || implementation.input_columns / block_elements != implementation.block_count
                    || implementation.input_columns % 4 != 0 || implementation.output_columns == 0
                    || implementation.storage.empty() || implementation.bias.empty())
                    return false;

                const uint64_t storage_offset = implementation.storage.buffer_offset();
                const uint64_t bias_offset = implementation.bias.buffer_offset();
                const uint64_t bias_bytes = static_cast<uint64_t>(implementation.output_columns) * sizeof(float);
                // The grouped shader reads the bias from inside the slot's weight
                // storage, so require the documented layout: native blocks first, then
                // one aligned bias segment.
                const uint64_t raw_bytes = qnk_storage_bytes(implementation.dtype,
                                                             implementation.output_columns,
                                                             implementation.input_columns);
                const uint64_t storage_alignment = std::max<uint64_t>(4, context->device()->info.buffer_offset_alignment());
                const uint64_t raw_padding = raw_bytes % storage_alignment == 0
                                                 ? 0
                                                 : storage_alignment - raw_bytes % storage_alignment;
                if (raw_bytes == 0 || bias_offset < storage_offset || (bias_offset - storage_offset) % 4 != 0
                    || bias_offset - storage_offset != raw_bytes + raw_padding
                    || bias_offset - storage_offset + bias_bytes > implementation.storage.buffer_capacity())
                    return false;

                plan.weight_type = weight_type;
                plan.block_count = implementation.block_count;
                plan.block_bytes = block_bytes;
                plan.bias_offset = static_cast<uint32_t>(bias_offset - storage_offset);
                plan.input_columns = implementation.input_columns;
                plan.output_columns = implementation.output_columns;
                return true;
            };

            const auto& device_limits = context->device()->info.physicalDeviceProperties().limits;
            const bool grouped_supported = device_limits.maxPerStageDescriptorStorageBuffers >= grouped_expert_slots + 4u
                                           && device_limits.maxDescriptorSetStorageBuffers >= grouped_expert_slots + 4u;
            if (shared_single_row && grouped_supported && phased_qnk && input_gpu.dims == 2
                && input_gpu.h >= 1
                && plan_grouped_pass(*selected.front().entry->qnk_operation->d->gate_up, grouped.gate_up)
                && plan_grouped_pass(*selected.front().entry->qnk_operation->d->down, grouped.down))
            {
                const QnkExpert_vulkan::Implementation& first_expert = *selected.front().entry->qnk_operation->d;
                const uint64_t gate_groups = (static_cast<uint64_t>(grouped.gate_up.output_columns) + 3u) / 4u;
                const uint64_t down_groups = (static_cast<uint64_t>(grouped.down.output_columns) + 3u) / 4u;
                const uint64_t max_workgroups = static_cast<uint64_t>(context->device()->info.max_workgroup_count_x());
                const uint64_t max_threads = static_cast<uint64_t>(std::numeric_limits<int>::max());
                bool usable = first_expert.intermediate_columns != 0
                              && grouped.gate_up.output_columns == first_expert.intermediate_columns * 2u
                              && grouped.down.input_columns == first_expert.intermediate_columns
                              && gate_groups <= max_workgroups && down_groups <= max_workgroups
                              && gate_groups * 128u <= max_threads && down_groups * 128u <= max_threads;

                uint32_t rows_per_slot = 0;
                for (const Selection& selection : selected)
                {
                    const ExpertRequest& request = requests[selection.request_index];
                    rows_per_slot = std::max(rows_per_slot, static_cast<uint32_t>(request.rows()));
                }
                const size_t alignment = std::max<size_t>(4, context->device()->info.buffer_offset_alignment());
                const uint64_t max_tile_groups = static_cast<uint64_t>(context->device()->info.max_workgroup_count_y());
                const auto chunk_rows_usable = [&](uint32_t chunk_rows_per_slot) {
                    const uint64_t gate_slot_bytes = static_cast<uint64_t>(chunk_rows_per_slot)
                                                     * grouped.gate_up.output_columns * sizeof(float);
                    const uint64_t intermediate_slot_bytes = static_cast<uint64_t>(chunk_rows_per_slot)
                                                             * grouped.intermediate_columns * sizeof(float);
                    const uint64_t down_slot_bytes = static_cast<uint64_t>(chunk_rows_per_slot)
                                                     * grouped.down.output_columns * sizeof(float);
                    const uint64_t tile_groups = (static_cast<uint64_t>(chunk_rows_per_slot)
                                                  + grouped_expert_tile_rows - 1)
                                                 / grouped_expert_tile_rows;
                    return chunk_rows_per_slot != 0 && tile_groups <= max_tile_groups
                           && gate_slot_bytes % alignment == 0 && intermediate_slot_bytes % alignment == 0
                           && down_slot_bytes % alignment == 0;
                };
                if (usable && !chunk_rows_usable(rows_per_slot))
                    usable = false;

                if (usable)
                {
                    grouped.intermediate_columns = first_expert.intermediate_columns;
                    for (size_t idx = 0; idx < selected.size(); ++idx)
                    {
                        const Selection& selection = selected[idx];
                        const ExpertRequest& request = requests[selection.request_index];
                        const QnkExpert_vulkan::Implementation& expert = *selection.entry->qnk_operation->d;
                        bool matches = !expert.up && !expert.router_gate && expert.gate_up && expert.down
                                       && expert.intermediate_columns == grouped.intermediate_columns
                                       && expert.activation == first_expert.activation
                                       && expert.activation_limit == first_expert.activation_limit
                                       && expert.interleave_gate_up_rows == first_expert.interleave_gate_up_rows;
                        if (matches && idx != 0)
                        {
                            GroupedExpertPass gate_plan;
                            GroupedExpertPass down_plan;
                            matches = plan_grouped_pass(*expert.gate_up, gate_plan)
                                      && plan_grouped_pass(*expert.down, down_plan)
                                      && gate_plan.weight_type == grouped.gate_up.weight_type
                                      && gate_plan.block_count == grouped.gate_up.block_count
                                      && gate_plan.block_bytes == grouped.gate_up.block_bytes
                                      && gate_plan.bias_offset == grouped.gate_up.bias_offset
                                      && gate_plan.input_columns == grouped.gate_up.input_columns
                                      && gate_plan.output_columns == grouped.gate_up.output_columns
                                      && down_plan.weight_type == grouped.down.weight_type
                                      && down_plan.block_count == grouped.down.block_count
                                      && down_plan.block_bytes == grouped.down.block_bytes
                                      && down_plan.bias_offset == grouped.down.bias_offset
                                      && down_plan.input_columns == grouped.down.input_columns
                                      && down_plan.output_columns == grouped.down.output_columns;
                        }
                        if (!matches)
                        {
                            usable = false;
                            break;
                        }
                        grouped.gate_slots.push_back({expert.gate_up->d->storage,
                                                      selection.entry->qnk_operation.get(),
                                                      static_cast<uint32_t>(selection.request_index),
                                                      static_cast<uint32_t>(request.rows())});
                        grouped.down_slots.push_back({expert.down->d->storage,
                                                      selection.entry->qnk_operation.get(),
                                                      static_cast<uint32_t>(selection.request_index),
                                                      static_cast<uint32_t>(request.rows())});
                    }
                    if (usable)
                    {
                        // Assign Experts to chunks by descending row count so all
                        // members of a chunk have near-equal height and grid.y only
                        // covers the rows that chunk actually needs.
                        const size_t count = grouped.gate_slots.size();
                        grouped.order.resize(count);
                        for (size_t index = 0; index < count; ++index)
                            grouped.order[index] = static_cast<uint32_t>(index);
                        std::stable_sort(grouped.order.begin(), grouped.order.end(),
                                         [&grouped](uint32_t left, uint32_t right) {
                                             return grouped.gate_slots[left].rows > grouped.gate_slots[right].rows;
                                         });
                        const size_t chunks = (count + grouped_expert_chunk - 1) / grouped_expert_chunk;
                        grouped.chunk_rows.assign(chunks, 0);
                        for (size_t position = 0; position < count; ++position)
                        {
                            const size_t chunk = position / grouped_expert_chunk;
                            grouped.chunk_rows[chunk] = std::max(grouped.chunk_rows[chunk],
                                                                 grouped.gate_slots[grouped.order[position]].rows);
                        }
                        for (uint32_t chunk_rows_per_slot : grouped.chunk_rows)
                        {
                            if (!chunk_rows_usable(chunk_rows_per_slot))
                            {
                                usable = false;
                                break;
                            }
                        }
                    }
                }

                grouped.active = usable
                                 && create_grouped_expert_pipeline(context, option, grouped.gate_up.weight_type,
                                                                   grouped.gate_up.pipeline)
                                 && create_grouped_expert_pipeline(context, option, grouped.down.weight_type,
                                                                   grouped.down.pipeline);
                if (grouped.active)
                {
                    const uint32_t act_code = first_expert.activation == ExpertActivation::GptOssSwiGlu ? 0u
                                              : first_expert.activation == ExpertActivation::GeluTanh   ? 3u
                                              : first_expert.activation == ExpertActivation::Relu2      ? 4u
                                                                                                        : 1u;
                    const bool has_limit = first_expert.activation_limit > 0.0f;
                    const uint32_t packed_mode = first_expert.interleave_gate_up_rows ? 0u : 1u;
                    // The grouped pass is an optimization; if the pipeline cannot be
                    // created the wave keeps the per-Expert activation dispatch.
                    if (create_grouped_swiglu_pipeline(context, option, act_code, has_limit, packed_mode,
                                                       grouped.swiglu.pipeline))
                    {
                        grouped.swiglu.intermediate_columns = grouped.intermediate_columns;
                        grouped.swiglu.packed_mode = packed_mode;
                        grouped.swiglu.activation_limit = first_expert.activation_limit;
                    }
                }
                if (!grouped.active)
                {
                    grouped.gate_slots.clear();
                    grouped.down_slots.clear();
                    grouped.chunk_rows.clear();
                }
            }

            std::vector<ncnn::VkMat> grouped_retained;
            size_t offset = 0;
            if (grouped.active)
            {
                if (!record_grouped_expert_wave(grouped, input_gpu, requests, region != nullptr,
                                                shared_single_row, context, option, cmd, slot,
                                                grouped_retained, outputs, region_outputs))
                    return false;
                // The wave records two grouped dispatches per chunk plus one SwiGLU
                // dispatch per Expert instead of the per-Expert projection triple.
                dispatches -= static_cast<uint64_t>(3u) * selected.size();
                dispatches += grouped.dispatch_count;
                offset = total_rows;
            }
            else if (phased_qnk)
            {
                static const size_t phased_chunk_size = 64;
                std::vector<ncnn::VkMat> chunk_inputs;
                std::vector<QnkExpert_vulkan::PhaseScratch> chunk_scratches;
                chunk_inputs.reserve(phased_chunk_size);
                chunk_scratches.reserve(phased_chunk_size);

                for (size_t chunk_start = 0; chunk_start < selected.size(); chunk_start += phased_chunk_size)
                {
                    const size_t chunk_end = std::min(selected.size(), chunk_start + phased_chunk_size);
                    const size_t chunk_count = chunk_end - chunk_start;
                    chunk_inputs.clear();
                    chunk_scratches.resize(chunk_count);

                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        const auto& request = requests[selection.request_index];
                        ncnn::VkMat input_view = aligned_row_view(input_gpu, shared_single_row ? 0 : offset,
                                                                  request.rows(), cmd, option, context,
                                                                  aligned_inputs, selected.size());
                        ncnn::VkMat output_gpu = wave_output_storage.empty()
                                                     ? ncnn::VkMat()
                                                     : row_view(wave_output_storage, offset, request.rows());
                        if (wave_output_storage.empty())
                            output_gpu.create(static_cast<int>(output_columns), static_cast<int>(request.rows()),
                                              sizeof(float), context->blob_allocator());
                        if (input_view.empty() || output_gpu.empty())
                            return false;
                        chunk_inputs.push_back(input_view);
                        outputs.push_back(output_gpu);
                        if (region)
                            region_outputs.push_back({request.region_index, output_gpu, request.device_routes});
                        offset += request.rows();
                    }

                    // Phase 1: record all gate/up projections across the chunk without
                    // intervening SwiGLU/down barriers so experts overlap across GPU SMs.
                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        if (!selection.entry->qnk_operation->record_gate_up(chunk_inputs[local], chunk_scratches[local],
                                                                            cmd, workspace, bindings, constants))
                            return false;
                    }
                    // Phase 2: record all SwiGLU activations.
                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        selection.entry->qnk_operation->record_swiglu(chunk_scratches[local], cmd, bindings, constants);
                    }
                    // Phase 3: record all down projections.
                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        if (!selection.entry->qnk_operation->record_down(chunk_inputs[local], chunk_scratches[local],
                                                                         outputs[chunk_start + local], cmd, workspace,
                                                                         bindings, constants))
                            return false;
                    }
                }
            }
            else
            {
                for (const Selection& selection : selected)
                {
                    const auto& request = requests[selection.request_index];
                    ncnn::VkMat input_view = aligned_row_view(input_gpu, shared_single_row ? 0 : offset,
                                                              request.rows(), cmd, option, context,
                                                              aligned_inputs, selected.size());
                    ncnn::VkMat output_gpu(static_cast<int>(output_columns), static_cast<int>(request.rows()),
                                           sizeof(float), context->blob_allocator());
                    if (input_view.empty() || output_gpu.empty())
                        return false;
                    outputs.push_back(output_gpu);

                    if (selection.entry->qnk_operation)
                    {
                        if (!selection.entry->qnk_operation->record(input_view, output_gpu, cmd, workspace, bindings, constants))
                            return false;
                    }
                    else if (selection.entry->bfloat16_operation)
                    {
                        if (!selection.entry->bfloat16_operation->record(input_view, output_gpu, cmd, workspace, bindings, constants))
                            return false;
                    }
                    else if (selection.entry->float8_operation)
                    {
                        if (!selection.entry->float8_operation->record(input_view, output_gpu, cmd, workspace))
                            return false;
                        // The macro chain allocates its own result buffer.
                        outputs.back() = output_gpu;
                    }
                    else
                    {
                        workspace.emplace_back();
                        auto& intermediate = workspace.back();
                        intermediate.create(static_cast<int>(selection.entry->operation->d->down->d->input_columns),
                                            static_cast<int>(request.rows()), sizeof(float), context->blob_allocator());
                        if (intermediate.empty())
                            return false;
                        selection.entry->operation->record(input_view, intermediate, output_gpu, cmd, bindings, constants);
                    }

                    if (region)
                        region_outputs.push_back({request.region_index, output_gpu, request.device_routes});
                    offset += request.rows();
                }
            }

            if (region && !region->record_outputs(region_outputs, cmd, option, downloaded))
                return false;
            if (region)
                region->mark_submit_attempted();
            if (submit_wait(cmd, context->device()) != 0)
                return false;
            if (region && !region->complete_wave())
                return false;

            std::vector<std::shared_ptr<DeviceTensor_vulkan>> completed;
            completed.reserve(selected.size());
            for (const ncnn::VkMat& output : outputs)
            {
                auto val = std::make_shared<DeviceTensor_vulkan>();
                if (!val->assign_completed(output, context))
                    return false;
                completed.push_back(std::move(val));
            }
            for (size_t i = 0; i < selected.size(); ++i)
                *requests[selected[i].request_index].device_output = std::move(completed[i]);

            auto& state = context->runtime_state();
            state.dispatches += dispatches + (region && region->complete() ? region->completed_combine_dispatches() : 0);
            state.int4_dispatches += int4_dispatches;
            state.batch_uploads += uploaded ? 1 : 0;
            state.batch_downloads += downloaded ? 1 : 0;
            ++state.compute_submissions;
            return true;
        }();
        if (!inner_ok)
        {
            (void)cmd.reset();
            if (region)
                region->abort_wave();
            return false;
        }
        return true;
    }();
    command_mutex.unlock();
    return wave_ok;
}

} // namespace moe
} // namespace ncnn
