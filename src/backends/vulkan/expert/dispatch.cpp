#include "backends/vulkan/expert/backend.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/linear/internal.h"
#include "backends/vulkan/linear/qnk_layout.h"
#include "kernels/qnk.h"
#include "kernels/vulkan/expert_gather.comp.hex.h"
#include "kernels/vulkan/mxfp4_indexed.comp.hex.h"
#include "kernels/vulkan/mxfp4_route_aggregation.comp.hex.h"
#include "kernels/vulkan/qnk_expert_grouped.comp.hex.h"
#include "kernels/vulkan/qnk_expert_iq.comp.hex.h"
#include "ncnn/moe/compat.h"

#include <command.h>
#include <gpu.h>
#include <mat.h>
#include <pipeline.h>

#include <algorithm>
#include <cstring>
#include <limits>

#ifndef NCNN_MOE_VULKAN_INDEXED_CM
#define NCNN_MOE_VULKAN_INDEXED_CM 0
#endif
#define NCNN_MOE_QNK_INDEXED_CM_BIT 32

namespace ncnn {
namespace moe {

// The transfer slot owns these 32-bit tables until the submission completes.
// On UMA the shader can read small tables directly from the staging buffer.
static bool record_routes(ncnn::VkMat& staging, ncnn::VkMat& dst, ncnn::VkCompute& cmd,
                          const ncnn::Option& opt, const VulkanContext& context)
{
    if (!context.support_direct_host_buffer(staging.buffer_capacity()))
        return record_mapped_upload(staging, dst, cmd, opt);

    dst = bind_host_in(staging);
    return true;
}

// A shared decode row needs validation only. Otherwise write the row map
// directly into the transfer slot used by gather or the indexed projection.
bool VulkanExpertBackend::WorkItem::prepare_rows(Span<const Selection> selected, size_t available,
                                                 size_t count, VkTransferSlot& slot) const
{
    const auto& first = requests[selected.front().request_index];
    uint32_t* rows = nullptr;
    if (count)
    {
        if (!prepare_staging_batch(slot.upload, 1, static_cast<uint32_t>(count), slot.staging_allocator))
            return false;
        rows = static_cast<uint32_t*>(slot.upload.mapped_ptr());
    }

    for (const Selection& selection : selected)
    {
        const auto& request = requests[selection.request_index];
        if (request.region != first.region || (!first.region && request.device_input != first.device_input)
            || request.device_routes.size() != request.rows())
            return false;
        if (!rows)
        {
            if (request.rows() != 1 || request.device_routes[0].token_index != 0)
                return false;
            continue;
        }
        for (const ExpertRoute& route : request.device_routes)
        {
            if (route.token_index >= available)
                return false;
            *rows++ = route.token_index;
        }
    }
    return true;
}

bool VulkanExpertBackend::forward_batch(WorkItem& work, Span<const Selection> selected)
{
    const auto& requests = work.requests;
    auto& workspace = work.device.storage;
    auto& outputs = work.device.results;
    if (selected.empty())
        return true;

    const Mxfp4Expert_vulkan::Implementation& first_expert = *selected.front().entry->operation->d;
    const Mxfp4Linear_vulkan::Implementation& first_gate = *first_expert.gate_up->d;
    const Mxfp4Linear_vulkan::Implementation& first_down = *first_expert.down->d;

    const auto& context = first_gate.vulkan_context;
    const auto& option = first_gate.option;
    const uint32_t input_columns = first_gate.input_columns;
    const uint32_t output_columns = first_down.output_columns;
    const auto& region = requests[selected.front().request_index].region;
    if (region)
    {
        if (region->columns() != input_columns || !region->rows())
            return false;
        if (!resident_combiner)
            resident_combiner = MoeCombine_vulkan::create(context);
        if (!region->bind_context(context, resident_combiner))
            return false;
    }

    const uint32_t first_intermediate_columns = first_down.input_columns;
    bool use_indexed = has_flag(optimization_flags, OptimizationVulkanIndexedExperts)
                       && selected.size() >= 4
                       && selected.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())
                       && input_columns != 0 && first_intermediate_columns != 0 && output_columns != 0
                       && first_gate.indexed_storage && first_down.indexed_storage
                       && !first_gate.storage.empty() && !first_down.storage.empty();

    VulkanRuntimeState& state = context->runtime_state();
    bool retain_output = region != nullptr;
    bool download_output = false;
    size_t total_rows = 0;
    size_t maximum_request_rows = 0;

    for (const Selection& selection : selected)
    {
        const ExpertRequest& request = requests[selection.request_index];
        const auto& expert = *selection.entry->operation->d;
        const auto& gate = *expert.gate_up->d;
        const auto& down = *expert.down->d;
        if (request.columns() != input_columns || gate.input_columns != input_columns || down.output_columns != output_columns
            || request.rows() > static_cast<size_t>(std::numeric_limits<int>::max()) - total_rows)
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
        download_output = download_output || (!region && !request.device_output);
        total_rows += request.rows();
    }

    // Amortize the indexed shader's slot switch over enough experts.
    const bool tiled = maximum_request_rows >= 2;
    const size_t chunks = (selected.size() + group_size - 1) / group_size;
    use_indexed = use_indexed && selected.size() > chunks * (tiled ? 4u : 6u);
    if (use_indexed && !indexed_pipeline)
    {
        ncnn::vk_specialization_type spec[1];
        spec[0].u32 = 32;
        use_indexed = create_pipeline(context, mxfp4_indexed_shader,
                                      static_cast<int>(sizeof(mxfp4_indexed_shader) - 1), option,
                                      0, option.use_subgroup_ops ? 1u : 0u, 32, indexed_pipeline,
                                      spec, 0, 1, 1, true);
    }
    if (use_indexed)
    {
        const uint64_t lx = indexed_pipeline->local_size_x();
        const uint64_t max_w = std::numeric_limits<int>::max();
        use_indexed = lx && lx <= max_w && std::max(first_intermediate_columns, output_columns) <= (max_w - (lx - 1)) / lx;
    }

    ActivationBuffer* aggregated_output = nullptr;
    uint32_t aggregated_token_count = 0;
    const bool use_route_agg = !retain_output
                               && route_aggregation_enabled(requests, selected, output_columns,
                                                            aggregated_output, aggregated_token_count,
                                                            optimization_flags);
    const auto& retained_input = requests[selected.front().request_index].device_input;
    const ncnn::VkMat* retained_value = retained_input ? retained_input->value() : nullptr;
    const uint32_t input_pack = region ? 1 : (retained_value ? static_cast<uint32_t>(retained_value->elempack) : 0);
    const uint64_t input_rows_available = region ? region->rows()
                                                 : (retained_value && retained_value->h > 0
                                                        ? static_cast<uint64_t>(retained_value->h) * input_pack
                                                        : 0);
    bool use_device_input = region
                            || (retained_value && retained_input->context() == context
                                && retained_value->dims == 2
                                && retained_value->w == static_cast<int>(input_columns)
                                && (input_pack == 1 || input_pack == 4)
                                && retained_value->elemsize == sizeof(float) * input_pack
                                && retained_input->columns() == input_columns
                                && retained_input->rows() == input_rows_available);
    VkTransferLease transfer_lease = context->acquire_transfer_slot();
    VkTransferSlot& slot = transfer_lease.slot();
    const bool single = !use_indexed && input_rows_available == 1 && total_rows == selected.size();
    if (use_device_input)
        use_device_input = work.prepare_rows(selected, input_rows_available, single ? 0 : total_rows, slot);
    const bool shared_single_row = use_device_input && single;
    if (use_device_input && !shared_single_row && !input_gather_pipeline)
    {
        use_device_input = create_pipeline(context, expert_gather_shader,
                                           static_cast<int>(sizeof(expert_gather_shader) - 1),
                                           option, 0, 0, 128, input_gather_pipeline,
                                           {}, 0, 1, 1, true);
    }

    if (region && !use_device_input)
        return false;

    if (!use_device_input)
    {
        for (const Selection& selection : selected)
            if (!requests[selection.request_index].has_host_input())
                return false;
        if (!prepare_staging_batch(slot.upload, total_rows, input_columns, slot.staging_allocator))
            return false;
    }

    // Write the indexed layout directly into the leased staging buffers.
    uint32_t* expert_row_offsets = nullptr;
    uint32_t* row_slots = nullptr;
    if (use_indexed)
    {
        if (!prepare_staging_batch(slot.expert_slots, 1, static_cast<uint32_t>(total_rows), slot.staging_allocator, sizeof(uint32_t))
            || !prepare_staging_batch(slot.expert_row_offsets, 1, static_cast<uint32_t>(selected.size() + 1), slot.staging_allocator, sizeof(uint32_t)))
            return false;
        row_slots = static_cast<uint32_t*>(slot.expert_slots.mapped_ptr());
        expert_row_offsets = static_cast<uint32_t*>(slot.expert_row_offsets.mapped_ptr());
    }

    size_t row_offset = 0;
    auto* mapped_input_data = use_device_input ? nullptr : static_cast<uint8_t*>(slot.upload.mapped_ptr());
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
            std::fill_n(row_slots + row_offset, request.rows(), static_cast<uint32_t>(i));
        }
        row_offset += request.rows();
    }
    if (use_indexed)
        expert_row_offsets[selected.size()] = static_cast<uint32_t>(row_offset);

    const size_t descriptor_alignment = std::max<size_t>(4, context->device()->info.buffer_offset_alignment());
    const bool align_output_rows = selected.size() > 1
                                   && (static_cast<size_t>(output_columns) * sizeof(float)) % descriptor_alignment != 0;
    const bool direct_in = !use_device_input
                           && context->support_direct_host_buffer(total_rows * input_columns * sizeof(float), DType::Float32);
    const bool direct_out = download_output && !retain_output && !use_route_agg && !align_output_rows
                            && context->support_direct_host_buffer(total_rows * output_columns * sizeof(float), DType::Float32);
    const size_t download_rows = use_route_agg ? aggregated_token_count : total_rows;
    if ((download_output || use_route_agg)
        && !prepare_staging_batch(slot.download, download_rows, output_columns, slot.staging_allocator))
        return false;

    if (use_route_agg)
    {
        // Input row ids have already been staged. Reuse their storage for
        // the prefix sum and scatter each route directly into its upload.
        auto& offsets = work.route_offsets;
        offsets.assign(aggregated_token_count + 1, 0);
        for (const Selection& selection : selected)
            for (const auto& route : requests[selection.request_index].route_aggregation.routes)
                ++offsets[route.token_index + 1];
        for (uint32_t i = 0; i < aggregated_token_count; ++i)
            offsets[i + 1] += offsets[i];

        if (!fill_staging_values(offsets.data(), offsets.size(), sizeof(uint32_t), slot.route_offsets, slot.staging_allocator)
            || !prepare_staging_batch(slot.route_rows, 1, static_cast<uint32_t>(total_rows), slot.staging_allocator, sizeof(uint32_t))
            || !prepare_staging_batch(slot.route_weights, 1, static_cast<uint32_t>(total_rows), slot.staging_allocator, sizeof(float)))
            return false;

        auto* rows = static_cast<uint32_t*>(slot.route_rows.mapped_ptr());
        auto* weights = static_cast<float*>(slot.route_weights.mapped_ptr());
        uint32_t row = 0;
        for (const Selection& selection : selected)
        {
            for (const auto& route : requests[selection.request_index].route_aggregation.routes)
            {
                const uint32_t index = offsets[route.token_index]++;
                rows[index] = row++;
                weights[index] = route.weight;
            }
        }
    }

    const bool use_direct_output = download_output && !use_route_agg && selected.size() == 1;
    ActivationBuffer combined_output;
    ActivationBuffer& host_output = use_direct_output ? *requests[selected.front().request_index].output
                                                      : combined_output;
    if (download_output && !use_route_agg && !use_direct_output)
        host_output.reset(total_rows, output_columns, false);

    bool region_uploaded = false;
    bool region_downloaded = false;
    Mutex& command_mutex = context->command_mutex();
    command_mutex.lock();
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
        if (align_output_rows || region)
            outputs.resize(selected.size());

        const bool inner_ok = [&]() -> bool {
            if (use_device_input)
            {
                if (region)
                {
                    if (!region->record_input(region_input, cmd, option, region_uploaded))
                        return false;
                    retained_value = &region_input;
                }
                else
                {
                    retained_input->prepare_read();
                }

                if (shared_single_row)
                {
                    input_gpu = aligned_row_view(*retained_value, 0, 1, cmd, option,
                                                 context, workspace, selected.size());
                    if (input_gpu.empty())
                        return false;
                }
                else
                {
                    if (!record_routes(slot.upload, input_rows_gpu, cmd, option, *context))
                        return false;
                    input_gpu.create(static_cast<int>(input_columns), static_cast<int>(total_rows),
                                     sizeof(float), context->blob_allocator());
                    if (input_gpu.empty())
                        return false;

                    ncnn::vk_constant_type constants[3];
                    constants[0].u32 = input_columns;
                    constants[1].u32 = static_cast<uint32_t>(total_rows);
                    constants[2].u32 = input_pack;

                    record_pipeline(cmd, input_gather_pipeline.get(), {*retained_value, input_rows_gpu, input_gpu},
                                    {1, 1, 0}, constants, static_cast<int>(input_columns),
                                    static_cast<int>(std::min(total_rows, size_t(65535))), static_cast<int>((total_rows + 65534) / 65535));
                }
            }
            else if (direct_in)
            {
                input_gpu = bind_host_in(slot.upload);
            }
            else
            {
                if (!record_mapped_upload(slot.upload, input_gpu, cmd, option))
                    return false;
            }

            if (direct_out)
                output_gpu = bind_host_out(slot.download);
            else
                output_gpu.create(static_cast<int>(output_columns), static_cast<int>(total_rows),
                                  sizeof(float), context->blob_allocator());
            if (output_gpu.empty())
                return false;

            if (use_indexed)
            {
                if (!record_routes(slot.expert_slots, expert_ids_gpu, cmd, option, *context))
                    return false;
                if (tiled
                    && !record_routes(slot.expert_row_offsets, expert_row_offsets_gpu, cmd, option, *context))
                    return false;

                intermediate_gpu.create(static_cast<int>(first_intermediate_columns),
                                        static_cast<int>(total_rows),
                                        sizeof(float), context->blob_allocator());
                if (intermediate_gpu.empty())
                    return false;

                ncnn::VkMat bindings[group_size + 3];
                static const unsigned char readonly[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0};
                ncnn::vk_constant_type constants[20];
                constants[0].u32 = first_gate.input_columns;
                constants[1].u32 = first_gate.output_columns;
                constants[2].u32 = first_down.input_columns;
                constants[3].u32 = first_down.output_columns;
                constants[4].u32 = first_gate.block_count;
                constants[5].u32 = first_down.block_count;
                constants[6].u32 = static_cast<uint32_t>(total_rows);
                constants[8].u32 = 0;
                constants[9].u32 = first_gate.indexed_scales_word_offset;
                constants[10].u32 = first_gate.indexed_bias_word_offset;
                constants[11].u32 = 0;
                constants[12].u32 = first_down.indexed_scales_word_offset;
                constants[13].u32 = first_down.indexed_bias_word_offset;
                constants[15].u32 = first_expert.activation == ExpertActivation::GptOssSwiGlu ? 0u
                                    : first_expert.activation == ExpertActivation::Relu2      ? 2u
                                    : first_expert.activation == ExpertActivation::GeluTanh   ? 3u
                                                                                              : 1u;
                constants[16].f = first_expert.activation_limit;

                for (size_t chunk_begin = 0; chunk_begin < selected.size(); chunk_begin += group_size)
                {
                    const size_t chunk_end = std::min(selected.size(), chunk_begin + static_cast<size_t>(group_size));
                    const uint32_t chunk_count = static_cast<uint32_t>(chunk_end - chunk_begin);
                    const uint32_t row_base = expert_row_offsets[chunk_begin];
                    const uint32_t row_end = expert_row_offsets[chunk_end];
                    const uint32_t chunk_rows = row_end - row_base;
                    uint32_t chunk_max_rows = 0;
                    for (size_t s = chunk_begin; s < chunk_end; ++s)
                        chunk_max_rows = std::max(chunk_max_rows, static_cast<uint32_t>(requests[selected[s].request_index].rows()));

                    const uint32_t chunk_tile_mode = tiled && chunk_max_rows >= 2 ? 1u : 0u;
                    bindings[0] = input_gpu;
                    for (uint32_t s = 0; s < chunk_count; ++s)
                        bindings[s + 1] = selected[chunk_begin + s].entry->operation->d->gate_up->d->storage;
                    for (uint32_t s = chunk_count; s < group_size; ++s)
                        bindings[s + 1].release();
                    bindings[group_size + 1] = chunk_tile_mode != 0 ? expert_row_offsets_gpu : expert_ids_gpu;
                    bindings[group_size + 2] = intermediate_gpu;
                    constants[7].u32 = chunk_count;
                    constants[14].u32 = 0;
                    constants[17].u32 = chunk_tile_mode;
                    constants[18].u32 = row_base;
                    constants[19].u32 = static_cast<uint32_t>(chunk_begin);

                    const uint32_t rows = chunk_tile_mode ? (chunk_max_rows + 1) / 2 : chunk_rows;
                    const uint32_t depth = chunk_tile_mode ? chunk_count : 1;
                    record_dispatch(cmd, indexed_pipeline, bindings, readonly, constants, first_intermediate_columns, rows, depth);

                    bindings[0] = intermediate_gpu;
                    for (uint32_t s = 0; s < chunk_count; ++s)
                        bindings[s + 1] = selected[chunk_begin + s].entry->operation->d->down->d->storage;
                    bindings[group_size + 2] = output_gpu;
                    constants[14].u32 = 1;

                    record_dispatch(cmd, indexed_pipeline, bindings, readonly, constants, output_columns, rows, depth);
                }
            }
            else
            {
                workspace.reserve(selected.size());
                row_offset = 0;

                for (size_t s = 0; s < selected.size(); ++s)
                {
                    const Selection& selection = selected[s];
                    const ExpertRequest& request = requests[selection.request_index];
                    const auto& expert = *selection.entry->operation->d;
                    const uint32_t intermediate_columns = expert.down->d->input_columns;

                    ncnn::VkMat input_view = aligned_row_view(input_gpu, shared_single_row ? 0 : row_offset,
                                                              request.rows(), cmd, option,
                                                              context, workspace, selected.size());
                    ncnn::VkMat output_view = row_view(output_gpu, row_offset, request.rows());
                    if (input_view.empty() || output_view.empty())
                        return false;

                    if (align_output_rows)
                    {
                        outputs[s].value.create(output_view.w, output_view.h, sizeof(float),
                                                context->blob_allocator());
                        output_view = outputs[s].value;
                        if (output_view.empty())
                            return false;
                    }

                    workspace.emplace_back();
                    ncnn::VkMat& intermediate = workspace.back();
                    intermediate.create(static_cast<int>(intermediate_columns), static_cast<int>(request.rows()),
                                        sizeof(float), context->blob_allocator());
                    if (intermediate.empty())
                        return false;

                    selection.entry->operation->record(input_view, intermediate, output_view, cmd);
                    if (align_output_rows)
                    {
                        ncnn::VkMat dst = row_view(output_gpu, row_offset, request.rows());
                        if (!record_row_copy(output_view, dst, cmd, option))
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
                    if (region || request.device_output)
                    {
                        ncnn::VkMat src = row_view(output_gpu, row_offset, request.rows());
                        cmd.record_clone(src, outputs[s].value, option);
                    }
                    row_offset += request.rows();
                }
            }

            if (region)
            {
                row_offset = 0;
                for (size_t s = 0; s < selected.size(); ++s)
                {
                    const auto& request = requests[selected[s].request_index];
                    auto& result = outputs[s];
                    result.index = request.region_index;
                    result.routes = request.device_routes;
                    if (!align_output_rows)
                        result.value = row_view(output_gpu, row_offset, request.rows());
                    if (result.value.empty())
                        return false;
                    row_offset += request.rows();
                }
                return region->submit(outputs, cmd, option, region_downloaded);
            }

            if (use_route_agg)
            {
                ncnn::VkMat route_offsets_gpu;
                ncnn::VkMat route_rows_gpu;
                ncnn::VkMat route_weights_gpu;
                if (!record_routes(slot.route_offsets, route_offsets_gpu, cmd, option, *context)
                    || !record_routes(slot.route_rows, route_rows_gpu, cmd, option, *context)
                    || !record_routes(slot.route_weights, route_weights_gpu, cmd, option, *context))
                    return false;

                if (!route_aggregation_pipeline
                    && !create_pipeline(context, mxfp4_route_aggregation_shader,
                                        static_cast<int>(sizeof(mxfp4_route_aggregation_shader) - 1),
                                        option, 0, 0, 128, route_aggregation_pipeline))
                    return false;

                ncnn::VkMat aggregated_gpu(static_cast<int>(output_columns), static_cast<int>(aggregated_token_count),
                                           sizeof(float), context->blob_allocator());
                if (aggregated_gpu.empty())
                    return false;

                ncnn::vk_constant_type constants[2];
                constants[0].u32 = output_columns;
                constants[1].u32 = aggregated_token_count;
                record_pipeline(cmd, route_aggregation_pipeline.get(), {output_gpu, route_offsets_gpu, route_rows_gpu, route_weights_gpu, aggregated_gpu},
                                {1, 1, 1, 1, 0}, constants, static_cast<int>(output_columns * 128), static_cast<int>(aggregated_token_count));

                if (!record_staging_download(aggregated_gpu, aggregated_token_count, output_columns,
                                             slot.download, cmd, first_down.vulkan_context->device(),
                                             first_down.option, aggregated_output->dtype())
                    || submit_wait(cmd, context->device()) != 0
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

                if (submit_wait(cmd, context->device()) != 0)
                    return false;
                if (use_direct_output)
                    host_output.reset(total_rows, output_columns, false);
                if (download_output && !copy_staging_to_cpu_batch(slot.download, host_output))
                    return false;
            }

            if (retain_output)
            {
                row_offset = 0;
                for (size_t s = 0; s < selected.size(); ++s)
                {
                    const auto& request = requests[selected[s].request_index];
                    if (request.device_output)
                    {
                        const ncnn::VkMat& value = align_output_rows ? outputs[s].value
                                                                     : row_view(output_gpu, row_offset, request.rows());
                        if (!request.device_output->assign_completed(value, context))
                            return false;
                    }
                    row_offset += request.rows();
                }
            }

            return true;
        }();
        if (!inner_ok)
        {
            (void)cmd.reset();
            if (region)
                region->abort_wave();
        }
        return inner_ok;
    }();
    // Retain host capacity only. Release every device view under the allocator lock.
    outputs.clear();
    workspace.clear();
    command_mutex.unlock();
    if (!command_ok)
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

    const uint64_t proj_dispatches = 2u * static_cast<uint64_t>(use_indexed ? chunks : selected.size());
    state.dispatches += proj_dispatches + static_cast<uint64_t>(use_route_agg)
                        + static_cast<uint64_t>(use_device_input && !shared_single_row);
    ++state.compute_submissions;
    if (!use_device_input || region_uploaded)
        ++state.batch_uploads;
    if (download_output || use_route_agg || region_downloaded)
        ++state.batch_downloads;
    return true;
}

// Each expert reads the same decode row. Leave dispatches at zero if the
// projections need the phased path. Once recording starts, propagate errors.
bool VulkanExpertBackend::record_grouped(DeviceWork& work, Span<const Selection> selected,
                                         const ncnn::VkMat& input, ncnn::VkCompute& cmd, uint64_t& dispatches)
{
    const auto& first = *selected.front().entry->qnk_operation->d;
    const auto& context = first.vulkan_context;
    const auto& info = context->device()->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    const uint64_t alignment = std::max<uint64_t>(4, info.buffer_offset_alignment());
    if (limits.maxPerStageDescriptorStorageBuffers < group_size + 3
        || limits.maxDescriptorSetStorageBuffers < group_size + 3
        || input.dims != 2 || input.h != 1 || !first.intermediate_columns || !first.gate_up || !first.down)
        return true;

    const auto& gate0 = *first.gate_up->d;
    const auto& down0 = *first.down->d;
    if (gate0.output_columns != first.intermediate_columns * 2u || down0.input_columns != first.intermediate_columns
        || first.intermediate_columns * sizeof(float) % alignment != 0)
        return true;

    // Cache hits and upload batches can have different neighbors. Split
    // compatible projections into runs without reordering the routes.
    work.phases.reserve(selected.size());
    size_t groups = 0;
    const auto* leader = &first;
    for (const Selection& selection : selected)
    {
        const auto& expert = *selection.entry->qnk_operation->d;
        if (expert.up || expert.router_gate || !expert.gate_up || !expert.down
            || expert.intermediate_columns != first.intermediate_columns)
            return true;

        const auto& a = *expert.gate_up->d;
        const auto& b = *expert.down->d;
        if (!a.grouped || !b.grouped || a.input_columns != gate0.input_columns || a.output_columns != gate0.output_columns
            || b.input_columns != down0.input_columns || b.output_columns != down0.output_columns)
            return true;

        if (!groups || work.phases[groups - 1].rows == group_size
            || a.dtype != leader->gate_up->d->dtype || b.dtype != leader->down->d->dtype
            || expert.interleave_gate_up_rows != leader->interleave_gate_up_rows
            || expert.activation != leader->activation || expert.activation_limit != leader->activation_limit)
        {
            leader = &expert;
            if (groups == work.phases.size())
                work.phases.emplace_back();
            work.phases[groups++].rows = 0;
        }
        ++work.phases[groups - 1].rows;
    }

    const auto pipeline = [&](DType dtype, std::shared_ptr<ncnn::Pipeline>& dst) {
        ncnn::vk_specialization_type spec[1];
        spec[0].u32 = qnk_shader_type(dtype);
        return create_pipeline(context, qnk_expert_grouped_shader,
                               static_cast<int>(sizeof(qnk_expert_grouped_shader) - 1),
                               first.option, 0, 0x100u + spec[0].u32, 128, dst, spec);
    };
    // Each group needs distinct storage until the command completes. The
    // single-row workspace can reuse it after the following router waits.
    work.phases.resize(groups);
    work.views.resize(groups);
    auto* alloc = context->blob_allocator();
    const auto& grids = context->iq_grids();
    ncnn::VkMat bindings[group_size + 3];
    bindings[group_size + 2] = grids.empty() ? input : grids;
    ncnn::vk_constant_type constants[5];
    static const unsigned char readonly[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1};
    size_t begin = 0;
    for (size_t group = 0; group < groups; ++group)
    {
        const auto& op0 = *selected[begin].entry->qnk_operation;
        const auto& gate = *op0.d->gate_up->d;
        const auto& down = *op0.d->down->d;
        std::shared_ptr<ncnn::Pipeline> gate_pipe, down_pipe;
        if (!pipeline(gate.dtype, gate_pipe))
            return begin == 0;
        if (down.dtype == gate.dtype)
            down_pipe = gate_pipe;
        else if (!pipeline(down.dtype, down_pipe))
            return begin == 0;

        auto& scratch = work.phases[group];
        auto& output = work.views[group];
        const uint32_t count = scratch.rows;
        for (uint32_t i = count; i < group_size; ++i)
            bindings[1 + i].release();
        const auto project = [&](bool is_down, const ncnn::VkMat& src, const ncnn::VkMat& dst) {
            const auto& op = is_down ? down : gate;
            bindings[0] = src;
            for (uint32_t i = 0; i < count; ++i)
            {
                const auto& expert = *selected[begin + i].entry->qnk_operation->d;
                bindings[1 + i] = (is_down ? expert.down : expert.gate_up)->d->storage;
            }
            bindings[group_size + 1] = dst;
            constants[0].u32 = is_down ? op.input_columns : 0;
            constants[1].u32 = op.output_columns;
            constants[2].u32 = op.block_count;
            constants[3].u32 = op.block_size;
            constants[4].u32 = static_cast<uint32_t>(op.bias.offset - op.storage.offset);
            record_dispatch(cmd, is_down ? down_pipe : gate_pipe, bindings, readonly, constants,
                            (op.output_columns + 3u) / 4u, 1, count);
        };

        // Keep the largest compatible group within this decode step. The
        // dispatch depth and SwiGLU row count expose only the active rows.
        const int rows = static_cast<int>(count);
        if (output.h < rows || output.w != static_cast<int>(down.output_columns)
            || scratch.intermediate_gpu.w != static_cast<int>(first.intermediate_columns))
        {
            output.create(static_cast<int>(down.output_columns), rows, sizeof(float), alloc);
            scratch.intermediate_gpu.create(static_cast<int>(first.intermediate_columns), rows, sizeof(float), alloc);
            // SwiGLU consumes the packed gate rows before down writes the output.
            if (gate.output_columns <= down.output_columns)
                scratch.gate_gpu = output;
            else
                scratch.gate_gpu.create(static_cast<int>(gate.output_columns), rows, sizeof(float), alloc);
            if (scratch.gate_gpu.empty() || scratch.intermediate_gpu.empty() || output.empty())
                return false;
        }

        // Adjacent experts occupy consecutive rows of the same packed gate/up layout.
        project(false, input, scratch.gate_gpu);
        op0.record_swiglu(scratch, cmd);
        project(true, scratch.intermediate_gpu, output);
        dispatches += 3;

        for (uint32_t i = 0; i < count; ++i)
        {
            auto& result = work.results[begin + i];
            result.value = row_view(output, i, 1);
            if (result.value.empty())
                return false;
        }
        begin += count;
    }
    return true;
}

// Validate both passes before recording. Leave dispatches at zero when the
// caller needs to use the phased path.
bool VulkanExpertBackend::record_indexed(WorkItem& work, Span<const Selection> selected, const ncnn::VkMat& input,
                                         const uint32_t* row_ids, const ncnn::VkMat& output, VkTransferSlot& slot, uint64_t& dispatches)
{
    const auto& op0 = *selected.front().entry->qnk_operation;
    const auto& first = *op0.d;
    const auto& context = first.vulkan_context;
    const auto& info = context->device()->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    const uint32_t width = first.intermediate_columns;
    const bool iq = qnk_uses_iq_grid(first.gate_up->d->dtype);
    if (!supports_workgroup(info, 128, iq ? 8192 : 12288)
        || input.buffer_capacity() > limits.maxStorageBufferRange || output.buffer_capacity() > limits.maxStorageBufferRange)
        return true;

    // IQ iterates over its tiles in the shader. Other projections use one
    // workgroup per tile on the Y axis.
    const uint32_t max_tiles = iq ? UINT32_MAX : info.max_workgroup_count_y();
    // The indexed path uses three BF16 planes per panel and one FP32 result.
    // Its reduction order differs from the subgroup path.
    const bool allow_cm = NCNN_MOE_VULKAN_INDEXED_CM && !iq
                          && has_flag(context->optimization_flags(), OptimizationVulkanBfloat16CoopMatrix)
                          && supports_cm16(info, VK_COMPONENT_TYPE_BFLOAT16_KHR, (3 * 96 + 64) * 16 * sizeof(float));
    // A subgroup consumes the matching gate and up rows from the two halves.
    // All gate groups must agree on the intermediate layout.
    const uint32_t ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const int subgroup = supports_subgroup_32(info, 128) ? 32 : 0;
    const bool wide = !iq && subgroup && info.vendor_id() == 0x10de;
    const bool reduce = !iq && subgroup && first.option.use_subgroup_ops && (info.support_subgroup_ops() & ops) == ops;
    const bool tile16 = wide && reduce && supports_subgroup_32(info, 256) && info.max_shared_memory_size() >= 24576;
    bool paired = reduce && !first.interleave_gate_up_rows;
    bool mixed = false;
    size_t down_begin = 0;
    auto& groups = work.tile_groups;
    const size_t slice_count = 2 * selected.size();
    if (work.tile_slices.size() < slice_count)
    {
        groups.reserve(slice_count);
        work.tile_slices.resize(slice_count);
    }
    TileSlice* slice = work.tile_slices.data();
    size_t tile_count = 0;

    // Size each tile from that expert's routes. The set of neighboring
    // experts in this submission depends on the cache hit order.
    for (int pass = 0; pass < 2; ++pass)
    {
        const size_t begin = groups.size();
        if (pass)
            down_begin = begin;
        uint32_t row = 0;
        for (const Selection& selection : selected)
        {
            const auto& expert = *selection.entry->qnk_operation->d;
            if (!pass)
            {
                // The gate pass expects fused SiLU weights and an FP32 intermediate.
                mixed |= expert.interleave_gate_up_rows != first.interleave_gate_up_rows;
                if (expert.up || expert.activation != ExpertActivation::Silu || expert.intermediate_columns != width
                    || expert.swiglu_pipe[1] || (mixed && !iq))
                    return true;
            }

            const auto& op = *(pass ? expert.down : expert.gate_up)->d;
            const auto& storage = op.storage;
            const size_t offset = storage.buffer_offset();
            const size_t bytes = storage.buffer_capacity();
            if (!op.indexed || qnk_uses_iq_grid(op.dtype) != iq || storage.allocator != selection.entry->weight_allocator.get())
                return true;

            const uint32_t count = static_cast<uint32_t>(work.requests[selection.request_index].rows());
            const bool q45 = op.dtype == DType::Q4K || op.dtype == DType::Q5K;
            const bool q456 = q45 || op.dtype == DType::Q6K;
            uint32_t rows;
            if (allow_cm && count >= 32 && op.output_columns % 64 == 0 && qnk_prefill_type(op.dtype) >= 0)
                rows = 32;
            // Match the bank's reduction for singleton Q4_K and Q5_K experts.
            else if (tile16 && q456 && (count > 1 || q45) && op.pair_cols && op.output_columns % 16 == 0)
                rows = count > 8 ? 16 : count > 4 ? 8
                                                  : 4;
            else if (!iq && count == 1)
                rows = q45 ? 8 : 1;
            else
            {
                // An eight-row tail is useful only when its second half has work.
                const bool tail = wide && q456 && (count - 1u) % 8u >= 4u;
                rows = tail || count >= op.tile_min_rows ? 8 : 4;
            }
            if (!pass && (rows == 32 || !op.pair_cols || op.columns_offset || op.output_columns % 8u))
                paired = false;
            const uint32_t layout = pass ? 0u : (expert.interleave_gate_up_rows ? 2u : 1u);
            const uint32_t tiles = (count + rows - 1u) / rows;
            // Reuse a descriptor only if it can span both allocations.
            // Distant experts in one slab can use separate windows.
            const size_t end = offset + bytes;
            auto it = std::find_if(groups.begin() + begin, groups.end(), [&](const TileGroup& g) {
                return g.window.buffer == storage.buffer() && g.op->dtype == op.dtype && g.layout == layout && g.rows == rows
                       && g.tiles + tiles <= max_tiles
                       && std::max(end, g.end) - std::min(offset, g.window.offset) <= limits.maxStorageBufferRange;
            });
            if (it == groups.end())
            {
                groups.emplace_back();
                it = groups.end() - 1;
                it->window.buffer = storage.buffer();
                it->window.memory = storage.data->memory;
                it->window.offset = offset;
                it->op = &op;
                it->layout = layout;
                it->rows = rows;
            }
            else
                it->window.offset = std::min(it->window.offset, offset);
            it->end = std::max(it->end, end);
            *slice++ = {static_cast<size_t>(it - groups.begin()), offset, op.bias.buffer_offset(), row, row + count};
            it->tiles += tiles;
            tile_count += tiles;
            row += count;
        }
    }

    const size_t row_tiles = row_ids ? (static_cast<size_t>(output.h) + 3) / 4 : 0;
    const bool separate = !iq && !paired;
    const uint32_t gate_columns = separate ? 2 * width : width;
    // Keep the same projection for a single expert or fragmented weights.
    // Mixed IQ layouts need a gather and must save at least one dispatch.
    if ((mixed && groups.size() == slice_count)
        || (separate && static_cast<uint32_t>(output.h) > info.max_workgroup_count_y())
        || static_cast<uint64_t>(output.h) * gate_columns * sizeof(float) > limits.maxStorageBufferRange
        || tile_count + row_tiles > limits.maxStorageBufferRange / 16u)
        return true;
    uint32_t base = 0;
    for (TileGroup& g : groups)
    {
        g.cursor = base;
        base += g.tiles;
        g.window.capacity = g.end - g.window.offset;
        if (g.window.capacity > limits.maxStorageBufferRange || g.window.capacity % 16)
            return true;
        if (!iq)
        {
            if (g.rows == 32)
            {
                ncnn::Option opt = first.option;
                opt.use_bf16_storage = true;
                opt.use_cooperative_matrix = true;
                opt.use_subgroup_ops = true;
                ncnn::vk_specialization_type spec[2] = {};
                spec[0].u32 = qnk_prefill_type(g.op->dtype);
                const uint64_t key = (UINT64_C(1) << NCNN_MOE_QNK_INDEXED_CM_BIT) | spec[0].u32;
                if (!create_pipeline_prefixed(context, qnk_gemm.data(), static_cast<int>(qnk_gemm.size() - 1),
                                              "#define NCNN_QNK_CM\n#define NCNN_QNK_INDEXED\n",
                                              opt, key, 128, g.pipeline, spec, 32))
                    return true;
            }
            else
            {
                const uint32_t level = paired && g.layout ? 3u : g.op->pair_cols;
                if (!create_qnk_projection(context, g.op->option, g.op->dtype, level, g.rows, g.op->columns_offset != 0,
                                           g.layout && row_ids ? QnkMapped : QnkTiles, g.pipeline))
                    return true;
            }
            continue;
        }
        ncnn::vk_specialization_type spec[3];
        spec[0].u32 = qnk_shader_type(g.op->dtype);
        spec[1].u32 = g.rows;
        spec[2].u32 = g.layout;
        const uint64_t key = (spec[0].u32 << 8u) | (g.rows << 2u) | g.layout;
        if (!create_pipeline(context, qnk_expert_iq_shader, sizeof(qnk_expert_iq_shader) - 1,
                             first.option, 0, key, 128, g.pipeline, spec, subgroup))
            return true;
    }

    if (!prepare_staging_batch(slot.expert_slots, 1, static_cast<uint32_t>((tile_count + row_tiles) * 4), slot.staging_allocator))
        return true;
    QnkExpert_vulkan::PhaseScratch ps;
    ps.rows = output.h;
    auto* allocator = context->blob_allocator();
    ps.intermediate_gpu.create(static_cast<int>(width), output.h, sizeof(float), allocator);
    if (separate)
    {
        if (gate_columns <= static_cast<uint32_t>(output.w))
            ps.gate_gpu = output;
        else
            ps.gate_gpu.create(static_cast<int>(gate_columns), output.h, sizeof(float), allocator);
    }
    if (ps.intermediate_gpu.empty() || (separate && ps.gate_gpu.empty()))
        return true;

    // A flat table lets each group address its tiles in one dispatch.
    uint32_t* tiles = static_cast<uint32_t*>(slot.expert_slots.mapped_ptr());
    for (const TileSlice& s : Span<const TileSlice>(work.tile_slices.data(), slice_count))
    {
        TileGroup& g = groups[s.group];
        const uint32_t weight = static_cast<uint32_t>(s.weight - g.window.offset);
        const uint32_t bias = static_cast<uint32_t>((s.bias - g.window.offset) / 4u);
        for (uint32_t row = s.first; row < s.end; row += g.rows)
        {
            uint32_t* tile = tiles + 4u * g.cursor++;
            tile[0] = row;
            tile[1] = s.end;
            tile[2] = weight;
            tile[3] = bias;
        }
    }

    // Only gate/up reads the source rows. Down consumes the intermediate in tile order.
    if (row_ids)
        std::memcpy(tiles + 4 * tile_count, row_ids, output.h * sizeof(uint32_t));

    // The selected experts pin the weight windows through submit or reset.
    auto& cmd = *slot.command;
    ncnn::VkMat table;
    if (!record_routes(slot.expert_slots, table, cmd, first.option, *context))
        return true;
    work.device.storage.push_back(table);
    work.device.storage.push_back(ps.intermediate_gpu);
    if (separate && ps.gate_gpu.data != output.data)
        work.device.storage.push_back(ps.gate_gpu);

    const auto& gate = separate ? ps.gate_gpu : ps.intermediate_gpu;
    for (size_t i = 0; i < groups.size(); ++i)
    {
        if (i == down_begin && separate)
            op0.record_swiglu(ps, cmd);
        TileGroup& g = groups[i];
        const auto& src = g.layout ? input : ps.intermediate_gpu;
        const auto& dst = g.layout ? gate : output;
        ncnn::VkMat weights(static_cast<int>(g.window.capacity / 4u), &g.window, sizeof(uint32_t),
                            selected.front().entry->weight_allocator.get());
        rearm_read(weights);
        const uint32_t row_map = g.layout && row_ids ? static_cast<uint32_t>(tile_count) : 0u;
        if (!iq)
        {
            ncnn::vk_constant_type constants[14] = {};
            constants[0].u32 = src.w;
            constants[1].u32 = g.op->output_columns;
            constants[2].u32 = g.op->block_count;
            constants[3].u32 = g.cursor - g.tiles;
            constants[4].u32 = g.op->block_size;
            constants[9].u32 = row_map;
            // Gate rows stay tightly packed even when the output is wider.
            constants[11].u32 = g.layout ? gate_columns : output.w;
            constants[13].u32 = 1;
            if (g.rows == 32)
                record_dispatch(cmd, g.pipeline, {weights, src, dst, table}, {1, 1, 0, 1}, constants, constants[11].u32 / 64, g.tiles);
            else
            {
                const uint32_t cols = g.pipeline->local_size_x() / (g.op->pair_cols ? 16 : 32);
                record_dispatch(cmd, g.pipeline, {src, weights, table, dst, weights},
                                {1, 1, 1, 0, 1}, constants, (g.op->output_columns + cols - 1) / cols, g.tiles);
            }
            continue;
        }
        ncnn::vk_constant_type constants[6];
        constants[0].u32 = g.op->block_count;
        constants[1].u32 = g.op->block_size;
        constants[2].u32 = dst.w;
        constants[3].u32 = g.cursor - g.tiles;
        constants[4].u32 = g.tiles;
        constants[5].u32 = row_map;
        const uint32_t columns = dst.w / (g.layout ? 4u : 8u);
        record_dispatch(cmd, g.pipeline, {src, weights, table, dst, context->iq_grids()},
                        {1, 1, 1, 0, 1}, constants, columns, std::min(g.tiles, info.max_workgroup_count_y()));
    }
    dispatches = groups.size() + separate + !row_ids;
    return true;
}

bool VulkanExpertBackend::forward_device_batch(WorkItem& work, Span<const Selection> selected)
{
    const auto& requests = work.requests;
    auto& workspace = work.device.storage;
    auto& outputs = work.device.results;
    if (selected.empty())
        return true;

    // MXFP4 batches are dispatched by forward_batch().
    const auto valid_entry = [](const Entry* entry) {
        return entry && (entry->qnk_operation || entry->bfloat16_operation || entry->float8_operation);
    };
    if (!valid_entry(selected.front().entry.get()) || selected.front().request_index >= requests.size())
        return false;

    const auto& first = *selected.front().entry;
    const auto& context = first.qnk_operation        ? first.qnk_operation->d->vulkan_context
                          : first.bfloat16_operation ? first.bfloat16_operation->d->vulkan_context
                                                     : first.float8_operation->d->vulkan_context;
    const auto& option = first.qnk_operation        ? first.qnk_operation->d->option
                         : first.bfloat16_operation ? first.bfloat16_operation->d->option
                                                    : first.float8_operation->d->option;
    if (!context || activation_variant(option) != 0)
        return false;

    const uint32_t input_columns = first.qnk_operation        ? first.qnk_operation->d->gate_up->input_columns()
                                   : first.bfloat16_operation ? first.bfloat16_operation->d->input_columns
                                                              : first.float8_operation->d->input_columns;
    const uint32_t output_columns = first.qnk_operation        ? first.qnk_operation->d->output_columns
                                    : first.bfloat16_operation ? first.bfloat16_operation->d->output_columns
                                                               : first.float8_operation->d->output_columns;

    const auto& first_request = requests[selected.front().request_index];
    const auto& region = first_request.region;
    const auto& retained_input = first_request.device_input;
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
    size_t plain_qnk = 0;

    for (const Selection& selection : selected)
    {
        if (selection.request_index >= requests.size() || !valid_entry(selection.entry.get()))
            return false;

        const auto& request = requests[selection.request_index];
        const auto* qnk = selection.entry->qnk_operation.get();
        const auto* bf16 = selection.entry->bfloat16_operation.get();
        const auto* fp8 = selection.entry->float8_operation.get();
        const auto& expert_ctx = qnk    ? qnk->d->vulkan_context
                                 : bf16 ? bf16->d->vulkan_context
                                        : fp8->d->vulkan_context;
        const uint32_t expert_in = qnk    ? qnk->d->gate_up->input_columns()
                                   : bf16 ? bf16->d->input_columns
                                          : fp8->d->input_columns;
        const uint32_t expert_out = qnk    ? qnk->d->output_columns
                                    : bf16 ? bf16->d->output_columns
                                           : fp8->d->output_columns;

        if (!request.output || (!region && !request.device_output) || !request.rows()
            || request.columns() != input_columns || expert_ctx != context
            || expert_in != input_columns || expert_out != output_columns
            || request.rows() > context->device()->info.max_workgroup_count_y()
            || request.rows() > static_cast<size_t>(std::numeric_limits<int>::max()) - total_rows)
            return false;

        total_rows += request.rows();
        if (qnk)
        {
            plain_qnk += !qnk->d->router_gate;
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

    const bool shared_single_row = available_rows == 1 && total_rows == selected.size();
    const bool plain = plain_qnk == selected.size();
    const bool indexed = plain && !shared_single_row && !region
                         && has_flag(optimization_flags, OptimizationVulkanIndexedExperts)
                         && first.qnk_operation->d->gate_up->d->indexed && first.qnk_operation->d->down->d->indexed;
    const bool phased_qnk = plain && (selected.size() > 1 || indexed);
    VkTransferLease transfer_lease = context->acquire_transfer_slot();
    VkTransferSlot& slot = transfer_lease.slot();
    if (!work.prepare_rows(selected, available_rows, shared_single_row ? 0 : total_rows, slot))
        return false;

    Mutex& command_mutex = context->command_mutex();
    command_mutex.lock();
    const bool wave_ok = [&]() -> bool {
        if (slot.command_used && slot.command->reset() != 0)
            return false;
        slot.command_used = true;
        ncnn::VkCompute& cmd = *slot.command;

        ncnn::VkMat region_input;
        ncnn::VkMat rows_gpu;
        ncnn::VkMat input_gpu;
        outputs.resize(selected.size());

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
                input_gpu = aligned_row_view(*source, 0, 1, cmd, option, context, workspace, selected.size());
                if (input_gpu.empty())
                    return false;
            }

            const auto gather = [&]() {
                if (!input_gather_pipeline
                    && !create_pipeline(context, expert_gather_shader, static_cast<int>(sizeof(expert_gather_shader) - 1),
                                        option, 0, 0, 128, input_gather_pipeline))
                    return false;
                if (!record_routes(slot.upload, rows_gpu, cmd, option, *context))
                    return false;
                input_gpu.create(static_cast<int>(input_columns), static_cast<int>(total_rows),
                                 sizeof(float), context->blob_allocator());
                if (input_gpu.empty())
                    return false;

                ncnn::vk_constant_type constants[3];
                constants[0].u32 = input_columns;
                constants[1].u32 = static_cast<uint32_t>(total_rows);
                constants[2].u32 = static_cast<uint32_t>(source->elempack);
                record_pipeline(cmd, input_gather_pipeline.get(), {*source, rows_gpu, input_gpu},
                                {1, 1, 0}, constants, static_cast<int>(input_columns),
                                static_cast<int>(std::min(total_rows, size_t(65535))), static_cast<int>((total_rows + 65534) / 65535));
                ++dispatches;
                return true;
            };

            // Contiguous prefill outputs let MoeCombine process the wave in one dispatch.
            ncnn::VkMat wave_output_storage;
            size_t interleaved = 0;
            if (phased_qnk && !shared_single_row && !region)
            {
                wave_output_storage.create(static_cast<int>(output_columns), static_cast<int>(total_rows),
                                           sizeof(float), context->blob_allocator());
                if (wave_output_storage.empty())
                    return false;

                size_t first_row = 0;
                for (size_t i = 0; i < selected.size(); ++i)
                {
                    const auto& request = requests[selected[i].request_index];
                    auto& result = outputs[i];
                    result.index = request.region_index;
                    result.routes = request.device_routes;
                    result.value = row_view(wave_output_storage, first_row, request.rows());
                    interleaved += selected[i].entry->qnk_operation->d->interleave_gate_up_rows;
                    first_row += request.rows();
                }
            }

            uint64_t grouped = 0;
            // A one-expert decode wave uses the same reduction as a cache hit.
            if (shared_single_row && plain)
            {
                if (!record_grouped(work.device, selected, input_gpu, cmd, grouped))
                    return false;
                if (grouped && region)
                {
                    for (size_t i = 0; i < selected.size(); ++i)
                    {
                        const auto& request = requests[selected[i].request_index];
                        outputs[i].index = request.region_index;
                        outputs[i].routes = request.device_routes;
                    }
                }
            }
            if (indexed)
            {
                // Mixed IQ layouts share a single gathered input across their gate passes.
                const bool uniform = interleaved == 0 || interleaved == selected.size();
                const bool direct = uniform && source->elempack == 1 && (source->buffer_offset() & 15u) == 0;
                if (!direct && !gather())
                    return false;
                const auto* rows = direct ? static_cast<const uint32_t*>(slot.upload.mapped_ptr()) : nullptr;
                if (!record_indexed(work, selected, direct ? *source : input_gpu, rows, wave_output_storage, slot, grouped))
                    return false;
            }
            if (!grouped && input_gpu.empty() && !gather())
                return false;

            size_t offset = 0;
            if (grouped)
                dispatches = grouped;
            else if (phased_qnk)
            {
                static const size_t phased_chunk_size = 64;
                auto& chunk_inputs = work.device.views;
                auto& chunk_scratches = work.device.phases;

                for (size_t chunk_start = 0; chunk_start < selected.size(); chunk_start += phased_chunk_size)
                {
                    const size_t chunk_end = std::min(selected.size(), chunk_start + phased_chunk_size);
                    const size_t chunk_count = chunk_end - chunk_start;
                    chunk_inputs.resize(chunk_count);
                    chunk_scratches.resize(chunk_count);

                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        const auto& request = requests[selection.request_index];
                        auto& input_view = chunk_inputs[local];
                        input_view = aligned_row_view(input_gpu, shared_single_row ? 0 : offset, request.rows(),
                                                      cmd, option, context, workspace, selected.size());
                        auto& result = outputs[chunk_start + local];
                        if (wave_output_storage.empty())
                        {
                            result.index = request.region_index;
                            result.routes = request.device_routes;
                            result.value.create(static_cast<int>(output_columns), static_cast<int>(request.rows()),
                                                sizeof(float), context->blob_allocator());
                        }
                        if (input_view.empty() || result.value.empty())
                            return false;
                        offset += request.rows();
                    }

                    // Record each phase across all experts to avoid barriers between projections.
                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        if (!selection.entry->qnk_operation->record_gate_up(chunk_inputs[local], chunk_scratches[local],
                                                                            cmd, workspace))
                            return false;
                    }
                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        selection.entry->qnk_operation->record_swiglu(chunk_scratches[local], cmd);
                    }
                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        if (!selection.entry->qnk_operation->record_down(chunk_inputs[local], chunk_scratches[local],
                                                                         outputs[chunk_start + local].value, cmd, workspace))
                            return false;
                    }
                }
            }
            else
            {
                for (size_t i = 0; i < selected.size(); ++i)
                {
                    const auto& selection = selected[i];
                    const auto& request = requests[selection.request_index];
                    auto& result = outputs[i];
                    result.index = request.region_index;
                    result.routes = request.device_routes;
                    ncnn::VkMat input_view = aligned_row_view(input_gpu, shared_single_row ? 0 : offset,
                                                              request.rows(), cmd, option, context, workspace, selected.size());
                    if (input_view.empty())
                        return false;

                    auto& output_gpu = result.value;
                    if (selection.entry->float8_operation)
                    {
                        // The FP8 chain allocates its own result.
                        if (!selection.entry->float8_operation->record(input_view, output_gpu, cmd, workspace))
                            return false;
                        offset += request.rows();
                        continue;
                    }
                    output_gpu.create(static_cast<int>(output_columns), static_cast<int>(request.rows()),
                                      sizeof(float), context->blob_allocator());
                    if (output_gpu.empty())
                        return false;
                    if (selection.entry->qnk_operation)
                    {
                        if (!selection.entry->qnk_operation->record(input_view, output_gpu, cmd, workspace))
                            return false;
                    }
                    else if (!selection.entry->bfloat16_operation->record(input_view, output_gpu, cmd, workspace))
                    {
                        return false;
                    }

                    offset += request.rows();
                }
            }

            if (region)
            {
                if (!region->submit(outputs, cmd, option, downloaded)) return false;
            }
            else
            {
                if (submit_wait(cmd, context->device()) != 0) return false;
                for (size_t i = 0; i < selected.size(); ++i)
                {
                    const auto& request = requests[selected[i].request_index];
                    if (!request.device_output->assign_completed(outputs[i].value, context))
                        return false;
                }
            }

            auto& state = context->runtime_state();
            state.dispatches += dispatches;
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
        }
        return inner_ok;
    }();
    work.device.views.clear();
    work.device.phases.clear();
    work.tile_groups.clear();
    outputs.clear();
    workspace.clear();
    command_mutex.unlock();
    return wave_ok;
}

} // namespace moe
} // namespace ncnn
