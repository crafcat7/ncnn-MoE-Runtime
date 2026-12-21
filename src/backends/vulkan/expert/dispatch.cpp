#include "backends/vulkan/expert/backend.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/linear/internal.h"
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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace ncnn {
namespace moe {

static const uint32_t grouped_expert_slots = 8;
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

bool VulkanExpertBackend::forward_batch(WorkItem& work, Span<const Selection> selected)
{
    const auto& requests = work.requests;
    auto& constants = work.constants;
    auto& bindings = work.bindings;
    auto& workspace = work.storage;
    auto& outputs = work.results;
    if (selected.empty())
        return true;

    const Mxfp4Expert_vulkan::Implementation& first_expert = *selected.front().entry->operation->d;
    const Mxfp4Linear_vulkan::Implementation& first_gate = *first_expert.gate_up->d;
    const Mxfp4Linear_vulkan::Implementation& first_down = *first_expert.down->d;

    const uint32_t input_columns = first_gate.input_columns;
    const uint32_t output_columns = first_down.output_columns;
    const auto& region = requests[selected.front().request_index].region;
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
        download_output = download_output || (!region && !request.device_output);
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
                            || (retained_value && retained_input->context() == first_gate.vulkan_context
                                && retained_value->dims == 2
                                && retained_value->w == static_cast<int>(input_columns)
                                && (input_pack == 1 || input_pack == 4)
                                && retained_value->elemsize == sizeof(float) * input_pack
                                && retained_input->columns() == input_columns
                                && retained_input->rows() == input_rows_available);
    auto& input_rows = work.input_rows;
    input_rows.clear();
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
                                   && input_rows_available == 1 && input_rows.size() == selected.size();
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
    if (use_device_input && !shared_single_row
        && !fill_staging_values(input_rows.data(), input_rows.size(), sizeof(uint32_t),
                                slot.upload, slot.staging_allocator))
        return false;

    if (!use_device_input
        && !prepare_staging_batch(slot.upload, total_rows, input_columns,
                                  slot.staging_allocator, sizeof(float)))
        return false;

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

    if (use_route_agg)
    {
        // Input row ids have already been staged. Reuse their storage for
        // the prefix sum and scatter each route directly into its upload.
        auto& offsets = input_rows;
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
    Mutex& command_mutex = first_gate.vulkan_context->command_mutex();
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
                                                 first_gate.vulkan_context, workspace, selected.size());
                    if (input_gpu.empty())
                        return false;
                }
                else
                {
                    if (!record_mapped_upload(slot.upload, input_rows_gpu, cmd, first_gate.option))
                        return false;
                    input_gpu.create(static_cast<int>(input_columns), static_cast<int>(total_rows),
                                     sizeof(float), first_gate.vulkan_context->blob_allocator());
                    if (input_gpu.empty())
                        return false;

                    constants.resize(3);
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

                bindings.resize(indexed_max_experts + 3);
                static const std::vector<unsigned char> readonly = [] {
                    std::vector<unsigned char> mask(indexed_max_experts + 3, 1);
                    mask.back() = 0;
                    return mask;
                }();

                constants.resize(20);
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
                    for (uint32_t s = 0; s < chunk_count; ++s)
                        bindings[s + 1] = selected[chunk_begin + s].entry->operation->d->gate_up->d->storage;
                    for (uint32_t s = chunk_count; s < indexed_max_experts; ++s)
                        bindings[s + 1].release();
                    bindings[indexed_max_experts + 1] = chunk_tile_mode != 0 ? expert_row_offsets_gpu : expert_ids_gpu;
                    bindings.back() = intermediate_gpu;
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
                    bindings.back() = output_gpu;
                    constants[14].u32 = 1;

                    record_dispatch(cmd, indexed_pipeline, bindings, readonly, constants, output_columns, rows, depth);
                }
            }
            else
            {
                workspace.reserve(selected.size());
                bindings.resize(5);
                constants.resize(7);
                row_offset = 0;

                for (size_t s = 0; s < selected.size(); ++s)
                {
                    const Selection& selection = selected[s];
                    const ExpertRequest& request = requests[selection.request_index];
                    const auto& expert = *selection.entry->operation->d;
                    const uint32_t intermediate_columns = expert.down->d->input_columns;

                    ncnn::VkMat input_view = aligned_row_view(input_gpu, shared_single_row ? 0 : row_offset,
                                                              request.rows(), cmd, first_gate.option,
                                                              first_gate.vulkan_context, workspace, selected.size());
                    ncnn::VkMat output_view = row_view(output_gpu, row_offset, request.rows());
                    if (input_view.empty() || output_view.empty())
                        return false;

                    if (align_output_rows)
                    {
                        outputs[s].value.create(output_view.w, output_view.h, sizeof(float),
                                                first_gate.vulkan_context->blob_allocator());
                        output_view = outputs[s].value;
                        if (output_view.empty())
                            return false;
                    }

                    workspace.emplace_back();
                    ncnn::VkMat& intermediate = workspace.back();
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
                    if (region || request.device_output)
                    {
                        ncnn::VkMat src = row_view(output_gpu, row_offset, request.rows());
                        cmd.record_clone(src, outputs[s].value, first_gate.option);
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
                return region->submit(outputs, cmd, first_gate.option, region_downloaded);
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

                constants.resize(2);
                constants[0].u32 = output_columns;
                constants[1].u32 = aggregated_token_count;
                record_pipeline(cmd, route_aggregation_pipeline.get(), {output_gpu, route_offsets_gpu, route_rows_gpu, route_weights_gpu, aggregated_gpu},
                                {1, 1, 1, 1, 0}, constants, static_cast<int>(output_columns * 128), static_cast<int>(aggregated_token_count));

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

                if (submit_wait(cmd, first_gate.vulkan_context->device()) != 0)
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
                        if (!request.device_output->assign_completed(value, first_gate.vulkan_context))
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
    bindings.clear();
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

    const uint64_t proj_dispatches = use_indexed ? static_cast<uint64_t>(indexed_chunk_count) * 2
                                                 : static_cast<uint64_t>(selected.size()) * 2;
    state.dispatches += proj_dispatches + static_cast<uint64_t>(use_route_agg)
                        + static_cast<uint64_t>(use_device_input && !shared_single_row);
    ++state.compute_submissions;
    if (!use_device_input || region_uploaded)
        ++state.batch_uploads;
    if (download_output || use_route_agg || region_downloaded)
        ++state.batch_downloads;
    return true;
}

// --- Grouped routed-Expert wave ---------------------------------------------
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
    ncnn::vk_specialization_type specialization[1];
    specialization[0].u32 = weight_type;
    return create_pipeline(context, qnk_expert_grouped_shader,
                           static_cast<int>(sizeof(qnk_expert_grouped_shader) - 1),
                           option, 0, 0x100u + weight_type, 128, destination, specialization);
}

// Each expert reads the same decode row. Leave dispatches at zero if the
// projections need the phased path. Once recording starts, propagate errors.
bool VulkanExpertBackend::record_grouped(WorkItem& work, Span<const Selection> selected,
                                         const ncnn::VkMat& input, VkTransferSlot& slot, uint64_t& dispatches)
{
    const auto& first = *selected.front().entry->qnk_operation->d;
    const auto& context = first.vulkan_context;
    const auto& info = context->device()->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    const uint64_t alignment = std::max<uint64_t>(4, info.buffer_offset_alignment());
    if (limits.maxPerStageDescriptorStorageBuffers < grouped_expert_slots + 4
        || limits.maxDescriptorSetStorageBuffers < grouped_expert_slots + 4
        || input.dims != 2 || input.h != 1 || first.intermediate_columns == 0)
        return true;

    const auto match = [&](const QnkLinear_vulkan& linear,
                           GroupedExpertPass& plan) -> bool {
        const QnkLinear_vulkan::Implementation& op = *linear.d;
        const uint32_t weight_type = grouped_shader_type(op.dtype);
        const uint32_t block_elements = qnk_block_size(op.dtype);
        const uint32_t block_bytes = static_cast<uint32_t>(qnk_block_bytes(op.dtype));
        if (weight_type == grouped_shader_unsupported || block_elements == 0 || block_bytes == 0
            || op.input_group_count != 1 || op.columns_offset != 0
            || op.group_size != 0 || op.block_count == 0
            || op.block_size != block_bytes
            || op.input_columns % block_elements != 0
            || op.input_columns / block_elements != op.block_count
            || op.input_columns % 4 != 0 || op.output_columns == 0
            || op.storage.empty() || op.bias.empty())
            return false;

        const uint64_t storage_offset = op.storage.buffer_offset();
        const uint64_t bias_offset = op.bias.buffer_offset();
        const uint64_t bias_bytes = static_cast<uint64_t>(op.output_columns) * sizeof(float);
        // Each slot binds a single buffer containing native blocks followed by aligned bias.
        const uint64_t raw_bytes = qnk_storage_bytes(op.dtype,
                                                     op.output_columns,
                                                     op.input_columns);
        const uint64_t raw_padding = (alignment - raw_bytes % alignment) % alignment;
        if (raw_bytes == 0 || bias_offset < storage_offset || (bias_offset - storage_offset) % 4 != 0
            || bias_offset - storage_offset > UINT32_MAX
            || bias_offset - storage_offset != raw_bytes + raw_padding
            || bias_offset - storage_offset + bias_bytes > op.storage.buffer_capacity())
            return false;

        if (plan.input_columns)
            return plan.weight_type == weight_type && plan.block_count == op.block_count
                   && plan.block_bytes == block_bytes && plan.bias_offset == bias_offset - storage_offset
                   && plan.input_columns == op.input_columns && plan.output_columns == op.output_columns;

        const uint64_t groups = (static_cast<uint64_t>(op.output_columns) + 3) / 4;
        if (groups > info.max_workgroup_count_x() || groups * 128 > std::numeric_limits<int>::max()
            || op.output_columns * sizeof(float) % alignment != 0)
            return false;
        plan.weight_type = weight_type;
        plan.block_count = op.block_count;
        plan.block_bytes = block_bytes;
        plan.bias_offset = static_cast<uint32_t>(bias_offset - storage_offset);
        plan.input_columns = op.input_columns;
        plan.output_columns = op.output_columns;
        return true;
    };

    GroupedExpertPass gate;
    GroupedExpertPass down;
    for (const Selection& selection : selected)
    {
        const auto& expert = *selection.entry->qnk_operation->d;
        if (expert.up || expert.router_gate || !expert.gate_up || !expert.down
            || expert.intermediate_columns != first.intermediate_columns
            || expert.activation != first.activation || expert.activation_limit != first.activation_limit
            || expert.interleave_gate_up_rows != first.interleave_gate_up_rows
            || !match(*expert.gate_up, gate) || !match(*expert.down, down))
            return true;
    }
    if (gate.output_columns != first.intermediate_columns * 2u || down.input_columns != first.intermediate_columns
        || first.intermediate_columns * sizeof(float) % alignment != 0
        || !create_grouped_expert_pipeline(context, first.option, gate.weight_type, gate.pipeline)
        || !create_grouped_expert_pipeline(context, first.option, down.weight_type, down.pipeline))
        return true;

    // All chunks use the same two windows. Gate/up broadcasts row zero.
    // Down reads the corresponding activated row in the current chunk.
    static const uint32_t rows[] = {
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8};
    auto& cmd = *slot.command;
    ncnn::VkMat table;
    if (!fill_staging_values(rows, 4 * grouped_expert_slots, sizeof(uint32_t), slot.expert_slots, slot.staging_allocator)
        || !record_mapped_upload(slot.expert_slots, table, cmd, first.option))
        return false;
    work.storage.push_back(table);

    const auto& grids = context->iq_grids();
    auto& bindings = work.bindings;
    auto& constants = work.constants;
    static const unsigned char readonly[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1};
    for (size_t begin = 0; begin < selected.size(); begin += grouped_expert_slots)
    {
        const uint32_t count = static_cast<uint32_t>(std::min<size_t>(grouped_expert_slots, selected.size() - begin));
        const auto project = [&](const GroupedExpertPass& plan, const ncnn::VkMat& src, const ncnn::VkMat& dst,
                                 uint32_t base) {
            bindings.resize(grouped_expert_slots + 4);
            bindings[0] = src;
            for (uint32_t i = 0; i < count; ++i)
            {
                const auto& expert = *selected[begin + i].entry->qnk_operation->d;
                bindings[1 + i] = (base ? expert.down : expert.gate_up)->d->storage;
            }
            for (uint32_t i = count; i < grouped_expert_slots; ++i)
                bindings[1 + i].release();
            bindings[grouped_expert_slots + 1] = table;
            bindings[grouped_expert_slots + 2] = dst;
            bindings[grouped_expert_slots + 3] = grids.empty() ? input : grids;
            constants.resize(9);
            constants[0].u32 = plan.input_columns;
            constants[1].u32 = plan.output_columns;
            constants[2].u32 = plan.block_count;
            constants[3].u32 = plan.block_bytes;
            constants[4].u32 = count;
            constants[5].u32 = static_cast<uint32_t>(src.h);
            constants[6].u32 = plan.bias_offset;
            constants[7].u32 = 1;
            constants[8].u32 = base;
            record_dispatch(cmd, plan.pipeline, bindings, readonly, constants, (plan.output_columns + 3u) / 4u, 1, count);
        };

        auto* alloc = context->blob_allocator();
        QnkExpert_vulkan::PhaseScratch scratch;
        scratch.rows = count;
        scratch.gate_gpu.create(static_cast<int>(gate.output_columns), static_cast<int>(count), sizeof(float), alloc);
        scratch.intermediate_gpu.create(static_cast<int>(first.intermediate_columns), static_cast<int>(count), sizeof(float), alloc);
        ncnn::VkMat output;
        output.create(static_cast<int>(down.output_columns), static_cast<int>(count), sizeof(float), alloc);
        if (scratch.gate_gpu.empty() || scratch.intermediate_gpu.empty() || output.empty())
            return false;
        work.storage.push_back(scratch.gate_gpu);
        work.storage.push_back(scratch.intermediate_gpu);
        work.storage.push_back(output);

        // Adjacent experts occupy consecutive rows of the same packed gate/up layout.
        project(gate, input, scratch.gate_gpu, 0);
        selected.front().entry->qnk_operation->record_swiglu(scratch, cmd);
        project(down, scratch.intermediate_gpu, output, grouped_expert_slots);
        dispatches += 3;

        for (uint32_t i = 0; i < count; ++i)
        {
            const auto& request = work.requests[selected[begin + i].request_index];
            auto& result = work.results[begin + i];
            result.index = request.region_index;
            result.routes = request.device_routes;
            result.value = row_view(output, i, 1);
            if (result.value.empty())
                return false;
        }
    }
    return true;
}

// Validate both passes before recording. Leave dispatches at zero to use the
// phased path when a batch has incompatible weights or cannot save a dispatch.
bool VulkanExpertBackend::record_iq(WorkItem& work, Span<const Selection> selected, const ncnn::VkMat& input,
                                    const ncnn::VkMat& output, VkTransferSlot& slot, uint64_t& dispatches)
{
    const auto& first = *selected.front().entry->qnk_operation->d;
    const auto& context = first.vulkan_context;
    const auto& info = context->device()->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    const uint32_t width = first.intermediate_columns;
    if (!first.gate_up->d->iq_type || !first.down->d->iq_type || !supports_workgroup(info, 128, 4096)
        || input.buffer_capacity() > limits.maxStorageBufferRange || output.buffer_capacity() > limits.maxStorageBufferRange
        || static_cast<uint64_t>(input.h) * width * sizeof(float) > limits.maxStorageBufferRange)
        return true;

    const bool small = info.max_shared_memory_size() < 8192;
    auto& groups = work.iq_groups;
    work.iq_slices.resize(2 * selected.size());
    IqSlice* slice = work.iq_slices.data();
    size_t tile_count = 0;

    // Gate groups precede every down group. Each pass can have different
    // weight buffers, native IQ types and preferred row tiles.
    for (int pass = 0; pass < 2; ++pass)
    {
        const size_t begin = groups.size();
        uint32_t row = 0;
        for (const Selection& selection : selected)
        {
            const auto& expert = *selection.entry->qnk_operation->d;
            if (expert.up || expert.activation != ExpertActivation::Silu
                || expert.intermediate_columns != width || expert.swiglu_pipe[1])
                return true;

            const auto& op = *(pass ? expert.down : expert.gate_up)->d;
            const auto& storage = op.storage;
            if (!op.iq_type || storage.allocator != selection.entry->weight_allocator.get())
                return true;

            const uint32_t count = static_cast<uint32_t>(work.requests[selection.request_index].rows());
            const uint32_t rows = small || count < op.tile8_min_rows ? 4u : 8u;
            const uint32_t layout = pass ? 0u : (expert.interleave_gate_up_rows ? 2u : 1u);
            const uint32_t type = op.iq_type;
            auto it = std::find_if(groups.begin() + begin, groups.end(), [&](const IqGroup& g) {
                return g.window.buffer == storage.buffer() && g.type == type && g.layout == layout && g.rows == rows;
            });
            const size_t offset = storage.buffer_offset();
            if (it == groups.end())
            {
                groups.emplace_back();
                it = groups.end() - 1;
                it->window.buffer = storage.buffer();
                it->window.memory = storage.data->memory;
                it->window.offset = offset;
                it->type = type;
                it->layout = layout;
                it->rows = rows;
                it->block_bytes = op.block_size;
            }
            it->window.offset = std::min(it->window.offset, offset);
            it->end = std::max(it->end, offset + storage.buffer_capacity());
            *slice++ = {static_cast<size_t>(it - groups.begin()), offset, op.bias.buffer_offset(), row, row + count};
            const uint32_t tiles = (count + rows - 1u) / rows;
            it->tiles += tiles;
            tile_count += tiles;
            row += count;
        }
    }

    if (groups.size() >= selected.size() * 2 || tile_count > limits.maxStorageBufferRange / 16u)
        return true;
    const int subgroup = supports_subgroup_32(info, 128) ? 32 : 0;
    uint32_t base = 0;
    for (IqGroup& g : groups)
    {
        g.cursor = base;
        base += g.tiles;
        g.window.capacity = g.end - g.window.offset;
        if (g.window.capacity > limits.maxStorageBufferRange || g.window.capacity % 16)
            return true;
        ncnn::vk_specialization_type spec[3];
        spec[0].u32 = g.type;
        spec[1].u32 = g.rows;
        spec[2].u32 = g.layout;
        const uint64_t key = (g.type << 8u) | (g.rows << 2u) | g.layout;
        if (!create_pipeline(context, qnk_expert_iq_shader, sizeof(qnk_expert_iq_shader) - 1,
                             first.option, 0, key, 128, g.pipeline, spec, subgroup))
            return true;
    }

    if (!prepare_staging_batch(slot.expert_slots, 1, static_cast<uint32_t>(tile_count * 4), slot.staging_allocator))
        return true;
    ncnn::VkMat hidden(static_cast<int>(width), input.h, sizeof(float), context->blob_allocator());
    ncnn::VkMat table;
    table.create_like(slot.expert_slots, first.option.blob_vkallocator);
    if (hidden.empty() || table.empty())
        return true;

    // A flat table lets each group address its tiles in one dispatch.
    uint32_t* tiles = static_cast<uint32_t*>(slot.expert_slots.mapped_ptr());
    for (const IqSlice& s : work.iq_slices)
    {
        IqGroup& g = groups[s.group];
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

    // The selected experts pin the weight windows through submit or reset.
    auto& cmd = *slot.command;
    if (!record_mapped_upload(slot.expert_slots, table, cmd, first.option))
        return false;
    work.storage.push_back(hidden);
    work.storage.push_back(table);
    for (IqGroup& g : groups)
    {
        const auto& src = g.layout ? input : hidden;
        const auto& dst = g.layout ? hidden : output;
        ncnn::VkMat weights(static_cast<int>(g.window.capacity / 4u), &g.window, sizeof(uint32_t),
                            selected.front().entry->weight_allocator.get());
        rearm_read(weights);
        ncnn::vk_constant_type constants[5];
        constants[0].u32 = src.w / 256;
        constants[1].u32 = g.block_bytes;
        constants[2].u32 = dst.w;
        constants[3].u32 = g.cursor - g.tiles;
        constants[4].u32 = g.tiles;
        const uint32_t columns = dst.w / (g.layout ? 4u : 8u);
        record_dispatch(cmd, g.pipeline, {src, weights, table, dst, context->iq_grids()},
                        {1, 1, 1, 0, 1}, constants, columns, std::min(g.tiles, info.max_workgroup_count_y()));
    }
    dispatches = 1 + groups.size(); // Include the input gather.
    return true;
}

bool VulkanExpertBackend::forward_device_batch(WorkItem& work, Span<const Selection> selected)
{
    const auto& requests = work.requests;
    auto& constants = work.constants;
    auto& bindings = work.bindings;
    auto& workspace = work.storage;
    auto& outputs = work.results;
    if (selected.empty())
        return true;

    auto valid_entry = [](const Entry* entry) {
        return entry && (entry->qnk_operation || entry->bfloat16_operation || entry->float8_operation || entry->operation);
    };
    if (!valid_entry(selected.front().entry.get()) || selected.front().request_index >= requests.size())
        return false;

    const auto& first = *selected.front().entry;
    const auto& context = first.qnk_operation        ? first.qnk_operation->d->vulkan_context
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

        if (!request.output || (!region && !request.device_output) || request.region != region
            || (!region && request.device_input != retained_input)
            || request.rows() == 0 || request.rows() != request.device_routes.size()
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

    const bool phased_qnk = selected.size() > 1 && plain_qnk == selected.size();
    const bool shared_single_row = available_rows == 1 && total_rows == selected.size();
    VkTransferLease transfer_lease = context->acquire_transfer_slot();
    VkTransferSlot& slot = transfer_lease.slot();
    if (shared_single_row)
    {
        for (const Selection& selection : selected)
        {
            if (requests[selection.request_index].device_routes[0].token_index != 0)
                return false;
        }
    }
    else
    {
        // Write the gather indices directly into the mapped upload buffer.
        if (!prepare_staging_batch(slot.upload, 1, static_cast<uint32_t>(total_rows), slot.staging_allocator))
            return false;
        uint32_t* rows = static_cast<uint32_t*>(slot.upload.mapped_ptr());
        for (const Selection& selection : selected)
        {
            for (const ExpertRoute& route : requests[selection.request_index].device_routes)
            {
                if (route.token_index >= available_rows)
                    return false;
                *rows++ = route.token_index;
            }
        }
        ++dispatches;
    }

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
            else
            {
                if (!record_mapped_upload(slot.upload, rows_gpu, cmd, option))
                    return false;
                input_gpu.create(static_cast<int>(input_columns), static_cast<int>(total_rows),
                                 sizeof(float), context->blob_allocator());
                if (input_gpu.empty())
                    return false;

                constants.resize(3);
                constants[0].u32 = input_columns;
                constants[1].u32 = static_cast<uint32_t>(total_rows);
                constants[2].u32 = static_cast<uint32_t>(source->elempack);
                record_pipeline(cmd, input_gather_pipeline.get(), {*source, rows_gpu, input_gpu},
                                {1, 1, 0}, constants, static_cast<int>(input_columns),
                                static_cast<int>(std::min(total_rows, size_t(65535))), static_cast<int>((total_rows + 65534) / 65535));
            }

            // Prefill waves write every routed Expert into one contiguous output
            // buffer so the deferred MoeCombine can consume them as a single
            // dispatch instead of one dispatch per active Expert.
            ncnn::VkMat wave_output_storage;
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
                    first_row += request.rows();
                }
            }

            uint64_t grouped = 0;
            if (shared_single_row && phased_qnk && !record_grouped(work, selected, input_gpu, slot, grouped))
                return false;
            if (!wave_output_storage.empty() && has_flag(optimization_flags, OptimizationVulkanIndexedExperts)
                && !record_iq(work, selected, input_gpu, wave_output_storage, slot, grouped))
                return false;

            size_t offset = 0;
            if (grouped)
                dispatches = grouped;
            else if (phased_qnk)
            {
                static const size_t phased_chunk_size = 64;
                auto& chunk_inputs = work.views;
                auto& chunk_scratches = work.phases;
                chunk_inputs.reserve(std::min(selected.size(), phased_chunk_size));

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
                                                                  workspace, selected.size());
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
                        chunk_inputs.push_back(input_view);
                        offset += request.rows();
                    }

                    // Phase 1: record all gate/up projections across the chunk without
                    // intervening SwiGLU/down barriers so experts overlap across GPU SMs.
                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        if (!selection.entry->qnk_operation->record_gate_up(chunk_inputs[local], chunk_scratches[local],
                                                                            cmd, workspace))
                            return false;
                    }
                    // Phase 2: record all SwiGLU activations.
                    for (size_t local = 0; local < chunk_count; ++local)
                    {
                        const Selection& selection = selected[chunk_start + local];
                        selection.entry->qnk_operation->record_swiglu(chunk_scratches[local], cmd);
                    }
                    // Phase 3: record all down projections.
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
                    else if (selection.entry->bfloat16_operation)
                    {
                        if (!selection.entry->bfloat16_operation->record(input_view, output_gpu, cmd, workspace))
                            return false;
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
    work.views.clear();
    work.phases.clear();
    work.iq_groups.clear();
    outputs.clear();
    bindings.clear();
    workspace.clear();
    command_mutex.unlock();
    return wave_ok;
}

} // namespace moe
} // namespace ncnn
