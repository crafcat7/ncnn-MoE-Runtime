#include "backends/vulkan/net/workspaceplan.h"

#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/layer/router_vulkan.h"
#include "backends/vulkan/linear/qnk.h"
#include "backends/vulkan/net/residual_layer.h"
#include "backends/vulkan/net/segment.h"
#include "graph/compiledmodel.h"
#include "graph/graphmemory.h"

#include <algorithm>
#include <cassert>
#include <climits>

namespace ncnn {
namespace moe {

static bool set_slice_shape(VkWorkspace::Slice& slice, uint64_t max_range, uint64_t w, uint32_t h,
                            uint32_t c = 0, uint64_t elemsize = sizeof(float), uint8_t elempack = 1)
{
    if (!w || w > INT_MAX || h > INT_MAX || c > INT_MAX || w * h > max_range / elemsize)
        return false;
    // Match VkMat::cstep, including the last channel.
    const uint64_t channel_size = align_up(w * h * elemsize, 16);
    if (channel_size > max_range / std::max(1u, c))
        return false;
    slice.w = static_cast<int>(w);
    slice.h = static_cast<int>(h);
    slice.c = static_cast<int>(c);
    slice.elemsize = static_cast<uint8_t>(elemsize);
    slice.elempack = elempack;
    slice.bytes = static_cast<size_t>(channel_size * std::max(1u, c));
    return true;
}

void VkWorkspacePlan::create(const CompiledModel& model, uint32_t input_rows, uint32_t output_rows,
                             std::vector<GraphMemoryBuffer>* scratch)
{
    rows = input_rows;
    logits_rows = output_rows;
    bytes = 0;
    slices.clear();
    split_checked = false;
    segment_sizes.clear();
    const auto& layers = model.net.layer_plans;
    if (layers.empty() || layers.size() >= UINT32_MAX / VkWorkspace::DenseSlotCount || !model.gpu_head
        || !rows || rows > INT_MAX || logits_rows > rows)
        return;

    const auto& info = model.gpu_head->context()->device()->info;
    alignment = std::max<size_t>(4, info.buffer_offset_alignment());
    const uint64_t max_range = info.physicalDeviceProperties().limits.maxStorageBufferRange;
    const uint32_t device = layers.front().vulkan_device_index;
    const uint32_t hidden_size = model.descriptor.hidden_size;
    // Closed intervals, in recording order. A new consumer can reuse an
    // address only after the dispatch that last read its previous contents.
    enum Step : uint32_t
    {
        Project,
        Rotate,
        Attend,
        Permute,
        Unpack,
        Output,
        AddNorm,
        GateUp,
        Activate,
        Down,
        Add,
        StepCount,
        Convolve = Rotate,
        Recur = Attend,
        Normalize = Permute
    };
    const uint32_t head_step = static_cast<uint32_t>(layers.size()) * StepCount;
    slices.resize((layers.size() + (logits_rows != 0)) * VkWorkspace::DenseSlotCount);
    std::vector<GraphMemoryBuffer> local;
    auto& buffers = scratch ? *scratch : local;
    buffers.clear();
    buffers.reserve(slices.size());
    uint32_t slot_offset = 0;
    const auto add = [&](VkWorkspace::Slot slot, uint64_t w, uint32_t h, uint32_t c,
                         uint32_t first, uint32_t last, uint64_t elemsize = sizeof(float), uint8_t elempack = 1) {
        const uint32_t id = slot_offset + slot;
        auto& slice = slices[id];
        if (!set_slice_shape(slice, max_range, w, h, c, elemsize, elempack)) return false;
        slice.first = first;
        slice.last = last;
        assert(buffers.empty() || buffers.back().first_node <= first);
        buffers.push_back({id, device, slice.bytes, alignment, first, last});
        return true;
    };

    uint32_t step = 0;
    for (const auto& layer : layers)
    {
        if (layer.vulkan_device_index != device || layer.dense_ffn.down_weight == invalid_tensor_handle)
            return;
        const auto& expert = model.operators.at(layer.dense_ffn.vulkan_operator).qnk_expert;
        if (!expert)
            return;
        const auto& attn = layer.attention;
        if (attn.kind == AttentionKind::Standard && !has_flag(attn.flags, AttentionBlockQsa))
        {
            const auto& op = model.operators.at(attn.vulkan_attention_operator).attention;
            const bool packed = op && op->uses_packed_qkv(rows);
            const bool gate = has_flag(attn.flags, AttentionBlockOutputGate);
            const uint64_t q_width = static_cast<uint64_t>(attn.head_count) * attn.head_dimension;
            const uint64_t kv_width = static_cast<uint64_t>(attn.kv_head_count) * attn.head_dimension;
            if (!q_width || q_width > INT_MAX || kv_width > INT_MAX
                || !add(VkWorkspace::InputNorm, hidden_size, rows, 0, step, step)
                || !add(VkWorkspace::Fused, Attention_vulkan::fused_columns(q_width, kv_width, gate), rows, 0, step, step + Rotate)
                || !add(VkWorkspace::Query, attn.head_dimension, rows, attn.head_count, step + Rotate, step + Attend)
                || (gate && !add(VkWorkspace::Gate, q_width, rows, 0, step + Rotate, step + Output)))
                return;
            // The cache owns the copies after ring append. These two views
            // can expire before SDPA starts, even within one command buffer.
            if (packed && !op->uses_qkv_ring(rows))
            {
                const auto elemsize = vulkan_kv_size(kv_device_dtype(attn.kv_cache_dtype, device), device);
                for (auto slot : {VkWorkspace::Key, VkWorkspace::Value})
                    if (!add(slot, attn.head_dimension, rows, attn.kv_head_count, step + Rotate, step + Rotate, elemsize))
                        return;
            }
            const bool sdpa = packed && !(rows > 1 && op->flash_ok());
            // General prefill only borrows Attended for the K/V conversion.
            // A one-row call may instead feed decode output to the projection.
            const uint32_t last_use = sdpa && rows > 1 ? Attend : Output;
            if (!add(VkWorkspace::Attended, q_width, rows, 0, step + Attend, step + last_use))
                return;
            if (sdpa)
            {
                // A plain projection can consume aligned pack1 channels directly.
                // Keep the packed layout for the gate and padded channels.
                const bool direct = !gate && q_width % 4 == 0;
                const uint8_t elempack = !direct && rows % 4 == 0 ? 4 : 1;
                if (!add(VkWorkspace::SdpaHeads, attn.head_dimension, rows, attn.head_count, step + Attend, step + Permute)
                    || !add(VkWorkspace::TokenMajor, attn.head_dimension, attn.head_count, rows / elempack, step + Permute,
                            step + (elempack == 4 ? Unpack : Output), sizeof(float) * elempack, elempack)
                    || (elempack == 4 && !add(VkWorkspace::Unpacked, q_width, rows, 0, step + Unpack, step + Output)))
                    return;
            }
        }
        else if (attn.kind == AttentionKind::GatedDeltaNet)
        {
            const auto& delta = model.operators.at(attn.gated_delta_vulkan_operator).gated_delta;
            if (!delta)
                return;
            if (delta->has_input_rms_norm())
            {
                if (rows >= 8 && !add(VkWorkspace::RowScale, rows, 1, 0, step, step))
                    return;
            }
            else if (!add(VkWorkspace::InputNorm, hidden_size, rows, 0, step, step))
                return;
            uint32_t fused, conv, recurrent;
            delta->get_workspace_columns(rows, fused, conv, recurrent);
            // The output norm still reads the fused gates after recurrence.
            if (!add(VkWorkspace::Fused, fused, rows, 0, step, step + Normalize)
                || (conv && !add(VkWorkspace::Conv, conv, rows, 0, step + Convolve, step + Recur))
                || !add(VkWorkspace::Attended, recurrent, rows, 0, step + Recur, step + Output))
                return;
        }
        else
            return;

        if (!add(VkWorkspace::Branch, hidden_size, rows, 0, step + Output, step + AddNorm)
            || !add(VkWorkspace::Residual, hidden_size, rows, 0, step + AddNorm, step + Add)
            || !add(VkWorkspace::FfnNorm, hidden_size, rows, 0, step + AddNorm, step + (expert->has_router_gate() ? Down : GateUp)))
            return;
        // The fused projection only writes the activation. Its single slice
        // can use the normal VkMat padding even for an unaligned width.
        const uint32_t width = rows == 1 ? expert->fused_width() : 0;
        if (width)
        {
            if (!add(VkWorkspace::FfnActivation, width, rows, 0, step + GateUp, step + Down))
                return;
        }
        else if (const auto* ffn = expert->workspace_plan(rows))
        {
            if (!add(VkWorkspace::FfnGate, ffn->gate_columns(), rows, 0, step + GateUp, step + Activate)
                || (ffn->up_columns() && !add(VkWorkspace::FfnUp, ffn->up_columns(), rows, 0, step + GateUp, step + Activate))
                || !add(VkWorkspace::FfnActivation, ffn->activation_columns(), rows, 0, step + GateUp, step + Down))
                return;
        }
        // Either output may carry the hidden state to the next residual.
        const uint32_t last = std::min(step + StepCount + AddNorm, head_step);
        if (!add(VkWorkspace::Result, hidden_size, rows, 0, step + Down, last)
            || !add(VkWorkspace::Sum, hidden_size, rows, 0, step + Add, last))
            return;
        step += StepCount;
        slot_offset += VkWorkspace::DenseSlotCount;
    }
    if (logits_rows)
    {
        if (!add(VkWorkspace::HeadNorm, hidden_size, logits_rows, 0, head_step, head_step)
            || !add(VkWorkspace::Logits, model.descriptor.vocabulary_size, logits_rows, 0, head_step, head_step))
            return;
    }

    set_offsets(buffers);
}

uint64_t VkWorkspacePlan::create_moe(const CompiledModel& model, uint32_t rows, std::vector<VkWorkspacePlan>& plans)
{
    const auto& layers = model.net.layer_plans;
    plans.resize(layers.size());
    std::vector<GraphMemoryBuffer> buffers;
    buffers.reserve(16);
    uint64_t peak = 0;
    for (size_t i = 0; i < layers.size(); ++i)
    {
        auto& plan = plans[i];
        buffers.clear();
        plan.create_moe_layer(model, layers[i], rows, buffers);
        if (!plan.bytes || layers[i].layer_id != i || layers[i].vulkan_device_index != layers.front().vulkan_device_index)
        {
            plans.clear();
            return 0;
        }
        peak = std::max(peak, align_page_size(plan.bytes, plan.alignment));
    }
    return peak;
}

void VkWorkspacePlan::create_moe_layer(const CompiledModel& model, const CompiledLayerPlan& layer,
                                       uint32_t input_rows, std::vector<GraphMemoryBuffer>& buffers)
{
    rows = input_rows;
    bytes = 0;
    slices.clear();
    split_checked = false;
    segment_sizes.clear();
    const auto& moe = layer.moe;
    const auto& attn = layer.attention;
    const auto& delta = model.operators.at(attn.gated_delta_vulkan_operator).gated_delta;
    const auto& qsa = model.operators.at(attn.vulkan_attention_operator).qsa_attention;
    const uint32_t route_width = Router_vulkan::selected_columns(moe.top_k);
    const uint64_t routes = static_cast<uint64_t>(rows) * moe.top_k;
    if (!rows || !route_width || routes > INT_MAX || moe.top_k > moe.experts.size() || (!delta && !qsa))
        return;
    // Bank selection follows graph admission. The down matrix already
    // describes the intermediate width even for deferred expert weights.
    const auto down = moe.experts.front().down_weight;
    if (down >= model.weights.size() || model.weights.at(down).shape.size() != 2) return;
    const auto& info = (delta ? delta->context() : qsa->context())->device()->info;
    alignment = std::max<size_t>(4, info.buffer_offset_alignment());
    const uint64_t max_range = info.physicalDeviceProperties().limits.maxStorageBufferRange;
    const uint32_t hidden_size = model.descriptor.hidden_size;
    slices.resize(VkWorkspace::MoeSlotCount);
    // The previous residual, next combined output and all cache owners
    // cross a layer boundary. Only private FP32 operands enter this plan.
    enum Step : uint32_t
    {
        Ple,
        Project,
        Rotate,
        Attend,
        Output,
        Post,
        Router,
        Select,
        Shared,
        GateUp,
        Down,
        Combine
    };
    const auto add = [&](VkWorkspace::Slot slot, uint64_t w, Step first, Step last, uint32_t h = 0) {
        const uint32_t id = slot;
        auto& slice = slices[id];
        if (!set_slice_shape(slice, max_range, w, h ? h : rows)) return false;
        slice.first = first;
        slice.last = last;
        assert(buffers.empty() || buffers.back().first_node <= first);
        buffers.push_back({id, layer.vulkan_device_index, slice.bytes, alignment, first, last});
        return true;
    };
    if (delta)
    {
        if (layer.ple.enabled() && GatedResidualWorkspace_vulkan::pack_ple(rows))
        {
            // The convolution consumes both ranges before the projection.
            // Its output crosses Attention and keeps an independent owner.
            const uint64_t expanded = static_cast<uint64_t>(hidden_size) * model.descriptor.hyper_connection_multiplier;
            if (!add(VkWorkspace::PleKeyNorm, expanded, Ple, Ple)
                || !add(VkWorkspace::PleGated, expanded, Ple, Ple)) return;
        }
        uint32_t fused, conv, recurrent;
        delta->get_workspace_columns(rows, fused, conv, recurrent);
        if (!add(VkWorkspace::Fused, fused, Project, Attend)
            || (conv && !add(VkWorkspace::Conv, conv, Rotate, Attend))
            || !add(VkWorkspace::Attended, recurrent, Attend, Output)) return;
    }
    else
    {
        const uint64_t q_width = static_cast<uint64_t>(attn.head_count) * attn.head_dimension;
        const uint64_t kv_width = static_cast<uint64_t>(attn.kv_head_count) * attn.head_dimension;
        const uint64_t index_width = (static_cast<uint64_t>(attn.index_head_count) + 1) * attn.index_head_dimension;
        const bool gate = has_flag(attn.flags, AttentionBlockOutputGate);
        if (attn.pre_attention_norm_weight != invalid_tensor_handle && !add(VkWorkspace::InputNorm, hidden_size, Project, Project)) return;
        if (qsa->fused_columns())
        {
            if (!add(VkWorkspace::Fused, qsa->fused_columns(), Project, Attend)) return;
        }
        else if (!add(VkWorkspace::Query, q_width, Project, gate ? Rotate : Attend)
                 || !add(VkWorkspace::Key, kv_width, Project, Rotate)
                 || !add(VkWorkspace::Value, kv_width, Project, Rotate)
                 || (gate && !add(VkWorkspace::Gate, q_width, Project, Attend)))
            return;
        if (qsa->fused_columns() <= q_width * (1 + gate) + 2 * kv_width
            && !add(VkWorkspace::QsaIndex, index_width, Project, Rotate)) return;
        if (!add(VkWorkspace::RotatedQuery, q_width, Rotate, Attend)
            || (!qsa->uses_paired_cache() && !add(VkWorkspace::RotatedKey, kv_width, Rotate, Rotate))
            || !add(VkWorkspace::Attended, q_width, Attend, Output)) return;
    }
    if (!add(VkWorkspace::Branch, hidden_size, Output, Post)
        || !add(VkWorkspace::RouterLogits, moe.experts.size(), Router, Select)
        || !add(VkWorkspace::Routes, route_width, Select, Combine)
        || (moe.shared_expert_gate_weight != invalid_tensor_handle && !add(VkWorkspace::SharedGate, 1, Select, Shared))) return;

    if (rows <= GatedResidualWorkspace_vulkan::direct_bank_rows || GatedResidualWorkspace_vulkan::grouped_bank_rows(rows))
    {
        if (!add(VkWorkspace::ExpertIntermediate, model.weights.at(down).shape[1], GateUp, Down, static_cast<uint32_t>(routes))
            || !add(VkWorkspace::ExpertOutputs, hidden_size, Down, Combine, static_cast<uint32_t>(routes))) return;
    }
    set_offsets(buffers);
}

void VkWorkspacePlan::set_offsets(const std::vector<GraphMemoryBuffer>& buffers)
{
    // Only backing ranges cross the allocator/fence boundary. Private
    // slices are ordered by buffer barriers on the batch's exclusive queue.
    auto plan = plan_graph_memory(buffers);
    if (!plan)
        return;
    const uint64_t peak = plan.value().devices.front().peak_size;
    if (peak > SIZE_MAX || peak / sizeof(float) > INT_MAX)
        return;
    // Allocations are returned in declaration order, which follows first
    // GPU use. Outputs can be bound on the CPU before their producers.
    size_t used_end = 0;
    for (const auto& placement : plan.value().allocations)
    {
        auto& slice = slices[placement.id];
        slice.offset = static_cast<size_t>(placement.offset);
        slice.reused = slice.offset < used_end;
        used_end = std::max(used_end, slice.offset + slice.bytes);
    }
    bytes = peak;
}

void VkWorkspacePlan::split()
{
    // A cut in the original layout can bisect a different tensor later in
    // the recording. Repack whole operands only on a contiguous miss.
    split_checked = true;
    std::vector<VkWorkspace::Slice*> order;
    order.reserve(slices.size());
    for (auto& slice : slices)
        if (slice.bytes) order.push_back(&slice);
    if (order.empty()) return;
    std::stable_sort(order.begin(), order.end(), [](const VkWorkspace::Slice* a, const VkWorkspace::Slice* b) {
        return a->bytes > b->bytes;
    });

    // Prefer the existing largest-first layout. If another whole segment
    // would exceed the parent budget, try extending an aligned tail before
    // acquiring anything. DeltaNet can then share the expert output range
    // with the fused projection and the concurrent recurrent output.
    uint64_t remaining = align_page_size(bytes, alignment);
    std::vector<size_t> sizes;
    std::vector<VkWorkspace::Slice*> placed;
    placed.reserve(order.size());
    for (auto* slice : order)
    {
        const uint64_t page_bytes = align_page_size(slice->bytes, alignment);
        size_t grow_index = sizes.size(), grow_offset = 0;
        uint64_t grow_size = UINT64_MAX;
        size_t i = 0;
        for (; i < sizes.size(); ++i)
        {
            // First aligned gap between operands live at the same time.
            size_t offset = 0;
            for (const auto* other : placed)
            {
                if (other->segment != i || other->last < slice->first || slice->last < other->first) continue;
                if (other->segment_offset >= offset && other->segment_offset - offset >= slice->bytes) break;
                offset = std::max(offset, static_cast<size_t>(align_up(other->segment_offset + other->bytes, alignment)));
            }
            if (offset <= sizes[i] - slice->bytes)
            {
                slice->segment_offset = offset;
                break;
            }
            if (page_bytes <= remaining || offset > bytes || slice->bytes > bytes - offset) continue;
            const auto end = offset + slice->bytes;
            if (i && end > sizes[i - 1]) continue;
            const auto cost = align_page_size(end, alignment) - align_page_size(sizes[i], alignment);
            if (cost <= remaining && cost < grow_size)
            {
                grow_index = i;
                grow_offset = offset;
                grow_size = cost;
            }
        }
        if (i == sizes.size() && grow_index < sizes.size())
        {
            i = grow_index;
            remaining -= grow_size;
            sizes[i] = grow_offset + slice->bytes;
            slice->segment_offset = grow_offset;
        }
        else if (i == sizes.size())
        {
            if (page_bytes > remaining || i > UINT8_MAX) return;
            remaining -= page_bytes;
            sizes.push_back(slice->bytes);
            slice->segment_offset = 0;
        }
        slice->segment = static_cast<uint8_t>(i);
        placed.insert(std::lower_bound(placed.begin(), placed.end(), slice, [](const VkWorkspace::Slice* a, const VkWorkspace::Slice* b) {
                          return a->segment_offset < b->segment_offset;
                      }),
                      slice);
    }
    if (sizes.size() > 1) segment_sizes = std::move(sizes);
}

bool VkWorkspacePlan::bind(VkWorkspace& workspace, VkGraphAllocator* allocator, size_t upload_bytes)
{
    auto& usage = workspace.usage;
    auto& range = workspace.range;
    usage.planned_bytes = bytes;
    if (!bytes)
        return false;
    range.create(static_cast<int>(bytes / sizeof(float)), sizeof(float), allocator);
    if (!range.empty())
    {
        usage.bound_bytes = align_graph_size(range.data->capacity, alignment);
        usage.segments = 1;
    }
    else
    {
        if (!split_checked) split();
        if (segment_sizes.empty()) return false;
        // Keep the headers across misses, but release every range before fallback.
        auto& parts = workspace.segments;
        parts.resize(segment_sizes.size());
        const uint64_t limit = align_page_size(bytes, alignment);
        uint64_t total = 0;
        for (size_t i = 0; i < parts.size(); ++i)
        {
            auto& part = parts[i];
            part.create(static_cast<int>(segment_sizes[i] / sizeof(float)), sizeof(float), allocator);
            const uint64_t size = part.empty() ? 0 : align_graph_size(part.data->capacity, alignment);
            if (!size || size > limit - total)
            {
                parts.clear();
                return false;
            }
            total += size;
        }
        // Keep room for the initial hidden upload before publishing a split binding.
        if (upload_bytes && !allocator->can_fit(upload_bytes))
        {
            parts.clear();
            return false;
        }
        usage.bound_bytes = total;
        usage.segments = static_cast<uint32_t>(workspace.segments.size());
    }
    workspace.slices = workspace.layer = slices.data();
    return true;
}

} // namespace moe
} // namespace ncnn
