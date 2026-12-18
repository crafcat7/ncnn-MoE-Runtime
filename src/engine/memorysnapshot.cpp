#include "memorysnapshot.h"

#include "graphresources.h"
#include "session_private.h"

#if NCNN_MOE_WITH_VULKAN
#include "expertbackend.h"
#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/kv_alloc.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/net/memory.h"
#include "storage/mappedfile.h"
#endif

#include <algorithm>
#include <cstdlib>

namespace ncnn {
namespace moe {

void MemorySnapshot::read_plan(const CompiledModel& model)
{
    GraphResources& resources = *model.graph_resources;
    resources.mutex.lock();
    try
    {
        const auto& plan = resources.plan;
        generation = resources.generation;
        rejections = resources.rejections;
        last_rejection = resources.last_rejection;
        prefill_rows = plan.prefill_rows;
        context_tokens = plan.context_tokens;
        if (plan.prefill_rows) packed = plan.packed;
        planned_host_output_bytes = plan.host_output_workspace_size;
        sessions = std::max({1u, model.opt.num_concurrent_sessions, plan.sequence_count});
        for (const auto& entry : plan.requests(sessions))
        {
            DeviceMemoryUsage usage;
            usage.device_index = entry.first;
            for (const auto& resource : model.memory_plan.gpu_devices)
                if (resource.initial.device_index == usage.device_index)
                {
                    usage.persistent_bytes = resource.reserved.persistent_size;
                    usage.cache_reserve_bytes = resource.expert_cache_reserve;
                }
            if (plan.prefill_rows != 0)
            {
                usage.per_session = entry.second;
                if (!entry.second.get_execution_size(sessions, usage.planned_graph_bytes))
                    usage.planned_graph_bytes = UINT64_MAX;
            }
            devices.push_back(usage);
        }
    }
    catch (...)
    {
        resources.mutex.unlock();
        throw;
    }
    resources.mutex.unlock();
}

static void get_layer_usage(const LayerCache& cache, LayerMemoryUsage& usage)
{
    // Match SessionStatistics at layer granularity, including host auxiliaries.
    usage.logical_bytes = cache.logical_bytes();
    usage.host_bytes = cache.allocated_bytes() - cache.device_allocated_size;
#if NCNN_MOE_WITH_VULKAN
    if (cache.vulkan_attention_cache)
    {
        const auto& kv = *cache.vulkan_attention_cache;
        usage.kv_bytes = kv.key.buffer_capacity() + kv.value.buffer_capacity();
    }
    if (cache.qsa_device_state)
        usage.kv_bytes += cache.qsa_device_state->allocated_bytes();
    if (cache.recurrent_device_state)
    {
        const auto& recurrent = *cache.recurrent_device_state;
        usage.staging_bytes = recurrent.staging_bytes();
        usage.graph_bytes = recurrent.allocated_bytes() - usage.staging_bytes;
    }
#endif
}

Result<MemorySnapshot> MemorySnapshot::capture(const CompiledModel& model, const SessionState& state)
{
    if (!model.graph_resources)
        return Error{ErrorCode::InvalidArgument, "model has no prepared graph resources"};
    MemorySnapshot result;
    result.read_plan(model);
#if NCNN_MOE_WITH_VULKAN
    auto& budget = *model.graph_resources->snapshot_budget;
    budget.mutex.lock();
    result.snapshot_bytes = budget.live_bytes;
    result.peak_snapshot_bytes = budget.peak_bytes;
    budget.mutex.unlock();
#endif
    const auto& workspace = state.execution_state.shared_expert_workspace;
    result.host_hidden_bytes = state.hidden.allocated_bytes();
    result.host_logits_bytes = state.logits.allocated_bytes();
    result.host_ffn_bytes = workspace.projection.allocated_bytes() + workspace.gate.allocated_bytes()
                            + workspace.quantized_input.allocated_bytes();

    // The compiled graphs already own the object list. Walk them only on a stats request.
    result.objects.reserve((model.net.layer_plans.size() + model.speculative.net.layer_plans.size()) * 2);
    for (const Net* graph : {&model.net, &model.speculative.net})
    {
        const bool draft = graph == &model.speculative.net;
        const auto& caches = draft ? state.speculative_layers : state.layers;
        for (const Layer& node : graph->layers)
        {
            if (node.plan_index >= graph->layer_plans.size())
                continue;
            const auto& layer = graph->layer_plans[node.plan_index];
            const auto& attention = layer.attention;
            LayerMemoryUsage usage;
            MemoryRole& role = usage.id.role;
            if (node.kind == LayerKind::DenseFfn)
                role = MemoryRole::DenseFfn;
            else if (node.kind != LayerKind::Attention)
                continue;
            else if (attention.kind == AttentionKind::GatedDeltaNet || attention.kind == AttentionKind::Mamba2)
                role = MemoryRole::Recurrent;
            else if (attention.kind != AttentionKind::Standard)
                continue;
            else if (has_flag(attention.flags, AttentionBlockQsa))
                role = MemoryRole::Qsa;
            else
                role = attention.sliding_window ? MemoryRole::SlidingKv : MemoryRole::Kv;

            usage.id.draft = draft;
            usage.id.layer_index = draft ? node.plan_index : layer.layer_id;
            usage.backend = node.backend;
            usage.device_index = layer.vulkan_device_index;
            if (role != MemoryRole::DenseFfn && usage.id.layer_index < caches.size())
            {
                const auto& cache = caches[usage.id.layer_index];
                get_layer_usage(cache, usage);
#if NCNN_MOE_WITH_VULKAN
                if (role == MemoryRole::Qsa && cache.qsa_device_state)
                {
                    const auto& qsa = *cache.qsa_device_state;
                    QsaCacheLayout cache_layout;
                    QsaSnapshotLayout layout;
                    if (!cache_layout.init(layer.attention, qsa.capacity)
                        || !layout.init(cache_layout, cache.token_count, qsa.pooled_blocks, 1))
                        return Error{ErrorCode::InternalError, "inconsistent QSA cache extent"};
                    usage.snapshot_payload_bytes = layout.padded_bytes;
                }
#endif
            }
#if NCNN_MOE_WITH_VULKAN
            if (node.backend == ExecutionBackend::Vulkan && result.prefill_rows != 0)
            {
                auto bytes = vulkan_layer_bytes(model, *graph, node, result.prefill_rows, result.context_tokens, result.sessions);
                if (!bytes)
                    return bytes.error();
                if (bytes.value() == UINT64_MAX)
                    return Error{ErrorCode::InvalidArgument, "memory inventory size overflows"};
                usage.planned_bytes = bytes.value();
            }
#endif
            result.objects.push_back(usage);
        }
    }
#if NCNN_MOE_WITH_VULKAN
    result.submission = model.gated_residual_chain ? state.gated_residual_layer.submission_usage() : state.gpu_segment.submission_usage();
    if (const auto* output = state.gpu_segment.host_output())
    {
        result.host_output_bytes = output->allocated_bytes();
        result.borrowed_output_slots = output->borrowed_slots();
    }
    for (auto& device : result.devices)
    {
        for (const auto& object : result.objects)
        {
            if (object.backend != ExecutionBackend::Vulkan || object.device_index != device.device_index
                || (object.id.role != MemoryRole::Kv && object.id.role != MemoryRole::SlidingKv && object.id.role != MemoryRole::Qsa))
                continue;
            if (object.planned_bytes > UINT64_MAX - device.planned_kv_bytes)
                return Error{ErrorCode::InvalidArgument, "KV inventory size overflows"};
            device.planned_kv_bytes += object.planned_bytes;
        }
        if (model.expert_backend)
            device.cache_physical_bytes = model.expert_backend->cache_physical_bytes(device.device_index);
        auto context = VulkanContext::find(device.device_index, model.vulkan_runtime, model.opt.optimization_flags);
        if (context)
        {
            device.graph = context->blob_allocator()->usage();
            device.kv = context->kv_allocator()->usage();
        }
    }
#endif
    return result;
}

#if NCNN_MOE_WITH_VULKAN
bool QsaCacheSnapshot::is_io_aligned(uint64_t file_offset, uint64_t address_alignment,
                                     uint64_t offset_alignment, uint64_t length_alignment) const noexcept
{
    FileReadRange range;
    return data && address_alignment && reinterpret_cast<uintptr_t>(data.get()) % address_alignment == 0
           && range.init(file_offset, layout.padded_bytes, offset_alignment, length_alignment)
           && !range.prefix_size && range.request_size == layout.padded_bytes;
}

// Charge the entire host allocation, including alignment slack. The last copy
// of the shared payload releases the reservation, including on cancellation.
static std::shared_ptr<uint8_t> alloc_snapshot(const std::shared_ptr<SnapshotBudget>& budget,
                                               uint64_t bytes, uint64_t alignment, uint64_t limit)
{
    if (!budget || !bytes || !alignment || alignment > SIZE_MAX || bytes > SIZE_MAX - (alignment - 1))
        return {};
    const size_t alloc_size = static_cast<size_t>(bytes + alignment - 1);
    budget->mutex.lock();
    if (alloc_size > limit || budget->live_bytes > limit - alloc_size)
    {
        budget->mutex.unlock();
        return {};
    }
    budget->live_bytes += alloc_size;
    budget->peak_bytes = std::max(budget->peak_bytes, budget->live_bytes);
    budget->mutex.unlock();
    auto release = [budget, alloc_size](uint8_t* data) {
        std::free(data);
        budget->mutex.lock();
        budget->live_bytes -= alloc_size;
        budget->mutex.unlock();
    };
    std::shared_ptr<uint8_t> buffer(static_cast<uint8_t*>(std::calloc(1, alloc_size)), release);
    if (!buffer)
        return {};
    const size_t offset = reinterpret_cast<uintptr_t>(buffer.get()) % alignment;
    return {buffer, buffer.get() + (offset ? alignment - offset : 0)};
}

Result<QsaCacheSnapshot> QsaCacheSnapshot::capture(const LayerCache& cache, const AttentionBlockPlan& plan,
                                                   MemoryId id, const std::shared_ptr<SnapshotBudget>& budget,
                                                   uint64_t alignment, uint64_t limit)
{
    if (id.role != MemoryRole::Qsa || !cache.token_count || cache.first_slot || cache.transaction.active
        || !cache.qsa_device_state || !cache.qsa_device_state->context || cache.vulkan_attention_state_unknown)
        return Error{ErrorCode::InvalidArgument, "QSA snapshot requires committed device state"};
    const auto& qsa = *cache.qsa_device_state;
    QsaCacheSnapshot snapshot;
    snapshot.id = id;
    snapshot.tokens = cache.token_count;
    snapshot.start_position = cache.start_position;
    snapshot.pooled_blocks = qsa.pooled_blocks;
    snapshot.dtype = qsa.dtype;
    if (qsa.dtype != plan.kv_cache_dtype || qsa.compression_ratio != plan.compression_ratio
        || !snapshot.cache_layout.init(plan, qsa.capacity) || snapshot.cache_layout.kv.columns != qsa.columns
        || snapshot.cache_layout.index_raw.words_per_row != static_cast<uint32_t>(qsa.index_raw.w)
        || snapshot.cache_layout.pooled_keys.words_per_row != static_cast<uint32_t>(qsa.pooled_keys.w)
        || !snapshot.layout.init(snapshot.cache_layout, snapshot.tokens, snapshot.pooled_blocks, alignment))
        return Error{ErrorCode::InvalidArgument, "invalid QSA snapshot extent"};
    auto storage = alloc_snapshot(budget, snapshot.layout.padded_bytes, alignment, limit);
    if (!storage)
        return Error{ErrorCode::InvalidArgument, "QSA host snapshot exceeds the available byte budget"};
    if (!qsa.download(snapshot.layout, storage.get()))
        return Error{ErrorCode::InternalError, "QSA snapshot readback failed"};
    snapshot.data = std::move(storage);
    return snapshot;
}

Result<QsaCacheSnapshot> MemorySnapshot::capture_qsa(Session& session, MemoryId id, uint64_t alignment, uint64_t limit)
{
    auto& owner = *session.d;
    char error[NCNN_MOE_SESSION_ERROR_CAPACITY];
    if (owner.acquire(error) != NCNN_MOE_OK)
        return Error{ErrorCode::InvalidArgument, error};
    try
    {
        const auto& model = *owner.compiled;
        const auto& graph = id.draft ? model.speculative.net : model.net;
        const auto& caches = id.draft ? owner.state->speculative_layers : owner.state->layers;
        Result<QsaCacheSnapshot> result = Error{ErrorCode::InvalidArgument, "missing QSA layer"};
        if (model.graph_resources && id.role == MemoryRole::Qsa && id.layer_index < caches.size())
        {
            for (const Layer& node : graph.layers)
            {
                if (node.kind != LayerKind::Attention || node.plan_index >= graph.layer_plans.size())
                    continue;
                const auto& layer = graph.layer_plans[node.plan_index];
                const uint32_t index = id.draft ? node.plan_index : layer.layer_id;
                if (index != id.layer_index || !has_flag(layer.attention.flags, AttentionBlockQsa))
                    continue;
                result = QsaCacheSnapshot::capture(caches[index], layer.attention, id, model.graph_resources->snapshot_budget, alignment, limit);
                break;
            }
        }
        owner.release_busy();
        return result;
    }
    catch (...)
    {
        owner.release_busy();
        throw;
    }
}
#endif

Result<MemorySnapshot> MemorySnapshot::capture(Session& session)
{
    // An optional diagnostic must not read a cache being grown or reset.
    auto& owner = *session.d;
    char error[NCNN_MOE_SESSION_ERROR_CAPACITY];
    if (owner.acquire(error) != NCNN_MOE_OK)
        return Error{ErrorCode::InvalidArgument, error};
    try
    {
        auto result = MemorySnapshot::capture(*owner.compiled, *owner.state);
        owner.release_busy();
        return result;
    }
    catch (...)
    {
        owner.release_busy();
        throw;
    }
}

} // namespace moe
} // namespace ncnn
