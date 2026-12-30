#include "memorysnapshot.h"

#include "graphresources.h"
#include "session_private.h"
#include "expertbackend.h"
#include "storage/expertcache.h"

#if NCNN_MOE_WITH_VULKAN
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
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace ncnn {
namespace moe {

void MemorySnapshot::read_plan(const CompiledModel& model, uint64_t tokens)
{
    GraphResources& resources = *model.graph_resources;
    resources.mutex.lock();
    try
    {
        const auto& plan = resources.plan;
        generation = resources.generation;
        rejections = resources.rejections;
        last_rejection = resources.last_rejection;
        const bool decode = plan.prefill_rows && tokens > plan.context_tokens && tokens <= plan.decode_tokens;
        prefill_rows = decode ? 1 : plan.prefill_rows;
        context_tokens = decode ? plan.decode_tokens : plan.context_tokens;
        if (plan.prefill_rows) packed = plan.packed;
        planned_host_output_bytes = plan.host_output_workspace_size;
        sessions = std::max({1u, model.opt.num_concurrent_sessions, plan.sequence_count});
        std::vector<GraphMemoryRequest> requests;
        plan.requests(sessions, requests);
        for (const auto& entry : requests)
        {
            DeviceMemoryUsage usage;
            usage.device_index = entry.device_index;
            for (const auto& resource : model.memory_plan.gpu_devices)
                if (resource.initial.device_index == usage.device_index)
                {
                    usage.persistent_bytes = resource.reserved.persistent_size;
                    usage.cache_reserve_bytes = resource.expert_cache_reserve;
                }
            if (plan.prefill_rows != 0)
            {
                usage.per_session = entry.size;
                const auto kv = plan.kv_state.find(entry.device_index);
                if (kv != plan.kv_state.end())
                    usage.per_session.session_state_size -= kv->second;
                if (!usage.per_session.get_execution_size(sessions, usage.planned_graph_bytes))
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
    result.read_plan(model, state.planned_context);
#if NCNN_MOE_WITH_VULKAN
    auto& budget = *model.graph_resources->snapshot_budget;
    budget.mutex.lock();
    result.snapshot_bytes = budget.live_bytes;
    result.peak_snapshot_bytes = budget.peak_bytes;
    budget.mutex.unlock();
#endif
    result.host_hidden_bytes = state.hidden.allocated_bytes();
    result.host_logits_bytes = state.logits.allocated_bytes();
    if (state.execution_state.shared)
    {
        const ExpertWorkspace& workspace = *state.execution_state.shared;
        result.host_ffn_bytes = workspace.projection.allocated_bytes() + workspace.gate.allocated_bytes()
                                + workspace.quantized_input.allocated_bytes();
    }

    result.objects.reserve((model.net.layer_plans.size() + model.speculative.net.layer_plans.size()) * 2);
    for (const Net* graph : {&model.net, &model.speculative.net})
    {
        const bool draft = graph == &model.speculative.net;
        const auto& caches = draft ? state.speculative_layers : state.layers;
        for (size_t index = 0; index < graph->layer_plans.size(); ++index)
        {
            const auto& layer = graph->layer_plans[index];
            const auto& attention = layer.attention;
            for (bool dense : {false, true})
            {
                LayerMemoryUsage usage;
                MemoryRole& role = usage.id.role;
                if (dense)
                {
                    if (layer.dense_ffn.down_weight == invalid_tensor_handle)
                        continue;
                    role = MemoryRole::DenseFfn;
                }
                else if (attention.kind == AttentionKind::GatedDeltaNet || attention.kind == AttentionKind::Mamba2)
                    role = MemoryRole::Recurrent;
                else if (attention.kind != AttentionKind::Standard)
                    continue;
                else if (has_flag(attention.flags, AttentionBlockQsa))
                    role = MemoryRole::Qsa;
                else
                    role = attention.sliding_window ? MemoryRole::SlidingKv : MemoryRole::Kv;

                usage.id.draft = draft;
                usage.id.layer_index = static_cast<uint32_t>(index);
                usage.backend = dense ? layer.dense_backend : layer.attention_backend;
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
                if (usage.backend == ExecutionBackend::Vulkan && result.prefill_rows != 0)
                {
                    auto bytes = vulkan_layer_bytes(model, layer, dense, result.prefill_rows, result.context_tokens, result.sessions);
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
    }
#if NCNN_MOE_WITH_VULKAN
    result.submission = model.gated_residual_chain ? state.gated_residual_layer.submission_usage() : state.gpu_segment.submission_usage();
    const auto& output = state.gpu_segment.host_output();
    result.host_output_bytes = output.allocated_bytes();
    result.borrowed_output_slots = output.borrowed_slots();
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
        const uint32_t index = id.layer_index;
        if (model.graph_resources && id.role == MemoryRole::Qsa && index < caches.size() && index < graph.layer_plans.size())
        {
            const auto& attention = graph.layer_plans[index].attention;
            if (has_flag(attention.flags, AttentionBlockQsa))
                result = QsaCacheSnapshot::capture(caches[index], attention, id, model.graph_resources->snapshot_budget, alignment, limit);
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

static uint64_t counter_delta(uint64_t current, uint64_t baseline) noexcept
{
    return current >= baseline ? current - baseline : 0;
}

static RuntimeMetricCounters metric_counters(const SessionStatistics& stats,
                                             const RuntimeMetricCounters* baseline)
{
    const RuntimeMetricCounters empty;
    const RuntimeMetricCounters& start = baseline == 0 ? empty : *baseline;
    RuntimeMetricCounters result;
    result.prefill_tokens = counter_delta(stats.prefill_tokens, start.prefill_tokens);
    result.decode_tokens = counter_delta(stats.decode_tokens, start.decode_tokens);
    result.expert_assignments = counter_delta(stats.expert_assignments, start.expert_assignments);
    result.expert_batches = counter_delta(stats.expert_batches, start.expert_batches);
    result.expert_cpu_batches = counter_delta(stats.expert_cpu_batches, start.expert_cpu_batches);
    result.expert_cpu_routes = counter_delta(stats.expert_cpu_routes, start.expert_cpu_routes);
    result.expert_gpu_routes = counter_delta(stats.expert_gpu_routes, start.expert_gpu_routes);
    result.expert_cpu_fallbacks = counter_delta(stats.expert_cpu_fallbacks, start.expert_cpu_fallbacks);
    result.expert_host_layer_microseconds = counter_delta(stats.expert_host_layer_microseconds,
                                                          start.expert_host_layer_microseconds);
    result.expert_device_layer_microseconds = counter_delta(stats.expert_device_layer_microseconds,
                                                            start.expert_device_layer_microseconds);
    result.attention_microseconds = counter_delta(stats.attention_microseconds, start.attention_microseconds);
    result.gated_delta_microseconds = counter_delta(stats.gated_delta_microseconds, start.gated_delta_microseconds);
    result.attention_dispatches = counter_delta(stats.attention_dispatches, start.attention_dispatches);
    result.gated_delta_dispatches = counter_delta(stats.gated_delta_dispatches, start.gated_delta_dispatches);
    result.expert_dispatches = counter_delta(stats.expert_dispatches, start.expert_dispatches);
    result.other_dispatches = counter_delta(stats.other_dispatches, start.other_dispatches);
    result.router_microseconds = counter_delta(stats.router_microseconds, start.router_microseconds);
    result.dense_ffn_microseconds = counter_delta(stats.dense_ffn_microseconds, start.dense_ffn_microseconds);
    result.combine_microseconds = counter_delta(stats.combine_microseconds, start.combine_microseconds);
    result.speculative_proposals = counter_delta(stats.speculative_proposals, start.speculative_proposals);
    result.speculative_draft_tokens = counter_delta(stats.speculative_draft_tokens, start.speculative_draft_tokens);
    result.speculative_accepted_tokens = counter_delta(stats.speculative_accepted_tokens, start.speculative_accepted_tokens);
    result.expert_cache_hits = counter_delta(stats.expert_cache_hits, start.expert_cache_hits);
    result.expert_cache_misses = counter_delta(stats.expert_cache_misses, start.expert_cache_misses);
    result.expert_io_bytes = counter_delta(stats.expert_cache_bytes_read, start.expert_io_bytes);
    result.expert_cache_resident_size = stats.expert_cache_resident_size;
    result.expert_gpu_cache_hits = counter_delta(stats.expert_gpu_cache_hits, start.expert_gpu_cache_hits);
    result.expert_gpu_cache_misses = counter_delta(stats.expert_gpu_cache_misses, start.expert_gpu_cache_misses);
    result.expert_gpu_cache_stores = counter_delta(stats.expert_gpu_cache_stores, start.expert_gpu_cache_stores);
    result.expert_gpu_cache_evictions = counter_delta(stats.expert_gpu_cache_evictions, start.expert_gpu_cache_evictions);
    result.expert_gpu_cache_resident_size = stats.expert_gpu_cache_resident_size;
    result.expert_gpu_cache_pending_size = stats.expert_gpu_cache_pending_size;
    result.expert_gpu_executions = counter_delta(stats.expert_gpu_executions, start.expert_gpu_executions);
    result.expert_gpu_execution_failures = counter_delta(stats.expert_gpu_execution_failures, start.expert_gpu_execution_failures);
    result.gpu_submit_count = counter_delta(stats.vulkan_compute_submissions, start.gpu_submit_count);
    result.vulkan_linear_dispatches = counter_delta(stats.vulkan_linear_dispatches, start.vulkan_linear_dispatches);
    result.vulkan_int4_dispatches = counter_delta(stats.vulkan_int4_dispatches, start.vulkan_int4_dispatches);
    result.vulkan_attention_blocks = counter_delta(stats.vulkan_attention_blocks, start.vulkan_attention_blocks);
    result.vulkan_batch_uploads = counter_delta(stats.vulkan_batch_uploads, start.vulkan_batch_uploads);
    result.vulkan_batch_downloads = counter_delta(stats.vulkan_batch_downloads, start.vulkan_batch_downloads);
    result.vulkan_attention_qkv_rope_fusions = counter_delta(stats.vulkan_attention_qkv_rope_fusions,
                                                             start.vulkan_attention_qkv_rope_fusions);
    result.vulkan_attention_device_rope_fusions = counter_delta(stats.vulkan_attention_device_rope_fusions,
                                                                start.vulkan_attention_device_rope_fusions);
    result.vulkan_attention_qkv_ring_fusions = counter_delta(stats.vulkan_attention_qkv_ring_fusions,
                                                             start.vulkan_attention_qkv_ring_fusions);
    result.vulkan_attention_cpu_fallbacks = counter_delta(stats.vulkan_attention_cpu_fallbacks,
                                                          start.vulkan_attention_cpu_fallbacks);
    result.vulkan_recurrent_submissions = counter_delta(stats.vulkan_recurrent_submissions,
                                                        start.vulkan_recurrent_submissions);
    result.kv_cache_logical_size = stats.kv_cache_logical_size;
    result.kv_cache_allocated_size = stats.kv_cache_allocated_size;
    return result;
}

static void apply_cache_stats(SessionStatistics& stats, const ExpertCacheStatistics& cache)
{
    stats.expert_cache_hits = cache.hits;
    stats.expert_cache_misses = cache.misses;
    stats.expert_cache_bytes_read = cache.bytes_read;
    stats.expert_cache_resident_size = cache.resident_size;
}

static void apply_backend_stats(SessionStatistics& stats, const ExpertBackendStatistics& backend)
{
    stats.expert_gpu_cache_hits = backend.hits;
    stats.expert_gpu_cache_misses = backend.misses;
    stats.expert_gpu_cache_stores = backend.stores;
    stats.expert_gpu_cache_evictions = backend.evictions;
    stats.expert_gpu_cache_resident_size = backend.resident_size;
    stats.expert_gpu_cache_pending_size = backend.pending_size;
    stats.expert_gpu_executions = backend.executions;
    stats.expert_gpu_execution_failures = backend.execution_failures;
}

SessionStatistics SessionPrivate::snapshot_stats(SessionMetrics* metrics) const
{
    stats_mutex.lock();
    SessionStatistics result = published;
    const auto model = compiled;
    const bool valid = metrics_valid;
    if (metrics && valid)
        metrics->generation = metrics_base;
    stats_mutex.unlock();

    if (model && model->expert_cache)
        apply_cache_stats(result, model->expert_cache->statistics());
    if (model && model->expert_backend)
        apply_backend_stats(result, model->expert_backend->statistics());
    if (metrics)
    {
        metrics->cumulative = metric_counters(result, 0);
        const RuntimeMetricCounters& base = valid ? metrics->generation : metrics->cumulative;
        metrics->generation = metric_counters(result, &base);
        metrics->gpu_available = model && uses_vulkan(model->opt.hybrid_mode);
    }
    return result;
}

void SessionPrivate::commit_execution(uint64_t prefill_tokens, uint64_t decode_tokens)
{
    stats.prefill_tokens += prefill_tokens;
    stats.decode_tokens += decode_tokens;
    token_count += prefill_tokens + decode_tokens;
    atomic_token_count.store(token_count);
    uint64_t kv_cache_logical_size = 0;
    uint64_t kv_cache_allocated_size = 0;
    for (const LayerCache& layer : state->layers)
    {
        kv_cache_logical_size += layer.logical_bytes();
        kv_cache_allocated_size += layer.allocated_bytes();
    }
    stats.kv_cache_logical_size = kv_cache_logical_size;
    stats.kv_cache_allocated_size = kv_cache_allocated_size;
    stats_mutex.lock();
    // Only profiling writes layer_profile. Both snapshots start zeroed.
    if (compiled && has_flag(compiled->opt.flags, OptionProfileExpertTime))
        published = stats;
    else
    {
        static_assert(std::is_standard_layout<SessionStatistics>::value && std::is_trivially_copyable<SessionStatistics>::value,
                      "statistics must have a byte-copyable layout");
        const size_t first = offsetof(SessionStatistics, layer_profile);
        const size_t last = first + sizeof(stats.layer_profile);
        auto* dst = reinterpret_cast<unsigned char*>(&published);
        const auto* src = reinterpret_cast<const unsigned char*>(&stats);
        std::memcpy(dst, src, first);
        std::memcpy(dst + last, src + last, sizeof(stats) - last);
    }
    metrics_valid = generation_active.load() != 0;
    stats_mutex.unlock();
    state->execution_failed = false;
}

void SessionPrivate::begin_generation(uint64_t input_tokens)
{
    generation_input_tokens.store(input_tokens);
    generation_output_tokens.store(0);
    generation_elapsed_us.store(0);
    generation_first_token_us.store(0);
    generation_start_us.store(monotonic_time_us());
    generation_active.store(1);
    const SessionStatistics snapshot = snapshot_stats();
    stats_mutex.lock();
    metrics_base = metric_counters(snapshot, 0);
    metrics_valid = true;
    stats_mutex.unlock();
}

void SessionPrivate::finish_generation() noexcept
{
    if (generation_active.load() == 0)
        return;
    const uint64_t end_us = monotonic_time_us();
    const uint64_t start_us = generation_start_us.load();
    generation_elapsed_us.store(end_us >= start_us ? end_us - start_us : 0);
    generation_active.store(0);
}

SessionStatistics Session::statistics() const
{
    return d->snapshot_stats();
}

SessionMetrics Session::metrics() const
{
    SessionMetrics result;
    d->snapshot_stats(&result);
    const bool active = d->generation_active.load() != 0;
    const uint64_t input_tokens = d->generation_input_tokens.load();
    const uint64_t output_tokens = d->generation_output_tokens.load();
    const uint64_t start_us = d->generation_start_us.load();
    const uint64_t first_token_us = d->generation_first_token_us.load();
    uint64_t elapsed_us = d->generation_elapsed_us.load();
    if (active)
    {
        const uint64_t now_us = monotonic_time_us();
        elapsed_us = now_us >= start_us ? now_us - start_us : 0;
    }

    result.timing.active = active;
    result.timing.input_tokens = input_tokens;
    result.timing.output_tokens = output_tokens;
    result.timing.elapsed_microseconds = elapsed_us;

    uint64_t ttft_us = 0;
    if (output_tokens != 0 && first_token_us >= start_us)
    {
        ttft_us = first_token_us - start_us;
        result.timing.has_prompt_elapsed = true;
        result.timing.prompt_elapsed_microseconds = ttft_us;
        result.timing.has_ttft = true;
        result.timing.ttft_microseconds = ttft_us;
        if (input_tokens != 0 && ttft_us != 0)
        {
            result.timing.has_prompt_tokens_per_second = true;
            result.timing.prompt_tokens_per_second = static_cast<double>(input_tokens) * 1000000.0
                                                     / static_cast<double>(ttft_us);
        }
    }

    if (output_tokens != 0 && elapsed_us >= ttft_us)
    {
        const uint64_t decode_elapsed_us = elapsed_us - ttft_us;
        result.timing.has_generation_elapsed = true;
        result.timing.generation_elapsed_microseconds = decode_elapsed_us;
        if (output_tokens > 1 && decode_elapsed_us != 0)
        {
            const uint64_t decode_tokens = output_tokens - 1;
            result.timing.has_tpot = true;
            result.timing.tpot_microseconds = static_cast<double>(decode_elapsed_us) / static_cast<double>(decode_tokens);
            result.timing.has_generation_tokens_per_second = true;
            result.timing.generation_tokens_per_second = static_cast<double>(decode_tokens) * 1000000.0 / static_cast<double>(decode_elapsed_us);
            result.timing.has_decode_tokens_per_second = true;
            result.timing.decode_tokens_per_second = result.timing.generation_tokens_per_second;
        }
    }
    return result;
}

} // namespace moe
} // namespace ncnn
