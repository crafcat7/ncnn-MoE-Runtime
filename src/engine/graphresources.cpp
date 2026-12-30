#include "graphresources.h"
#include "expertbackend.h"

#include "backends/vulkan/net/memory.h"
#include "backends/vulkan/net/model.h"
#include "backends/vulkan/net/segment.h"
#include "backends/vulkan/expert/bank.h"
#include "backends/vulkan/vulkan.h"
#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/kv_alloc.h"
#include "graph/compiledmodel.h"
#include "kernels/qnk.h"
#include "storage/expertcache.h"

#if NCNN_MOE_WITH_VULKAN
#include "backends/vulkan/layer/qsalayout.h"
#include "backends/vulkan/net/workspaceplan.h"

#include <gpu.h>
#endif

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>

namespace ncnn {
namespace moe {

#if NCNN_MOE_WITH_VULKAN
// Serialize graph allocations per GPU across runtimes. Release the mutex
// before calling the driver or reclaiming KV buffers.
static Mutex graph_alloc_mutex;
static ConditionVariable graph_alloc_ready;
static std::map<uint32_t, bool> graph_alloc_busy;

static void release_graph_devices(Span<const uint32_t> devices)
{
    graph_alloc_mutex.lock();
    for (uint32_t device : devices)
        graph_alloc_busy.at(device) = false;
    graph_alloc_ready.broadcast();
    graph_alloc_mutex.unlock();
}

static GpuResourceSnapshot live_heap(const ncnn::VulkanDevice* gpu, uint32_t device)
{
    return {device, static_cast<uint64_t>(gpu->get_heap_budget()) * 1024 * 1024,
            static_cast<uint64_t>(gpu->get_heap_usage()) * 1024 * 1024};
}

static uint64_t pending_cache(const CompiledModel& model, const GpuResourcePlan& resource)
{
    const uint64_t cached = model.expert_backend ? model.expert_backend->cache_physical_bytes(resource.initial.device_index) : 0;
    return resource.expert_cache_reserve - std::min(cached, resource.expert_cache_reserve);
}

struct GraphReservation
{
    std::shared_ptr<VulkanContext> context;
    size_t index;
    uint64_t bytes;
    uint64_t limit;
    uint64_t extra;
    const GpuResourceRequest* request;
};

static Result<void> reserve_buffers(GraphResources& graph, const CompiledModel& model, const ModelGraphMemoryPlan& plan,
                                    Span<const GraphMemoryRequest> requests, uint32_t sessions,
                                    bool& allocation_started, std::vector<GpuResourcePlan>* initial)
{
    const auto& devices = initial ? *initial : model.memory_plan.gpu_devices;
    std::vector<GraphReservation> reservations;
    for (const auto& entry : requests)
    {
        const uint32_t device = entry.device_index;
        const auto& request = entry.size;
        uint64_t size = 0;
        if (!request.get_execution_size(sessions, size))
            return Error{ErrorCode::InvalidArgument, "GPU graph memory size overflows"};
        if (!size)
            continue;
        auto resource = std::find_if(devices.begin(), devices.end(), [&](const GpuResourcePlan& plan) {
            return plan.initial.device_index == device;
        });
        if (resource == devices.end())
            return Error{ErrorCode::InternalError, "GPU graph device is missing from the resource plan"};
        auto context = initial ? VulkanContext::acquire(device, model.vulkan_runtime, model.opt.optimization_flags)
                               : VulkanContext::find(device, model.vulkan_runtime, model.opt.optimization_flags);
        // Charge the whole session to the heap, but back QSA only once.
        const auto kv = plan.kv_state.find(device);
        const uint64_t state = kv != plan.kv_state.end() && context && context->kv_allocator() ? kv->second : 0;
        if (state > request.session_state_size)
            return Error{ErrorCode::InvalidArgument, "KV storage exceeds the GPU session plan"};
        const uint64_t kv_bytes = state * sessions;
        size -= kv_bytes;
        VkGraphGrowth growth;
        if (!context || !context->blob_allocator()->get_growth(size, growth))
            return Error{ErrorCode::InternalError, "cannot query GPU graph allocation on device " + std::to_string(device)};
        const bool fits_graph = !initial && size <= growth.reserved_bytes;
        uint64_t kv_extra = kv_bytes;
        if (!initial && kv_bytes)
        {
            // A QSA layer keeps its old allocation through commit. Credit
            // only live bytes from the previous plan, less one such layer.
            const auto old = graph.plan.kv_state.find(device);
            if (old != graph.plan.kv_state.end() && sessions == 1)
            {
                const uint64_t live = std::min(old->second, context->kv_allocator()->usage().live_bytes);
                uint64_t overlap = 0;
                if (state > old->second && live)
                {
                    for (const auto& layer : model.net.layer_plans)
                    {
                        if (layer.vulkan_device_index != device || !has_flag(layer.attention.flags, AttentionBlockQsa))
                            continue;
                        auto bytes = vulkan_layer_bytes(model, layer, false, 1, graph.plan.context_tokens, 1);
                        if (!bytes) return bytes.error();
                        overlap = std::max(overlap, bytes.value());
                    }
                }
                kv_extra -= std::min(kv_bytes, live - std::min(live, overlap));
            }
        }
        if (fits_graph && !kv_extra)
            continue;
        const uint64_t required = saturating_add_u64(kv_bytes, std::max(size, growth.required_bytes - growth.preparation_bytes));
        const uint64_t growth_bytes = growth.required_bytes - std::min(growth.current_bytes, growth.required_bytes);
        const uint64_t extra = saturating_add_u64(kv_extra, growth_bytes);
        GpuExecutionBudget budget{};
        const auto check_budget = [&]() {
            return resource->get_budget(live_heap(context->device(), device), 0, pending_cache(model, *resource), budget)
                   && required <= budget.total && extra <= budget.additional;
        };
        // Only real releases can create live headroom. A cache quota or a
        // borrowed entry cannot be counted as free memory.
        bool fits_budget = check_budget();
        if (!fits_budget && required <= budget.total && extra > budget.additional && context->kv_allocator()
            && context->kv_allocator()->reclaim(extra - budget.additional))
            fits_budget = check_budget();
        if (!fits_budget)
            return Error{ErrorCode::InvalidArgument, "GPU graph budget exceeded on device " + std::to_string(device)
                                                         + " (required=" + std::to_string(required) + ", available=" + std::to_string(budget.total)
                                                         + ", additional=" + std::to_string(extra) + ", live_available=" + std::to_string(budget.additional) + ")"};
        if (fits_graph)
            continue;
        // An execution may borrow an empty block before reserve. Bound
        // both the resulting total and the extra backing needed during growth.
        const uint64_t limit = std::min(saturating_add_u64(budget.total - kv_bytes, growth.preparation_bytes),
                                        saturating_add_u64(growth.current_bytes, std::min(growth.new_block_bytes, budget.additional - kv_extra)));
        reservations.push_back({std::move(context), static_cast<size_t>(resource - devices.begin()), size, limit, growth_bytes, &request});
    }
    if (reservations.empty())
        return {};
    if (initial)
        graph.contexts.reserve(reservations.size());
    allocation_started = true;

    // Update the plan only after all devices succeed. The next reservation
    // accounts for any buffers allocated before a failure.
    for (auto& item : reservations)
    {
        auto* pool = item.context->blob_allocator();
        auto* kv = item.context->kv_allocator();
        uint64_t* committed = initial ? &item.bytes : nullptr;
        bool ok = pool->reserve(item.bytes, item.limit, committed);
        if (!ok && kv && item.extra && kv->reclaim(item.extra))
            ok = pool->reserve(item.bytes, item.limit, committed);
        if (!ok)
            return Error{ErrorCode::InternalError, "Vulkan graph reservation failed for device "
                                                       + std::to_string(devices[item.index].initial.device_index) + " (" + std::to_string(item.bytes) + " bytes)"};
    }
    if (initial)
    {
        for (auto& item : reservations)
        {
            auto& resource = (*initial)[item.index];
            resource.allocated_execution_size = item.bytes;
            resource.reserved.session_state_size = item.request->session_state_size;
            resource.reserved.workspace_size = item.request->workspace_size;
            resource.num_sessions = sessions;
            graph.contexts.push_back(std::move(item.context));
        }
    }
    return {};
}
#endif

Result<void> GraphResources::reserve(const CompiledModel& model, const ModelGraphMemoryPlan& next,
                                     bool& allocation_started, std::vector<GpuResourcePlan>* initial)
{
    const uint32_t sessions = std::max({1u, model.opt.num_concurrent_sessions, next.sequence_count});
    auto& requests = scratch.requests;
    next.requests(sessions, requests);
    if (requests.empty())
        return {};
#if NCNN_MOE_WITH_VULKAN
    // Lock devices in the same order even when the default GPU is named twice.
    uint32_t local;
    std::vector<uint32_t> storage;
    if (requests.size() > 1)
        storage.resize(requests.size());
    Span<uint32_t> devices(storage.empty() ? &local : storage.data(), requests.size());
    size_t i = 0;
    for (const auto& request : requests)
        devices[i++] = request.device_index == automatic_vulkan_device_index ? get_default_gpu_index() : request.device_index;
    std::sort(devices.begin(), devices.end());
    devices = devices.first(std::unique(devices.begin(), devices.end()) - devices.begin());

    graph_alloc_mutex.lock();
    try
    {
        // Allocate all map entries before marking any device busy.
        for (uint32_t device : devices)
            (void)graph_alloc_busy[device];
    }
    catch (...)
    {
        graph_alloc_mutex.unlock();
        throw;
    }
    for (uint32_t device : devices)
    {
        bool& busy = graph_alloc_busy.at(device);
        while (busy)
            graph_alloc_ready.wait(graph_alloc_mutex);
        busy = true;
    }
    graph_alloc_mutex.unlock();

    Result<void> ret;
    try
    {
        ret = reserve_buffers(*this, model, next, requests, sessions, allocation_started, initial);
    }
    catch (...)
    {
        release_graph_devices(devices);
        throw;
    }
    release_graph_devices(devices);
    return ret;
#else
    return Error{ErrorCode::UnsupportedModel, "Vulkan support is disabled in this build"};
#endif
}

static Result<void> prepare_graph(CompiledModel& model,
                                  uint32_t prefill_rows,
                                  ModelGraphMemoryPlan&& plan, GraphMemoryScratch&& scratch)
{
    const uint32_t sessions = std::max(1u, model.opt.num_concurrent_sessions);
    if (prefill_rows == 0 || plan.prefill_rows != prefill_rows || plan.sequence_count != sessions)
        return Error{ErrorCode::InvalidArgument, "GPU graph memory plan does not match the requested shape"};
    auto resources = std::make_shared<GraphResources>();
    resources->scratch = std::move(scratch);
    bool allocation_started = false;
    auto ret = resources->reserve(model, plan, allocation_started, &model.memory_plan.gpu_devices);
    if (!ret)
        return ret.error();
    resources->plan = std::move(plan);
    resources->generation = 1;
    resources->resident_submission_rows.store(static_cast<int32_t>(model.resident_submission_rows));
    model.graph_resources = std::move(resources);
    return {};
}

Result<void> prepare_graph(CompiledModel& model, uint32_t prefill_rows)
{
    const uint32_t rows = std::max(1u, prefill_rows);
    const uint32_t sessions = std::max(1u, model.opt.num_concurrent_sessions);
    // Keep the initial bank admission independent of the first text request.
    // A later prompt can grow just the last-row projection.
    const bool full = model.gated_residual_chain && !has_flag(model.opt.optimization_flags, OptimizationVulkanPackedSubmission);
    GraphMemoryScratch scratch;
    auto plan = plan_model_graph_memory(model, rows, sessions, 0, 0, full ? PrefillMode::AllLogits : PrefillMode::LastLogits,
                                        nullptr, &scratch);
    if (!plan)
        return plan.error();
    return prepare_graph(model, rows, std::move(plan).value(), std::move(scratch));
}

#if NCNN_MOE_WITH_VULKAN
static bool bank_chain_supported(const CompiledModel& model)
{
    const size_t layers = model.net.layer_plans.size();
    if (!uses_vulkan(model.opt.hybrid_mode) || !model.gpu_head || layers == 0
        || model.gpu_segments.size() != layers
        || !model.speculative.net.layer_plans.empty() || has_flag(model.opt.flags, OptionRouterPrediction)
        || has_flag(model.opt.flags, OptionDisableGpuExpertExecution)) return false;
    const auto& context = model.gpu_head->context();
    if (!context || model.net.head_backend != ExecutionBackend::Vulkan)
        return false;

    for (size_t i = 0; i < layers; ++i)
    {
        const auto& plan = model.net.layer_plans[i];
        const auto& segment = model.gpu_segments[i];
        if (!segment || segment->context() != context || plan.attention_backend != ExecutionBackend::Vulkan)
            return false;
        if (plan.dense_ffn.down_weight != invalid_tensor_handle)
        {
            if (plan.dense_backend != ExecutionBackend::Vulkan || plan.moe.parallel_ffn)
                return false;
            continue;
        }
        const auto& moe = plan.moe;
        if (!moe.top_k || moe.top_k > 64 || moe.top_k > moe.experts.size()
            || plan.expert_backend != ExecutionBackend::Vulkan
            || (moe.has_shared_expert && plan.shared_backend != ExecutionBackend::Vulkan))
            return false;
    }
    return true;
}

static ExpertBankWeights_vulkan bank_expert_weights(const CompiledModel& model, const ExpertPlan& expert)
{
    const auto tensor = [&](TensorHandle handle) -> const TensorData* {
        return handle == invalid_tensor_handle ? nullptr : &model.weights.at(handle);
    };
    ExpertBankWeights_vulkan result;
    const TensorHandle primary = ffn_gate_weight(expert);
    const TensorHandle separate_up = ffn_up_weight(expert);
    result.gate_up = tensor(primary);
    result.gate_up_bias = tensor(ffn_gate_bias(expert));
    result.up = tensor(separate_up);
    result.up_bias = separate_up == invalid_tensor_handle ? nullptr : tensor(expert.up_bias);
    result.down = tensor(expert.down_weight);
    result.down_bias = tensor(expert.down_bias);
    result.layout = expert.layout;
    result.activation = expert.activation;
    result.activation_limit = expert.activation_limit;
    return result;
}

static bool deferred_bank_weight(const TensorData* tensor)
{
    if (!tensor)
        return false;
    if (is_deferred_f32_bf16(*tensor))
        return true;
    if (tensor->mxfp4_file_storage && is_qnk_dtype(tensor->dtype)
        && tensor->qnk_values().size()
               != qnk_storage_bytes(tensor->dtype, tensor->shape[0], tensor->shape[1]))
        return true;
    return tensor->dtype == DType::MxFp4
           && (tensor->mxfp4_blocks.size() != tensor->element_count() / 2
               || tensor->mxfp4_scales.size() != tensor->element_count() / 32);
}

struct BankLoader
{
    const CompiledModel& model;
    const CompiledLayerPlan& layer;
    ExpertCache* cache;
    ExpertCacheLease gate;
    ExpertCacheLease up;
};

static Result<ExpertBankWeights_vulkan> load_bank_expert(uint32_t id, void* userdata)
{
    auto& loader = *static_cast<BankLoader*>(userdata);
    const ExpertPlan& expert = loader.layer.moe.experts.at(id);
    ExpertBankWeights_vulkan weights = bank_expert_weights(loader.model, expert);
    if (!loader.cache)
        return weights;

    // Packing finishes before the next load. Release the previous leases first.
    loader.gate = {};
    loader.up = {};
    if (!deferred_bank_weight(weights.gate_up) && !deferred_bank_weight(weights.up)
        && !deferred_bank_weight(weights.down))
        return weights;

    auto gate = loader.cache->acquire_pair(*weights.gate_up, *weights.down);
    if (!gate)
        return gate.error();
    loader.gate = std::move(gate).value();
    if (weights.up)
    {
        auto up = loader.cache->acquire_pair(*weights.up, *weights.down);
        if (!up)
            return up.error();
        loader.up = std::move(up).value();
        weights.up = loader.up.gate_up.get();
    }
    weights.gate_up = loader.gate.gate_up.get();
    weights.down = loader.gate.down.get();
    return weights;
}

#endif

Result<void> prepare_expert_banks(CompiledModel& model, uint32_t prefill_rows, uint64_t expert_budget)
{
    if (!model.gpu_expert_banks.empty())
        return Error{ErrorCode::InvalidArgument, "resident Expert banks have already been prepared"};
#if NCNN_MOE_WITH_VULKAN
    const bool residual = model.gated_residual_chain;
    const bool shared = residual && !expert_budget && !model.expert_backend;
    if (shared && !has_flag(model.opt.optimization_flags, OptimizationVulkanQnK))
        return {};
    if (!residual && !bank_chain_supported(model))
        return prepare_graph(model, prefill_rows);

    if (model.net.layer_plans.empty() || has_flag(model.opt.flags, OptionDisableGpuExpertExecution))
        return {};
    const uint32_t device = model.net.layer_plans.front().vulkan_device_index;
    const auto context = residual ? VulkanContext::acquire(device, model.vulkan_runtime, model.opt.optimization_flags)
                                  : model.gpu_head->context();
    if (!context)
        return {};
    uint64_t total = 0, lease_capacity = 0;
    std::vector<ExpertBankPlan_vulkan> candidates;
    candidates.reserve(model.net.layer_plans.size());
    std::vector<ExpertBankWeights_vulkan> experts;
    bool supported = true;
    for (const CompiledLayerPlan& layer : model.net.layer_plans)
    {
        if (layer.vulkan_device_index != device)
        {
            supported = false;
            break;
        }
        if (layer.dense_ffn.down_weight != invalid_tensor_handle || layer.moe.experts.empty())
        {
            if (shared) return {};
            candidates.emplace_back();
            continue;
        }
        experts.clear();
        experts.reserve(layer.moe.experts.size());
        for (const ExpertPlan& expert : layer.moe.experts)
        {
            experts.push_back(bank_expert_weights(model, expert));
            const auto& weights = experts.back();
            if (shared && (expert.cache_key.empty() || weights.gate_up_bias || weights.up_bias || weights.down_bias))
                return {};
            if (!deferred_bank_weight(weights.gate_up) && !deferred_bank_weight(weights.up)
                && !deferred_bank_weight(weights.down))
                continue;
            if (!weights.gate_up || !weights.down || !weights.gate_up->mxfp4_file_storage
                || !weights.down->mxfp4_file_storage || (weights.up && !weights.up->mxfp4_file_storage))
            {
                supported = false;
                break;
            }
            uint64_t elements = 0;
            for (const TensorData* matrix : {weights.gate_up, weights.up, weights.down})
                if (matrix)
                {
                    if (matrix->element_count() > (UINT64_MAX - elements))
                        return Error{ErrorCode::InvalidModel, "resident Expert loading size overflows"};
                    elements += matrix->element_count();
                }
            if (elements > UINT64_MAX / (2 * sizeof(float)))
                return Error{ErrorCode::InvalidModel, "resident Expert loading size overflows"};
            // Sequential loading holds the gate/down and up/down leases together.
            lease_capacity = std::max(lease_capacity, elements * (2 * sizeof(float)));
        }
        if (!supported)
            break;
        auto plan = ExpertBank_vulkan::plan(experts, context);
        if (!plan)
        {
            if (plan.error().code != ErrorCode::UnsupportedModel) return plan.error();
            supported = false;
            break;
        }
        if (shared && (!is_qnk_dtype(plan.value().dtype) || !is_qnk_dtype(plan.value().down_dtype) || qnk_uses_iq_grid(plan.value().dtype) || qnk_uses_iq_grid(plan.value().down_dtype)))
            return {};
        if (plan.value().input_columns != model.descriptor.hidden_size || plan.value().output_columns != model.descriptor.hidden_size)
        {
            supported = false;
            break;
        }
        if (plan.value().physical_size > UINT64_MAX - total)
            return Error{ErrorCode::InvalidModel, "resident Expert bank physical size overflows"};
        total += plan.value().physical_size;
        candidates.emplace_back(std::move(plan).value());
    }
    if (!supported)
        return residual ? Result<void>() : prepare_graph(model, prefill_rows);

    auto& devices = model.memory_plan.gpu_devices;
    const auto resource = std::find_if(devices.begin(), devices.end(), [device](const GpuResourcePlan& plan) {
        return plan.initial.device_index == device;
    });
    if (resource == devices.end())
        return residual ? Result<void>() : prepare_graph(model, prefill_rows);

    GpuResourcePlan trial = *resource;
    if (shared)
    {
        // A single session can count half the automatic cache margin toward the
        // workspace headroom. Concurrent prompts keep both margins.
        const auto live = live_heap(context->device(), device);
        const uint64_t available = trial.cache_capacity(live);
        const uint64_t target = gpu_cache_target(available);
        const uint64_t capacity = trial.num_sessions == 1 ? target + (available - target) / 2 : target;
        const uint64_t headroom = UINT64_C(512) * 1024 * 1024;
        uint64_t tail = 0;
        while (!candidates.empty())
        {
            const uint64_t reserve = std::max(trial.expert_cache_reserve, tail - tail / 4);
            if (total <= capacity && reserve <= capacity - total && headroom <= capacity - total - reserve)
                break;
            const uint64_t bytes = candidates.back().physical_size;
            total -= bytes;
            tail += bytes;
            // A last-token prompt skips most of the final routed FFN.
            // Credit only a quarter of those cold weights so a longer
            // prompt can grow its workspace without flushing the cache.
            if (trial.num_sessions == 1 && candidates.size() == model.net.layer_plans.size())
            {
                const uint32_t count = candidates.back().expert_count;
                const uint32_t top_k = model.net.layer_plans.back().moe.top_k;
                if (top_k && top_k < count)
                    tail -= bytes / count * (count - top_k) / 4;
            }
            candidates.pop_back();
        }
        if (candidates.empty() || !trial.check_budget(live, {total, 0, 0}))
            return {};
    }
    else if (residual)
    {
        // A gated residual chain runs on one GPU and keeps its fallback cache.
        const uint64_t cache = model.opt.expert_gpu_cache_size;
        const uint64_t victim = model.opt.expert_gpu_victim_cache_size;
        const uint64_t quota = saturating_add_u64(cache, victim);
        if (!total || (expert_budget && (quota >= expert_budget || total > expert_budget - quota)))
            return {};

        trial.expert_cache_reserve = std::max(trial.expert_cache_reserve, saturating_add_u64(gpu_cache_limit(cache), victim));
        const auto live = live_heap(context->device(), device);
        const uint64_t available = trial.remaining_capacity(live, pending_cache(model, trial));
        if (total > (expert_budget ? available : gpu_cache_target(available)))
            return {};
    }

    auto& plans = model.gpu_expert_bank_plans;
    plans.swap(candidates);
    VkWorkspacePlans layouts;
    if (!residual)
    {
        const uint32_t rows = std::max(1u, prefill_rows);
        const uint32_t sessions = std::max(1u, model.opt.num_concurrent_sessions);
        const uint64_t max_workspace = UINT64_C(512) * 1024 * 1024;
        model.resident_bank_layers = static_cast<uint32_t>(plans.size());
        uint32_t group = std::min(32u, model.resident_bank_layers);
        trial.num_sessions = sessions;
        trial.expert_cache_reserve = 0;

        // Reduce the submission group before moving layers to the streaming cache.
        uint64_t tail = 0;
        bool selected = false;
        GraphMemoryScratch scratch;
        while (model.resident_bank_layers)
        {
            model.resident_submission_rows = rows <= UINT32_MAX / group ? rows * group : rows;
            auto graph = plan_model_graph_memory(model, rows, sessions, 0, 0, PrefillMode::LastLogits, &layouts, &scratch);
            if (!graph)
            {
                if (group == 1)
                    return graph.error();
                group /= 2;
                continue;
            }

            auto& requests = scratch.requests;
            graph.value().requests(sessions, requests);
            const auto request = std::find_if(requests.begin(), requests.end(), [&](const GraphMemoryRequest& entry) {
                return entry.device_index == device;
            });
            uint64_t execution = 0;
            if (request == requests.end() || !request->size.get_execution_size(sessions, execution))
                break;

            trial.reserved.session_state_size = request->size.session_state_size;
            trial.reserved.workspace_size = request->size.workspace_size;
            const auto live = live_heap(context->device(), device);
            const uint64_t available = trial.remaining_capacity(live, 0);
            const uint64_t capacity = expert_budget ? std::min(available, expert_budget) : gpu_cache_target(available);
            const auto& packed = graph.value().packed;
            const bool fits_packed = !packed.fixed_bytes || saturating_add_u64(packed.fixed_bytes, packed.dynamic_bytes) <= packed.fallback_bytes;
            // A dense chain can have zero bank bytes even when its workspace exceeds the heap.
            const bool fits_bank = total ? total <= capacity : trial.check_budget(live, {});
            if (group > 1 && (!fits_packed || execution > max_workspace || !fits_bank))
            {
                group /= 2;
                continue;
            }

            if (total <= capacity && tail <= capacity - total)
            {
                trial.expert_cache_reserve = tail && expert_budget ? expert_budget - total : tail;
                if (!trial.check_budget(live, {total, 0, 0}))
                    break;

                // Allocation failures after selection are terminal.
                *resource = trial;
                auto prepared = prepare_graph(model, rows, std::move(graph).value(), std::move(scratch));
                if (!prepared)
                    return prepared.error();
                if (!resource->check_budget(live_heap(context->device(), device), {total, 0, 0}))
                    return Error{ErrorCode::InvalidArgument, "selected resident Expert banks exceed the live GPU budget after graph reservation"};
                selected = true;
                break;
            }

            // Tail layers share a cache. Replan the graph once the shorter
            // prefix fits, since its workspace and packing may change.
            do
            {
                const uint32_t i = model.resident_bank_layers - 1;
                const uint64_t size = plans[i].physical_size;
                const uint64_t reserve = size ? gpu_expert_layer_reserve(model, model.net.layer_plans[i]) : 0;
                if (!reserve)
                {
                    model.resident_bank_layers = 0;
                    break;
                }
                tail = std::max(tail, reserve);
                total -= size;
                plans[i] = ExpertBankPlan_vulkan{};
                --model.resident_bank_layers;
            } while (model.resident_bank_layers && (total > capacity || tail > capacity - total));
        }
        if (!selected)
        {
            plans.clear();
            model.resident_bank_layers = 0;
            model.resident_submission_rows = 0;
            return prepare_graph(model, prefill_rows);
        }
    }

    std::unique_ptr<ExpertCache> cache;
    if (lease_capacity)
        cache.reset(new ExpertCache(lease_capacity, 1, {}, model.opt.expert_io_mode));
    std::vector<std::shared_ptr<ExpertBank_vulkan>> banks(plans.size());
    uint64_t physical = 0;
    for (size_t i = 0; i < plans.size(); ++i)
    {
        if (!plans[i].physical_size)
            continue;
        BankLoader load = {model, model.net.layer_plans[i], cache.get(), {}, {}};
        auto bank = ExpertBank_vulkan::create(plans[i], context, load_bank_expert, &load, shared);
        if (!bank)
            return Error{bank.error().code, "resident Expert bank layer " + std::to_string(i) + ": " + bank.error().message};
        if (bank.value()->physical_size() > UINT64_MAX - physical)
            return Error{ErrorCode::InvalidModel, "resident Expert bank physical size overflows"};
        physical += bank.value()->physical_size();
        banks[i] = std::move(bank).value();
    }
    if (physical != total)
        return Error{ErrorCode::InternalError, "selected resident Expert bank allocation does not match its admitted size"};
    resource->commit({physical, 0, 0});
    model.gpu_expert_banks = std::move(banks);
    model.gpu_expert_bank_size = physical;
    if (shared)
        model.resident_bank_layers = static_cast<uint32_t>(plans.size());
    if (!residual)
    {
        if (!model.gpu_head->prepare_resident(model, std::move(layouts)))
            return Error{ErrorCode::InvalidModel, "incompatible resident graph segment or Expert bank"};
        model.expert_backend.reset();
        model.expert_cache.reset();
        model.opt.expert_gpu_cache_size = model.opt.expert_gpu_victim_cache_size = 0;
    }
    return {};
#else
    (void)expert_budget;
    return prepare_graph(model, prefill_rows);
#endif
}

uint32_t CompiledModel::submission_rows() const noexcept
{
    // A copied model can narrow the limit of the shared arena.
    const uint32_t live = graph_resources ? static_cast<uint32_t>(graph_resources->resident_submission_rows.load()) : 0;
    if (!live)
        return resident_submission_rows;
    return resident_submission_rows ? std::min(live, resident_submission_rows) : live;
}

static Result<ModelGraphMemoryPlan> grow_graph(const CompiledModel& model, GraphResources& resources,
                                               uint32_t rows, uint32_t context_tokens, uint32_t sequence_count,
                                               uint32_t& submission_rows, bool& allocation_started, PrefillMode prefill)
{
    // Grow context capacity from the current row count. Using a previous
    // prefill peak here would overestimate long-context decode memory.
    uint32_t capacity = rows;
#if NCNN_MOE_WITH_VULKAN
    if (rows < context_tokens && !resources.plan.kv_state.empty())
        capacity = std::max(rows, QsaCacheLayout::capacity_for(context_tokens));
#endif
    while (capacity < context_tokens)
    {
        if (capacity > std::numeric_limits<uint32_t>::max() / 2)
        {
            capacity = context_tokens;
            break;
        }
        capacity *= 2;
    }
    const uint32_t sessions = std::max(sequence_count, resources.plan.sequence_count);
    submission_rows = model.submission_rows();
    for (;;)
    {
        auto plan = plan_model_graph_memory(model, rows, sessions, capacity, submission_rows, prefill, nullptr, &resources.scratch);
        if (!plan)
            return plan.error();

        // Published outputs can outlive a replan with fewer rows.
        ModelGraphMemoryPlan& next = plan.value();
        next.host_output_slot_size = std::max(next.host_output_slot_size, resources.plan.host_output_slot_size);
        next.host_output_workspace_size = std::max(next.host_output_workspace_size, resources.plan.host_output_workspace_size);
        auto ret = resources.reserve(model, next, allocation_started);
        if (ret)
            return plan;
        if (submission_rows > rows)
        {
            submission_rows = std::max(rows, submission_rows / 2);
            continue;
        }
        return Error{ret.error().code,
                     ret.error().message
                         + " (rows=" + std::to_string(rows)
                         + ", context=" + std::to_string(capacity)
                         + ", submission_rows=" + std::to_string(submission_rows) + ")"};
    }
}

Result<uint64_t> reserve_graph(const CompiledModel& model, uint64_t rows, uint64_t context_tokens, uint32_t sequence_count, PrefillMode prefill)
{
    // Direct compiler clients may manage their own allocations.
    if (!model.graph_resources)
        return uint64_t{0};
    if (rows > UINT32_MAX || context_tokens > UINT32_MAX)
        return Error{ErrorCode::InvalidArgument, "GPU graph shape exceeds 32-bit dimensions"};

    // Host-only plans never grow after publication.
    GraphResources& resources = *model.graph_resources;
    if (model.memory_plan.gpu_devices.empty())
        return resources.plan.host_output_slot_size;

    resources.mutex.lock();
    while (resources.growing)
        resources.ready.wait(resources.mutex);

    const auto& current = resources.plan;
    const bool logits_fit = !current.packed.logits_rows || prefill == PrefillMode::LastLogits
                            || ((model.gated_residual_chain || prefill == PrefillMode::AllLogits) && rows <= current.packed.logits_rows);
    const bool context_fit = context_tokens <= current.context_tokens
                             || (rows == 1 && prefill != PrefillMode::Unpacked && context_tokens <= current.decode_tokens);
    if (logits_fit && context_fit && current.prefill_rows && rows <= current.prefill_rows && sequence_count <= current.sequence_count)
    {
        const uint64_t slot_size = current.host_output_slot_size;
        resources.mutex.unlock();
        return slot_size;
    }

    // Keep the old plan readable while one thread grows the device buffers.
    resources.growing = true;
    resources.mutex.unlock();
    bool allocation_started = false;
    uint32_t submission_rows = 0;
    Result<ModelGraphMemoryPlan> plan = ModelGraphMemoryPlan{};
    std::string reason;
    try
    {
        plan = grow_graph(model, resources, std::max(1u, static_cast<uint32_t>(rows)),
                          static_cast<uint32_t>(context_tokens), sequence_count, submission_rows, allocation_started, prefill);
        if (!plan)
            reason = plan.error().message;
    }
    catch (...)
    {
        resources.mutex.lock();
        if (allocation_started)
            resources.plan.prefill_rows = 0;
        resources.growing = false;
        resources.ready.broadcast();
        resources.mutex.unlock();
        throw;
    }
    resources.mutex.lock();
    if (plan)
    {
        resources.plan = std::move(plan).value();
        resources.resident_submission_rows.store(static_cast<int32_t>(submission_rows));
        ++resources.generation;
    }
    else
    {
        ++resources.rejections;
        resources.last_rejection.swap(reason);
        // Preflight rejection leaves the current shape usable. A failed
        // allocation may already have trimmed or replaced its backing.
        if (allocation_started)
            resources.plan.prefill_rows = 0;
    }
    const uint64_t slot_size = resources.plan.host_output_slot_size;
    resources.growing = false;
    resources.ready.broadcast();
    resources.mutex.unlock();
    if (plan)
        return slot_size;
    return plan.error();
}

Result<size_t> reserve_prefill(const CompiledModel& model, size_t rows, uint64_t context_tokens,
                               PrefillMode prefill, uint64_t* host_slot)
{
    rows = std::max<size_t>(1, rows);
    if (model.graph_resources && context_tokens > UINT32_MAX)
        return Error{ErrorCode::InvalidArgument, "GPU graph context exceeds 32-bit dimensions"};

    // The KV cache must cover the full prompt even when the chunk shrinks.
    for (;;)
    {
        auto ret = reserve_graph(model, rows, context_tokens, 1, prefill);
        if (ret)
        {
            if (host_slot)
                *host_slot = ret.value();
            return rows;
        }
        if (rows == 1)
            return ret.error();

        rows /= 2;
    }
}

} // namespace moe
} // namespace ncnn
