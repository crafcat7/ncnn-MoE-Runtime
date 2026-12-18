#include "graphresources.h"
#include "expertbackend.h"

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

static void release_graph_devices(const std::vector<uint32_t>& devices)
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

static bool bank_fits(const CompiledModel& model, GpuResourceSnapshot live, uint64_t bytes)
{
    for (const auto& resource : model.memory_plan.gpu_devices)
    {
        if (resource.initial.device_index != live.device_index)
            continue;
        GpuExecutionBudget budget{};
        return resource.get_budget(live, bytes, pending_cache(model, resource), budget)
               && resource.allocated_execution_size <= budget.total;
    }
    return false;
}

struct GraphReservation
{
    std::shared_ptr<VulkanContext> context;
    size_t index;
    uint64_t bytes;
    uint64_t limit;
    const GpuResourceRequest* request;
};

static Result<void> reserve_buffers(GraphResources& graph, const CompiledModel& model,
                                    const std::map<uint32_t, GpuResourceRequest>& requests, uint32_t sessions,
                                    bool& allocation_started, std::vector<GpuResourcePlan>* initial)
{
    const auto& devices = initial ? *initial : model.memory_plan.gpu_devices;
    std::vector<GraphReservation> reservations;
    reservations.reserve(requests.size());
    for (const auto& entry : requests)
    {
        const uint32_t device = entry.first;
        const auto& request = entry.second;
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
        VkGraphGrowth growth;
        if (!context || !context->blob_allocator()->get_growth(size, growth))
            return Error{ErrorCode::InternalError, "cannot query GPU graph allocation on device " + std::to_string(device)};
        if (!initial && size <= growth.reserved_bytes)
            continue;
        const uint64_t required = std::max(size, growth.required_bytes - growth.preparation_bytes);
        const uint64_t extra = growth.required_bytes - std::min(growth.current_bytes, growth.required_bytes);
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
        // An execution may borrow an empty block before reserve. Bound
        // both the resulting total and the extra backing needed during growth.
        const uint64_t limit = std::min(saturating_add_u64(budget.total, growth.preparation_bytes),
                                        saturating_add_u64(growth.current_bytes, std::min(growth.new_block_bytes, budget.additional)));
        reservations.push_back({std::move(context), static_cast<size_t>(resource - devices.begin()), size, limit, &request});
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
        if (!ok && kv && kv->reclaim(item.bytes))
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
    const auto requests = next.requests(sessions);
    if (requests.empty())
        return {};
#if NCNN_MOE_WITH_VULKAN
    // Lock devices in the same order even when the default GPU is named twice.
    std::vector<uint32_t> devices;
    devices.reserve(requests.size());
    for (const auto& request : requests)
        devices.push_back(request.first == automatic_vulkan_device_index ? get_default_gpu_index() : request.first);
    std::sort(devices.begin(), devices.end());
    devices.erase(std::unique(devices.begin(), devices.end()), devices.end());

    graph_alloc_mutex.lock();
    try
    {
        // Allocate all map entries before marking any device busy.
        for (uint32_t device : devices)
            graph_alloc_busy.emplace(device, false);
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
        ret = reserve_buffers(*this, model, requests, sessions, allocation_started, initial);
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
                                  ModelGraphMemoryPlan&& plan)
{
    const uint32_t sessions = std::max(1u, model.opt.num_concurrent_sessions);
    if (prefill_rows == 0 || plan.prefill_rows != prefill_rows || plan.sequence_count != sessions)
        return Error{ErrorCode::InvalidArgument, "GPU graph memory plan does not match the requested shape"};
    auto resources = std::make_shared<GraphResources>();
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
    auto plan = plan_model_graph_memory(model, rows, sessions);
    if (!plan)
        return plan.error();
    return prepare_graph(model, rows, std::move(plan).value());
}

#if NCNN_MOE_WITH_VULKAN
static bool bank_chain_supported(const CompiledModel& model)
{
    const size_t layers = model.net.layer_plans.size();
    if (!uses_vulkan(model.opt.hybrid_mode) || !model.gpu_head || layers == 0
        || model.gpu_segments.size() != layers || model.speculative.enabled()
        || !model.speculative.net.layers.empty() || has_flag(model.opt.flags, OptionRouterPrediction)
        || has_flag(model.opt.flags, OptionDisableGpuExpertExecution)) return false;
    const auto context = model.gpu_head ? model.gpu_head->context() : nullptr;
    if (!context || std::any_of(model.gpu_segments.begin(), model.gpu_segments.end(), [&](const std::shared_ptr<GpuSegment_vulkan>& segment) {
            return !segment || segment->context() != context;
        })) return false;
    // The bank executor bypasses exactly this scheduled chain. Any additional
    // host consumer or a different ordering keeps explicit GPU streaming.
    size_t position = 0;
    const auto next = [&](LayerKind type, size_t layer, bool gpu) {
        if (position >= model.net.order.size()) return false;
        const Layer& node = model.net.layers[model.net.order[position]];
        const bool ok = node.kind == type && (layer >= layers || node.plan_index == layer)
                        && (!gpu || node.backend == ExecutionBackend::Vulkan);
        if (!ok) return false;
        ++position;
        return true;
    };
    if (!next(LayerKind::TokenEmbedding, layers, false)) return false;
    for (size_t layer = 0; layer < layers; ++layer)
    {
        const CompiledLayerPlan& plan = model.net.layer_plans[layer];
        if (plan.dense_ffn.down_weight != invalid_tensor_handle)
        {
            if (!next(LayerKind::Attention, layer, true)
                || !next(LayerKind::DenseFfn, layer, true)) return false;
            continue;
        }
        const MoeBlockPlan& moe = plan.moe;
        if (moe.experts.empty() || moe.top_k == 0 || moe.top_k > 64 || moe.top_k > moe.experts.size()
            || !next(LayerKind::Attention, layer, true)
            || !next(LayerKind::Router, layer, true)
            || !next(LayerKind::ExpertDispatch, layer, false)
            || !next(LayerKind::ExpertGroup, layer, true)
            || (moe.has_shared_expert && !next(LayerKind::SharedExpertGroup, layer, true))
            || !next(LayerKind::Combine, layer, true)) return false;
    }
    return next(LayerKind::FinalNorm, layers, true) && next(LayerKind::LmHead, layers, true)
           && position == model.net.order.size();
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
    auto valid = model.net.validate_order();
    if (!valid) return valid.error();
    const bool residual = model.gated_residual_chain;
    if (residual || bank_chain_supported(model))
    {
        if (model.net.layer_plans.empty() || has_flag(model.opt.flags, OptionDisableGpuExpertExecution))
            return {};
        const uint32_t device = model.net.layer_plans.front().vulkan_device_index;
        const auto context = residual ? VulkanContext::acquire(device, model.vulkan_runtime, model.opt.optimization_flags)
                                      : model.gpu_head->context();
        if (!context)
            return {};
        uint64_t total = 0, lease_capacity = 0;
        std::vector<ExpertBankPlan_vulkan> plans;
        plans.reserve(model.net.layer_plans.size());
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
                plans.emplace_back();
                continue;
            }
            experts.clear();
            experts.reserve(layer.moe.experts.size());
            for (const ExpertPlan& expert : layer.moe.experts)
            {
                experts.push_back(bank_expert_weights(model, expert));
                const auto& weights = experts.back();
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
            if (plan.value().input_columns != model.descriptor.hidden_size || plan.value().output_columns != model.descriptor.hidden_size)
            {
                supported = false;
                break;
            }
            if (plan.value().physical_size > UINT64_MAX - total)
                return Error{ErrorCode::InvalidModel, "resident Expert bank physical size overflows"};
            total += plan.value().physical_size;
            plans.emplace_back(std::move(plan).value());
        }
        const bool fits_budget = supported && (expert_budget == 0 || total <= expert_budget);
        if (residual)
        {
            // The streaming cache is already configured for unsupported prefill shapes.
            const uint64_t headroom = UINT64_C(512) * 1024 * 1024;
            const GpuResourceSnapshot live = live_heap(context->device(), device);
            if (!fits_budget || !total || !bank_fits(model, live, total) || live.heap_usage >= live.heap_budget
                || live.heap_budget - live.heap_usage <= headroom
                || total > live.heap_budget - live.heap_usage - headroom)
                return {};
        }
        else if (fits_budget)
        {
            // Group layers by submission, but size the LM head for one chunk.
            model.gpu_expert_bank_plans = plans;
            const uint32_t rows = std::max(1u, prefill_rows);
            const uint32_t sessions = std::max(1u, model.opt.num_concurrent_sessions);
            uint32_t layers = static_cast<uint32_t>(std::min<size_t>(32, std::max<size_t>(1, plans.size())));

            auto devices = model.memory_plan.gpu_devices;
            const auto resource = std::find_if(devices.begin(), devices.end(), [&](const GpuResourcePlan& plan) {
                return plan.initial.device_index == device;
            });
            GpuResourceSnapshot heap = live_heap(context->device(), device);
            if (!heap.heap_budget && resource != devices.end())
                heap = resource->initial;
            const uint64_t free_size = heap.heap_budget > heap.heap_usage ? heap.heap_budget - heap.heap_usage : 0;

            // Reserve the banks before increasing the number of layers per submission.
            const uint64_t bank_headroom = UINT64_C(256) * 1024 * 1024;
            const uint64_t max_workspace = UINT64_C(512) * 1024 * 1024;
            const uint64_t bank_size = saturating_add_u64(total, bank_headroom);
            const uint64_t compute_budget = std::min(free_size > bank_size ? free_size - bank_size : 0, max_workspace);
            Result<ModelGraphMemoryPlan> graph = ModelGraphMemoryPlan{};
            std::map<uint32_t, GpuResourceRequest> requests;
            for (;;)
            {
                model.resident_submission_rows = rows <= UINT32_MAX / layers ? rows * layers : rows;
                graph = plan_model_graph_memory(model, rows, sessions);
                if (graph)
                {
                    requests = graph.value().requests(sessions);

                    // Group layers only within the existing fallback capacity.
                    const auto& packed = graph.value().packed;
                    const bool fits_group = !packed.fixed_bytes || packed.fixed_bytes + packed.dynamic_bytes <= packed.fallback_bytes;
                    const auto it = requests.find(device);
                    const bool has_budget = it != requests.end() && (free_size || resource != devices.end());
                    uint64_t size = 0;
                    if (fits_group && (!has_budget || (it->second.get_execution_size(sessions, size) && size <= compute_budget)))
                        break;
                }
                if (layers <= 1)
                    break;
                layers /= 2;
            }
            if (!graph)
                return graph.error();

            const auto request = requests.find(device);
            bool fits = resource != devices.end() && request != requests.end();
            uint64_t bank_total = total;
            size_t bank_layers = plans.size();
            if (fits)
            {
                resource->expert_cache_reserve = 0;
                resource->reserved.session_state_size = request->second.session_state_size;
                resource->reserved.workspace_size = request->second.workspace_size;
                const auto live = live_heap(context->device(), device);
                const uint64_t execution = std::max(resource->execution_size(), resource->allocated_execution_size);
                const uint64_t pending = execution - resource->allocated_execution_size;
                // Leave room for later attention and FFN allocations. A partial
                // chain also needs a streaming cache for its tail layers.
                const uint64_t streaming_reserve = UINT64_C(1024) * 1024 * 1024;
                const bool free_heap = live.heap_usage <= live.heap_budget
                                       && pending <= live.heap_budget - live.heap_usage;
                const uint64_t available = free_heap ? live.heap_budget - live.heap_usage - pending : 0;
                uint64_t maximum = free_heap && available > bank_headroom ? available - bank_headroom : 0;
                if (expert_budget != 0)
                    maximum = std::min(maximum, expert_budget);
                const auto fit_prefix = [&](uint64_t budget, uint64_t& bytes, size_t& count) {
                    bytes = 0;
                    count = 0;
                    for (size_t index = 0; index < plans.size(); ++index)
                    {
                        const uint64_t size = plans[index].physical_size;
                        if (size != 0 && (size > budget || bytes > budget - size))
                            break;
                        bytes += size;
                        count = index + 1;
                    }
                };
                uint64_t prefix = 0;
                size_t prefix_layers = 0;
                fit_prefix(maximum, prefix, prefix_layers);
                if (prefix_layers != plans.size())
                {
                    maximum = maximum > streaming_reserve ? maximum - streaming_reserve : 0;
                    fit_prefix(maximum, prefix, prefix_layers);
                    // The ordinary tail path owns dense FFNs. A bank can only
                    // cover a prefix, so keep partial banks dense-free after it.
                    for (size_t index = prefix_layers; index < plans.size(); ++index)
                        if (model.net.layer_plans[index].dense_ffn.down_weight != invalid_tensor_handle)
                        {
                            prefix = 0;
                            prefix_layers = 0;
                            break;
                        }
                }
                if (prefix_layers != plans.size())
                {
                    for (size_t index = prefix_layers; index < plans.size(); ++index)
                        plans[index] = ExpertBankPlan_vulkan{};
                    bank_total = prefix;
                    bank_layers = prefix_layers;
                }
                fits = prefix_layers != 0 && free_heap && available > bank_headroom
                       && bank_total <= maximum
                       && resource->check_budget(live, {bank_total, 0, 0});
                if (fits)
                    model.resident_bank_layers = static_cast<uint32_t>(bank_layers);
            }
            if (fits)
            {
                // Selection ends here. All subsequent failures are terminal;
                // no partially prepared bank is changed to streaming/CPU.
                model.memory_plan.gpu_devices = std::move(devices);
                model.gpu_expert_bank_plans = plans;
                auto prepared = prepare_graph(model, rows, std::move(graph).value());
                if (!prepared) return prepared.error();
                const auto live = live_heap(context->device(), device);
                if (!bank_fits(model, live, bank_total))
                    return Error{ErrorCode::InvalidArgument, "selected resident Expert banks exceed the live GPU budget after graph reservation"};
                total = bank_total;
            }
            else
            {
                model.gpu_expert_bank_plans.clear();
                model.resident_bank_layers = 0;
                model.resident_submission_rows = 0;
                return prepare_graph(model, prefill_rows);
            }
        }
        else
        {
            return prepare_graph(model, prefill_rows);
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
            auto bank = ExpertBank_vulkan::create(plans[i], context, load_bank_expert, &load);
            if (!bank)
                return Error{bank.error().code, "resident Expert bank layer " + std::to_string(i) + ": " + bank.error().message};
            if (bank.value()->physical_size() > UINT64_MAX - physical)
                return Error{ErrorCode::InvalidModel, "resident Expert bank physical size overflows"};
            physical += bank.value()->physical_size();
            banks[i] = std::move(bank).value();
        }
        if (physical != total)
            return Error{ErrorCode::InternalError, "selected resident Expert bank allocation does not match its admitted size"};
        for (auto& item : model.memory_plan.gpu_devices)
            if (item.initial.device_index == device) item.commit({physical, 0, 0});
        model.gpu_expert_bank_plans = std::move(plans);
        model.gpu_expert_banks = std::move(banks);
        model.gpu_expert_bank_size = physical;
        if (!residual)
        {
            model.expert_backend.reset();
            model.expert_cache.reset();
            model.opt.expert_gpu_cache_size = model.opt.expert_gpu_victim_cache_size = 0;
        }
        return {};
    }
#else
    (void)expert_budget;
#endif
    return prepare_graph(model, prefill_rows);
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
        auto plan = plan_model_graph_memory(model, rows, sessions, capacity, submission_rows, prefill);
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
    if (logits_fit && current.prefill_rows && rows <= current.prefill_rows && context_tokens <= current.context_tokens
        && sequence_count <= current.sequence_count)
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

Result<size_t> reserve_prefill(const CompiledModel& model, size_t rows, uint64_t context_tokens, PrefillMode prefill)
{
    rows = std::max<size_t>(1, rows);
    if (!model.graph_resources || model.memory_plan.gpu_devices.empty())
        return rows;
    if (context_tokens > UINT32_MAX)
        return Error{ErrorCode::InvalidArgument, "GPU graph context exceeds 32-bit dimensions"};

    // The KV cache must cover the full prompt even when the chunk shrinks.
    for (;;)
    {
        auto ret = reserve_graph(model, rows, context_tokens, 1, prefill);
        if (ret)
            return rows;
        if (rows == 1)
            return ret.error();

        rows /= 2;
    }
}

} // namespace moe
} // namespace ncnn
