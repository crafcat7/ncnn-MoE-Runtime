#include "graphresources.h"

#include "backends/vulkan/net/model.h"
#include "backends/vulkan/net/segment.h"
#include "backends/vulkan/expert/bank.h"
#include "backends/vulkan/vulkan.h"
#include "backends/vulkan/core/context.h"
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

static std::map<uint32_t, GpuResourceRequest> graph_resource_requests(const ModelGraphMemoryPlan& graph, uint32_t sessions)
{
    std::map<uint32_t, GpuResourceRequest> requests;
    for (const GraphMemoryDevice& device : graph.prefill.devices)
        requests[device.device_index].workspace_size = device.peak_size;
    for (const GraphMemoryDevice& device : graph.decode.devices)
    {
        // Decode already describes the complete multi-sequence graph. Divide
        // its peak before applying the per-Session ledger multiplier below.
        const uint64_t per_session = device.peak_size / sessions + (device.peak_size % sessions != 0);
        requests[device.device_index].workspace_size = std::max(requests[device.device_index].workspace_size, per_session);
    }
    for (const GraphMemoryDevice& device : graph.session_state)
        requests[device.device_index].session_state_size = device.peak_size;
    return requests;
}

static Result<void> allocate_graph_resources(const CompiledModel& model,
                                             const std::map<uint32_t, GpuResourceRequest>& requests,
                                             uint32_t sessions,
                                             std::vector<GpuResourcePlan>* initial_resources)
{
    for (const auto& entry : requests)
    {
        const uint32_t device = entry.first;
        const GpuResourceRequest& request = entry.second;
        if (request.session_state_size > std::numeric_limits<uint64_t>::max() - request.workspace_size
            || request.session_state_size + request.workspace_size > std::numeric_limits<uint64_t>::max() / sessions)
            return Error{ErrorCode::InvalidArgument, "GPU graph memory size overflows"};
        const uint64_t size = (request.session_state_size + request.workspace_size) * sessions;
        if (size == 0)
            continue;
        auto allocated = reserve_vulkan_graph_compute(model.vulkan_runtime, device, model.opt.optimization_flags, size);
        if (!allocated)
            return Error{allocated.error().code, "GPU graph allocation failed on device " + std::to_string(device) + ": " + allocated.error().message};
        if (!initial_resources)
            continue;
        auto resource = std::find_if(initial_resources->begin(), initial_resources->end(), [device](const GpuResourcePlan& plan) {
            return plan.initial.device_index == device;
        });
        if (resource == initial_resources->end())
            return Error{ErrorCode::InternalError, "GPU graph device is missing from the resource plan"};
        resource->admitted.session_state_size = request.session_state_size;
        resource->admitted.workspace_size = request.workspace_size;
        // A successful reservation covers the complete execution capacity,
        // including any free preparation backing reused by the arena.
        const VulkanGraphArenaSize& physical = allocated.value();
        const uint64_t compute_physical_size = physical.total_physical_size - physical.preparation_physical_size;
        resource->allocated_execution_size = std::max(size, compute_physical_size);
    }
    return {};
}

static Result<void> prepare_graph(CompiledModel& model,
                                  uint32_t prefill_rows,
                                  ModelGraphMemoryPlan&& plan)
{
    const uint32_t sessions = std::max(1u, model.opt.num_concurrent_sessions);
    if (prefill_rows == 0 || plan.prefill_rows != prefill_rows || plan.sequence_count != sessions)
        return Error{ErrorCode::InvalidArgument, "GPU graph memory plan does not match the requested shape"};
    auto resources = std::make_shared<GraphResources>();
    const auto requests = graph_resource_requests(plan, sessions);
    for (const auto& entry : requests)
    {
        const uint32_t device = entry.first;
        const GpuResourceRequest& request = entry.second;
        if (request.workspace_size == 0 && request.session_state_size == 0)
            continue;
        auto context = retain_vulkan_graph_context(model.vulkan_runtime, device, model.opt.optimization_flags);
        if (!context)
            return Error{ErrorCode::InternalError, "cannot create the planned GPU graph resource domain"};
        resources->contexts.push_back(std::move(context));
    }
    auto allocated = allocate_graph_resources(model, requests, sessions, &model.memory_plan.gpu_devices);
    if (!allocated)
        return allocated.error();
    resources->plan = std::move(plan);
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

static GpuResourceSnapshot bank_live_resources(const CompiledModel& model, uint32_t device)
{
    GpuResourceSnapshot result{device, 0, 0};
    const auto context = VulkanContext::find(device, model.vulkan_runtime, model.opt.optimization_flags);
    if (context)
    {
        result.heap_budget = static_cast<uint64_t>(context->device()->get_heap_budget()) * 1024 * 1024;
        result.heap_usage = static_cast<uint64_t>(context->device()->get_heap_usage()) * 1024 * 1024;
    }
    return result;
}
#endif

Result<void> prepare_model_expert_banks(CompiledModel& model, uint32_t prefill_rows, uint64_t expert_budget)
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
            const GpuResourceSnapshot live = bank_live_resources(model, device);
            if (!fits_budget || !total || live.heap_usage >= live.heap_budget
                || live.heap_budget - live.heap_usage <= headroom
                || total > live.heap_budget - live.heap_usage - headroom)
                return {};
        }
        else if (fits_budget)
        {
            // Keep the full plan metadata visible to the resident memory plan;
            // the selected prefix is truncated below.
            model.gpu_expert_bank_plans = plans;
            // Layers per resident command buffer = resident_submission_rows / rows.
            // Plan against base_rows directly: append_graph_region_memory already
            // derives each chunk's layer grouping from resident_submission_rows,
            // so passing resident_submission_rows as prefill_rows would reserve
            // a fictitious (base_rows * layers)-row LM-head and scratch arena.
            uint32_t layers = static_cast<uint32_t>(std::min<size_t>(32u, std::max<size_t>(1u, plans.size())));
            const uint32_t base_rows = std::max(1u, prefill_rows);
            const auto live_before = bank_live_resources(model, device);
            const auto fit_devices = model.memory_plan.gpu_devices;
            const auto fit_device = std::find_if(fit_devices.begin(), fit_devices.end(),
                                                 [&](const GpuResourcePlan& item) { return item.initial.device_index == device; });
            const uint64_t initial_free = fit_device != fit_devices.end()
                                                  && fit_device->initial.heap_budget > fit_device->initial.heap_usage
                                              ? fit_device->initial.heap_budget - fit_device->initial.heap_usage
                                              : 0;
            const uint64_t live_free = live_before.heap_budget != 0
                                           ? (live_before.heap_budget > live_before.heap_usage
                                                  ? live_before.heap_budget - live_before.heap_usage
                                                  : 0)
                                           : initial_free;
            // Weights-First: reserve full Expert Banks + headroom before
            // granting extra compute arena budget for multi-layer coalescing.
            const uint64_t bank_headroom = UINT64_C(256) * 1024 * 1024;
            const uint64_t max_coalesce_arena = UINT64_C(512) * 1024 * 1024;
            const uint64_t bank_need = total <= std::numeric_limits<uint64_t>::max() - bank_headroom
                                           ? total + bank_headroom
                                           : std::numeric_limits<uint64_t>::max();
            const uint64_t after_banks = live_free > bank_need ? live_free - bank_need : 0;
            const uint64_t compute_budget = std::min(after_banks, max_coalesce_arena);
            const uint32_t sessions = std::max(1u, model.opt.num_concurrent_sessions);
            for (;;)
            {
                model.resident_submission_rows = base_rows <= std::numeric_limits<uint32_t>::max() / layers
                                                     ? base_rows * layers
                                                     : base_rows;
                // The plan grows with the grouping, so verify it fits within the
                // weights-first compute budget and step back instead of starving banks.
                const auto planned = plan_model_graph_memory(model, base_rows, sessions);
                if (planned)
                {
                    const auto fit_requests = graph_resource_requests(planned.value(), sessions);
                    const auto fit_request = fit_requests.find(device);
                    const uint64_t plan_bytes = fit_request == fit_requests.end()
                                                    ? 0
                                                    : (fit_request->second.session_state_size
                                                       + fit_request->second.workspace_size)
                                                          * sessions;
                    if (fit_request == fit_requests.end() || (live_free == 0 && fit_device == fit_devices.end())
                        || plan_bytes <= compute_budget)
                        break;
                }
                if (layers <= 1)
                    break;
                layers /= 2;
            }
            auto graph = plan_model_graph_memory(model, base_rows, std::max(1u, model.opt.num_concurrent_sessions));
            if (!graph) return graph.error();
            auto candidate = model.memory_plan.gpu_devices;
            auto resource = std::find_if(candidate.begin(), candidate.end(), [&](const GpuResourcePlan& item) { return item.initial.device_index == device; });
            const auto requests = graph_resource_requests(graph.value(), std::max(1u, model.opt.num_concurrent_sessions));
            const auto request = requests.find(device);
            bool fits = resource != candidate.end() && request != requests.end();
            uint64_t bank_total = total;
            size_t bank_layers = plans.size();
            if (fits)
            {
                resource->expert_cache_reserve = 0;
                resource->admitted.session_state_size = request->second.session_state_size;
                resource->admitted.workspace_size = request->second.workspace_size;
                // Baseline estimates and actual free heap are independent.
                // The former also supports direct compiler byte allowances;
                // actual usage is never compared with an artificial budget.
                const GpuResourceSnapshot baseline{device, resource->initial.heap_budget, resource->initial.heap_usage};
                const auto live = bank_live_resources(model, device);
                const uint64_t execution = std::max(gpu_exec_reserve(*resource), resource->allocated_execution_size);
                const uint64_t pending = execution - resource->allocated_execution_size;
                // Bank admission leaves headroom for the attention/FFN groups
                // that are committed after the bank. A partial chain also keeps
                // room for the streaming cache used by its tail layers.
                const uint64_t bank_headroom = UINT64_C(256) * 1024 * 1024;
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
                       && can_admit_gpu_resources(*resource, baseline, {bank_total, 0, 0});
                if (fits)
                    model.resident_bank_layers = static_cast<uint32_t>(bank_layers);
            }
            if (fits)
            {
                // Selection ends here. All subsequent failures are terminal;
                // no partially prepared bank is changed to streaming/CPU.
                model.memory_plan.gpu_devices = std::move(candidate);
                model.gpu_expert_bank_plans = plans;
                auto prepared = prepare_graph(model, base_rows, std::move(graph).value());
                if (!prepared) return prepared.error();
                const auto live = bank_live_resources(model, device);
                if (live.heap_usage > live.heap_budget || bank_total > live.heap_budget - live.heap_usage)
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
            if (item.initial.device_index == device) commit_gpu_resources(item, {physical, 0, 0});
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

static Result<uint64_t> ensure_graph_locked(const CompiledModel& model,
                                            GraphResources& resources,
                                            uint64_t rows,
                                            uint64_t context_tokens,
                                            uint32_t sequence_count)
{
    if (model.memory_plan.gpu_devices.empty())
        return resources.plan.host_output_slot_size;
    // The row count may decrease when context grows. Read the shape under one
    // lock so concurrent Sessions cannot combine dimensions from two plans.
    if (rows <= resources.plan.prefill_rows && context_tokens <= resources.plan.context_tokens
        && sequence_count <= resources.plan.sequence_count)
        return resources.plan.host_output_slot_size;
    // Replan the requested shape, not the Cartesian product of all historic
    // maxima. A long-context decode can reuse a larger short-context prefill
    // arena without reserving a fictitious long-context 512-row prefill.
    const uint32_t next_rows = std::max(1u, static_cast<uint32_t>(rows));
    uint32_t next_context = std::max(1u, next_rows);
    while (next_context < context_tokens)
    {
        if (next_context > std::numeric_limits<uint32_t>::max() / 2)
        {
            next_context = static_cast<uint32_t>(context_tokens);
            break;
        }
        next_context *= 2;
    }
    const uint32_t next_sessions = std::max(sequence_count, resources.plan.sequence_count);
    uint32_t candidate_sub_rows = static_cast<uint32_t>(resources.resident_submission_rows.load());
    if (candidate_sub_rows == 0)
        candidate_sub_rows = model.resident_submission_rows;
    for (;;)
    {
        auto plan = plan_model_graph_memory(model, next_rows, next_sessions, next_context, candidate_sub_rows);
        if (!plan)
            return plan.error();
        // Published host outputs may outlive a smaller-row context replan. Keep
        // each workspace's already-admitted slot capacity until model teardown.
        plan.value().host_output_slot_size = std::max(plan.value().host_output_slot_size, resources.plan.host_output_slot_size);
        plan.value().host_output_workspace_size = std::max(plan.value().host_output_workspace_size, resources.plan.host_output_workspace_size);
        const uint32_t sessions = std::max({1u, model.opt.num_concurrent_sessions, plan.value().sequence_count});
        const auto requests = graph_resource_requests(plan.value(), sessions);
        auto allocated = allocate_graph_resources(model, requests, sessions, nullptr);
        if (allocated)
        {
            if (candidate_sub_rows != 0)
                resources.resident_submission_rows.store(static_cast<int32_t>(candidate_sub_rows));
            resources.plan = std::move(plan).value();
            return resources.plan.host_output_slot_size;
        }
        if (candidate_sub_rows > next_rows)
        {
            candidate_sub_rows = std::max(next_rows, candidate_sub_rows / 2);
            continue;
        }
        // Replanning may have released obsolete free arena backing. Keep the
        // host-output capacity, but force the next request to reserve again.
        resources.plan.prefill_rows = 0;
        return Error{allocated.error().code,
                     allocated.error().message
                         + " (rows=" + std::to_string(next_rows)
                         + ", context=" + std::to_string(next_context)
                         + ", submission_rows=" + std::to_string(candidate_sub_rows) + ")"};
    }
}

Result<uint64_t> ensure_graph(const CompiledModel& model, uint64_t rows, uint64_t context_tokens, uint32_t sequence_count)
{
    // Direct compiler clients may manage allocation themselves. Runtime loads
    // always initialize the shared graph resource domain before publishing.
    if (!model.graph_resources)
        return uint64_t{0};
    GraphResources& resources = *model.graph_resources;
    resources.mutex.lock();
    Result<uint64_t> result = Error{ErrorCode::InternalError, "ensure_graph failed"};
    try
    {
        result = ensure_graph_locked(model, resources, rows, context_tokens, sequence_count);
    }
    catch (...)
    {
        resources.mutex.unlock();
        throw;
    }
    resources.mutex.unlock();
    return result;
}

Result<size_t> admit_prefill_chunk(const CompiledModel& model,
                                   size_t requested_rows,
                                   uint64_t required_context)
{
    const size_t initial_rows = std::max<size_t>(1, requested_rows);
    if (!model.graph_resources || model.memory_plan.gpu_devices.empty())
        return initial_rows;
    size_t rows = initial_rows;
    for (;;)
    {
        auto admitted = ensure_graph(model, rows, required_context);
        if (admitted)
            return rows;
        if (rows <= 1)
            return admitted.error();
        rows = std::max<size_t>(1, rows / 2);
    }
}

} // namespace moe
} // namespace ncnn
