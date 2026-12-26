#include "executor.h"

#include "kernels/attention.h"
#include "kernels/activationbuffer.h"
#include "kernels/gateddeltanet.h"
#include "kernels/mamba2.h"
#include "kernels/gatedresidual.h"
#include "kernels/hyperconnection.h"
#include "kernels/latentattention.h"
#include "kernels/ops.h"
#include "kernels/ple.h"
#include "sessionstate.h"
#include "cpu.h"
#include "expertbackend.h"
#include "expert.h"
#include "graphresources.h"
#include "storage/expertcache.h"
#include "backends/vulkan/net/model.h"
#include "backends/vulkan/linear/linear.h"
#include "backends/vulkan/net/latent_layer.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/expert/ffn_region.h"
#include "backends/vulkan/expert/host_offload.h"
#include "backends/vulkan/net/layer_head.h"
#include "backends/vulkan/net/residual_layer.h"
#include "backends/vulkan/net/segment.h"

#include "graph/router.h"
#include "graph/compiledmodel.h"
#include "ncnn/moe/session.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <exception>
#include <numeric>
#include <string>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

void record_vulkan_delta(SessionStatistics& stats,
                         const VulkanStatistics& before,
                         const VulkanStatistics& after)
{
    stats.vulkan_linear_dispatches += after.dispatches - before.dispatches;
    stats.vulkan_int4_dispatches += after.int4_dispatches - before.int4_dispatches;
    stats.vulkan_attention_blocks += after.attention_blocks - before.attention_blocks;
    stats.vulkan_compute_submissions += after.compute_submissions - before.compute_submissions;
    stats.vulkan_batch_uploads += after.batch_uploads - before.batch_uploads;
    stats.vulkan_batch_downloads += after.batch_downloads - before.batch_downloads;
    stats.vulkan_attention_qkv_rope_fusions += after.attention_qkv_rope_fusions - before.attention_qkv_rope_fusions;
    stats.vulkan_attention_device_rope_fusions += after.attention_device_rope_fusions - before.attention_device_rope_fusions;
    stats.vulkan_attention_qkv_ring_fusions += after.attention_qkv_ring_fusions - before.attention_qkv_ring_fusions;
    stats.vulkan_attention_decode_sdpa_fusions += after.attention_decode_sdpa_fusions - before.attention_decode_sdpa_fusions;
    stats.vulkan_attention_cpu_fallbacks += after.attention_cpu_fallbacks
                                            - before.attention_cpu_fallbacks;
    stats.vulkan_kv_ring_appends += after.kv_ring_appends - before.kv_ring_appends;
    stats.vulkan_kv_ring_resizes += after.kv_ring_resizes - before.kv_ring_resizes;
    stats.vulkan_kv_ring_wrapped_views += after.kv_ring_wrapped_views - before.kv_ring_wrapped_views;
    stats.vulkan_recurrent_submissions += after.recurrent_submissions - before.recurrent_submissions;
}

static void resolve_routes(const CompiledModel& model, const CompiledLayerPlan& layer,
                           const ExpertDispatchPlan& plan, SessionState& state, SessionStatistics& statistics);

bool SessionState::prepare(const CompiledModel& model, size_t rows, uint64_t position, uint64_t reserve, size_t resident)
{
    // The continuous gated residual chain owns its mixer buffers on the device.
    if (!model.gated_residual_chain && layers.size() != model.net.layer_plans.size())
    {
        for (const auto& layer : model.net.layer_plans)
        {
            if (layer.attention.kind == AttentionKind::GatedDeltaNet && !gated_delta)
                gated_delta.reset(new GatedDeltaScratch);
            if (layer.attention.kind == AttentionKind::Mamba2 && !mamba2)
                mamba2.reset(new Mamba2Scratch);
        }
    }
    layers.resize(model.net.layer_plans.size());
    // The resident prefix checks and reserves its caches at the device entry.
    if (model.vulkan_runtime)
    {
        for (size_t i = resident; i < layers.size(); ++i)
        {
            LayerCache& cache = layers[i];
            if (cache.vulkan_attention_state_unknown)
                return false;
            cache.reserved_tokens = std::max(cache.reserved_tokens, reserve);
        }
    }
    if (draft.enabled)
        prepare_draft(model, rows, position, reserve);
    return true;
}

static void router_linear(const CompiledModel& model,
                          const MoeBlockPlan& moe,
                          const ActivationBuffer& normalized,
                          ActivationBuffer& logits)
{
    forward_linear(model.weights.at(moe.router_weight),
                   normalized,
                   logits,
                   model.opt.optimization_flags,
                   model.operators.find_weight(moe.router_weight));
    if (moe.router_bias != invalid_tensor_handle)
        add_bias_inplace(logits, model.weights.at(moe.router_bias));
}

static float scalar_value(const TensorData& tensor)
{
    if (tensor.dtype == DType::Float32)
        return tensor.float32_values().empty() ? 1.0f : tensor.float32_values()[0];
    if (tensor.dtype == DType::BFloat16)
        return tensor.bfloat16_values().empty() ? 1.0f : bfloat16_to_float(tensor.bfloat16_values()[0]);
    return 1.0f;
}

static void scale_rows(ActivationBuffer& hidden, float scale)
{
    if (scale == 1.0f)
        return;
    const size_t rows = hidden.rows();
    const uint32_t columns = hidden.columns();
    const int threads = rows > 1
                            ? static_cast<int>(std::min<size_t>(rows, static_cast<size_t>(cpu_linear_num_threads())))
                            : 1;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
#endif
    for (int64_t row = 0; row < static_cast<int64_t>(rows); ++row)
    {
        float* values = hidden.row(static_cast<size_t>(row));
        for (uint32_t column = 0; column < columns; ++column)
            values[column] *= scale;
    }
}

Result<void> router_fwd(const CompiledModel& model,
                        const CompiledLayerPlan& layer,
                        const ActivationBuffer& input,
                        ForwardWorkspace& work)
{
    const auto& moe = layer.moe;
    LayerState& state = work.execution_state;
    auto& normalized = state.normalized;
    auto& logits = state.router_logits;
    if (model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
    {
        auto& hyper = work.hc();
        auto& mix = hyper.transient_mix;
        auto ret = gr_pre(input, model.weights, model.operators, layer.ffn_gated_residual,
                          model.descriptor, mix, hyper, model.opt.optimization_flags);
        if (!ret)
            return ret.error();
        normalized.swap(mix.reduced);
        router_linear(model, moe, normalized, logits);
        return {};
    }
    const ActivationBuffer* source = &input;
    if (model.descriptor.hyper_connection_kind == HyperConnectionKind::Sinkhorn)
    {
        auto& hyper = work.hc();
        auto& mix = hyper.transient_mix;
        auto mixed = hc_pre(input,
                            model.weights.at(layer.hyper_connection.ffn_function),
                            model.weights.at(layer.hyper_connection.ffn_scale),
                            model.weights.at(layer.hyper_connection.ffn_base),
                            model.descriptor.hyper_connection_multiplier,
                            model.descriptor.hyper_connection_iterations,
                            model.descriptor.norm_epsilon,
                            model.descriptor.hyper_connection_epsilon,
                            mix,
                            hyper,
                            model.opt.optimization_flags);
        if (!mixed)
            return mixed.error();
        source = &mix.reduced;
    }
    if (moe.pre_ffn_norm_bias != invalid_tensor_handle)
    {
        forward_layer_norm(*source,
                           model.weights.at(moe.pre_ffn_norm_weight),
                           model.weights.at(moe.pre_ffn_norm_bias),
                           model.descriptor.norm_epsilon,
                           normalized);
    }
    else
    {
        forward_rms_norm(*source,
                         model.weights.at(moe.pre_ffn_norm_weight),
                         model.descriptor.norm_epsilon,
                         normalized,
                         model.descriptor.norm_weight_offset);
    }
    if (moe.router_norm != invalid_tensor_handle)
    {
        auto& router_normalized = work.staged_output;
        forward_rms_norm(*source,
                         model.weights.at(moe.router_norm),
                         model.descriptor.norm_epsilon,
                         router_normalized,
                         0.0f);
        router_linear(model, moe, router_normalized, logits);
    }
    else
    {
        router_linear(model, moe, normalized, logits);
    }
    return {};
}

void init_route_options(const CompiledModel& model, const MoeBlockPlan& moe, ExpertDispatchOptions& options)
{
    options.expert_count = static_cast<uint32_t>(moe.experts.size());
    options.top_k = moe.top_k;
    options.score_function = moe.score_function;
    options.normalization = moe.normalization;
    options.routed_scaling_factor = moe.routed_scaling_factor;
    options.jitter = moe.jitter;
    if (moe.router_selection_bias != invalid_tensor_handle)
        options.selection_bias = model.weights.at(moe.router_selection_bias).float32_values();
}

static bool collect_combine_inputs(LayerState& layer_state, std::vector<MoeCombineInput_vulkan>& inputs)
{
    inputs.clear();
    inputs.reserve(layer_state.active_experts().size());
    for (const ExpertState& active : layer_state.active_experts())
    {
        if (!active.device_output.empty())
            inputs.push_back({nullptr, &active.device_output, active.batch.routes});
        else if (active.output.rows() != 0)
            inputs.push_back({&active.output, nullptr, active.batch.routes});
        else
        {
            inputs.clear();
            return false;
        }
    }
    return true;
}

static ExpertDispatchOptions route_opt(const CompiledModel& model,
                                       const MoeBlockPlan& moe,
                                       Span<const int32_t> input_ids,
                                       std::vector<uint32_t>& explicit_ids,
                                       Span<const uint8_t> token_is_vision = {})
{
    ExpertDispatchOptions options;
    init_route_options(model, moe, options);
    options.group_count = moe.router_group_count;
    options.top_k_groups = moe.router_top_k_groups;
    if (moe.router_selection_bias_vl != invalid_tensor_handle)
        options.vision_selection_bias = model.weights.at(moe.router_selection_bias_vl).float32_values();
    options.token_is_vision = token_is_vision;
    if (moe.expert_scale != invalid_tensor_handle)
        options.expert_scale = model.weights.at(moe.expert_scale).float32_values();
    if (moe.token_experts != invalid_tensor_handle)
    {
        const auto table = model.weights.at(moe.token_experts).int64_values();
        explicit_ids.resize(input_ids.size() * moe.top_k);
        for (size_t token = 0; token < input_ids.size(); ++token)
            for (uint32_t rank = 0; rank < moe.top_k; ++rank)
                explicit_ids[token * moe.top_k + rank] = static_cast<uint32_t>(table[static_cast<size_t>(input_ids[token]) * moe.top_k + rank]);
        options.explicit_expert_ids = explicit_ids;
    }
    return options;
}

Result<void> combine_experts(const CompiledModel& model,
                             const MoeBlockPlan& moe,
                             LayerState& layer,
                             ExpertScratch& scratch,
                             size_t rows)
{
    ActivationBuffer& output = layer.normalized;
    if (moe.has_shared_expert && layer.shared_expert_device_output
        && !MoeCombine_vulkan::materialize(*layer.shared_expert_device_output, layer.shared_expert_output))
    {
        return Error{ErrorCode::InternalError, "cannot materialize resident Shared Expert output"};
    }
    const uint32_t columns = model.descriptor.hidden_size;
    if (scratch.aggregate.rows())
    {
        if (scratch.aggregate.rows() != rows || scratch.aggregate.columns() != columns)
            return Error{ErrorCode::InternalError, "invalid Expert aggregate shape"};
        output.swap(scratch.aggregate);
        scratch.aggregate.clear();
    }
    else
    {
        output.reset(rows, columns, true);
        for (ExpertState& active : layer.active_experts())
        {
            if (!active.device_output.empty() && !MoeCombine_vulkan::materialize(active.device_output, active.output))
                return Error{ErrorCode::InternalError, "cannot materialize resident Expert output"};
            for (size_t i = 0; i < active.batch.routes.size(); ++i)
            {
                const ExpertRoute& route = active.batch.routes[i];
                if (route.token_index >= rows)
                    return Error{ErrorCode::InternalError, "Expert route references an invalid row"};
                float* dst = output.row(route.token_index);
                const float* src = active.output.row(i);
                for (uint32_t j = 0; j < columns; ++j)
                    dst[j] += route.weight * src[j];
            }
        }
    }
    if (moe.has_shared_expert)
        add_batch_inplace(output, layer.shared_expert_output);
    return {};
}

bool defer_gated_experts(SessionState& state, const MoeBlockPlan& moe, size_t rows, uint32_t columns)
{
    auto& layer = state.execution_state;
    auto& inputs = state.expert_scratch.combine_inputs;
    if (moe.has_shared_expert && !layer.shared_expert_device_output)
        return false;

    if (layer.combined_device && !layer.combined_device->empty())
    {
        auto& routes = state.expert_scratch.identity_routes;
        const size_t first = routes.size();
        routes.resize(rows);
        for (size_t i = first; i < rows; ++i)
            routes[i] = {static_cast<uint32_t>(i), 0u, 1.0f};
        inputs.resize(1);
        inputs[0] = {nullptr, layer.combined_device.get(), routes};
    }
    else if (!collect_combine_inputs(layer, inputs))
        return false;

    const bool ok = GatedResidualLayer_vulkan::defer_combine(inputs, rows, columns,
                                                             std::move(layer.shared_expert_device_output), state.gated_residual_layer);
    inputs.clear();
    return ok;
}

// One forward pass borrows either a session's scratch or a worker's batch
// scratch. Its continuation owns the outstanding device work until publication.
struct Forward
{
    Forward(const CompiledModel& net, Span<const DecodeBatchEntry> input, Span<const int32_t> ids,
            LogitsOutput output, BatchWorkspace* workspace = nullptr)
        : model(net),
          entries(input),
          input_ids(ids),
          state(*input.front().state),
          batch(workspace),
          work(batch ? static_cast<ForwardWorkspace&>(*batch) : state),
          layer_state(work.execution_state),
          hidden(work.hidden),
          scratch(work.expert_scratch),
          gpu(work.gpu_segment),
          latent(work.latent_layer),
          want_logits(output != LogitsOutput::None),
          last_only(output == LogitsOutput::Last),
          gpu_chain(!batch && net.gated_residual_chain)
    {
        expert_backend_enter_foreground(model.expert_backend);
    }

    ~Forward()
    {
        // A failed layer can leave leases in a shared batch workspace.
        layer_state.reset();
        if (pending_predict)
            pending_predict->worker->wait();
        if (model.vulkan_runtime)
        {
            if (pending)
                pending->abort();
            gpu.reset();
            if (batch)
                batch->logits.clear();
            else
                state.gated_residual_layer.reset();
            scratch.combine_inputs.clear();
            latent.reset();
            if (latent.allocated_bytes() > 64u * 1024 * 1024)
                latent.release();
        }
        if (batch)
        {
            scratch.cache_requests.clear();
            scratch.decode_tasks.clear();
            batch->rows.clear();
            batch->gated_delta_entries.clear();
            batch->gated_delta_device_entries.clear();
            work.attention_caches.clear();
            batch->attention_entries.clear();
            work.attention_scratch.clear_latent_rows();
        }
        expert_backend_leave_foreground(model.expert_backend);
    }

    Result<void> run(const PromptRows* prompt = nullptr, const uint64_t* host_slot = nullptr);

    Result<void> resident(size_t count);
    Result<void> download();
    Result<void> publish(size_t rows);
    Span<LayerCache* const> layer_caches(uint32_t id);
    Result<void> predict_router(const CompiledLayerPlan& layer);
    Result<void> attention(const CompiledLayerPlan& layer, Span<const int64_t> mrope_positions,
                           bool use_segments, bool fuse, bool cache_only);
    Result<void> dense(const CompiledLayerPlan& layer);
    Result<void> experts(const CompiledLayerPlan& layer, bool chain);
    Result<void> combine(const CompiledLayerPlan& layer, bool capture);
    Result<void> project(const ActivationBuffer& input, bool defer_norm);
    Result<void> head(size_t requested, bool mtp);

    const CpuOpenMpThreadLimitScope openmp_scope;
    const CompiledModel& model;
    Span<const DecodeBatchEntry> entries;
    Span<const int32_t> input_ids;
    SessionState& state;
    BatchWorkspace* batch;
    ForwardWorkspace& work;
    LayerState& layer_state;
    ActivationBuffer& hidden;
    ExpertScratch& scratch;
    GpuSegmentWorkspace_vulkan& gpu;
    LatentLayerWorkspace_vulkan& latent;
    const bool want_logits;
    const bool last_only;
    const bool gpu_chain;
    std::shared_ptr<GpuSegmentContinuation_vulkan> pending;
    RouterPrediction* pending_predict = nullptr;
    Span<const uint64_t> positions;
    LayerCache* single_cache = nullptr;
    VulkanStatistics initial;
};

// Advance the baseline once for shared work and once per fallback row.
static void record_vulkan_delta(const CompiledModel& model, VulkanStatistics& before, Span<const DecodeBatchEntry> entries)
{
    const auto after = get_vulkan_statistics(model.vulkan_runtime);
    for (const auto& entry : entries)
        record_vulkan_delta(*entry.statistics, before, after);
    before = after;
}

// Each row reads the shared hidden buffer but owns its recurrent or KV state.
// Only attention needs to scatter into independent caches.
static Result<void> batch_attention(const CompiledModel& model, const CompiledLayerPlan& layer,
                                    Span<const DecodeBatchEntry> entries,
                                    BatchWorkspace& batch, VulkanStatistics& before)
{
    const size_t n = entries.size();
    const uint32_t id = layer.layer_id;
    const ExecutionBackend backend = layer.attention_backend;
    const auto& plan = layer.attention;
    const uint64_t flags = model.opt.optimization_flags;
    ActivationBuffer& hidden = batch.hidden;
    if (plan.kind == AttentionKind::Mamba2)
    {
        for (size_t i = 0; i < n; ++i)
        {
            SessionState& state = *entries[i].state;
            auto& scratch = *state.mamba2;
            auto ret = forward_mamba2(model.weights, model.operators, plan, backend, state.layers[id],
                                      scratch, hidden.row_view(i), scratch.output, flags);
            if (!ret)
                return ret.error();
            std::copy_n(scratch.output.row(0), hidden.columns(), hidden.row(i));
        }
        return {};
    }
    if (plan.kind == AttentionKind::GatedDeltaNet)
    {
        batch.rows.resize(n);
        batch.gated_delta_entries.resize(n);
        for (size_t i = 0; i < n; ++i)
        {
            SessionState& state = *entries[i].state;
            auto& scratch = *state.gated_delta;
            batch.rows[i] = hidden.row_view(i);
            batch.gated_delta_entries[i] = {&batch.rows[i], &scratch, &state.layers[id], &scratch.output};
        }
        if (!forward_gated_delta_batch(model.weights, model.operators, plan, backend, batch.gated_delta_entries,
                                       batch.gated_delta_device_entries, flags))
            return Error{ErrorCode::InternalError, "gated delta batch execution failed"};
        for (size_t i = 0; i < n; ++i)
            std::copy_n(batch.gated_delta_entries[i].output->row(0), hidden.columns(), hidden.row(i));
        return {};
    }

    const bool vulkan = backend == ExecutionBackend::Vulkan;
    if (vulkan && has_flag(flags, OptimizationVulkanAttentionBatch))
    {
        const auto& op = model.operators.at(plan.vulkan_attention_operator).attention;
        if (op)
        {
            batch.rows.resize(n);
            batch.attention_entries.resize(n);
            size_t i = 0;
            for (; i < n; ++i)
            {
                SessionState& state = *entries[i].state;
                LayerCache& cache = state.layers[id];
                if (cache.transaction.active || !cache.token_count)
                    break;
                batch.rows[i] = hidden.row_view(i);
                batch.attention_entries[i] = {entries[i].position_offset, &cache, &batch.rows[i], &state.attention_scratch.output};
            }
            const auto result = i == n ? op->forward_batch(batch.attention_entries) : AttentionBatchResult_vulkan::NotExecuted;
            if (result == AttentionBatchResult_vulkan::Failed)
                return Error{ErrorCode::InternalError, "Vulkan Attention batch failed after device KV state became authoritative"};
            if (result == AttentionBatchResult_vulkan::Executed)
            {
                for (size_t row = 0; row < n; ++row)
                    std::copy_n(batch.attention_entries[row].output->row(0), hidden.columns(), hidden.row(row));
                return {};
            }
        }
    }

    // Account for shared submissions before charging each fallback separately.
    const bool account = vulkan && model.vulkan_runtime;
    if (account)
        record_vulkan_delta(model, before, entries);
    for (size_t i = 0; i < n; ++i)
    {
        SessionState& state = *entries[i].state;
        auto& scratch = state.attention_scratch;
        auto ret = forward_attention(model.weights, model.operators, plan, backend, entries[i].position_offset,
                                     state.layers[id], scratch, hidden.row_view(i), scratch.output, flags);
        if (!ret)
        {
            for (const auto& entry : entries)
                entry.state->layers[id].vulkan_attention_state_unknown = true;
            return ret.error();
        }
        if (account)
            record_vulkan_delta(model, before, {&entries[i], 1});
        std::copy_n(scratch.output.row(0), hidden.columns(), hidden.row(i));
    }
    return {};
}

Result<void> Forward::download()
{
    std::string error;
    if (!GpuSegment_vulkan::materialize_hidden(gpu, hidden, error))
        return Error{ErrorCode::InternalError, "resident Vulkan hidden download failed: " + error};
    return {};
}

// Positions stay fixed for the pass. Only the layer cache pointers change.
Span<LayerCache* const> Forward::layer_caches(uint32_t id)
{
    if (input_ids.size() == 1)
    {
        single_cache = &state.layers[id];
        return {&single_cache, 1};
    }
    auto& caches = work.attention_caches;
    if (!batch)
        caches.assign(input_ids.size(), &state.layers[id]);
    else
    {
        caches.resize(entries.size());
        for (size_t i = 0; i < entries.size(); ++i)
            caches[i] = &entries[i].state->layers[id];
    }
    return caches;
}

Result<void> Forward::attention(const CompiledLayerPlan& layer, Span<const int64_t> mrope_positions,
                                bool use_segments, bool fuse, bool cache_only)
{
    const auto& weights = model.weights;
    const auto& desc = model.descriptor;
    const size_t rows = input_ids.size();
    const uint64_t position_offset = entries.front().position_offset;
    auto& attention_scratch = work.attention_scratch;
    const auto& moe = layer.moe;
    const auto& plan = layer.attention;
    const ExecutionBackend backend = layer.attention_backend;
    const uint32_t id = layer.layer_id;
    const auto* segment = use_segments && id < model.gpu_segments.size()
                              ? model.gpu_segments[id].get()
                              : nullptr;
    if (segment)
    {
        std::string error;
        if (pending)
        {
            if (!pending->publish(layer_state.dispatch_plan, gpu, error))
                return Error{ErrorCode::InternalError, "resident Vulkan continuation at layer " + std::to_string(id) + " failed: " + error};
            pending.reset();
        }
        else
        {
            auto options = route_opt(model, moe, input_ids, work.explicit_expert_ids);
            if (!segment->forward(hidden, positions, layer_caches(id), options, layer_state.dispatch_plan, gpu, error))
                return Error{ErrorCode::InternalError, "resident Vulkan segment at layer " + std::to_string(id) + " failed: " + error};
        }
        // The device tensor supplies the shape. Drop any previous host view.
        layer_state.normalized.clear();
        layer_state.normalized_device = gpu.device_input();
        layer_state.require_device_execution = true;
        return {};
    }
    if (gpu.active())
    {
        auto ret = download();
        if (!ret) return ret;
    }
    if (gpu_chain)
    {
        const auto& fused = model.operators.at_weight(plan.output_weight).gated_residual_layer;
        auto options = route_opt(model, moe, input_ids, work.explicit_expert_ids);
        const bool hybrid_experts = model.opt.hybrid_mode == HybridMode::HybridExperts;
        const bool host_layer = is_host_expert_layer(model, moe, id);
        ActivationBuffer* host_input = hybrid_experts && host_layer && !host_expert_gpu_offload_eligible(model, moe, rows, id)
                                           ? &layer_state.normalized
                                           : nullptr;
        const bool crop = last_only && rows > 1 && id + 1 == model.net.layer_plans.size()
                          && id >= model.gpu_expert_banks.size() && !state.draft.enabled
                          && !host_layer && options.explicit_expert_ids.empty();
        std::string device_error;
        if (!fused->forward(hidden, input_ids, position_offset, state.layers[id], options,
                            layer_state.dispatch_plan, state.gated_residual_layer, device_error,
                            mrope_positions, host_input, cache_only, crop))
            return Error{ErrorCode::InternalError, "continuous gated residual Vulkan layer " + std::to_string(id) + " execution failed: " + device_error};
        if (cache_only) return {};
        bool combined = state.gated_residual_layer.combined();
#if NCNN_MOE_WITH_VULKAN
        if (!combined && rows == 1 && !host_layer)
            combined = state.gated_residual_layer.try_cached(layer, layer_state.dispatch_plan);
#endif
        if (combined)
        {
            // The bank or cached experts recorded both FFNs and the combine.
            const size_t assignments = rows * moe.top_k;
            entries.front().statistics->expert_assignments += assignments;
            entries.front().statistics->expert_gpu_routes += assignments;
            return {};
        }
        if (!host_input)
            layer_state.normalized.clear();
        layer_state.normalized_device = state.gated_residual_layer.device_input();
        layer_state.shared_expert_device_output = state.gated_residual_layer.device_shared();
        layer_state.require_device_execution = !hybrid_experts;
        return {};
    }
    if (latent.active()
        && (layer.ple.enabled() || plan.kind != AttentionKind::MultiHeadLatent)
        && !LatentLayer_vulkan::materialize_hidden(latent, hidden))
        return Error{ErrorCode::InternalError, "cannot materialize latent state for the next attention input"};
    if (batch && plan.kind != AttentionKind::MultiHeadLatent)
        return batch_attention(model, layer, entries, *batch, initial);
    if (layer.ple.enabled())
    {
        auto ple = forward_ple(weights,
                               model.operators,
                               layer.ple,
                               desc,
                               input_ids, state.layers[id], attention_scratch, hidden,
                               model.opt.optimization_flags);
        if (!ple)
            return ple.error();
    }
    const ActivationBuffer* input = &hidden;
    const uint64_t flags = model.opt.optimization_flags;
    if (plan.kind == AttentionKind::MultiHeadLatent)
    {
        const auto& fused = model.operators.at_weight(plan.query_a_weight).latent_layer;
        if (fuse && backend == ExecutionBackend::Vulkan && fused)
        {
            auto options = route_opt(model, moe, input_ids, work.explicit_expert_ids);
            if (!fused->forward(hidden, positions, layer_caches(id), options, layer_state.normalized, layer_state.dispatch_plan, latent))
                return Error{ErrorCode::InternalError, "Vulkan latent layer execution failed (layer " + std::to_string(id)
                                                           + ", device " + std::to_string(layer.vulkan_device_index) + ")"};
            layer_state.normalized_device = latent.device_input();
            return {};
        }
        if (latent.active() && !LatentLayer_vulkan::materialize_hidden(latent, hidden))
            return Error{ErrorCode::InternalError, "cannot materialize latent fallback state"};
        const bool sinkhorn = desc.hyper_connection_kind == HyperConnectionKind::Sinkhorn;
        if (sinkhorn)
        {
            auto& hyper = work.hc();
            auto& mix = hyper.transient_mix;
            auto ret = hc_pre(hidden, weights.at(layer.hyper_connection.attention_function),
                              weights.at(layer.hyper_connection.attention_scale), weights.at(layer.hyper_connection.attention_base),
                              desc.hyper_connection_multiplier, desc.hyper_connection_iterations, desc.norm_epsilon,
                              desc.hyper_connection_epsilon, mix, hyper, flags);
            if (!ret)
                return ret.error();
            input = &mix.reduced;
        }
        ActivationBuffer& output = attention_scratch.output;
        Result<void> ret;
        if (batch)
        {
            ret = forward_latent_batch(weights, model.operators, plan, backend, positions, layer_caches(id),
                                       attention_scratch, *input, output, flags);
        }
        else
        {
            ret = forward_latent_attention(weights, model.operators, plan, backend, position_offset, state.layers[id],
                                           attention_scratch, *input, output, flags);
        }
        if (!ret)
            return ret.error();
        if (sinkhorn)
        {
            ret = hc_post(output, hidden, work.hc().transient_mix, desc.hyper_connection_multiplier, work.staged_output);
            if (!ret)
                return ret.error();
            hidden.swap(work.staged_output);
        }
        else
            add_batch_inplace(hidden, output);
        return {};
    }

    const bool gated = desc.hyper_connection_kind == HyperConnectionKind::GatedResidual;
    if (gated)
    {
        auto& hyper = work.hc();
        auto& mix = hyper.transient_mix;
        auto ret = gr_pre(hidden, weights, model.operators, layer.attention_gated_residual, desc, mix, hyper, flags);
        if (!ret)
            return ret.error();
        input = &mix.reduced;
    }

    LayerCache& cache = state.layers[id];
    ActivationBuffer* output = &attention_scratch.output;
    Result<void> ret;
    if (plan.kind == AttentionKind::GatedDeltaNet)
    {
        output = &state.gated_delta->output;
        ret = forward_gated_delta(weights, model.operators, plan, backend, cache, *state.gated_delta, *input, *output, flags);
    }
    else if (plan.kind == AttentionKind::Mamba2)
    {
        output = &state.mamba2->output;
        ret = forward_mamba2(weights, model.operators, plan, backend, cache, *state.mamba2, *input, *output, flags);
    }
    else
    {
        ret = forward_attention(weights, model.operators, plan, mrope_positions.empty() ? backend : ExecutionBackend::Cpu,
                                position_offset, cache, attention_scratch, *input, *output, flags, mrope_positions);
    }
    if (!ret)
        return ret.error();
    if (gated)
        return gr_post(*output, hidden, work.hc().transient_mix, desc.hyper_connection_multiplier, hidden);
    hidden.swap(*output);
    return {};
}

Result<void> Forward::dense(const CompiledLayerPlan& layer)
{
    if (gpu.active())
    {
        auto ret = download();
        if (!ret) return ret;
    }
    if (latent.active() && !LatentLayer_vulkan::materialize_hidden(latent, hidden))
        return Error{ErrorCode::InternalError, "cannot materialize dense FFN input"};

    const auto& weights = model.weights;
    const auto& desc = model.descriptor;
    const auto& weight = weights.at(layer.dense_pre_ffn_norm_weight);
    auto& norm = layer_state.normalized;
    auto& output = layer_state.shared_expert_output;
    if (layer.dense_pre_ffn_norm_bias != invalid_tensor_handle)
        forward_layer_norm(hidden, weight, weights.at(layer.dense_pre_ffn_norm_bias), desc.norm_epsilon, norm);
    else
        forward_rms_norm(hidden, weight, desc.norm_epsilon, norm, desc.norm_weight_offset);

    if (!layer_state.shared)
        layer_state.shared.reset(new ExpertWorkspace);
    auto ret = forward_dense_ffn(model, layer.dense_ffn, norm, output, *layer_state.shared, layer.dense_backend);
    if (!ret) return ret;
    if (layer.moe.parallel_ffn)
    {
        // The parallel MoE branch consumes this result during combine.
        forward_rms_norm(output, weights.at(layer.moe.dense_post_norm), desc.norm_epsilon, norm, 0.0f);
        output.swap(norm);
        return {};
    }
    add_batch_inplace(hidden, output);
    output.clear();
    return {};
}

Result<void> Forward::experts(const CompiledLayerPlan& layer, bool chain)
{
    const auto& moe = layer.moe;
    const bool host = is_host_expert_layer(model, moe, layer.layer_id);
    const bool segment = layer_state.normalized_device && gpu.active();
    SessionStatistics* counters = batch ? nullptr : entries.front().statistics;
    prepare_experts(moe, layer_state, counters);
    const auto active = layer_state.active_experts();

    if (layer.expert_backend == ExecutionBackend::Vulkan && !host && !active.empty()
        && (segment || !layer_state.normalized_device)
        && model.expert_backend && model.expert_backend->supports_resident_region())
    {
        auto& region = layer_state.region;
        region = scratch.region.use_count() == 1 ? std::move(scratch.region)
                                                 : std::make_shared<ResidentFfnRegion_vulkan>();
        if (!region->begin(layer_state.normalized, layer_state.normalized_device, active.size(), model.descriptor.hidden_size))
            return Error{ErrorCode::InternalError, "cannot prepare resident Vulkan FFN region"};

        if (segment && layer.continue_gpu && chain)
        {
            const auto& plans = model.net.layer_plans;
            const size_t next = static_cast<size_t>(layer.layer_id) + 1;
            std::string error;
            if (next == plans.size())
                pending = model.gpu_head->prepare_head_continuation(want_logits, last_only, gpu, error);
            else
            {
                auto options = route_opt(model, plans[next].moe, input_ids, work.explicit_expert_ids);
                pending = model.gpu_segments[next]->prepare_continuation(positions, layer_caches(plans[next].layer_id), options, gpu, error);
            }
            if (!pending || !region->set_continuation(pending))
                return Error{ErrorCode::InternalError, "cannot prepare resident Vulkan continuation from layer " + std::to_string(layer.layer_id) + ": " + error};
        }
    }

    const bool shared = moe.has_shared_expert && !segment && !layer_state.shared_expert_device_output;
    auto ret = forward_moe(model, moe, layer_state, counters, scratch, layer.layer_id,
                           layer.expert_backend, model.opt.hybrid_mode == HybridMode::HybridExperts,
                           shared ? &layer : nullptr);
    if (!ret || !batch) return ret;

    const bool track_ranks = has_flag(model.opt.flags, OptionRouterPrediction) && has_flag(model.opt.flags, OptionRankAdaptivePrefetch);
    // Both routers publish experts in ID order and routes in row order.
    // Multiple ranks for the same row count as one expert batch.
    const auto& status = scratch.backend_status;
    const bool aggregate = scratch.aggregate.rows() || layer_state.combined_device;
    for (size_t i = 0; i < active.size(); ++i)
    {
        const auto& expert = active[i];
        const auto& routed = expert.batch;
        const uint64_t bytes = moe.experts[routed.expert_id].weight_size;
        const bool device = aggregate || (!status.empty() && status[i] == ExpertStatus::Executed);
        const bool cpu_batch = !device && !host;
        uint32_t previous = UINT32_MAX;
        for (const auto& route : routed.routes)
        {
            assert(route.token_index < entries.size());
            auto& stats = *entries[route.token_index].statistics;
            ++stats.expert_assignments;
            stats.expert_route_weight_bytes = saturating_add_u64(stats.expert_route_weight_bytes, bytes);
            stats.expert_gpu_routes += device;
            stats.expert_cpu_routes += !device;
            if (track_ranks && route.rank < maximum_expert_route_ranks)
            {
                ++stats.routing.expert_route_rank_demands[route.rank];
                stats.routing.expert_route_rank_demand_queue_time_microseconds[route.rank] += expert.cache_wait_us;
            }
            if (route.token_index != previous)
            {
                previous = route.token_index;
                ++stats.expert_batches;
                stats.expert_batch_weight_bytes = saturating_add_u64(stats.expert_batch_weight_bytes, bytes);
                stats.expert_cpu_batches += cpu_batch;
                stats.expert_cpu_fallbacks += cpu_batch && layer.expert_backend == ExecutionBackend::Vulkan;
            }
        }
    }
    return {};
}

Result<void> Forward::combine(const CompiledLayerPlan& layer, bool capture)
{
    const auto& desc = model.descriptor;
    const auto& moe = layer.moe;
    const auto& weights = model.weights;
    const size_t rows = input_ids.size();
    ActivationBuffer& output = layer_state.normalized;
    if (layer_state.normalized_device && gpu.active())
    {
        if (!pending && !GpuSegment_vulkan::defer_combine(std::move(layer_state.combined_device), gpu))
            return Error{ErrorCode::InternalError, "resident Vulkan segment did not receive a complete Expert aggregate"};
        return capture ? download() : Result<void>();
    }
    if (gpu_chain)
    {
        if (!defer_gated_experts(state, moe, layer_state.normalized_device->rows(), desc.hidden_size))
            return Error{ErrorCode::InternalError, "continuous gated residual Vulkan Expert combine failed"};
        return {};
    }

    const bool fused = layer_state.normalized_device != nullptr;
    const auto& shared = layer_state.shared_expert_device_output;
    const auto active = layer_state.active_experts();
    const auto on_device = [](const ExpertState& slot) { return !slot.device_output.empty(); };
    const bool device = fused && !scratch.aggregate.rows()
                        && (shared || std::any_of(active.begin(), active.end(), on_device));
    if (!device)
    {
        auto ret = combine_experts(model, moe, layer_state, scratch, rows);
        if (!ret) return ret;
    }
    if (fused)
    {
        bool ok;
        if (device)
        {
            auto& inputs = scratch.combine_inputs;
            auto& host = layer_state.shared_expert_output;
            ok = collect_combine_inputs(layer_state, inputs)
                 && LatentLayer_vulkan::defer_combine(inputs, rows, desc.hidden_size, host.rows() ? &host : nullptr, shared, latent);
            inputs.clear();
        }
        else
            ok = LatentLayer_vulkan::defer_combine(output, latent);
        if (!ok)
            return Error{ErrorCode::InternalError, "Vulkan latent Expert combine failed (layer "
                                                       + std::to_string(layer.layer_id) + ", device "
                                                       + std::to_string(layer.vulkan_device_index) + ")"};
        if (capture && !LatentLayer_vulkan::materialize_hidden(latent, hidden))
            return Error{ErrorCode::InternalError, "cannot materialize speculative hidden"};
        return {};
    }

    if (moe.parallel_ffn)
    {
        forward_rms_norm(output, weights.at(moe.route_post_norm), desc.norm_epsilon, work.staged_output, 0.0f);
        output.swap(work.staged_output);
        add_batch_inplace(output, layer_state.shared_expert_output);
        forward_rms_norm(output, weights.at(moe.post_norm), desc.norm_epsilon, work.staged_output, 0.0f);
        output.swap(work.staged_output);
        add_batch_inplace(hidden, output);
        if (moe.output_scale != invalid_tensor_handle)
            scale_rows(hidden, scalar_value(weights.at(moe.output_scale)));
    }
    else if (desc.hyper_connection_kind == HyperConnectionKind::GatedResidual)
        return gr_post(output, hidden, work.hc().transient_mix, desc.hyper_connection_multiplier, hidden);
    else if (desc.hyper_connection_kind == HyperConnectionKind::Sinkhorn)
    {
        auto ret = hc_post(output, hidden, work.hc().transient_mix, desc.hyper_connection_multiplier, work.staged_output);
        if (!ret)
            return ret.error();
        hidden.swap(work.staged_output);
    }
    else
        add_batch_inplace(hidden, output);
    return {};
}

static void norm_fwd(const CompiledModel& model, const ActivationBuffer& input, ActivationBuffer& output)
{
    const auto& desc = model.descriptor;
    const auto& weight = model.weights.at(model.final_norm_weight);
    if (desc.final_norm == NormType::LayerNorm)
        forward_layer_norm(input, weight, model.weights.at(model.final_norm_bias), desc.norm_epsilon, output);
    else
        forward_rms_norm(input, weight, desc.norm_epsilon, output, desc.norm_weight_offset);
}

Result<void> Forward::project(const ActivationBuffer& input, bool defer_norm)
{
    auto& logits = work.logits;
    const auto backend = model.net.head_backend;
    const auto* op = model.operators.find_weight(model.lm_head_weight);
    if (defer_norm && backend == ExecutionBackend::Vulkan && op && op->bfloat16 && op->bfloat16->has_rms_norm_chain())
    {
        if (!op->bfloat16->forward(input, logits, true))
            return Error{ErrorCode::InternalError, "Vulkan LM head RMSNorm chain execution failed"};
        return {};
    }

    if (defer_norm)
        norm_fwd(model, input, work.staged_output);
    const ActivationBuffer& x = defer_norm ? work.staged_output : input;
    const auto& matrix = model.weights.at(model.lm_head_weight);
    const uint64_t flags = model.opt.optimization_flags;
    if (model.lm_head_bias != invalid_tensor_handle)
        forward_linear(matrix, model.weights.at(model.lm_head_bias), x, logits, flags, op, backend);
    else
        forward_linear(matrix, x, logits, flags, op, backend);

    const float cap = model.descriptor.logit_softcap;
    if (cap > 0.0f)
    {
        for (size_t row = 0; row < logits.rows(); ++row)
        {
            float* values = logits.row(row);
            for (uint32_t column = 0; column < logits.columns(); ++column)
                values[column] = cap * std::tanh(values[column] / cap);
        }
    }
    return {};
}

Result<void> Forward::publish(size_t rows)
{
    const auto& logits = work.logits;
    const size_t expected = want_logits ? (last_only ? 1 : rows) : 0;
    if (logits.rows() != expected || (want_logits && logits.columns() != model.descriptor.vocabulary_size))
        return Error{ErrorCode::InternalError, "invalid LM head output shape"};

    if (batch && want_logits)
    {
        // Device heads return all rows. A host projection may have gathered
        // only the requests that need logits.
        size_t src = 0;
        for (size_t i = 0; i < entries.size(); ++i)
        {
            auto* output = entries[i].logits;
            if (!output) continue;
            const float* data = logits.row(rows == entries.size() ? i : src++);
            output->assign(data, data + logits.columns());
        }
    }
    if (model.vulkan_runtime)
        record_vulkan_delta(model, initial, entries);
    return {};
}

Result<void> Forward::head(size_t requested, bool mtp)
{
    const size_t rows = input_ids.size();
    auto& logits = work.logits;
    if (pending)
    {
        std::string error;
        if (!pending->publish_head(logits, gpu, error))
            return Error{ErrorCode::InternalError, "resident Vulkan head continuation failed: " + error};
        pending.reset();
        return publish(rows);
    }
    if (gpu.active())
    {
        if (model.gpu_head && !mtp)
        {
            std::string error;
            if (!model.gpu_head->finish(want_logits, last_only, logits, gpu, error))
                return Error{ErrorCode::InternalError, "resident Vulkan head failed: " + error};
            return publish(rows);
        }
        auto ret = download();
        if (!ret) return ret;
    }
    if (gpu_chain)
    {
        if (!GatedResidualLayer_vulkan::finish(model, want_logits, last_only, logits, state.gated_residual_layer,
                                               mtp ? &state.draft.hidden : nullptr))
            return Error{ErrorCode::InternalError, "continuous gated residual Vulkan LM head execution failed"};
        return publish(rows);
    }

    const bool compact = batch && requested && requested < rows;
    bool normalized = false;
    if (latent.active())
    {
        const auto& head = model.operators.at_weight(model.hyper_head_function).layer_head;
        if (head && LatentLayer_vulkan::can_finish(latent, *head))
        {
            if (!LatentLayer_vulkan::finish(latent, *head, want_logits && !compact, last_only, hidden, logits))
                return Error{ErrorCode::InternalError, "continuous latent LM head execution failed"};
            if (!compact) return publish(rows);
            normalized = true;
        }
        else if (!LatentLayer_vulkan::materialize_hidden(latent, hidden))
            return Error{ErrorCode::InternalError, "cannot materialize final latent hidden state"};
    }
    if (!want_logits && !mtp) return publish(rows);

    const auto& desc = model.descriptor;
    const auto& weights = model.weights;
    const size_t tokens = batch ? 1 : rows;
    const bool gated = desc.hyper_connection_kind == HyperConnectionKind::GatedResidual;
    if (mtp && gated)
        std::copy_n(hidden.row(0), hidden.values().size(), state.draft.hidden.row(0));
    if (!normalized && desc.hyper_connection_kind != HyperConnectionKind::None)
    {
        auto& hyper = work.hc();
        const uint64_t flags = model.opt.optimization_flags;
        Result<void> ret;
        if (gated)
            ret = gr_head(hidden, weights, model.operators, model.gated_residual_head, desc, work.staged_output, hyper, flags);
        else
            ret = hc_head(hidden, weights.at(model.hyper_head_function), weights.at(model.hyper_head_scale),
                          weights.at(model.hyper_head_base), desc.hyper_connection_multiplier, desc.norm_epsilon,
                          desc.hyper_connection_epsilon, work.staged_output, hyper, flags);
        if (!ret)
            return ret.error();
        hidden.swap(work.staged_output);
    }
    // MTP consumes every final hidden row. Otherwise defer RMSNorm until
    // after selecting the rows to project, including partial batch output.
    const bool defer_norm = !normalized && !mtp && desc.final_norm == NormType::RmsNorm
                            && desc.hyper_connection_kind == HyperConnectionKind::None;
    if (!normalized && !defer_norm && desc.final_norm != NormType::None)
    {
        norm_fwd(model, hidden, work.staged_output);
        hidden.swap(work.staged_output);
    }
    if (mtp && !gated)
    {
        for (size_t i = 0; i < entries.size(); ++i)
            if (entries[i].state->draft.enabled)
                std::copy_n(hidden.row(i), tokens * desc.hidden_size, entries[i].state->draft.hidden.row(0));
    }
    if (!want_logits) return publish(rows);

    const ActivationBuffer* input = &hidden;
    if (compact)
    {
        auto& selected = work.staged_merged;
        selected.reset(requested, hidden.columns(), false);
        size_t dst = 0;
        for (size_t i = 0; i < rows; ++i)
            if (entries[i].logits)
                std::copy_n(hidden.row(i), hidden.columns(), selected.row(dst++));
        input = &selected;
    }
    auto ret = last_only && rows > 1 ? project(hidden.row_view(rows - 1), defer_norm) : project(*input, defer_norm);
    if (!ret) return ret;
    return publish(compact ? requested : rows);
}

static void embed_prompt(const CompiledModel& model, Span<const int32_t> input_ids, const PromptRows& prompt,
                         ActivationBuffer& hidden, std::vector<uint8_t>* mask)
{
    const size_t rows = input_ids.size();
    const size_t row_offset = prompt.offset;
    const auto embeddings = prompt.embeddings;
    const uint32_t width = model.descriptor.hidden_size;
    const size_t end = row_offset + rows;
    // A fully supplied chunk needs no token table lookup or dequantization.
    if (embeddings.front().row_begin <= row_offset
        && embeddings.front().value_count / width >= end - embeddings.front().row_begin)
        hidden.reset(rows, width, false);
    else
        forward_embedding(model.weights.at(model.token_embedding), input_ids, hidden, model.descriptor.embed_scale);

    if (mask)
        mask->assign(rows, 0);
    // Intersect in prompt coordinates. Later spans overwrite earlier rows.
    for (const MultimodalEmbeddingSpan& span : embeddings)
    {
        const size_t first = std::max<size_t>(row_offset, span.row_begin);
        const size_t last = std::min(end, span.row_begin + span.value_count / width);
        if (first >= last)
            continue;
        std::copy_n(span.values + (first - span.row_begin) * width, (last - first) * width, hidden.row(first - row_offset));
        if (mask)
        {
            const bool vision = !span.modality || (span.modality & (MmModImage | MmModVideo));
            std::fill_n(mask->data() + (first - row_offset), last - first, vision);
        }
    }
}

Result<void> Forward::resident(size_t count)
{
    const auto& plans = model.net.layer_plans;
    const bool partial = count < plans.size();
    auto& caches = work.attention_caches;
    // Single requests keep their layer table. An ordinary prefill can replace
    // it with repeated references to one layer. Batch order can change each step.
    if (batch || caches.size() != count || caches.front() != state.layers.data()
        || caches.back() != &state.layers[count - 1])
    {
        caches.resize(count * entries.size());
        for (size_t i = 0; i < count; ++i)
            for (size_t j = 0; j < entries.size(); ++j)
                caches[i * entries.size() + j] = &entries[j].state->layers[plans[i].layer_id];
    }

    auto& options = work.bank_options;
    options.resize(model.gpu_expert_bank_size ? count : 0);
    work.bank_ids.resize(options.size());
    uint64_t assignments = 0;
    for (size_t i = 0; i < options.size(); ++i)
    {
        const auto& moe = plans[i].moe;
        if (moe.experts.empty()) continue;
        options[i] = route_opt(model, moe, input_ids, work.bank_ids[i]);
        assignments += moe.top_k;
    }

    std::string error;
    if (!GpuSegment_vulkan::forward_resident(model, hidden, positions, caches, options, !partial && want_logits,
                                             !partial && last_only, work.logits, error, &gpu,
                                             static_cast<uint32_t>(count), batch ? 0 : state.planned_context))
        return Error{ErrorCode::InternalError, "resident graph chain failed: " + error};
    if (assignments)
    {
        if (!batch) assignments *= input_ids.size();
        for (const auto& entry : entries)
        {
            entry.statistics->expert_assignments += assignments;
            entry.statistics->expert_gpu_routes += assignments;
        }
    }
    return partial ? download() : publish(input_ids.size());
}

Result<void> Forward::run(const PromptRows* prompt, const uint64_t* host_slot)
{
    if (input_ids.empty())
        return Error{ErrorCode::InvalidArgument, "expected at least one input token"};
    auto& stats = *entries.front().statistics;
    const uint64_t position_offset = entries.front().position_offset;
    const auto& weights = model.weights;
    const auto& plans = model.net.layer_plans;
    const auto& desc = model.descriptor;
    const size_t rows = input_ids.size();
    const size_t tokens = batch ? 1 : rows;

    const Span<const int64_t> mrope_positions = prompt ? prompt->positions : Span<const int64_t>();
    const bool embeddings = prompt && !prompt->embeddings.empty();
    const bool mark_vision = embeddings && model.vision_routing;
    const bool use_segments = gpu_chain || (mrope_positions.empty() && !mark_vision);
    size_t first = 0;
    if (use_segments && model.resident_submission_rows)
        first = model.resident_bank_layers ? model.resident_bank_layers : plans.size();
    if (first > plans.size())
        return Error{ErrorCode::InternalError, "invalid resident layer count"};

    uint64_t context = batch ? 0 : state.planned_context;
    size_t requested = 0;
    bool speculative = false;
    for (const auto& entry : entries)
    {
        context = std::max(context, entry.position_offset + tokens);
        const uint64_t reserve = !batch && model.vulkan_runtime ? context : 0;
        if (!entry.state->prepare(model, tokens, entry.position_offset, reserve, first))
            return Error{ErrorCode::InternalError, "Session state is unavailable after a failed Vulkan Attention update"};
        speculative |= entry.state->draft.enabled;
        requested += entry.logits != nullptr;
    }
    if (!batch)
        state.planned_context = context;
    if (host_slot)
        gpu.reserve_host_output(*host_slot);
    else
    {
        PrefillMode mode = !batch && want_logits && !last_only ? PrefillMode::AllLogits : PrefillMode::LastLogits;
        if (prompt)
            mode = PrefillMode::Unpacked;
        auto slot = reserve_graph(model, tokens, context, static_cast<uint32_t>(entries.size()), mode);
        if (!slot)
            return slot.error();
        gpu.reserve_host_output(slot.value());
    }

    const bool mtp = speculative && model.speculative.kind == SpeculativeModelKind::Mtp;
    const bool predict = has_flag(model.opt.flags, OptionRouterPrediction);
    const bool fuse = use_segments && !speculative && !predict;
    if (gpu_chain && ((speculative && !mtp) || predict))
        return Error{ErrorCode::InvalidArgument, "continuous gated residual Vulkan execution does not support non-MTP speculative cache transactions or router prediction"};

#if NCNN_MOE_WITH_VULKAN
    if (gpu_chain)
    {
        // A single-row prefill tail still carries the reserved host slot.
        const bool decode = rows == 1 && position_offset && !host_slot && !prompt
                            && want_logits && !last_only && !speculative;
        state.gated_residual_layer.prepare(model, static_cast<uint32_t>(rows), decode);
    }
#endif
    if (!want_logits)
        work.logits.clear();
    if (model.vulkan_runtime)
        initial = get_vulkan_statistics(model.vulkan_runtime);

    if (embeddings)
        embed_prompt(model, input_ids, *prompt, hidden, mark_vision ? &work.vision_mask : nullptr);
    else
        forward_embedding(weights.at(model.token_embedding), input_ids, hidden, desc.embed_scale);
    const Span<const uint8_t> vision_mask = mark_vision ? Span<const uint8_t>(work.vision_mask) : Span<const uint8_t>();
    // The first gated Vulkan layer can broadcast one embedding per token
    // directly from the upload buffer.
    if (!gpu_chain || rows == 1 || first || speculative || (!model.gpu_segments.empty() && model.gpu_segments[0]))
        hyper_connection_expand(hidden, desc.hyper_connection_multiplier, work.staged_output);
    positions = batch ? Span<const uint64_t>(work.attention_positions) : Span<const uint64_t>(&entries.front().position_offset, 1);
    if (first)
    {
        if (speculative)
            return Error{ErrorCode::InternalError, "resident graph plan cannot consume speculative hidden captures"};
        auto ret = resident(first);
        if (!ret || first == plans.size()) return ret;
    }
    if (!batch && rows > 1 && model.vulkan_runtime && use_segments)
    {
        work.attention_positions.resize(rows);
        std::iota(work.attention_positions.begin(), work.attention_positions.end(), position_offset);
        positions = work.attention_positions;
    }

    const bool predict_row = predict && rows == 1 && model.expert_cache && model.opt.num_concurrent_sessions == 1;
    const bool profile = !batch && has_flag(model.opt.flags, OptionProfileExpertTime);
    uint64_t start = 0;
    uint64_t dispatch = 0;
    const auto measure = [&](uint64_t& elapsed, uint64_t* total, uint64_t& calls, uint64_t* layer_calls) {
        const uint64_t now = monotonic_time_us();
        const uint64_t after = get_vulkan_dispatches(model.vulkan_runtime);
        const uint64_t us = now >= start ? now - start : 0;
        const uint64_t count = after >= dispatch ? after - dispatch : 0;
        elapsed += us;
        calls += count;
        if (total) *total += us;
        if (layer_calls) *layer_calls += count;
        start = now;
        dispatch = after;
    };

    // An intermediate chunk needs only the last layer's attention state.
    // Keep the normal cache warmup for fully streamed experts. Changing
    // their batch boundaries can change the single-row reduction.
    const size_t banks = model.gpu_expert_banks.size();
    const bool skip_ffn = gpu_chain && !want_logits && host_slot && !prompt && rows > 1
                          && position_offset + rows < state.planned_context && !speculative
                          && banks && banks < plans.size() && plans.back().moe.token_experts == invalid_tensor_handle
                          && !is_host_expert_layer(model, plans.back().moe, plans.back().layer_id)
                          && (plans.size() > model.gpu_segments.size() || !model.gpu_segments[plans.size() - 1])
                          && !state.layers[plans.size() - 1].transaction.active;

    // Session totals include layers beyond the fixed profile array.
    LayerProfileTiming overflow;
    for (size_t i = first; i < plans.size(); ++i)
    {
        const CompiledLayerPlan& layer = plans[i];
        LayerProfileTiming* t = nullptr;
        if (profile)
        {
            t = i < NCNN_MOE_PROFILE_MAX_LAYERS ? &stats.layer_profile[i] : &overflow;
            start = monotonic_time_us();
            dispatch = get_vulkan_dispatches(model.vulkan_runtime);
        }
        if (layer.attention.kind != AttentionKind::None)
        {
            const bool cache_only = skip_ffn && i + 1 == plans.size();
            auto ret = attention(layer, mrope_positions, use_segments, fuse, cache_only);
            if (!ret) return ret;
            if (t)
            {
                if (layer.attention.kind == AttentionKind::GatedDeltaNet)
                    measure(t->gated_delta_microseconds, &stats.gated_delta_microseconds, stats.gated_delta_dispatches, &t->gated_delta_dispatches);
                else
                    measure(t->attention_microseconds, &stats.attention_microseconds, stats.attention_dispatches, &t->attention_dispatches);
            }
            if (cache_only)
            {
                layer_state.resize_experts(0);
                return publish(rows);
            }
            if (gpu_chain && state.gated_residual_layer.combined())
                continue;
        }
        if (layer.dense_ffn.down_weight != invalid_tensor_handle)
        {
            auto ret = dense(layer);
            if (!ret) return ret;
            if (t) measure(t->dense_ffn_microseconds, &stats.dense_ffn_microseconds, stats.other_dispatches, nullptr);
            if (!layer.moe.parallel_ffn)
                continue;
        }
        if (layer.moe.experts.empty())
            continue;

        // Fused attention already produced both the input and its routes.
        if (!layer_state.normalized_device)
        {
            auto ret = predict_row ? predict_router(layer) : router_fwd(model, layer, hidden, work);
            if (!ret) return ret;
            if (t) measure(t->router_microseconds, &stats.router_microseconds, stats.other_dispatches, nullptr);
            const auto options = route_opt(model, layer.moe, input_ids, work.explicit_expert_ids, vision_mask);
            ret = forward_router(layer_state.router_logits.values(), static_cast<uint32_t>(rows), options, layer_state.dispatch_plan);
            if (!ret) return ret;
        }
        if (predict_row)
            resolve_routes(model, layer, layer_state.dispatch_plan, state, stats);

        const bool capture = speculative && layer.capture_index != UINT32_MAX;
        auto ret = experts(layer, !capture && (!mtp || layer.layer_id != plans.size() - 1));
        if (!ret) return ret;
        if (t) measure(t->expert_microseconds, nullptr, stats.expert_dispatches, &t->expert_dispatches);

        ret = combine(layer, capture);
        if (!ret) return ret;
        layer_state.reset();
        if (capture)
            capture_draft(model, entries, hidden, layer.capture_index);
        if (t) measure(t->combine_microseconds, &stats.combine_microseconds, stats.other_dispatches, nullptr);
    }
    // Each completed MoE layer has already released its leases.
    layer_state.resize_experts(0);
    if (pending_predict)
        return Error{ErrorCode::InternalError, "forward ended before a Router prediction target"};

    return head(requested, mtp);
}

Result<void> forward_model(const CompiledModel& model,
                           Span<const int32_t> input_ids,
                           SessionStatistics& statistics,
                           SessionState& state,
                           uint64_t position_offset,
                           LogitsOutput logits_output,
                           bool verify,
                           const PromptRows* prompt,
                           const uint64_t* host_slot)
{
    const DecodeBatchEntry entry = {0, &statistics, &state, position_offset, nullptr};
    auto ret = Forward(model, {&entry, 1}, input_ids, logits_output).run(prompt, host_slot);
    if (!ret || !state.draft.enabled || verify)
        return ret;
    return update_speculative_context(model, statistics, state, input_ids);
}

Result<void> forward_decode_batch(const CompiledModel& model, Span<const DecodeBatchEntry> entries,
                                  BatchWorkspace& workspace)
{
    if (entries.empty() || entries.size() > UINT32_MAX)
        return Error{ErrorCode::InvalidArgument, "invalid decode batch size"};

    const bool single = entries.size() == 1 || model.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual;
    if (!single)
    {
        workspace.input_ids.resize(entries.size());
        workspace.attention_positions.resize(entries.size());
    }
    bool want_logits = false;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        const auto& entry = entries[i];
        if (!entry.statistics || !entry.state)
            return Error{ErrorCode::InvalidArgument, "decode batch entry is incomplete"};
        if (entry.position_offset == UINT64_MAX)
            return Error{ErrorCode::InvalidArgument, "decode position overflows"};
        if (entry.input_id < 0 || static_cast<uint32_t>(entry.input_id) >= model.descriptor.vocabulary_size)
            return Error{ErrorCode::InvalidArgument, "token id is outside the model vocabulary"};
        if (entry.logits)
        {
            entry.logits->clear();
            want_logits = true;
        }
        if (!single)
        {
            workspace.input_ids[i] = entry.input_id;
            workspace.attention_positions[i] = entry.position_offset;
        }
    }
    if (!single)
    {
        auto ret = Forward(model, entries, workspace.input_ids, want_logits ? LogitsOutput::All : LogitsOutput::None, &workspace).run();
        if (!ret)
            return ret;
    }
    else
    {
        // Gated residual chains and the final prompt use individual workspaces.
        for (const auto& entry : entries)
        {
            Forward pass(model, {&entry, 1}, {&entry.input_id, 1}, entry.logits ? LogitsOutput::All : LogitsOutput::None);
            auto ret = pass.run();
            if (!ret)
                return ret.error();
            if (entry.logits)
            {
                const auto values = entry.state->logits.values();
                entry.logits->assign(values.begin(), values.end());
            }
        }
    }
    if (model.speculative.enabled())
    {
        for (const auto& entry : entries)
        {
            if (!entry.state->draft.enabled)
                continue;
            auto ret = update_speculative_context(model, *entry.statistics, *entry.state, {&entry.input_id, 1});
            if (!ret)
                return ret;
        }
    }
    return {};
}

static void adapt_prefetch(RouterHistory& history, uint32_t top_k, const SessionStatistics& statistics)
{
    // The adaptive policy can only evaluate ranks with recorded timings.
    const uint32_t limit = std::min(top_k, maximum_expert_route_ranks);
    if (history.top_k != limit)
    {
        history.top_k = limit;
        history.width = std::min(2u, limit);
        history.decisions = 0;
        history.last_adjustment = 0;
    }
    ++history.decisions;
    if (history.decisions % 16 != 0)
        return;

    if (history.width > 1)
    {
        const uint32_t marginal_rank = history.width - 1;
        const uint64_t predictions = statistics.routing.expert_route_rank_predictions[marginal_rank];
        const uint64_t matches = statistics.routing.expert_route_rank_matches[marginal_rank];
        if (predictions >= 8 && matches * 3 < predictions)
        {
            --history.width;
            history.last_adjustment = history.decisions;
            return;
        }
    }
    if (history.decisions - history.last_adjustment < 64)
        return;
    if (history.width < history.top_k)
    {
        const uint32_t widest_prefetched_rank = history.width - 1;
        const uint64_t predictions = statistics.routing.expert_route_rank_predictions[widest_prefetched_rank];
        const uint64_t matches = statistics.routing.expert_route_rank_matches[widest_prefetched_rank];
        const uint32_t next_rank = history.width;
        const uint64_t demands = statistics.routing.expert_route_rank_demands[next_rank];
        const uint64_t queued_microseconds = statistics.routing.expert_route_rank_demand_queue_time_microseconds[next_rank];
        if (predictions >= 8
            && matches * 2 >= predictions
            && demands >= 8
            && queued_microseconds / demands >= 2000)
        {
            ++history.width;
            history.last_adjustment = history.decisions;
        }
    }
}

static void resolve_routes(const CompiledModel& model, const CompiledLayerPlan& layer,
                           const ExpertDispatchPlan& plan, SessionState& state, SessionStatistics& statistics)
{
    if (!state.prediction || state.prediction->predicted.empty())
        return;
    auto& predicted = state.prediction->predicted;

    // One batch per expert, even when multiple ranks select the same ID.
    // Resolve every demanded cache key, including ranks outside the counters.
    auto& keys = state.prediction->demanded;
    keys.resize(plan.batches.size());
    const size_t ranks = std::min<size_t>(predicted.size(), maximum_expert_route_ranks);
    for (size_t i = 0; i < plan.batches.size(); ++i)
    {
        const uint32_t id = plan.batches[i].expert_id;
        keys[i] = layer.moe.experts[id].cache_key;
        for (size_t rank = 0; rank < ranks; ++rank)
            statistics.routing.expert_route_rank_matches[rank] += predicted[rank] == id;
    }
    model.expert_cache->resolve_predictions(layer.layer_id, keys);
    predicted.clear();
}

static Result<void> run_predict(RouterPrediction& job, const ActivationBuffer& input)
{
    const auto& model = *job.model;
    const auto& layer = *job.target;
    const auto& moe = layer.moe;
    router_linear(model, moe, input, job.logits);
    ExpertDispatchOptions options;
    init_route_options(model, moe, options);
    auto ret = forward_router(job.logits.values(), 1, options, job.plan);
    if (!ret)
        return ret;

    job.ids.assign(job.width, UINT32_MAX);
    for (const auto& batch : job.plan.batches)
        for (const auto& route : batch.routes)
            if (route.rank < job.width)
                job.ids[route.rank] = batch.expert_id;
    for (uint32_t rank = 0; rank < job.width; ++rank)
    {
        const uint32_t id = job.ids[rank];
        if (id >= moe.experts.size() || moe.experts[id].gate_up_weight == invalid_tensor_handle)
        {
            job.ids[rank] = UINT32_MAX;
            continue;
        }
        const ExpertPlan& expert = moe.experts[id];
        if (expert.cache_key.empty())
            continue;
        // A missed prefetch is handled by the normal demand path.
        (void)model.expert_cache->prefetch_pair(model.weights.at(expert.gate_up_weight),
                                                model.weights.at(expert.down_weight),
                                                layer.layer_id, expert.cache_key, expert.cache_size);
    }
    return {};
}

static void apply_predict(const RouterPrediction& job, SessionStatistics& statistics)
{
    const auto& model = *job.model;
    const auto& layer = *job.target;
    for (size_t i = 0; i < job.ids.size() && i < maximum_expert_route_ranks; ++i)
        if (job.ids[i] != UINT32_MAX)
            ++statistics.routing.expert_route_rank_predictions[i];

    // Host-placed experts already consume their predicted host payloads.
    if (!model.expert_backend || !uses_vulkan(model.opt.hybrid_mode) || is_host_expert_layer(model, layer.moe, layer.layer_id))
        return;

    std::array<uint32_t, maximum_expert_route_ranks> admitted;
    auto end = admitted.begin();
    for (uint32_t id : job.ids)
    {
        if (id >= layer.moe.experts.size() || std::find(admitted.begin(), end, id) != end)
            continue;

        // Only file-backed MXFP4 pairs can use prediction admission. Reuse
        // the victim policy's validated weights, biases and activation.
        const ExpertPlan& expert = layer.moe.experts[id];
        const auto metadata = victim_metadata(model, expert, 1);
        if (!metadata.enabled) continue;
        const auto& gate = model.weights.at(expert.gate_up_weight);
        const auto& down = model.weights.at(expert.down_weight);
        if (!gate.mxfp4_file_storage || !down.mxfp4_file_storage) continue;

        const ExpertCachePairRequest request{&gate, &down, layer.layer_id, expert.cache_key, metadata, expert.cache_size};
        ExpertCacheLease lease;
        auto ready = model.expert_cache->try_acquire_ready_pairs({&request, 1}, {&lease, 1});
        if (!ready || !ready.value()) continue;

        model.expert_backend->admit({expert.cache_key,
                                     std::move(lease.gate_up),
                                     metadata.gate_up_bias,
                                     std::move(lease.down),
                                     metadata.down_bias,
                                     layer.layer_id,
                                     metadata.activation_limit,
                                     metadata.activation,
                                     {},
                                     nullptr,
                                     false});
        *end++ = id;
        if (end == admitted.end()) break;
    }
}

static void predict_async(void* userdata)
{
    RouterPrediction& job = *static_cast<RouterPrediction*>(userdata);
    try
    {
        job.result = run_predict(job, job.input);
    }
    catch (const std::exception& error)
    {
        job.result = Error{ErrorCode::InternalError, std::string("Router prediction failed: ") + error.what()};
    }
    catch (...)
    {
        job.result = Error{ErrorCode::InternalError, "Router prediction failed"};
    }
}

Result<void> Forward::predict_router(const CompiledLayerPlan& layer)
{
    SessionStatistics& statistics = *entries.front().statistics;
    // The worker must finish before this layer uses the same router weights.
    if (pending_predict && pending_predict->target->layer_id <= layer.layer_id)
    {
        RouterPrediction& job = *pending_predict;
        if (job.target != &layer)
            return Error{ErrorCode::InternalError, "Router prediction completed after its target layer"};
        job.worker->wait();
        pending_predict = nullptr;
        if (!job.result) return job.result.error();
        apply_predict(job, statistics);
    }

    auto ret = router_fwd(model, layer, hidden, work);
    if (!ret) return ret;
    if (state.prediction && state.prediction->target == &layer)
        state.prediction->predicted.swap(state.prediction->ids);
    if (pending_predict || layer.moe.router_weight == invalid_tensor_handle || layer.moe.token_experts != invalid_tensor_handle)
        return {};

    const auto& plans = model.net.layer_plans;
    size_t next = static_cast<size_t>(layer.layer_id) + 1;
    for (; next < plans.size(); ++next)
    {
        const auto& moe = plans[next].moe;
        if (moe.router_weight != invalid_tensor_handle && moe.token_experts == invalid_tensor_handle
            && moe.top_k && !moe.experts.empty())
            break;
    }
    if (next == plans.size()) return {};

    if (!state.prediction)
        state.prediction.reset(new RouterPrediction);
    RouterPrediction& job = *state.prediction;
    job.model = &model;
    job.target = &plans[next];
    job.width = job.target->moe.top_k;
    if (has_flag(model.opt.flags, OptionRankAdaptivePrefetch))
    {
        if (job.history.empty())
            job.history.resize(plans.size());
        RouterHistory& history = job.history[layer.layer_id];
        adapt_prefetch(history, job.width, statistics);
        job.width = history.width;
    }
    if (has_flag(model.opt.flags, OptionAsyncRouterPrediction))
    {
        try
        {
            if (!job.worker) job.worker.reset(new CpuTaskWorker);
            job.input = layer_state.normalized;
            if (job.worker->try_submit(predict_async, &job))
            {
                pending_predict = &job;
                return {};
            }
        }
        catch (...)
        {
            // The calling thread can still run the prediction.
        }
    }

    ret = run_predict(job, layer_state.normalized);
    if (ret)
        apply_predict(job, statistics);
    return ret;
}

} // namespace moe
} // namespace ncnn
