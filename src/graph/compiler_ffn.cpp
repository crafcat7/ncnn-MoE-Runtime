#include "compiler_internal.h"

#include "backends/vulkan/expert/backend.h"
#include "engine/expert.h"
#include "ncnn/moe/compat.h"

#include <memory>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace ncnn {
namespace moe {

static Result<void> set_expert_size(const WeightStore& weights, ExpertPlan& expert)
{
    const uint32_t handles[] = {
        expert.gate_weight,
        expert.up_weight,
        expert.gate_up_weight,
        expert.down_weight,
        expert.gate_bias,
        expert.up_bias,
        expert.gate_up_bias,
        expert.down_bias,
    };
    uint64_t size = 0;
    for (uint32_t handle : handles)
    {
        if (handle == invalid_tensor_handle)
            continue;
        auto stored = tensor_storage_size(weights.at(handle));
        if (!stored)
            return stored.error();
        if (stored.value() > std::numeric_limits<uint64_t>::max() - size)
            return Error{ErrorCode::InvalidModel, "Expert weight size overflows"};
        size += stored.value();
    }
    expert.weight_size = size;
    return {};
}

static Result<void> compile_shared_expert(WeightBinding& w,
                                          const MoeModelDescriptor& descriptor, const MoeDescriptor& moe,
                                          ExpertPlan& shared)
{
    const uint32_t intermediate = moe.shared_intermediate_size != 0
                                      ? moe.shared_intermediate_size
                                      : moe.intermediate_size;
    shared.activation = moe.activation;
    shared.layout = moe.shared_expert_layout;
    shared.activation_limit = moe.activation_limit;
    Result<void> ret;
    if (shared.layout != ExpertLayout::UpDown)
    {
        ret = w.linear("shared_expert.gate.weight", {intermediate, descriptor.hidden_size}, shared.gate_weight);
        if (!ret)
            return ret.error();
    }
    ret = w.linear("shared_expert.up.weight", {intermediate, descriptor.hidden_size}, shared.up_weight);
    if (!ret)
        return ret.error();
    ret = w.linear("shared_expert.down.weight", {descriptor.hidden_size, intermediate}, shared.down_weight);
    if (!ret)
        return ret.error();
    return set_expert_size(w.store, shared);
}

static Result<void> finalize_expert(WeightBinding& proj, ExpertPlan& expert,
                                    const MoeDescriptor& moe, bool use_file_backed_experts,
                                    const MappedExpert* mapped, WeightMapping::iterator up_source,
                                    WeightMapping::iterator bias_source, bool packed)
{
    WeightStore& weights = proj.store;
    const bool join = up_source != proj.mapping.end();
    const TensorHandle primary = ffn_cache_primary_weight(expert);
    const bool split = primary == invalid_tensor_handle;
    const TensorData& first = weights.at(split ? expert.gate_weight : primary);
    const TensorData& down = weights.at(expert.down_weight);
    const TensorData* up = join ? &up_source->second : (split ? &weights.at(expert.up_weight) : nullptr);
    const bool qnk = is_qnk_dtype(first.dtype) || is_qnk_dtype(down.dtype) || (up && is_qnk_dtype(up->dtype));
    const bool allow_bf16 = has_flag(moe.flags, MoeDescriptorFileBackedExperts);
    bool cacheable = mapped || ((allow_bf16 || first.dtype != DType::BFloat16) && is_file_expert_pair(first, down, expert.layout));
    if (join)
    {
        if (!mapped)
        {
            auto status = check_qnk_expert(first, *up, down);
            if (!status)
                return status;
        }
        const uint32_t rows = first.shape[0];
        const uint32_t packed_rows = rows * 2;
        TensorData combined_bias;
        const bool has_gate_bias = expert.gate_bias != invalid_tensor_handle;
        const bool has_up_bias = bias_source != proj.mapping.end();
        if (has_gate_bias != has_up_bias)
            return Error{ErrorCode::InvalidModel, "Qn_K gate/up Expert biases must be paired"};
        if (has_gate_bias)
        {
            const TensorData& gate_bias = weights.at(expert.gate_bias);
            const TensorData& up_bias = bias_source->second;
            if (gate_bias.dtype != up_bias.dtype
                || (gate_bias.dtype != DType::Float32 && gate_bias.dtype != DType::BFloat16)
                || gate_bias.shape.size() != 1 || gate_bias.shape[0] != rows
                || up_bias.shape != gate_bias.shape)
            {
                return Error{ErrorCode::InvalidModel,
                             "Qn_K gate/up Expert biases must have matching BF16 or F32 shapes"};
            }
            combined_bias.dtype = gate_bias.dtype;
            combined_bias.shape = {packed_rows};
            if (gate_bias.dtype == DType::Float32)
            {
                const Span<const float> gate_values = gate_bias.float32_values();
                const Span<const float> up_values = up_bias.float32_values();
                if (gate_values.size() != rows || up_values.size() != rows)
                    return Error{ErrorCode::InvalidModel, "invalid Qn_K gate/up F32 Expert bias data"};
                combined_bias.float32_data.reserve(static_cast<size_t>(rows) * 2);
                combined_bias.float32_data.insert(combined_bias.float32_data.end(), gate_values.begin(), gate_values.end());
                combined_bias.float32_data.insert(combined_bias.float32_data.end(), up_values.begin(), up_values.end());
            }
            else
            {
                const Span<const uint16_t> gate_values = gate_bias.bfloat16_values();
                const Span<const uint16_t> up_values = up_bias.bfloat16_values();
                if (gate_values.size() != rows || up_values.size() != rows)
                    return Error{ErrorCode::InvalidModel, "invalid Qn_K gate/up BF16 Expert bias data"};
                combined_bias.bfloat16_data.reserve(static_cast<size_t>(rows) * 2);
                combined_bias.bfloat16_data.insert(combined_bias.bfloat16_data.end(), gate_values.begin(), gate_values.end());
                combined_bias.bfloat16_data.insert(combined_bias.bfloat16_data.end(), up_values.begin(), up_values.end());
            }
        }

        TensorData& gate = weights.at_mutable(expert.gate_weight);
        const auto& a = gate.mxfp4_file_storage;
        const auto& b = up->mxfp4_file_storage;
        // A custom adapter can publish a truly const range or keep a weak alias.
        // Only consume unpublished ranges created by the built-in loader.
        const bool reuse = mapped && mapped->own_files && a.use_count() == 1 && b.use_count() == 1;
        auto file = reuse ? std::const_pointer_cast<WeightStorage>(a) : std::make_shared<WeightStorage>(*a);
        file->secondary_blocks_path = b->blocks_path;
        file->secondary_blocks_offset = b->blocks_offset;
        file->secondary_blocks_size = b->blocks_size;
        gate.shape[0] = packed_rows;
        gate.mxfp4_file_storage = std::move(file);
        proj.mapping.erase(up_source);
        expert.gate_up_weight = expert.gate_weight;
        expert.gate_weight = invalid_tensor_handle;
        expert.layout = ExpertLayout::PackedGateUpDown;
        if (has_gate_bias)
        {
            weights.at_mutable(expert.gate_bias) = std::move(combined_bias);
            proj.mapping.erase(bias_source);
            expert.gate_up_bias = expert.gate_bias;
            expert.gate_bias = invalid_tensor_handle;
        }
        cacheable = true;
    }
    else if (use_file_backed_experts && !cacheable)
    {
        if (qnk)
            return Error{ErrorCode::UnsupportedModel, "on-demand Qn_K Experts require file-backed Qn_K gate/up and down matrices"};
        if (first.dtype == DType::MxFp4 || down.dtype == DType::MxFp4)
            return Error{ErrorCode::InvalidModel, "on-demand MXFP4 Expert weights must remain file-backed"};
        if (allow_bf16)
            return Error{ErrorCode::InvalidModel, "file-backed BF16 Expert weights must remain memory-mapped"};
    }
    else if (!use_file_backed_experts && (is_deferred_f32_bf16(first) || is_deferred_f32_bf16(down)))
    {
        return Error{ErrorCode::InvalidModel, "deferred F32-to-BF16 Expert weights require on-demand file-backed execution"};
    }

    if (expert.gate_up_weight != invalid_tensor_handle
        && (is_qnk_dtype(first.dtype) || first.dtype == DType::Float32 || down.dtype == DType::Float32))
    {
        weights.at_mutable(expert.gate_up_weight).qnk_interleave_rows = expert.layout == ExpertLayout::InterleavedGateUpDown;
    }
    // Merging split Qn_K can discard a second column map or bias storage.
    // Auxiliary adapter entries affect the budget but not this bound FFN.
    const uint32_t projections = split ? 3 : 2;
    const bool bias = has_flag(moe.flags, MoeDescriptorProjectionBias);
    if (mapped && mapped->count == projections * (bias ? 2 : 1)
        && !(split && (bias || !first.input_column_indices.empty())))
        expert.weight_size = mapped->total;
    else
    {
        auto sized = set_expert_size(weights, expert);
        if (!sized)
            return sized.error();
    }
    if (cacheable)
    {
        auto bytes = expert_pair_size(first, down, packed);
        if (!bytes)
            return bytes.error();
        expert.cache_size = bytes.value();
        expert.cache_key.id = expert.down_weight;
        return {};
    }

    const auto quantized = [](DType dtype) {
        return dtype == DType::Int4 || dtype == DType::Float8E4M3;
    };
    const auto resident = [](DType dtype) {
        return dtype == DType::BFloat16 || dtype == DType::Float32 || dtype == DType::MxFp4;
    };
    if (qnk || quantized(first.dtype) || quantized(down.dtype) || (up && quantized(up->dtype))
        || (resident(first.dtype) && resident(down.dtype) && (!up || resident(up->dtype))))
        expert.cache_key.id = expert.down_weight;
    return {};
}

Result<void> compile_moe_layer(CompiledModel& compiled, WeightBinding& w,
                               const LayerDescriptor& layer, CompiledLayerPlan& layer_plan,
                               bool use_file_backed_experts, const MappedExpert* experts)
{
    const MoeDescriptor& moe = layer.moe;
    MoeBlockPlan& plan = layer_plan.moe;
    plan.top_k = moe.top_k;
    plan.router_group_count = moe.router_group_count;
    plan.router_top_k_groups = moe.router_top_k_groups;
    plan.score_function = moe.score_function;
    plan.normalization = moe.normalization;
    plan.routed_scaling_factor = moe.routed_scaling_factor;
    plan.jitter = moe.jitter;
    plan.has_shared_expert = moe.shared_expert_count != 0;

    if (layer.pre_ffn_norm != NormType::None)
    {
        auto ret = w.tensor("pre_ffn_norm.weight", {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype, plan.pre_ffn_norm_weight);
        if (!ret)
            return ret;
        if (layer.pre_ffn_norm == NormType::LayerNorm)
        {
            ret = w.tensor("pre_ffn_norm.bias", {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype, plan.pre_ffn_norm_bias);
            if (!ret)
                return ret;
        }
    }

    auto ret = w.linear("router.weight", {moe.expert_count, compiled.descriptor.hidden_size}, plan.router_weight);
    if (!ret)
        return ret.error();
    if (has_flag(moe.flags, MoeDescriptorRouterNorm))
    {
        // Scale-free RMSNorm followed by the checkpoint's router scale and
        // hidden_size^-0.5. The adapter folds both scales into this weight.
        ret = w.tensor("router.norm.weight",
                       {compiled.descriptor.hidden_size},
                       DType::Float32,
                       plan.router_norm);
        if (!ret)
            return ret.error();
    }
    if (has_flag(moe.flags, MoeDescriptorPerExpertScale))
    {
        ret = w.tensor("router.expert_scale", {moe.expert_count}, DType::Float32, plan.expert_scale);
        if (!ret)
            return ret.error();
    }

    const bool draft = layer_plan.layer_id >= compiled.descriptor.layers.size();
    const bool dspark = draft && compiled.speculative.kind == SpeculativeModelKind::DSpark;
    if (has_flag(moe.flags, MoeDescriptorRouterBias))
    {
        if (!dspark && moe.score_function == RouterScoreFunction::Softmax)
        {
            ret = w.tensor("router.bias", {moe.expert_count}, compiled.descriptor.activation_dtype, plan.router_bias);
        }
        else
        {
            ret = w.tensor("router.selection_bias", {moe.expert_count}, DType::Float32, plan.router_selection_bias);
        }
        if (!ret)
            return ret.error();
    }
    if (!draft && layer_plan.layer_id < compiled.descriptor.hash_routing_layer_count)
    {
        ret = w.tensor("router.token_experts", {compiled.descriptor.vocabulary_size, moe.top_k}, DType::Int64, plan.token_experts);
        if (!ret)
            return ret.error();
    }
    if (!draft)
    {
        ret = w.tensor("router.selection_bias_vl", {moe.expert_count}, DType::Float32, plan.router_selection_bias_vl, true);
        if (!ret)
            return ret;
        if (plan.router_selection_bias_vl != invalid_tensor_handle)
            compiled.vision_routing = true;
    }
    if (plan.has_shared_expert)
    {
        if (moe.shared_expert_count != 1)
            return Error{ErrorCode::UnsupportedModel, "the CPU runtime supports one shared Expert per MoE block"};
        ret = compile_shared_expert(w, compiled.descriptor, moe,
                                    plan.shared_expert);
        if (!ret)
            return ret.error();
        plan.shared_expert.residency_group = layer_plan.layer_id;
        if (has_flag(moe.flags, MoeDescriptorSharedExpertGate))
        {
            ret = w.linear("shared_expert.router_gate.weight", {1, compiled.descriptor.hidden_size}, plan.shared_expert_gate_weight);
            if (!ret)
                return ret.error();
        }
    }

    WeightBinding proj{w.store, w.mapping, w.prefix + "experts.", {}};
    const size_t base = proj.prefix.size();
    const bool packed = has_flag(compiled.opt.optimization_flags, OptimizationCpuPackedWeights);
    std::vector<ExpertPlan> bound;
    bound.reserve(moe.expert_count);
    for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
    {
        const MappedExpert* mapped = experts && experts[expert_id].ready ? &experts[expert_id] : nullptr;
        if (!mapped || has_flag(moe.flags, MoeDescriptorProjectionBias))
        {
            proj.prefix.resize(base);
            proj.prefix.append(std::to_string(expert_id)).append(".");
        }

        bound.emplace_back();
        ExpertPlan& expert = bound.back();
        expert.activation = moe.activation;
        expert.activation_limit = moe.activation_limit;
        expert.layout = moe.layout;
        // A draft can mix split and interleaved experts within one layer.
        if (dspark || expert.layout == ExpertLayout::InterleavedGateUpDown || expert.layout == ExpertLayout::PackedGateUpDown)
        {
            ret = proj.bind(mapped ? mapped->first : proj.find("gate_up.weight"),
                            {moe.intermediate_size * 2, compiled.descriptor.hidden_size}, expert.gate_up_weight, nullptr, dspark);
            if (!ret)
                return ret;
            if (dspark)
                expert.layout = expert.gate_up_weight == invalid_tensor_handle ? ExpertLayout::GateUpDown : ExpertLayout::InterleavedGateUpDown;
        }
        if (expert.layout == ExpertLayout::GateUpDown)
        {
            ret = proj.bind(mapped ? mapped->first : proj.find("gate.weight"),
                            {moe.intermediate_size, compiled.descriptor.hidden_size}, expert.gate_weight, nullptr);
            if (!ret)
                return ret.error();
        }

        // The merged projection keeps Gate's handle. Keep Up in the mapping
        // until all matrices and biases have been validated.
        auto up = proj.mapping.end();
        auto up_bias = proj.mapping.end();
        if (expert.gate_up_weight == invalid_tensor_handle)
        {
            auto it = mapped ? mapped->up : proj.find("up.weight");
            const std::initializer_list<uint32_t> shape = {moe.intermediate_size, compiled.descriptor.hidden_size};
            if (use_file_backed_experts && expert.gate_weight != invalid_tensor_handle
                && is_qnk_dtype(compiled.weights.at(expert.gate_weight).dtype))
            {
                up = it;
                ret = proj.check(up, shape, nullptr);
            }
            else
            {
                ret = proj.bind(it, shape, expert.up_weight, nullptr);
            }
            if (!ret)
                return ret.error();
        }

        ret = proj.bind(mapped ? mapped->down : proj.find("down.weight"),
                        {compiled.descriptor.hidden_size, moe.intermediate_size}, expert.down_weight, nullptr);
        if (!ret)
            return ret.error();

        if (has_flag(moe.flags, MoeDescriptorProjectionBias))
        {
            if (expert.gate_up_weight != invalid_tensor_handle)
                ret = proj.tensor("gate_up.bias", {moe.intermediate_size * 2}, compiled.descriptor.activation_dtype, expert.gate_up_bias);
            else
            {
                ret = proj.tensor("gate.bias", {moe.intermediate_size}, compiled.descriptor.activation_dtype, expert.gate_bias);
                if (!ret)
                    return ret.error();
                if (up != proj.mapping.end())
                {
                    up_bias = proj.find("up.bias");
                    ret = proj.check(up_bias, {moe.intermediate_size}, &compiled.descriptor.activation_dtype);
                }
                else
                    ret = proj.tensor("up.bias", {moe.intermediate_size}, compiled.descriptor.activation_dtype, expert.up_bias);
            }
            if (!ret)
                return ret.error();
            ret = proj.tensor("down.bias", {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype, expert.down_bias);
            if (!ret)
                return ret.error();
        }
        ret = finalize_expert(proj, expert, moe, use_file_backed_experts, mapped, up, up_bias, packed);
        if (!ret)
            return ret.error();
    }

    if (layer.dense.enabled())
    {
        plan.parallel_ffn = true;
        ret = w.tensor("dense_post_ffn_norm.weight",
                       {compiled.descriptor.hidden_size},
                       compiled.descriptor.activation_dtype,
                       plan.dense_post_norm);
        if (!ret)
            return ret;
        ret = w.tensor("moe_post_ffn_norm.weight",
                       {compiled.descriptor.hidden_size},
                       compiled.descriptor.activation_dtype,
                       plan.route_post_norm);
        if (!ret)
            return ret;
        ret = w.tensor("post_ffn_norm.weight",
                       {compiled.descriptor.hidden_size},
                       compiled.descriptor.activation_dtype,
                       plan.post_norm);
        if (!ret)
            return ret;
        ret = w.tensor("output_scale", {1}, compiled.descriptor.activation_dtype, plan.output_scale);
        if (!ret)
            return ret;
    }
    plan.experts = std::move(bound);
    return {};
}

Result<void> compile_dense_layer(CompiledModel& compiled, WeightBinding& w,
                                 const LayerDescriptor& layer, CompiledLayerPlan& layer_plan,
                                 bool use_vulkan_experts)
{
    const bool parallel_ffn = layer.moe.expert_count != 0;
    const uint32_t hidden_size = compiled.descriptor.hidden_size;
    auto status = w.tensor(parallel_ffn ? "dense_pre_ffn_norm.weight" : "pre_ffn_norm.weight",
                           {hidden_size}, compiled.descriptor.activation_dtype,
                           layer_plan.dense_pre_ffn_norm_weight);
    if (!status)
        return status.error();
    if (layer.pre_ffn_norm == NormType::LayerNorm)
    {
        status = w.tensor(parallel_ffn ? "dense_pre_ffn_norm.bias" : "pre_ffn_norm.bias",
                          {hidden_size}, compiled.descriptor.activation_dtype,
                          layer_plan.dense_pre_ffn_norm_bias);
        if (!status)
            return status.error();
    }
    ExpertPlan& ffn = layer_plan.dense_ffn;
    ffn.activation = layer.dense.activation;
    ffn.layout = layer.dense.layout;
    if (ffn.layout != ExpertLayout::UpDown)
    {
        status = w.linear("ffn.gate.weight",
                          {layer.dense.intermediate_size, hidden_size},
                          ffn.gate_weight);
        if (!status)
            return status.error();
    }
    status = w.linear("ffn.up.weight", {layer.dense.intermediate_size, hidden_size}, ffn.up_weight);
    if (!status)
        return status.error();
    status = w.linear("ffn.down.weight", {hidden_size, layer.dense.intermediate_size}, ffn.down_weight);
    if (!status)
        return status.error();
    status = set_expert_size(compiled.weights, ffn);
    if (!status)
        return status.error();
    if (use_vulkan_experts && uses_vulkan(compiled.opt.hybrid_mode)
        && ffn.gate_weight != invalid_tensor_handle
        && ffn.activation != ExpertActivation::Relu2
        && support_vulkan_expert(ffn, compiled.weights.at(ffn.gate_weight), compiled.weights.at(ffn.down_weight),
                                 compiled.opt.optimization_flags, &compiled.weights.at(ffn.up_weight)))
    {
        const uint64_t device_size = quant_expert_bytes(compiled.weights.at(ffn.gate_weight),
                                                        &compiled.weights.at(ffn.up_weight),
                                                        compiled.weights.at(ffn.down_weight),
                                                        layer_plan.vulkan_device_index, compiled.vulkan_runtime,
                                                        compiled.opt.optimization_flags);
        if (device_size != 0)
        {
            ffn.residency_group = layer_plan.layer_id;
            ffn.use_gpu_cache = true;
            ffn.weight_size = device_size;
            ffn.cache_key.id = ffn.down_weight;
        }
    }
    return {};
}

} // namespace moe
} // namespace ncnn