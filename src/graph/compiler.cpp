#include "compiler.h"

#include "compiler_internal.h"
#include "engine/expert.h"
#include "kernels/qnk.h"
#include "models/tensornames.h"
#include "backends/vulkan/net/model.h"
#include "backends/vulkan/net/segment.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

namespace ncnn {
namespace moe {

Result<void> validate_model_descriptor(const MoeModelDescriptor& descriptor)
{
    if (descriptor.model_type.empty())
        return Error{ErrorCode::InvalidModel, "model descriptor model_type cannot be empty"};
    if (descriptor.layers.empty())
        return Error{ErrorCode::InvalidModel, "model descriptor requires at least one layer"};
    if (descriptor.layers.size() > std::numeric_limits<uint32_t>::max())
        return Error{ErrorCode::InvalidModel, "model descriptor layer count exceeds uint32 range"};
    if (descriptor.vocabulary_size == 0 || descriptor.hidden_size == 0 || descriptor.intermediate_size == 0)
    {
        return Error{ErrorCode::InvalidModel, "model descriptor dimensions must be non-zero"};
    }
    if (!std::isfinite(descriptor.embed_scale) || descriptor.embed_scale <= 0.0f)
        return Error{ErrorCode::InvalidModel, "embedding scale must be finite and positive"};
    if (!std::isfinite(descriptor.logit_softcap) || descriptor.logit_softcap < 0.0f)
        return Error{ErrorCode::InvalidModel, "final logit softcap must be finite and non-negative"};
    const bool has_moe = std::any_of(descriptor.layers.begin(), descriptor.layers.end(), [](const LayerDescriptor& layer) {
        return layer.moe.expert_count != 0;
    });
    if (has_moe ? descriptor.expert_count == 0 || descriptor.experts_per_token == 0
                : descriptor.expert_count != 0 || descriptor.experts_per_token != 0)
        return Error{ErrorCode::InvalidModel, "model expert dimensions do not match its FFN layers"};
    if (!std::isfinite(descriptor.norm_epsilon) || descriptor.norm_epsilon <= 0.0f)
        return Error{ErrorCode::InvalidModel, "norm_epsilon must be finite and positive"};
    const uint32_t layer_count = static_cast<uint32_t>(descriptor.layers.size());
    if (descriptor.speculative_layer_count > std::numeric_limits<uint32_t>::max() - layer_count)
        return Error{ErrorCode::InvalidModel, "model descriptor speculative layer IDs overflow"};
    if (descriptor.speculative_layer_count == 0)
    {
        if (descriptor.speculative_kind != SpeculativeModelKind::None
            || !descriptor.speculative_target_layer_ids.empty())
        {
            return Error{ErrorCode::InvalidModel, "speculative fields require speculative layers"};
        }
    }
    else if (descriptor.speculative_kind != SpeculativeModelKind::Mtp
             && descriptor.speculative_kind != SpeculativeModelKind::DSpark)
    {
        return Error{ErrorCode::InvalidModel, "speculative layer kind is not configured"};
    }
    if (descriptor.speculative_kind == SpeculativeModelKind::DSpark)
    {
        const std::vector<uint32_t>& targets = descriptor.speculative_target_layer_ids;
        for (auto target = targets.begin(); target != targets.end(); ++target)
        {
            if (*target >= layer_count)
                return Error{ErrorCode::InvalidModel, "speculative target layer ID is out of range"};
            if (std::find(targets.begin(), target, *target) != target)
            {
                return Error{ErrorCode::InvalidModel, "speculative target layer IDs contain duplicates"};
            }
        }
    }
    for (const LayerDescriptor& layer : descriptor.layers)
    {
        const MoeDescriptor& moe = layer.moe;
        const bool dense_enabled = layer.dense.enabled();
        const bool moe_enabled = moe.expert_count != 0;
        if (!dense_enabled && !moe_enabled && layer.attention.kind == AttentionKind::None)
            return Error{ErrorCode::InvalidModel, "layer must declare an attention mixer, dense FFN, or MoE FFN"};
        if (dense_enabled)
        {
            if (moe_enabled && !has_flag(moe.flags, MoeDescriptorParallelFfn))
                return Error{ErrorCode::InvalidModel, "dense FFN cannot also declare MoE experts"};
            if (moe_enabled && moe.shared_expert_count != 0)
                return Error{ErrorCode::InvalidModel, "parallel FFN FFN cannot also declare a shared Expert"};
            if (descriptor.hyper_connection_kind != HyperConnectionKind::None || descriptor.speculative_layer_count != 0)
                return Error{ErrorCode::UnsupportedModel, "dense FFN requires standard residual connections and target-only execution"};
            if (layer.dense.activation != ExpertActivation::Silu
                && layer.dense.activation != ExpertActivation::Relu
                && layer.dense.activation != ExpertActivation::Relu2
                && layer.dense.activation != ExpertActivation::Gelu
                && layer.dense.activation != ExpertActivation::GeluTanh)
                return Error{ErrorCode::InvalidModel, "dense FFN has an invalid activation"};
            if (layer.dense.layout != ExpertLayout::GateUpDown && layer.dense.layout != ExpertLayout::UpDown)
                return Error{ErrorCode::InvalidModel, "dense FFN has an invalid layout"};
            for (DType dtype : {layer.dense.gate_weight_dtype, layer.dense.up_weight_dtype, layer.dense.down_weight_dtype})
            {
                if (dtype == DType::Int8 || !is_linear_weight(dtype))
                    return Error{ErrorCode::UnsupportedModel, "dense FFN weights must use float32, bfloat16, INT4, FP8, MXFP4, or native GGML blocks"};
            }
        }
        if (moe_enabled)
        {
            if (moe.top_k == 0 || moe.top_k > moe.expert_count)
                return Error{ErrorCode::InvalidModel, "invalid expert_count/top_k"};
            if (moe.router_group_count != 0 || moe.router_top_k_groups != 0)
            {
                const uint32_t groups = moe.router_group_count;
                if (groups == 0 || moe.router_top_k_groups == 0 || moe.router_top_k_groups > groups
                    || moe.expert_count % groups != 0
                    || moe.top_k > moe.expert_count / groups * moe.router_top_k_groups)
                {
                    return Error{ErrorCode::InvalidModel, "invalid group-limited routing dimensions"};
                }
            }
            if (moe.intermediate_size == 0)
                return Error{ErrorCode::InvalidModel, "intermediate_size must be non-zero"};
            if (moe.expert_count != descriptor.expert_count
                || moe.top_k != descriptor.experts_per_token
                || moe.intermediate_size != descriptor.intermediate_size)
            {
                return Error{ErrorCode::InvalidModel, "layer MoE dimensions do not match the model descriptor"};
            }
            if (moe.normalization != RouterNormalization::None
                && moe.normalization != RouterNormalization::SelectedExperts)
                return Error{ErrorCode::InvalidModel, "model descriptor layer has an invalid router normalization"};
            const uint32_t known_flags = MoeDescriptorRouterBias
                                         | MoeDescriptorProjectionBias
                                         | MoeDescriptorSharedExpertGate
                                         | MoeDescriptorFileBackedExperts
                                         | MoeDescriptorParallelFfn
                                         | MoeDescriptorRouterNorm
                                         | MoeDescriptorPerExpertScale;
            if ((moe.flags & ~known_flags) != 0)
                return Error{ErrorCode::InvalidModel, "model descriptor layer has unknown MoE flags"};
            if (moe.score_function != RouterScoreFunction::Softmax
                && moe.score_function != RouterScoreFunction::Sigmoid
                && moe.score_function != RouterScoreFunction::SqrtSoftplus
                && moe.score_function != RouterScoreFunction::SparseMixer)
                return Error{ErrorCode::InvalidModel, "model descriptor layer has an invalid router score function"};
            if (moe.score_function == RouterScoreFunction::SparseMixer
                && (moe.top_k != 2 || !std::isfinite(moe.jitter) || moe.jitter < 0.f))
                return Error{ErrorCode::InvalidModel, "sparse mixer requires top_k 2 and a finite non-negative jitter"};
            if (moe.activation != ExpertActivation::Relu
                && moe.activation != ExpertActivation::Relu2
                && moe.activation != ExpertActivation::Silu
                && moe.activation != ExpertActivation::Gelu
                && moe.activation != ExpertActivation::GeluTanh
                && moe.activation != ExpertActivation::ClampedSilu
                && moe.activation != ExpertActivation::DeepSeekSwiGlu
                && moe.activation != ExpertActivation::GptOssSwiGlu)
                return Error{ErrorCode::InvalidModel, "model descriptor layer has an invalid expert activation"};
            if (moe.layout != ExpertLayout::UpDown
                && moe.layout != ExpertLayout::GateUpDown
                && moe.layout != ExpertLayout::PackedGateUpDown
                && moe.layout != ExpertLayout::InterleavedGateUpDown)
                return Error{ErrorCode::InvalidModel, "model descriptor layer has an invalid expert layout"};
            if (moe.shared_expert_count != 0
                && moe.shared_expert_layout != ExpertLayout::GateUpDown
                && moe.shared_expert_layout != ExpertLayout::UpDown)
                return Error{ErrorCode::InvalidModel, "model descriptor layer has an invalid shared expert layout"};
            if ((moe.layout == ExpertLayout::PackedGateUpDown
                 || moe.layout == ExpertLayout::InterleavedGateUpDown
                 || has_flag(moe.flags, MoeDescriptorProjectionBias)
                 || descriptor.speculative_layer_count != 0)
                && moe.intermediate_size > std::numeric_limits<uint32_t>::max() / 2)
            {
                return Error{ErrorCode::InvalidModel, "gate-up projection dimensions overflow"};
            }
            if (!std::isfinite(moe.routed_scaling_factor) || moe.routed_scaling_factor <= 0.0f)
                return Error{ErrorCode::InvalidModel, "routed scaling factor must be finite and positive"};
        }
        if (layer.attention.kind != AttentionKind::None
            && layer.attention.kind != AttentionKind::Standard
            && layer.attention.kind != AttentionKind::GatedDeltaNet
            && layer.attention.kind != AttentionKind::Mamba2
            && layer.attention.kind != AttentionKind::MultiHeadLatent)
            return Error{ErrorCode::InvalidModel, "model descriptor layer has an invalid attention kind"};
        if (layer.attention.kind != AttentionKind::None
            && layer.attention.kind != AttentionKind::GatedDeltaNet
            && layer.attention.kind != AttentionKind::Mamba2)
        {
            const AttentionDescriptor& attention = layer.attention;
            if (attention.head_count == 0
                || attention.kv_head_count == 0
                || attention.head_dimension == 0
                || attention.head_count % attention.kv_head_count != 0
                || attention.head_dimension % 2 != 0)
                return Error{ErrorCode::InvalidModel, "invalid attention dimensions"};
            if (!descriptor.varied_attn
                && (attention.head_count != descriptor.attention_head_count
                    || attention.kv_head_count != descriptor.kv_head_count
                    || attention.head_dimension != descriptor.head_dimension))
                return Error{ErrorCode::InvalidModel, "layer attention dimensions do not match the model descriptor"};
        }
        if (layer.attention.kind != AttentionKind::None)
        {
            const AttentionDescriptor& attention = layer.attention;
            const uint32_t known_flags = AttentionDescriptorBias
                                         | AttentionDescriptorSinks
                                         | AttentionDescriptorQueryKeyNorm
                                         | AttentionDescriptorOutputGate
                                         | AttentionDescriptorQsa
                                         | AttentionDescriptorSigmoidGate
                                         | AttentionDescriptorLatentValue
                                         | AttentionDescriptorDeltaGate
                                         | AttentionDescriptorValueNorm
                                         | AttentionDescriptorPostNorm
                                         | AttentionDescriptorNoRope
                                         | AttentionDescriptorMrope;
            if ((attention.flags & ~known_flags) != 0)
                return Error{ErrorCode::InvalidModel, "model descriptor layer has unknown attention flags"};

            uint32_t allowed_flags = AttentionDescriptorSinks | AttentionDescriptorQueryKeyNorm
                                     | AttentionDescriptorLatentValue;
            if (attention.kind == AttentionKind::Standard)
            {
                allowed_flags = AttentionDescriptorBias
                                | AttentionDescriptorSinks
                                | AttentionDescriptorQueryKeyNorm
                                | AttentionDescriptorOutputGate
                                | AttentionDescriptorQsa
                                | AttentionDescriptorValueNorm
                                | AttentionDescriptorPostNorm
                                | AttentionDescriptorNoRope
                                | AttentionDescriptorMrope;
            }
            else if (attention.kind == AttentionKind::GatedDeltaNet)
            {
                allowed_flags = AttentionDescriptorSigmoidGate | AttentionDescriptorDeltaGate;
            }
            else if (attention.kind == AttentionKind::Mamba2)
            {
                allowed_flags = 0;
            }
            if (attention.kind == AttentionKind::MultiHeadLatent)
                allowed_flags |= AttentionDescriptorOutputGate;
            if ((attention.flags & ~allowed_flags) != 0)
                return Error{ErrorCode::InvalidModel, "model descriptor layer has incompatible attention flags"};
            if (attention.kind == AttentionKind::Mamba2)
            {
                if (attention.head_count == 0
                    || attention.kv_head_count == 0
                    || attention.head_count % attention.kv_head_count != 0
                    || attention.head_dimension == 0
                    || attention.value_head_dimension == 0
                    || attention.convolution_kernel_size == 0
                    || std::isnan(attention.dt_min)
                    || std::isnan(attention.dt_max)
                    || attention.dt_min < 0.0f
                    || attention.dt_min > attention.dt_max)
                    return Error{ErrorCode::InvalidModel, "invalid Mamba2 mixer dimensions"};
            }
            if (has_flag(attention.flags, AttentionDescriptorNoRope)
                && (attention.qk_rope_head_dimension != 0 || attention.rope_active != 0))
                return Error{ErrorCode::InvalidModel, "NoPE attention cannot also configure RoPE dimensions"};
            if (has_flag(attention.flags, AttentionDescriptorValueNorm)
                && !has_flag(attention.flags, AttentionDescriptorQueryKeyNorm))
                return Error{ErrorCode::InvalidModel, "value attention norm requires query/key norm"};
            const uint32_t rotary_dimension = attention.qk_rope_head_dimension == 0
                                                  ? attention.head_dimension
                                                  : attention.qk_rope_head_dimension;
            if (!std::isfinite(attention.attn_scale) || attention.attn_scale < 0.0f)
                return Error{ErrorCode::InvalidModel, "attention scale must be finite and non-negative"};
            if (attention.kind != AttentionKind::Mamba2
                && !has_flag(attention.flags, AttentionDescriptorNoRope)
                && ((attention.rope_active & 1) != 0 || attention.rope_active > rotary_dimension))
                return Error{ErrorCode::InvalidModel, "invalid rotary active dimension"};
        }
    }
    if (descriptor.hyper_connection_kind != HyperConnectionKind::None
        && descriptor.hyper_connection_kind != HyperConnectionKind::Sinkhorn
        && descriptor.hyper_connection_kind != HyperConnectionKind::GatedResidual)
        return Error{ErrorCode::InvalidModel, "model descriptor has an invalid hyper-connection kind"};
    return {};
}

static double placement_cost(const std::vector<uint32_t>& counts, const std::vector<uint32_t>& scores, uint32_t concurrency, size_t added_device)
{
    double latency = 0.0;
    double bottleneck = 0.0;
    for (size_t index = 0; index < counts.size(); ++index)
    {
        const double device_time = static_cast<double>(counts[index] + (index == added_device ? 1 : 0)) / static_cast<double>(scores[index]);
        latency += device_time;
        bottleneck = std::max(bottleneck, device_time);
    }
    return latency + static_cast<double>(concurrency - 1) * bottleneck;
}

static uint32_t choose_layer_device(bool use_vulkan, const std::vector<uint32_t>& devices, const std::vector<uint32_t>& counts, std::vector<int64_t>& smooth_scores, int64_t total_score)
{
    if (!use_vulkan)
        return automatic_vulkan_device_index;

    size_t selected = 0;
    for (size_t index = 0; index < counts.size(); ++index)
    {
        smooth_scores[index] += counts[index];
        if (smooth_scores[index] > smooth_scores[selected])
            selected = index;
    }
    smooth_scores[selected] -= total_score;
    return devices[selected];
}

static Result<void> bind_backends(CompiledModel& model, bool gpu_experts)
{
    if (model.token_embedding == invalid_tensor_handle || model.lm_head_weight == invalid_tensor_handle
        || (model.descriptor.final_norm != NormType::None && model.final_norm_weight == invalid_tensor_handle))
        return Error{ErrorCode::InvalidModel, "missing model input or output weights"};

    const bool gpu = uses_vulkan(model.opt.hybrid_mode);
    const bool gpu_only = model.opt.hybrid_mode == HybridMode::GpuOnly;
    const bool gpu_attn = gpu && has_flag(model.opt.optimization_flags, OptimizationVulkanAttention);
    for (Net* net : {&model.net, &model.speculative.net})
    {
        const bool draft = net == &model.speculative.net;
        for (size_t i = 0; i < net->layer_plans.size(); ++i)
        {
            CompiledLayerPlan& layer = net->layer_plans[i];
            if (!draft && layer.layer_id != i)
                return Error{ErrorCode::InvalidModel, "target layers must be in model order"};
            if (draft && (layer.attention.kind == AttentionKind::None || layer.moe.experts.empty()))
                return Error{ErrorCode::InvalidModel, "speculative layer requires attention and routed experts"};

            if (layer.attention.kind != AttentionKind::None)
            {
                const bool vk = gpu_attn && (model.gated_residual_chain || support_vulkan_attention(model.operators, layer.attention));
                if (gpu_only && !vk)
                    return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires Vulkan execution for Attention"};
                layer.attention_backend = vk ? ExecutionBackend::Vulkan : ExecutionBackend::Cpu;
            }
            if (layer.dense_ffn.down_weight != invalid_tensor_handle)
            {
                const bool vk = gpu && ((gpu_experts && layer.dense_ffn.use_gpu_cache) || support_vulkan_ffn(model.operators, layer.dense_ffn));
                if (gpu_only && !vk)
                    return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires Vulkan execution for DenseFfn"};
                layer.dense_backend = vk ? ExecutionBackend::Vulkan : ExecutionBackend::Cpu;
            }
            if (layer.moe.experts.empty())
                continue;
            const bool vk = gpu && gpu_experts && support_vulkan_experts(model.weights, layer.moe, model.opt.optimization_flags);
            if (gpu_only && !vk)
                return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires Vulkan execution for ExpertGroup"};
            layer.expert_backend = vk ? ExecutionBackend::Vulkan : ExecutionBackend::Cpu;
            if (layer.moe.has_shared_expert)
            {
                const bool shared = gpu && support_vulkan_shared_experts(model.operators, layer.moe);
                if (gpu_only && !shared)
                    return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires Vulkan execution for SharedExpertGroup"};
                layer.shared_backend = shared ? ExecutionBackend::Vulkan : ExecutionBackend::Cpu;
            }
        }
    }

    const bool head = gpu && model.operators.at_weight(model.lm_head_weight).has_dense();
    if (gpu_only && !head)
        return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires Vulkan execution for LmHead"};
    model.net.head_backend = head ? ExecutionBackend::Vulkan : ExecutionBackend::Cpu;

    // Only routed segments can hand off their output without a host boundary.
    auto& layers = model.net.layer_plans;
    const auto& segments = model.gpu_segments;
    for (size_t i = 0; i < layers.size() && i < segments.size(); ++i)
    {
        CompiledLayerPlan& layer = layers[i];
        layer.continue_gpu = false;
        if (!segments[i])
            continue;
        if (layer.attention_backend != ExecutionBackend::Vulkan)
            return Error{ErrorCode::InvalidModel, "resident segment requires Vulkan attention"};
        if (layer.expert_backend != ExecutionBackend::Vulkan
            || (layer.moe.has_shared_expert && layer.shared_backend != ExecutionBackend::Vulkan))
            continue;
        const auto& context = segments[i]->context();
        if (i + 1 == layers.size())
        {
            layer.continue_gpu = head && context && model.gpu_head && model.gpu_head->context() == context
                                 && layer.vulkan_device_index == model.opt.vulkan_device_index;
            continue;
        }
        const CompiledLayerPlan& next = layers[i + 1];
        layer.continue_gpu = context && i + 1 < segments.size() && segments[i + 1]
                             && next.attention_backend == ExecutionBackend::Vulkan
                             && next.dense_ffn.down_weight == invalid_tensor_handle && !next.moe.experts.empty()
                             && next.vulkan_device_index == layer.vulkan_device_index && segments[i + 1]->context() == context;
    }
    return {};
}

Result<void> compile_layer(CompiledModel& compiled, WeightMapping& mapping, std::string layer_name,
                           const LayerDescriptor& layer, CompiledLayerPlan& layer_plan, uint32_t flags, const MappedExpert* experts)
{
    WeightBinding w{compiled.weights, mapping, std::move(layer_name), {}};
    if (compiled.descriptor.hyper_connection_kind == HyperConnectionKind::Sinkhorn)
    {
        const uint32_t multiplier = compiled.descriptor.hyper_connection_multiplier;
        const uint32_t mix_count = (2 + multiplier) * multiplier;
        const uint32_t hyper_columns = multiplier * compiled.descriptor.hidden_size;
        auto status = w.linear("hyper.attention.function", {mix_count, hyper_columns}, layer_plan.hyper_connection.attention_function);
        if (!status)
            return status;
        status = w.tensor("hyper.attention.base", {mix_count}, DType::Float32, layer_plan.hyper_connection.attention_base);
        if (!status)
            return status;
        status = w.tensor("hyper.attention.scale", {3}, DType::Float32, layer_plan.hyper_connection.attention_scale);
        if (!status)
            return status;
        status = w.linear("hyper.ffn.function", {mix_count, hyper_columns}, layer_plan.hyper_connection.ffn_function);
        if (!status)
            return status;
        status = w.tensor("hyper.ffn.base", {mix_count}, DType::Float32, layer_plan.hyper_connection.ffn_base);
        if (!status)
            return status;
        status = w.tensor("hyper.ffn.scale", {3}, DType::Float32, layer_plan.hyper_connection.ffn_scale);
        if (!status)
            return status;
    }
    else if (compiled.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
    {
        auto status = compile_gated_residual_plan(w, "gated_residual.attention.",
                                                  compiled.descriptor, true,
                                                  layer_plan.attention_gated_residual);
        if (!status)
            return status;
        status = compile_gated_residual_plan(w, "gated_residual.ffn.",
                                             compiled.descriptor, true,
                                             layer_plan.ffn_gated_residual);
        if (!status)
            return status;
    }

    if (layer.attention.kind != AttentionKind::None)
    {
        auto ret = compile_attention(w, compiled.descriptor, layer, layer_plan.attention);
        if (!ret)
            return ret;
    }
    auto ret = compile_ple_plan(compiled, w, layer.ple, layer_plan.ple);
    if (!ret)
        return ret;
    if (layer.dense.enabled())
    {
        ret = compile_dense_layer(compiled, w, layer, layer_plan, has_flag(flags, BackendVulkanExperts));
        if (!ret)
            return ret;
    }
    if (layer.moe.expert_count)
        return compile_moe_layer(compiled, w, layer, layer_plan, has_flag(flags, BackendFileBackedExperts), experts);
    return {};
}

Result<void> compile_model(MoeModelDescriptor descriptor, WeightMapping mapping, CompiledModel& compiled, HybridMode hybrid_mode)
{
    CompilerOption opt;
    if (uses_vulkan(hybrid_mode))
    {
        opt.flags |= BackendVulkanDense | BackendVulkanAttention;
        if (hybrid_mode == HybridMode::GpuOnly)
            opt.flags |= BackendVulkanExperts;
    }
    return compile_model(std::move(descriptor), std::move(mapping), compiled, hybrid_mode, opt);
}

Result<void> compile_model(MoeModelDescriptor descriptor, WeightMapping mapping, CompiledModel& compiled, HybridMode hybrid_mode, const CompilerOption& opt)
{
    auto valid = validate_model_descriptor(descriptor);
    if (!valid)
        return valid.error();
    return compile_model_validated(std::move(descriptor), std::move(mapping), compiled, hybrid_mode, opt);
}

// Merge aliases across the target and draft before any cache can observe a
// key. Compare physical ranges first, then the interpretation of their bytes.
static void merge_expert_keys(CompiledModel& model)
{
    std::vector<ExpertPlan*> slots;
    size_t count = 0;
    for (Net* net : {&model.net, &model.speculative.net})
        for (const auto& layer : net->layer_plans)
            count += layer.moe.experts.size();
    slots.reserve(count);
    for (Net* net : {&model.net, &model.speculative.net})
        for (auto& layer : net->layer_plans)
            for (auto& expert : layer.moe.experts)
                if (expert.cache_size.resident)
                    slots.push_back(&expert);

    const WeightStorage empty;
    const auto source = [&](TensorHandle handle) {
        const TensorData& t = model.weights.at(handle);
        const WeightStorage& f = t.mxfp4_file_storage ? *t.mxfp4_file_storage : empty;
        return std::tie(f.blocks_offset, f.blocks_size, f.blocks_path.string(),
                        f.secondary_blocks_offset, f.secondary_blocks_size, f.secondary_blocks_path.string(),
                        f.scales_offset, f.scales_size, f.scales_path.string(),
                        f.secondary_scales_offset, f.secondary_scales_size, f.secondary_scales_path.string(),
                        f.layout, f.interleave_rows, t.mapped_data, t.mapped_size, t.dtype, t.shape,
                        t.qnk_interleave_rows, t.input_column_indices);
    };
    const auto less = [&](const ExpertPlan* a, const ExpertPlan* b) {
        if (a->layout != b->layout)
            return a->layout < b->layout;
        const auto first = source(ffn_cache_primary_weight(*a));
        const auto second = source(ffn_cache_primary_weight(*b));
        if (first != second)
            return first < second;
        return source(a->down_weight) < source(b->down_weight);
    };
    std::sort(slots.begin(), slots.end(), less);
    for (size_t i = 0; i < slots.size(); ++i)
    {
        ExpertPlan& expert = *slots[i];
        if (i && !less(slots[i - 1], &expert))
            expert.cache_key = slots[i - 1]->cache_key;
        model.weights.bind_pair(ffn_cache_primary_weight(expert), expert.down_weight, expert.cache_key.id);
    }
}

Result<void> compile_model_validated(MoeModelDescriptor&& descriptor, WeightMapping&& mapping, CompiledModel& compiled, HybridMode hybrid_mode, const CompilerOption& opt, Span<const MappedExpert> experts)
{
    if (!has_flag(opt.flags, BackendCpuExecution))
        return Error{ErrorCode::UnsupportedModel, "compiler requires a CPU execution backend"};
    const uint32_t layer_count = static_cast<uint32_t>(descriptor.layers.size());
    if (descriptor.activation_dtype != DType::Float32 && descriptor.activation_dtype != DType::BFloat16)
        return Error{ErrorCode::UnsupportedModel, "dense weights must use float32 or bfloat16"};
    if (descriptor.kv_cache_dtype != DType::Float32 && descriptor.kv_cache_dtype != DType::BFloat16)
        return Error{ErrorCode::UnsupportedModel, "KV cache must use float32 or bfloat16"};
    for (const LayerDescriptor& layer : descriptor.layers)
    {
        const MoeDescriptor& moe = layer.moe;
        if ((moe.router_group_count != 0 || moe.router_top_k_groups != 0)
            && moe.score_function != RouterScoreFunction::Sigmoid)
            return Error{ErrorCode::UnsupportedModel, "group-limited routing requires sigmoid scores"};
    }

    compiled.descriptor = std::move(descriptor);
    compiled.max_context = 0;
    compiled.vision_routing = compiled.descriptor.hash_routing_layer_count != 0;
    compiled.opt.optimization_flags = opt.optimization_flags;
    compiled.opt.num_concurrent_sessions = std::max(1u, opt.num_concurrent_sessions);
    compiled.vulkan_runtime = opt.vulkan_runtime;
    const bool hybrid_requests_vulkan = uses_vulkan(hybrid_mode);
    const bool use_vulkan_dense = hybrid_requests_vulkan && has_flag(opt.flags, BackendVulkanDense);
    std::vector<uint32_t> dense_device_indices = opt.device_indices;
    if (dense_device_indices.empty() && opt.device_index != automatic_vulkan_device_index)
    {
        dense_device_indices.push_back(opt.device_index);
    }
    if (use_vulkan_dense && dense_device_indices.empty())
    {
        return Error{ErrorCode::InvalidArgument, "Vulkan dense execution requires at least one device"};
    }
    if (use_vulkan_dense && !compiled.vulkan_runtime)
    {
        return Error{ErrorCode::InvalidArgument, "Vulkan dense execution requires a Vulkan runtime"};
    }
    std::vector<uint32_t> dense_device_scores = opt.device_scores;
    if (dense_device_scores.size() != dense_device_indices.size())
    {
        dense_device_scores.assign(dense_device_indices.size(), 1);
    }
    for (uint32_t& score : dense_device_scores)
        score = std::max(1u, score);
    std::vector<uint32_t> device_layer_counts(dense_device_indices.size(), 0);
    if (use_vulkan_dense)
    {
        if (compiled.opt.num_concurrent_sessions <= 1 || dense_device_indices.size() == 1)
        {
            const size_t fastest = static_cast<size_t>(std::distance(dense_device_scores.begin(), std::max_element(dense_device_scores.begin(), dense_device_scores.end())));
            device_layer_counts[fastest] = layer_count;
        }
        else
        {
            for (uint32_t layer = 0; layer < layer_count; ++layer)
            {
                size_t selected = 0;
                double selected_cost = placement_cost(device_layer_counts, dense_device_scores, compiled.opt.num_concurrent_sessions, 0);
                for (size_t index = 1; index < dense_device_indices.size(); ++index)
                {
                    const double cost = placement_cost(device_layer_counts, dense_device_scores, compiled.opt.num_concurrent_sessions, index);
                    if (cost < selected_cost)
                    {
                        selected = index;
                        selected_cost = cost;
                    }
                }
                ++device_layer_counts[selected];
            }
        }
    }
    std::vector<int64_t> smooth_device_scores(dense_device_indices.size(), 0);
    const int64_t total_device_score = std::accumulate(device_layer_counts.begin(), device_layer_counts.end(), INT64_C(0));
    if (hybrid_mode == HybridMode::GpuOnly && !use_vulkan_dense)
        return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires Vulkan dense execution"};
    compiled.opt.hybrid_mode = use_vulkan_dense ? hybrid_mode : HybridMode::CpuOnly;
    compiled.opt.vulkan_device_index = use_vulkan_dense ? dense_device_indices.front() : automatic_vulkan_device_index;
    if (use_vulkan_dense)
    {
        for (size_t index = 0; index < dense_device_indices.size(); ++index)
        {
            if (device_layer_counts[index] != 0 || dense_device_indices[index] == compiled.opt.vulkan_device_index)
            {
                compiled.opt.vulkan_device_indices.push_back(dense_device_indices[index]);
            }
        }
    }
    WeightBinding w{compiled.weights, mapping, {}, {}};
    size_t joined = 0;
    if (has_flag(opt.flags, BackendFileBackedExperts))
    {
        for (const MappedExpert& expert : experts)
            joined += expert.joined;
    }
    auto ret = w.reserve(joined);
    if (!ret)
        return ret;

    const auto& desc = compiled.descriptor;
    const auto embedding = w.find("token_embedding.weight");
    const DType stored = embedding == mapping.end() ? desc.activation_dtype : embedding->second.dtype;
    const DType dtype = stored == DType::Int4 || stored == DType::MxFp4 || is_qnk_dtype(stored) ? stored : desc.activation_dtype;
    ret = w.bind(embedding, {desc.vocabulary_size, desc.hidden_size}, compiled.token_embedding, &dtype);
    if (!ret)
        return ret;

    if (desc.final_norm == NormType::RmsNorm || desc.final_norm == NormType::LayerNorm)
    {
        ret = w.tensor("final_norm.weight", {desc.hidden_size}, desc.activation_dtype, compiled.final_norm_weight);
        if (!ret)
            return ret;
        if (desc.final_norm == NormType::LayerNorm)
        {
            ret = w.tensor("final_norm.bias", {desc.hidden_size}, desc.activation_dtype, compiled.final_norm_bias);
            if (!ret)
                return ret;
        }
    }
    else if (desc.final_norm != NormType::None)
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported final normalization"};
    }

    ret = w.linear("lm_head.weight", {desc.vocabulary_size, desc.hidden_size}, compiled.lm_head_weight);
    if (!ret)
        return ret;
    ret = w.tensor("lm_head.bias", {desc.vocabulary_size}, desc.activation_dtype, compiled.lm_head_bias, true);
    if (!ret)
        return ret;
    if (desc.hyper_connection_kind == HyperConnectionKind::Sinkhorn)
    {
        const uint32_t hyper_columns = desc.hyper_connection_multiplier * desc.hidden_size;
        auto status = w.linear("hyper.head.function", {desc.hyper_connection_multiplier, hyper_columns}, compiled.hyper_head_function);
        if (!status)
            return status.error();
        status = w.tensor("hyper.head.base", {desc.hyper_connection_multiplier}, DType::Float32, compiled.hyper_head_base);
        if (!status)
            return status.error();
        status = w.tensor("hyper.head.scale", {1}, DType::Float32, compiled.hyper_head_scale);
        if (!status)
            return status.error();
        if (desc.hyper_connection_iterations == 0 || desc.hyper_connection_epsilon <= 0.0f)
            return Error{ErrorCode::InvalidModel, "invalid hyper-connection configuration"};
    }
    else if (desc.hyper_connection_kind == HyperConnectionKind::GatedResidual)
    {
        if (desc.hyper_connection_multiplier <= 1
            || desc.hyper_connection_low_rank == 0)
        {
            return Error{ErrorCode::InvalidModel, "invalid gated-residual configuration"};
        }
        auto status = compile_gated_residual_plan(w, "gated_residual.head.", desc,
                                                  false, compiled.gated_residual_head);
        if (!status)
            return status.error();
    }

    compiled.net.layer_plans.reserve(layer_count);
    for (uint32_t layer_id = 0; layer_id < layer_count; ++layer_id)
    {
        const LayerDescriptor& layer = desc.layers[layer_id];
        const MoeDescriptor& moe = layer.moe;
        if ((layer.dense.enabled() || moe.expert_count != 0)
            && layer.pre_ffn_norm != NormType::RmsNorm
            && layer.pre_ffn_norm != NormType::LayerNorm
            && !(desc.hyper_connection_kind == HyperConnectionKind::GatedResidual
                 && layer.pre_ffn_norm == NormType::None))
            return Error{ErrorCode::UnsupportedModel, "the reference runtime requires RMSNorm or LayerNorm before each MoE block"};
        if (has_flag(moe.flags, MoeDescriptorSharedExpertGate)
            && moe.shared_expert_count == 0)
        {
            return Error{ErrorCode::InvalidModel, "shared Expert gate requires a shared Expert"};
        }
        if (!is_linear_weight(moe.expert_weight_dtype))
            return Error{ErrorCode::UnsupportedModel, "expert weights must use float32, bfloat16, INT4, int8, FP8, MXFP4, or Qn_K"};
        if (moe.expert_weight_dtype == DType::MxFp4 && !has_flag(opt.flags, BackendMxfp4CpuKernel))
        {
            return Error{ErrorCode::UnsupportedModel, "backend capabilities do not provide an MXFP4 CPU expert kernel"};
        }

        compiled.net.layer_plans.emplace_back();
        CompiledLayerPlan& layer_plan = compiled.net.layer_plans.back();
        layer_plan.layer_id = layer_id;
        if (layer.attention.kind != AttentionKind::None)
            compiled.max_context = std::max(compiled.max_context, layer.attention.max_context_length);
        layer_plan.vulkan_device_index = choose_layer_device(use_vulkan_dense, dense_device_indices, device_layer_counts, smooth_device_scores, total_device_score);
        const MappedExpert* slots = nullptr;
        if (moe.expert_count && experts.size() >= moe.expert_count)
        {
            if (has_flag(opt.flags, BackendFileBackedExperts) && has_flag(moe.flags, MoeDescriptorFileBackedExperts))
                slots = experts.data();
            experts = experts.subspan(moe.expert_count);
        }
        ret = compile_layer(compiled, mapping, layer_prefix(layer_id), layer, layer_plan, opt.flags, slots);
        if (!ret)
            return ret;
    }

    ret = compile_speculative_model(compiled, mapping, opt.flags);
    if (!ret)
        return ret;
    // Both networks now reference weights by handle.
    w.finalize();
    merge_expert_keys(compiled);
    ret = prepare_model_pipeline(compiled, opt);
    if (!ret)
        return ret;
    ret = bind_backends(compiled, has_flag(opt.flags, BackendVulkanExperts));
    if (!ret)
        return ret;
    if (use_vulkan_dense)
        release_host_copies(compiled);
    return {};
}

} // namespace moe
} // namespace ncnn
