#include "compiler_internal.h"

#include "backends/vulkan/expert/backend.h"
#include "engine/expert.h"
#include "kernels/qnk.h"
#include "storage/expertcache.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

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

static Result<void> compile_shared_expert(const WeightStore& weights, const std::string& layer_name,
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
        ret = bind_linear(weights, layer_name + "shared_expert.gate.weight", {intermediate, descriptor.hidden_size}, shared.gate_weight);
        if (!ret)
            return ret.error();
    }
    ret = bind_linear(weights, layer_name + "shared_expert.up.weight", {intermediate, descriptor.hidden_size}, shared.up_weight);
    if (!ret)
        return ret.error();
    ret = bind_linear(weights, layer_name + "shared_expert.down.weight", {descriptor.hidden_size, intermediate}, shared.down_weight);
    if (!ret)
        return ret.error();
    return set_expert_size(weights, shared);
}

static bool is_file_expert(const TensorData& tensor,
                           bool allow_bfloat16) noexcept
{
    return static_cast<bool>(tensor.mxfp4_file_storage)
           || (allow_bfloat16 && is_mapped_bf16(tensor));
}

static bool is_cache_file_backed_expert_pair(const TensorData& gate_up,
                                             const TensorData& down,
                                             bool allow_bfloat16) noexcept
{
    return is_file_expert(gate_up, allow_bfloat16)
           && is_file_expert(down, allow_bfloat16);
}

static Result<void> finalize_expert(WeightStore& weights,
                                    ExpertPlan& expert,
                                    const std::string& prefix,
                                    const MoeDescriptor& moe,
                                    bool use_file_backed_experts)
{
    const bool allow_file_backed_bfloat16 = has_flag(moe.flags, MoeDescriptorFileBackedExperts);
    const bool separate_gate_up = expert.gate_up_weight == invalid_tensor_handle
                                  && expert.gate_weight != invalid_tensor_handle
                                  && expert.up_weight != invalid_tensor_handle;
    if (use_file_backed_experts && separate_gate_up)
    {
        const TensorData& gate = weights.at(expert.gate_weight);
        const TensorData& up = weights.at(expert.up_weight);
        const bool has_qnk = is_qnk_dtype(gate.dtype)
                             || is_qnk_dtype(up.dtype)
                             || (expert.down_weight != invalid_tensor_handle
                                 && is_qnk_dtype(weights.at(expert.down_weight).dtype));
        if (has_qnk)
        {
            if (!is_qnk_dtype(gate.dtype) || gate.dtype != up.dtype
                || gate.shape.size() != 2 || gate.shape != up.shape
                || gate.input_column_indices != up.input_column_indices)
            {
                return Error{ErrorCode::UnsupportedModel,
                             "on-demand Qn_K gate/up Experts require matching dtype, shape, and input columns"};
            }
            if (!gate.mxfp4_file_storage || !up.mxfp4_file_storage
                || expert.down_weight == invalid_tensor_handle
                || !is_qnk_dtype(weights.at(expert.down_weight).dtype)
                || !weights.at(expert.down_weight).mxfp4_file_storage)
            {
                return Error{ErrorCode::UnsupportedModel,
                             "on-demand Qn_K Experts require file-backed gate, up, and down matrices"};
            }

            const uint32_t rows = gate.shape[0];
            const uint32_t columns = gate.shape[1];
            if (rows > std::numeric_limits<uint32_t>::max() / 2)
                return Error{ErrorCode::InvalidModel, "Qn_K gate/up Expert row count overflows"};
            const uint32_t packed_rows = rows * 2;
            const uint64_t expected_size = qnk_storage_bytes(gate.dtype, packed_rows, columns);
            if (expected_size == 0)
                return Error{ErrorCode::InvalidModel, "Qn_K packed gate/up Expert dimensions are invalid"};

            const MxFp4FileStorage& gate_storage = *gate.mxfp4_file_storage;
            const MxFp4FileStorage& up_storage = *up.mxfp4_file_storage;
            if (!gate_storage.secondary_blocks_path.empty()
                || !up_storage.secondary_blocks_path.empty())
            {
                return Error{ErrorCode::UnsupportedModel,
                             "Qn_K gate/up projections must each use one raw file range"};
            }
            if (gate_storage.blocks_size != up_storage.blocks_size
                || gate_storage.blocks_size > std::numeric_limits<uint64_t>::max() / 2
                || gate_storage.blocks_size * 2 != expected_size)
            {
                return Error{ErrorCode::InvalidModel,
                             "Qn_K gate/up file ranges do not match their matrix shapes"};
            }

            TensorData combined_bias;
            const bool has_gate_bias = expert.gate_bias != invalid_tensor_handle;
            const bool has_up_bias = expert.up_bias != invalid_tensor_handle;
            if (has_gate_bias != has_up_bias)
                return Error{ErrorCode::InvalidModel, "Qn_K gate/up Expert biases must be paired"};
            if (has_gate_bias)
            {
                const TensorData& gate_bias = weights.at(expert.gate_bias);
                const TensorData& up_bias = weights.at(expert.up_bias);
                if (gate_bias.dtype != up_bias.dtype
                    || (gate_bias.dtype != DType::Float32 && gate_bias.dtype != DType::BFloat16)
                    || gate_bias.shape != std::vector<uint32_t>{rows}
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

            auto combined_storage = std::make_shared<MxFp4FileStorage>();
            combined_storage->layout = MxFp4FileLayout::Separate;
            combined_storage->interleave_rows = false;
            combined_storage->blocks_path = gate_storage.blocks_path;
            combined_storage->blocks_offset = gate_storage.blocks_offset;
            combined_storage->blocks_size = gate_storage.blocks_size;
            combined_storage->secondary_blocks_path = up_storage.blocks_path;
            combined_storage->secondary_blocks_offset = up_storage.blocks_offset;
            combined_storage->secondary_blocks_size = up_storage.blocks_size;

            TensorData& packed_gate_up = weights.at_mutable(expert.gate_weight);
            packed_gate_up.shape[0] = packed_rows;
            packed_gate_up.qnk_interleave_rows = false;
            packed_gate_up.mxfp4_file_storage = std::move(combined_storage);
            const TensorHandle gate_handle = expert.gate_weight;
            const TensorHandle up_handle = expert.up_weight;
            weights.at_mutable(up_handle) = TensorData{};
            expert.gate_up_weight = gate_handle;
            expert.gate_weight = invalid_tensor_handle;
            expert.up_weight = invalid_tensor_handle;
            expert.layout = ExpertLayout::PackedGateUpDown;
            if (has_gate_bias)
            {
                const TensorHandle gate_bias_handle = expert.gate_bias;
                const TensorHandle up_bias_handle = expert.up_bias;
                weights.at_mutable(gate_bias_handle) = std::move(combined_bias);
                weights.at_mutable(up_bias_handle) = TensorData{};
                expert.gate_up_bias = gate_bias_handle;
                expert.gate_bias = invalid_tensor_handle;
                expert.up_bias = invalid_tensor_handle;
            }
        }
    }

    const TensorData* gate_up_weight = expert.gate_up_weight != invalid_tensor_handle
                                           ? &weights.at(expert.gate_up_weight)
                                       : expert.gate_weight != invalid_tensor_handle
                                           ? &weights.at(expert.gate_weight)
                                       : expert.up_weight != invalid_tensor_handle
                                           ? &weights.at(expert.up_weight)
                                           : nullptr;
    const TensorData* down_weight = expert.down_weight != invalid_tensor_handle
                                        ? &weights.at(expert.down_weight)
                                        : nullptr;
    if (expert.gate_up_weight != invalid_tensor_handle && gate_up_weight && down_weight
        && (is_qnk_dtype(gate_up_weight->dtype) || gate_up_weight->dtype == DType::Float32 || down_weight->dtype == DType::Float32))
    {
        // Record the row order without moving the projection data.
        weights.at_mutable(expert.gate_up_weight).qnk_interleave_rows = expert.layout == ExpertLayout::InterleavedGateUpDown;
    }
    const bool has_qnk_weight = (gate_up_weight && is_qnk_dtype(gate_up_weight->dtype))
                                || (expert.up_weight != invalid_tensor_handle
                                    && is_qnk_dtype(weights.at(expert.up_weight).dtype))
                                || (down_weight && is_qnk_dtype(down_weight->dtype));
    if (use_file_backed_experts && has_qnk_weight)
    {
        if (expert.gate_up_weight == invalid_tensor_handle
            || !gate_up_weight || !is_qnk_dtype(gate_up_weight->dtype)
            || !down_weight || !is_qnk_dtype(down_weight->dtype)
            || !is_cache_file_backed_expert_pair(*gate_up_weight, *down_weight, false))
        {
            return Error{ErrorCode::UnsupportedModel,
                         "on-demand Qn_K Experts require file-backed Qn_K gate/up and down matrices"};
        }
    }
    const bool has_mxfp4_weight = (gate_up_weight && gate_up_weight->dtype == DType::MxFp4)
                                  || (down_weight && down_weight->dtype == DType::MxFp4);
    if (use_file_backed_experts && has_mxfp4_weight
        && (!gate_up_weight || !down_weight
            || gate_up_weight->dtype != DType::MxFp4 || down_weight->dtype != DType::MxFp4
            || !is_cache_file_backed_expert_pair(*gate_up_weight, *down_weight, false)))
    {
        return Error{ErrorCode::InvalidModel,
                     "on-demand MXFP4 Expert weights must remain file-backed"};
    }
    if (use_file_backed_experts && allow_file_backed_bfloat16 && !has_qnk_weight && !has_mxfp4_weight
        && (!gate_up_weight || !down_weight
            || gate_up_weight->dtype != DType::BFloat16 || down_weight->dtype != DType::BFloat16
            || !is_cache_file_backed_expert_pair(*gate_up_weight, *down_weight, true)))
    {
        return Error{ErrorCode::InvalidModel,
                     "file-backed BF16 Expert weights must remain memory-mapped"};
    }
    if (!use_file_backed_experts
        && ((gate_up_weight && is_deferred_f32_bf16(*gate_up_weight))
            || (down_weight && is_deferred_f32_bf16(*down_weight))))
    {
        return Error{ErrorCode::InvalidModel,
                     "deferred F32-to-BF16 Expert weights require on-demand file-backed execution"};
    }

    auto sized = set_expert_size(weights, expert);
    if (!sized)
        return sized.error();
    // Only fused and UpDown Experts keep one primary pre-down projection, so
    // only their two matrices can form a cacheable pair.
    if (ffn_cache_primary_weight(expert) != invalid_tensor_handle
        && gate_up_weight && down_weight
        && is_cache_file_backed_expert_pair(*gate_up_weight, *down_weight,
                                            allow_file_backed_bfloat16))
    {
        expert.cache_key = ExpertCache::make_pair_key(*gate_up_weight, *down_weight);
    }
    if (expert.cache_key.empty())
    {
        const auto quantized = [](DType dtype) {
            return dtype == DType::Int4 || dtype == DType::Float8E4M3 || is_qnk_dtype(dtype);
        };
        if ((gate_up_weight && quantized(gate_up_weight->dtype))
            || (down_weight && quantized(down_weight->dtype))
            || (expert.up_weight != invalid_tensor_handle
                && quantized(weights.at(expert.up_weight).dtype)))
        {
            expert.cache_key = "quantized:" + prefix;
        }
        else
        {
            const auto resident = [](const TensorData* weight) {
                return weight && (weight->dtype == DType::BFloat16 || weight->dtype == DType::Float32 || weight->dtype == DType::MxFp4);
            };
            if (resident(gate_up_weight) && resident(down_weight)
                && (expert.up_weight == invalid_tensor_handle || resident(&weights.at(expert.up_weight))))
            {
                expert.cache_key = "resident:" + prefix;
            }
        }
    }
    return {};
}

Result<void> compile_moe_layer(CompiledModel& compiled, const std::string& layer_name,
                               const LayerDescriptor& layer, CompiledLayerPlan& layer_plan,
                               bool use_file_backed_experts)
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
        auto ret = bind_tensor(compiled.weights, layer_name + "pre_ffn_norm.weight", {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype, plan.pre_ffn_norm_weight);
        if (!ret)
            return ret;
        if (layer.pre_ffn_norm == NormType::LayerNorm)
        {
            ret = bind_tensor(compiled.weights, layer_name + "pre_ffn_norm.bias", {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype, plan.pre_ffn_norm_bias);
            if (!ret)
                return ret;
        }
    }

    auto ret = bind_linear(compiled.weights, layer_name + "router.weight", {moe.expert_count, compiled.descriptor.hidden_size}, plan.router_weight);
    if (!ret)
        return ret.error();
    if (has_flag(moe.flags, MoeDescriptorRouterNorm))
    {
        // Scale-free RMSNorm followed by the checkpoint's router scale and
        // hidden_size^-0.5. The adapter folds both scales into this weight.
        ret = bind_tensor(compiled.weights,
                          layer_name + "router.norm.weight",
                          {compiled.descriptor.hidden_size},
                          DType::Float32,
                          plan.router_norm);
        if (!ret)
            return ret.error();
    }
    if (has_flag(moe.flags, MoeDescriptorPerExpertScale))
    {
        ret = bind_tensor(compiled.weights, layer_name + "router.expert_scale", {moe.expert_count}, DType::Float32, plan.expert_scale);
        if (!ret)
            return ret.error();
    }

    const bool draft = layer_plan.layer_id >= compiled.descriptor.layers.size();
    const bool dspark = draft && compiled.speculative.kind == SpeculativeModelKind::DSpark;
    if (has_flag(moe.flags, MoeDescriptorRouterBias))
    {
        if (!dspark && moe.score_function == RouterScoreFunction::Softmax)
        {
            ret = bind_tensor(compiled.weights, layer_name + "router.bias", {moe.expert_count}, compiled.descriptor.activation_dtype, plan.router_bias);
        }
        else
        {
            ret = bind_tensor(compiled.weights, layer_name + "router.selection_bias", {moe.expert_count}, DType::Float32, plan.router_selection_bias);
        }
        if (!ret)
            return ret.error();
    }
    if (!draft && layer_plan.layer_id < compiled.descriptor.hash_routing_layer_count)
    {
        ret = bind_tensor(compiled.weights, layer_name + "router.token_experts", {compiled.descriptor.vocabulary_size, moe.top_k}, DType::Int64, plan.token_experts);
        if (!ret)
            return ret.error();
    }
    if (!draft && compiled.weights.find_handle(layer_name + "router.selection_bias_vl") != invalid_tensor_handle)
    {
        compiled.vision_routing = true;
        ret = bind_tensor(compiled.weights, layer_name + "router.selection_bias_vl", {moe.expert_count}, DType::Float32, plan.router_selection_bias_vl);
        if (!ret)
            return ret.error();
    }
    if (plan.has_shared_expert)
    {
        if (moe.shared_expert_count != 1)
            return Error{ErrorCode::UnsupportedModel, "the CPU runtime supports one shared Expert per MoE block"};
        ret = compile_shared_expert(compiled.weights, layer_name, compiled.descriptor, moe,
                                    plan.shared_expert);
        if (!ret)
            return ret.error();
        plan.shared_expert.residency_group = layer_plan.layer_id;
        if (has_flag(moe.flags, MoeDescriptorSharedExpertGate))
        {
            ret = bind_linear(compiled.weights, layer_name + "shared_expert.router_gate.weight", {1, compiled.descriptor.hidden_size}, plan.shared_expert_gate_weight);
            if (!ret)
                return ret.error();
        }
    }

    std::string prefix = layer_name + "experts.";
    const size_t base = prefix.size();
    std::string name;
    const auto key = [&](const char* suffix) -> const std::string& {
        return name.assign(prefix).append(suffix);
    };
    plan.experts.reserve(moe.expert_count);
    for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
    {
        prefix.resize(base);
        prefix += std::to_string(expert_id);
        prefix += '.';

        plan.experts.emplace_back();
        ExpertPlan& expert = plan.experts.back();
        expert.activation = moe.activation;
        expert.activation_limit = moe.activation_limit;
        expert.layout = moe.layout;
        // A draft can mix split and interleaved experts within one layer.
        if (dspark)
            expert.layout = compiled.weights.find_handle(key("gate_up.weight")) != invalid_tensor_handle
                                ? ExpertLayout::InterleavedGateUpDown
                                : ExpertLayout::GateUpDown;
        const bool packed = expert.layout == ExpertLayout::InterleavedGateUpDown
                            || expert.layout == ExpertLayout::PackedGateUpDown;
        if (packed)
        {
            ret = bind_linear(compiled.weights, key("gate_up.weight"), {moe.intermediate_size * 2, compiled.descriptor.hidden_size}, expert.gate_up_weight);
            if (!ret)
                return ret.error();
        }
        else if (expert.layout == ExpertLayout::GateUpDown)
        {
            ret = bind_linear(compiled.weights, key("gate.weight"), {moe.intermediate_size, compiled.descriptor.hidden_size}, expert.gate_weight);
            if (!ret)
                return ret.error();
        }

        if (!packed)
        {
            ret = bind_linear(compiled.weights, key("up.weight"), {moe.intermediate_size, compiled.descriptor.hidden_size}, expert.up_weight);
            if (!ret)
                return ret.error();
        }

        ret = bind_linear(compiled.weights, key("down.weight"), {compiled.descriptor.hidden_size, moe.intermediate_size}, expert.down_weight);
        if (!ret)
            return ret.error();

        if (has_flag(moe.flags, MoeDescriptorProjectionBias))
        {
            if (expert.gate_up_weight != invalid_tensor_handle)
                ret = bind_tensor(compiled.weights, key("gate_up.bias"), {moe.intermediate_size * 2}, compiled.descriptor.activation_dtype, expert.gate_up_bias);
            else
            {
                ret = bind_tensor(compiled.weights, key("gate.bias"), {moe.intermediate_size}, compiled.descriptor.activation_dtype, expert.gate_bias);
                if (!ret)
                    return ret.error();
                ret = bind_tensor(compiled.weights, key("up.bias"), {moe.intermediate_size}, compiled.descriptor.activation_dtype, expert.up_bias);
            }
            if (!ret)
                return ret.error();
            ret = bind_tensor(compiled.weights, key("down.bias"), {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype, expert.down_bias);
            if (!ret)
                return ret.error();
        }
        ret = finalize_expert(compiled.weights, expert, prefix, moe, use_file_backed_experts);
        if (!ret)
            return ret.error();
    }

    if (layer.dense.enabled())
    {
        plan.parallel_ffn = true;
        ret = bind_tensor(compiled.weights,
                          layer_name + "dense_post_ffn_norm.weight",
                          {compiled.descriptor.hidden_size},
                          compiled.descriptor.activation_dtype,
                          plan.dense_post_norm);
        if (!ret)
            return ret;
        ret = bind_tensor(compiled.weights,
                          layer_name + "moe_post_ffn_norm.weight",
                          {compiled.descriptor.hidden_size},
                          compiled.descriptor.activation_dtype,
                          plan.route_post_norm);
        if (!ret)
            return ret;
        ret = bind_tensor(compiled.weights,
                          layer_name + "post_ffn_norm.weight",
                          {compiled.descriptor.hidden_size},
                          compiled.descriptor.activation_dtype,
                          plan.post_norm);
        if (!ret)
            return ret;
        ret = bind_tensor(compiled.weights, layer_name + "output_scale", {1}, compiled.descriptor.activation_dtype, plan.output_scale);
        if (!ret)
            return ret;
    }
    return {};
}

Result<void> compile_dense_layer(CompiledModel& compiled, const std::string& layer_name,
                                 const LayerDescriptor& layer, CompiledLayerPlan& layer_plan,
                                 bool use_vulkan_experts)
{
    const bool parallel_ffn = layer.moe.expert_count != 0;
    const uint32_t hidden_size = compiled.descriptor.hidden_size;
    const std::string norm_prefix = parallel_ffn ? "dense_pre_ffn_norm." : "pre_ffn_norm.";
    auto status = bind_tensor(compiled.weights, layer_name + norm_prefix + "weight",
                              {hidden_size}, compiled.descriptor.activation_dtype,
                              layer_plan.dense_pre_ffn_norm_weight);
    if (!status)
        return status.error();
    if (layer.pre_ffn_norm == NormType::LayerNorm)
    {
        status = bind_tensor(compiled.weights, layer_name + norm_prefix + "bias",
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
        status = bind_linear(compiled.weights, layer_name + "ffn.gate.weight",
                             {layer.dense.intermediate_size, hidden_size},
                             ffn.gate_weight);
        if (!status)
            return status.error();
    }
    status = bind_linear(compiled.weights, layer_name + "ffn.up.weight", {layer.dense.intermediate_size, hidden_size}, ffn.up_weight);
    if (!status)
        return status.error();
    status = bind_linear(compiled.weights, layer_name + "ffn.down.weight", {hidden_size, layer.dense.intermediate_size}, ffn.down_weight);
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
            ffn.cache_key = "dense:" + layer_name + "ffn";
            ffn.residency_group = layer_plan.layer_id;
            ffn.use_gpu_cache = true;
            ffn.weight_size = device_size;
        }
    }
    return {};
}

} // namespace moe
} // namespace ncnn