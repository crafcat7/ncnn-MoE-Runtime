#include "compiler.h"

#include "compiler_internal.h"
#include "graph.h"
#include "kernels/qnk.h"
#include "kernels/int4.h"
#include "models/tensornames.h"
#include "storage/expertcache.h"
#include "backends/vulkan/net/model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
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
                if (dtype != DType::Float32 && dtype != DType::BFloat16 && dtype != DType::Int4
                    && dtype != DType::Float8E4M3 && dtype != DType::MxFp4 && !is_qnk_dtype(dtype))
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

static Result<TensorHandle> require_tensor(const WeightStore& weights, const std::string& name, std::initializer_list<uint32_t> shape, DType dtype)
{
    const TensorHandle handle = weights.find_handle(name);
    if (handle == invalid_tensor_handle)
        return Error{ErrorCode::InvalidModel, "missing tensor: " + name};

    const TensorData& tensor = weights.at(handle);
    if (tensor.dtype != dtype)
        return Error{ErrorCode::InvalidModel, "unexpected dtype for tensor: " + name};
    if (tensor.shape.size() != shape.size()
        || !std::equal(tensor.shape.begin(), tensor.shape.end(), shape.begin()))
        return Error{ErrorCode::InvalidModel, "unexpected shape for tensor: " + name};

    if (dtype == DType::Float32)
    {
        if (tensor.float32_values().size() != tensor.element_count())
            return Error{ErrorCode::InvalidModel, "invalid float32 data length for tensor: " + name};
        if (!tensor.float32_data.empty() && tensor.mapped_data)
            return Error{ErrorCode::InvalidModel, "float32 tensor has duplicate storage: " + name};
        if (!tensor.bfloat16_data.empty()
            || !tensor.int8_data.empty()
            || !tensor.quantization_scales.empty()
            || !tensor.mxfp4_blocks.empty()
            || !tensor.mxfp4_scales.empty())
            return Error{ErrorCode::InvalidModel, "float32 tensor contains quantized storage: " + name};
    }
    else if (dtype == DType::BFloat16)
    {
        if (!has_bf16_payload(tensor))
            return Error{ErrorCode::InvalidModel, "invalid bfloat16 data length for tensor: " + name};
        // A Hybrid model keeps the block-quantized payload behind the BF16
        // expansion so one-row CPU decode can read it without a second upload.
        if (!tensor.bfloat16_data.empty() && tensor.mapped_data && !is_qnk_dtype(tensor.qnk_dtype))
            return Error{ErrorCode::InvalidModel, "bfloat16 tensor has duplicate storage: " + name};
        if (!tensor.float32_data.empty()
            || !tensor.int8_data.empty()
            || !tensor.quantization_scales.empty()
            || !tensor.mxfp4_blocks.empty()
            || !tensor.mxfp4_scales.empty())
            return Error{ErrorCode::InvalidModel, "bfloat16 tensor contains unrelated storage: " + name};
    }
    else if (dtype == DType::Int4)
    {
        auto valid = validate_int4_tensor(tensor);
        if (!valid)
            return valid.error();
    }
    else if (dtype == DType::Int8)
    {
        if (tensor.shape.size() != 2)
            return Error{ErrorCode::InvalidModel, "int8 tensor must be a matrix: " + name};
        if (tensor.int8_values().size() != tensor.element_count())
            return Error{ErrorCode::InvalidModel, "invalid int8 data length for tensor: " + name};
        if (!tensor.int8_data.empty() && tensor.mapped_data)
            return Error{ErrorCode::InvalidModel, "int8 tensor has duplicate storage: " + name};
        if (tensor.quantization_scales.size() != tensor.shape[0])
            return Error{ErrorCode::InvalidModel, "invalid per-row scale count for tensor: " + name};
        if (!tensor.float32_data.empty())
            return Error{ErrorCode::InvalidModel, "int8 tensor contains float32 storage: " + name};
        for (float scale : tensor.quantization_scales)
        {
            if (!std::isfinite(scale) || scale <= 0.0f)
                return Error{ErrorCode::InvalidModel, "invalid int8 scale for tensor: " + name};
        }
    }
    else if (dtype == DType::Float8E4M3)
    {
        if ((!tensor.quantized_data.empty() && tensor.mapped_data)
            || !tensor.float32_data.empty() || !tensor.bfloat16_data.empty()
            || !tensor.int8_data.empty() || !tensor.int64_data.empty()
            || !tensor.mxfp4_blocks.empty() || !tensor.mxfp4_scales.empty()
            || tensor.mxfp4_file_storage)
            return Error{ErrorCode::InvalidModel, "FP8 tensor contains duplicate or unrelated storage: " + name};
        if (tensor.shape.size() != 2 || tensor.float8_values().size() != tensor.element_count())
            return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 data length for tensor: " + name};
        if (tensor.float8_scale_row_size != 1 && tensor.float8_scale_row_size != 128)
            return Error{ErrorCode::InvalidModel, "unsupported FP8 output scale grouping: " + name};
        const uint64_t output_blocks = (tensor.shape[0] + tensor.float8_scale_row_size - 1) / tensor.float8_scale_row_size;
        const uint64_t input_blocks = (tensor.shape[1] + 127) / 128;
        if (tensor.quantization_scales.size() != output_blocks * input_blocks)
            return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 scale count for tensor: " + name};
        for (float scale : tensor.quantization_scales)
        {
            if (!std::isfinite(scale) || scale <= 0.0f)
                return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 scale for tensor: " + name};
        }
    }
    else if (dtype == DType::Int64)
    {
        if (tensor.int64_values().size() != tensor.element_count())
            return Error{ErrorCode::InvalidModel, "invalid int64 data length for tensor: " + name};
    }
    else if (dtype == DType::MxFp4)
    {
        if (tensor.shape.size() != 2 || tensor.shape[1] % 32 != 0)
            return Error{ErrorCode::InvalidModel, "MXFP4 tensor must be a matrix with 32-aligned columns: " + name};
        if (tensor.mxfp4_file_storage)
        {
            const auto& storage = *tensor.mxfp4_file_storage;
            const uint64_t stored_blocks = storage.blocks_size + storage.secondary_blocks_size;
            const uint64_t stored_scales = storage.scales_size + storage.secondary_scales_size;
            const bool gguf = storage.layout == MxFp4FileLayout::GgufBlockInterleaved;
            if (!tensor.mxfp4_blocks.empty()
                || !tensor.mxfp4_scales.empty()
                || storage.blocks_path.empty()
                || (gguf ? !storage.scales_path.empty() || !storage.secondary_scales_path.empty()
                               || stored_blocks != tensor.element_count() / 32 * 17 || stored_scales != 0
                         : storage.scales_path.empty() || stored_blocks != tensor.element_count() / 2
                               || stored_scales != tensor.element_count() / 32))
            {
                return Error{ErrorCode::InvalidModel, "invalid file-backed MXFP4 storage: " + name};
            }
        }
        else
        {
            if (tensor.mxfp4_blocks.size() != tensor.element_count() / 2)
                return Error{ErrorCode::InvalidModel, "invalid MXFP4 block data length for tensor: " + name};
            if (tensor.mxfp4_scales.size() != tensor.element_count() / 32)
                return Error{ErrorCode::InvalidModel, "invalid MXFP4 scale data length for tensor: " + name};
        }
        if (!tensor.float32_data.empty()
            || !tensor.bfloat16_data.empty()
            || !tensor.int8_data.empty()
            || !tensor.int64_data.empty()
            || !tensor.quantized_data.empty()
            || !tensor.quantization_scales.empty()
            || tensor.quantization_group_size != 0
            || !tensor.quantization_zero_points.empty()
            || !tensor.quantization_group_indices.empty()
            || tensor.mapped_data)
            return Error{ErrorCode::InvalidModel, "MXFP4 tensor contains unrelated storage: " + name};
    }
    else if (is_qnk_dtype(dtype))
    {
        if (tensor.shape.size() != 2 || !qnk_shape_supported(dtype, tensor.shape[0], tensor.shape[1]))
        {
            return Error{ErrorCode::InvalidModel, "invalid Qn_K tensor storage: " + name};
        }
        const uint64_t expected_size = qnk_storage_bytes(dtype, tensor.shape[0], tensor.shape[1]);
        if (tensor.mxfp4_file_storage)
        {
            const MxFp4FileStorage& storage = *tensor.mxfp4_file_storage;
            const auto valid_range = [](const std::string& path, uint64_t offset, uint64_t size, bool optional) {
                return optional && path.empty() ? offset == 0 && size == 0
                                                : !path.empty() && size != 0
                                                      && offset <= std::numeric_limits<uint64_t>::max() - size;
            };
            const bool scales_empty = storage.scales_path.empty()
                                      && storage.scales_offset == 0
                                      && storage.scales_size == 0
                                      && storage.secondary_scales_path.empty()
                                      && storage.secondary_scales_offset == 0
                                      && storage.secondary_scales_size == 0;
            const bool has_secondary = !storage.secondary_blocks_path.empty();
            const bool size_overflow = storage.secondary_blocks_size
                                       > std::numeric_limits<uint64_t>::max() - storage.blocks_size;
            const uint64_t stored_size = size_overflow ? 0 : storage.blocks_size + storage.secondary_blocks_size;
            if (storage.layout != MxFp4FileLayout::Separate
                || storage.interleave_rows
                || !scales_empty
                || !valid_range(storage.blocks_path, storage.blocks_offset, storage.blocks_size, false)
                || !valid_range(storage.secondary_blocks_path, storage.secondary_blocks_offset,
                                storage.secondary_blocks_size, true)
                || size_overflow
                || (has_secondary
                    && (tensor.shape[0] % 2 != 0
                        || storage.blocks_size != storage.secondary_blocks_size
                        || expected_size % 2 != 0
                        || storage.blocks_size != expected_size / 2))
                || stored_size != expected_size
                || !tensor.quantized_data.empty()
                || tensor.mapped_data || tensor.mapped_size != 0)
            {
                return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K storage: " + name};
            }
        }
        else if (tensor.qnk_values().size() != expected_size
                 || (!tensor.quantized_data.empty() && tensor.mapped_data))
        {
            return Error{ErrorCode::InvalidModel, "invalid Qn_K tensor storage: " + name};
        }
        if (!tensor.float32_data.empty()
            || !tensor.bfloat16_data.empty()
            || !tensor.int8_data.empty()
            || !tensor.int64_data.empty()
            || !tensor.quantization_scales.empty()
            || tensor.quantization_group_size != 0
            || !tensor.quantization_zero_points.empty()
            || !tensor.quantization_group_indices.empty()
            || !tensor.mxfp4_blocks.empty()
            || !tensor.mxfp4_scales.empty())
        {
            return Error{ErrorCode::InvalidModel, "Qn_K tensor contains unrelated storage: " + name};
        }
    }
    else
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported tensor dtype: " + name};
    }
    if (dtype != DType::Int4)
    {
        auto valid = check_input_columns(tensor);
        if (!valid)
            return valid.error();
    }
    return handle;
}

Result<void> assign_required_tensor(const WeightStore& weights,
                                    const std::string& name,
                                    std::initializer_list<uint32_t> shape,
                                    DType dtype,
                                    TensorHandle& destination)
{
    auto tensor = require_tensor(weights, name, shape, dtype);
    if (!tensor)
        return tensor.error();
    destination = tensor.value();
    return {};
}

Result<TensorHandle> require_linear_tensor(const WeightStore& weights, const std::string& name,
                                           std::initializer_list<uint32_t> shape, DType dtype)
{
    const TensorHandle handle = weights.find_handle(name);
    if (handle != invalid_tensor_handle)
    {
        const DType stored_dtype = weights.at(handle).dtype;
        if (stored_dtype == DType::Float32 || stored_dtype == DType::BFloat16
            || stored_dtype == DType::Int4 || stored_dtype == DType::Int8
            || stored_dtype == DType::Float8E4M3 || stored_dtype == DType::MxFp4 || is_qnk_dtype(stored_dtype))
            dtype = stored_dtype;
    }
    return require_tensor(weights, name, shape, dtype);
}

Result<void> bind_linear_tensor(const WeightStore& weights, const std::string& name,
                                std::initializer_list<uint32_t> shape, DType dtype,
                                TensorHandle& destination)
{
    auto tensor = require_linear_tensor(weights, name, shape, dtype);
    if (!tensor)
        return tensor.error();
    destination = tensor.value();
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

Result<void> compile_model_validated(MoeModelDescriptor descriptor, WeightMapping mapping, CompiledModel& compiled, HybridMode hybrid_mode, const CompilerOption& opt)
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
    for (const LayerDescriptor& layer : compiled.descriptor.layers)
        compiled.max_context = std::max(compiled.max_context, layer.attention.max_context_length);
    compiled.opt.optimization_flags = opt.optimization_flags;
    compiled.opt.num_concurrent_sessions = std::max(1u, opt.num_concurrent_sessions);
    compiled.vulkan_runtime = opt.vulkan_runtime;
    const bool hybrid_requests_vulkan = uses_vulkan(hybrid_mode);
    const bool use_vulkan_dense = hybrid_requests_vulkan && has_flag(opt.flags, BackendVulkanDense);
    const bool use_file_backed_experts = has_flag(opt.flags, BackendFileBackedExperts);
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
    for (auto& entry : mapping)
    {
        auto added = compiled.weights.add(entry.first, std::move(entry.second));
        if (!added)
            return added.error();
    }
    DType embedding_dtype = compiled.descriptor.activation_dtype;
    const TensorHandle embedding_handle = compiled.weights.find_handle("token_embedding.weight");
    if (embedding_handle != invalid_tensor_handle)
    {
        const DType stored_dtype = compiled.weights.at(embedding_handle).dtype;
        if (stored_dtype == DType::Int4 || stored_dtype == DType::MxFp4 || is_qnk_dtype(stored_dtype))
            embedding_dtype = stored_dtype;
    }
    auto embedding = require_tensor(compiled.weights, "token_embedding.weight", {compiled.descriptor.vocabulary_size, compiled.descriptor.hidden_size}, embedding_dtype);
    if (!embedding)
        return embedding.error();
    compiled.token_embedding = embedding.value();

    if (compiled.descriptor.final_norm == NormType::RmsNorm)
    {
        auto final_norm = require_tensor(compiled.weights, "final_norm.weight", {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype);
        if (!final_norm)
            return final_norm.error();
        compiled.final_norm_weight = final_norm.value();
    }
    else if (compiled.descriptor.final_norm == NormType::LayerNorm)
    {
        auto final_norm = require_tensor(compiled.weights, "final_norm.weight", {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype);
        if (!final_norm)
            return final_norm.error();
        compiled.final_norm_weight = final_norm.value();
        auto final_norm_bias = require_tensor(compiled.weights, "final_norm.bias", {compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype);
        if (!final_norm_bias)
            return final_norm_bias.error();
        compiled.final_norm_bias = final_norm_bias.value();
    }
    else if (compiled.descriptor.final_norm != NormType::None)
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported final normalization"};
    }

    auto lm_head = require_linear_tensor(compiled.weights, "lm_head.weight", {compiled.descriptor.vocabulary_size, compiled.descriptor.hidden_size}, compiled.descriptor.activation_dtype);
    if (!lm_head)
        return lm_head.error();
    compiled.lm_head_weight = lm_head.value();
    if (compiled.weights.find_handle("lm_head.bias") != invalid_tensor_handle)
    {
        auto lm_head_bias = require_tensor(compiled.weights, "lm_head.bias", {compiled.descriptor.vocabulary_size}, compiled.descriptor.activation_dtype);
        if (!lm_head_bias)
            return lm_head_bias.error();
        compiled.lm_head_bias = lm_head_bias.value();
    }
    if (compiled.descriptor.hyper_connection_kind == HyperConnectionKind::Sinkhorn)
    {
        const uint32_t hyper_columns = compiled.descriptor.hyper_connection_multiplier * compiled.descriptor.hidden_size;
        auto status = bind_linear_tensor(compiled.weights, "hyper.head.function", {compiled.descriptor.hyper_connection_multiplier, hyper_columns}, DType::Float32, compiled.hyper_head_function);
        if (!status)
            return status.error();
        status = assign_required_tensor(compiled.weights, "hyper.head.base", {compiled.descriptor.hyper_connection_multiplier}, DType::Float32, compiled.hyper_head_base);
        if (!status)
            return status.error();
        status = assign_required_tensor(compiled.weights, "hyper.head.scale", {1}, DType::Float32, compiled.hyper_head_scale);
        if (!status)
            return status.error();
        if (compiled.descriptor.hyper_connection_iterations == 0 || compiled.descriptor.hyper_connection_epsilon <= 0.0f)
            return Error{ErrorCode::InvalidModel, "invalid hyper-connection configuration"};
    }
    else if (compiled.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
    {
        if (compiled.descriptor.hyper_connection_multiplier <= 1
            || compiled.descriptor.hyper_connection_low_rank == 0)
        {
            return Error{ErrorCode::InvalidModel, "invalid gated-residual configuration"};
        }
        auto status = compile_gated_residual_plan(compiled.weights, "gated_residual.head.", compiled.descriptor,
                                                  false, compiled.gated_residual_head);
        if (!status)
            return status.error();
    }

    compiled.net.layer_plans.reserve(layer_count);
    for (uint32_t layer_id = 0; layer_id < layer_count; ++layer_id)
    {
        const LayerDescriptor& layer = compiled.descriptor.layers[layer_id];
        const MoeDescriptor& moe = layer.moe;
        if ((layer.dense.enabled() || moe.expert_count != 0)
            && layer.pre_ffn_norm != NormType::RmsNorm
            && layer.pre_ffn_norm != NormType::LayerNorm
            && !(compiled.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual
                 && layer.pre_ffn_norm == NormType::None))
            return Error{ErrorCode::UnsupportedModel, "the reference runtime requires RMSNorm or LayerNorm before each MoE block"};
        if (has_flag(moe.flags, MoeDescriptorSharedExpertGate)
            && moe.shared_expert_count == 0)
        {
            return Error{ErrorCode::InvalidModel, "shared Expert gate requires a shared Expert"};
        }
        if (moe.expert_weight_dtype != DType::Float32
            && moe.expert_weight_dtype != DType::BFloat16
            && moe.expert_weight_dtype != DType::Int4
            && moe.expert_weight_dtype != DType::Int8
            && moe.expert_weight_dtype != DType::Float8E4M3
            && moe.expert_weight_dtype != DType::MxFp4
            && !is_qnk_dtype(moe.expert_weight_dtype))
            return Error{ErrorCode::UnsupportedModel, "expert weights must use float32, bfloat16, INT4, int8, FP8, MXFP4, or Qn_K"};
        if (moe.expert_weight_dtype == DType::MxFp4 && !has_flag(opt.flags, BackendMxfp4CpuKernel))
        {
            return Error{ErrorCode::UnsupportedModel, "backend capabilities do not provide an MXFP4 CPU expert kernel"};
        }

        compiled.net.layer_plans.emplace_back();
        CompiledLayerPlan& layer_plan = compiled.net.layer_plans.back();
        layer_plan.layer_id = layer_id;
        layer_plan.vulkan_device_index = choose_layer_device(use_vulkan_dense, dense_device_indices, device_layer_counts, smooth_device_scores, total_device_score);
        layer_plan.moe.top_k = moe.top_k;
        layer_plan.moe.router_group_count = moe.router_group_count;
        layer_plan.moe.router_top_k_groups = moe.router_top_k_groups;
        layer_plan.moe.score_function = moe.score_function;
        layer_plan.moe.normalization = moe.normalization;
        layer_plan.moe.routed_scaling_factor = moe.routed_scaling_factor;
        layer_plan.moe.jitter = moe.jitter;
        layer_plan.moe.has_shared_expert = moe.shared_expert_count != 0;

        const std::string layer_name = layer_prefix(layer_id);
        if (compiled.descriptor.hyper_connection_kind == HyperConnectionKind::Sinkhorn)
        {
            const uint32_t multiplier = compiled.descriptor.hyper_connection_multiplier;
            const uint32_t mix_count = (2 + multiplier) * multiplier;
            const uint32_t hyper_columns = multiplier * compiled.descriptor.hidden_size;
            auto status = bind_linear_tensor(compiled.weights, layer_name + "hyper.attention.function", {mix_count, hyper_columns}, DType::Float32, layer_plan.hyper_connection.attention_function);
            if (!status)
                return status.error();
            status = assign_required_tensor(compiled.weights, layer_name + "hyper.attention.base", {mix_count}, DType::Float32, layer_plan.hyper_connection.attention_base);
            if (!status)
                return status.error();
            status = assign_required_tensor(compiled.weights, layer_name + "hyper.attention.scale", {3}, DType::Float32, layer_plan.hyper_connection.attention_scale);
            if (!status)
                return status.error();
            status = bind_linear_tensor(compiled.weights, layer_name + "hyper.ffn.function", {mix_count, hyper_columns}, DType::Float32, layer_plan.hyper_connection.ffn_function);
            if (!status)
                return status.error();
            status = assign_required_tensor(compiled.weights, layer_name + "hyper.ffn.base", {mix_count}, DType::Float32, layer_plan.hyper_connection.ffn_base);
            if (!status)
                return status.error();
            status = assign_required_tensor(compiled.weights, layer_name + "hyper.ffn.scale", {3}, DType::Float32, layer_plan.hyper_connection.ffn_scale);
            if (!status)
                return status.error();
        }
        else if (compiled.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual)
        {
            auto status = compile_gated_residual_plan(compiled.weights, layer_name + "gated_residual.attention.",
                                                      compiled.descriptor, true,
                                                      layer_plan.attention_gated_residual);
            if (!status)
                return status.error();
            status = compile_gated_residual_plan(compiled.weights, layer_name + "gated_residual.ffn.",
                                                 compiled.descriptor, true,
                                                 layer_plan.ffn_gated_residual);
            if (!status)
                return status.error();
        }
        if (layer.attention.kind != AttentionKind::None)
        {
            const AttentionDescriptor& attention = layer.attention;
            if (layer.pre_attention_norm != NormType::RmsNorm
                && layer.pre_attention_norm != NormType::LayerNorm
                && !(compiled.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual
                     && layer.pre_attention_norm == NormType::None))
                return Error{ErrorCode::UnsupportedModel, "attention requires a pre-attention RMSNorm or LayerNorm"};
            AttentionBlockPlan& plan = layer_plan.attention;
            plan.norm_epsilon = compiled.descriptor.norm_epsilon;
            plan.kv_cache_dtype = compiled.descriptor.kv_cache_dtype;
            if (attention.kind == AttentionKind::MultiHeadLatent)
            {
                auto status = compile_latent_attention(compiled.weights, layer_name, compiled.descriptor, attention, plan);
                if (!status)
                    return status.error();
            }
            else if (attention.kind == AttentionKind::GatedDeltaNet)
            {
                auto status = compile_gated_delta_attention(compiled.weights,
                                                            layer_name,
                                                            compiled.descriptor,
                                                            attention,
                                                            plan);
                if (!status)
                    return status.error();
            }
            else if (attention.kind == AttentionKind::Mamba2)
            {
                auto status = compile_mamba2(compiled.weights,
                                             layer_name,
                                             compiled.descriptor,
                                             attention,
                                             plan);
                if (!status)
                    return status.error();
            }
            else
            {
                auto status = compile_standard_attention(compiled.weights, layer_name, compiled.descriptor, layer, plan);
                if (!status)
                    return status.error();
            }
        }

        auto ple_status = compile_ple_plan(compiled, layer_name, layer.ple, layer_plan.ple);
        if (!ple_status)
            return ple_status.error();

        Result<void> ret;
        const bool parallel_ffn = layer.dense.enabled() && layer.moe.expert_count != 0;
        if (parallel_ffn)
        {
            ret = compile_dense_layer(compiled, layer_name, layer, layer_plan,
                                      has_flag(opt.flags, BackendVulkanExperts), true);
            if (!ret)
                return ret.error();
            ret = compile_moe_layer(compiled, layer_name, layer, layer_plan, use_file_backed_experts);
            if (!ret)
                return ret.error();
            layer_plan.moe.parallel_ffn = true;
            ret = assign_required_tensor(compiled.weights,
                                         layer_name + "dense_post_ffn_norm.weight",
                                         {compiled.descriptor.hidden_size},
                                         compiled.descriptor.activation_dtype,
                                         layer_plan.moe.dense_post_norm);
            if (!ret)
                return ret.error();
            ret = assign_required_tensor(compiled.weights,
                                         layer_name + "moe_post_ffn_norm.weight",
                                         {compiled.descriptor.hidden_size},
                                         compiled.descriptor.activation_dtype,
                                         layer_plan.moe.route_post_norm);
            if (!ret)
                return ret.error();
            ret = assign_required_tensor(compiled.weights,
                                         layer_name + "post_ffn_norm.weight",
                                         {compiled.descriptor.hidden_size},
                                         compiled.descriptor.activation_dtype,
                                         layer_plan.moe.post_norm);
            if (!ret)
                return ret.error();
            ret = assign_required_tensor(compiled.weights,
                                         layer_name + "output_scale",
                                         {1},
                                         compiled.descriptor.activation_dtype,
                                         layer_plan.moe.output_scale);
            if (!ret)
                return ret.error();
        }
        else if (layer.dense.enabled())
        {
            ret = compile_dense_layer(compiled, layer_name, layer, layer_plan,
                                      has_flag(opt.flags, BackendVulkanExperts));
            if (!ret)
                return ret.error();
        }
        else if (moe.expert_count != 0)
        {
            ret = compile_moe_layer(compiled, layer_name, layer, layer_plan, use_file_backed_experts);
            if (!ret)
                return ret.error();
        }
    }

    auto speculative = compile_speculative_model(compiled, use_file_backed_experts);
    if (!speculative)
        return speculative.error();
    auto prepared = prepare_model_pipeline(compiled, opt);
    if (!prepared)
        return prepared.error();
    auto graph = build_graph(compiled, has_flag(opt.flags, BackendVulkanExperts));
    if (!graph)
        return graph.error();
    if (use_vulkan_dense)
        release_host_copies(compiled);
    compiled.weights.finalize();
    return {};
}

} // namespace moe
} // namespace ncnn