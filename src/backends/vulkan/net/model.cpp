#include "backends/vulkan/net/model.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/expert/backend.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/hyperconnection_vulkan.h"
#include "backends/vulkan/layer/latentattention_vulkan.h"
#include "backends/vulkan/layer/mamba2_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/layer/router_vulkan.h"
#include "backends/vulkan/linear/dense_projection.h"
#include "backends/vulkan/linear/linear.h"
#include "backends/vulkan/net/latent_layer.h"
#include "backends/vulkan/net/layer_head.h"
#include "backends/vulkan/net/residual_layer.h"
#include "engine/expert.h"
#include "graph/compiledmodel.h"
#include "graph/compiler.h"
#include "graph/resourceplan.h"
#include "kernels/bfloat16.h"
#include "kernels/qnk.h"
#include "storage/weightstore.h"

#include <gpu.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

struct PrepareAttentionOpContext
{
    CompiledModel* compiled;
    CompiledLayerPlan* layer;
    bool attention_enabled;
};

struct PrepareSharedOpContext
{
    CompiledModel* compiled;
    CompiledLayerPlan* layer;
};

struct PrepareLmHeadContext
{
    CompiledModel* compiled;
    uint64_t alignment;
    uint32_t device;
};

struct PrepareDenseFfnContext
{
    CompiledModel* compiled;
    CompiledLayerPlan* layer;
};

struct PrepareDenseSegmentContext
{
    CompiledModel* compiled;
    CompiledLayerPlan* layer;
    std::shared_ptr<GpuSegment_vulkan>* segment;
};

static Result<void> prepare_attn_group_cb(void* userdata);
static bool support_attn_group_cb(void* userdata);
static Result<void> prepare_shared_group_cb(void* userdata);
static bool support_shared_group_cb(void* userdata);
static Result<void> prepare_lm_head_group_cb(void* userdata);
static bool support_lm_head_group_cb(void* userdata);
static Result<void> prepare_dense_ffn_group_cb(void* userdata);
static bool support_dense_ffn_group_cb(void* userdata);
static Result<void> prepare_dense_segment_group_cb(void* userdata);
static bool support_dense_segment_group_cb(void* userdata);

// Holds resolved Vulkan linear operator variants for one dense projection weight.
struct ProjectionOperators
{
    std::shared_ptr<Bfloat16Linear_vulkan> bf16;
    std::shared_ptr<Linear> fp32;
    std::shared_ptr<QnkLinear_vulkan> qnk;
    std::shared_ptr<Float8Linear_vulkan> fp8;
};

// Hybrid mode intentionally keeps components without a complete device product
// on the CPU, but a device-requested component that ends up there must stay
// observable instead of silently changing execution. One diagnostic per
// operation keeps the log compact for models that are CPU-only by design.
enum class FallbackOp : uint32_t
{
    Attention = 0,
    GatedDeltaNet,
    Mamba2,
    SharedExpert,
    LmHead,
    DenseFfn
};

static const char* fallback_name(FallbackOp operation) noexcept
{
    switch (operation)
    {
    case FallbackOp::Attention: return "Attention";
    case FallbackOp::GatedDeltaNet: return "Gated DeltaNet";
    case FallbackOp::Mamba2: return "Mamba2";
    case FallbackOp::SharedExpert: return "Shared Expert";
    case FallbackOp::LmHead: return "LM head";
    default: return "dense FFN";
    }
}

static void note_vulkan_cpu_fallback(FallbackOp operation, uint32_t layer_id)
{
    static AtomicInt32 reported = {0};
    const uint32_t bit = 1u << static_cast<uint32_t>(operation);
    int32_t expected = reported.load();
    for (;;)
    {
        if ((static_cast<uint32_t>(expected) & bit) != 0)
            return;
        const int32_t desired = static_cast<int32_t>(static_cast<uint32_t>(expected) | bit);
        if (reported.compare_exchange(&expected, desired))
            break;
    }
    std::fprintf(stderr,
                 "[ncnn-moe] Vulkan %s stays on the CPU (first at layer %u): the device product is "
                 "unsupported for this model or exceeds the device budget\n",
                 fallback_name(operation), layer_id);
}

static Result<void> prepare_linear_vk(WeightStore& weights,
                                      CompiledOperatorTable& operators,
                                      TensorHandle matrix_handle,
                                      TensorHandle bias_handle,
                                      uint32_t vulkan_device_index,
                                      const VulkanRuntimePtr& vulkan_runtime,
                                      uint64_t optimization_flags,
                                      uint32_t input_group_count = 1,
                                      bool prefer_bfloat16_vulkan = true,
                                      bool allow_float32_fallback = true)
{
    TensorData& matrix = weights.at_mutable(matrix_handle);
    CompiledOperator& compiled_operator = operators.at_weight_mutable(matrix_handle);
    const TensorData* bias = bias_handle == invalid_tensor_handle ? nullptr : &weights.at(bias_handle);
    if (matrix.dtype == DType::Int8)
    {
        // INT8 dense weights keep their host payload for the CPU reference path;
        // the device copy is an owned BF16 expansion that reuses the proven
        // Bfloat16Linear_vulkan kernels.
        compiled_operator.bfloat16 = Bfloat16Linear_vulkan::create_int8(matrix,
                                                                        bias,
                                                                        vulkan_device_index,
                                                                        vulkan_runtime,
                                                                        optimization_flags);
        if (!compiled_operator.bfloat16)
            return Error{ErrorCode::InternalError, "failed to create the Vulkan INT8 Linear operator for BF16-expanded weights (the input columns must be 4-aligned, the device needs a 32-wide subgroup, the expanded matrix must fit maxStorageBufferRange, and the weight upload must succeed)"};
        bind_dense(compiled_operator);
        return {};
    }
    if (matrix.dtype == DType::Float8E4M3)
    {
        compiled_operator.float8 = Float8Linear_vulkan::create(matrix,
                                                               bias,
                                                               input_group_count,
                                                               vulkan_device_index,
                                                               vulkan_runtime,
                                                               optimization_flags);
        if (!compiled_operator.float8)
            return Error{ErrorCode::InternalError, "failed to create Vulkan FP8 Linear operator"};
        bind_dense(compiled_operator);
        return {};
    }
    if (matrix.dtype == DType::Int4 || matrix.dtype == DType::MxFp4 || is_qnk_dtype(matrix.dtype)
        || (input_group_count > 1 && (matrix.dtype == DType::BFloat16 || matrix.dtype == DType::Float32)))
    {
        if (matrix.dtype == DType::Int4 || !is_qnk_dtype(matrix.dtype)
            || has_flag(optimization_flags, OptimizationVulkanQnK))
        {
            compiled_operator.qnk = QnkLinear_vulkan::create(matrix,
                                                             bias,
                                                             vulkan_device_index,
                                                             vulkan_runtime,
                                                             optimization_flags, input_group_count);
            if (!compiled_operator.qnk)
                return Error{ErrorCode::InternalError, "failed to create Vulkan Qn_K Linear operator"};
            bind_dense(compiled_operator);
        }
        return {};
    }
    if (matrix.dtype != DType::Float32 && matrix.dtype != DType::BFloat16)
        return {};
    if (matrix.dtype == DType::BFloat16
        && prefer_bfloat16_vulkan)
    {
        compiled_operator.bfloat16 = Bfloat16Linear_vulkan::create(matrix,
                                                                   bias,
                                                                   vulkan_device_index,
                                                                   vulkan_runtime,
                                                                   optimization_flags);
        if (compiled_operator.bfloat16)
        {
            bind_dense(compiled_operator);
            return {};
        }
        if (!allow_float32_fallback)
            return Error{ErrorCode::InternalError, "failed to create Vulkan BF16 Linear operator"};
    }
    const std::shared_ptr<Linear> linear = Linear::create(matrix,
                                                          bias,
                                                          vulkan_device_index,
                                                          vulkan_runtime,
                                                          optimization_flags);
    if (!linear)
        return Error{ErrorCode::InternalError, "failed to create Vulkan InnerProduct operator"};
    compiled_operator.command_graph_linear = linear;
    bind_dense(compiled_operator);
    return {};
}

static Result<void> prepare_lm_head_operator(CompiledModel& compiled, bool allow_float32_fallback = true,
                                             bool prefer_bfloat16_vulkan = true)
{
    auto prepared = prepare_linear_vk(compiled.weights, compiled.operators, compiled.lm_head_weight, compiled.lm_head_bias,
                                      compiled.opt.vulkan_device_index, compiled.vulkan_runtime,
                                      compiled.opt.optimization_flags, 1, prefer_bfloat16_vulkan, allow_float32_fallback);
    if (!prepared)
        return prepared.error();
    const CompiledOperator& lm_head_operator = compiled.operators.at_weight(compiled.lm_head_weight);
    if (lm_head_operator.bfloat16
        && compiled.final_norm_weight != invalid_tensor_handle
        && compiled.descriptor.final_norm == NormType::RmsNorm)
    {
        (void)lm_head_operator.bfloat16->prepare_rms_norm(compiled.weights.at(compiled.final_norm_weight),
                                                          compiled.descriptor.norm_epsilon,
                                                          compiled.descriptor.norm_weight_offset);
    }
    return {};
}

bool support_vulkan_experts(const WeightStore& weights,
                            const MoeBlockPlan& moe,
                            uint64_t optimization_flags) noexcept
{
    if (moe.experts.empty())
        return false;
    for (const ExpertPlan& expert : moe.experts)
    {
        const TensorHandle gate = ffn_gate_weight(expert);
        const TensorHandle separate_up = ffn_up_weight(expert);
        if (gate == invalid_tensor_handle || expert.down_weight == invalid_tensor_handle)
            return false;
        const TensorData* up = separate_up == invalid_tensor_handle ? nullptr : &weights.at(separate_up);
        if (!support_vulkan_expert(expert, weights.at(gate), weights.at(expert.down_weight), optimization_flags, up))
            return false;
    }
    // A scheduled ExpertGroup promises device execution for every routable
    // Expert; one supported bank cannot make a mixed unsupported group GPU.
    return true;
}

bool support_vulkan_attention(const CompiledOperatorTable& operators,
                              const AttentionBlockPlan& attention) noexcept
{
    return attention_vulkan_supported(operators, attention);
}

static uint64_t release_storage(TensorData& tensor)
{
    uint64_t released_size = 0;
    if (tensor.dtype == DType::Float32)
    {
        released_size = tensor.float32_data.size() * sizeof(float);
        std::vector<float>().swap(tensor.float32_data);
    }
    else if (tensor.dtype == DType::BFloat16)
    {
        released_size = tensor.bfloat16_data.size() * sizeof(uint16_t)
                        + tensor.quantized_data.size();
        std::vector<uint16_t>().swap(tensor.bfloat16_data);
        std::vector<uint8_t>().swap(tensor.quantized_data);
    }
    else if (tensor.dtype == DType::Float8E4M3)
    {
        released_size = tensor.quantized_data.size() + tensor.quantization_scales.size() * sizeof(float);
        std::vector<uint8_t>().swap(tensor.quantized_data);
        std::vector<float>().swap(tensor.quantization_scales);
    }
    else if (tensor.dtype == DType::Q8_0)
    {
        released_size = tensor.quantized_data.size();
        std::vector<uint8_t>().swap(tensor.quantized_data);
    }
    else if (tensor.dtype == DType::Int8)
    {
        // The Vulkan operator owns an expanded BF16 device copy, so the host
        // INT8 payload and its per-row scales are no longer needed.
        released_size = tensor.int8_data.size() + tensor.quantization_scales.size() * sizeof(float);
        std::vector<int8_t>().swap(tensor.int8_data);
        std::vector<float>().swap(tensor.quantization_scales);
    }
    else
    {
        return 0;
    }
    tensor.mapped_data.reset();
    tensor.mapped_size = 0;
    return released_size;
}

static void release_dense(CompiledModel& compiled, TensorHandle handle)
{
    if (handle == invalid_tensor_handle)
        return;
    const uint64_t released = release_storage(compiled.weights.at_mutable(handle));
    if (released != 0)
    {
        compiled.released_dense_host_size = saturating_add_u64(compiled.released_dense_host_size,
                                                               released);
        CompiledOperator& op = compiled.operators.at_weight_mutable(handle);
        op.cpu.residency = WeightResidencyPolicy::DeviceOnly;
        op.cpu.release_host_packs();
    }
}

void release_host_copies(CompiledModel& compiled)
{
    typedef std::map<std::shared_ptr<const uint8_t>, uint64_t, std::owner_less<std::shared_ptr<const uint8_t>>> MappedOwners;
    const auto mapped_owners = [&compiled] {
        MappedOwners owners;
        for (TensorHandle handle = 0; handle < compiled.weights.size(); ++handle)
        {
            const TensorData& tensor = compiled.weights.at(handle);
            if (tensor.mapped_data)
                owners[tensor.mapped_data] = std::max(owners[tensor.mapped_data], tensor.mapped_size);
        }
        return owners;
    };
    const MappedOwners previous_owners = mapped_owners();
    // FP8 Shared Experts keep their CPU fallback despite resident Vulkan projections.
    std::vector<TensorHandle> shared_fallback_handles;
    const auto retain_shared = [&](const CompiledLayerPlan& layer) {
        if (has_flag(layer.attention.flags, AttentionBlockMrope))
        {
            const AttentionBlockPlan& attention = layer.attention;
            const TensorHandle mrope_handles[] = {
                attention.query_weight,
                attention.key_weight,
                attention.value_weight,
                attention.output_weight,
                attention.output_gate_weight,
                attention.pre_attention_norm_weight,
                attention.pre_attention_norm_bias,
                attention.query_norm_weight,
                attention.key_norm_weight,
                attention.sinks,
                attention.attn_post_norm,
            };
            for (TensorHandle handle : mrope_handles)
            {
                if (handle != invalid_tensor_handle)
                    shared_fallback_handles.push_back(handle);
            }
        }
        if (!layer.moe.has_shared_expert)
            return;
        const ExpertPlan& shared = layer.moe.shared_expert;
        if (shared.gate_weight != invalid_tensor_handle
            && compiled.weights.at(shared.gate_weight).dtype == DType::Float8E4M3)
        {
            shared_fallback_handles.push_back(shared.gate_weight);
            shared_fallback_handles.push_back(shared.up_weight);
            shared_fallback_handles.push_back(shared.down_weight);
            if (layer.moe.shared_expert_gate_weight != invalid_tensor_handle
                && compiled.weights.at(layer.moe.shared_expert_gate_weight).dtype == DType::Float8E4M3)
                shared_fallback_handles.push_back(layer.moe.shared_expert_gate_weight);
        }
    };
    for (const CompiledLayerPlan& layer : compiled.net.layer_plans)
        retain_shared(layer);
    for (const CompiledLayerPlan& layer : compiled.speculative.net.layer_plans)
        retain_shared(layer);
    for (TensorHandle handle : shared_fallback_handles)
    {
        if (handle != invalid_tensor_handle)
            compiled.operators.at_weight_mutable(handle).cpu.residency = WeightResidencyPolicy::HybridDual;
    }
    for (TensorHandle handle = 0; handle < compiled.weights.size(); ++handle)
    {
        if (uses_vulkan_dense_operator(compiled.operators.at_weight(handle))
            && std::find(shared_fallback_handles.begin(), shared_fallback_handles.end(), handle) == shared_fallback_handles.end())
        {
            release_dense(compiled, handle);
        }
    }

    const auto release_fused_layer_handles = [&compiled](CompiledLayerPlan& layer) {
        AttentionBlockPlan& attention = layer.attention;
        const bool keep_mrope_host = has_flag(attention.flags, AttentionBlockMrope);
        const bool qkv_fused = attention.fused_qkv_operator != invalid_compiled_operator_handle
                               || attention.fused_qkv_gate_bfloat16_operator != invalid_compiled_operator_handle;
        if (qkv_fused && !keep_mrope_host)
        {
            release_dense(compiled, attention.query_weight);
            release_dense(compiled, attention.key_weight);
            release_dense(compiled, attention.value_weight);
        }
        if (attention.fused_qkv_gate_bfloat16_operator != invalid_compiled_operator_handle && !keep_mrope_host)
            release_dense(compiled, attention.output_gate_weight);

        if (attention.fused_delta_input_operator != invalid_compiled_operator_handle
            && attention.gated_delta_vulkan_operator != invalid_compiled_operator_handle
            && compiled.operators.at(attention.gated_delta_vulkan_operator).gated_delta
            && uses_vulkan_dense_operator(compiled.operators.at(attention.fused_delta_input_operator)))
        {
            release_dense(compiled, attention.delta_qkv_weight);
            release_dense(compiled, attention.delta_z_weight);
            release_dense(compiled, attention.delta_beta_weight);
            release_dense(compiled, attention.delta_alpha_weight);
        }
        if (attention.mamba_vulkan_operator != invalid_compiled_operator_handle
            && compiled.operators.at(attention.mamba_vulkan_operator).mamba2)
        {
            release_dense(compiled, attention.mamba_in_proj_weight);
            release_dense(compiled, attention.output_weight);
            // The FP32 Mamba2 path keeps the input RMSNorm on the host, so its
            // weight must stay resident unless the fused operator owns it.
            if (compiled.operators.at(attention.mamba_vulkan_operator).mamba2->has_input_rms_norm())
                release_dense(compiled, attention.pre_attention_norm_weight);
        }

        if (attention.vulkan_attention_operator != invalid_compiled_operator_handle && !keep_mrope_host)
        {
            release_dense(compiled, attention.pre_attention_norm_weight);
            release_dense(compiled, attention.sinks);
            if (has_flag(attention.flags, AttentionBlockPostNorm))
                release_dense(compiled, attention.attn_post_norm);
            if (has_flag(attention.flags, AttentionBlockQueryKeyNorm))
            {
                release_dense(compiled, attention.query_norm_weight);
                release_dense(compiled, attention.key_norm_weight);
            }
        }

        if (layer.moe.fused_shared_input_bfloat16_operator != invalid_compiled_operator_handle)
        {
            release_dense(compiled, layer.moe.shared_expert.gate_weight);
            release_dense(compiled, layer.moe.shared_expert.up_weight);
            release_dense(compiled, layer.moe.shared_expert_gate_weight);
        }
        const ExpertPlan& shared = layer.moe.shared_expert;
        const auto& shared_chain = compiled.operators.at(shared.vulkan_operator).qnk_expert;
        if (layer.moe.has_shared_expert && shared_chain && shared_chain->has_router_gate())
            release_dense(compiled, layer.moe.shared_expert_gate_weight);
        if (layer.moe.has_shared_expert && shared.vulkan_operator != invalid_compiled_operator_handle
            && compiled.operators.at(shared.vulkan_operator).qnk_expert
            && compiled.weights.at(shared.gate_weight).dtype == DType::Q8_0
            && compiled.weights.at(shared.up_weight).dtype == DType::Q8_0
            && compiled.weights.at(shared.down_weight).dtype == DType::Q8_0)
        {
            release_dense(compiled, shared.gate_weight);
            release_dense(compiled, shared.up_weight);
            release_dense(compiled, shared.down_weight);
        }
        const ExpertPlan& dense = layer.dense_ffn;
        if (dense.down_weight != invalid_tensor_handle && !dense.use_gpu_cache
            && support_vulkan_ffn(compiled.operators, dense))
        {
            release_dense(compiled, dense.gate_weight);
            release_dense(compiled, dense.up_weight);
            release_dense(compiled, dense.down_weight);
        }
    };

    for (CompiledLayerPlan& layer : compiled.net.layer_plans)
        release_fused_layer_handles(layer);
    for (CompiledLayerPlan& layer : compiled.speculative.net.layer_plans)
        release_fused_layer_handles(layer);

    // The vocabulary matrix is the largest dense tensor; release it once the
    // device head owns the weights. A tied embedding keeps the shared mapping
    if (compiled.lm_head_weight != invalid_tensor_handle
        && compiled.lm_head_weight != compiled.token_embedding
        && std::any_of(compiled.net.layers.begin(), compiled.net.layers.end(), [](const Layer& node) {
               return node.kind == LayerKind::LmHead && node.backend == ExecutionBackend::Vulkan;
           }))
    {
        const CompiledOperator& head = compiled.operators.at_weight(compiled.lm_head_weight);
        if (head.has_dense())
            release_dense(compiled, compiled.lm_head_weight);
    }

    const MappedOwners retained_owners = mapped_owners();
    for (const auto& owner : previous_owners)
    {
        // Tied embeddings and aliased ranges keep their mapping resident until
        // the last model reference is gone. Partial owner release grants no credit.
        if (retained_owners.find(owner.first) == retained_owners.end())
            compiled.released_dense_host_size = saturating_add_u64(compiled.released_dense_host_size, owner.second);
    }
}

// BF16 UpDown experts skip the gate projection and use the ungated activation.
static bool updown_bf16_ffn(const ExpertPlan& ffn, const TensorData& up, const TensorData& down)
{
    return ffn.activation == ExpertActivation::Relu2
           && up.dtype == DType::BFloat16 && down.dtype == DType::BFloat16
           && up.shape.size() == 2 && up.shape[0] % 4 == 0;
}

// INT8 dense weights become BF16 device copies, so they must satisfy the same
// activation/layout contract as the fused BF16 kernels. Shapes are checked
// against one another because the fused gate/up operator is decoded by the
// shared FFN wrapper as one wide projection.
static bool ffn_int8_chain_supported(const ExpertPlan& ffn,
                                     const TensorData* gate,
                                     const TensorData* up,
                                     const TensorData* down) noexcept
{
    if (!up || !down || up->dtype != DType::Int8 || down->dtype != DType::Int8
        || up->shape.size() != 2 || down->shape.size() != 2
        || up->shape[0] % 4 != 0 || down->shape[1] != up->shape[0])
    {
        return false;
    }
    uint32_t input_columns = 0;
    uint32_t output_columns = 0;
    if (!Bfloat16Linear_vulkan::int8_compatible(*up, input_columns, output_columns)
        || !Bfloat16Linear_vulkan::int8_compatible(*down, input_columns, output_columns))
    {
        return false;
    }
    if (ffn.layout == ExpertLayout::UpDown)
        return gate == nullptr && ffn.activation == ExpertActivation::Relu2;
    if (!gate || gate->dtype != DType::Int8 || gate->shape != up->shape)
        return false;
    if (!Bfloat16Linear_vulkan::int8_compatible(*gate, input_columns, output_columns))
        return false;
    return ffn.activation == ExpertActivation::Silu
           || ffn.activation == ExpertActivation::DeepSeekSwiGlu
           || ffn.activation == ExpertActivation::GeluTanh;
}

static Result<void> prepare_ffn_operators(WeightStore& weights,
                                          CompiledOperatorTable& operators,
                                          ExpertPlan& ffn,
                                          uint32_t vulkan_device_index,
                                          const VulkanRuntimePtr& vulkan_runtime,
                                          uint64_t optimization_flags,
                                          bool allow_float32_fallback = true)
{
    const TensorData& up = weights.at(ffn.up_weight);
    const TensorData& down = weights.at(ffn.down_weight);
    if (ffn.layout == ExpertLayout::UpDown)
    {
        if (updown_bf16_ffn(ffn, up, down))
        {
            auto up_op = Bfloat16Linear_vulkan::create(up, nullptr, vulkan_device_index,
                                                       vulkan_runtime, optimization_flags);
            if (up_op)
            {
                ffn.vulkan_operator = operators.allocate();
                operators.at_mutable(ffn.vulkan_operator).bfloat16 = std::move(up_op);
                return prepare_linear_vk(weights, operators, ffn.down_weight, invalid_tensor_handle,
                                         vulkan_device_index, vulkan_runtime, optimization_flags,
                                         1, true, allow_float32_fallback);
            }
        }
        if (ffn_int8_chain_supported(ffn, nullptr, &up, &down))
        {
            auto up_op = Bfloat16Linear_vulkan::create_int8(up, nullptr, vulkan_device_index,
                                                            vulkan_runtime, optimization_flags);
            if (up_op)
            {
                ffn.vulkan_operator = operators.allocate();
                operators.at_mutable(ffn.vulkan_operator).bfloat16 = std::move(up_op);
                return prepare_linear_vk(weights, operators, ffn.down_weight, invalid_tensor_handle,
                                         vulkan_device_index, vulkan_runtime, optimization_flags,
                                         1, true, allow_float32_fallback);
            }
        }
        // Native Qn_K ungated (UpDown) FFNs run the same gate/up -> activation ->
        // down macro Expert chain as routed Experts. The block decoder is dtype
        // agnostic, so every Qn_K format (Q2_K..Q8_K, the 32-value legacy
        // formats, IQ4_XS and NVFP4) keeps the FFN on the device.
        if (is_qnk_dtype(up.dtype) && down.dtype == up.dtype
            && has_flag(optimization_flags, OptimizationVulkanQnK)
            && support_vulkan_expert(ffn, up, down, optimization_flags, nullptr))
        {
            // Dense and shared FFN chains are per-layer operators, so their
            // gate/up/down projections can share the dense prefill decode path.
            auto chain = QnkExpert_vulkan::create(up, nullptr, down, nullptr,
                                                  ffn.activation_limit, vulkan_device_index,
                                                  ffn.activation, vulkan_runtime,
                                                  optimization_flags, true);
            if (chain)
            {
                ffn.vulkan_operator = operators.allocate();
                operators.at_mutable(ffn.vulkan_operator).qnk_expert = std::move(chain);
                return {};
            }
            if (!allow_float32_fallback)
                return Error{ErrorCode::InternalError, "failed to create the native Vulkan Qn_K UpDown FFN operator"};
        }
        if (!allow_float32_fallback)
            return Error{ErrorCode::InternalError, "failed to create the Vulkan INT8 UpDown FFN operator (BF16-expanded weights require a 32-wide subgroup device and a single binding within maxStorageBufferRange)"};
        for (TensorHandle handle : {ffn.up_weight, ffn.down_weight})
        {
            auto prepared = prepare_linear_vk(weights, operators, handle, invalid_tensor_handle,
                                              vulkan_device_index, vulkan_runtime, optimization_flags,
                                              1, true, allow_float32_fallback);
            if (!prepared)
                return prepared.error();
        }
        return {};
    }

    const TensorData& gate = weights.at(ffn.gate_weight);
    if (support_vulkan_expert(ffn, gate, down, optimization_flags, &up))
    {
        auto chain = QnkExpert_vulkan::create_separate(gate, nullptr, up, nullptr, down, nullptr,
                                                       ffn.activation_limit, vulkan_device_index,
                                                       ffn.activation, vulkan_runtime, optimization_flags, true);
        if (!chain)
            return Error{ErrorCode::InternalError, "failed to create the selected Vulkan FFN chain"};
        ffn.vulkan_operator = operators.allocate();
        operators.at_mutable(ffn.vulkan_operator).qnk_expert = std::move(chain);
        return {};
    }
    if (gate.dtype == DType::Float8E4M3 && up.dtype == DType::Float8E4M3 && down.dtype == DType::Float8E4M3
        && (ffn.activation == ExpertActivation::Silu || ffn.activation == ExpertActivation::DeepSeekSwiGlu)
        && up.shape.size() == 2 && up.shape[0] % 128 == 0)
    {
        for (TensorHandle handle : {ffn.gate_weight, ffn.up_weight, ffn.down_weight})
        {
            auto prepared = prepare_linear_vk(weights, operators, handle, invalid_tensor_handle,
                                              vulkan_device_index, vulkan_runtime, optimization_flags);
            if (!prepared)
                return prepared.error();
        }
        const CompiledOperatorHandle handle = operators.allocate();
        operators.at_mutable(handle).float8 = operators.at_weight(ffn.gate_weight).float8;
        ffn.vulkan_operator = handle;
        return {};
    }
    if (gate.dtype == DType::BFloat16 && up.dtype == DType::BFloat16
        && down.dtype == DType::BFloat16
        && (ffn.activation == ExpertActivation::Silu
            || ffn.activation == ExpertActivation::DeepSeekSwiGlu
            || ffn.activation == ExpertActivation::GeluTanh)
        && up.shape.size() == 2
        && up.shape[0] % 4 == 0)
    {
        auto fused = Bfloat16Linear_vulkan::create_fused({&gate, &up}, {nullptr, nullptr},
                                                         vulkan_device_index, vulkan_runtime, optimization_flags);
        if (fused)
        {
            ffn.vulkan_operator = operators.allocate();
            operators.at_mutable(ffn.vulkan_operator).bfloat16 = std::move(fused);
            return prepare_linear_vk(weights, operators, ffn.down_weight, invalid_tensor_handle,
                                     vulkan_device_index, vulkan_runtime, optimization_flags, 1, true, allow_float32_fallback);
        }
    }
    if (ffn_int8_chain_supported(ffn, &gate, &up, &down))
    {
        auto fused = Bfloat16Linear_vulkan::create_fused_int8({&gate, &up}, {nullptr, nullptr},
                                                              vulkan_device_index, vulkan_runtime, optimization_flags);
        if (fused)
        {
            ffn.vulkan_operator = operators.allocate();
            operators.at_mutable(ffn.vulkan_operator).bfloat16 = std::move(fused);
            return prepare_linear_vk(weights, operators, ffn.down_weight, invalid_tensor_handle,
                                     vulkan_device_index, vulkan_runtime, optimization_flags, 1, true, allow_float32_fallback);
        }
        if (!allow_float32_fallback)
            return Error{ErrorCode::InternalError, "failed to create the fused Vulkan INT8 FFN operator (BF16-expanded gate/up weights require a 32-wide subgroup device and a single binding within maxStorageBufferRange)"};
    }
    if (!allow_float32_fallback)
        return Error{ErrorCode::InternalError, "failed to create fused Vulkan BF16 FFN operator"};
    for (TensorHandle handle : {ffn.gate_weight, ffn.up_weight, ffn.down_weight})
    {
        auto prepared = prepare_linear_vk(weights, operators, handle, invalid_tensor_handle,
                                          vulkan_device_index, vulkan_runtime, optimization_flags, 1, true, allow_float32_fallback);
        if (!prepared)
            return prepared.error();
    }
    return {};
}

static Result<void> prepare_shared_ops(WeightStore& weights,
                                       CompiledOperatorTable& operators,
                                       MoeBlockPlan& moe,
                                       uint32_t vulkan_device_index,
                                       const VulkanRuntimePtr& vulkan_runtime,
                                       uint64_t optimization_flags)
{
    ExpertPlan& shared = moe.shared_expert;
    const TensorData& up = weights.at(shared.up_weight);
    const TensorData& down = weights.at(shared.down_weight);
    const bool has_router_gate = moe.shared_expert_gate_weight != invalid_tensor_handle;
    if (shared.layout == ExpertLayout::UpDown)
    {
        const bool bf16_updown = updown_bf16_ffn(shared, up, down);
        const bool int8_updown = ffn_int8_chain_supported(shared, nullptr, &up, &down);
        // Native Qn_K ungated shared Experts use the same macro Expert chain as
        // routed Experts, including the optional router gate, so a quantized
        // ungated FFN and its gate stay on the device.
        if (!bf16_updown && !int8_updown
            && is_qnk_dtype(up.dtype) && down.dtype == up.dtype
            && has_flag(optimization_flags, OptimizationVulkanQnK)
            && support_vulkan_expert(shared, up, down, optimization_flags, nullptr))
        {
            auto chain = QnkExpert_vulkan::create(up, nullptr, down, nullptr,
                                                  shared.activation_limit, vulkan_device_index,
                                                  shared.activation, vulkan_runtime,
                                                  optimization_flags, true);
            if (chain)
            {
                if (has_router_gate
                    && !chain->prepare_router_gate(weights.at(moe.shared_expert_gate_weight)))
                {
                    return Error{ErrorCode::InternalError, "failed to prepare the selected Vulkan Shared Expert router gate"};
                }
                const CompiledOperatorHandle handle = operators.allocate();
                operators.at_mutable(handle).qnk_expert = std::move(chain);
                shared.vulkan_operator = handle;
                return {};
            }
        }
        const DType updown_dtype = bf16_updown ? DType::BFloat16 : DType::Int8;
        if ((!bf16_updown && !int8_updown)
            || (has_router_gate && weights.at(moe.shared_expert_gate_weight).dtype != updown_dtype))
            return {};

        std::shared_ptr<Bfloat16Linear_vulkan> up_operator;
        if (has_router_gate)
        {
            std::vector<const TensorData*> matrices = {&up, &weights.at(moe.shared_expert_gate_weight)};
            std::vector<const TensorData*> biases = {nullptr, nullptr};
            up_operator = int8_updown
                              ? Bfloat16Linear_vulkan::create_fused_int8(matrices, biases,
                                                                         vulkan_device_index, vulkan_runtime,
                                                                         optimization_flags)
                              : Bfloat16Linear_vulkan::create_fused(matrices, biases,
                                                                    vulkan_device_index, vulkan_runtime,
                                                                    optimization_flags);
        }
        else
        {
            up_operator = int8_updown
                              ? Bfloat16Linear_vulkan::create_int8(up, nullptr, vulkan_device_index,
                                                                   vulkan_runtime, optimization_flags)
                              : Bfloat16Linear_vulkan::create(up, nullptr, vulkan_device_index,
                                                              vulkan_runtime, optimization_flags);
        }
        if (!up_operator)
            return {};
        const CompiledOperatorHandle handle = operators.allocate();
        operators.at_mutable(handle).bfloat16 = std::move(up_operator);
        moe.fused_shared_input_bfloat16_operator = handle;
        return prepare_linear_vk(weights,
                                 operators,
                                 shared.down_weight,
                                 invalid_tensor_handle,
                                 vulkan_device_index,
                                 vulkan_runtime,
                                 optimization_flags);
    }

    const TensorData& gate = weights.at(shared.gate_weight);
    const auto quantized = [](DType dtype) { return dtype == DType::Int4 || dtype == DType::MxFp4 || is_qnk_dtype(dtype); };
    const bool unsupported_bfloat16_chain = gate.dtype == DType::BFloat16
                                            && up.dtype == DType::BFloat16
                                            && (down.dtype != DType::BFloat16
                                                || (shared.activation != ExpertActivation::Silu
                                                    && shared.activation != ExpertActivation::DeepSeekSwiGlu)
                                                || up.shape.size() != 2
                                                || up.shape[0] % 4 != 0);
    if (quantized(gate.dtype) || quantized(up.dtype) || quantized(down.dtype)
        || unsupported_bfloat16_chain)
    {
        auto prepared = prepare_ffn_operators(weights, operators, shared, vulkan_device_index,
                                              vulkan_runtime, optimization_flags);
        if (!prepared || !has_router_gate)
            return prepared;
        const auto& chain = operators.at(shared.vulkan_operator).qnk_expert;
        if (chain)
        {
            if (!chain->prepare_router_gate(weights.at(moe.shared_expert_gate_weight)))
                return Error{ErrorCode::InternalError, "failed to prepare the selected Vulkan Shared Expert router gate"};
            return {};
        }
        return prepare_linear_vk(weights, operators, moe.shared_expert_gate_weight, invalid_tensor_handle,
                                 vulkan_device_index, vulkan_runtime, optimization_flags);
    }
    if (shared.activation == ExpertActivation::DeepSeekSwiGlu
        && gate.dtype == DType::Float8E4M3 && up.dtype == DType::Float8E4M3
        && weights.at(shared.down_weight).dtype == DType::Float8E4M3)
    {
        if (has_router_gate && weights.at(moe.shared_expert_gate_weight).dtype != DType::Float8E4M3)
            return {};
        const TensorHandle handles[] = {shared.gate_weight, shared.up_weight, shared.down_weight};
        std::shared_ptr<Float8Linear_vulkan> prepared[3];
        // Shared GPU execution is optional. Keep all creation private until the
        // whole chain is available, including on otherwise valid CPU shapes
        // unsupported by the GPU kernel or when GPU allocation fails.
        for (size_t index = 0; index < 3; ++index)
        {
            prepared[index] = Float8Linear_vulkan::create(weights.at(handles[index]), nullptr, 1,
                                                          vulkan_device_index, vulkan_runtime, optimization_flags);
            if (!prepared[index])
                return {};
        }
        for (size_t index = 0; index < 3; ++index)
            operators.at_weight_mutable(handles[index]).float8 = std::move(prepared[index]);
        if (has_router_gate)
            return prepare_linear_vk(weights, operators, moe.shared_expert_gate_weight, invalid_tensor_handle,
                                     vulkan_device_index, vulkan_runtime, optimization_flags);
        return {};
    }
    // Mixed dense shared Expert families stage one operator per projection; pure
    // families keep their fused whole-chain paths above.
    const auto dense_family = [](DType dtype) {
        return dtype == DType::Float8E4M3 || dtype == DType::BFloat16 || dtype == DType::Float32
               || dtype == DType::Int8 || dtype == DType::Int4 || is_qnk_dtype(dtype);
    };
    const bool has_float8_projection = gate.dtype == DType::Float8E4M3 || up.dtype == DType::Float8E4M3
                                       || down.dtype == DType::Float8E4M3;
    const bool all_float8_projection = gate.dtype == DType::Float8E4M3 && up.dtype == DType::Float8E4M3
                                       && down.dtype == DType::Float8E4M3;
    if (has_float8_projection && !all_float8_projection
        && dense_family(gate.dtype) && dense_family(up.dtype) && dense_family(down.dtype)
        && (!has_router_gate || dense_family(weights.at(moe.shared_expert_gate_weight).dtype)))
    {
        auto prepared = prepare_ffn_operators(weights, operators, shared, vulkan_device_index,
                                              vulkan_runtime, optimization_flags);
        if (!prepared)
            return prepared.error();
        return has_router_gate
                   ? prepare_linear_vk(weights, operators, moe.shared_expert_gate_weight, invalid_tensor_handle,
                                       vulkan_device_index, vulkan_runtime, optimization_flags)
                   : prepared;
    }
    if (gate.dtype != DType::BFloat16
        || up.dtype != DType::BFloat16
        || (has_router_gate
            && weights.at(moe.shared_expert_gate_weight).dtype != DType::BFloat16))
    {
        if (ffn_int8_chain_supported(shared, &gate, &up, &down)
            && (!has_router_gate || weights.at(moe.shared_expert_gate_weight).dtype == DType::Int8))
        {
            std::vector<const TensorData*> matrices = {
                &gate,
                &up,
            };
            std::vector<const TensorData*> biases = {
                nullptr,
                nullptr,
            };
            if (has_router_gate)
            {
                matrices.push_back(&weights.at(moe.shared_expert_gate_weight));
                biases.push_back(nullptr);
            }
            std::shared_ptr<Bfloat16Linear_vulkan> fused_operator = Bfloat16Linear_vulkan::create_fused_int8(matrices,
                                                                                                             biases,
                                                                                                             vulkan_device_index,
                                                                                                             vulkan_runtime,
                                                                                                             optimization_flags);
            if (!fused_operator)
                return {};
            const CompiledOperatorHandle fused_handle = operators.allocate();
            operators.at_mutable(fused_handle).bfloat16 = std::move(fused_operator);
            moe.fused_shared_input_bfloat16_operator = fused_handle;
            return prepare_linear_vk(weights,
                                     operators,
                                     shared.down_weight,
                                     invalid_tensor_handle,
                                     vulkan_device_index,
                                     vulkan_runtime,
                                     optimization_flags);
        }
        return {};
    }

    std::vector<const TensorData*> matrices = {
        &gate,
        &up,
    };
    std::vector<const TensorData*> biases = {
        nullptr,
        nullptr,
    };
    if (has_router_gate)
    {
        matrices.push_back(&weights.at(moe.shared_expert_gate_weight));
        biases.push_back(nullptr);
    }
    std::shared_ptr<Bfloat16Linear_vulkan> fused_operator = Bfloat16Linear_vulkan::create_fused(matrices,
                                                                                                biases,
                                                                                                vulkan_device_index,
                                                                                                vulkan_runtime,
                                                                                                optimization_flags);
    if (!fused_operator)
        return {};

    const CompiledOperatorHandle fused_handle = operators.allocate();
    operators.at_mutable(fused_handle).bfloat16 = std::move(fused_operator);
    moe.fused_shared_input_bfloat16_operator = fused_handle;
    return prepare_linear_vk(weights,
                             operators,
                             shared.down_weight,
                             invalid_tensor_handle,
                             vulkan_device_index,
                             vulkan_runtime,
                             optimization_flags);
}

static Result<void> prepare_vulkan_qkv_operator(CompiledModel& compiled,
                                                CompiledLayerPlan& layer_plan,
                                                bool use_bfloat16_fusion,
                                                const char* failure_message,
                                                bool allow_float32_fallback = true)
{
    AttentionBlockPlan& plan = layer_plan.attention;
    const TensorData* query_bias_data = plan.query_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.query_bias);
    const TensorData* key_bias_data = plan.key_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.key_bias);
    const TensorData* value_bias_data = plan.value_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.value_bias);
    const std::vector<const TensorData*> qkv_matrices = {
        &compiled.weights.at(plan.query_weight),
        &compiled.weights.at(plan.key_weight),
        &compiled.weights.at(plan.value_weight),
    };
    const std::vector<const TensorData*> qkv_biases = {
        query_bias_data,
        key_bias_data,
        value_bias_data,
    };
    const std::vector<const TensorData*> no_biases(4, nullptr);
    const auto qkv_gate_matrices = [&](const TensorData* gate) {
        return std::vector<const TensorData*>{qkv_matrices[0], qkv_matrices[1], qkv_matrices[2], gate};
    };
    const auto publish_qkv_fused = [&](std::shared_ptr<Bfloat16Linear_vulkan> fused, bool gate) {
        if (!fused)
            return false;
        const CompiledOperatorHandle handle = compiled.operators.allocate();
        compiled.operators.at_mutable(handle).bfloat16 = std::move(fused);
        (gate ? plan.fused_qkv_gate_bfloat16_operator : plan.fused_qkv_operator) = handle;
        return true;
    };
    if (std::any_of(qkv_matrices.begin(), qkv_matrices.end(), [](const TensorData* matrix) {
            return matrix->dtype == DType::Int4 || matrix->dtype == DType::MxFp4 || matrix->dtype == DType::Float8E4M3 || is_qnk_dtype(matrix->dtype);
        }))
    {
        const TensorHandle handles[] = {plan.query_weight, plan.key_weight, plan.value_weight};
        const TensorHandle biases[] = {plan.query_bias, plan.key_bias, plan.value_bias};
        for (size_t index = 0; index < 3; ++index)
        {
            auto prepared = prepare_linear_vk(compiled.weights, compiled.operators,
                                              handles[index], biases[index],
                                              layer_plan.vulkan_device_index, compiled.vulkan_runtime,
                                              compiled.opt.optimization_flags);
            if (!prepared)
                return prepared.error();
        }
        return {};
    }
    if (use_bfloat16_fusion
        && qkv_matrices.front()->dtype == DType::BFloat16
        && plan.output_gate_weight != invalid_tensor_handle
        && !query_bias_data
        && !key_bias_data
        && !value_bias_data)
    {
        const TensorData* output_gate = &compiled.weights.at(plan.output_gate_weight);
        auto fused_operator = Bfloat16Linear_vulkan::create_fused(qkv_gate_matrices(output_gate), no_biases,
                                                                  layer_plan.vulkan_device_index,
                                                                  compiled.vulkan_runtime,
                                                                  compiled.opt.optimization_flags);
        if (publish_qkv_fused(std::move(fused_operator), true))
            return {};
        if (!allow_float32_fallback)
            return Error{ErrorCode::InternalError, failure_message};
    }
    if (use_bfloat16_fusion
        && qkv_matrices.front()->dtype == DType::BFloat16)
    {
        auto fused_operator = Bfloat16Linear_vulkan::create_fused(qkv_matrices,
                                                                  qkv_biases,
                                                                  layer_plan.vulkan_device_index,
                                                                  compiled.vulkan_runtime,
                                                                  compiled.opt.optimization_flags);
        if (publish_qkv_fused(std::move(fused_operator), false))
            return {};
    }
    // INT8 Q/K/V share one BF16-expanded fused projection so the native
    // attention recorder sees the same wide layout as the BF16 path.
    const bool int8_qkv = std::all_of(qkv_matrices.begin(), qkv_matrices.end(), [](const TensorData* matrix) {
        uint32_t input_columns = 0;
        uint32_t output_columns = 0;
        return matrix->dtype == DType::Int8
               && Bfloat16Linear_vulkan::int8_compatible(*matrix, input_columns, output_columns);
    });
    if (int8_qkv && plan.output_gate_weight != invalid_tensor_handle
        && !query_bias_data && !key_bias_data && !value_bias_data)
    {
        const TensorData* output_gate = &compiled.weights.at(plan.output_gate_weight);
        uint32_t gate_input_columns = 0;
        uint32_t gate_output_columns = 0;
        if (Bfloat16Linear_vulkan::int8_compatible(*output_gate, gate_input_columns, gate_output_columns))
        {
            auto fused_operator = Bfloat16Linear_vulkan::create_fused_int8(qkv_gate_matrices(output_gate), no_biases,
                                                                           layer_plan.vulkan_device_index,
                                                                           compiled.vulkan_runtime,
                                                                           compiled.opt.optimization_flags);
            if (publish_qkv_fused(std::move(fused_operator), true))
                return {};
            if (!allow_float32_fallback)
                return Error{ErrorCode::InternalError, failure_message};
        }
    }
    if (int8_qkv)
    {
        auto fused_operator = Bfloat16Linear_vulkan::create_fused_int8(qkv_matrices,
                                                                       qkv_biases,
                                                                       layer_plan.vulkan_device_index,
                                                                       compiled.vulkan_runtime,
                                                                       compiled.opt.optimization_flags);
        if (publish_qkv_fused(std::move(fused_operator), false))
            return {};
        if (!allow_float32_fallback)
            return Error{ErrorCode::InternalError, failure_message};
    }
    if (!allow_float32_fallback)
        return Error{ErrorCode::InternalError, failure_message};
    auto fused_operator = Linear::create_fused(qkv_matrices,
                                               qkv_biases,
                                               layer_plan.vulkan_device_index,
                                               compiled.vulkan_runtime,
                                               compiled.opt.optimization_flags);
    if (fused_operator)
    {
        const CompiledOperatorHandle fused_handle = compiled.operators.allocate();
        compiled.operators.at_mutable(fused_handle).command_graph_linear = std::move(fused_operator);
        plan.fused_qkv_operator = fused_handle;
        return {};
    }
    return Error{ErrorCode::InternalError, failure_message};
}

static Result<void> prepare_latent_ops(CompiledModel& compiled,
                                       CompiledLayerPlan& layer_plan,
                                       const char* diagnostic_prefix = "",
                                       bool attention_core_enabled = true)
{
    AttentionBlockPlan& plan = layer_plan.attention;
    Result<void> prepared;
    const TensorHandle latent_linear_handles[] = {
        plan.query_a_weight,
        plan.query_b_weight,
        plan.query_b_absorbed_weight,
        plan.key_value_weight,
        plan.output_gate_weight,
        plan.output_b_weight,
        plan.indexer_query_weight,
        plan.indexer_weights_weight,
    };
    for (TensorHandle handle : latent_linear_handles)
    {
        if (handle == invalid_tensor_handle)
            continue;
        prepared = prepare_linear_vk(compiled.weights, compiled.operators, handle,
                                     invalid_tensor_handle,
                                     layer_plan.vulkan_device_index,
                                     compiled.vulkan_runtime,
                                     compiled.opt.optimization_flags);
        if (!prepared)
            return prepared.error();
    }
    // The flag controls fusion, not device placement. Unfused execution of a
    // selected Vulkan Attention still needs every compressor projection.
    if (plan.compression_ratio == 4 || plan.compression_ratio == 128)
    {
        const TensorHandle compressor_linear_handles[] = {
            plan.compressor_key_value_weight,
            plan.compressor_gate_weight,
            plan.indexer_compressor_key_value_weight,
            plan.indexer_compressor_gate_weight,
        };
        for (TensorHandle handle : compressor_linear_handles)
        {
            if (handle == invalid_tensor_handle)
                continue;
            prepared = prepare_linear_vk(compiled.weights, compiled.operators, handle,
                                         invalid_tensor_handle,
                                         layer_plan.vulkan_device_index,
                                         compiled.vulkan_runtime,
                                         compiled.opt.optimization_flags);
            if (!prepared)
                return prepared.error();
        }
    }
    prepared = prepare_linear_vk(compiled.weights, compiled.operators, plan.output_a_weight,
                                 invalid_tensor_handle,
                                 layer_plan.vulkan_device_index,
                                 compiled.vulkan_runtime,
                                 compiled.opt.optimization_flags,
                                 plan.output_group_count);
    if (!prepared)
        return prepared.error();
    const CompiledOperator& query_a = compiled.operators.at_weight(plan.query_a_weight);
    const CompiledOperator& query_b = compiled.operators.at_weight(plan.query_b_weight);
    if (query_a.float8 && query_b.float8)
    {
        if (!query_a.float8->prepare_rms_norm(compiled.weights.at(plan.query_norm_weight),
                                              plan.norm_epsilon))
            return Error{ErrorCode::InternalError, "failed to prepare " + std::string(diagnostic_prefix) + "Vulkan FP8 query RMSNorm chain"};
        if (!query_a.float8->prepare_input_rms_norm(compiled.weights.at(plan.pre_attention_norm_weight),
                                                    plan.norm_epsilon))
            return Error{ErrorCode::InternalError, "failed to prepare " + std::string(diagnostic_prefix) + "Vulkan FP8 latent input RMSNorm chain"};
    }
    if (query_a.bfloat16 && query_b.bfloat16)
    {
        if (!query_a.bfloat16->prepare_output_rms_norm(compiled.weights.at(plan.query_norm_weight),
                                                       plan.norm_epsilon))
            return Error{ErrorCode::InternalError, "failed to prepare " + std::string(diagnostic_prefix) + "Vulkan BF16 query RMSNorm chain"};
        if (!query_a.bfloat16->prepare_input_rms_norm(compiled.weights.at(plan.pre_attention_norm_weight),
                                                      plan.norm_epsilon))
            return Error{ErrorCode::InternalError, "failed to prepare " + std::string(diagnostic_prefix) + "Vulkan BF16 latent input RMSNorm chain"};
    }
    const CompiledOperator& output_a = compiled.operators.at_weight(plan.output_a_weight);
    const CompiledOperator& output_b = compiled.operators.at_weight(plan.output_b_weight);
    if (attention_core_enabled
        && has_flag(compiled.opt.optimization_flags, OptimizationVulkanAttention))
    {
        compiled.operators.at_weight_mutable(plan.query_a_weight).latent_attention = LatentAttention_vulkan::create(plan, plan.sinks == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.sinks),
                                                                                                                    output_a, output_b);
        const auto& latent = compiled.operators.at_weight(plan.query_a_weight).latent_attention;
        if (!latent)
            return Error{ErrorCode::InternalError, "failed to prepare " + std::string(diagnostic_prefix) + "Vulkan latent Attention core"};
        const CompiledOperator& key_value = compiled.operators.at_weight(plan.key_value_weight);
        const bool recording_types = (query_a.float8 && query_b.float8 && key_value.float8)
                                     || (query_a.bfloat16 && query_b.bfloat16 && key_value.bfloat16)
                                     || (query_a.qnk && query_b.qnk && key_value.qnk);
        const bool recording_shape = plan.compression_ratio == 0 || plan.compression_ratio == 128
                                     || (plan.compression_ratio == 4 && plan.index_head_dimension != 0
                                         && plan.index_head_dimension <= 512
                                         && (plan.index_head_dimension & (plan.index_head_dimension - 1)) == 0
                                         && plan.rope_head_dimension <= plan.index_head_dimension && plan.index_head_count != 0);
        // Disabling a fusion keeps the complete segmented GPU implementation.
        // Once a supported recorder is selected, allocation/preparation failure
        // must be reported instead of changing the execution path at runtime.
        const bool prepare_recording = !has_flag(plan.flags, AttentionBlockLatentValue)
                                       && recording_types && recording_shape
                                       && has_flag(compiled.opt.optimization_flags, OptimizationVulkanLatentInputRmsNorm)
                                       && (plan.compression_ratio == 0
                                           || has_flag(compiled.opt.optimization_flags, OptimizationVulkanLatentCompressor));
        if (has_flag(plan.flags, AttentionBlockLatentValue))
        {
            if (!latent->prepare_value(compiled.weights, compiled.operators))
                return Error{ErrorCode::InternalError, "failed to prepare " + std::string(diagnostic_prefix) + "Vulkan expanded-value latent Attention"};
        }
        else if (prepare_recording && !latent->prepare(compiled.weights, compiled.operators, compiled.opt.optimization_flags))
            return Error{ErrorCode::InternalError, "failed to prepare " + std::string(diagnostic_prefix) + "Vulkan latent Attention recorder"};
    }
    return {};
}

static void prepare_latent_layer_ops(CompiledModel& compiled, CompiledLayerPlan& layer)
{
    if (compiled.descriptor.hyper_connection_kind != HyperConnectionKind::Sinkhorn
        || layer.attention.kind != AttentionKind::MultiHeadLatent
        || has_flag(compiled.opt.flags, OptionRouterPrediction))
        return;
    auto& op = compiled.operators.at_weight_mutable(layer.attention.query_a_weight);
    if (!op.latent_attention || !op.latent_attention->can_record())
        return;
    const auto create_hyper = [&](TensorHandle function, TensorHandle scale, TensorHandle base) {
        return HyperConnection_vulkan::create(compiled.weights.at(function), compiled.weights.at(scale), compiled.weights.at(base),
                                              compiled.descriptor.hyper_connection_multiplier,
                                              compiled.descriptor.hyper_connection_iterations,
                                              compiled.descriptor.norm_epsilon, compiled.descriptor.hyper_connection_epsilon,
                                              layer.vulkan_device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
    };
    auto attention_hyper = create_hyper(layer.hyper_connection.attention_function, layer.hyper_connection.attention_scale,
                                        layer.hyper_connection.attention_base);
    auto ffn_hyper = create_hyper(layer.hyper_connection.ffn_function, layer.hyper_connection.ffn_scale,
                                  layer.hyper_connection.ffn_base);
    if (!attention_hyper || !ffn_hyper)
        return;
    auto norm = RmsNorm_vulkan::create(compiled.weights.at(layer.moe.pre_ffn_norm_weight), compiled.descriptor.norm_epsilon,
                                       compiled.descriptor.norm_weight_offset, ffn_hyper->context(), ffn_hyper->option());
    const TensorData* bias = layer.moe.router_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(layer.moe.router_bias);
    const TensorData* selection_bias = layer.moe.router_selection_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(layer.moe.router_selection_bias);
    auto router = Router_vulkan::create(compiled.weights.at(layer.moe.router_weight), bias, selection_bias,
                                        layer.vulkan_device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
    op.latent_layer = LatentLayer_vulkan::create(op.latent_attention, std::move(attention_hyper), std::move(ffn_hyper),
                                                 std::move(norm), std::move(router));
}

static void prepare_gdn_ops(CompiledModel& compiled,
                            CompiledLayerPlan& layer_plan)
{
    AttentionBlockPlan& plan = layer_plan.attention;
    const std::vector<const TensorData*> delta_input_matrices = {
        &compiled.weights.at(plan.delta_qkv_weight),
        &compiled.weights.at(plan.delta_z_weight),
        &compiled.weights.at(plan.delta_beta_weight),
        &compiled.weights.at(plan.delta_alpha_weight),
    };
    const std::vector<const TensorData*> delta_input_biases = {
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    };
    const TensorData& output_matrix = compiled.weights.at(plan.output_weight);
    const auto native_projection = [](const TensorData& weight) { return weight.dtype == DType::Float32 || weight.dtype == DType::Int4 || weight.dtype == DType::MxFp4 || is_qnk_dtype(weight.dtype); };
    // Blockwise FP8 and native dense DeltaNet projections may be mixed within
    // one layer: every projection independently selects the FP8 macro operator
    // or the Qn_K operator. Only dtypes without a dense device operator (for
    // example blockwise MXFP4, whose file layout needs the packed Expert path)
    // keep the layer on the CPU.
    const auto float8_projection = [](const TensorData& weight) { return weight.dtype == DType::Float8E4M3; };
    const auto dense_projection = [](const TensorData& weight) {
        return weight.dtype == DType::Float32 || weight.dtype == DType::BFloat16
               || weight.dtype == DType::Int4 || is_qnk_dtype(weight.dtype);
    };
    const bool float8_inputs = std::any_of(delta_input_matrices.begin(), delta_input_matrices.end(),
                                           [&](const TensorData* weight) { return float8_projection(*weight); });
    if (float8_projection(output_matrix) || float8_inputs)
    {
        for (const TensorData* weight : delta_input_matrices)
        {
            if (!float8_projection(*weight) && !dense_projection(*weight))
                return;
        }
        if (!float8_projection(output_matrix) && !dense_projection(output_matrix))
            return;
        if (!has_flag(compiled.opt.optimization_flags, OptimizationVulkanQnK))
        {
            const bool qnk_inputs = std::any_of(delta_input_matrices.begin(), delta_input_matrices.end(),
                                                [](const TensorData* weight) { return is_qnk_dtype(weight->dtype); });
            if (qnk_inputs || is_qnk_dtype(output_matrix.dtype))
                return;
        }
        GatedDeltaProjectionSet_vulkan projections;
        projections.inputs.resize(delta_input_matrices.size());
        const TensorHandle input_handles[] = {plan.delta_qkv_weight, plan.delta_z_weight, plan.delta_beta_weight, plan.delta_alpha_weight};
        for (size_t index = 0; index < delta_input_matrices.size(); ++index)
        {
            projections.inputs[index] = DenseProjection::create(*delta_input_matrices[index], nullptr,
                                                                layer_plan.vulkan_device_index,
                                                                compiled.vulkan_runtime,
                                                                compiled.opt.optimization_flags);
            if (!projections.inputs[index].valid())
                return;
            CompiledOperator& executable = compiled.operators.at_weight_mutable(input_handles[index]);
            executable.float8 = projections.inputs[index].float8;
            executable.qnk = projections.inputs[index].qnk;
        }
        projections.output = DenseProjection::create(output_matrix, nullptr,
                                                     layer_plan.vulkan_device_index,
                                                     compiled.vulkan_runtime,
                                                     compiled.opt.optimization_flags);
        if (!projections.output.valid())
            return;
        compiled.operators.at_weight_mutable(plan.output_weight).float8 = projections.output.float8;
        compiled.operators.at_weight_mutable(plan.output_weight).qnk = projections.output.qnk;
        auto gated = GatedDeltaNet_vulkan::create_projections(projections,
                                                              compiled.weights.at(plan.delta_convolution_weight),
                                                              compiled.weights.at(plan.delta_time_bias),
                                                              compiled.weights.at(plan.delta_decay_log),
                                                              compiled.weights.at(plan.delta_norm_weight),
                                                              plan.head_count, plan.kv_head_count, plan.head_dimension,
                                                              plan.value_head_dimension, plan.convolution_kernel_size,
                                                              plan.norm_epsilon, has_flag(plan.flags, AttentionBlockSigmoidGate),
                                                              plan.delta_gate_channels, plan.delta_lower_bound,
                                                              layer_plan.vulkan_device_index, compiled.vulkan_runtime,
                                                              compiled.opt.optimization_flags);
        if (!gated)
            return;
        const CompiledOperatorHandle handle = compiled.operators.allocate();
        compiled.operators.at_mutable(handle).gated_delta = std::move(gated);
        plan.gated_delta_vulkan_operator = handle;
        return;
    }
    if (native_projection(output_matrix)
        || std::any_of(delta_input_matrices.begin(), delta_input_matrices.end(), [&](const TensorData* weight) { return native_projection(*weight); }))
    {
        if (!has_flag(compiled.opt.optimization_flags, OptimizationVulkanQnK)
            && (is_qnk_dtype(output_matrix.dtype)
                || std::any_of(delta_input_matrices.begin(), delta_input_matrices.end(), [](const TensorData* weight) { return is_qnk_dtype(weight->dtype); })))
        {
            return;
        }
        GatedDeltaProjectionSet_vulkan projections;
        const uint32_t device = layer_plan.vulkan_device_index;
        const VulkanRuntimePtr& runtime = compiled.vulkan_runtime;
        const uint64_t flags = compiled.opt.optimization_flags;
        const Span<const TensorData* const> inputs(delta_input_matrices);
        const Span<const TensorData* const> biases(delta_input_biases);

        // Fuse before uploading individual weights. A mixed QKV/Z layout may
        // still allow beta and alpha to share the final slice.
        auto fused = QnkLinear_vulkan::create_fused(inputs, biases, device, runtime, flags);
        size_t count = 0;
        if (!fused)
        {
            fused = QnkLinear_vulkan::create_fused(inputs.subspan(2), biases.subspan(2), device, runtime, flags);
            count = fused ? 2 : inputs.size();
        }
        projections.inputs.resize(count + (fused ? 1 : 0));
        for (size_t i = 0; i < count; ++i)
        {
            projections.inputs[i].qnk = QnkLinear_vulkan::create(*inputs[i], nullptr, device, runtime, flags);
            if (!projections.inputs[i].qnk)
                return;
        }
        if (fused)
            projections.inputs.back().qnk = fused;
        projections.output.qnk = QnkLinear_vulkan::create(output_matrix, nullptr, device, runtime, flags);
        if (!projections.output.qnk)
            return;
        auto gated = GatedDeltaNet_vulkan::create_projections(projections,
                                                              compiled.weights.at(plan.delta_convolution_weight),
                                                              compiled.weights.at(plan.delta_time_bias),
                                                              compiled.weights.at(plan.delta_decay_log),
                                                              compiled.weights.at(plan.delta_norm_weight),
                                                              plan.head_count, plan.kv_head_count, plan.head_dimension,
                                                              plan.value_head_dimension, plan.convolution_kernel_size,
                                                              plan.norm_epsilon, has_flag(plan.flags, AttentionBlockSigmoidGate),
                                                              plan.delta_gate_channels, plan.delta_lower_bound,
                                                              layer_plan.vulkan_device_index, compiled.vulkan_runtime,
                                                              compiled.opt.optimization_flags);
        if (!gated)
            return;
        const CompiledOperatorHandle handle = compiled.operators.allocate();
        compiled.operators.at_mutable(handle).gated_delta = std::move(gated);
        plan.gated_delta_vulkan_operator = handle;
        if (count == 0)
        {
            plan.fused_delta_input_operator = compiled.operators.allocate();
            compiled.operators.at_mutable(plan.fused_delta_input_operator).qnk = std::move(fused);
        }
        const TensorHandle handles[] = {plan.delta_qkv_weight, plan.delta_z_weight, plan.delta_beta_weight, plan.delta_alpha_weight};
        for (size_t i = 0; i < count; ++i)
            compiled.operators.at_weight_mutable(handles[i]).qnk = std::move(projections.inputs[i].qnk);
        compiled.operators.at_weight_mutable(plan.output_weight).qnk = std::move(projections.output.qnk);
        return;
    }
    if (delta_input_matrices.front()->dtype != DType::BFloat16
        || output_matrix.dtype != DType::BFloat16)
        return;

    std::shared_ptr<Bfloat16Linear_vulkan> fused_input_operator = Bfloat16Linear_vulkan::create_fused(delta_input_matrices,
                                                                                                      delta_input_biases,
                                                                                                      layer_plan.vulkan_device_index,
                                                                                                      compiled.vulkan_runtime,
                                                                                                      compiled.opt.optimization_flags);
    if (!fused_input_operator)
        return;

    // Fuse pre-attention RMSNorm with the DeltaNet input projection when the
    // optional chain is available; the dedicated operator remains valid when
    // the chain itself cannot be prepared.
    if (plan.pre_attention_norm_weight != invalid_tensor_handle)
    {
        (void)fused_input_operator->prepare_rms_norm(compiled.weights.at(plan.pre_attention_norm_weight),
                                                     plan.norm_epsilon,
                                                     plan.norm_weight_offset);
        // The cooperative-matrix prefill path cannot fold the norm into its tile
        // loads, so it needs the normalization as its own pass. Keep the fused
        // chain above as the fallback.
        (void)fused_input_operator->prepare_input_rms_norm(compiled.weights.at(plan.pre_attention_norm_weight),
                                                           plan.norm_epsilon, plan.norm_weight_offset);
    }

    std::shared_ptr<Bfloat16Linear_vulkan> output_operator = Bfloat16Linear_vulkan::create(output_matrix,
                                                                                           nullptr,
                                                                                           layer_plan.vulkan_device_index,
                                                                                           compiled.vulkan_runtime,
                                                                                           compiled.opt.optimization_flags);
    if (!output_operator)
        return;

    std::shared_ptr<GatedDeltaNet_vulkan> gated_operator = GatedDeltaNet_vulkan::create(fused_input_operator,
                                                                                        compiled.weights.at(plan.delta_convolution_weight),
                                                                                        compiled.weights.at(plan.delta_time_bias),
                                                                                        compiled.weights.at(plan.delta_decay_log),
                                                                                        compiled.weights.at(plan.delta_norm_weight),
                                                                                        output_operator,
                                                                                        plan.head_count,
                                                                                        plan.kv_head_count,
                                                                                        plan.head_dimension,
                                                                                        plan.value_head_dimension,
                                                                                        plan.convolution_kernel_size,
                                                                                        plan.norm_epsilon,
                                                                                        has_flag(plan.flags, AttentionBlockSigmoidGate),
                                                                                        plan.delta_gate_channels,
                                                                                        plan.delta_lower_bound,
                                                                                        layer_plan.vulkan_device_index,
                                                                                        compiled.vulkan_runtime,
                                                                                        compiled.opt.optimization_flags);
    if (!gated_operator)
        return;

    // Publish handles only after every optional Vulkan product is complete.
    // The output weight entry is assigned last because the handle allocations
    // above may relocate the operator table.
    const CompiledOperatorHandle fused_handle = compiled.operators.allocate();
    compiled.operators.at_mutable(fused_handle).bfloat16 = std::move(fused_input_operator);
    plan.fused_delta_input_operator = fused_handle;

    const CompiledOperatorHandle gated_handle = compiled.operators.allocate();
    compiled.operators.at_mutable(gated_handle).gated_delta = std::move(gated_operator);
    plan.gated_delta_vulkan_operator = gated_handle;

    compiled.operators.at_weight_mutable(plan.output_weight).bfloat16 = std::move(output_operator);
}

static void prepare_mamba2_ops(CompiledModel& compiled,
                               CompiledLayerPlan& layer_plan)
{
    AttentionBlockPlan& plan = layer_plan.attention;
    const TensorData& in_matrix = compiled.weights.at(plan.mamba_in_proj_weight);
    const TensorData& out_matrix = compiled.weights.at(plan.output_weight);
    const TensorData& conv_weight = compiled.weights.at(plan.mamba_conv_weight);
    const TensorData& a_log = compiled.weights.at(plan.mamba_a_log);
    const TensorData& d_param = compiled.weights.at(plan.mamba_d);
    const TensorData& dt_bias = compiled.weights.at(plan.mamba_dt_bias);
    const TensorData& norm_weight = compiled.weights.at(plan.mamba_norm_weight);
    const TensorData* conv_bias = plan.mamba_conv_bias == invalid_tensor_handle
                                      ? nullptr
                                      : &compiled.weights.at(plan.mamba_conv_bias);
    const uint32_t device = layer_plan.vulkan_device_index;
    const uint64_t optimization_flags = compiled.opt.optimization_flags;

    // Each projection resolves its own operator family. A mixed-quantized layer
    // (for example Q4_K in and Q6_K out, or BF16 in with a native Qn_K out)
    // therefore keeps both projections on the device instead of silently
    // falling back to the CPU; families without a dense device operator remain
    // a CPU placement decision made by the resource predicate.
    const auto create_projection = [&](const TensorData& matrix) {
        ProjectionOperators result;
        if (matrix.shape.size() != 2)
        {
            return result;
        }
        if (matrix.dtype == DType::BFloat16)
        {
            result.bf16 = Bfloat16Linear_vulkan::create(matrix, nullptr, device, compiled.vulkan_runtime,
                                                        optimization_flags);
        }
        else if (matrix.dtype == DType::Float32)
        {
            result.fp32 = Linear::create(matrix, nullptr, device, compiled.vulkan_runtime, optimization_flags);
        }
        else if (matrix.dtype == DType::Int4 || matrix.dtype == DType::MxFp4 || is_qnk_dtype(matrix.dtype))
        {
            result.qnk = QnkLinear_vulkan::create(matrix, nullptr, device, compiled.vulkan_runtime,
                                                  optimization_flags);
        }
        else if (matrix.dtype == DType::Float8E4M3)
        {
            result.fp8 = Float8Linear_vulkan::create(matrix, nullptr, 1, device, compiled.vulkan_runtime,
                                                     optimization_flags);
        }
        return result;
    };
    const auto has_operator = [](const ProjectionOperators& operators) {
        return static_cast<bool>(operators.bf16 || operators.fp32 || operators.qnk || operators.fp8);
    };
    const ProjectionOperators in = create_projection(in_matrix);
    const ProjectionOperators out = create_projection(out_matrix);
    if (!has_operator(in) || !has_operator(out))
    {
        return;
    }

    // The fused pre-attention RMSNorm chain only exists for the BF16 input
    // projection; every other family keeps the separate norm segment pass.
    if (in.bf16 && plan.pre_attention_norm_weight != invalid_tensor_handle)
    {
        (void)in.bf16->prepare_rms_norm(compiled.weights.at(plan.pre_attention_norm_weight),
                                        plan.norm_epsilon, plan.norm_weight_offset);
        (void)in.bf16->prepare_input_rms_norm(compiled.weights.at(plan.pre_attention_norm_weight),
                                              plan.norm_epsilon, plan.norm_weight_offset);
    }
    auto mamba = Mamba2_vulkan::create(in.bf16, out.bf16, in.fp32, out.fp32,
                                       in.qnk, out.qnk, in.fp8, out.fp8,
                                       conv_weight, conv_bias, a_log, d_param, dt_bias, norm_weight,
                                       plan.head_count,
                                       plan.kv_head_count,
                                       plan.head_dimension,
                                       plan.value_head_dimension,
                                       plan.convolution_kernel_size,
                                       plan.norm_epsilon,
                                       plan.mamba_dt_min,
                                       plan.mamba_dt_max,
                                       device,
                                       compiled.vulkan_runtime,
                                       optimization_flags);
    if (!mamba)
        return;
    const CompiledOperatorHandle handle = compiled.operators.allocate();
    compiled.operators.at_mutable(handle).mamba2 = std::move(mamba);
    plan.mamba_vulkan_operator = handle;

    CompiledOperator& in_operator = compiled.operators.at_weight_mutable(plan.mamba_in_proj_weight);
    in_operator.bfloat16 = in.bf16;
    in_operator.command_graph_linear = in.fp32;
    in_operator.qnk = in.qnk;
    in_operator.float8 = in.fp8;
    CompiledOperator& out_operator = compiled.operators.at_weight_mutable(plan.output_weight);
    out_operator.bfloat16 = out.bf16;
    out_operator.command_graph_linear = out.fp32;
    out_operator.qnk = out.qnk;
    out_operator.float8 = out.fp8;
}

static Result<void> prepare_native_attention(CompiledModel& compiled,
                                             CompiledLayerPlan& layer_plan)
{
    AttentionBlockPlan& plan = layer_plan.attention;
    if (plan.pre_attention_norm_weight == invalid_tensor_handle)
        return Error{ErrorCode::UnsupportedModel, "native Vulkan Standard Attention requires a pre-attention RMSNorm"};

    const TensorHandle weights[] = {
        plan.query_weight,
        plan.key_weight,
        plan.value_weight,
        plan.output_weight,
        plan.output_gate_weight,
    };
    const TensorHandle biases[] = {
        plan.query_bias,
        plan.key_bias,
        plan.value_bias,
        plan.output_bias,
        invalid_tensor_handle,
    };
    const std::array<const TensorData*, 3> qkv = {
        &compiled.weights.at(plan.query_weight), &compiled.weights.at(plan.key_weight), &compiled.weights.at(plan.value_weight)};
    const std::array<const TensorData*, 3> qkv_biases = {
        plan.query_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.query_bias),
        plan.key_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.key_bias),
        plan.value_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.value_bias)};
    std::shared_ptr<QnkLinear_vulkan> fused_qkv;
    const auto context = VulkanContext::acquire(layer_plan.vulkan_device_index, compiled.vulkan_runtime,
                                                compiled.opt.optimization_flags);
    if (context && QnkLinear_vulkan::can_fuse(qkv, context->device()->info.buffer_offset_alignment(), context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange))
    {
        fused_qkv = QnkLinear_vulkan::create_fused(qkv, qkv_biases, layer_plan.vulkan_device_index,
                                                   compiled.vulkan_runtime, compiled.opt.optimization_flags);
        if (!fused_qkv)
            return Error{ErrorCode::InternalError, "failed to create fused native Vulkan projections"};
        const CompiledOperatorHandle fused_handle = compiled.operators.allocate();
        compiled.operators.at_mutable(fused_handle).qnk = fused_qkv;
        plan.fused_qkv_operator = fused_handle;
    }
    const auto make_qnk = [&](const TensorData& matrix, const TensorData* bias) {
        return QnkLinear_vulkan::create(matrix, bias, layer_plan.vulkan_device_index,
                                        compiled.vulkan_runtime, compiled.opt.optimization_flags);
    };
    std::array<DenseProjection, 5> projections;
    for (size_t index = 0; index < projections.size(); ++index)
    {
        const TensorHandle handle = weights[index];
        if (handle == invalid_tensor_handle)
            continue;
        if (fused_qkv && index < 3)
        {
            compiled.operators.at_weight_mutable(handle) = {};
            continue;
        }

        CompiledOperator& projection_operator = compiled.operators.at_weight_mutable(handle);
        if (projection_operator.qnk || projection_operator.float8)
        {
            projections[index] = DenseProjection::from_operator(projection_operator);
            continue;
        }

        const TensorData* bias = biases[index] == invalid_tensor_handle
                                     ? nullptr
                                     : &compiled.weights.at(biases[index]);
        DenseProjection projection;
        if (compiled.weights.at(handle).dtype == DType::Float8E4M3)
        {
            projection.float8 = Float8Linear_vulkan::create(compiled.weights.at(handle), bias, 1,
                                                            layer_plan.vulkan_device_index,
                                                            compiled.vulkan_runtime,
                                                            compiled.opt.optimization_flags);
        }
        else
        {
            projection.qnk = make_qnk(compiled.weights.at(handle), bias);
        }
        if (!projection.qnk && !projection.float8)
            return Error{ErrorCode::InternalError,
                         "failed to create native Vulkan Standard Attention projection at layer "
                             + std::to_string(layer_plan.layer_id)};
        // This path owns one native operator per matrix. Do not retain an
        // older FP32/BF16 upload for the same weight alongside it.
        projection_operator = {};
        projection_operator.float8 = projection.float8;
        projection_operator.qnk = projection.qnk;
        bind_dense(projection_operator);
        projections[index] = std::move(projection);
    }

    // Decode override: rebuild the projections from the retained block-
    // quantized payload. One-row decode then streams half the bytes while the
    // BF16 set above keeps serving multi-row prefill.
    std::array<DenseProjection, 5> projections_q8;
    std::shared_ptr<QnkLinear_vulkan> fused_qkv_q8;
    std::vector<TensorData> shadows;
    bool ready = false;
    if (has_flag(compiled.opt.optimization_flags, OptimizationVulkanQnK))
    {
        shadows.reserve(5);
        bool complete = true;
        for (size_t index = 0; index < sizeof(weights) / sizeof(weights[0]) && complete; ++index)
        {
            const TensorHandle handle = weights[index];
            if (handle == invalid_tensor_handle)
            {
                complete = index == 4;
                continue;
            }
            complete = is_qnk_dtype(compiled.weights.at(handle).qnk_dtype);
            if (complete)
                shadows.push_back(qnk_view(compiled.weights.at(handle)));
        }
        if (complete)
        {
            const std::array<const TensorData*, 3> qkv = {&shadows[0], &shadows[1], &shadows[2]};
            const std::array<const TensorData*, 3> qkv_bias = {
                biases[0] == invalid_tensor_handle ? nullptr : &compiled.weights.at(biases[0]),
                biases[1] == invalid_tensor_handle ? nullptr : &compiled.weights.at(biases[1]),
                biases[2] == invalid_tensor_handle ? nullptr : &compiled.weights.at(biases[2])};
            if (QnkLinear_vulkan::can_fuse(qkv))
                fused_qkv_q8 = QnkLinear_vulkan::create_fused(qkv, qkv_bias, layer_plan.vulkan_device_index,
                                                              compiled.vulkan_runtime,
                                                              compiled.opt.optimization_flags);
            if (!fused_qkv_q8)
            {
                // A biased or non-fusable QKV layout keeps one Q8 operator per
                // matrix; record_native_qkv already handles the unfused shape.
                for (size_t index = 0; index < 3; ++index)
                    projections_q8[index].qnk = make_qnk(shadows[index], qkv_bias[index]);
            }
            projections_q8[3].qnk = make_qnk(shadows[3], biases[3] == invalid_tensor_handle ? nullptr : &compiled.weights.at(biases[3]));
            if (weights[4] != invalid_tensor_handle)
                projections_q8[4].qnk = make_qnk(shadows[4], nullptr);
            const bool qkv_ready = fused_qkv_q8
                                   || (projections_q8[0].qnk && projections_q8[1].qnk && projections_q8[2].qnk);
            ready = qkv_ready && projections_q8[3].qnk != nullptr
                    && (weights[4] == invalid_tensor_handle || projections_q8[4].qnk != nullptr);
            if (!ready)
            {
                projections_q8 = {};
                fused_qkv_q8.reset();
            }
        }
    }

    const TensorData* query_norm = has_flag(plan.flags, AttentionBlockQueryKeyNorm)
                                       ? &compiled.weights.at(plan.query_norm_weight)
                                       : nullptr;
    const TensorData* key_norm = has_flag(plan.flags, AttentionBlockQueryKeyNorm)
                                     ? &compiled.weights.at(plan.key_norm_weight)
                                     : nullptr;
    const TensorData* sinks = plan.sinks == invalid_tensor_handle
                                  ? nullptr
                                  : &compiled.weights.at(plan.sinks);
    const TensorData* norm_bias = plan.pre_attention_norm_bias == invalid_tensor_handle
                                      ? nullptr
                                      : &compiled.weights.at(plan.pre_attention_norm_bias);
    const TensorData* post_attention_norm = plan.attn_post_norm == invalid_tensor_handle
                                                ? nullptr
                                                : &compiled.weights.at(plan.attn_post_norm);
    auto attention_operator = Attention_vulkan::create_native(compiled.weights.at(plan.pre_attention_norm_weight),
                                                              query_norm,
                                                              key_norm,
                                                              sinks,
                                                              projections,
                                                              attn_vk_config(compiled, plan, layer_plan.vulkan_device_index), fused_qkv, norm_bias,
                                                              post_attention_norm,
                                                              ready ? &projections_q8 : nullptr,
                                                              std::move(fused_qkv_q8));
    if (!attention_operator)
        return Error{ErrorCode::InternalError,
                     "failed to create native Vulkan Standard Attention at layer "
                         + std::to_string(layer_plan.layer_id)};

    const CompiledOperatorHandle attention_handle = compiled.operators.allocate();
    compiled.operators.at_mutable(attention_handle).attention = std::move(attention_operator);
    plan.vulkan_attention_operator = attention_handle;
    return {};
}

static Result<void> prepare_attn_ops(CompiledModel& compiled,
                                     CompiledLayerPlan& layer_plan,
                                     bool allow_float32_fallback = true)
{
    AttentionBlockPlan& plan = layer_plan.attention;
    if (!has_flag(compiled.opt.optimization_flags, OptimizationVulkanAttention))
        return {};
    if (has_flag(plan.flags, AttentionBlockQsa | AttentionBlockExternalResidual))
    {
        return Error{ErrorCode::UnsupportedModel,
                     "Vulkan QSA and external residual attention require the complete gated residual pipeline"};
    }

    const bool requires_native_attention = attn_needs_native(compiled, plan, layer_plan.vulkan_device_index);
    if (requires_native_attention)
    {
        // Some Standard layouts need the native QnK path for their complete
        // attention semantics. If that optimization is explicitly disabled,
        // leave the graph on CPU; otherwise an unsupported native dtype must
        // fail model preparation rather than silently becoming CPU attention.
        if (!has_flag(compiled.opt.optimization_flags, OptimizationVulkanQnK))
            return {};
        if (!attn_native(compiled, plan))
            return Error{ErrorCode::UnsupportedModel,
                         "Vulkan Standard Attention projection dtype is unsupported at layer "
                             + std::to_string(layer_plan.layer_id)};
        return prepare_native_attention(compiled, layer_plan);
    }

    const bool fused_vulkan_attention_eligible = !has_flag(plan.flags, AttentionBlockQueryKeyNorm)
                                                 && !has_flag(plan.flags, AttentionBlockOutputGate)
                                                 && (plan.rope_head_dimension == 0
                                                     || plan.rope_head_dimension == plan.head_dimension)
                                                 && plan.norm_weight_offset == 0.0f;
    Result<void> prepared;
    const bool use_bfloat16_fusion = attn_bf16_fusion(compiled, plan, 4, layer_plan.vulkan_device_index);
    // Representation is selected from metadata and device capability before
    // allocation. A failure preparing selected BF16 storage is terminal.
    prepared = prepare_vulkan_qkv_operator(compiled, layer_plan, use_bfloat16_fusion,
                                           "failed to create fused Vulkan QKV operator", !use_bfloat16_fusion && allow_float32_fallback);
    if (!prepared)
        return prepared.error();
    prepared = prepare_linear_vk(compiled.weights, compiled.operators, plan.output_weight,
                                 plan.output_bias,
                                 layer_plan.vulkan_device_index,
                                 compiled.vulkan_runtime,
                                 compiled.opt.optimization_flags,
                                 1,
                                 use_bfloat16_fusion,
                                 !use_bfloat16_fusion && allow_float32_fallback);
    if (!prepared)
        return prepared.error();
    if (plan.output_gate_weight != invalid_tensor_handle)
    {
        if (plan.fused_qkv_gate_bfloat16_operator == invalid_compiled_operator_handle)
        {
            prepared = prepare_linear_vk(compiled.weights, compiled.operators, plan.output_gate_weight,
                                         invalid_tensor_handle,
                                         layer_plan.vulkan_device_index,
                                         compiled.vulkan_runtime,
                                         compiled.opt.optimization_flags, 1, true, allow_float32_fallback);
            if (!prepared)
                return prepared.error();
        }
    }
    const bool legacy_qk_gate_eligible = has_flag(plan.flags, AttentionBlockQueryKeyNorm)
                                         && has_flag(plan.flags, AttentionBlockOutputGate)
                                         && plan.fused_qkv_gate_bfloat16_operator != invalid_compiled_operator_handle
                                         && plan.query_norm_weight != invalid_tensor_handle
                                         && plan.key_norm_weight != invalid_tensor_handle
                                         && compiled.operators.at_weight(plan.output_weight).bfloat16;
    const bool expected_vulkan_attention = fused_vulkan_attention_eligible || legacy_qk_gate_eligible;
    if (expected_vulkan_attention)
    {
        const AttentionConfig_vulkan attention_config = attn_vk_config(compiled, plan, layer_plan.vulkan_device_index);
        std::shared_ptr<Attention_vulkan> attention_operator;
        if (fused_vulkan_attention_eligible)
        {
            if (plan.fused_qkv_operator == invalid_compiled_operator_handle
                || (use_bfloat16_fusion
                        ? (!compiled.operators.at(plan.fused_qkv_operator).bfloat16
                           || !compiled.operators.at_weight(plan.output_weight).bfloat16)
                        : (!compiled.operators.at(plan.fused_qkv_operator).command_graph_linear
                           || !compiled.operators.at_weight(plan.output_weight).command_graph_linear)))
            {
                return Error{ErrorCode::UnsupportedModel,
                             "Vulkan Standard Attention has no compatible fused projection operator at layer "
                                 + std::to_string(layer_plan.layer_id)};
            }
            const CompiledOperator& fused_operator = compiled.operators.at(plan.fused_qkv_operator);
            const TensorData* sinks = plan.sinks == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.sinks);
            const TensorData* norm_bias = plan.pre_attention_norm_bias == invalid_tensor_handle
                                              ? nullptr
                                              : &compiled.weights.at(plan.pre_attention_norm_bias);
            if (use_bfloat16_fusion)
                attention_operator = Attention_vulkan::create(compiled.weights.at(plan.pre_attention_norm_weight), sinks,
                                                              fused_operator.bfloat16,
                                                              compiled.operators.at_weight(plan.output_weight).bfloat16,
                                                              attention_config, norm_bias);
            else
                attention_operator = Attention_vulkan::create(compiled.weights.at(plan.pre_attention_norm_weight), sinks,
                                                              fused_operator.command_graph_linear,
                                                              compiled.operators.at_weight(plan.output_weight).command_graph_linear,
                                                              attention_config, norm_bias);
        }
        else
        {
            if (plan.fused_qkv_gate_bfloat16_operator == invalid_compiled_operator_handle
                || !compiled.operators.at(plan.fused_qkv_gate_bfloat16_operator).bfloat16
                || !compiled.operators.at_weight(plan.output_weight).bfloat16)
            {
                return Error{ErrorCode::UnsupportedModel,
                             "Vulkan Standard Attention has no compatible BF16 QK-norm/gate operator at layer "
                                 + std::to_string(layer_plan.layer_id)};
            }
            const CompiledOperator& fused_operator = compiled.operators.at(plan.fused_qkv_gate_bfloat16_operator);
            const TensorData* norm_bias = plan.pre_attention_norm_bias == invalid_tensor_handle
                                              ? nullptr
                                              : &compiled.weights.at(plan.pre_attention_norm_bias);
            attention_operator = Attention_vulkan::create(compiled.weights.at(plan.pre_attention_norm_weight),
                                                          compiled.weights.at(plan.query_norm_weight),
                                                          compiled.weights.at(plan.key_norm_weight),
                                                          plan.sinks == invalid_tensor_handle ? nullptr : &compiled.weights.at(plan.sinks),
                                                          fused_operator.bfloat16,
                                                          compiled.operators.at_weight(plan.output_weight).bfloat16,
                                                          attention_config, norm_bias);
        }
        if (attention_operator)
        {
            const CompiledOperatorHandle attention_handle = compiled.operators.allocate();
            compiled.operators.at_mutable(attention_handle).attention = std::move(attention_operator);
            plan.vulkan_attention_operator = attention_handle;
        }
        else
        {
            return Error{ErrorCode::InternalError,
                         "failed to create Vulkan Standard Attention at layer "
                             + std::to_string(layer_plan.layer_id)};
        }
    }
    if (!support_vulkan_attention(compiled.operators, plan))
    {
        return Error{ErrorCode::UnsupportedModel,
                     "Vulkan Standard Attention has no complete operator at layer "
                         + std::to_string(layer_plan.layer_id)};
    }
    return {};
}

static bool use_gated_residual_pipeline(const CompiledModel& compiled, const CompilerOption& opt) noexcept
{
    return uses_vulkan(compiled.opt.hybrid_mode)
           && compiled.descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual
           && has_flag(opt.flags, BackendVulkanDense)
           && has_flag(opt.flags, BackendVulkanAttention)
           && has_flag(opt.flags, BackendVulkanExperts)
           && has_flag(opt.optimization_flags, OptimizationVulkanAttention)
           && has_flag(opt.optimization_flags, OptimizationVulkanQnK)
           && has_flag(opt.optimization_flags, OptimizationVulkanExpertGpuPriority)
           && has_flag(opt.optimization_flags, OptimizationVulkanCommandGraph);
}

static Result<void> validate_gated_residual_weights(const CompiledModel& compiled)
{
    // Host-only or CPU-executed FP8 tensors are allowed here: routed Experts
    // run through the CPU Expert fallback, PLE embedding shards are dequantized
    // to BF16 before each row upload, the MTP input projections run on the CPU,
    // and the architecture projections below have native Vulkan FP8 operators.
    // Any other FP8 tensor would have to feed a native projection without an
    // FP8 variant.
    std::vector<bool> host_only(compiled.weights.size(), false);
    const auto mark = [&host_only](TensorHandle handle) {
        if (handle != invalid_tensor_handle)
            host_only[handle] = true;
    };
    mark(compiled.token_embedding);
    mark(compiled.lm_head_weight);
    mark(compiled.speculative.mtp_fc_embedding_weight);
    mark(compiled.speculative.mtp_fc_hidden_weight);
    mark(compiled.speculative.mtp_fused_input_projection_weight);
    const auto mark_graph = [&mark](const Net& graph) {
        for (const CompiledLayerPlan& layer : graph.layer_plans)
        {
            for (const ExpertPlan& expert : layer.moe.experts)
            {
                mark(expert.gate_weight);
                mark(expert.up_weight);
                mark(expert.gate_up_weight);
                mark(expert.down_weight);
            }
            for (TensorHandle shard : layer.ple.embedding_shards)
                mark(shard);
            const AttentionBlockPlan& attention = layer.attention;
            if (attention.kind == AttentionKind::GatedDeltaNet)
            {
                mark(attention.delta_qkv_weight);
                mark(attention.delta_z_weight);
                mark(attention.delta_beta_weight);
                mark(attention.delta_alpha_weight);
                mark(attention.output_weight);
            }
            else if (has_flag(attention.flags, AttentionBlockQsa))
            {
                for (TensorHandle handle : {attention.query_weight, attention.key_weight, attention.value_weight,
                                            attention.output_weight, attention.output_gate_weight,
                                            attention.qsa_query_key_weight})
                    mark(handle);
            }
            if (layer.moe.has_shared_expert)
            {
                mark(layer.moe.shared_expert.gate_weight);
                mark(layer.moe.shared_expert.up_weight);
                mark(layer.moe.shared_expert.down_weight);
                mark(layer.moe.shared_expert_gate_weight);
            }
            if (layer.ple.enabled())
            {
                mark(layer.ple.key_weight);
                mark(layer.ple.value_weight);
            }
        }
    };
    mark_graph(compiled.net);
    mark_graph(compiled.speculative.net);
    for (TensorHandle handle = 0; handle < compiled.weights.size(); ++handle)
    {
        if (compiled.weights.at(handle).dtype == DType::Float8E4M3 && !host_only[handle])
        {
            return Error{ErrorCode::UnsupportedModel,
                         "continuous gated residual Vulkan execution does not support FP8 model weights outside the native FP8 projection set, routed Experts, PLE embeddings, the LM head and the MTP inputs"};
        }
    }
    return {};
}

static Result<void> prepare_gated_residual_pipeline(CompiledModel& compiled)
{
    auto float8_status = validate_gated_residual_weights(compiled);
    if (!float8_status)
        return float8_status.error();
    for (const auto& layer : compiled.net.layer_plans)
    {
        if (layer.vulkan_device_index != compiled.opt.vulkan_device_index)
            return Error{ErrorCode::UnsupportedModel, "gated residual device execution requires all layers and the output head on one Vulkan device"};
    }
    if (compiled.speculative.kind == SpeculativeModelKind::Mtp)
    {
        for (const auto& layer : compiled.speculative.net.layer_plans)
        {
            if (layer.vulkan_device_index != compiled.opt.vulkan_device_index)
                return Error{ErrorCode::UnsupportedModel, "gated residual device execution requires speculative layers on the main Vulkan device"};
        }
    }
    const TensorData& lm_head_matrix = compiled.weights.at(compiled.lm_head_weight);
    if (lm_head_matrix.dtype == DType::Float8E4M3)
    {
        auto head = Float8Linear_vulkan::create(lm_head_matrix, nullptr, 1,
                                                compiled.opt.vulkan_device_index, compiled.vulkan_runtime,
                                                compiled.opt.optimization_flags);
        if (!head)
            return Error{ErrorCode::InternalError, "failed to create the required native Vulkan FP8 LM head for gated residual execution"};
        compiled.operators.at_weight_mutable(compiled.lm_head_weight).float8 = std::move(head);
    }
    else if (lm_head_matrix.dtype == DType::Int8)
    {
        // The continuous chain head must execute on the device; the INT8
        // vocabulary matrix is expanded to an owned BF16 device copy.
        auto head = Bfloat16Linear_vulkan::create_int8(lm_head_matrix, nullptr,
                                                       compiled.opt.vulkan_device_index,
                                                       compiled.vulkan_runtime,
                                                       compiled.opt.optimization_flags);
        if (!head)
            return Error{ErrorCode::InternalError, "failed to create the required Vulkan INT8 LM head for gated residual execution (BF16-expanded vocabulary weights require a 32-wide subgroup device and a single binding within maxStorageBufferRange)"};
        compiled.operators.at_weight_mutable(compiled.lm_head_weight).bfloat16 = std::move(head);
    }
    else
    {
        auto head = QnkLinear_vulkan::create(lm_head_matrix, nullptr,
                                             compiled.opt.vulkan_device_index, compiled.vulkan_runtime,
                                             compiled.opt.optimization_flags);
        if (!head)
            return Error{ErrorCode::InternalError, "failed to create the required native Vulkan LM head for gated residual execution"};
        compiled.operators.at_weight_mutable(compiled.lm_head_weight).qnk = std::move(head);
    }
    compiled.gated_residual_device_head = GatedResidualLayer_vulkan::create_head(compiled);
    if (!compiled.gated_residual_device_head)
        return Error{ErrorCode::InternalError, "failed to create the required Vulkan LM head for gated residual execution"};
    const auto prepare_layers = [&](std::vector<CompiledLayerPlan>& plans) -> Result<void> {
        for (CompiledLayerPlan& layer : plans)
        {
            auto& attention = layer.attention;
            if (attention.kind == AttentionKind::GatedDeltaNet)
            {
                prepare_gdn_ops(compiled, layer);
                if (!support_vulkan_attention(compiled.operators, attention))
                    return Error{ErrorCode::InternalError, "failed to create required Vulkan Gated DeltaNet at layer " + std::to_string(layer.layer_id)};
            }
            else if (attention.kind == AttentionKind::Standard)
            {
                auto qsa = QsaAttention_vulkan::create(compiled.weights, attention, layer.vulkan_device_index,
                                                       compiled.vulkan_runtime, compiled.opt.optimization_flags);
                if (!qsa)
                    return Error{ErrorCode::UnsupportedModel, "failed to create required Vulkan QSA at layer " + std::to_string(layer.layer_id)};
                const auto handle = compiled.operators.allocate();
                compiled.operators.at_mutable(handle).qsa_attention = std::move(qsa);
                attention.vulkan_attention_operator = handle;
            }
            else
                return Error{ErrorCode::UnsupportedModel, "gated residual device execution requires Gated DeltaNet or QSA attention"};
            if (layer.moe.has_shared_expert)
            {
                auto prepared_shared = prepare_shared_ops(compiled.weights, compiled.operators, layer.moe,
                                                          layer.vulkan_device_index, compiled.vulkan_runtime,
                                                          compiled.opt.optimization_flags);
                if (!prepared_shared)
                    return prepared_shared.error();
                if (!support_vulkan_shared_experts(compiled.operators, layer.moe))
                {
                    auto& plan = layer.moe.shared_expert;
                    // UpDown shared Experts keep the ungated projection in
                    // up_weight and have no gate matrix; a gated create_separate
                    // would read an invalid handle.
                    auto shared = plan.layout == ExpertLayout::UpDown
                                      ? QnkExpert_vulkan::create(compiled.weights.at(plan.up_weight), nullptr,
                                                                 compiled.weights.at(plan.down_weight), nullptr,
                                                                 plan.activation_limit, layer.vulkan_device_index, plan.activation,
                                                                 compiled.vulkan_runtime, compiled.opt.optimization_flags, true)
                                      : QnkExpert_vulkan::create_separate(compiled.weights.at(plan.gate_weight), nullptr,
                                                                          compiled.weights.at(plan.up_weight), nullptr,
                                                                          compiled.weights.at(plan.down_weight), nullptr,
                                                                          plan.activation_limit, layer.vulkan_device_index, plan.activation,
                                                                          compiled.vulkan_runtime, compiled.opt.optimization_flags, true);
                    if (!shared || (layer.moe.shared_expert_gate_weight != invalid_tensor_handle && !shared->prepare_router_gate(compiled.weights.at(layer.moe.shared_expert_gate_weight))))
                        return Error{ErrorCode::InternalError, "failed to create required Vulkan shared Expert for gated residual layer " + std::to_string(layer.layer_id)};
                    const auto handle = compiled.operators.allocate();
                    compiled.operators.at_mutable(handle).qnk_expert = std::move(shared);
                    plan.vulkan_operator = handle;
                }
            }
            auto operation = GatedResidualLayer_vulkan::create(compiled, layer);
            if (!operation)
                return Error{ErrorCode::InternalError, "failed to create required Vulkan gated residual layer " + std::to_string(layer.layer_id)};
            compiled.operators.at_weight_mutable(attention.output_weight).gated_residual_layer = std::move(operation);
        }
        return {};
    };
    auto main_status = prepare_layers(compiled.net.layer_plans);
    if (!main_status)
        return main_status.error();
    if (compiled.speculative.kind == SpeculativeModelKind::Mtp
        && !compiled.speculative.net.layer_plans.empty())
    {
        auto mtp_status = prepare_layers(compiled.speculative.net.layer_plans);
        if (!mtp_status)
            return mtp_status.error();
        compiled.speculative.gated_residual_device_head = GatedResidualLayer_vulkan::create_head(compiled,
                                                                                                 &compiled.speculative.gated_residual_head);
        if (!compiled.speculative.gated_residual_device_head)
            return Error{ErrorCode::InternalError, "failed to create the required Vulkan MTP LM head for gated residual execution"};
    }
    compiled.gated_residual_chain = true;
    return {};
}

static bool ffn_kernel_ready(const CompiledModel& model, const CompiledLayerPlan& layer)
{
    const ExpertPlan& ffn = layer.dense_ffn;
    const TensorData& up = model.weights.at(ffn.up_weight);
    const TensorData& down = model.weights.at(ffn.down_weight);
    const uint64_t alignment = gpu_buffer_alignment(model, layer.vulkan_device_index);
    if (ffn.layout == ExpertLayout::UpDown)
    {
        // Keep the placement predicate identical to prepare_ffn_operators().
        if (updown_bf16_ffn(ffn, up, down))
        {
            return bf16_projection_supported(model, up, alignment, layer.vulkan_device_index)
                   && bf16_projection_supported(model, down, alignment, layer.vulkan_device_index);
        }
        if (is_qnk_dtype(up.dtype) && down.dtype == up.dtype
            && has_flag(model.opt.optimization_flags, OptimizationVulkanQnK)
            && support_vulkan_expert(ffn, up, down, model.opt.optimization_flags, nullptr))
        {
            return quant_expert_bytes(up, nullptr, down, layer.vulkan_device_index,
                                      model.vulkan_runtime, model.opt.optimization_flags,
                                      nullptr, nullptr, nullptr, ffn.activation,
                                      ffn.activation_limit)
                   != 0;
        }
        return ffn_int8_chain_supported(ffn, nullptr, &up, &down)
               && Bfloat16Linear_vulkan::int8_storage_bytes(up, alignment) != 0
               && Bfloat16Linear_vulkan::int8_storage_bytes(down, alignment) != 0;
    }
    const TensorData& gate = model.weights.at(ffn.gate_weight);
    if (gate.dtype == DType::Float8E4M3 && up.dtype == DType::Float8E4M3 && down.dtype == DType::Float8E4M3
        && (ffn.activation == ExpertActivation::Silu || ffn.activation == ExpertActivation::DeepSeekSwiGlu)
        && up.shape.size() == 2 && up.shape[0] % 128 == 0)
        return true;
    if (quant_expert_bytes(gate, &up, down, layer.vulkan_device_index,
                           model.vulkan_runtime, model.opt.optimization_flags, nullptr, nullptr, nullptr, ffn.activation, ffn.activation_limit)
        != 0)
        return true;
    if (ffn_int8_chain_supported(ffn, &gate, &up, &down))
    {
        return Bfloat16Linear_vulkan::int8_storage_bytes(gate, alignment) != 0
               && Bfloat16Linear_vulkan::int8_storage_bytes(up, alignment) != 0
               && Bfloat16Linear_vulkan::int8_storage_bytes(down, alignment) != 0;
    }
    return (ffn.activation == ExpertActivation::Silu || ffn.activation == ExpertActivation::DeepSeekSwiGlu
            || ffn.activation == ExpertActivation::GeluTanh)
           && up.shape.size() == 2 && up.shape[0] % 4 == 0
           && bf16_fused_storage_size(model, {ffn.gate_weight, ffn.up_weight}, alignment, layer.vulkan_device_index) != 0
           && bf16_projection_supported(model, down, alignment, layer.vulkan_device_index);
}

Result<void> prepare_model_pipeline(CompiledModel& compiled, const CompilerOption& opt)
{
    compiled.operators.bind_weight_count(compiled.weights.size());
    if (compiled.opt.hybrid_mode == HybridMode::CpuOnly)
        return {};
    ResourcePlanner resources(compiled, opt);
    if (use_gated_residual_pipeline(compiled, opt))
    {
        const uint32_t device = compiled.opt.vulkan_device_index;
        const uint64_t alignment = gpu_buffer_alignment(compiled, device);
        GpuResourceRequest request{};
        request.persistent_size = projection_storage(compiled, compiled.lm_head_weight, alignment, device, compiled.lm_head_bias);
        const std::initializer_list<TensorHandle> head_constants = {
            compiled.gated_residual_head.norm_weight, compiled.gated_residual_head.mix_down_weight,
            compiled.gated_residual_head.mix_up_weight, compiled.gated_residual_head.inject_weight,
            compiled.final_norm_weight, compiled.final_norm_bias};
        request.persistent_size = saturating_add_u64(request.persistent_size,
                                                     constant_storage(compiled, head_constants, alignment));
        // This semantic chain owns more state than independent operators. The
        // shape estimate is retained; admission uses the common device ledger.
        const GpuResourceRequest execution = gated_residual_resources(compiled, device);
        request.session_state_size = execution.session_state_size;
        request.workspace_size = execution.workspace_size;
        const auto add_layer_persistent = [&](const CompiledLayerPlan& layer) -> Result<void> {
            auto attention_result = attention_resource_request(compiled, layer);
            if (!attention_result)
                return attention_result.error();
            GpuResourceRequest attention = std::move(attention_result).value();
            if (attention.persistent_size == 0 && layer.attention.kind == AttentionKind::Standard)
            {
                for (TensorHandle weight : {layer.attention.query_weight, layer.attention.key_weight,
                                            layer.attention.value_weight, layer.attention.output_weight,
                                            layer.attention.output_gate_weight, layer.attention.qsa_query_key_weight})
                    attention.persistent_size = saturating_add_u64(attention.persistent_size, projection_storage(compiled, weight, alignment, device));
                const std::initializer_list<TensorHandle> qsa_constants = {
                    layer.attention.pre_attention_norm_weight, layer.attention.query_norm_weight,
                    layer.attention.key_norm_weight, layer.attention.qsa_query_norm_weight,
                    layer.attention.qsa_key_norm_weight};
                attention.persistent_size = saturating_add_u64(attention.persistent_size,
                                                               constant_storage(compiled, qsa_constants, alignment));
            }
            request.persistent_size = saturating_add_u64(request.persistent_size, attention.persistent_size);
            if (layer.moe.has_shared_expert)
                request.persistent_size = saturating_add_u64(request.persistent_size, ffn_resource_request(compiled, layer, true).persistent_size);
            request.persistent_size = saturating_add_u64(request.persistent_size, projection_storage(compiled, layer.moe.router_weight, alignment, device));
            const std::initializer_list<TensorHandle> gr_handles = {
                layer.attention_gated_residual.norm_weight, layer.attention_gated_residual.mix_down_weight,
                layer.attention_gated_residual.mix_up_weight, layer.attention_gated_residual.inject_weight,
                layer.ffn_gated_residual.norm_weight, layer.ffn_gated_residual.mix_down_weight,
                layer.ffn_gated_residual.mix_up_weight, layer.ffn_gated_residual.inject_weight,
                layer.moe.router_bias, layer.moe.router_selection_bias};
            request.persistent_size = saturating_add_u64(request.persistent_size,
                                                         constant_storage(compiled, gr_handles, alignment));
            if (layer.ple.enabled())
            {
                const std::initializer_list<TensorHandle> ple_handles = {
                    layer.ple.key_norm_weight, layer.ple.query_norm_weight,
                    layer.ple.convolution_norm_weight, layer.ple.convolution_weight};
                const uint64_t ple_projections = saturating_add_u64(projection_storage(compiled, layer.ple.key_weight, alignment, device),
                                                                    projection_storage(compiled, layer.ple.value_weight, alignment, device));
                request.persistent_size = saturating_add_u64(request.persistent_size,
                                                             saturating_add_u64(ple_projections,
                                                                                constant_storage(compiled, ple_handles, alignment)));
            }
            return {};
        };
        for (const CompiledLayerPlan& layer : compiled.net.layer_plans)
        {
            auto layer_status = add_layer_persistent(layer);
            if (!layer_status)
                return layer_status.error();
        }
        if (compiled.speculative.kind == SpeculativeModelKind::Mtp)
        {
            const std::initializer_list<TensorHandle> mtp_head_constants = {
                compiled.speculative.gated_residual_head.norm_weight,
                compiled.speculative.gated_residual_head.mix_down_weight,
                compiled.speculative.gated_residual_head.mix_up_weight,
                compiled.speculative.gated_residual_head.inject_weight};
            request.persistent_size = saturating_add_u64(request.persistent_size,
                                                         constant_storage(compiled, mtp_head_constants, alignment));
            for (const CompiledLayerPlan& layer : compiled.speculative.net.layer_plans)
            {
                auto layer_status = add_layer_persistent(layer);
                if (!layer_status)
                    return layer_status.error();
            }
        }
        if (!resources.check_budget(device, request))
            return Error{ErrorCode::InvalidArgument, "gated residual Vulkan persistent weights and minimum working set exceed the GPU heap budget on device " + std::to_string(device)};
        const auto previous_operators = compiled.operators;
        const auto previous_layers = compiled.net.layer_plans;
        const auto previous_speculative_layers = compiled.speculative.net.layer_plans;
        auto prepared = prepare_gated_residual_pipeline(compiled);
        if (!prepared || !resources.check_allocation(device, request))
        {
            compiled.gated_residual_device_head.reset();
            compiled.speculative.gated_residual_device_head.reset();
            compiled.gated_residual_chain = false;
            compiled.operators = previous_operators;
            compiled.net.layer_plans = previous_layers;
            compiled.speculative.net.layer_plans = previous_speculative_layers;
            if (!prepared)
                return prepared.error();
            return Error{ErrorCode::InvalidArgument, "gated residual Vulkan persistent weights and minimum working set exceed the GPU heap budget on device " + std::to_string(device)};
        }
        resources.commit(device, request);
        bind_dense_operators(compiled.operators);
        return {};
    }

    // Complete attention groups have priority over independently useful
    // projections. Main and speculative graphs share the same device budget.
    for (Net* graph : {&compiled.net, &compiled.speculative.net})
    {
        for (CompiledLayerPlan& layer : graph->layer_plans)
        {
            const auto kind = layer.attention.kind;
            const bool attention_enabled = has_flag(opt.flags, BackendVulkanAttention)
                                           && has_flag(compiled.opt.optimization_flags, OptimizationVulkanAttention);
            if (kind == AttentionKind::None || !attention_enabled)
                continue;
            if (kind == AttentionKind::Standard
                && (has_flag(layer.attention.flags, AttentionBlockQsa) || has_flag(layer.attention.flags, AttentionBlockExternalResidual)))
                continue;
            auto request_result = attention_resource_request(compiled, layer);
            if (!request_result)
                return request_result.error();
            const GpuResourceRequest request = std::move(request_result).value();
            PrepareAttentionOpContext attn_ctx;
            attn_ctx.compiled = &compiled;
            attn_ctx.layer = &layer;
            attn_ctx.attention_enabled = attention_enabled;
            auto prepared = prepare_resource_group(compiled, resources, layer.vulkan_device_index, request, &layer,
                                                   "attention at layer " + std::to_string(layer.layer_id),
                                                   &prepare_attn_group_cb, &support_attn_group_cb, &attn_ctx);
            if (!prepared)
                return prepared.error();
            if (!prepared.value())
            {
                FallbackOp operation = FallbackOp::Attention;
                if (kind == AttentionKind::GatedDeltaNet)
                    operation = FallbackOp::GatedDeltaNet;
                else if (kind == AttentionKind::Mamba2)
                    operation = FallbackOp::Mamba2;
                note_vulkan_cpu_fallback(operation, layer.layer_id);
            }
        }
    }
    for (Net* graph : {&compiled.net, &compiled.speculative.net})
    {
        for (CompiledLayerPlan& layer : graph->layer_plans)
        {
            if (layer.moe.has_shared_expert)
            {
                PrepareSharedOpContext shared_ctx;
                shared_ctx.compiled = &compiled;
                shared_ctx.layer = &layer;
                auto prepared = prepare_resource_group(compiled, resources, layer.vulkan_device_index,
                                                       ffn_resource_request(compiled, layer, true), &layer,
                                                       "Shared Expert at layer " + std::to_string(layer.layer_id),
                                                       &prepare_shared_group_cb, &support_shared_group_cb, &shared_ctx);
                if (!prepared)
                    return prepared.error();
                if (!prepared.value())
                    note_vulkan_cpu_fallback(FallbackOp::SharedExpert, layer.layer_id);
            }
        }
    }

    const uint32_t device = compiled.opt.vulkan_device_index;
    const uint64_t alignment = gpu_buffer_alignment(compiled, device);
    uint64_t head_size = projection_storage(compiled, compiled.lm_head_weight, alignment, device, compiled.lm_head_bias);
    if (head_size != 0)
    {
        head_size = saturating_add_u64(head_size, constant_storage(compiled, {compiled.final_norm_weight, compiled.final_norm_bias}, alignment));
        if (compiled.descriptor.hyper_connection_kind == HyperConnectionKind::Sinkhorn)
            head_size = saturating_add_u64(head_size, constant_storage(compiled,
                                                                       {compiled.hyper_head_function, compiled.hyper_head_scale, compiled.hyper_head_base}, alignment));
    }
    PrepareLmHeadContext head_ctx;
    head_ctx.compiled = &compiled;
    head_ctx.alignment = alignment;
    head_ctx.device = device;
    auto head_prepared = prepare_resource_group(compiled, resources, device,
                                                {head_size, 0, saturating_multiply_u64(compiled.descriptor.vocabulary_size, sizeof(float))},
                                                nullptr, "LM head",
                                                &prepare_lm_head_group_cb, &support_lm_head_group_cb, &head_ctx);
    if (!head_prepared)
        return head_prepared.error();
    if (!head_prepared.value())
        note_vulkan_cpu_fallback(FallbackOp::LmHead, 0);

    // Automatic dense placement keeps frequently reused FFNs resident after
    // attention and the output head. Explicit cache capacity selects the
    // existing demand-cache policy, including its bounded-memory behavior.
    for (Net* graph : {&compiled.net, &compiled.speculative.net})
    {
        for (CompiledLayerPlan& layer : graph->layer_plans)
        {
            ExpertPlan& ffn = layer.dense_ffn;
            if (ffn.down_weight == invalid_tensor_handle
                || (ffn.use_gpu_cache && resources.explicit_cache_reserve(layer.vulkan_device_index))
                || !ffn_kernel_ready(compiled, layer))
                continue;
            const bool cached = ffn.use_gpu_cache;
            const GpuResourceRequest request = ffn_resource_request(compiled, layer, false);
            PrepareDenseFfnContext ffn_ctx;
            ffn_ctx.compiled = &compiled;
            ffn_ctx.layer = &layer;
            auto prepared = prepare_resource_group(compiled, resources, layer.vulkan_device_index, request, &layer,
                                                   "dense FFN at layer " + std::to_string(layer.layer_id),
                                                   &prepare_dense_ffn_group_cb, &support_dense_ffn_group_cb, &ffn_ctx, cached);
            if (!prepared)
                return prepared.error();
            if (!prepared.value() && !cached)
                note_vulkan_cpu_fallback(FallbackOp::DenseFfn, layer.layer_id);
            if (prepared.value() && cached)
            {
                layer.dense_ffn.use_gpu_cache = false;
                resources.refresh_expert_reserve(layer.vulkan_device_index);
            }
        }
    }

    compiled.gpu_segments.resize(compiled.net.layer_plans.size());
    if (has_flag(opt.flags, BackendVulkanExperts)
        && !has_flag(compiled.opt.flags, OptionDisableGpuExpertExecution))
    {
        const bool dense_chain = !compiled.net.layer_plans.empty() && GpuSegment_vulkan::supports_head(compiled)
                                 && std::all_of(compiled.net.layer_plans.begin(), compiled.net.layer_plans.end(), [&](const CompiledLayerPlan& layer) {
                                        // The resident dense chain models pure dense
                                        // models; parallel FFN+MoE layers keep the
                                        // per-node hybrid path.
                                        return layer.moe.experts.empty()
                                               && layer.dense_ffn.down_weight != invalid_tensor_handle
                                               && layer.vulkan_device_index == device && GpuSegment_vulkan::supports(compiled, layer);
                                    });
        if (dense_chain)
        {
            GpuResourceRequest request{};
            request.persistent_size = constant_storage(compiled, {compiled.final_norm_weight, compiled.final_norm_bias}, alignment);
            for (const auto& layer : compiled.net.layer_plans)
                request.persistent_size = saturating_add_u64(request.persistent_size,
                                                             saturating_add_u64(constant_storage(compiled, {layer.dense_pre_ffn_norm_weight, layer.dense_pre_ffn_norm_bias}, alignment), alignment * 8));
            request.workspace_size = saturating_multiply_u64(default_prefill_rows,
                                                             saturating_multiply_u64(compiled.descriptor.hidden_size, 4 * sizeof(float)));
            if (resources.check_budget(device, request))
            {
                for (size_t index = 0; index < compiled.net.layer_plans.size(); ++index)
                {
                    compiled.gpu_segments[index] = GpuSegment_vulkan::create(compiled, compiled.net.layer_plans[index]);
                    if (!compiled.gpu_segments[index])
                        return Error{ErrorCode::InternalError, "cannot prepare selected resident dense segment at layer " + std::to_string(index)};
                }
                compiled.gpu_head = GpuSegment_vulkan::create_head(compiled);
                if (!compiled.gpu_head)
                    return Error{ErrorCode::InternalError, "cannot prepare selected resident dense head"};
                if (!resources.check_allocation(device, request))
                    return Error{ErrorCode::InvalidArgument, "resident dense graph exceeds the live device budget"};
                resources.commit(device, request);
                const uint32_t max_layers = static_cast<uint32_t>(std::max<size_t>(1, compiled.net.layer_plans.size()));
                compiled.resident_submission_rows = default_prefill_rows * std::min<uint32_t>(32u, max_layers);
            }
        }
        // A mixed graph may contain a dense FFN beside routed layers. The
        // dense layer still needs a segment so the routed chain can continue
        // through it (and so a resident Expert bank chain can be selected).
        for (size_t index = 0; index < compiled.net.layer_plans.size(); ++index)
        {
            CompiledLayerPlan& layer = compiled.net.layer_plans[index];
            if (layer.dense_ffn.down_weight == invalid_tensor_handle || compiled.gpu_segments[index])
                continue;
            // Parallel dense+MoE layers run as independent per-node segments and
            // must not take the dense-only segment path.
            if (!layer.moe.experts.empty())
                continue;
            if (!GpuSegment_vulkan::supports(compiled, layer))
                continue;
            const uint32_t dense_device = layer.vulkan_device_index;
            const uint64_t dense_alignment = gpu_buffer_alignment(compiled, dense_device);
            GpuResourceRequest request{};
            request.persistent_size = constant_storage(compiled, {layer.dense_pre_ffn_norm_weight, layer.dense_pre_ffn_norm_bias}, dense_alignment);
            request.persistent_size = saturating_add_u64(request.persistent_size, saturating_multiply_u64(dense_alignment, 8));
            request.workspace_size = saturating_multiply_u64(default_prefill_rows,
                                                             saturating_multiply_u64(compiled.descriptor.hidden_size, 4 * sizeof(float)));
            std::shared_ptr<GpuSegment_vulkan> segment;
            PrepareDenseSegmentContext seg_ctx;
            seg_ctx.compiled = &compiled;
            seg_ctx.layer = &layer;
            seg_ctx.segment = &segment;
            auto prepared = prepare_resource_group(compiled, resources, dense_device, request, &layer,
                                                   "dense segment at layer " + std::to_string(layer.layer_id),
                                                   &prepare_dense_segment_group_cb, &support_dense_segment_group_cb, &seg_ctx, true);
            if (!prepared)
                return prepared.error();
            if (prepared.value())
                compiled.gpu_segments[index] = std::move(segment);
        }

        for (size_t index = 0; index < compiled.net.layer_plans.size(); ++index)
        {
            const auto& layer = compiled.net.layer_plans[index];
            if (layer.dense_ffn.down_weight != invalid_tensor_handle)
                continue;
            if (!GpuSegment_vulkan::supports(compiled, layer)
                || !support_vulkan_experts(compiled.weights, layer.moe, compiled.opt.optimization_flags))
                continue;
            const uint32_t segment_device = layer.vulkan_device_index;
            const uint64_t segment_alignment = gpu_buffer_alignment(compiled, segment_device);
            // Router's InnerProduct owns FP32 weights; the two Norm recorders
            // own FP32 constants. Account those products before creating them.
            const auto& router = compiled.weights.at(layer.moe.router_weight);
            GpuResourceRequest request{};
            request.persistent_size = saturating_add_u64(saturating_multiply_u64(router.element_count(), sizeof(float)),
                                                         constant_storage(compiled, {layer.moe.pre_ffn_norm_weight, layer.moe.pre_ffn_norm_bias, layer.attention.pre_attention_norm_weight, layer.attention.pre_attention_norm_bias, layer.moe.router_bias, layer.moe.router_selection_bias}, segment_alignment));
            request.persistent_size = saturating_add_u64(request.persistent_size, saturating_multiply_u64(segment_alignment, 8));
            const uint64_t columns = saturating_add_u64(saturating_multiply_u64(compiled.descriptor.hidden_size, 4),
                                                        saturating_add_u64(layer.moe.experts.size(), Router_vulkan::selected_columns(layer.moe.top_k)));
            request.workspace_size = saturating_multiply_u64(saturating_multiply_u64(default_prefill_rows, columns), sizeof(float));
            if (!resources.check_budget(segment_device, request))
                return Error{ErrorCode::InvalidArgument, "Vulkan resource plan cannot allocate resident graph segment at layer " + std::to_string(layer.layer_id)};
            auto segment = GpuSegment_vulkan::create(compiled, layer);
            if (!segment)
                return Error{ErrorCode::InternalError, "cannot prepare selected Vulkan graph segment at layer " + std::to_string(layer.layer_id)};
            if (!resources.check_allocation(segment_device, request))
                return Error{ErrorCode::InvalidArgument, "Vulkan graph segment exceeds the live device budget"};
            compiled.gpu_segments[index] = std::move(segment);
            resources.commit(segment_device, request);
        }
        if (!compiled.gpu_head && !compiled.gpu_segments.empty() && compiled.gpu_segments.back()
            && GpuSegment_vulkan::supports_head(compiled))
        {
            GpuResourceRequest request{constant_storage(compiled, {compiled.final_norm_weight, compiled.final_norm_bias}, alignment), 0, 0};
            if (!resources.check_budget(device, request))
                return Error{ErrorCode::InvalidArgument, "Vulkan resource plan cannot allocate resident graph head"};
            compiled.gpu_head = GpuSegment_vulkan::create_head(compiled);
            if (!compiled.gpu_head)
                return Error{ErrorCode::InternalError, "cannot prepare selected Vulkan graph head"};
            if (!resources.check_allocation(device, request))
                return Error{ErrorCode::InvalidArgument, "Vulkan graph head exceeds the live device budget"};
            resources.commit(device, request);
        }
    }
    bind_dense_operators(compiled.operators);
    return {};
}

static Result<void> prepare_attn_group_cb(void* userdata)
{
    PrepareAttentionOpContext* ctx = static_cast<PrepareAttentionOpContext*>(userdata);
    CompiledModel& compiled = *ctx->compiled;
    CompiledLayerPlan& layer = *ctx->layer;
    const AttentionKind kind = layer.attention.kind;
    if (kind == AttentionKind::Standard)
        return prepare_attn_ops(compiled, layer);
    if (kind == AttentionKind::GatedDeltaNet)
    {
        prepare_gdn_ops(compiled, layer);
        return support_vulkan_attention(compiled.operators, layer.attention)
                   ? Result<void>{}
                   : Result<void>(Error{ErrorCode::InternalError,
                                        "failed to create the requested Vulkan Gated DeltaNet operator at layer "
                                            + std::to_string(layer.layer_id)});
    }
    if (kind == AttentionKind::Mamba2)
    {
        prepare_mamba2_ops(compiled, layer);
        return support_vulkan_attention(compiled.operators, layer.attention)
                   ? Result<void>{}
                   : Result<void>(Error{ErrorCode::InternalError,
                                        "failed to create the requested Vulkan Mamba2 operator at layer "
                                            + std::to_string(layer.layer_id)});
    }
    Result<void> prepared = prepare_latent_ops(compiled, layer, "", ctx->attention_enabled);
    if (prepared)
        prepare_latent_layer_ops(compiled, layer);
    return prepared;
}

static bool support_attn_group_cb(void* userdata)
{
    PrepareAttentionOpContext* ctx = static_cast<PrepareAttentionOpContext*>(userdata);
    return support_vulkan_attention(ctx->compiled->operators, ctx->layer->attention);
}

static Result<void> prepare_shared_group_cb(void* userdata)
{
    PrepareSharedOpContext* ctx = static_cast<PrepareSharedOpContext*>(userdata);
    return prepare_shared_ops(ctx->compiled->weights, ctx->compiled->operators, ctx->layer->moe,
                              ctx->layer->vulkan_device_index, ctx->compiled->vulkan_runtime,
                              ctx->compiled->opt.optimization_flags);
}

static bool support_shared_group_cb(void* userdata)
{
    PrepareSharedOpContext* ctx = static_cast<PrepareSharedOpContext*>(userdata);
    return support_vulkan_shared_experts(ctx->compiled->operators, ctx->layer->moe);
}

static Result<void> prepare_lm_head_group_cb(void* userdata)
{
    PrepareLmHeadContext* ctx = static_cast<PrepareLmHeadContext*>(userdata);
    CompiledModel& compiled = *ctx->compiled;
    Result<void> prepared = prepare_lm_head_operator(compiled, false,
                                                     bf16_projection_supported(compiled, compiled.weights.at(compiled.lm_head_weight),
                                                                               ctx->alignment, ctx->device));
    if (!prepared)
        return prepared;
    if (compiled.descriptor.hyper_connection_kind == HyperConnectionKind::Sinkhorn
        && compiled.descriptor.final_norm == NormType::RmsNorm && compiled.descriptor.norm_weight_offset == 0.0f
        && !has_flag(compiled.opt.flags, OptionRouterPrediction))
    {
        compiled.operators.at_weight_mutable(compiled.hyper_head_function).layer_head = LayerHead_vulkan::create(compiled.weights.at(compiled.hyper_head_function),
                                                                                                                 compiled.weights.at(compiled.hyper_head_scale),
                                                                                                                 compiled.weights.at(compiled.hyper_head_base),
                                                                                                                 compiled.weights.at(compiled.final_norm_weight),
                                                                                                                 compiled.operators.at_weight(compiled.lm_head_weight),
                                                                                                                 compiled.descriptor.hyper_connection_multiplier,
                                                                                                                 compiled.descriptor.norm_epsilon,
                                                                                                                 compiled.descriptor.hyper_connection_epsilon,
                                                                                                                 ctx->device,
                                                                                                                 compiled.vulkan_runtime,
                                                                                                                 compiled.opt.optimization_flags);
    }
    return {};
}

static bool support_lm_head_group_cb(void* userdata)
{
    PrepareLmHeadContext* ctx = static_cast<PrepareLmHeadContext*>(userdata);
    return uses_vulkan_dense_operator(ctx->compiled->operators.at_weight(ctx->compiled->lm_head_weight));
}

static Result<void> prepare_dense_ffn_group_cb(void* userdata)
{
    PrepareDenseFfnContext* ctx = static_cast<PrepareDenseFfnContext*>(userdata);
    const auto flags = ctx->compiled->opt.optimization_flags;
    auto& ffn = ctx->layer->dense_ffn;
    auto result = prepare_ffn_operators(ctx->compiled->weights, ctx->compiled->operators, ffn,
                                        ctx->layer->vulkan_device_index, ctx->compiled->vulkan_runtime, flags, false);
    if (result && (flags & (OptimizationVulkanPackedFfn | OptimizationVulkanPackedSubmission)))
    {
        const auto& native = ctx->compiled->operators.at(ffn.vulkan_operator).qnk_expert;
        if (native)
            native->create_workspace_plan();
    }
    return result;
}

static bool support_dense_ffn_group_cb(void* userdata)
{
    PrepareDenseFfnContext* ctx = static_cast<PrepareDenseFfnContext*>(userdata);
    return support_vulkan_ffn(ctx->compiled->operators, ctx->layer->dense_ffn);
}

static Result<void> prepare_dense_segment_group_cb(void* userdata)
{
    PrepareDenseSegmentContext* ctx = static_cast<PrepareDenseSegmentContext*>(userdata);
    *ctx->segment = GpuSegment_vulkan::create(*ctx->compiled, *ctx->layer);
    if (!*ctx->segment)
    {
        return Error{ErrorCode::InternalError,
                     "cannot prepare selected dense Vulkan segment at layer " + std::to_string(ctx->layer->layer_id)};
    }
    return {};
}

static bool support_dense_segment_group_cb(void* userdata)
{
    PrepareDenseSegmentContext* ctx = static_cast<PrepareDenseSegmentContext*>(userdata);
    return GpuSegment_vulkan::supports(*ctx->compiled, *ctx->layer);
}

} // namespace moe
} // namespace ncnn
