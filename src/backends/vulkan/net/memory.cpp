#include "backends/vulkan/net/memory.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/expert/backend.h"
#include "backends/vulkan/expert/bank.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/latentattention_vulkan.h"
#include "backends/vulkan/layer/mamba2_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/layer/qsalayout.h"
#include "backends/vulkan/layer/router_vulkan.h"
#include "backends/vulkan/linear/linear.h"
#include "backends/vulkan/net/residual_layer.h"
#include "backends/vulkan/net/segment.h"
#include "backends/vulkan/net/workspaceplan.h"
#include "graph/compiledmodel.h"
#include "graph/compiler.h"
#include "graph/memoryplan.h"
#include "graph/resourceplan.h"
#include "kernels/bfloat16.h"
#include "kernels/qnk.h"
#include "storage/weightstore.h"
#include "ncnn/moe/platform.h"

#include <gpu.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

static uint64_t const_buf_size(std::initializer_list<uint64_t> buffers,
                               uint64_t alignment) noexcept
{
    alignment = std::max<uint64_t>(4, alignment);
    uint64_t size = 0;
    uint64_t remaining = 0;
    for (uint64_t bytes : buffers)
    {
        const uint64_t padding = bytes % alignment == 0 ? 0 : alignment - bytes % alignment;
        bytes = saturating_add_u64(bytes, padding);
        if (bytes > remaining)
        {
            remaining = std::max<uint64_t>(vulkan_weight_block_size, bytes);
            const uint64_t block_padding = remaining % alignment == 0 ? 0 : alignment - remaining % alignment;
            remaining = saturating_add_u64(remaining, block_padding);
            size = saturating_add_u64(size, remaining);
        }
        remaining -= bytes;
    }
    return size;
}

// Recurrent mixers (Gated DeltaNet and Mamba2) share the convolution and
// recurrent state shapes; only their kernel formulas differ.
static uint64_t recurrent_state_size(const CompiledModel& compiled,
                                     const AttentionBlockPlan& attention, uint64_t alignment) noexcept
{
    const uint64_t convolution = saturating_multiply_u64(saturating_multiply_u64(mamba2_plan_size(attention).conv, attention.convolution_kernel_size), sizeof(float));
    const uint64_t recurrent = saturating_multiply_u64(saturating_multiply_u64(attention.head_count, attention.head_dimension),
                                                       static_cast<uint64_t>(attention.value_head_dimension) * sizeof(float));
    // Cached decode keeps the live state and an initial transaction copy.
    return saturating_multiply_u64(saturating_add_u64(align_page_size(convolution, alignment), align_page_size(recurrent, alignment)),
                                   static_cast<uint64_t>(std::max(1u, compiled.opt.num_concurrent_sessions)) * 2);
}

static uint64_t attn_init_size(const CompiledModel& compiled,
                               const AttentionBlockPlan& attention,
                               uint32_t device_index,
                               uint32_t context_tokens = 0,
                               uint32_t prefill_rows = default_prefill_rows) noexcept
{
    const uint64_t key_columns = saturating_multiply_u64(attention.kv_head_count,
                                                         attention.head_dimension);
    uint64_t required_tokens = std::max<uint64_t>(1, context_tokens == 0 ? default_prefill_rows : context_tokens);
    if (attention.sliding_window != 0)
        required_tokens = std::min<uint64_t>(required_tokens,
                                             saturating_add_u64(attention.sliding_window, prefill_rows));
    if (has_flag(attention.flags, AttentionBlockSink))
        required_tokens = saturating_add_u64(required_tokens, 1);
    const uint64_t capacity = kv_capacity(attention.sliding_window != 0, required_tokens);
    if (capacity == UINT64_MAX)
        return UINT64_MAX;
    const DType kv_dtype = kv_device_dtype(attention.kv_cache_dtype, device_index);
    const uint64_t element_size = vulkan_kv_size(kv_dtype, device_index);
    if (element_size == UINT64_MAX)
        return UINT64_MAX;
    // Sliding-window caches keep a second contiguous copy of each row; plain
    // contexts keep one K and one V row.
    const uint64_t ring = saturating_multiply_u64(saturating_multiply_u64(capacity,
                                                                          key_columns),
                                                  element_size * (attention.sliding_window != 0 ? 4 : 2));
    return saturating_multiply_u64(ring,
                                   std::max(1u, compiled.opt.num_concurrent_sessions));
}

static bool get_qsa_layout(const CompiledModel& compiled, const AttentionBlockPlan& attention,
                           uint64_t tokens, QsaCacheLayout& layout) noexcept
{
    uint32_t max_range = UINT32_MAX;
    if (attention.vulkan_attention_operator != invalid_compiled_operator_handle)
    {
        const auto& op = compiled.operators.at(attention.vulkan_attention_operator).qsa_attention;
        if (op)
            max_range = op->context()->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    }
    return layout.init(attention, tokens, max_range);
}

static uint64_t attention_session_state_size(const CompiledModel& compiled,
                                             const AttentionBlockPlan& attention,
                                             uint32_t device_index,
                                             uint32_t context_tokens = 0,
                                             uint32_t prefill_rows = default_prefill_rows) noexcept
{
    const uint64_t sessions = std::max(1u, compiled.opt.num_concurrent_sessions);
    if (attention.kind == AttentionKind::GatedDeltaNet || attention.kind == AttentionKind::Mamba2)
        return recurrent_state_size(compiled, attention, gpu_buffer_alignment(compiled, device_index)) / sessions;
    if (attention.kind == AttentionKind::Standard)
    {
        if (has_flag(attention.flags, AttentionBlockQsa))
        {
            QsaCacheLayout layout;
            const uint64_t tokens = context_tokens == 0 ? default_prefill_rows : context_tokens;
            return get_qsa_layout(compiled, attention, tokens, layout) ? layout.bytes() : UINT64_MAX;
        }
        // The planner sizes contiguous K/V from context_tokens and the runtime
        // allocates it once from the KV pool. Reserving the same bytes as
        // session state would back a second copy of the cache.
        if (attention.sliding_window == 0)
            return 0;
        const uint64_t state = attn_init_size(compiled, attention, device_index,
                                              context_tokens, prefill_rows);
        return state == UINT64_MAX ? UINT64_MAX : state / sessions;
    }
    if (attention.kind != AttentionKind::MultiHeadLatent)
        return 0;
    if (has_flag(attention.flags, AttentionBlockLatentValue))
    {
        // Expanded-value MLA grows a linear latent cache; plan for the
        // requested context (or the default prefill chunk) plus growth copy.
        const uint64_t tokens = context_tokens == 0 ? default_prefill_rows : context_tokens;
        uint64_t capacity = 128;
        while (capacity < tokens)
            capacity = saturating_multiply_u64(capacity, 2);
        const uint64_t elements = saturating_multiply_u64(capacity, attention.head_dimension);
        if (capacity == UINT64_MAX || elements == UINT64_MAX)
            return UINT64_MAX;
        return saturating_multiply_u64(elements, sizeof(float) * 2);
    }
    const uint64_t window = saturating_multiply_u64(attention.sliding_window, attention.head_dimension);
    uint64_t elements = window;
    if (attention.compression_ratio != 0)
    {
        const uint64_t ratio = attention.compression_ratio;
        const uint64_t tokens = context_tokens == 0 ? default_prefill_rows : context_tokens;
        const uint64_t required_chunks = (tokens + ratio - 1) / ratio;
        uint64_t chunks = 32;
        while (chunks < required_chunks)
            chunks = saturating_multiply_u64(chunks, 2);
        const uint64_t dimension = saturating_add_u64(attention.head_dimension,
                                                      ratio == 4 ? attention.index_head_dimension : 0);
        // A ratio-four compressor retains two pending banks and a previous
        // bank, each with values and scores. Other ratios retain one bank.
        const uint64_t compressor = saturating_multiply_u64(ratio, ratio == 4 ? 6 : 2);
        elements = saturating_add_u64(elements, saturating_multiply_u64(chunks + compressor, dimension));
    }
    // Cache growth/transaction publication keeps the old and new state alive.
    return saturating_multiply_u64(elements, sizeof(float) * 2);
}

static GpuResourceSnapshot live_gpu_resources(const CompiledModel& compiled, uint32_t device_index)
{
    GpuResourceSnapshot snapshot{device_index, 0, 0};
    auto context = VulkanContext::acquire(device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
    if (context)
    {
        snapshot.heap_budget = static_cast<uint64_t>(context->device()->get_heap_budget()) * 1024 * 1024;
        snapshot.heap_usage = static_cast<uint64_t>(context->device()->get_heap_usage()) * 1024 * 1024;
    }
    return snapshot;
}

static uint32_t graph_node_device(const CompiledModel& model, const Net& graph,
                                  const Layer& node)
{
    return node.plan_index < graph.layer_plans.size()
               ? graph.layer_plans[node.plan_index].vulkan_device_index
               : model.opt.vulkan_device_index;
}

static bool has_resident_chain(const CompiledModel& model, const Net& graph)
{
    return &graph == &model.net && !graph.layer_plans.empty() && model.submission_rows() != 0;
}

static bool has_expert_banks(const CompiledModel& model, const Net& graph)
{
    return has_resident_chain(model, graph) && model.resident_bank_layers != 0
           && model.gpu_expert_bank_plans.size() == graph.layer_plans.size();
}

static uint64_t graph_tensor_elements(const CompiledModel& model, const Net& graph,
                                      const Blob& tensor, uint32_t rows, uint32_t logits_rows)
{
    const Layer& producer = graph.layers[tensor.producer];
    // Full-bank recording folds routed aggregation and the following Combine
    // into one output. The ExpertGroup tensor is not materialized there.
    if (tensor.lifetime != BlobLifetime::Activation)
        return 0;
    if (producer.kind == LayerKind::ExpertGroup && has_expert_banks(model, graph))
        return 0;
    uint64_t elements = 1;
    for (size_t dimension = 0; dimension < tensor.shape.size(); ++dimension)
    {
        const uint64_t extent = dimension == 0 && tensor.shape[dimension] == 0
                                    ? (producer.kind == LayerKind::LmHead ? logits_rows : rows)
                                    : tensor.shape[dimension];
        elements = saturating_multiply_u64(elements, extent);
    }
    if (producer.kind == LayerKind::ExpertGroup && producer.plan_index < graph.layer_plans.size())
        elements = saturating_multiply_u64(elements, graph.layer_plans[producer.plan_index].moe.top_k);
    if (model.descriptor.hyper_connection_kind != HyperConnectionKind::None
        && (producer.kind == LayerKind::TokenEmbedding || producer.kind == LayerKind::Attention
            || producer.kind == LayerKind::Combine || producer.kind == LayerKind::DenseFfn))
        elements = saturating_multiply_u64(elements, model.descriptor.hyper_connection_multiplier);
    return elements;
}

static Result<void> append_graph_buffer(std::vector<GraphMemoryBuffer>& buffers, uint32_t device,
                                        uint64_t elements, uint64_t alignment, uint32_t first, uint32_t last,
                                        uint64_t element_size = sizeof(float))
{
    if (elements == 0)
        return {};
    // Independent requests may each open a page. Never rely on packing
    // across operators to make admission succeed. Internal packed views
    // are priced once through their parent, with the shader layout intact.
    const uint64_t bytes = align_page_size(saturating_multiply_u64(elements, element_size), alignment);
    if (bytes == UINT64_MAX || buffers.size() >= UINT32_MAX)
        return Error{ErrorCode::InvalidArgument, "Vulkan graph memory shape exceeds the allocation range"};
    buffers.push_back({static_cast<uint32_t>(buffers.size()), device, bytes, alignment, first, last});
    return {};
}

static uint64_t proj_columns(const CompiledModel& model, TensorHandle weight)
{
    if (weight == invalid_tensor_handle)
        return 0;
    const TensorData& matrix = model.weights.at(weight);
    return matrix.shape.size() == 2 ? matrix.shape[1] : 0;
}

static bool graph_has_gpu_segment(const CompiledModel& model, const Net& graph, size_t index)
{
    return &graph == &model.net && index < model.gpu_segments.size() && model.gpu_segments[index];
}

uint64_t gpu_buffer_alignment(const CompiledModel& compiled,
                              uint32_t device_index)
{
    auto context = VulkanContext::acquire(device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
    if (context)
        return std::max<uint64_t>(4, context->device()->info.buffer_offset_alignment());
    return 0;
}

bool bf16_projection_supported(const CompiledModel& compiled,
                               const TensorData& matrix,
                               uint64_t alignment,
                               uint32_t device_index)
{
    if (Bfloat16Linear_vulkan::storage_bytes(matrix, alignment) == 0)
        return false;
    auto context = VulkanContext::acquire(device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
    if (!context || context->device()->info.subgroup_size() != 32)
        return false;
    const uint64_t bytes = (matrix.element_count() + 1) / 2 * sizeof(uint32_t);
    return bytes <= context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange;
}

// INT8 dense matrices execute as an owned BF16 device expansion, so their
// single-binding payload needs the same 32-wide subgroup and storage-buffer
// range limits as native BF16 weights.
NCNN_MOE_NODISCARD static bool int8_projection_supported(const CompiledModel& compiled,
                                                         const TensorData& matrix,
                                                         uint64_t alignment,
                                                         uint32_t device_index)
{
    if (Bfloat16Linear_vulkan::int8_storage_bytes(matrix, alignment) == 0)
        return false;
    auto context = VulkanContext::acquire(device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
    if (!context || context->device()->info.subgroup_size() != 32)
        return false;
    const uint64_t bytes = (matrix.element_count() + 1) / 2 * sizeof(uint32_t);
    return bytes <= context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange;
}

uint64_t bf16_fused_storage_size(const CompiledModel& compiled,
                                 std::initializer_list<TensorHandle> handles,
                                 uint64_t alignment,
                                 uint32_t device_index) noexcept
{
    uint64_t rows = 0;
    uint32_t columns = 0;
    for (TensorHandle handle : handles)
    {
        if (handle == invalid_tensor_handle)
            continue;
        const TensorData& tensor = compiled.weights.at(handle);
        if (tensor.dtype != DType::BFloat16 || tensor.shape.size() != 2
            || (columns != 0 && columns != tensor.shape[1]))
            return 0;
        columns = tensor.shape[1];
        rows += tensor.shape[0];
    }
    if (rows > std::numeric_limits<uint32_t>::max())
        return 0;
    TensorData fused;
    fused.dtype = DType::BFloat16;
    fused.shape = {static_cast<uint32_t>(rows), columns};
    if (!bf16_projection_supported(compiled, fused, alignment, device_index))
        return 0;
    return Bfloat16Linear_vulkan::storage_bytes(fused, alignment);
}

uint64_t projection_storage(const CompiledModel& model, TensorHandle weight,
                            uint64_t alignment, uint32_t device, TensorHandle bias)
{
    return weight == invalid_tensor_handle ? 0
                                           : dense_weight_size(model, model.weights.at(weight), alignment, device,
                                                               bias != invalid_tensor_handle);
}

uint64_t constant_storage(const CompiledModel& model, std::initializer_list<TensorHandle> handles,
                          uint64_t alignment)
{
    uint64_t bytes = 0;
    for (TensorHandle handle : handles)
        if (handle != invalid_tensor_handle)
            bytes = saturating_add_u64(bytes, saturating_multiply_u64(model.weights.at(handle).element_count(), sizeof(float)));
    return bytes == 0 ? 0 : const_buf_size({bytes}, alignment);
}

bool uses_vulkan_dense_operator(const CompiledOperator& executable) noexcept
{
    return executable.has_dense();
}

bool attention_vulkan_supported(const CompiledOperatorTable& operators,
                                const AttentionBlockPlan& attention) noexcept
{
    if (attention.kind == AttentionKind::GatedDeltaNet)
    {
        // Recurrent attention needs its dedicated Vulkan operator, not just Vulkan projections.
        if (attention.gated_delta_vulkan_operator == invalid_compiled_operator_handle)
            return false;
        return static_cast<bool>(operators.at(attention.gated_delta_vulkan_operator).gated_delta);
    }
    if (attention.kind == AttentionKind::Mamba2)
    {
        if (attention.mamba_vulkan_operator == invalid_compiled_operator_handle)
            return false;
        return static_cast<bool>(operators.at(attention.mamba_vulkan_operator).mamba2);
    }
    if (attention.kind != AttentionKind::Standard
        && attention.kind != AttentionKind::MultiHeadLatent)
    {
        return false;
    }

    if (attention.kind == AttentionKind::Standard)
    {
        // Projections alone still leave normalization, RoPE, KV append, and
        // SDPA on the CPU; admit only the complete attention operator.
        return attention.vulkan_attention_operator != invalid_compiled_operator_handle
               && (operators.at(attention.vulkan_attention_operator).attention
                   || operators.at(attention.vulkan_attention_operator).qsa_attention);
    }

    // Segmented MLA does not need the optional complete command recorder, but
    // its Attention core and every projection must be executable on the GPU.
    if (!operators.at_weight(attention.query_a_weight).latent_attention)
        return false;
    const TensorHandle dense_handles[] = {
        attention.query_a_weight,
        attention.query_b_weight,
        attention.key_value_weight,
        attention.output_a_weight,
        attention.output_b_weight,
    };
    for (TensorHandle handle : dense_handles)
    {
        if (handle == invalid_tensor_handle || !uses_vulkan_dense_operator(operators.at_weight(handle)))
            return false;
    }
    if (has_flag(attention.flags, AttentionBlockLatentValue)
        && (attention.query_b_absorbed_weight == invalid_tensor_handle
            || !uses_vulkan_dense_operator(operators.at_weight(attention.query_b_absorbed_weight))
            || attention.output_gate_weight == invalid_tensor_handle
            || !uses_vulkan_dense_operator(operators.at_weight(attention.output_gate_weight))))
        return false;
    if (attention.compression_ratio != 0)
        for (TensorHandle handle : {attention.compressor_key_value_weight, attention.compressor_gate_weight})
            if (handle == invalid_tensor_handle || !uses_vulkan_dense_operator(operators.at_weight(handle)))
                return false;
    if (attention.compression_ratio == 4)
        for (TensorHandle handle : {attention.indexer_compressor_key_value_weight, attention.indexer_compressor_gate_weight,
                                    attention.indexer_query_weight, attention.indexer_weights_weight})
            if (handle == invalid_tensor_handle || !uses_vulkan_dense_operator(operators.at_weight(handle)))
                return false;
    return true;
}

bool attn_bf16_fusion(const CompiledModel& compiled,
                      const AttentionBlockPlan& attention,
                      uint64_t alignment,
                      uint32_t device_index)
{
    const bool output_gate = has_flag(attention.flags, AttentionBlockOutputGate);
    if (output_gate && (attention.query_bias != invalid_tensor_handle || attention.key_bias != invalid_tensor_handle || attention.value_bias != invalid_tensor_handle))
        return false;
    uint64_t rows = 0;
    uint32_t columns = 0;
    // INT8 dense projections execute through BF16-expanded device copies, so
    // they share the fused recording contract with native BF16 weights.
    bool int8_projection = false;
    bool has_projection = false;
    for (TensorHandle handle : {attention.query_weight, attention.key_weight, attention.value_weight,
                                output_gate ? attention.output_gate_weight : invalid_tensor_handle})
    {
        if (handle == invalid_tensor_handle)
            continue;
        const TensorData& matrix = compiled.weights.at(handle);
        if (matrix.shape.size() != 2
            || (matrix.dtype != DType::BFloat16 && matrix.dtype != DType::Int8)
            || (columns != 0 && columns != matrix.shape[1]))
            return false;
        if (has_projection && int8_projection != (matrix.dtype == DType::Int8))
            return false;
        int8_projection = matrix.dtype == DType::Int8;
        has_projection = true;
        columns = matrix.shape[1];
        rows += matrix.shape[0];
    }
    if (rows == 0 || rows > std::numeric_limits<uint32_t>::max() || columns == 0)
        return false;
    const TensorData& output_weight = compiled.weights.at(attention.output_weight);
    if (output_weight.shape.size() != 2 || output_weight.shape[1] != columns)
        return false;

    if (int8_projection)
    {
        auto context = VulkanContext::acquire(device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
        if (!context || context->device()->info.subgroup_size() != 32)
            return false;
        // The real device copy is allocated at the buffer-offset alignment, not
        // at the coarse alignment callers use for capability probes.
        const uint64_t device_alignment = std::max<uint64_t>(4, context->device()->info.buffer_offset_alignment());
        if (!int8_projection_supported(compiled, output_weight, device_alignment, device_index))
            return false;
        const uint64_t fused_bytes = static_cast<uint64_t>(rows) * columns / 2 * sizeof(uint32_t);
        return Bfloat16Linear_vulkan::shape_storage_bytes(static_cast<uint32_t>(rows), columns, device_alignment) != 0
               && fused_bytes <= context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    }

    TensorData fused;
    fused.dtype = DType::BFloat16;
    fused.shape = {static_cast<uint32_t>(rows), columns};
    return bf16_projection_supported(compiled, fused, alignment, device_index)
           && bf16_projection_supported(compiled, output_weight, alignment, device_index);
}

bool attn_needs_native(const CompiledModel& compiled,
                       const AttentionBlockPlan& attention,
                       uint32_t device_index)
{
    if (attention.kind != AttentionKind::Standard
        || has_flag(attention.flags, AttentionBlockQsa)
        || has_flag(attention.flags, AttentionBlockExternalResidual))
    {
        return false;
    }

    const TensorHandle projection_handles[] = {
        attention.query_weight,
        attention.key_weight,
        attention.value_weight,
        attention.output_weight,
        attention.output_gate_weight,
    };
    bool has_native_quantized_projection = false;
    bool all_compact = true;
    DType compact_dtype = DType::Float32;
    bool has_compact_projection = false;
    for (TensorHandle handle : projection_handles)
    {
        if (handle == invalid_tensor_handle)
            continue;
        const DType dtype = compiled.weights.at(handle).dtype;
        has_native_quantized_projection = has_native_quantized_projection
                                          || dtype == DType::Int4
                                          || dtype == DType::Float8E4M3
                                          || dtype == DType::MxFp4
                                          || is_qnk_dtype(dtype);
        if (dtype != DType::BFloat16 && dtype != DType::Int8)
        {
            all_compact = false;
            continue;
        }
        // The fused compact path records one operator family, so mixed BF16 and
        // INT8 projections are not a candidate.
        all_compact = all_compact && (!has_compact_projection || compact_dtype == dtype);
        compact_dtype = dtype;
        has_compact_projection = true;
    }

    const bool has_query_key_norm = has_flag(attention.flags, AttentionBlockQueryKeyNorm);
    const bool has_output_gate = has_flag(attention.flags, AttentionBlockOutputGate);
    // Preserve the established fused BF16 implementation for the paired
    // QK-norm/output-gate form; the native QnK operator covers independent
    // flags and partial RoPE for quantized, BF16, and FP32 projections.
    // INT8 projections join the fused compact implementation through their
    // BF16-expanded device copies.
    const bool legacy_bfloat16_qk_gate = has_query_key_norm && has_output_gate && all_compact
                                         && attn_bf16_fusion(compiled, attention, 4, device_index);
    const bool generalized_semantics = ((has_query_key_norm || has_output_gate)
                                        && !legacy_bfloat16_qk_gate)
                                       || ((attention.rope_head_dimension != 0
                                            && attention.rope_head_dimension != attention.head_dimension)
                                           && !legacy_bfloat16_qk_gate)
                                       || (attention.norm_weight_offset != 0.0f
                                           && !legacy_bfloat16_qk_gate)
                                       || (attention.sliding_window != 0
                                           && !has_flag(attention.flags, AttentionBlockSink))
                                       || has_flag(attention.flags, AttentionBlockValueNorm | AttentionBlockPostNorm);
    return has_native_quantized_projection || generalized_semantics;
}

bool attn_native(const CompiledModel& compiled,
                 const AttentionBlockPlan& attention) noexcept
{
    const TensorHandle projection_handles[] = {
        attention.query_weight,
        attention.key_weight,
        attention.value_weight,
        attention.output_weight,
        attention.output_gate_weight,
    };
    for (TensorHandle handle : projection_handles)
    {
        if (handle == invalid_tensor_handle)
            continue;
        const DType dtype = compiled.weights.at(handle).dtype;
        if (dtype != DType::Int4 && dtype != DType::MxFp4 && !is_qnk_dtype(dtype)
            && dtype != DType::BFloat16 && dtype != DType::Float32
            && dtype != DType::Float8E4M3)
        {
            return false;
        }
    }
    return true;
}

AttentionConfig_vulkan attn_vk_config(const CompiledModel& compiled,
                                      const AttentionBlockPlan& plan,
                                      uint32_t device_index)
{
    AttentionConfig_vulkan config;
    config.hidden_size = compiled.descriptor.hidden_size;
    config.head_count = plan.head_count;
    config.kv_head_count = plan.kv_head_count;
    config.head_dimension = plan.head_dimension;
    config.rope_head_dimension = plan.rope_head_dimension;
    config.sliding_window = plan.sliding_window;
    config.initial_context_length = plan.initial_context_length;
    config.norm_epsilon = plan.norm_epsilon;
    config.norm_weight_offset = plan.norm_weight_offset;
    config.rope_theta = plan.rope_theta;
    config.rope_scaling_factor = plan.rope_scaling_factor;
    config.rope_ntk_alpha = plan.rope_ntk_alpha;
    config.rope_ntk_beta = plan.rope_ntk_beta;
    config.attn_scale = plan.attn_scale > 0.0f
                            ? plan.attn_scale
                            : 1.0f / std::sqrt(static_cast<float>(plan.head_dimension));
    config.rope_active = plan.rope_active;
    config.activation_dtype = compiled.descriptor.activation_dtype;
    config.kv_cache_dtype = plan.kv_cache_dtype;
    config.has_norm_bias = plan.pre_attention_norm_bias != invalid_tensor_handle;
    config.kv_dtype = kv_device_dtype(plan.kv_cache_dtype, device_index);
    config.optimization_flags = compiled.opt.optimization_flags;
    if (has_flag(plan.flags, AttentionBlockSink))
        config.flags |= AttentionSink;
    if (has_flag(plan.flags, AttentionBlockQueryKeyNorm))
        config.flags |= AttentionQueryKeyNorm;
    if (has_flag(plan.flags, AttentionBlockValueNorm))
        config.flags |= AttentionValueNorm;
    if (has_flag(plan.flags, AttentionBlockPostNorm))
        config.flags |= AttentionPostNorm;
    if (has_flag(plan.flags, AttentionBlockOutputGate))
        config.flags |= AttentionOutputGate;
    if (has_flag(plan.flags, AttentionBlockNoRope))
        config.flags |= AttentionNoRope;
    return config;
}

uint64_t dense_weight_size(const CompiledModel& compiled,
                           const TensorData& matrix,
                           uint64_t alignment,
                           uint32_t device_index,
                           bool has_bias) noexcept
{
    if (matrix.dtype == DType::Int8)
    {
        // The device copy is an owned BF16 expansion of the host INT8 payload.
        // Report 0 when the single expanded binding cannot be created, so the
        // planner keeps the layer on the CPU instead of admitting an impossible
        // device product.
        if (!int8_projection_supported(compiled, matrix, alignment, device_index))
            return 0;
        return Bfloat16Linear_vulkan::int8_storage_bytes(matrix, alignment);
    }
    if (matrix.dtype == DType::Int4 || matrix.dtype == DType::MxFp4 || is_qnk_dtype(matrix.dtype))
    {
        if (is_qnk_dtype(matrix.dtype) && !has_flag(compiled.opt.optimization_flags, OptimizationVulkanQnK))
            return 0;
        return QnkLinear_vulkan::projection_storage_bytes(matrix, alignment);
    }
    if (matrix.dtype == DType::Float8E4M3)
    {
        auto context = VulkanContext::acquire(device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
        if (!context || matrix.shape.size() != 2 || matrix.shape[1] % 128 != 0)
            return 0;
        const uint64_t payload = matrix.element_count();
        const uint64_t scales = saturating_multiply_u64(matrix.quantization_scales.size(), sizeof(float));
        const uint64_t bias = saturating_multiply_u64(matrix.shape[0], sizeof(float));
        const uint64_t limit = context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange;
        if (payload > limit || scales > limit || bias > limit)
            return 0;
        const uint64_t padding = saturating_multiply_u64(std::max<uint64_t>(4, alignment), 3);
        return saturating_add_u64(saturating_add_u64(payload, scales), saturating_add_u64(bias, padding));
    }
    if (bf16_projection_supported(compiled, matrix, alignment, device_index))
        return Bfloat16Linear_vulkan::storage_bytes(matrix, alignment);
    if (matrix.shape.size() != 2 || matrix.shape[0] == 0 || matrix.shape[1] == 0
        || (matrix.dtype != DType::BFloat16 && matrix.dtype != DType::Float32)
        || matrix.element_count() > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        return 0;
    auto context = VulkanContext::acquire(device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags);
    const uint64_t bytes = matrix.element_count() * sizeof(float);
    const uint64_t bias_bytes = has_bias ? static_cast<uint64_t>(matrix.shape[0]) * sizeof(float) : 0;
    if (!context || bytes > context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange
        || bias_bytes > context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange)
        return 0;
    alignment = std::max<uint64_t>(4, alignment);
    const uint64_t padding = bytes % alignment == 0 ? 0 : alignment - bytes % alignment;
    // Generic InnerProduct stores FP32 and owns the default 8 MiB allocator.
    uint64_t size = std::max<uint64_t>(UINT64_C(8) * 1024 * 1024, saturating_add_u64(bytes, padding));
    if (has_bias)
    {
        const uint64_t bias_padding = bias_bytes % alignment == 0 ? 0 : alignment - bias_bytes % alignment;
        size = saturating_add_u64(size, std::max<uint64_t>(UINT64_C(8) * 1024 * 1024, saturating_add_u64(bias_bytes, bias_padding)));
    }
    return size;
}

uint64_t attn_vk_size(const CompiledModel& compiled,
                      const CompiledLayerPlan& layer,
                      uint64_t alignment,
                      uint32_t device_index) noexcept
{
    const AttentionBlockPlan& attention = layer.attention;
    uint64_t input = 0;
    uint64_t constants = 0;
    uint64_t state = 0;
    if (attention.kind == AttentionKind::Standard)
    {
        if (attn_needs_native(compiled, attention, device_index))
        {
            if (!attn_native(compiled, attention))
                return 0;
            const TensorHandle weights[] = {
                attention.query_weight,
                attention.key_weight,
                attention.value_weight,
                attention.output_weight,
                attention.output_gate_weight,
            };
            for (TensorHandle handle : weights)
            {
                if (handle == invalid_tensor_handle)
                    continue;
                const TensorData& matrix = compiled.weights.at(handle);
                const uint64_t projection = matrix.dtype == DType::Float8E4M3
                                                ? const_buf_size({matrix.element_count(),
                                                                  matrix.quantization_scales.size() * sizeof(float),
                                                                  static_cast<uint64_t>(matrix.shape[0]) * sizeof(float)},
                                                                 alignment)
                                                : QnkLinear_vulkan::projection_storage_bytes(matrix, alignment);
                if (projection == 0)
                    return 0;
                input = saturating_add_u64(input, projection);
                // One-row decode keeps a second, block-quantized copy of every
                // attention projection resident.
                if (is_qnk_dtype(matrix.qnk_dtype))
                {
                    const TensorData shadow = qnk_view(matrix);
                    input = saturating_add_u64(input,
                                               QnkLinear_vulkan::projection_storage_bytes(shadow, alignment));
                }
            }
            const uint64_t hidden_bytes = static_cast<uint64_t>(compiled.descriptor.hidden_size) * sizeof(float);
            constants = const_buf_size({hidden_bytes,
                                        static_cast<uint64_t>(attention.head_dimension) * sizeof(float),
                                        static_cast<uint64_t>(attention.head_dimension) * sizeof(float),
                                        static_cast<uint64_t>(attention.head_dimension / 2) * sizeof(float),
                                        static_cast<uint64_t>(attention.head_count) * sizeof(float)},
                                       alignment);
            if (has_flag(attention.flags, AttentionBlockPostNorm))
                constants = saturating_add_u64(constants, const_buf_size({hidden_bytes}, alignment));
            state = attn_init_size(compiled, attention, device_index);
            return saturating_add_u64(saturating_add_u64(input, constants), state);
        }
        state = attn_init_size(compiled, attention, device_index);
        const bool bfloat16 = attn_bf16_fusion(compiled, attention, alignment, device_index);
        TensorData fused;
        fused.dtype = bfloat16 ? DType::BFloat16 : DType::Float32;
        uint64_t rows = 0;
        uint32_t columns = 0;
        for (TensorHandle handle : {attention.query_weight, attention.key_weight, attention.value_weight,
                                    has_flag(attention.flags, AttentionBlockOutputGate) ? attention.output_gate_weight : invalid_tensor_handle})
        {
            if (handle == invalid_tensor_handle)
                continue;
            const TensorData& matrix = compiled.weights.at(handle);
            if (matrix.shape.size() != 2 || (columns != 0 && columns != matrix.shape[1]))
                return 0;
            rows += matrix.shape[0];
            columns = matrix.shape[1];
        }
        if (rows > std::numeric_limits<uint32_t>::max())
            return 0;
        fused.shape = {static_cast<uint32_t>(rows), columns};
        const bool input_bias = attention.query_bias != invalid_tensor_handle || attention.key_bias != invalid_tensor_handle
                                || attention.value_bias != invalid_tensor_handle;
        input = dense_weight_size(compiled, fused, alignment, device_index, input_bias);
        // Generic InnerProduct expands even BF16 source weights to FP32;
        // estimate the prepared representation rather than the source dtype.
        TensorData output;
        output.dtype = fused.dtype;
        output.shape = compiled.weights.at(attention.output_weight).shape;
        const uint64_t output_size = dense_weight_size(compiled, output, alignment, device_index,
                                                       attention.output_bias != invalid_tensor_handle);
        if (input == 0 || output_size == 0)
            return 0;
        constants = const_buf_size({static_cast<uint64_t>(compiled.descriptor.hidden_size) * sizeof(float),
                                    static_cast<uint64_t>(attention.head_dimension) * sizeof(float),
                                    static_cast<uint64_t>(attention.head_dimension) * sizeof(float),
                                    static_cast<uint64_t>(attention.head_dimension / 2) * sizeof(float),
                                    static_cast<uint64_t>(attention.head_count) * sizeof(float)},
                                   alignment);
        return saturating_add_u64(saturating_add_u64(input, output_size), saturating_add_u64(constants, state));
    }
    else if (attention.kind == AttentionKind::GatedDeltaNet)
    {
        input = bf16_fused_storage_size(compiled,
                                        {attention.delta_qkv_weight, attention.delta_z_weight, attention.delta_beta_weight, attention.delta_alpha_weight}, alignment, device_index);
        const uint64_t convolution = compiled.weights.at(attention.delta_convolution_weight).element_count() * sizeof(float);
        constants = const_buf_size({convolution,
                                    static_cast<uint64_t>(attention.head_count) * sizeof(float),
                                    static_cast<uint64_t>(attention.head_count) * sizeof(float),
                                    static_cast<uint64_t>(attention.value_head_dimension) * sizeof(float)},
                                   alignment);
        state = recurrent_state_size(compiled, attention, alignment);
    }
    else if (attention.kind == AttentionKind::Mamba2)
    {
        const TensorData& in_weight = compiled.weights.at(attention.mamba_in_proj_weight);
        const TensorData& out_weight = compiled.weights.at(attention.output_weight);
        input = dense_weight_size(compiled, in_weight, alignment, device_index, false);
        const uint64_t out_size = dense_weight_size(compiled, out_weight, alignment, device_index, false);
        if (input == 0 || out_size == 0)
            return 0;
        const Mamba2PlanSize mamba = mamba2_plan_size(attention);
        constants = const_buf_size({saturating_multiply_u64(mamba.conv, attention.convolution_kernel_size) * sizeof(float),
                                    mamba.conv * sizeof(float),
                                    static_cast<uint64_t>(attention.head_count) * sizeof(float),
                                    static_cast<uint64_t>(attention.head_count) * sizeof(float),
                                    static_cast<uint64_t>(attention.head_count) * sizeof(float),
                                    mamba.inner * sizeof(float)},
                                   alignment);
        state = recurrent_state_size(compiled, attention, alignment);
        return saturating_add_u64(saturating_add_u64(input, out_size), saturating_add_u64(constants, state));
    }
    else
        return 0;
    const TensorData& output_weight = compiled.weights.at(attention.output_weight);
    const uint64_t output = bf16_projection_supported(compiled, output_weight, alignment, device_index)
                                ? Bfloat16Linear_vulkan::storage_bytes(output_weight, alignment)
                                : 0;
    if (input == 0 || output == 0)
    {
        if (attention.kind != AttentionKind::Standard)
            return 0;
        uint64_t projections = 0;
        const TensorHandle weights[] = {attention.query_weight, attention.key_weight, attention.value_weight,
                                        attention.output_weight, attention.output_gate_weight};
        const TensorHandle biases[] = {attention.query_bias, attention.key_bias, attention.value_bias,
                                       attention.output_bias, invalid_tensor_handle};
        for (size_t i = 0; i < 5; ++i)
        {
            if (weights[i] == invalid_tensor_handle)
                continue;
            const uint64_t size = dense_weight_size(compiled, compiled.weights.at(weights[i]), alignment, device_index,
                                                    biases[i] != invalid_tensor_handle);
            if (size == 0)
                return 0;
            projections = saturating_add_u64(projections, size);
        }
        return saturating_add_u64(projections, saturating_add_u64(constants, state));
    }
    return saturating_add_u64(saturating_add_u64(input, output), saturating_add_u64(constants, state));
}

uint64_t dense_pending_size(const CompiledModel& compiled,
                            uint32_t device_index) noexcept
{
    uint64_t size = 0;
    for (const Net* graph : {&compiled.net, &compiled.speculative.net})
    {
        for (const CompiledLayerPlan& layer : graph->layer_plans)
        {
            if (layer.vulkan_device_index == device_index
                && attention_vulkan_supported(compiled.operators, layer.attention))
                size = saturating_add_u64(size, attention_session_state_size(compiled, layer.attention, device_index));
        }
    }
    return saturating_multiply_u64(size, std::max(1u, compiled.opt.num_concurrent_sessions));
}

GpuResourceRequest gated_residual_resources(const CompiledModel& compiled, uint32_t device_index) noexcept
{
    const auto& descriptor = compiled.descriptor;
    const uint64_t hidden = descriptor.hidden_size;
    const uint64_t copies = descriptor.hyper_connection_multiplier;
    const uint64_t expanded = saturating_multiply_u64(hidden, copies);
    const uint64_t rank = descriptor.hyper_connection_low_rank;
    const uint64_t rows = std::max<uint64_t>(1, default_prefill_rows);

    uint64_t peak_layer_elements = 0;
    uint64_t persistent_states = 0;
    uint64_t peak_initial_state = 0;
    const auto accumulate_layer = [&](const CompiledLayerPlan& layer) {
        if (layer.vulkan_device_index != device_index)
            return;
        const auto& attention = layer.attention;
        // Both GatedResidual pre calls retain normalized/mixed/projected/
        // activated buffers until submission completes: 4E + 4R + 2H + 4M.
        uint64_t elements = saturating_add_u64(saturating_multiply_u64(expanded, 4),
                                               saturating_add_u64(saturating_multiply_u64(rank, 4),
                                                                  saturating_add_u64(saturating_multiply_u64(hidden, 2), saturating_multiply_u64(copies, 4))));
        // Previous combine outputs/residual, the original and device-cloned
        // layer input, this layer's residual, and retained normalized/injection
        // vectors overlap until the command completes.
        elements = saturating_add_u64(elements,
                                      saturating_add_u64(saturating_multiply_u64(expanded, 4),
                                                         saturating_add_u64(saturating_multiply_u64(hidden, static_cast<uint64_t>(layer.moe.top_k) + 3), copies)));
        const uint64_t expert_intermediate = saturating_multiply_u64(layer.moe.top_k,
                                                                     saturating_multiply_u64(descriptor.intermediate_size, 2));
        // Router projection/logits/selection-bias and compact ids/weights/status.
        const uint64_t router = saturating_add_u64(saturating_multiply_u64(layer.moe.experts.size(), 3),
                                                   saturating_add_u64(saturating_multiply_u64(layer.moe.top_k, 3), 1));
        elements = saturating_add_u64(elements, saturating_add_u64(expert_intermediate, router));
        // Every FP8 projection retains one quantized activation copy sized to
        // its input columns until the recording completes.
        const auto add_float8_scratch = [&](TensorHandle weight) {
            if (weight == invalid_tensor_handle || compiled.weights.at(weight).dtype != DType::Float8E4M3)
                return;
            elements = saturating_add_u64(elements, proj_columns(compiled, weight));
        };
        if (attention.kind == AttentionKind::GatedDeltaNet || attention.kind == AttentionKind::Mamba2)
        {
            const uint64_t key = saturating_multiply_u64(attention.kv_head_count, attention.head_dimension);
            const uint64_t value = saturating_multiply_u64(attention.head_count, attention.value_head_dimension);
            const uint64_t gate = attention.delta_gate_channels != 0 ? attention.delta_gate_channels : value;
            elements = saturating_add_u64(elements,
                                          saturating_add_u64(saturating_multiply_u64(key, 2),
                                                             saturating_add_u64(saturating_multiply_u64(value, 2),
                                                                                saturating_add_u64(gate,
                                                                                                   saturating_add_u64(saturating_multiply_u64(attention.head_count, 2), hidden)))));
            // FP8 DeltaNet projections keep one quantized activation copy per
            // recording; each is sized to that projection's input columns.
            for (TensorHandle weight : {attention.delta_qkv_weight, attention.delta_z_weight,
                                        attention.delta_beta_weight, attention.delta_alpha_weight,
                                        attention.output_weight})
                add_float8_scratch(weight);
            // Both recurrent mixers keep [value | 2 * key] convolution rows.
            const uint64_t convolution = saturating_multiply_u64(mamba2_plan_size(attention).conv, attention.convolution_kernel_size);
            const uint64_t recurrent = saturating_multiply_u64(saturating_multiply_u64(attention.head_count, attention.head_dimension),
                                                               attention.value_head_dimension);
            const uint64_t state = saturating_multiply_u64(saturating_add_u64(convolution, recurrent), sizeof(float));
            persistent_states = saturating_add_u64(persistent_states, state);
            // Fresh initialization additionally retains its zero/migration
            // upload until the first command completes; layers execute in order.
            peak_initial_state = std::max(peak_initial_state, state);
        }
        else if (attention.kind == AttentionKind::Standard)
        {
            const uint64_t query = saturating_multiply_u64(attention.head_count, attention.head_dimension);
            const uint64_t key = saturating_multiply_u64(attention.kv_head_count, attention.head_dimension);
            const uint64_t index = saturating_multiply_u64(static_cast<uint64_t>(attention.index_head_count) + 1,
                                                           attention.index_head_dimension);
            QsaCacheLayout layout;
            if (!get_qsa_layout(compiled, attention, rows, layout))
            {
                persistent_states = UINT64_MAX;
                return;
            }
            // Score scratch covers a partial final block. The cache stores
            // only complete pooled rows, with one minimum backing row.
            const uint64_t capacity = layout.kv.rows;
            const uint64_t ratio = layout.compression_ratio;
            const uint64_t blocks = capacity / ratio + (capacity % ratio != 0);
            elements = saturating_add_u64(elements,
                                          saturating_add_u64(saturating_multiply_u64(query, 4),
                                                             saturating_add_u64(saturating_multiply_u64(key, 3),
                                                                                saturating_add_u64(saturating_multiply_u64(index, 2), saturating_add_u64(hidden, blocks + 2)))));
            // Keep the existing two-generation allowance through the fence.
            persistent_states = saturating_add_u64(persistent_states, saturating_multiply_u64(layout.bytes(), 2));
            for (TensorHandle weight : {attention.query_weight, attention.key_weight, attention.value_weight,
                                        attention.qsa_query_key_weight, attention.output_gate_weight,
                                        attention.output_weight})
                add_float8_scratch(weight);
        }
        if (layer.ple.enabled())
        {
            // Packed selected rows (bounded by FP32 embedding size), decoded
            // embeddings, key/value and six expanded norm/gate/conv vectors.
            elements = saturating_add_u64(elements,
                                          saturating_add_u64(saturating_multiply_u64(expanded, 6),
                                                             saturating_add_u64(saturating_multiply_u64(layer.ple.embedding_dimension, 2), hidden)));
            // FP8 PLE key/value projections each retain one quantized activation
            // copy of the decoded embedding rows.
            add_float8_scratch(layer.ple.key_weight);
            add_float8_scratch(layer.ple.value_weight);
            const uint64_t history = saturating_multiply_u64(layer.ple.convolution_kernel_size - 1, layer.ple.ngram_size);
            persistent_states = saturating_add_u64(persistent_states,
                                                   saturating_multiply_u64(saturating_multiply_u64(history, expanded), sizeof(float)));
        }
        peak_layer_elements = std::max(peak_layer_elements, elements);
    };
    for (const CompiledLayerPlan& layer : compiled.net.layer_plans)
        accumulate_layer(layer);
    if (compiled.speculative.kind == SpeculativeModelKind::Mtp)
    {
        for (const CompiledLayerPlan& layer : compiled.speculative.net.layer_plans)
            accumulate_layer(layer);
    }
    uint64_t workspace = saturating_multiply_u64(saturating_multiply_u64(peak_layer_elements, rows), sizeof(float));
    if (device_index == compiled.opt.vulkan_device_index)
    {
        // Ordinary prefill requests only the final row's logits. Its head
        // temporaries can coexist with the final layer's retained activations.
        const uint64_t head = saturating_add_u64(descriptor.vocabulary_size,
                                                 saturating_add_u64(saturating_multiply_u64(expanded, 2),
                                                                    saturating_add_u64(saturating_multiply_u64(rank, 2), saturating_multiply_u64(hidden, 2))));
        // A blockwise FP8 vocabulary matrix additionally retains one quantized
        // activation row for the head projection.
        const TensorData& lm_head_matrix = compiled.weights.at(compiled.lm_head_weight);
        const uint64_t head_float8_scratch = lm_head_matrix.dtype == DType::Float8E4M3
                                                 ? proj_columns(compiled, compiled.lm_head_weight)
                                                 : 0;
        workspace = saturating_add_u64(workspace,
                                       saturating_multiply_u64(saturating_add_u64(head, head_float8_scratch),
                                                               sizeof(float)));
    }
    return {0, persistent_states, saturating_add_u64(peak_initial_state, workspace)};
}

uint64_t vulkan_pending_reserve(const CompiledModel& compiled,
                                uint32_t device_index) noexcept
{
    for (const GpuResourcePlan& plan : compiled.memory_plan.gpu_devices)
        if (plan.initial.device_index == device_index)
            return plan.execution_size();
    if (compiled.gated_residual_chain)
    {
        const GpuResourceRequest request = gated_residual_resources(compiled, device_index);
        return saturating_multiply_u64(saturating_add_u64(request.session_state_size, request.workspace_size),
                                       std::max(1u, compiled.opt.num_concurrent_sessions));
    }
    bool has_gpu_operator = false;
    for (size_t handle = 0; handle < compiled.operators.size(); ++handle)
    {
        const CompiledOperator& op = compiled.operators.at(static_cast<CompiledOperatorHandle>(handle));
        if (uses_vulkan_dense_operator(op) || op.gated_delta || op.qnk_expert)
        {
            has_gpu_operator = true;
            break;
        }
    }
    return has_gpu_operator ? dense_pending_size(compiled, device_index) : 0;
}

uint64_t minimum_gpu_expert_reserve(const CompiledModel& compiled, uint32_t device_index)
{
    uint64_t required = 0;
    for (const Net* graph : {&compiled.net, &compiled.speculative.net})
    {
        for (const CompiledLayerPlan& layer : graph->layer_plans)
        {
            if (layer.vulkan_device_index != device_index)
                continue;
            uint64_t largest = 0;
            for (const ExpertPlan& expert : layer.moe.experts)
            {
                // The native cache reserve covers all executable Expert layouts.
                if (expert.down_weight == invalid_tensor_handle)
                    continue;
                const TensorHandle gate = ffn_gate_weight(expert);
                if (gate == invalid_tensor_handle)
                    continue;
                const TensorHandle separate_up = ffn_up_weight(expert);
                const TensorData* up = separate_up == invalid_tensor_handle
                                           ? nullptr
                                           : &compiled.weights.at(separate_up);
                const TensorHandle gate_bias = ffn_gate_bias(expert);
                const uint64_t bytes = quant_expert_bytes(compiled.weights.at(gate), up,
                                                          compiled.weights.at(expert.down_weight), device_index, compiled.vulkan_runtime, compiled.opt.optimization_flags,
                                                          gate_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(gate_bias),
                                                          (!up || expert.up_bias == invalid_tensor_handle) ? nullptr : &compiled.weights.at(expert.up_bias),
                                                          expert.down_bias == invalid_tensor_handle ? nullptr : &compiled.weights.at(expert.down_bias),
                                                          expert.activation, expert.activation_limit);
                largest = std::max(largest, bytes);
            }
            required = std::max(required, saturating_multiply_u64(largest, layer.moe.top_k));
            if (layer.dense_ffn.use_gpu_cache)
            {
                const ExpertPlan& ffn = layer.dense_ffn;
                const uint64_t bytes = quant_expert_bytes(compiled.weights.at(ffn.gate_weight),
                                                          &compiled.weights.at(ffn.up_weight), compiled.weights.at(ffn.down_weight), device_index,
                                                          compiled.vulkan_runtime, compiled.opt.optimization_flags, nullptr, nullptr, nullptr,
                                                          ffn.activation, ffn.activation_limit);
                required = std::max(required, bytes);
            }
        }
    }
    return saturating_multiply_u64(required, std::max(1u, compiled.opt.num_concurrent_sessions));
}

uint64_t expert_wave_workspace_size(const CompiledModel& model, uint32_t device)
{
    uint64_t workspace = 0;
    for (const Net* graph : {&model.net, &model.speculative.net})
    {
        for (const CompiledLayerPlan& layer : graph->layer_plans)
        {
            if (layer.vulkan_device_index != device)
                continue;
            const auto inspect = [&](const ExpertPlan& expert, uint32_t top_k) {
                if (expert.down_weight == invalid_tensor_handle)
                    return;
                const TensorData& down = model.weights.at(expert.down_weight);
                if (down.shape.size() != 2)
                    return;
                const TensorHandle primary = ffn_gate_weight(expert);
                if (primary == invalid_tensor_handle)
                    return;
                const TensorData& input = model.weights.at(primary);
                if (input.dtype != DType::BFloat16 && input.dtype != DType::Float32
                    && input.dtype != DType::Int4 && input.dtype != DType::MxFp4 && !is_qnk_dtype(input.dtype))
                    return;
                const TensorHandle separate_up = ffn_up_weight(expert);
                const TensorData* up = separate_up == invalid_tensor_handle
                                           ? nullptr
                                           : &model.weights.at(separate_up);
                const TensorHandle gate_bias = ffn_gate_bias(expert);
                if (quant_expert_bytes(input, up, down, device, model.vulkan_runtime, model.opt.optimization_flags,
                                       gate_bias == invalid_tensor_handle ? nullptr : &model.weights.at(gate_bias),
                                       (!up || expert.up_bias == invalid_tensor_handle) ? nullptr : &model.weights.at(expert.up_bias),
                                       expert.down_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.down_bias),
                                       expert.activation, expert.activation_limit)
                    == 0)
                    return;
                const uint64_t tokens = default_prefill_rows;
                const uint64_t routes = saturating_multiply_u64(tokens, std::max(1u, top_k));
                // An eight-Expert wave can contain all routes from the chunk.
                // Gathered input/output and gate/up projections coexist; route
                // aggregation also retains one token-sized output matrix.
                const uint64_t columns = saturating_add_u64(saturating_multiply_u64(down.shape[0], 2),
                                                            saturating_add_u64(saturating_multiply_u64(down.shape[1], 2), 3));
                const uint64_t elements = saturating_add_u64(saturating_multiply_u64(routes, columns),
                                                             saturating_multiply_u64(tokens, down.shape[0]));
                workspace = std::max(workspace, saturating_multiply_u64(elements, sizeof(float)));
            };
            for (const ExpertPlan& expert : layer.moe.experts)
                inspect(expert, layer.moe.top_k);
            if (layer.dense_ffn.use_gpu_cache)
                inspect(layer.dense_ffn, 1);
        }
    }
    return workspace;
}

ResourcePlanner::ResourcePlanner(CompiledModel& model, const CompilerOption& opt)
    : model(model)
{
    std::vector<uint32_t> devices = opt.device_indices;
    if (devices.empty())
        devices.push_back(model.opt.vulkan_device_index);
    for (const Net* graph : {&model.net, &model.speculative.net})
        for (const auto& layer : graph->layer_plans)
            if (std::find(devices.begin(), devices.end(), layer.vulkan_device_index) == devices.end())
                devices.push_back(layer.vulkan_device_index);
    model.memory_plan.gpu_devices.clear();
    for (uint32_t device : devices)
    {
        GpuResourceSnapshot initial = live_gpu_resources(model, device);
        const bool direct_allowance = opt.gpu_resources.empty() && opt.gpu_heap_budget != 0;
        const uint64_t baseline = direct_allowance ? initial.heap_usage : 0;
        if (direct_allowance)
        {
            initial.heap_budget = initial.heap_budget > initial.heap_usage ? initial.heap_budget - initial.heap_usage : 0;
            initial.heap_budget = std::min(initial.heap_budget, opt.gpu_heap_budget);
            initial.heap_usage = 0;
        }
        uint64_t reserve = opt.gpu_expert_cache_reserve;
        for (size_t i = 0; i < opt.gpu_resources.size(); ++i)
        {
            if (opt.gpu_resources[i].device_index != device)
                continue;
            initial = opt.gpu_resources[i];
            reserve = i < opt.gpu_expert_cache_reserves.size() ? opt.gpu_expert_cache_reserves[i] : reserve;
            break;
        }
        explicit_cache_reserves[device] = reserve;
        if (has_flag(opt.flags, BackendVulkanExperts)
            && !has_flag(model.opt.flags, OptionDisableGpuExpertExecution))
            reserve = std::max(reserve, minimum_gpu_expert_reserve(model, device));
        GpuResourcePlan plan(initial, model.opt.num_concurrent_sessions, reserve);
        plan.usage_baseline = baseline;
        if (has_flag(opt.flags, BackendVulkanExperts) && !has_flag(model.opt.flags, OptionDisableGpuExpertExecution))
            plan.commit({0, 0, expert_wave_workspace_size(model, device)});
        model.memory_plan.gpu_devices.push_back(plan);
    }
}

bool ResourcePlanner::check_budget(uint32_t device, GpuResourceRequest request) const
{
    const GpuResourcePlan* plan = find(device);
    return plan && plan->check_budget(live_gpu_resources(model, device), request);
}

// Allocation has already happened. Only the additional unallocated state
// and workspace belong in the live check; the preflight checked weights.
bool ResourcePlanner::check_allocation(uint32_t device, GpuResourceRequest request) const
{
    request.persistent_size = 0;
    return check_budget(device, request);
}

bool ResourcePlanner::explicit_cache_reserve(uint32_t device) const
{
    const auto reserve = explicit_cache_reserves.find(device);
    return reserve != explicit_cache_reserves.end() && reserve->second != 0;
}

void ResourcePlanner::refresh_expert_reserve(uint32_t device)
{
    for (GpuResourcePlan& plan : model.memory_plan.gpu_devices)
        if (plan.initial.device_index == device)
            plan.expert_cache_reserve = std::max(explicit_cache_reserves.at(device), minimum_gpu_expert_reserve(model, device));
}

void ResourcePlanner::commit(uint32_t device, GpuResourceRequest request)
{
    for (GpuResourcePlan& plan : model.memory_plan.gpu_devices)
        if (plan.initial.device_index == device)
            plan.commit(request);
}

const GpuResourcePlan* ResourcePlanner::find(uint32_t device) const
{
    for (const GpuResourcePlan& plan : model.memory_plan.gpu_devices)
        if (plan.initial.device_index == device)
            return &plan;
    return nullptr;
}

Result<bool> prepare_resource_group(CompiledModel& model, ResourcePlanner& resources,
                                    uint32_t device, GpuResourceRequest request,
                                    CompiledLayerPlan* layer, const std::string& operation,
                                    ResourcePrepareFunc prepare,
                                    ResourceSupportedFunc supported,
                                    void* userdata,
                                    bool allow_budget_fallback)
{
    // Zero denotes a capability decision made before selecting a GPU product.
    // Creation failures are errors; optional residency can retain its cache
    // execution path when the budget cannot hold persistent allocations.
    if (request.persistent_size == 0)
        return false;
    const std::string location = operation + " on device " + std::to_string(device);
    if (!resources.check_budget(device, request))
    {
        if (allow_budget_fallback)
            return false;
        return Error{ErrorCode::InvalidArgument, "Vulkan resource plan cannot allocate " + location
                                                     + " (persistent=" + std::to_string(request.persistent_size)
                                                     + ", session_state=" + std::to_string(request.session_state_size)
                                                     + ", workspace=" + std::to_string(request.workspace_size) + ")"};
    }
    CompiledOperatorTable previous = model.operators;
    CompiledLayerPlan previous_layer;
    if (layer)
        previous_layer = *layer;
    const auto prepared = prepare(userdata);
    const bool executable = prepared && supported(userdata);
    if (!executable || !resources.check_allocation(device, request))
    {
        model.operators = std::move(previous);
        if (layer)
            *layer = std::move(previous_layer);
        if (!prepared)
            return Error{prepared.error().code, "Vulkan preparation failed for " + location + ": " + prepared.error().message};
        if (!executable)
            return Error{ErrorCode::InternalError, "Vulkan preparation produced no executable product for " + location};
        if (allow_budget_fallback)
            return false;
        return Error{ErrorCode::InvalidArgument, "Vulkan resource allocation exceeded the live budget for " + location};
    }
    resources.commit(device, request);
    return true;
}

Result<GpuResourceRequest> attention_resource_request(const CompiledModel& model, const CompiledLayerPlan& layer)
{
    const AttentionBlockPlan& attention = layer.attention;
    const uint32_t device = layer.vulkan_device_index;
    GpuResourceRequest request{};
    const uint64_t session_state_size = attention_session_state_size(model, attention, device);
    if (session_state_size == UINT64_MAX)
        return Error{ErrorCode::InvalidArgument, "Vulkan Attention state size exceeds the allocation range"};
    const uint64_t alignment = gpu_buffer_alignment(model, device);
    if (alignment == 0)
        return request;
    if (attention.kind == AttentionKind::Standard
        && attn_needs_native(model, attention, device)
        && !has_flag(model.opt.optimization_flags, OptimizationVulkanQnK))
        return request;
    request.session_state_size = session_state_size;
    const uint64_t rows = std::max(1u, default_prefill_rows);
    const uint64_t query = saturating_multiply_u64(attention.head_count, attention.head_dimension);
    const uint64_t value = saturating_multiply_u64(attention.head_count, attention.value_head_dimension);
    // Uploaded input, normalized input, Q/K/V projections, attended values
    // and output projection can coexist until the submission completes.
    const uint64_t key = saturating_multiply_u64(attention.kv_head_count, attention.head_dimension);
    uint64_t columns = saturating_add_u64(saturating_multiply_u64(model.descriptor.hidden_size, 3),
                                          saturating_add_u64(query, saturating_add_u64(saturating_multiply_u64(key, 2), value)));
    if (attention.kind == AttentionKind::GatedDeltaNet)
    {
        columns = saturating_add_u64(saturating_multiply_u64(model.descriptor.hidden_size, 2),
                                     saturating_add_u64(saturating_multiply_u64(key, 2),
                                                        saturating_add_u64(saturating_multiply_u64(value, 3),
                                                                           saturating_multiply_u64(attention.head_count, 2))));
    }
    else if (attention.kind == AttentionKind::Mamba2)
    {
        // Uploaded input, normalized input, in_proj rows, convolution input,
        // SSM output, and the output projection can coexist until submission.
        const Mamba2PlanSize mamba = mamba2_plan_size(attention);
        columns = saturating_add_u64(saturating_multiply_u64(model.descriptor.hidden_size, 2),
                                     saturating_add_u64(mamba.in_proj_rows, saturating_add_u64(mamba.conv, mamba.inner)));
    }
    request.workspace_size = saturating_multiply_u64(saturating_multiply_u64(rows, columns), sizeof(float));
    if (attention.kind == AttentionKind::Standard || attention.kind == AttentionKind::GatedDeltaNet
        || attention.kind == AttentionKind::Mamba2)
    {
        const uint64_t total = attn_vk_size(model, layer, alignment, device);
        if (total == UINT64_MAX)
            return Error{ErrorCode::InvalidArgument, "Vulkan Attention storage size exceeds the allocation range"};
        const uint64_t state = saturating_multiply_u64(request.session_state_size, std::max(1u, model.opt.num_concurrent_sessions));
        if (state == UINT64_MAX)
            return Error{ErrorCode::InvalidArgument, "Vulkan Attention state size exceeds the allocation range"};
        if (total >= state && total != 0)
            request.persistent_size = total - state;
        if (attention.kind == AttentionKind::GatedDeltaNet && request.persistent_size == 0)
        {
            const auto native = [&](TensorHandle handle) {
                const DType dtype = model.weights.at(handle).dtype;
                return dtype == DType::Float32 || dtype == DType::Int4 || dtype == DType::MxFp4 || is_qnk_dtype(dtype);
            };
            if (!native(attention.delta_qkv_weight) && !native(attention.delta_z_weight)
                && !native(attention.delta_beta_weight) && !native(attention.delta_alpha_weight)
                && !native(attention.output_weight))
                return request;
            // Native quantized projections cannot use the BF16 fused estimate.
            for (TensorHandle handle : {attention.delta_qkv_weight, attention.delta_z_weight, attention.delta_beta_weight,
                                        attention.delta_alpha_weight, attention.output_weight})
            {
                const uint64_t size = projection_storage(model, handle, alignment, device);
                if (size == 0)
                {
                    request.persistent_size = 0;
                    return request;
                }
                request.persistent_size = saturating_add_u64(request.persistent_size, size);
            }
            request.persistent_size = saturating_add_u64(request.persistent_size,
                                                         constant_storage(model, {attention.delta_convolution_weight, attention.delta_time_bias, attention.delta_decay_log, attention.delta_norm_weight}, alignment));
        }
        return request;
    }
    if (attention.kind != AttentionKind::MultiHeadLatent)
        return GpuResourceRequest{};
    for (TensorHandle handle : {attention.query_a_weight, attention.query_b_weight,
                                attention.query_b_absorbed_weight, attention.key_value_weight,
                                attention.output_a_weight, attention.output_b_weight, attention.indexer_query_weight,
                                attention.indexer_weights_weight, attention.compressor_key_value_weight,
                                attention.compressor_gate_weight, attention.indexer_compressor_key_value_weight,
                                attention.indexer_compressor_gate_weight})
    {
        if (handle == invalid_tensor_handle)
            continue;
        const uint64_t size = projection_storage(model, handle, alignment, device);
        if (size == 0)
            return GpuResourceRequest{};
        request.persistent_size = saturating_add_u64(request.persistent_size, size);
    }
    request.persistent_size = saturating_add_u64(request.persistent_size,
                                                 constant_storage(model, {attention.pre_attention_norm_weight, attention.pre_attention_norm_bias, attention.query_norm_weight, attention.key_value_norm_weight, attention.sinks, attention.compressor_position, attention.compressor_norm_weight, attention.indexer_compressor_position, attention.indexer_compressor_norm_weight}, alignment));
    // The optional contiguous MLA layer additionally owns these hyper weights.
    if (model.descriptor.hyper_connection_kind == HyperConnectionKind::Sinkhorn)
        request.persistent_size = saturating_add_u64(request.persistent_size,
                                                     constant_storage(model, {layer.hyper_connection.attention_function, layer.hyper_connection.attention_scale, layer.hyper_connection.attention_base, layer.hyper_connection.ffn_function, layer.hyper_connection.ffn_scale, layer.hyper_connection.ffn_base, layer.moe.pre_ffn_norm_weight, layer.moe.pre_ffn_norm_bias}, alignment));
    return request;
}

GpuResourceRequest ffn_resource_request(const CompiledModel& model, const CompiledLayerPlan& layer, bool shared)
{
    const ExpertPlan& ffn = shared ? layer.moe.shared_expert : layer.dense_ffn;
    const uint32_t device = layer.vulkan_device_index;
    const uint64_t alignment = gpu_buffer_alignment(model, device);
    const bool up_down = ffn.layout == ExpertLayout::UpDown;
    // Dense FFNs keep both projections; UpDown stores its ungated one in up.
    const TensorHandle gate = up_down ? invalid_tensor_handle : ffn.gate_weight;
    const TensorHandle up = ffn.up_weight;
    if (alignment == 0)
        return {};
    if (shared)
    {
        const TensorData& up_weight = model.weights.at(up);
        const TensorData& down_weight = model.weights.at(ffn.down_weight);
        const bool router_gate = layer.moe.shared_expert_gate_weight != invalid_tensor_handle;
        if (up_down)
        {
            const bool bfloat16_supported = ffn.activation == ExpertActivation::Relu2
                                            && up_weight.dtype == DType::BFloat16 && down_weight.dtype == DType::BFloat16
                                            && up_weight.shape.size() == 2 && up_weight.shape[0] % 4 == 0
                                            && (!router_gate || model.weights.at(layer.moe.shared_expert_gate_weight).dtype == DType::BFloat16)
                                            && bf16_fused_storage_size(model,
                                                                       {up, layer.moe.shared_expert_gate_weight},
                                                                       alignment, device)
                                                   != 0;
            const bool int8_supported = ffn.activation == ExpertActivation::Relu2
                                        && up_weight.dtype == DType::Int8 && down_weight.dtype == DType::Int8
                                        && up_weight.shape.size() == 2 && up_weight.shape[0] % 4 == 0
                                        && down_weight.shape.size() == 2
                                        && down_weight.shape[1] == up_weight.shape[0]
                                        && Bfloat16Linear_vulkan::int8_storage_bytes(up_weight, alignment) != 0
                                        && Bfloat16Linear_vulkan::int8_storage_bytes(down_weight, alignment) != 0
                                        && (!router_gate
                                            || (model.weights.at(layer.moe.shared_expert_gate_weight).dtype == DType::Int8
                                                && Bfloat16Linear_vulkan::int8_storage_bytes(model.weights.at(layer.moe.shared_expert_gate_weight), alignment) != 0));
            // Native Qn_K ungated shared Experts run the routed-Expert macro
            // chain; the router gate is a dense Qn_K/dense projection.
            const bool qnk_supported = ffn.activation == ExpertActivation::Relu2
                                       && is_qnk_dtype(up_weight.dtype)
                                       && down_weight.dtype == up_weight.dtype
                                       && has_flag(model.opt.optimization_flags, OptimizationVulkanQnK)
                                       && up_weight.shape.size() == 2 && down_weight.shape.size() == 2
                                       && down_weight.shape[1] == up_weight.shape[0]
                                       && QnkLinear_vulkan::storage_bytes(up_weight, alignment) != 0
                                       && QnkLinear_vulkan::storage_bytes(down_weight, alignment) != 0
                                       && (!router_gate
                                           || QnkLinear_vulkan::storage_bytes(model.weights.at(layer.moe.shared_expert_gate_weight), alignment) != 0);
            if (!bfloat16_supported && !int8_supported && !qnk_supported)
                return {};
        }
        else
        {
            const TensorData& gate_weight = model.weights.at(gate);
            const auto quantized = [](DType dtype) { return dtype == DType::Int4 || dtype == DType::MxFp4 || is_qnk_dtype(dtype); };
            const bool projection_chain = quantized(gate_weight.dtype) || quantized(up_weight.dtype) || quantized(down_weight.dtype)
                                          || (gate_weight.dtype == DType::BFloat16 && up_weight.dtype == DType::BFloat16
                                              && (down_weight.dtype != DType::BFloat16
                                                  || (ffn.activation != ExpertActivation::Silu && ffn.activation != ExpertActivation::DeepSeekSwiGlu)
                                                  || up_weight.shape.size() != 2 || up_weight.shape[0] % 4 != 0));
            const bool float8_chain = !router_gate && ffn.activation == ExpertActivation::DeepSeekSwiGlu
                                      && gate_weight.dtype == DType::Float8E4M3 && up_weight.dtype == DType::Float8E4M3
                                      && down_weight.dtype == DType::Float8E4M3;
            const bool bfloat16_chain = gate_weight.dtype == DType::BFloat16 && up_weight.dtype == DType::BFloat16
                                        && down_weight.dtype == DType::BFloat16
                                        && (!router_gate || model.weights.at(layer.moe.shared_expert_gate_weight).dtype == DType::BFloat16)
                                        && bf16_fused_storage_size(model,
                                                                   {gate, up, layer.moe.shared_expert_gate_weight}, alignment, device)
                                               != 0;
            const bool int8_chain = gate_weight.dtype == DType::Int8 && up_weight.dtype == DType::Int8
                                    && down_weight.dtype == DType::Int8
                                    && (ffn.activation == ExpertActivation::Silu
                                        || ffn.activation == ExpertActivation::DeepSeekSwiGlu
                                        || ffn.activation == ExpertActivation::GeluTanh)
                                    && gate_weight.shape.size() == 2 && gate_weight.shape == up_weight.shape
                                    && down_weight.shape.size() == 2
                                    && down_weight.shape[1] == up_weight.shape[0]
                                    && up_weight.shape[0] % 4 == 0
                                    && Bfloat16Linear_vulkan::int8_storage_bytes(gate_weight, alignment) != 0
                                    && Bfloat16Linear_vulkan::int8_storage_bytes(up_weight, alignment) != 0
                                    && Bfloat16Linear_vulkan::int8_storage_bytes(down_weight, alignment) != 0
                                    && (!router_gate
                                        || (model.weights.at(layer.moe.shared_expert_gate_weight).dtype == DType::Int8
                                            && Bfloat16Linear_vulkan::int8_storage_bytes(model.weights.at(layer.moe.shared_expert_gate_weight), alignment) != 0));
            // Shared Expert kernels support a narrower activation/router contract
            // than their individual projections (notably FP8 DeepSeek SwiGLU).
            // An unsupported chain is a CPU placement decision before allocation.
            if (!projection_chain && !float8_chain && !bfloat16_chain && !int8_chain)
                return {};
        }
    }
    uint64_t size = 0;
    if (!shared && !up_down)
    {
        // Native FFNs own their complete projection chain; its physical
        // allocations can differ from three independently prepared linears.
        size = quant_expert_bytes(model.weights.at(gate),
                                  &model.weights.at(up), model.weights.at(ffn.down_weight),
                                  device, model.vulkan_runtime, model.opt.optimization_flags,
                                  nullptr, nullptr, nullptr, ffn.activation, ffn.activation_limit);
    }
    if (size == 0)
    {
        const uint64_t gate_size = gate == invalid_tensor_handle ? 0 : projection_storage(model, gate, alignment, device);
        const uint64_t up_size = projection_storage(model, up, alignment, device);
        const uint64_t down_size = projection_storage(model, ffn.down_weight, alignment, device);
        if (gate_size == 0 && !up_down)
            return {};
        if (up_size == 0 || down_size == 0)
            return {};
        uint64_t input = bf16_fused_storage_size(model, {gate, up, shared ? layer.moe.shared_expert_gate_weight : invalid_tensor_handle}, alignment, device);
        if (input == 0)
            input = saturating_add_u64(gate_size, up_size);
        size = saturating_add_u64(input, down_size);
    }
    if (shared && layer.moe.shared_expert_gate_weight != invalid_tensor_handle)
        size = saturating_add_u64(size, projection_storage(model, layer.moe.shared_expert_gate_weight, alignment, device));
    const uint64_t rows = default_prefill_rows;
    const uint64_t columns = saturating_add_u64(saturating_multiply_u64(model.descriptor.hidden_size, 2),
                                                saturating_multiply_u64(model.weights.at(up).shape[0], 3));
    return {size, 0, saturating_multiply_u64(saturating_multiply_u64(rows, columns), sizeof(float))};
}

// Opaque recorders retain their VkMat operands through the submission fence.
// These are their private intermediates only: graph inputs, graph outputs,
// persistent weights/state and host-visible transfer-slot storage are omitted.
static Result<void> append_graph_node_scratch(const CompiledModel& model, const Net& graph,
                                              const Layer& node, uint32_t rows, uint32_t context_tokens,
                                              uint32_t sequence_count,
                                              uint64_t alignment, uint32_t first, uint32_t last,
                                              std::vector<GraphMemoryBuffer>& buffers, VkWorkspaceMode mode = VkWorkspaceMode::Dynamic)
{
    const bool packed_submission = mode == VkWorkspaceMode::Packed;
    const uint32_t device = graph_node_device(model, graph, node);
    const uint64_t hidden = model.descriptor.hidden_size;
    const auto add = [&](uint64_t columns, uint64_t count = 0) {
        return append_graph_buffer(buffers, device, saturating_multiply_u64(columns, count == 0 ? rows : count), alignment, first, last);
    };
    const auto add_projection = [&](TensorHandle weight, uint64_t count = 0) -> Result<void> {
        if (weight == invalid_tensor_handle || model.weights.at(weight).dtype != DType::Float8E4M3)
            return {};
        const uint64_t width = proj_columns(model, weight);
        if (width > UINT32_MAX)
            return Error{ErrorCode::InvalidArgument, "Vulkan projection input exceeds the allocation range"};
        for (uint64_t elements : Float8Linear_vulkan::scratch_elements(static_cast<uint32_t>(width), count == 0 ? rows : count))
        {
            auto ret = add(elements, 1);
            if (!ret)
                return ret.error();
        }
        return {};
    };
    if (node.kind == LayerKind::LmHead)
    {
        const uint64_t copies = model.descriptor.hyper_connection_multiplier;
        const uint64_t expanded = saturating_multiply_u64(hidden, copies);
        std::vector<uint64_t> head_columns;
        if (model.gated_residual_device_head)
        {
            const uint64_t rank = model.weights.at(model.gated_residual_head.mix_down_weight).shape[0];
            head_columns = {expanded, expanded, rank, rank, expanded, hidden};
        }
        else if (model.operators.at_weight(model.hyper_head_function).layer_head)
            head_columns = {expanded, expanded, copies, copies, hidden};
        for (uint64_t columns : head_columns)
        {
            auto ret = add(columns);
            if (!ret)
                return ret.error();
        }
        return add_projection(model.lm_head_weight);
    }
    if (node.plan_index >= graph.layer_plans.size())
        return {};
    const CompiledLayerPlan& layer = graph.layer_plans[node.plan_index];
    const AttentionBlockPlan& attention = layer.attention;
    if (node.kind == LayerKind::Attention)
    {
        std::vector<uint64_t> elements;
        if (attention.kind == AttentionKind::GatedDeltaNet)
        {
            // Once all fixed views are bound, only BF16 staging can remain.
            const auto& delta = model.operators.at(attention.gated_delta_vulkan_operator).gated_delta;
            if (!packed_submission || !delta || delta->needs_bf16_staging())
                elements = GatedDeltaNet_vulkan::scratch_elements(attention.head_count, attention.kv_head_count,
                                                                  attention.head_dimension, attention.value_head_dimension,
                                                                  attention.delta_gate_channels, rows, packed_submission);
            // FP8 DeltaNet projections own one quantized activation copy per
            // recording, both for the fused input slices and the output.
            for (TensorHandle weight : {attention.delta_qkv_weight, attention.delta_z_weight,
                                        attention.delta_beta_weight, attention.delta_alpha_weight,
                                        attention.output_weight})
            {
                auto ret = add_projection(weight);
                if (!ret)
                    return ret.error();
            }
        }
        else if (attention.kind == AttentionKind::Mamba2)
        {
            elements = Mamba2_vulkan::scratch_elements(attention.head_count, attention.kv_head_count,
                                                       attention.head_dimension, attention.value_head_dimension,
                                                       model.descriptor.hidden_size, rows);
        }
        else if (attention.kind == AttentionKind::Standard && !has_flag(attention.flags, AttentionBlockQsa))
        {
            const auto& op = model.operators.at(attention.vulkan_attention_operator).attention;
            const bool direct_ring = op && op->uses_qkv_ring(rows);
            if (rows == 1 || sequence_count > 1)
            {
                uint64_t workspace_bytes = 0;
                if (op && !op->decode_workspace_bytes(context_tokens, workspace_bytes))
                    return Error{ErrorCode::InternalError, "failed to plan Vulkan Attention decode workspace"};
                // Each independent Session decode retains its own workspace.
                for (uint32_t index = 0; workspace_bytes != 0 && index < std::min(rows, sequence_count); ++index)
                {
                    auto ret = add(workspace_bytes / sizeof(float), 1);
                    if (!ret)
                        return ret.error();
                }
            }
            const DType kv_dtype = kv_device_dtype(attention.kv_cache_dtype, device);
            const uint64_t kv_size = vulkan_kv_size(kv_dtype, device);
            if (kv_size == UINT64_MAX)
                return Error{ErrorCode::InvalidArgument, "Vulkan Attention KV device is invalid"};
            const bool flash = op && op->flash_ok();
            elements = Attention_vulkan::scratch_elements(attn_vk_config(model, attention, device),
                                                          rows, context_tokens, sequence_count, kv_size, direct_ring,
                                                          flash && rows > 1, op && op->uses_packed_qkv(rows) ? mode : VkWorkspaceMode::Dynamic, alignment);
            for (TensorHandle weight : {attention.query_weight, attention.key_weight, attention.value_weight,
                                        attention.output_gate_weight, attention.output_weight})
            {
                auto ret = add_projection(weight);
                if (!ret)
                    return ret.error();
            }
        }
        else if (attention.kind == AttentionKind::Standard)
        {
            elements = QsaAttention_vulkan::scratch_elements(attention, model.descriptor.hidden_size, rows, context_tokens, packed_submission);
            // FP8 QSA projections own one quantized activation copy per
            // recording; each is sized to that projection's input columns.
            for (TensorHandle weight : {attention.query_weight, attention.key_weight, attention.value_weight,
                                        attention.qsa_query_key_weight, attention.output_gate_weight,
                                        attention.output_weight})
            {
                auto ret = add_projection(weight);
                if (!ret)
                    return ret.error();
            }
        }
        else if (attention.kind == AttentionKind::MultiHeadLatent)
        {
            elements = LatentAttention_vulkan::scratch_elements(attention, model.descriptor.hidden_size, rows, context_tokens);
            for (TensorHandle weight : {attention.query_a_weight, attention.query_b_weight, attention.key_value_weight,
                                        attention.output_a_weight, attention.output_b_weight, attention.indexer_query_weight,
                                        attention.indexer_weights_weight, attention.compressor_key_value_weight, attention.compressor_gate_weight,
                                        attention.indexer_compressor_key_value_weight, attention.indexer_compressor_gate_weight})
            {
                auto ret = add_projection(weight);
                if (!ret)
                    return ret.error();
            }
        }
        for (uint64_t count : elements)
        {
            auto ret = add(count, 1);
            if (!ret)
                return ret.error();
        }
        return {};
    }
    if (node.kind == LayerKind::DenseFfn || node.kind == LayerKind::SharedExpertGroup
        || node.kind == LayerKind::ExpertGroup)
    {
        const bool routed = node.kind == LayerKind::ExpertGroup;
        const bool shared = node.kind == LayerKind::SharedExpertGroup;
        if (routed && has_expert_banks(model, graph)
            && node.plan_index < model.resident_bank_layers)
        {
            const ExpertBankPlan_vulkan& bank = model.gpu_expert_bank_plans[node.plan_index];
            for (uint64_t elements : ExpertBank_vulkan::scratch_elements(bank, rows, layer.moe.top_k))
            {
                auto ret = add(elements, 1);
                if (!ret)
                    return ret.error();
            }
            return {};
        }
        const bool segment_input = graph_has_gpu_segment(model, graph, node.plan_index);
        if (!packed_submission && node.kind == LayerKind::DenseFfn && has_resident_chain(model, graph))
        {
            auto branch = add(hidden);
            if (!branch)
                return branch.error();
        }
        const bool resident_input = segment_input || model.gated_residual_chain
                                    || (&graph == &model.net && !has_flag(model.opt.flags, OptionRouterPrediction)
                                        && model.operators.at_weight(layer.attention.query_a_weight).latent_layer);
        const auto& experts = layer.moe.experts;
        if (routed && experts.empty())
            return Error{ErrorCode::InvalidModel, "Vulkan Expert graph node has no Experts"};
        const ExpertPlan& expert = routed ? experts.front() : shared ? layer.moe.shared_expert
                                                                     : layer.dense_ffn;
        const TensorHandle gate = expert.gate_up_weight != invalid_tensor_handle ? expert.gate_up_weight : expert.gate_weight;
        uint64_t intermediate = proj_columns(model, expert.down_weight);
        if (intermediate == 0)
            intermediate = model.descriptor.intermediate_size;
        const uint64_t count = saturating_multiply_u64(rows, routed ? layer.moe.top_k : 1);
        const DType dtype = gate == invalid_tensor_handle ? DType::Float32 : model.weights.at(gate).dtype;
        const bool fused_bfloat16 = model.operators.at(expert.vulkan_operator).bfloat16
                                    || (shared && model.operators.at(layer.moe.fused_shared_input_bfloat16_operator).bfloat16)
                                    || (routed && expert.gate_up_weight != invalid_tensor_handle && dtype == DType::BFloat16
                                        && model.weights.at(expert.down_weight).dtype == DType::BFloat16);
        const auto& native = model.operators.at(expert.vulkan_operator).qnk_expert;
        if (packed_submission && native)
        {
            if (rows >= 16 && native->use_cm2())
            {
                auto norm = add((hidden + 1) / 2);
                if (!norm)
                    return norm.error();
            }
            if (native->workspace_plan(rows))
                return {};
        }
        const bool qnk = native
                         || dtype == DType::Int4 || dtype == DType::MxFp4 || is_qnk_dtype(dtype) || dtype == DType::Float32
                         || (dtype == DType::BFloat16 && !fused_bfloat16);
        if (intermediate > UINT32_MAX / 2)
            return Error{ErrorCode::InvalidArgument, "Vulkan FFN intermediate exceeds the allocation range"};
        const uint32_t width = static_cast<uint32_t>(intermediate);
        const bool router_gate = shared && layer.moe.shared_expert_gate_weight != invalid_tensor_handle;
        const bool fp8_chain = !routed && (model.operators.at(expert.vulkan_operator).float8 || (shared && !router_gate && expert.activation == ExpertActivation::DeepSeekSwiGlu && model.operators.at_weight(expert.gate_weight).float8 && model.operators.at_weight(expert.up_weight).float8 && model.operators.at_weight(expert.down_weight).float8));
        // Mixed shared Expert chains compose per-projection operators through a
        // separate SwiGLU pass: gate, up, activated, down and optional router.
        const bool mixed_shared_chain = shared && !routed && !qnk && !fp8_chain && !fused_bfloat16
                                        && expert.activation == ExpertActivation::DeepSeekSwiGlu
                                        && (static_cast<bool>(model.operators.at_weight(expert.gate_weight).float8)
                                            || static_cast<bool>(model.operators.at_weight(expert.up_weight).float8)
                                            || static_cast<bool>(model.operators.at_weight(expert.down_weight).float8));
        std::vector<uint64_t> scratch;
        // The same local plan supplies the reservation and the recorded views.
        const auto* packed = node.kind == LayerKind::DenseFfn && count == 1 && native && has_resident_chain(model, graph)
                                 ? native->workspace_plan(1)
                                 : nullptr;
        if (packed)
            scratch = {packed->elements()};
        else if (qnk)
            scratch = QnkExpert_vulkan::scratch_elements(width, model.descriptor.hidden_size,
                                                         expert.gate_up_weight == invalid_tensor_handle, router_gate, count);
        else if (fp8_chain)
            scratch = Float8Linear_vulkan::swiglu_scratch_elements(model.descriptor.hidden_size, width, count, shared && resident_input);
        else if (fused_bfloat16 && !routed)
            scratch = Bfloat16Linear_vulkan::swiglu_scratch_elements(width, router_gate, count);
        else if (fused_bfloat16)
            scratch = Bfloat16Expert_vulkan::scratch_elements(width * 2, count);
        else if (mixed_shared_chain)
            scratch = {saturating_multiply_u64(width, count), saturating_multiply_u64(width, count),
                       saturating_multiply_u64(width, count), saturating_multiply_u64(width, count),
                       saturating_multiply_u64(model.descriptor.hidden_size, count)};
        else
            // Separate projection outputs connect the unfused FFN operators.
            scratch = {saturating_multiply_u64(width, count), saturating_multiply_u64(width, count)};
        for (uint64_t elements : scratch)
        {
            auto ret = add(elements, 1);
            if (!ret)
                return ret.error();
        }
        if (routed)
        {
            if (!resident_input || segment_input)
            {
                // Generic routed FFN keeps the full normalized upload while
                // waves gather their route-major input (the graph copy below).
                // The last wave also owns one token-major reduced output until
                // its download completes, alongside all route-major results.
                for (unsigned int operand = 0; operand < (segment_input ? 0u : 2u); ++operand)
                {
                    auto ret = add(hidden);
                    if (!ret)
                        return ret.error();
                }
                // Each active Expert owns one CSR buffer: T+1 offsets and
                // two words per route. Include each buffer's word-granular
                // allocator rounding before representing their total here.
                // At most min(T * top_k, Expert count) Experts can be active.
                const uint64_t active_experts = std::min<uint64_t>(count, experts.size());
                const uint64_t per_expert_offsets = saturating_add_u64(rows, alignment / sizeof(uint32_t));
                const uint64_t csr_words = saturating_add_u64(saturating_multiply_u64(per_expert_offsets, active_experts),
                                                              saturating_multiply_u64(count, 2));
                auto metadata = add(csr_words, 1);
                if (!metadata)
                    return metadata.error();
            }
            // Gathered route input and compact metadata. The graph's Expert
            // output instance is route-major and survives through Combine;
            // counting it here too would duplicate the same device storage.
            std::vector<uint64_t> route_columns = {1};
            if (resident_input)
                route_columns.insert(route_columns.end(), {1, 1, hidden});
            // Misaligned per-Expert row views need independent input/output
            // allocations in the actual batched kernels. Ordinary aligned
            // hidden widths do not allocate these copies.
            if (saturating_multiply_u64(hidden, sizeof(float)) % alignment != 0
                && std::min<uint64_t>(count, layer.moe.experts.size()) > 1)
                route_columns.insert(route_columns.end(), {hidden, hidden});
            for (uint64_t columns : route_columns)
            {
                auto ret = add(columns, count);
                if (!ret)
                    return ret.error();
            }
        }
        if (router_gate && !qnk && !fused_bfloat16)
        {
            for (uint64_t columns : {hidden, UINT64_C(1)})
            {
                auto ret = add(columns);
                if (!ret)
                    return ret.error();
            }
        }
        if (shared && segment_input && !has_expert_banks(model, graph))
        {
            // Non-bank recorded tails retain aggregate + shared before
            // adding the residual. Bank recording folds both additions into
            // the final hidden output.
            auto sum = add(hidden);
            if (!sum)
                return sum.error();
        }
        for (TensorHandle weight : {gate, expert.up_weight, expert.down_weight})
        {
            // The fused FP8 owner already accounts for its input clone.
            if (fp8_chain)
                continue;
            auto ret = add_projection(weight, count);
            if (!ret)
                return ret.error();
        }
    }
    return {};
}

// Recording boundaries indexed by the compiled layer, independent of node order.
struct LayerSchedule
{
    LayerId attention = invalid_layer_id;
    LayerId combine = invalid_layer_id;
    uint32_t shared_begin = UINT32_MAX;
    uint32_t finish = 0;
    bool fused = false;
};

static Result<void> append_graph_region_memory(const CompiledModel& model, const Net& graph,
                                               uint32_t rows, uint32_t logits_rows,
                                               uint32_t context_tokens, uint32_t sequence_count, uint32_t node_offset,
                                               std::vector<GraphMemoryBuffer>& buffers,
                                               std::vector<GraphMemorySubmission>& submissions,
                                               uint32_t submission_rows, uint64_t packed_bytes = 0, bool split_fallback = false,
                                               const std::vector<VkWorkspacePlan>* moe_fallback = nullptr)
{
    if (graph.layers.empty())
        return {};
    const bool resident_chain = &graph == &model.net && submission_rows != 0 && !graph.layer_plans.empty();
    const bool packed_moe = model.gated_residual_chain && packed_bytes && !resident_chain;
    const bool overlap = moe_fallback || has_flag(model.opt.optimization_flags, OptimizationVulkanSharedExpertOverlap);
    const auto shared_source = moe_fallback ? LayerKind::Attention : LayerKind::ExpertGroup;
    std::vector<uint32_t> positions(graph.layers.size());
    std::vector<LayerSchedule> schedule(graph.layer_plans.size());
    LayerId head = invalid_layer_id;
    for (uint32_t i = 0; i < graph.order.size(); ++i)
    {
        const auto& node = graph.layers[graph.order[i]];
        positions[node.id] = node_offset + i;
        if (node.kind == LayerKind::LmHead) head = node.id;
        if (node.plan_index >= schedule.size()) continue;
        auto& layer = schedule[node.plan_index];
        if (node.kind == LayerKind::Attention) layer.attention = node.id;
        if (node.kind == LayerKind::Combine || node.kind == LayerKind::DenseFfn) layer.combine = node.id;
        if (overlap && node.kind == shared_source && node.backend == ExecutionBackend::Vulkan)
            layer.shared_begin = std::min(layer.shared_begin, positions[node.id]);
    }
    if (resident_chain)
    {
        const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(schedule.size(), std::max(1u, submission_rows / std::max(1u, rows))));
        for (uint32_t first = 0; first < graph.layer_plans.size(); first += chunk)
        {
            const uint32_t last = std::min<uint32_t>(static_cast<uint32_t>(graph.layer_plans.size()), first + chunk) - 1;
            const LayerId finish = last + 1 == graph.layer_plans.size() ? head : schedule[last].combine;
            if (schedule[first].attention == invalid_layer_id || finish == invalid_layer_id)
                return Error{ErrorCode::InvalidModel, "resident graph has no recording boundary"};
            const uint32_t device = graph_node_device(model, graph, graph.layers[schedule[first].attention]);
            submissions.push_back({device, positions[schedule[first].attention], positions[finish]});
            // One zeroed validation word is shared by the entire chunk. Its
            // blob allocation is rounded to the real device alignment; host
            // upload/download slots use the separate staging allocator.
            if (has_expert_banks(model, graph)
                && std::any_of(graph.layer_plans.begin() + first, graph.layer_plans.begin() + last + 1,
                               [](const CompiledLayerPlan& layer) { return layer.dense_ffn.down_weight == invalid_tensor_handle; }))
            {
                const uint64_t alignment = std::max<uint64_t>(4, gpu_buffer_alignment(model, device));
                auto flag = append_graph_buffer(buffers, device, alignment, alignment,
                                                positions[schedule[first].attention], positions[finish], 1);
                if (!flag)
                    return flag.error();
            }
        }
        if (packed_bytes)
        {
            // All fixed segments share the parent's page budget and span
            // every fence. The initial upload and private
            // operator temporaries retire with the chunk that recorded them.
            const uint32_t device = submissions.front().device_index;
            const uint64_t alignment = std::max<uint64_t>(4, gpu_buffer_alignment(model, device));
            const uint32_t first = submissions.front().first_node;
            const uint32_t last = submissions.back().last_node;
            auto ret = append_graph_buffer(buffers, device, packed_bytes, alignment, first, last, 1);
            if (!ret)
                return ret.error();
            const uint64_t hidden = model.descriptor.hidden_size;
            ret = append_graph_buffer(buffers, device, hidden * rows, alignment, first, first);
            if (!ret)
                return ret.error();
            if (logits_rows < rows && (hidden * sizeof(float)) % alignment)
            {
                ret = append_graph_buffer(buffers, device, hidden, alignment, last, last);
                if (!ret)
                    return ret.error();
            }
            for (LayerId id : graph.order)
            {
                const Layer& node = graph.layers[id];
                if (node.backend != ExecutionBackend::Vulkan)
                    continue;
                ret = append_graph_node_scratch(model, graph, node, node.kind == LayerKind::LmHead ? logits_rows : rows,
                                                context_tokens, sequence_count, alignment, positions[id], positions[id], buffers, VkWorkspaceMode::Packed);
                if (!ret)
                    return ret.error();
            }
            return {};
        }
    }
    else if (&graph == &model.net)
        for (LayerId node_id : graph.order)
        {
            const Layer& source = graph.layers[node_id];
            if (source.kind != LayerKind::ExpertGroup)
                continue;
            uint32_t fence_id = invalid_layer_id;
            const auto resolved = GpuSegment_vulkan::continuation_target(model, node_id, fence_id);
            if (!resolved)
                return resolved.error();
            const uint32_t target_id = resolved.value();
            if (target_id == invalid_layer_id)
                continue;
            if (target_id >= graph.layers.size() || fence_id >= graph.layers.size()
                || positions[target_id] <= positions[node_id] || positions[fence_id] <= positions[target_id])
                return Error{ErrorCode::InvalidModel, "GPU continuation memory target or fence does not follow its Expert group"};
            const uint32_t device = graph_node_device(model, graph, source);
            submissions.push_back({device, positions[node_id], positions[fence_id]});
        }
    std::vector<uint32_t> starts = positions;
    std::vector<uint32_t> ends = positions;
    for (size_t index = 0; index < graph.layer_plans.size(); ++index)
    {
        const CompiledLayerPlan& layer = graph.layer_plans[index];
        schedule[index].fused = graph_has_gpu_segment(model, graph, index) || model.gated_residual_chain
                                || (&graph == &model.net && !has_flag(model.opt.flags, OptionRouterPrediction)
                                    && model.operators.at_weight(layer.attention.query_a_weight).latent_layer);
    }
    for (size_t index = 0; index < graph.order.size(); ++index)
    {
        const Layer& node = graph.layers[graph.order[index]];
        if ((node.kind != LayerKind::Combine && !(resident_chain && node.kind == LayerKind::DenseFfn)) || node.plan_index >= schedule.size()
            || !schedule[node.plan_index].fused)
            continue;
        // Fused layers defer the combine and FFN post until the next device
        // Attention, materialization, or final head submission actually runs.
        uint32_t finish = positions[node.id];
        if (!resident_chain && index + 1 < graph.order.size())
        {
            finish = positions[graph.order[index + 1]];
            if ((model.gpu_head || model.gated_residual_device_head || model.operators.at_weight(model.hyper_head_function).layer_head)
                && graph.layers[graph.order[index + 1]].kind == LayerKind::FinalNorm
                && index + 2 < graph.order.size())
                finish = positions[graph.order[index + 2]];
        }
        schedule[node.plan_index].finish = finish;
    }
    for (const auto& node : graph.layers)
    {
        if (node.plan_index >= schedule.size()) continue;
        const auto& layer = schedule[node.plan_index];
        // Gated prefill records the shared FFN alongside the router.
        if (node.kind == LayerKind::SharedExpertGroup && node.backend == ExecutionBackend::Vulkan && layer.shared_begin != UINT32_MAX)
        {
            starts[node.id] = std::min(starts[node.id], layer.shared_begin);
            if (moe_fallback) ends[node.id] = starts[node.id];
        }
        if (!graph_has_gpu_segment(model, graph, node.plan_index)) continue;
        // Deferred shared and residual operands overlap the next attention.
        if (!resident_chain && (node.kind == LayerKind::SharedExpertGroup || node.kind == LayerKind::Combine))
            starts[node.id] = ends[node.id] = layer.finish;
        if (node.kind == LayerKind::Router && layer.attention != invalid_layer_id)
            starts[node.id] = positions[layer.attention];
    }
    for (const Blob& tensor : graph.blobs)
    {
        if (tensor.producer >= graph.layers.size())
            return Error{ErrorCode::InvalidModel, "graph memory tensor has no scheduled producer"};
        const Layer& producer = graph.layers[tensor.producer];
        if (packed_moe && producer.kind == LayerKind::ExpertGroup)
            continue; // Route-major output lives in the fixed bank slices.
        const uint64_t elements = graph_tensor_elements(model, graph, tensor, rows, logits_rows);
        if (elements == 0)
            continue;
        const uint32_t producer_device = graph_node_device(model, graph, producer);
        uint32_t last = ends[tensor.producer];
        std::map<std::pair<uint32_t, uint32_t>, GraphMemoryBuffer> copies;
        for (LayerId consumer_id : tensor.consumers)
        {
            if (consumer_id >= graph.layers.size() || positions[consumer_id] <= positions[tensor.producer])
                return Error{ErrorCode::InvalidModel, "graph memory tensor consumer precedes its producer"};
            const Layer& consumer = graph.layers[consumer_id];
            last = std::max(last, ends[consumer_id]);
            if (consumer.backend != ExecutionBackend::Vulkan)
                continue;
            const uint32_t device = graph_node_device(model, graph, consumer);
            const bool host_normalized = (consumer.kind == LayerKind::ExpertGroup || consumer.kind == LayerKind::SharedExpertGroup
                                          || consumer.kind == LayerKind::DenseFfn)
                                         && (consumer.plan_index >= schedule.size() || !schedule[consumer.plan_index].fused);
            if (producer.backend == ExecutionBackend::Vulkan && device == producer_device && !host_normalized)
                continue;
            // Generic routed FFN gathers route-major input on the device from
            // one normalized upload. Its gathered allocation is counted here;
            // the retained upload and final aggregate are opaque node scratch.
            // Shared and dense FFN own independent host-normalized operands.
            uint64_t consumed = elements;
            if (consumer.kind == LayerKind::LmHead)
                consumed = saturating_multiply_u64(logits_rows, model.descriptor.hidden_size);
            else if (consumer.kind == LayerKind::ExpertGroup || consumer.kind == LayerKind::SharedExpertGroup
                     || consumer.kind == LayerKind::DenseFfn)
                consumed = saturating_multiply_u64(rows, model.descriptor.hidden_size);
            if (host_normalized && consumer.kind == LayerKind::ExpertGroup)
                consumed = saturating_multiply_u64(consumed, graph.layer_plans[consumer.plan_index].moe.top_k);
            const auto key = std::make_pair(device, host_normalized ? consumer.id : invalid_layer_id);
            auto& copy = copies[key];
            copy.first_node = copy.size ? std::min(copy.first_node, starts[consumer_id]) : starts[consumer_id];
            copy.last_node = std::max(copy.last_node, positions[consumer_id]);
            copy.size = std::max(copy.size, saturating_multiply_u64(consumed, sizeof(float)));
        }
        if (producer.plan_index < schedule.size()
            && (producer.kind == LayerKind::Attention || producer.kind == LayerKind::ExpertGroup
                || producer.kind == LayerKind::SharedExpertGroup))
            last = std::max(last, schedule[producer.plan_index].finish);
        // Separate submissions release route-major slots at this Expert node.
        // Selected continuation ranges retain them through the shared fence.
        if (producer.kind == LayerKind::ExpertGroup && graph_has_gpu_segment(model, graph, producer.plan_index))
            last = positions[producer.id];
        if (producer.backend == ExecutionBackend::Vulkan)
        {
            auto ret = append_graph_buffer(buffers, producer_device, elements,
                                           std::max<uint64_t>(4, gpu_buffer_alignment(model, producer_device)),
                                           starts[tensor.producer], last);
            if (!ret)
                return ret.error();
        }
        for (const auto& item : copies)
        {
            const uint32_t device = item.first.first;
            const auto& copy = item.second;
            auto ret = append_graph_buffer(buffers, device, copy.size, std::max<uint64_t>(4, gpu_buffer_alignment(model, device)),
                                           copy.first_node, copy.last_node, 1);
            if (!ret)
                return ret.error();
        }
    }
    std::vector<uint64_t> widths;
    for (LayerId node_id : graph.order)
    {
        const Layer& node = graph.layers[node_id];
        if (node.backend != ExecutionBackend::Vulkan)
            continue;
        const uint32_t device = graph_node_device(model, graph, node);
        const uint32_t position = positions[node_id];
        const uint64_t alignment = std::max<uint64_t>(4, gpu_buffer_alignment(model, device));
        if (!resident_chain && node.kind == LayerKind::ExpertGroup && graph_has_gpu_segment(model, graph, node.plan_index))
        {
            // One token-major aggregate survives to the next segment. The
            // submission ranges also retain final-wave route-major operands
            // when that segment is recorded before the same fence.
            auto aggregate = append_graph_buffer(buffers, device, saturating_multiply_u64(model.descriptor.hidden_size, rows), alignment,
                                                 position, std::max(position, schedule[node.plan_index].finish));
            if (!aggregate)
                return aggregate.error();
        }
        if (node.kind == LayerKind::Attention && node.plan_index < schedule.size()
            && schedule[node.plan_index].fused)
        {
            const CompiledLayerPlan& layer = graph.layer_plans[node.plan_index];
            const uint64_t hidden = model.descriptor.hidden_size;
            const uint64_t copies = model.descriptor.hyper_connection_multiplier;
            const uint64_t expanded = saturating_multiply_u64(hidden, copies);
            widths.clear();
            const bool resident_segment = graph_has_gpu_segment(model, graph, node.plan_index);
            if (resident_segment)
            {
                // Compact router selection and the residual/Norm temporaries
                // recorded together with Attention. Hidden itself is a graph
                // output; normalized is retained separately below.
                const bool dense = layer.dense_ffn.down_weight != invalid_tensor_handle;
                widths.push_back(hidden);
                if (!dense) widths.push_back(Router_vulkan::selected_columns(layer.moe.top_k));
                if (layer.attention.kind == AttentionKind::GatedDeltaNet || layer.attention.kind == AttentionKind::Mamba2)
                    widths.push_back(hidden);
                // InnerProduct can pack groups of four rows. The Router's
                // pack1 logits then coexist with the projection allocation.
                if (!dense && rows % 4 == 0)
                    widths.push_back(layer.moe.experts.size());
            }
            else if (model.gated_residual_chain)
            {
                for (const GatedResidualPlan* pre : {&layer.attention_gated_residual, &layer.ffn_gated_residual})
                {
                    const TensorData& down = model.weights.at(pre->mix_down_weight);
                    const uint64_t rank = down.shape[0];
                    widths.insert(widths.end(), {expanded, rank, rank, expanded});
                    if (pre == &layer.attention_gated_residual)
                        widths.push_back(hidden);
                    if (pre->inject_weight != invalid_tensor_handle)
                    {
                        widths.push_back(copies);
                        if (pre == &layer.attention_gated_residual)
                            widths.push_back(copies);
                    }
                }
                // Raw Attention branch before expanded residual publication,
                // and the delayed token-major Expert sum before FFN post.
                if (!packed_moe && !moe_fallback)
                    widths.push_back(hidden);
                widths.push_back(hidden);
                if (layer.attention.kind == AttentionKind::Standard)
                    widths.push_back(expanded);
                if (layer.ple.enabled())
                {
                    widths.insert(widths.end(), {layer.ple.embedding_dimension, layer.ple.embedding_dimension});
                    // Two PLE ranges come from the layer plan (individually
                    // priced below on a miss), two reuse the dead norms.
                    const bool reuse = (packed_moe || moe_fallback) && layer.attention.kind == AttentionKind::GatedDeltaNet
                                       && GatedResidualWorkspace_vulkan::pack_ple(rows);
                    widths.insert(widths.end(), reuse ? 3 : 7, expanded);
                }
            }
            else
            {
                // Two Sinkhorn pre calls: normalized/projection/pre operands,
                // reduced branch, post gates and the copy-mixing matrix.
                const uint64_t projection = saturating_multiply_u64(copies, copies + 2);
                for (uint32_t pre = 0; pre < 2; ++pre)
                {
                    widths.insert(widths.end(), {expanded, projection, copies});
                    if (pre == 0)
                        widths.insert(widths.end(), {hidden, copies, saturating_multiply_u64(copies, copies)});
                }
                widths.insert(widths.end(), {hidden, hidden});
            }
            // Fused GPU router projection and compact selected ids/weights.
            if (!resident_segment && !packed_moe)
                widths.insert(widths.end(), {layer.moe.experts.size(), Router_vulkan::selected_columns(layer.moe.top_k)});
            if (layer.moe.token_experts != invalid_tensor_handle)
                widths.push_back(layer.moe.top_k);
            // The next FFN post still needs the normalized and mixing inputs.
            const size_t retained = widths.size();
            widths.push_back(hidden);
            if (!resident_segment)
            {
                widths.push_back(copies);
                if (!model.gated_residual_chain) widths.push_back(saturating_multiply_u64(copies, copies));
            }
            const uint32_t finish = std::max(position, schedule[node.plan_index].finish);
            const uint32_t last = !resident_segment && finish > position ? finish - 1 : position;
            for (size_t i = 0; i < widths.size(); ++i)
            {
                auto extra = append_graph_buffer(buffers, device, saturating_multiply_u64(widths[i], rows), alignment,
                                                 position, i < retained ? last : finish);
                if (!extra) return extra.error();
            }
        }
        if (packed_moe && node.kind == LayerKind::ExpertGroup)
        {
            // Grouped GEMM uploads one four-word task per tile (at most
            // one per route) and two words per assignment. Direct bank
            // dispatch consumes the compact selection without either list.
            if (GatedResidualWorkspace_vulkan::grouped_bank_rows(rows))
                for (uint64_t words : {4u, 2u})
                {
                    auto ret = append_graph_buffer(buffers, device, words * rows * graph.layer_plans[node.plan_index].moe.top_k,
                                                   alignment, position, position);
                    if (!ret) return ret.error();
                }
            continue;
        }
        auto mode = split_fallback ? VkWorkspaceMode::Split : VkWorkspaceMode::Dynamic;
        if ((packed_moe || moe_fallback) && node.kind == LayerKind::Attention && node.plan_index < graph.layer_plans.size())
        {
            mode = VkWorkspaceMode::Packed;
            if (moe_fallback)
            {
                // A failed parent binding allocates the same attention
                // operands individually, each with its own page rounding.
                // The state tickets survive the wait, these operands do not.
                // Router and streaming expert storage are still priced above.
                const auto& plan = (*moe_fallback)[node.plan_index];
                for (size_t id = 0; id < plan.slices.size(); ++id)
                {
                    const auto slot = static_cast<VkWorkspace::Slot>(id);
                    if (slot == VkWorkspace::RouterLogits || slot == VkWorkspace::Routes
                        || slot == VkWorkspace::ExpertIntermediate || slot == VkWorkspace::ExpertOutputs) continue;
                    auto ret = append_graph_buffer(buffers, device, plan.slices[id].bytes, alignment, position, position, 1);
                    if (!ret) return ret.error();
                }
            }
        }
        auto ret = append_graph_node_scratch(model, graph, node, node.kind == LayerKind::LmHead ? logits_rows : rows,
                                             context_tokens, sequence_count, alignment, starts[node_id], ends[node_id], buffers, mode);
        if (!ret)
            return ret.error();
    }
    return {};
}

static uint64_t recurrent_graph_bytes(const CompiledModel& model, uint64_t state_bytes)
{
    // Live state, initial state and one snapshot per nonfinal verification row.
    const uint64_t copies = model.speculative.enabled() ? std::max<uint64_t>(2, static_cast<uint64_t>(model.speculative.block_size) + 1) : 1;
    return saturating_multiply_u64(state_bytes / 2, copies);
}

Result<uint64_t> vulkan_layer_bytes(const CompiledModel& model, const Net& graph,
                                    const Layer& node, uint32_t rows, uint32_t context_tokens,
                                    uint32_t sequence_count)
{
    const auto& layer = graph.layer_plans[node.plan_index];
    const uint32_t device = layer.vulkan_device_index;
    if (node.kind == LayerKind::DenseFfn)
    {
        std::vector<GraphMemoryBuffer> buffers;
        const uint64_t alignment = std::max<uint64_t>(4, gpu_buffer_alignment(model, device));
        auto ret = append_graph_node_scratch(model, graph, node, rows, context_tokens, sequence_count, alignment, 0, 0, buffers);
        if (!ret)
            return ret.error();
        uint64_t bytes = 0;
        for (const auto& buffer : buffers)
            bytes = saturating_add_u64(bytes, buffer.size);
        return bytes;
    }
    const auto& attention = layer.attention;
    if (attention.kind == AttentionKind::Standard && !attention.sliding_window && !has_flag(attention.flags, AttentionBlockQsa))
    {
        const uint64_t total = attn_init_size(model, attention, device, context_tokens, rows);
        return total == UINT64_MAX ? total : total / std::max(1u, model.opt.num_concurrent_sessions);
    }
    const uint64_t bytes = attention_session_state_size(model, attention, device, context_tokens, rows);
    if (attention.kind == AttentionKind::GatedDeltaNet || attention.kind == AttentionKind::Mamba2)
        return recurrent_graph_bytes(model, bytes);
    return bytes;
}

static void update_workspace_budget(WorkspaceBudget& budget, GraphMemoryDevice& device, uint32_t rows,
                                    uint64_t fixed_bytes, uint64_t fallback_bytes)
{
    if (device.peak_size > budget.fixed_bytes + budget.dynamic_bytes)
    {
        budget.device_index = device.device_index;
        budget.peak_rows = rows;
        budget.fixed_bytes = fixed_bytes;
        budget.dynamic_bytes = device.peak_size - fixed_bytes;
    }
    budget.fallback_bytes = std::max(budget.fallback_bytes, fallback_bytes);
    device.peak_size = std::max(device.peak_size, fallback_bytes);
}

static Result<GraphMemoryPlan> plan_workspace(const CompiledModel& compiled, const VkWorkspacePlan& fixed,
                                              uint32_t context_tokens, uint32_t submission_rows,
                                              WorkspaceBudget& budget)
{
    std::vector<GraphMemoryBuffer> buffers;
    std::vector<GraphMemorySubmission> submissions;
    const auto plan_region = [&](uint32_t max_rows, uint64_t fixed_bytes) -> Result<GraphMemoryPlan> {
        buffers.clear();
        submissions.clear();
        auto ret = append_graph_region_memory(compiled, compiled.net, fixed.rows, fixed.logits_rows, context_tokens,
                                              1, 0, buffers, submissions, max_rows, fixed_bytes, !fixed_bytes);
        if (!ret)
            return ret.error();
        if (!fixed_bytes)
        {
            // Attention is a single-node submission. Its private scratch
            // expires there, but graph edges into the FFN reach its fence.
            for (auto& range : submissions)
                if (range.first_node < range.last_node)
                    ++range.first_node;
        }
        return plan_graph_memory(buffers, submissions);
    };
    // Binding happens before any recording. On failure the same
    // arena serves the attention and FFN of each layer in turn.
    auto fallback = plan_region(1, 0);
    if (!fallback)
        return fallback.error();
    auto packed = plan_region(submission_rows, fixed.bytes);
    if (!packed)
        return packed.error();
    auto& peak = packed.value().devices.front();
    if (fallback.value().devices.size() != 1 || fallback.value().devices.front().device_index != peak.device_index)
        return Error{ErrorCode::InvalidModel, "packed submission spans multiple devices"};
    update_workspace_budget(budget, peak, fixed.rows, buffers.front().size, fallback.value().devices.front().peak_size);
    return std::move(packed).value();
}

Result<ModelGraphMemoryPlan> plan_model_graph_memory(const CompiledModel& compiled, uint32_t prefill_rows,
                                                     uint32_t sequence_count, uint32_t context_tokens,
                                                     uint32_t submission_rows_override, PrefillMode prefill)
{
    if (prefill_rows == 0 || sequence_count == 0)
        return Error{ErrorCode::InvalidArgument, "graph memory planning requires nonzero prefill rows and sequence count"};
    for (const Net* graph : {&compiled.net, &compiled.speculative.net})
        if (!graph->layers.empty())
        {
            auto valid = graph->validate_order();
            if (!valid)
                return valid.error();
        }
    ModelGraphMemoryPlan result;
    result.prefill_rows = prefill_rows;
    result.sequence_count = sequence_count;
    result.context_tokens = std::max(prefill_rows, context_tokens);
    uint32_t host_output_rows = 0;
    for (const Net* graph : {&compiled.net, &compiled.speculative.net})
        if (std::any_of(graph->layers.begin(), graph->layers.end(), [](const Layer& node) {
                return node.kind == LayerKind::LmHead && node.backend == ExecutionBackend::Vulkan;
            }))
        {
            host_output_rows = std::max({host_output_rows, prefill_rows, sequence_count});
            if (graph == &compiled.speculative.net)
                host_output_rows = std::max(host_output_rows, compiled.speculative.block_size);
        }
    if (host_output_rows != 0)
    {
        const auto slot_size = plan_host_output_slot_size(host_output_rows, compiled.descriptor.vocabulary_size);
        if (!slot_size)
            return slot_size.error();
        if (slot_size.value() > UINT64_MAX / 2)
            return Error{ErrorCode::InvalidArgument, "Vulkan host output workspace exceeds the allocation range"};
        result.host_output_slot_size = slot_size.value();
        result.host_output_workspace_size = slot_size.value() * 2;
    }
    const uint64_t total_nodes = static_cast<uint64_t>(compiled.net.layers.size()) + compiled.speculative.net.layers.size();
    if (total_nodes > UINT32_MAX)
        return Error{ErrorCode::InvalidModel, "graph memory schedule exceeds the node position range"};
    const uint32_t submission_rows = submission_rows_override ? submission_rows_override : compiled.submission_rows();
    const bool resident_chain = submission_rows != 0 && !compiled.net.layer_plans.empty();
    const bool use_packed = resident_chain && prefill != PrefillMode::Unpacked
                            && has_flag(compiled.opt.optimization_flags, OptimizationVulkanPackedSubmission)
                            && compiled.speculative.net.layers.empty()
                            && (!compiled.resident_bank_layers || compiled.resident_bank_layers == compiled.net.layer_plans.size());
    const bool use_packed_moe = compiled.gated_residual_chain && !resident_chain
                                && has_flag(compiled.opt.optimization_flags, OptimizationVulkanPackedSubmission);
    VkWorkspacePlan fixed;
    std::vector<VkWorkspacePlan> moe_plans;
    std::vector<GraphMemoryBuffer> buffers;
    std::vector<GraphMemorySubmission> submissions;
    const auto plan_shape = [&](uint32_t rows, bool decode) -> Result<GraphMemoryPlan> {
        // A batch of independent sessions cannot share the resident slices.
        if (use_packed && (!decode || sequence_count == 1))
        {
            const uint32_t logits_rows = prefill == PrefillMode::AllLogits ? rows : 1;
            fixed.create(compiled, rows, logits_rows);
            if (fixed.bytes)
            {
                result.packed.logits_rows = prefill == PrefillMode::AllLogits ? prefill_rows : 1;
                return plan_workspace(compiled, fixed, result.context_tokens, submission_rows, result.packed);
            }
        }
        buffers.clear();
        submissions.clear();
        // The gated head slices the last hidden row before projecting logits,
        // including when a bank is unavailable or its parent cannot bind.
        const uint32_t logits_rows = use_packed_moe && !decode && prefill == PrefillMode::LastLogits ? 1 : rows;
        const uint64_t fixed_bytes = use_packed_moe ? VkWorkspacePlan::create_moe(compiled, rows, moe_plans) : 0;
        const bool split_moe = fixed_bytes && rows > GatedResidualWorkspace_vulkan::direct_bank_rows;
        auto ret = append_graph_region_memory(compiled, compiled.net, rows, logits_rows,
                                              result.context_tokens, sequence_count, 0, buffers, submissions,
                                              submission_rows, 0, false, split_moe ? &moe_plans : nullptr);
        if (!ret)
            return ret.error();
        // Target and draft graphs execute serially, sharing the same arena.
        // Draft verification can record one full speculative block at once.
        const uint32_t draft_rows = std::max(rows, compiled.speculative.block_size);
        ret = append_graph_region_memory(compiled, compiled.speculative.net,
                                         draft_rows, draft_rows,
                                         result.context_tokens, sequence_count, static_cast<uint32_t>(compiled.net.layers.size()), buffers, submissions,
                                         submission_rows);
        if (!ret)
            return ret.error();
        auto plan = plan_graph_memory(buffers, submissions);
        if (!plan)
            return plan.error();
        if (!use_packed_moe)
            return std::move(plan).value();

        auto& budget = result.packed;
        budget.logits_rows = prefill == PrefillMode::LastLogits ? 1 : prefill_rows;
        if (!fixed_bytes)
            return std::move(plan).value();

        // Bank availability is decided after initial admission. Keep the
        // unbound graph for streaming and failed bindings.
        buffers.clear();
        submissions.clear();
        ret = append_graph_region_memory(compiled, compiled.net, rows, logits_rows, result.context_tokens,
                                         sequence_count, 0, buffers, submissions, 0, fixed_bytes);
        if (!ret) return ret.error();
        auto dynamic = plan_graph_memory(buffers, submissions);
        if (!dynamic) return dynamic.error();
        if (dynamic.value().devices.size() != 1)
            return Error{ErrorCode::InvalidModel, "gated submission spans multiple devices"};
        const auto& region = dynamic.value().devices.front();
        // Two private recordings may coexist until the preceding queue
        // fence. Either slot can independently fall back before recording.
        const bool overlap = rows <= GatedResidualWorkspace_vulkan::direct_bank_rows && compiled.opt.num_concurrent_sessions <= 1;
        const uint64_t num_slots = overlap ? 2 : 1;
        for (auto& peak : plan.value().devices)
        {
            if (peak.device_index != region.device_index) continue;
            const uint64_t fallback = saturating_multiply_u64(num_slots, peak.peak_size);
            peak.peak_size = saturating_multiply_u64(num_slots, saturating_add_u64(fixed_bytes, region.peak_size));
            if (peak.peak_size == UINT64_MAX || fallback == UINT64_MAX)
                return Error{ErrorCode::InvalidArgument, "gated workspace exceeds allocation range"};
            update_workspace_budget(budget, peak, rows, fixed_bytes * num_slots, fallback);
        }
        return std::move(plan).value();
    };
    for (bool decode : {false, true})
    {
        auto plan = plan_shape(decode ? sequence_count : prefill_rows, decode);
        if (!plan)
            return plan.error();
        (decode ? result.decode : result.prefill) = std::move(plan).value();
    }
    if (resident_chain || use_packed_moe)
    {
        // Smaller row counts record more layers before a fence. A reservation
        // for P rows therefore needs the peak envelope across all distinct
        // layer-chunk transitions and packing/CM2 boundaries, not just P.
        std::vector<uint32_t> shapes;
        const uint32_t enumerated = std::min(prefill_rows, submission_rows);
        const uint32_t layer_count = static_cast<uint32_t>(compiled.net.layer_plans.size());
        for (uint32_t base : {1u, 7u, 8u, 15u, 16u, enumerated})
            if (base <= enumerated)
                shapes.push_back(base);
        const auto add_boundary = [&](uint32_t rows) {
            shapes.push_back(rows);
            const uint32_t pack4_rows = rows - rows % 4;
            if (pack4_rows) shapes.push_back(pack4_rows);
            if (pack4_rows == rows) shapes.push_back(rows - 1);
        };
        const uint32_t max_chunk = std::min(layer_count, submission_rows);
        for (uint32_t chunk = 1; chunk <= max_chunk; ++chunk)
            add_boundary(std::min(enumerated, submission_rows / chunk));
        if (prefill_rows > enumerated) add_boundary(prefill_rows);

        // A shorter prefill can lose the fixed SDPA slot while still
        // seeing the full admitted context. Cover the last such height
        // and its pack4 neighbour before publishing the shape envelope.
        if (resident_chain && result.packed.fixed_bytes)
        {
            for (const auto& layer : compiled.net.layer_plans)
            {
                const auto& attention = layer.attention;
                if (attention.kind != AttentionKind::Standard || has_flag(attention.flags, AttentionBlockQsa))
                    continue;
                const auto config = attn_vk_config(compiled, attention, layer.vulkan_device_index);
                if (config.kv_dtype == DType::Float32) continue;
                const uint64_t first = Attention_vulkan::sdpa_slot_rows(config, result.context_tokens, fixed.alignment);
                if (first > 1 && first <= prefill_rows) add_boundary(static_cast<uint32_t>(first - 1));
            }
        }
        if (use_packed_moe && prefill_rows > GatedResidualWorkspace_vulkan::direct_bank_rows)
            shapes.push_back(GatedResidualWorkspace_vulkan::direct_bank_rows);
        std::sort(shapes.begin(), shapes.end());
        shapes.erase(std::unique(shapes.begin(), shapes.end()), shapes.end());
        for (uint32_t rows : shapes)
        {
            if (rows == prefill_rows)
                continue;
            auto plan = plan_shape(rows, false);
            if (!plan)
                return plan.error();
            for (const auto& device : plan.value().devices)
            {
                auto target = std::find_if(result.prefill.devices.begin(), result.prefill.devices.end(), [&](const GraphMemoryDevice& candidate) {
                    return candidate.device_index == device.device_index;
                });
                if (target == result.prefill.devices.end())
                    result.prefill.devices.push_back(device);
                else
                    target->peak_size = std::max(target->peak_size, device.peak_size);
            }
        }
    }
    std::map<uint32_t, uint64_t> states;
    std::map<uint32_t, uint64_t> growth;
    std::vector<uint64_t> resident_growth(compiled.net.layer_plans.size(), 0);
    for (const Net* graph : {&compiled.net, &compiled.speculative.net})
        for (const Layer& node : graph->layers)
        {
            if (node.kind != LayerKind::Attention || node.backend != ExecutionBackend::Vulkan
                || node.plan_index >= graph->layer_plans.size())
                continue;
            const CompiledLayerPlan& layer = graph->layer_plans[node.plan_index];
            uint64_t bytes = attention_session_state_size(compiled, layer.attention, layer.vulkan_device_index,
                                                          result.context_tokens, prefill_rows);
            if (layer.attention.kind == AttentionKind::Standard)
            {
                // Contiguous caches carry a growth margin in the capacity and
                // do not reserve a copy; sliding rings keep their previous half.
                if (layer.attention.sliding_window != 0)
                {
                    const uint64_t previous = result.context_tokens > 16
                                                  ? attention_session_state_size(compiled, layer.attention, layer.vulkan_device_index,
                                                                                 std::max(1u, result.context_tokens / 2), prefill_rows)
                                                  : 0;
                    if (resident_chain && graph == &compiled.net)
                        resident_growth[node.plan_index] = previous;
                    else
                        growth[layer.vulkan_device_index] = std::max(growth[layer.vulkan_device_index], previous);
                }
            }
            else if (layer.attention.kind == AttentionKind::GatedDeltaNet || layer.attention.kind == AttentionKind::Mamba2)
            {
                bytes = recurrent_graph_bytes(compiled, bytes);
            }
            else if (layer.attention.kind == AttentionKind::MultiHeadLatent)
            {
                bytes /= 2;
                const uint64_t previous = attention_session_state_size(compiled, layer.attention, layer.vulkan_device_index,
                                                                       std::max(1u, result.context_tokens / 2), prefill_rows)
                                          / 2;
                growth[layer.vulkan_device_index] = std::max(growth[layer.vulkan_device_index], previous);
            }
            uint64_t& total = states[layer.vulkan_device_index];
            total = saturating_add_u64(total, bytes);
            if (total == UINT64_MAX)
                return Error{ErrorCode::InvalidArgument, "Vulkan graph Session state exceeds the allocation range"};
        }
    if (resident_chain)
    {
        // Every growing KV ring in a recorded chunk retains its old backing
        // until the common fence. Cover each row-dependent chunk partition;
        // one-layer-at-a-time growth is insufficient for a resident decode.
        std::vector<uint32_t> chunks{1};
        const uint32_t max_chunk = static_cast<uint32_t>(std::min<size_t>(compiled.net.layer_plans.size(), submission_rows));
        for (uint32_t chunk_target = 1; chunk_target <= max_chunk; ++chunk_target)
        {
            const uint32_t rows = std::max(1u, submission_rows / chunk_target);
            const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(compiled.net.layer_plans.size(),
                                                                          std::max(1u, submission_rows / rows)));
            if (std::find(chunks.begin(), chunks.end(), chunk) == chunks.end())
                chunks.push_back(chunk);
        }
        for (uint32_t chunk : chunks)
            for (size_t first = 0; first < resident_growth.size(); first += chunk)
            {
                uint64_t previous = 0;
                for (size_t index = first; index < std::min(resident_growth.size(), first + chunk); ++index)
                    previous = saturating_add_u64(previous, resident_growth[index]);
                const uint32_t device = compiled.net.layer_plans[first].vulkan_device_index;
                growth[device] = std::max(growth[device], previous);
            }
    }
    for (const auto& state_item : states)
    {
        const uint32_t device = state_item.first;
        const uint64_t bytes = state_item.second;
        const uint64_t peak = saturating_add_u64(bytes, growth[device]);
        if (peak == UINT64_MAX)
            return Error{ErrorCode::InvalidArgument, "Vulkan graph Session state exceeds the allocation range"};
        result.session_state.push_back({device, peak});
    }
    return result;
}

} // namespace moe
} // namespace ncnn
