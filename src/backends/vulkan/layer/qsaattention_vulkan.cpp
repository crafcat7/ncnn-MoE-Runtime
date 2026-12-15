#include "backends/vulkan/layer/qsaattention_vulkan.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/kv_alloc.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/linear/dense_projection.h"
#include "backends/vulkan/linear/qnk.h"
#include "kernels/statecache.h"
#include "kernels/vulkan/qsa_attention.comp.hex.h"
#include "kernels/vulkan/qsa_attention_prefill.comp.hex.h"
#include "kernels/vulkan/qsa_attention_merge.comp.hex.h"
#include "kernels/vulkan/qsa_cache_write.comp.hex.h"
#include "kernels/vulkan/qsa_copy.comp.hex.h"
#include "kernels/vulkan/qsa_norm_rope.comp.hex.h"
#include "kernels/vulkan/qsa_pool.comp.hex.h"
#include "kernels/vulkan/qsa_scores.comp.hex.h"
#include "kernels/vulkan/qsa_select.comp.hex.h"
#include "ncnn/moe/platform.h"
#include "storage/weightstore.h"
#include "ncnn/moe/compat.h"

#include <gpu.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace ncnn {
namespace moe {

class QsaAttentionWork_vulkan::Implementation
{
public:
    LayerCache* cache = nullptr;
    std::shared_ptr<QsaCache_vulkan> original;
    std::shared_ptr<QsaCache_vulkan> next;
    uint64_t previous_tokens = 0;
    std::vector<ncnn::VkMat> storage;
    uint64_t dispatches = 0;
    bool committed = false;
};

class QsaAttention_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    ncnn::Option opt;
    AttentionBlockPlan plan;
    uint32_t hidden = 0;
    float concentration = 1.0f;
    std::shared_ptr<QnkLinear_vulkan> fused_qkvgi;
    // One projection family slot per architecture weight. Each slot resolves to
    // the FP8 macro operator or the Qn_K operator from that weight's dtype, so
    // a layer may mix blockwise FP8 and Qn_K/BF16/F32/INT4 projections.
    DenseProjection query;
    DenseProjection key;
    DenseProjection value;
    DenseProjection gate;
    DenseProjection index;
    DenseProjection output;
    std::shared_ptr<RmsNorm_vulkan> norm;
    ncnn::VkMat query_norm;
    ncnn::VkMat key_norm;
    ncnn::VkMat index_query_norm;
    ncnn::VkMat index_key_norm;
    ncnn::VkMat frequency;
    ncnn::VkMat dummy_i32;
    std::shared_ptr<ncnn::Pipeline> norm_rope_pipeline;
    std::shared_ptr<ncnn::Pipeline> cache_write_pipeline;
    std::shared_ptr<ncnn::Pipeline> pool_pipeline;
    std::shared_ptr<ncnn::Pipeline> scores_pipeline;
    std::shared_ptr<ncnn::Pipeline> select_pipeline;
    std::shared_ptr<ncnn::Pipeline> attention_pipeline;
    // Dense causal prefill flash attention (query-tiled cooperative matrices).
    std::shared_ptr<ncnn::Pipeline> prefill_pipeline;
    uint32_t prefill_br = 0;
    uint32_t prefill_bc = 0;
    std::shared_ptr<ncnn::Pipeline> merge_pipeline;
    std::shared_ptr<ncnn::Pipeline> copy_pipeline;
    // Reused by record_forward under context->command_mutex().
    mutable std::vector<ncnn::VkMat> bindings;
    mutable std::vector<unsigned char> readonly;
    mutable std::vector<ncnn::vk_constant_type> constants;
    mutable std::vector<int32_t> mrope_i32;
};

QsaAttention_vulkan::QsaAttention_vulkan()
    : d(new Implementation)
{
}

QsaAttention_vulkan::~QsaAttention_vulkan()
{
}

QsaAttentionWork_vulkan::QsaAttentionWork_vulkan()
    : d(new Implementation)
{
}

QsaAttentionWork_vulkan::~QsaAttentionWork_vulkan()
{
}

uint64_t QsaCache_vulkan::allocated_bytes() const noexcept
{
    return static_cast<uint64_t>(keys.total()) * keys.elemsize
           + static_cast<uint64_t>(values.total()) * values.elemsize
           + static_cast<uint64_t>(index_raw.total()) * index_raw.elemsize
           + static_cast<uint64_t>(pooled_keys.total()) * pooled_keys.elemsize;
}

void QsaCache_vulkan::rollback(uint32_t target_tokens) noexcept
{
#if NCNN_MOE_WITH_VULKAN
    if (target_tokens < token_count)
        token_count = target_tokens;
#else
    (void)target_tokens;
#endif
}

bool QsaAttentionWork_vulkan::commit()
{
    if (d->committed || !d->cache || !d->next
        || d->cache->qsa_device_state != d->original
        || d->cache->token_count != d->previous_tokens)
        return false;

    LayerCache& cache = *d->cache;
    const uint64_t previous_bytes = d->original ? d->original->allocated_bytes() : 0;
    cache.device_allocated_size = cache.device_allocated_size - std::min(cache.device_allocated_size, previous_bytes)
                                  + d->next->allocated_bytes();
    cache.qsa_device_state = d->next;
    cache.start_position = d->next->start_position;
    cache.token_count = d->next->token_count;
    cache.capacity_tokens = d->next->capacity;
    cache.first_slot = 0;
    cache.columns = d->next->columns;
    cache.dtype = d->next->dtype;
    record_standard_cache_transaction_rows(cache, d->next->token_count - d->previous_tokens);
    // The device is authoritative; there is no duplicate CPU prefix.
    cache.keys.clear();
    cache.values.clear();
    cache.bfloat16_keys.clear();
    cache.bfloat16_values.clear();
    cache.qsa_block_keys.clear();
    cache.qsa_index_key_tail.clear();

    auto& counters = d->next->context->runtime_state();
    counters.dispatches += d->dispatches;
    ++counters.attention_blocks;
    ++counters.attention_device_rope_fusions;
    ++counters.kv_ring_appends;
    if (!d->original || d->original->capacity != d->next->capacity)
        ++counters.kv_ring_resizes;

    d->committed = true;
    return true;
}

static bool qsa_matrix(ncnn::VkMat& target, uint32_t columns, uint32_t rows, VulkanContext& context, bool kv = false)
{
    ncnn::VkAllocator* allocator = kv && context.kv_allocator()
                                       ? static_cast<ncnn::VkAllocator*>(context.kv_allocator())
                                       : context.blob_allocator();
    target.create(static_cast<int>(columns), static_cast<int>(rows), sizeof(float), allocator);
    return !target.empty();
}

static bool supports_qsa_prefill_cm2_matrix(const ncnn::GpuInfo& info, uint32_t workgroup_size,
                                            uint32_t m, uint32_t n, uint32_t k) noexcept
{
    if (!info.support_VK_KHR_cooperative_matrix() || !info.support_bf16_storage()
        || !info.support_VK_KHR_shader_bfloat16() || !info.support_bf16_cooperative_matrix()
        || !info.support_VK_NV_cooperative_matrix2())
        return false;
    const auto& features = info.queryCooperativeMatrix2FeaturesNV();
    const auto& properties = info.queryCooperativeMatrix2PropertiesNV();
    if (!features.cooperativeMatrixWorkgroupScope
        || !features.cooperativeMatrixFlexibleDimensions
        || !features.cooperativeMatrixReductions
        || !features.cooperativeMatrixConversions
        || !features.cooperativeMatrixPerElementOperations
        || !features.cooperativeMatrixTensorAddressing
        || properties.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize < workgroup_size
        || properties.cooperativeMatrixWorkgroupScopeReservedSharedMemory > info.max_shared_memory_size()
        || properties.cooperativeMatrixFlexibleDimensionsMaxDimension < std::max(m, std::max(n, k))
        || info.max_workgroup_invocations() < workgroup_size
        || info.max_workgroup_size_x() < workgroup_size
        || (info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_BASIC_BIT) == 0)
        return false;
    for (const auto& property : info.queryCooperativeMatrixFlexibleDimensionsSubPropertiesNV())
    {
        if (property.scope == VK_SCOPE_WORKGROUP_KHR
            && property.workgroupInvocations == workgroup_size
            && property.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR
            && property.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR
            && property.CType == VK_COMPONENT_TYPE_FLOAT32_KHR
            && property.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
            && property.MGranularity != 0 && property.NGranularity != 0 && property.KGranularity != 0
            && m % property.MGranularity == 0 && n % property.NGranularity == 0
            && k % property.KGranularity == 0)
            return true;
    }
    return false;
}

static bool create_qsa_prefill_cm2_pipeline(const std::shared_ptr<VulkanContext>& context,
                                            const ncnn::Option& option,
                                            uint32_t br, uint32_t bc, uint32_t head_dimension,
                                            bool kv_bfloat16,
                                            std::shared_ptr<ncnn::Pipeline>& destination)
{
    const uint64_t variant = UINT64_C(0x4000000000000000)
                             | static_cast<uint64_t>(head_dimension)
                             | (static_cast<uint64_t>(br) << 12)
                             | (static_cast<uint64_t>(bc) << 24)
                             | (static_cast<uint64_t>(kv_bfloat16 ? 1u : 0u) << 36);
    ncnn::Option compile_option = make_vk_opt(*context);
    compile_option.use_bf16_storage = true;
    std::vector<ncnn::vk_specialization_type> specs(4);
    specs[0].u32 = br;
    specs[1].u32 = bc;
    specs[2].u32 = head_dimension;
    specs[3].u32 = kv_bfloat16 ? 1u : 0u;
    return create_pipeline(context, qsa_attention_prefill_shader,
                           static_cast<int>(sizeof(qsa_attention_prefill_shader) - 1),
                           compile_option, 0, variant, 128, destination, specs, 32);
}

std::shared_ptr<QsaAttention_vulkan> QsaAttention_vulkan::create(const WeightStore& weights,
                                                                 const AttentionBlockPlan& plan,
                                                                 uint32_t device_index,
                                                                 const VulkanRuntimePtr& runtime,
                                                                 uint64_t optimization_flags)
{
    const uint32_t rope_dimension = plan.rope_head_dimension == 0 ? plan.head_dimension : plan.rope_head_dimension;
    const uint32_t index_rope_dimension = plan.rope_head_dimension == 0 ? plan.index_head_dimension : plan.rope_head_dimension;
    const uint32_t frequency_half = std::max(rope_dimension, index_rope_dimension) / 2;
    const uint32_t hidden = weights.at(plan.query_weight).shape[1];

    // Declare the owner before locking: on failure its pipeline deleters must
    // run after the command lock is released.
    auto result = std::shared_ptr<QsaAttention_vulkan>(new QsaAttention_vulkan);
    auto& impl = *result->d;
    impl.plan = plan;
    impl.hidden = hidden;

    const bool has_gate = has_flag(plan.flags, AttentionBlockOutputGate);
    const auto is_float8 = [&weights](TensorHandle handle) {
        return handle < weights.size() && weights.at(handle).dtype == DType::Float8E4M3;
    };
    const auto dense_projection = [&](TensorHandle weight, TensorHandle bias) {
        return DenseProjection::create(weights.at(weight),
                                       bias < weights.size() ? &weights.at(bias) : nullptr,
                                       device_index, runtime, optimization_flags);
    };
    // The Qn_K fused projection cannot consume blockwise FP8 weights. When every
    // fused input is non-F8 the fused operator still applies; mixing families
    // falls back to one independently selected projection per weight.
    bool fused_eligible = !is_float8(plan.query_weight) && !is_float8(plan.key_weight)
                          && !is_float8(plan.value_weight) && !is_float8(plan.qsa_query_key_weight);
    if (has_gate)
        fused_eligible = fused_eligible && !is_float8(plan.output_gate_weight);
    if (fused_eligible)
    {
        std::vector<const TensorData*> fuse_matrices = {
            &weights.at(plan.query_weight),
            &weights.at(plan.key_weight),
            &weights.at(plan.value_weight),
            &weights.at(plan.qsa_query_key_weight),
        };
        std::vector<const TensorData*> fuse_biases = {
            plan.query_bias < weights.size() ? &weights.at(plan.query_bias) : nullptr,
            plan.key_bias < weights.size() ? &weights.at(plan.key_bias) : nullptr,
            plan.value_bias < weights.size() ? &weights.at(plan.value_bias) : nullptr,
            nullptr,
        };
        if (has_gate)
        {
            fuse_matrices.push_back(&weights.at(plan.output_gate_weight));
            fuse_biases.push_back(nullptr);
        }
        impl.fused_qkvgi = QnkLinear_vulkan::create_fused(fuse_matrices, fuse_biases,
                                                          device_index, runtime, optimization_flags);
    }
    impl.output = dense_projection(plan.output_weight, plan.output_bias);
    if (!impl.fused_qkvgi)
    {
        impl.query = dense_projection(plan.query_weight, plan.query_bias);
        impl.key = dense_projection(plan.key_weight, plan.key_bias);
        impl.value = dense_projection(plan.value_weight, plan.value_bias);
        impl.index = dense_projection(plan.qsa_query_key_weight, invalid_tensor_handle);
        if (has_gate)
            impl.gate = dense_projection(plan.output_gate_weight, invalid_tensor_handle);
        if (!impl.query.valid() || !impl.key.valid() || !impl.value.valid() || !impl.index.valid()
            || (has_gate && !impl.gate.valid()))
            return {};
    }
    if (!impl.output.valid())
        return {};

    impl.context = impl.output.context();
    impl.opt = impl.output.option();

    if (plan.pre_attention_norm_weight != invalid_tensor_handle)
    {
        impl.norm = RmsNorm_vulkan::create(weights.at(plan.pre_attention_norm_weight), plan.norm_epsilon,
                                           plan.norm_weight_offset, impl.context, impl.opt);
        if (!impl.norm)
            return {};
    }

    std::array<ncnn::Mat, 6> upload;
    if (!prepare_float_upload(weights.at(plan.query_norm_weight), upload[0])
        || !prepare_float_upload(weights.at(plan.key_norm_weight), upload[1])
        || !prepare_float_upload(weights.at(plan.qsa_query_norm_weight), upload[2])
        || !prepare_float_upload(weights.at(plan.qsa_key_norm_weight), upload[3]))
        return {};

    upload[4].create(static_cast<int>(frequency_half), sizeof(float));
    upload[5].create(3, sizeof(int32_t));
    if (upload[4].empty() || upload[5].empty())
        return {};
    upload[5].fill<int32_t>(0);

    float* frequencies = upload[4];
    std::fill_n(frequencies, frequency_half, 0.0f);
    const float factor = plan.rope_scaling_factor;
    const uint32_t rope_half = rope_dimension / 2;
    const float half = static_cast<float>(rope_half);
    float low = 0.0f;
    float high = 0.0f;
    if (factor > 1.0f)
    {
        if (plan.initial_context_length == 0 || plan.rope_ntk_alpha <= 0.0f || plan.rope_ntk_beta <= 0.0f)
            return {};
        impl.concentration = 0.1f * std::log(factor) + 1.0f;
        low = half * std::log(static_cast<float>(plan.initial_context_length) / (plan.rope_ntk_beta * 2.0f * 3.14159265358979323846f)) / std::log(plan.rope_theta);
        high = half * std::log(static_cast<float>(plan.initial_context_length) / (plan.rope_ntk_alpha * 2.0f * 3.14159265358979323846f)) / std::log(plan.rope_theta);
        if (low == high)
            return {};
    }

    for (uint32_t index = 0; index < rope_half; ++index)
    {
        const float frequency = std::pow(plan.rope_theta, static_cast<float>(2 * index) / static_cast<float>(rope_dimension));
        float inverse = 1.0f / frequency;
        if (factor > 1.0f)
        {
            const float ramp = clamp_f32((static_cast<float>(index) - low) / (high - low), 0.0f, 1.0f);
            inverse = (1.0f / (factor * frequency)) * ramp + inverse * (1.0f - ramp);
        }
        frequencies[index] = inverse;
    }

    Mutex& cmd_mutex = impl.context->command_mutex();
    cmd_mutex.lock();
    bool ok = false;
    try
    {
        const auto& prefill_info = impl.context->device()->info;
        if ((plan.kv_cache_dtype == DType::BFloat16 || plan.kv_cache_dtype == DType::Float32)
            && plan.head_dimension != 0 && plan.head_count != 0 && plan.kv_head_count != 0
            && plan.head_count % plan.kv_head_count == 0 && prefill_info.subgroup_size() == 32)
        {
            const uint32_t br = plan.head_dimension >= 256u ? 32u : 64u;
            const uint32_t bc = br;
            if (supports_qsa_prefill_cm2_matrix(prefill_info, 128u, br, bc, plan.head_dimension)
                && supports_qsa_prefill_cm2_matrix(prefill_info, 128u, br, plan.head_dimension, bc)
                && supports_qsa_prefill_cm2_matrix(prefill_info, 128u, br, bc, bc)
                && create_qsa_prefill_cm2_pipeline(impl.context, impl.opt, br, bc, plan.head_dimension,
                                                   plan.kv_cache_dtype == DType::BFloat16,
                                                   impl.prefill_pipeline))
            {
                impl.prefill_br = br;
                impl.prefill_bc = bc;
            }
        }
        if (create_pipeline(impl.context, qsa_norm_rope_shader, static_cast<int>(sizeof(qsa_norm_rope_shader) - 1),
                            impl.opt, 0, 0, 32, impl.norm_rope_pipeline)
            && create_pipeline(impl.context, qsa_cache_write_shader, static_cast<int>(sizeof(qsa_cache_write_shader) - 1),
                               impl.opt, 0, 0, 32, impl.cache_write_pipeline)
            && create_pipeline(impl.context, qsa_pool_shader, static_cast<int>(sizeof(qsa_pool_shader) - 1),
                               impl.opt, 0, 0, 32, impl.pool_pipeline)
            && create_pipeline(impl.context, qsa_scores_shader, static_cast<int>(sizeof(qsa_scores_shader) - 1),
                               impl.opt, 0, 0, 32, impl.scores_pipeline)
            && create_pipeline(impl.context, qsa_select_shader, static_cast<int>(sizeof(qsa_select_shader) - 1),
                               impl.opt, 0, 0, 32, impl.select_pipeline)
            && create_pipeline(impl.context, qsa_attention_shader, static_cast<int>(sizeof(qsa_attention_shader) - 1),
                               impl.opt, 0, 0, 32, impl.attention_pipeline)
            && create_pipeline(impl.context, qsa_attention_merge_shader, static_cast<int>(sizeof(qsa_attention_merge_shader) - 1),
                               impl.opt, 0, 0, 32, impl.merge_pipeline)
            && create_pipeline(impl.context, qsa_copy_shader, static_cast<int>(sizeof(qsa_copy_shader) - 1),
                               impl.opt, 0, 0, 32, impl.copy_pipeline))
        {
            ncnn::VkWeightStagingAllocator staging(impl.context->device());
            ncnn::Option upload_opt = impl.opt;
            upload_opt.blob_vkallocator = impl.context->blob_allocator();
            upload_opt.workspace_vkallocator = impl.context->blob_allocator();
            upload_opt.staging_vkallocator = &staging;

            ncnn::VkTransfer command(impl.context->device());
            std::array<ncnn::VkMat*, 6> destination = {&impl.query_norm, &impl.key_norm,
                                                       &impl.index_query_norm, &impl.index_key_norm,
                                                       &impl.frequency, &impl.dummy_i32};
            for (size_t index = 0; index < upload.size(); ++index)
                command.record_upload(upload[index], *destination[index], upload_opt);
            if (command.submit_and_wait() == 0
                && !std::any_of(destination.begin(), destination.end(), [](const ncnn::VkMat* value) { return value->empty(); }))
            {
                for (ncnn::VkMat* value : destination)
                    rearm_read(*value);

                impl.bindings.reserve(7);
                impl.readonly.reserve(7);
                impl.constants.reserve(16);
                ok = true;
            }
        }
    }
    catch (...)
    {
        cmd_mutex.unlock();
        throw;
    }
    cmd_mutex.unlock();
    if (!ok)
        return {};
    return result;
}

std::vector<uint64_t> QsaAttention_vulkan::scratch_elements(const AttentionBlockPlan& plan,
                                                            uint32_t hidden_size,
                                                            uint32_t rows,
                                                            uint32_t context_tokens)
{
    const uint64_t query = saturating_multiply_u64(plan.head_count, plan.head_dimension);
    const uint64_t key = saturating_multiply_u64(plan.kv_head_count, plan.head_dimension);
    const uint64_t index = saturating_multiply_u64(saturating_add_u64(plan.index_head_count, 1),
                                                   plan.index_head_dimension);
    if (query == UINT64_MAX || key == UINT64_MAX || index == UINT64_MAX)
        return {UINT64_MAX};

    const uint64_t blocks = std::max<uint64_t>(1, context_tokens / std::max(1u, plan.compression_ratio));
    std::vector<uint64_t> elements = {hidden_size, query, key, key, index, query, key, index, blocks, 2, query};
    if (plan.output_gate_weight != invalid_tensor_handle)
        elements.push_back(query);

    for (uint64_t& count : elements)
    {
        count = saturating_multiply_u64(count, rows);
        if (count == UINT64_MAX)
            return {UINT64_MAX};
    }

    return elements;
}

uint64_t QsaAttention_vulkan::initial_state_bytes() const noexcept
{
    const uint64_t capacity = 16;
    const uint64_t columns = static_cast<uint64_t>(d->plan.kv_head_count) * d->plan.head_dimension;
    const uint64_t element_size = d->plan.kv_cache_dtype == DType::BFloat16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t index_raw_element = (d->plan.kv_cache_dtype == DType::BFloat16
                                        && (d->plan.index_head_dimension & 1u) == 0)
                                           ? sizeof(uint16_t)
                                           : sizeof(float);
    return capacity * columns * element_size * 2
           + capacity * d->plan.index_head_dimension * index_raw_element
           + std::max<uint64_t>(1, capacity / d->plan.compression_ratio)
                 * d->plan.index_head_dimension * sizeof(float);
}

const std::shared_ptr<VulkanContext>& QsaAttention_vulkan::context() const noexcept
{
    return d->context;
}

const ncnn::Option& QsaAttention_vulkan::option() const noexcept
{
    return d->opt;
}

bool QsaAttention_vulkan::record_forward(const ncnn::VkMat& input,
                                         LayerCache& cache,
                                         uint64_t position_offset,
                                         ncnn::VkMat& output,
                                         ncnn::VkCompute& command,
                                         QsaAttentionWork_vulkan& work,
                                         Span<const int64_t> mrope_positions) const
{
    const auto& impl = *d;
    const auto& plan = impl.plan;
    const uint32_t previous = static_cast<uint32_t>(cache.token_count);
    const uint32_t rows = static_cast<uint32_t>(input.h);
    const uint32_t total = previous + rows;
    const uint32_t columns = plan.kv_head_count * plan.head_dimension;
    const uint32_t query_columns = plan.head_count * plan.head_dimension;
    const uint32_t index_query_columns = plan.index_head_count * plan.index_head_dimension;
    const uint32_t index_columns = index_query_columns + plan.index_head_dimension;
    const bool packed_kv = plan.kv_cache_dtype == DType::BFloat16 && (columns & 1u) == 0;
    const bool packed_index = plan.kv_cache_dtype == DType::BFloat16 && (plan.index_head_dimension & 1u) == 0;
    const uint32_t cache_columns = packed_kv ? columns / 2 : columns;
    const uint32_t index_raw_columns = packed_index ? plan.index_head_dimension / 2 : plan.index_head_dimension;
    const uint32_t rope_dimension = plan.rope_head_dimension == 0 ? plan.head_dimension : plan.rope_head_dimension;
    const uint32_t index_rope_dimension = plan.rope_head_dimension == 0 ? plan.index_head_dimension : plan.rope_head_dimension;

    const bool use_mrope = has_flag(plan.flags, AttentionBlockMrope) && !mrope_positions.empty();
    if (use_mrope && mrope_positions.size() != static_cast<size_t>(rows) * 3)
        return false;

    auto original = cache.qsa_device_state;
    // Allocate persistent destinations and nonprojection scratch first. Once
    // recording begins, a false return requires the caller to discard the
    // command. Published cache metadata is only changed by work.commit().
    auto next = original ? std::make_shared<QsaCache_vulkan>(*original) : std::make_shared<QsaCache_vulkan>();
    next->context = impl.context;
    next->columns = columns;
    next->index_dimension = plan.index_head_dimension;
    next->compression_ratio = plan.compression_ratio;
    next->dtype = plan.kv_cache_dtype;
    next->start_position = previous == 0 ? position_offset : cache.start_position;
    next->token_count = total;

    const bool grow = !original || total > original->capacity;
    if (grow)
    {
        uint64_t capacity = original ? original->capacity : 16;
        while (capacity < total)
            capacity *= 2;
        next->capacity = static_cast<uint32_t>(capacity);
        if (!qsa_matrix(next->keys, cache_columns, next->capacity, *impl.context, true)
            || !qsa_matrix(next->values, cache_columns, next->capacity, *impl.context, true)
            || !qsa_matrix(next->index_raw, index_raw_columns, next->capacity, *impl.context, true)
            || !qsa_matrix(next->pooled_keys, plan.index_head_dimension, std::max(1u, next->capacity / plan.compression_ratio), *impl.context, true))
            return false;
    }

    const uint32_t blocks = total / plan.compression_ratio;
    const bool need_selection = blocks > plan.index_top_k;
    const uint32_t attended_tokens = need_selection
                                         ? (plan.index_top_k * plan.compression_ratio + (total - blocks * plan.compression_ratio))
                                         : total;
    uint32_t split_count = 1;
    if (rows == 1 && plan.head_dimension <= 256 && attended_tokens >= 256)
        split_count = attended_tokens >= 1024 ? 16u : 8u;

    ncnn::VkMat normalized = input;
    ncnn::VkMat qkvgi;
    ncnn::VkMat query;
    ncnn::VkMat key;
    ncnn::VkMat value;
    ncnn::VkMat index;
    ncnn::VkMat gate;
    ncnn::VkMat rotated_query;
    ncnn::VkMat rotated_key;
    ncnn::VkMat rotated_index;
    ncnn::VkMat scores;
    ncnn::VkMat cutoff;
    ncnn::VkMat selected_blocks;
    ncnn::VkMat partial_out;
    ncnn::VkMat partial_lse;
    ncnn::VkMat attended;
    ncnn::VkMat mrope_staging;
    ncnn::VkMat mrope_gpu;
    if (!qsa_matrix(rotated_query, query_columns, rows, *impl.context)
        || !qsa_matrix(rotated_key, columns, rows, *impl.context)
        || !qsa_matrix(rotated_index, index_query_columns, rows, *impl.context)
        || !qsa_matrix(attended, query_columns, rows, *impl.context))
        return false;
    if (need_selection
        && (!qsa_matrix(scores, std::max(1u, blocks), rows, *impl.context)
            || !qsa_matrix(cutoff, 2, rows, *impl.context)
            || !qsa_matrix(selected_blocks, plan.index_top_k, rows, *impl.context)))
        return false;
    if (!need_selection && !qsa_matrix(selected_blocks, 1, 1, *impl.context))
        return false;
    if (split_count > 1
        && (!qsa_matrix(partial_out, plan.head_dimension, split_count * plan.head_count, *impl.context)
            || !qsa_matrix(partial_lse, 2, split_count * plan.head_count, *impl.context)))
        return false;
    if (split_count == 1 && !qsa_matrix(partial_lse, 1, 1, *impl.context))
        return false;

    if (use_mrope)
    {
        std::vector<int32_t>& pos_i32 = impl.mrope_i32;
        pos_i32.resize(mrope_positions.size());
        for (size_t i = 0; i < mrope_positions.size(); ++i)
            pos_i32[i] = static_cast<int32_t>(mrope_positions[i]);
        if (!fill_staging_values(pos_i32.data(), pos_i32.size(), sizeof(int32_t),
                                 mrope_staging, impl.context->staging_allocator())
            || !record_mapped_upload(mrope_staging, mrope_gpu, command, impl.opt))
            return false;
    }

    // The recorder owns all referenced allocations until the caller's wait.
    auto& ticket = *work.d;
    ticket.cache = &cache;
    ticket.original = original;
    ticket.next = next;
    ticket.previous_tokens = previous;
    auto& storage = ticket.storage;
    auto& bindings = impl.bindings;
    auto& readonly = impl.readonly;
    auto& constants = impl.constants;

    const auto uints = [&](std::initializer_list<uint32_t> values) -> std::vector<ncnn::vk_constant_type>& {
        constants.resize(values.size());
        size_t index = 0;
        for (uint32_t value : values)
            constants[index++].u32 = value;
        return constants;
    };

    const auto record = [&](const std::shared_ptr<ncnn::Pipeline>& pipeline,
                            std::initializer_list<ncnn::VkMat> binding_values,
                            std::initializer_list<unsigned char> readonly_values,
                            const std::vector<ncnn::vk_constant_type>& push_constants,
                            uint32_t groups_x, uint32_t groups_y = 1) {
        // The command owns recorded descriptors; release the reusable VkMat references after each call.
        try
        {
            bindings.assign(binding_values.begin(), binding_values.end());
            readonly.assign(readonly_values.begin(), readonly_values.end());
            ncnn::VkMat dispatcher;
            // Flatten work into X/Z so full context blocks and large prefill chunks
            // also fit Vulkan's guaranteed 65535 workgroups per dimension.
            const uint64_t groups = static_cast<uint64_t>(groups_x) * groups_y;
            const uint32_t width = static_cast<uint32_t>(std::min<uint64_t>(groups, 65535));
            const uint32_t depth = static_cast<uint32_t>((groups + width - 1) / width);
            dispatcher.w = static_cast<int>(width * pipeline->local_size_x());
            dispatcher.h = 1;
            dispatcher.c = static_cast<int>(depth * pipeline->local_size_z());
            command.record_pipeline_readonly(pipeline.get(), bindings, readonly, push_constants, dispatcher);
        }
        catch (...)
        {
            bindings.clear();
            throw;
        }
        bindings.clear();
    };

    if (grow && original && previous != 0)
    {
        const auto copy = [&](const ncnn::VkMat& source, const ncnn::VkMat& target, uint32_t words) {
            if (words != 0)
            {
                record(impl.copy_pipeline, {source, target}, {1, 0},
                       uints({words, impl.copy_pipeline->local_size_x()}), (words + 31) / 32);
                ++ticket.dispatches;
            }
        };
        copy(original->keys, next->keys, previous * cache_columns);
        copy(original->values, next->values, previous * cache_columns);
        copy(original->index_raw, next->index_raw, previous * index_raw_columns);
        copy(original->pooled_keys, next->pooled_keys, (previous / plan.compression_ratio) * plan.index_head_dimension);
    }

    if (impl.norm && !impl.norm->record(input, normalized, command))
        return false;
    if (impl.norm)
        ++ticket.dispatches;

    const bool has_gate = has_flag(plan.flags, AttentionBlockOutputGate);
    uint32_t q_columns = query_columns;
    uint32_t q_offset = 0;
    uint32_t k_columns = columns;
    uint32_t k_offset = 0;
    uint32_t v_columns = columns;
    uint32_t v_offset = 0;
    uint32_t i_columns = index_columns;
    uint32_t i_offset = 0;
    uint32_t g_columns = query_columns;
    uint32_t g_offset = 0;
    if (impl.fused_qkvgi)
    {
        if (!impl.fused_qkvgi->record_forward(normalized, qkvgi, command))
            return false;
        ++ticket.dispatches;
        const uint32_t proj_columns = query_columns + columns * 2 + index_columns + (has_gate ? query_columns : 0);
        q_columns = proj_columns;
        q_offset = 0;
        k_columns = proj_columns;
        k_offset = query_columns;
        v_columns = proj_columns;
        v_offset = query_columns + columns;
        i_columns = proj_columns;
        i_offset = query_columns + columns * 2;
        g_columns = proj_columns;
        g_offset = i_offset + index_columns;
        query = qkvgi;
        key = qkvgi;
        value = qkvgi;
        index = qkvgi;
        gate = qkvgi;
    }
    else
    {
        if (!impl.query.record(normalized, query, command, storage)
            || !impl.key.record(normalized, key, command, storage)
            || !impl.value.record(normalized, value, command, storage)
            || !impl.index.record(normalized, index, command, storage)
            || (impl.gate.valid() && !impl.gate.record(normalized, gate, command, storage)))
            return false;
        ticket.dispatches += impl.query.dispatches() + impl.key.dispatches() + impl.value.dispatches()
                             + impl.index.dispatches() + (impl.gate.valid() ? impl.gate.dispatches() : 0);
        if (!impl.gate.valid())
            gate = query;
    }

    rearm_read(impl.query_norm);
    rearm_read(impl.key_norm);
    rearm_read(impl.index_query_norm);
    rearm_read(impl.index_key_norm);
    rearm_read(impl.frequency);
    rearm_read(impl.dummy_i32);

    const auto rotate = [&](const ncnn::VkMat& source, const ncnn::VkMat& norm,
                            const ncnn::VkMat& target, uint32_t heads, uint32_t dimension,
                            uint32_t source_columns, uint32_t source_offset, uint32_t active_rope_dim,
                            bool allow_mrope) {
        const bool mrope_on = allow_mrope && use_mrope;
        auto& push = uints({rows, heads, dimension, source_columns, source_offset, active_rope_dim,
                            static_cast<uint32_t>(position_offset), 0, 0, 0,
                            mrope_on ? 1u : 0u, plan.mrope_interleaved,
                            plan.mrope_section[0], plan.mrope_section[1], plan.mrope_section[2]});
        push[7].f = plan.norm_epsilon;
        push[8].f = plan.norm_weight_offset;
        push[9].f = impl.concentration;
        record(impl.norm_rope_pipeline,
               {source, norm, impl.frequency, target, mrope_on ? mrope_gpu : impl.dummy_i32},
               {1, 1, 1, 0, 1}, push, rows * heads);
        ++ticket.dispatches;
    };

    rotate(query, impl.query_norm, rotated_query, plan.head_count, plan.head_dimension, q_columns, q_offset, rope_dimension, true);
    rotate(key, impl.key_norm, rotated_key, plan.kv_head_count, plan.head_dimension, k_columns, k_offset, rope_dimension, true);
    rotate(index, impl.index_query_norm, rotated_index, plan.index_head_count, plan.index_head_dimension, i_columns, i_offset, index_rope_dimension, false);

    record(impl.cache_write_pipeline, {rotated_key, value, index, next->keys, next->values, next->index_raw},
           {1, 1, 1, 0, 0, 0},
           uints({rows, columns, v_columns, v_offset, i_columns, plan.index_head_dimension,
                  i_offset + index_query_columns, previous,
                  plan.kv_cache_dtype == DType::BFloat16 ? 1u : 0u,
                  impl.cache_write_pipeline->local_size_x()}),
           (std::max(rows * cache_columns, rows * index_raw_columns) + 31) / 32);
    ++ticket.dispatches;

    const uint32_t first_block = previous / plan.compression_ratio;
    if (blocks > first_block)
    {
        auto& push = uints({first_block, blocks - first_block, plan.index_head_dimension, plan.compression_ratio,
                            index_rope_dimension, static_cast<uint32_t>(next->start_position), 0, 0, 0,
                            plan.kv_cache_dtype == DType::BFloat16 ? 1u : 0u});
        push[6].f = plan.norm_epsilon;
        push[7].f = plan.norm_weight_offset;
        push[8].f = impl.concentration;
        record(impl.pool_pipeline, {next->index_raw, impl.index_key_norm, impl.frequency, next->pooled_keys},
               {1, 1, 1, 0}, push, blocks - first_block);
        ++ticket.dispatches;
    }

    if (need_selection)
    {
        record(impl.scores_pipeline, {rotated_index, next->pooled_keys, scores}, {1, 1, 0},
               uints({rows, blocks, plan.index_head_count, plan.index_head_dimension}), blocks, rows);
        record(impl.select_pipeline, {scores, cutoff, selected_blocks}, {1, 0, 0},
               uints({rows, blocks, previous, plan.compression_ratio, plan.index_top_k}), rows);
        ticket.dispatches += 2;
    }

    const ncnn::VkMat& attention_output_target = split_count > 1 ? partial_out : attended;
    bool attention_recorded = false;
    // Dense causal prefill (no sparse block selection, single KV split): query-tiled
    // cooperative-matrix flash attention over the same KV cache.
    if (impl.prefill_pipeline && split_count == 1 && !need_selection && rows >= 32u)
    {
        const uint32_t prefill_query_tiles = (rows + impl.prefill_br - 1u) / impl.prefill_br;
        auto& push = uints({rows, previous, total, plan.head_count, plan.kv_head_count,
                            plan.head_dimension, query_columns, columns,
                            has_gate ? g_columns : 0u, has_gate ? g_offset : 0u,
                            has_gate ? 1u : 0u, 0u});
        push[11].f = 1.0f / std::sqrt(static_cast<float>(plan.head_dimension));
        record(impl.prefill_pipeline,
               {rotated_query, next->keys, next->values, gate, attended},
               {1, 1, 1, 1, 0}, push, plan.head_count, prefill_query_tiles);
        ++ticket.dispatches;
        attention_recorded = true;
    }
    if (!attention_recorded)
    {
        record(impl.attention_pipeline,
               {rotated_query, next->keys, next->values, selected_blocks, gate, attention_output_target, partial_lse},
               {1, 1, 1, 1, 1, 0, 0},
               uints({rows, plan.head_count, plan.kv_head_count, plan.head_dimension, previous, plan.compression_ratio,
                      blocks, plan.index_top_k, plan.kv_cache_dtype == DType::BFloat16 ? 1u : 0u,
                      has_gate ? 1u : 0u, g_columns, g_offset, split_count}),
               plan.head_count, split_count > 1 ? split_count : rows);
        ++ticket.dispatches;
    }

    if (split_count > 1)
    {
        record(impl.merge_pipeline, {partial_out, partial_lse, gate, attended}, {1, 1, 1, 0},
               uints({plan.head_count, plan.head_dimension, split_count, has_gate ? 1u : 0u, g_offset}),
               plan.head_count, 1);
        ++ticket.dispatches;
    }

    if (!impl.output.record(attended, output, command, storage))
        return false;
    ++ticket.dispatches;

    for (const auto& mat : {input, normalized, qkvgi, query, key, value, index, gate, rotated_query, rotated_key,
                            rotated_index, scores, cutoff, selected_blocks, partial_out, partial_lse, attended,
                            mrope_staging, mrope_gpu, output})
    {
        if (!mat.empty())
            storage.push_back(mat);
    }
    return true;
}

} // namespace moe
} // namespace ncnn
