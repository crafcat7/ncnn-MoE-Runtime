#include "backends/vulkan/layer/qsaattention_vulkan.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/kv_alloc.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/layer/qsalayout.h"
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
#include "kernels/vulkan/qsa_pair_rotate_cache.comp.hex.h"
#include "kernels/vulkan/qsa_pool.comp.hex.h"
#include "kernels/vulkan/qsa_scores.comp.hex.h"
#include "kernels/vulkan/qsa_select.comp.hex.h"
#include "ncnn/moe/platform.h"
#include "storage/weightstore.h"
#include "ncnn/moe/compat.h"

#include <gpu.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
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
    uint64_t start_position = 0;
    uint32_t previous_tokens = 0;
    uint32_t rows = 0;
    uint32_t pooled_blocks = 0;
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
    float concentration = 1.0f;
    std::shared_ptr<QnkLinear_vulkan> fused_qkvgi;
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
    std::shared_ptr<ncnn::Pipeline> pair_cache_pipe;
    std::shared_ptr<ncnn::Pipeline> cache_write_pipeline;
    std::shared_ptr<ncnn::Pipeline> pool_pipeline;
    std::shared_ptr<ncnn::Pipeline> scores_pipeline;
    std::shared_ptr<ncnn::Pipeline> select_pipeline;
    std::shared_ptr<ncnn::Pipeline> attention_pipeline;
    // Dense causal prefill flash attention (query-tiled cooperative matrices).
    std::shared_ptr<ncnn::Pipeline> prefill_pipeline;
    uint32_t prefill_br = 0;
    std::shared_ptr<ncnn::Pipeline> merge_pipe;
    std::shared_ptr<ncnn::Pipeline> copy_pipeline;
    // Reused by record_forward under context->command_mutex().
    mutable std::vector<ncnn::vk_constant_type> constants;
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

void QsaAttentionWork_vulkan::release_scratch() noexcept
{
    d->storage.clear();
}

void QsaAttentionWork_vulkan::reset() noexcept
{
    Implementation& impl = *d;
    impl.cache = nullptr;
    impl.original.reset();
    impl.next.reset();
    impl.previous_tokens = 0;
    release_scratch();
    impl.dispatches = 0;
    impl.committed = false;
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
    if (compression_ratio)
        pooled_blocks = std::min(pooled_blocks, target_tokens / compression_ratio);
}

bool QsaAttentionWork_vulkan::commit()
{
    if (d->committed || !d->cache || !d->next
        || d->cache->qsa_device_state != d->original
        || d->cache->token_count != d->previous_tokens)
        return false;

    LayerCache& cache = *d->cache;
    auto& counters = d->next->context->runtime_state();
    if (d->next != d->original)
    {
        const uint64_t old_bytes = d->original ? d->original->allocated_bytes() : 0;
        cache.device_allocated_size -= std::min(cache.device_allocated_size, old_bytes);
        cache.device_allocated_size += d->next->allocated_bytes();
        cache.qsa_device_state = d->next;
        cache.capacity_tokens = d->next->capacity;
        cache.first_slot = 0;
        cache.columns = d->next->columns;
        cache.dtype = d->next->dtype;
        ++counters.kv_ring_resizes;
    }
    d->next->pooled_blocks = d->pooled_blocks;
    cache.start_position = d->start_position;
    cache.token_count += d->rows;
    record_standard_cache_transaction_rows(cache, d->rows);
    // The device is authoritative; there is no duplicate CPU prefix.
    cache.keys.clear();
    cache.values.clear();
    cache.bfloat16_keys.clear();
    cache.bfloat16_values.clear();
    cache.qsa_block_keys.clear();
    cache.qsa_index_key_tail.clear();

    counters.dispatches += d->dispatches;
    ++counters.attention_blocks;
    ++counters.attention_device_rope_fusions;
    ++counters.kv_ring_appends;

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

    // Declare the owner before locking: on failure its pipeline deleters must
    // run after the command lock is released.
    auto result = std::shared_ptr<QsaAttention_vulkan>(new QsaAttention_vulkan);
    auto& impl = *result->d;
    impl.plan = plan;

    const bool has_gate = has_flag(plan.flags, AttentionBlockOutputGate);
    // FP16 rounding can reorder nearly tied block scores. Keep BF16 weights
    // packed and use FP32 tiles throughout the QSA projections.
    const auto project = [&](const TensorData* matrix, const TensorData* bias) {
        if (matrix->dtype != DType::BFloat16)
            return DenseProjection::create(*matrix, bias, device_index, runtime, optimization_flags);

        DenseProjection op;
        op.qnk = QnkLinear_vulkan::create_with_allocator(*matrix, bias, device_index, nullptr, nullptr,
                                                         runtime, optimization_flags, 1, nullptr, nullptr,
                                                         /*allow_decode_prefill=*/false, /*fp32_tile=*/true);
        return op;
    };
    const TensorData* matrices[] = {
        &weights.at(plan.query_weight), &weights.at(plan.key_weight), &weights.at(plan.value_weight),
        &weights.at(plan.qsa_query_key_weight), has_gate ? &weights.at(plan.output_gate_weight) : nullptr};
    const TensorData* biases[] = {
        plan.query_bias < weights.size() ? &weights.at(plan.query_bias) : nullptr,
        plan.key_bias < weights.size() ? &weights.at(plan.key_bias) : nullptr,
        plan.value_bias < weights.size() ? &weights.at(plan.value_bias) : nullptr, nullptr, nullptr};
    const size_t count = has_gate ? 5 : 4;
    impl.fused_qkvgi = QnkLinear_vulkan::create_fused({matrices, count}, {biases, count}, device_index, runtime,
                                                      optimization_flags, matrices[0]->dtype == DType::BFloat16);
    impl.output = project(&weights.at(plan.output_weight),
                          plan.output_bias < weights.size() ? &weights.at(plan.output_bias) : nullptr);
    if (!impl.fused_qkvgi)
    {
        impl.query = project(matrices[0], biases[0]);
        impl.key = project(matrices[1], biases[1]);
        impl.value = project(matrices[2], biases[2]);
        impl.index = project(matrices[3], nullptr);
        if (has_gate)
            impl.gate = project(matrices[4], nullptr);
        if (!impl.query.valid() || !impl.key.valid() || !impl.value.valid() || !impl.index.valid()
            || (has_gate && !impl.gate.valid()))
            return {};
    }
    if (!impl.output.valid())
        return {};

    impl.context = impl.output.context();
    impl.opt = impl.output.option();

    QsaCacheLayout initial;
    if (!initial.init(plan, 0, impl.context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange))
        return {};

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
        if (plan.head_count != 0 && plan.head_count % plan.kv_head_count == 0 && prefill_info.subgroup_size() == 32)
        {
            const uint32_t br = plan.head_dimension >= 256u ? 32u : 64u;
            const uint32_t bc = br;
            if (supports_qsa_prefill_cm2_matrix(prefill_info, 128u, br, bc, plan.head_dimension)
                && supports_qsa_prefill_cm2_matrix(prefill_info, 128u, br, plan.head_dimension, bc)
                && supports_qsa_prefill_cm2_matrix(prefill_info, 128u, br, bc, bc)
                && create_qsa_prefill_cm2_pipeline(impl.context, impl.opt, br, bc, plan.head_dimension,
                                                   initial.kv.words_per_row != initial.kv.columns,
                                                   impl.prefill_pipeline))
            {
                impl.prefill_br = br;
            }
        }
        const auto& limits = prefill_info.physicalDeviceProperties().limits;
        if (limits.maxPerStageDescriptorStorageBuffers >= 12 && limits.maxDescriptorSetStorageBuffers >= 12
            && plan.head_dimension <= 256 && (plan.kv_cache_dtype != DType::BFloat16 || plan.head_dimension % 2 == 0))
        {
            (void)create_pipeline(impl.context, qsa_pair_rotate_cache_shader,
                                  static_cast<int>(sizeof(qsa_pair_rotate_cache_shader) - 1),
                                  impl.opt, 0, 0, 32, impl.pair_cache_pipe);
        }
        const uint32_t kv_cols = initial.kv.columns;
        const uint32_t q_cols = plan.head_count * plan.head_dimension;
        const uint32_t idx_cols = (plan.index_head_count + 1u) * plan.index_head_dimension;
        const uint32_t gate_offset = impl.fused_qkvgi ? (q_cols + kv_cols * 2u + idx_cols) : 0u;
        const bool merge_vec2 = plan.head_dimension <= 256u && (plan.head_dimension & 1u) == 0u
                                && (!has_gate || (gate_offset & 1u) == 0u);
        if (merge_vec2)
        {
            (void)create_pipeline_prefixed(impl.context, qsa_attention_merge_shader,
                                           static_cast<int>(sizeof(qsa_attention_merge_shader) - 1),
                                           "#define NCNN_QSA_MERGE_VEC2\n", impl.opt, 0, 1u, 128,
                                           impl.merge_pipe);
        }
        if (!impl.merge_pipe)
        {
            (void)create_pipeline(impl.context, qsa_attention_merge_shader,
                                  static_cast<int>(sizeof(qsa_attention_merge_shader) - 1),
                                  impl.opt, 0, 0, 128, impl.merge_pipe);
        }
        if (create_pipeline(impl.context, qsa_norm_rope_shader, static_cast<int>(sizeof(qsa_norm_rope_shader) - 1),
                            impl.opt, 0, 0, 32, impl.norm_rope_pipeline)
            && (impl.pair_cache_pipe
                || create_pipeline(impl.context, qsa_cache_write_shader, static_cast<int>(sizeof(qsa_cache_write_shader) - 1),
                                   impl.opt, 0, 0, 32, impl.cache_write_pipeline))
            && create_pipeline(impl.context, qsa_pool_shader, static_cast<int>(sizeof(qsa_pool_shader) - 1),
                               impl.opt, 0, 0, 32, impl.pool_pipeline)
            && create_pipeline(impl.context, qsa_scores_shader, static_cast<int>(sizeof(qsa_scores_shader) - 1),
                               impl.opt, 0, 0, 32, impl.scores_pipeline)
            && create_pipeline(impl.context, qsa_select_shader, static_cast<int>(sizeof(qsa_select_shader) - 1),
                               impl.opt, 0, 0, 32, impl.select_pipeline)
            && create_pipeline(impl.context, qsa_attention_shader, static_cast<int>(sizeof(qsa_attention_shader) - 1),
                               impl.opt, 0, 0, 32, impl.attention_pipeline)
            && impl.merge_pipe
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

                impl.constants.reserve(26);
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

uint32_t QsaAttention_vulkan::fused_columns() const noexcept
{
    return d->fused_qkvgi ? d->fused_qkvgi->output_columns() : 0;
}

bool QsaAttention_vulkan::uses_paired_cache() const noexcept
{
    return !!d->pair_cache_pipe;
}

static uint32_t qsa_splits(const AttentionBlockPlan& plan, uint32_t rows, uint64_t tokens)
{
    if (rows != 1 || plan.head_dimension > 256) return 1;
    return tokens >= 512 ? 64 : tokens >= 256 ? 8
                                              : 1;
}

std::vector<uint64_t> QsaAttention_vulkan::scratch_elements(const AttentionBlockPlan& plan,
                                                            uint32_t hidden_size,
                                                            uint32_t rows,
                                                            uint32_t context_tokens, bool packed)
{
    const uint64_t query = saturating_multiply_u64(plan.head_count, plan.head_dimension);
    const uint64_t key = saturating_multiply_u64(plan.kv_head_count, plan.head_dimension);
    const uint64_t index = saturating_multiply_u64(saturating_add_u64(plan.index_head_count, 1),
                                                   plan.index_head_dimension);
    if (query == UINT64_MAX || key == UINT64_MAX || index == UINT64_MAX)
        return {UINT64_MAX};

    const uint64_t blocks = context_tokens / std::max(1u, plan.compression_ratio);
    std::vector<uint64_t> elements;
    if (!packed)
        elements = {hidden_size, query, key, key, index, query, key, query};
    if (blocks > plan.index_top_k)
        elements.insert(elements.end(), {index - plan.index_head_dimension, blocks, plan.index_top_k});
    if (!packed && plan.output_gate_weight != invalid_tensor_handle)
        elements.push_back(query);

    for (uint64_t& count : elements)
    {
        count = saturating_multiply_u64(count, rows);
        if (count == UINT64_MAX)
            return {UINT64_MAX};
    }

    // One-row attention can switch to a split reduction inside an
    // already admitted context. Include both partial values and LSE.
    const uint64_t limit = (static_cast<uint64_t>(plan.index_top_k) + 1) * std::max(1u, plan.compression_ratio) - 1;
    const auto splits = qsa_splits(plan, rows, std::min<uint64_t>(limit, context_tokens));
    if (splits > 1)
    {
        elements.push_back(saturating_multiply_u64(query, splits));
        elements.push_back(static_cast<uint64_t>(plan.head_count) * splits * 2);
    }
    return elements;
}

std::shared_ptr<QsaCache_vulkan> QsaCache_vulkan::create(const std::shared_ptr<VulkanContext>& context,
                                                         const AttentionBlockPlan& plan, uint64_t tokens)
{
    QsaCacheLayout layout;
    if (!context || !layout.init(plan, tokens, context->device()->info.physicalDeviceProperties().limits.maxStorageBufferRange))
        return {};

    auto result = std::make_shared<QsaCache_vulkan>();
    result->context = context;
    result->capacity = layout.kv.rows;
    result->columns = layout.kv.columns;
    result->compression_ratio = layout.compression_ratio;
    result->dtype = plan.kv_cache_dtype;
    const auto allocate = [&](ncnn::VkMat& target, const QsaCacheLayout::Matrix& matrix) {
        return qsa_matrix(target, matrix.words_per_row, matrix.rows, *context, true);
    };
    if (!allocate(result->keys, layout.kv) || !allocate(result->values, layout.kv)
        || !allocate(result->index_raw, layout.index_raw) || !allocate(result->pooled_keys, layout.pooled_keys))
        return {};
    return result;
}

static bool download_qsa(const QsaCache_vulkan& qsa, const QsaSnapshotLayout& layout, uint8_t* dst)
{
    auto& context = *qsa.context;
    VkStagingAllocator staging(context.device(), 0);
    auto opt = make_vk_opt(context);
    opt.blob_vkallocator = &staging;
    const ncnn::VkMat* sources[] = {&qsa.keys, &qsa.values, &qsa.index_raw, &qsa.pooled_keys};
    const QsaSnapshotLayout::Range ranges[] = {layout.keys, layout.values, layout.index_raw, layout.pooled_keys};
    ncnn::VkMat downloads[4];
    ncnn::VkCompute cmd(context.device());
    // Copy opaque words. Activation conversion would corrupt packed BF16.
    for (size_t i = 0; i < 4; ++i)
    {
        if (!ranges[i].bytes)
            continue;
        if (ranges[i].offset > layout.padded_bytes || ranges[i].bytes > layout.padded_bytes - ranges[i].offset)
            return false;
        const auto& src = *sources[i];
        if (src.empty() || src.w <= 0 || src.elemsize != sizeof(uint32_t) || ranges[i].bytes > src.buffer_capacity())
            return false;
        const size_t stride = src.w * sizeof(uint32_t);
        const auto view = row_view(src, 0, ranges[i].bytes / stride);
        if (view.empty() || ranges[i].bytes % stride)
            return false;
        cmd.record_clone(view, downloads[i], opt);
        if (downloads[i].empty() || !downloads[i].mapped_ptr())
            return false;
    }
    if (submit_wait(cmd, context.device()) != 0)
        return false;
    for (size_t i = 0; i < 4; ++i)
    {
        if (!ranges[i].bytes)
            continue;
        if (staging.invalidate(downloads[i].data) != 0)
            return false;
        std::memcpy(dst + ranges[i].offset, downloads[i].mapped_ptr(), ranges[i].bytes);
    }
    return true;
}

bool QsaCache_vulkan::download(const QsaSnapshotLayout& layout, uint8_t* dst) const
{
    if (!context || !dst)
        return false;
    Mutex& mutex = context->command_mutex();
    mutex.lock();
    bool success = false;
    try
    {
        success = download_qsa(*this, layout, dst);
    }
    catch (...)
    {
        // Recording changes the access flags even for an unsubmitted command.
        for (const auto* source : {&keys, &values, &index_raw, &pooled_keys})
            rearm_read(*source);
        mutex.unlock();
        throw;
    }
    if (!success)
        for (const auto* source : {&keys, &values, &index_raw, &pooled_keys})
            rearm_read(*source);
    mutex.unlock();
    return success;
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
                                         Span<const int64_t> mrope_positions, VkWorkspace* scratch) const
{
    const auto& impl = *d;
    const auto& plan = impl.plan;
    if (input.h <= 0 || cache.token_count > static_cast<uint64_t>(INT_MAX - input.h))
        return false;
    const uint32_t previous = static_cast<uint32_t>(cache.token_count);
    const uint32_t rows = static_cast<uint32_t>(input.h);
    const uint32_t total = previous + rows;
    const uint32_t query_columns = plan.head_count * plan.head_dimension;
    const uint32_t index_query_columns = plan.index_head_count * plan.index_head_dimension;
    const uint32_t index_columns = index_query_columns + plan.index_head_dimension;
    const uint32_t rope_dimension = plan.rope_head_dimension == 0 ? plan.head_dimension : plan.rope_head_dimension;
    const uint32_t index_rope_dimension = plan.rope_head_dimension == 0 ? plan.index_head_dimension : plan.rope_head_dimension;

    const bool use_mrope = has_flag(plan.flags, AttentionBlockMrope) && !mrope_positions.empty();
    if (use_mrope && mrope_positions.size() != static_cast<size_t>(rows) * 3)
        return false;

    // Only growth needs new buffers. Publish the new lengths at commit.
    const auto& original = cache.qsa_device_state;
    if (previous && (!original || previous > original->capacity))
        return false;
    const bool grow = !original || total > original->capacity;
    const auto next = grow ? QsaCache_vulkan::create(impl.context, plan, total) : original;
    if (!next)
        return false;
    const uint32_t columns = next->columns;
    const uint32_t cache_columns = static_cast<uint32_t>(next->keys.w);
    const uint32_t index_raw_columns = static_cast<uint32_t>(next->index_raw.w);

    const uint32_t blocks = total / plan.compression_ratio;
    const bool need_selection = blocks > plan.index_top_k;
    const uint32_t attended_tokens = need_selection
                                         ? (plan.index_top_k * plan.compression_ratio + (total - blocks * plan.compression_ratio))
                                         : total;
    const uint32_t split_count = qsa_splits(plan, rows, attended_tokens);

    ncnn::VkMat norm, query, k, v, idx, g;
    ncnn::VkMat rotated_query;
    ncnn::VkMat rotated_key;
    ncnn::VkMat rotated_index;
    ncnn::VkMat scores;
    ncnn::VkMat selected_blocks;
    ncnn::VkMat partial_out;
    ncnn::VkMat partial_lse;
    ncnn::VkMat attended;
    ncnn::VkMat mrope_staging;
    ncnn::VkMat mrope_gpu;
    if (scratch)
    {
        if (impl.norm) norm = scratch->view(VkWorkspace::InputNorm);
        if (impl.fused_qkvgi)
            query = scratch->view(VkWorkspace::Fused);
        else
        {
            query = scratch->view(VkWorkspace::Query);
            k = scratch->view(VkWorkspace::Key);
            v = scratch->view(VkWorkspace::Value);
            idx = scratch->view(VkWorkspace::QsaIndex);
            if (has_flag(plan.flags, AttentionBlockOutputGate)) g = scratch->view(VkWorkspace::Gate);
        }
        rotated_query = scratch->view(VkWorkspace::RotatedQuery);
        if (!impl.pair_cache_pipe) rotated_key = scratch->view(VkWorkspace::RotatedKey);
        attended = scratch->view(VkWorkspace::Attended);
        output = scratch->view(VkWorkspace::Branch);
    }
    if (!qsa_matrix(rotated_query, query_columns, rows, *impl.context)
        || (!impl.pair_cache_pipe && !qsa_matrix(rotated_key, columns, rows, *impl.context))
        || (need_selection && !qsa_matrix(rotated_index, index_query_columns, rows, *impl.context))
        || !qsa_matrix(attended, query_columns, rows, *impl.context))
        return false;
    if (need_selection
        && (!qsa_matrix(scores, blocks, rows, *impl.context)
            || !qsa_matrix(selected_blocks, plan.index_top_k, rows, *impl.context)))
        return false;
    if (split_count > 1
        && (!qsa_matrix(partial_out, plan.head_dimension, split_count * plan.head_count, *impl.context)
            || !qsa_matrix(partial_lse, 2, split_count * plan.head_count, *impl.context)))
        return false;

    if (use_mrope)
    {
        if (!prepare_staging_batch(mrope_staging, 1, static_cast<uint32_t>(mrope_positions.size()),
                                   impl.context->staging_allocator(), sizeof(int32_t)))
            return false;
        int32_t* pos = static_cast<int32_t*>(mrope_staging.mapped_ptr());
        for (size_t i = 0; i < mrope_positions.size(); ++i)
            pos[i] = static_cast<int32_t>(mrope_positions[i]);
        if (!record_mapped_upload(mrope_staging, mrope_gpu, command, impl.opt))
            return false;
    }

    // The recorder owns all referenced allocations until the caller's wait.
    auto& ticket = *work.d;
    ticket.cache = &cache;
    ticket.original = original;
    ticket.next = next;
    ticket.start_position = previous == 0 ? position_offset : cache.start_position;
    ticket.previous_tokens = previous;
    ticket.rows = rows;
    ticket.pooled_blocks = original ? original->pooled_blocks : 0;
    auto& storage = ticket.storage;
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
                            uint64_t groups) {
        // QSA shaders flatten the X and Z axes for contexts over 65535 workgroups.
        const uint32_t width = static_cast<uint32_t>(std::min<uint64_t>(groups, 65535));
        const uint32_t depth = static_cast<uint32_t>((groups + 65534) / 65535);
        record_dispatch(command, pipeline, binding_values, readonly_values, push_constants, width, 1,
                        depth * pipeline->local_size_z());
        ++ticket.dispatches;
    };

    if (grow && original && previous != 0)
    {
        const auto copy = [&](const ncnn::VkMat& source, const ncnn::VkMat& target, uint32_t words) {
            if (words != 0)
                record(impl.copy_pipeline, {source, target}, {1, 0},
                       uints({words, impl.copy_pipeline->local_size_x()}), (words + 31) / 32);
        };
        copy(original->keys, next->keys, previous * cache_columns);
        copy(original->values, next->values, previous * cache_columns);
        copy(original->index_raw, next->index_raw, previous * index_raw_columns);
        copy(original->pooled_keys, next->pooled_keys, original->pooled_blocks * plan.index_head_dimension);
    }

    if (impl.norm)
    {
        if (!impl.norm->record(input, norm, command))
            return false;
        ++ticket.dispatches;
    }

    const auto& normalized = impl.norm ? norm : input;
    const bool has_gate = has_flag(plan.flags, AttentionBlockOutputGate);
    const bool fused = static_cast<bool>(impl.fused_qkvgi);
    if (fused)
    {
        if (!impl.fused_qkvgi->record_forward(normalized, query, command))
            return false;
        ++ticket.dispatches;
    }
    else
    {
        if (!impl.query.record(normalized, query, command, storage)
            || !impl.key.record(normalized, k, command, storage)
            || !impl.value.record(normalized, v, command, storage)
            || !impl.index.record(normalized, idx, command, storage)
            || (has_gate && !impl.gate.record(normalized, g, command, storage)))
            return false;
        ticket.dispatches += impl.query.dispatches() + impl.key.dispatches() + impl.value.dispatches()
                             + impl.index.dispatches() + (has_gate ? impl.gate.dispatches() : 0);
    }

    // Fused projections share a row in query, in Q, K, V, index, gate order.
    const auto& key = fused ? query : k;
    const auto& value = fused ? query : v;
    const auto& index = fused ? query : idx;
    const auto& gate = fused || !has_gate ? query : g;
    const uint32_t k_offset = fused ? query_columns : 0;
    const uint32_t v_offset = fused ? query_columns + columns : 0;
    const uint32_t i_offset = fused ? query_columns + columns * 2 : 0;
    const uint32_t g_offset = fused ? i_offset + index_columns : 0;
    const uint32_t g_columns = gate.w;

    rearm_read(impl.query_norm);
    rearm_read(impl.key_norm);
    rearm_read(impl.index_query_norm);
    rearm_read(impl.index_key_norm);
    rearm_read(impl.frequency);
    rearm_read(impl.dummy_i32);

    const auto rotate = [&](const ncnn::VkMat& source, const ncnn::VkMat& norm,
                            const ncnn::VkMat& target, uint32_t heads, uint32_t dimension,
                            uint32_t source_offset, uint32_t active_rope_dim,
                            bool allow_mrope) {
        const bool mrope_on = allow_mrope && use_mrope;
        auto& push = uints({rows, heads, dimension, static_cast<uint32_t>(source.w), source_offset, active_rope_dim,
                            static_cast<uint32_t>(position_offset), 0, 0, 0,
                            mrope_on ? 1u : 0u, plan.mrope_interleaved,
                            plan.mrope_section[0], plan.mrope_section[1], plan.mrope_section[2]});
        push[7].f = plan.norm_epsilon;
        push[8].f = plan.norm_weight_offset;
        push[9].f = impl.concentration;
        record(impl.norm_rope_pipeline,
               {source, norm, impl.frequency, target, mrope_on ? mrope_gpu : impl.dummy_i32},
               {1, 1, 1, 0, 1}, push, rows * heads);
    };

    if (impl.pair_cache_pipe)
    {
        const bool cache_bfloat16 = plan.kv_cache_dtype == DType::BFloat16;
        auto& pair_push = uints({rows, plan.head_count, plan.kv_head_count, plan.head_dimension,
                                 static_cast<uint32_t>(query.w), 0, static_cast<uint32_t>(key.w), k_offset, rope_dimension,
                                 static_cast<uint32_t>(position_offset), 0, 0, 0,
                                 use_mrope ? 1u : 0u, plan.mrope_interleaved, plan.mrope_section[0],
                                 plan.mrope_section[1], plan.mrope_section[2],
                                 columns, previous, cache_bfloat16 ? 1u : 0u, static_cast<uint32_t>(value.w), v_offset,
                                 static_cast<uint32_t>(index.w), plan.index_head_dimension, i_offset + index_query_columns});
        pair_push[10].f = plan.norm_epsilon;
        pair_push[11].f = plan.norm_weight_offset;
        pair_push[12].f = impl.concentration;
        const uint32_t copy_groups = (rows * std::max(cache_columns, index_raw_columns) + 31u) / 32u;
        const uint32_t rotation_groups = rows * (plan.head_count + plan.kv_head_count);
        record(impl.pair_cache_pipe,
               {query, impl.query_norm, key, impl.key_norm, impl.frequency,
                use_mrope ? mrope_gpu : impl.dummy_i32, rotated_query, next->keys, value, next->values,
                index, next->index_raw},
               {1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0}, pair_push, rotation_groups + copy_groups);
    }
    else
    {
        rotate(query, impl.query_norm, rotated_query, plan.head_count, plan.head_dimension, 0, rope_dimension, true);
        rotate(key, impl.key_norm, rotated_key, plan.kv_head_count, plan.head_dimension, k_offset, rope_dimension, true);
        record(impl.cache_write_pipeline, {rotated_key, value, index, next->keys, next->values, next->index_raw},
               {1, 1, 1, 0, 0, 0},
               uints({rows, columns, static_cast<uint32_t>(value.w), v_offset, static_cast<uint32_t>(index.w),
                      plan.index_head_dimension, i_offset + index_query_columns, previous,
                      plan.kv_cache_dtype == DType::BFloat16 ? 1u : 0u,
                      impl.cache_write_pipeline->local_size_x()}),
               (std::max(rows * cache_columns, rows * index_raw_columns) + 31) / 32);
    }

    if (need_selection)
    {
        rotate(index, impl.index_query_norm, rotated_index, plan.index_head_count, plan.index_head_dimension,
               i_offset, index_rope_dimension, false);
        const uint32_t first_block = ticket.pooled_blocks;
        if (blocks > first_block)
        {
            auto& push = uints({first_block, blocks - first_block, plan.index_head_dimension, plan.compression_ratio,
                                index_rope_dimension, static_cast<uint32_t>(ticket.start_position), 0, 0, 0,
                                plan.kv_cache_dtype == DType::BFloat16 ? 1u : 0u});
            push[6].f = plan.norm_epsilon;
            push[7].f = plan.norm_weight_offset;
            push[8].f = impl.concentration;
            record(impl.pool_pipeline, {next->index_raw, impl.index_key_norm, impl.frequency, next->pooled_keys},
                   {1, 1, 1, 0}, push, blocks - first_block);
            ticket.pooled_blocks = blocks;
        }

        record(impl.scores_pipeline, {rotated_index, next->pooled_keys, scores}, {1, 1, 0},
               uints({rows, blocks, plan.index_head_count, plan.index_head_dimension,
                      previous, plan.compression_ratio, plan.index_top_k}),
               static_cast<uint64_t>(blocks) * rows);
        record(impl.select_pipeline, {scores, selected_blocks}, {1, 0},
               uints({rows, blocks, previous, plan.compression_ratio, plan.index_top_k}), rows);
    }

    if (impl.prefill_pipeline && !need_selection && rows >= 32u)
    {
        const uint32_t prefill_query_tiles = (rows + impl.prefill_br - 1u) / impl.prefill_br;
        auto& push = uints({rows, previous, total, plan.head_count, plan.kv_head_count,
                            plan.head_dimension, query_columns, columns,
                            has_gate ? g_columns : 0u, has_gate ? g_offset : 0u,
                            has_gate ? 1u : 0u, 0u});
        push[11].f = 1.0f / std::sqrt(static_cast<float>(plan.head_dimension));
        record(impl.prefill_pipeline,
               {rotated_query, next->keys, next->values, gate, attended},
               {1, 1, 1, 1, 0}, push, static_cast<uint64_t>(plan.head_count) * prefill_query_tiles);
    }
    else
    {
        // The cache writer can store odd-width KV rows as FP32 even when
        // the index uses packed BF16. Read according to the bound KV width.
        // The single-split shader never accesses the LSE binding.
        record(impl.attention_pipeline,
               {rotated_query, next->keys, next->values, need_selection ? selected_blocks : impl.dummy_i32,
                gate, split_count > 1 ? partial_out : attended, split_count > 1 ? partial_lse : attended},
               {1, 1, 1, 1, 1, 0, 0},
               uints({rows, plan.head_count, plan.kv_head_count, plan.head_dimension, previous, plan.compression_ratio,
                      blocks, plan.index_top_k, cache_columns != columns ? 1u : 0u,
                      has_gate ? 1u : 0u, g_columns, g_offset, split_count}),
               static_cast<uint64_t>(plan.head_count) * (split_count > 1 ? split_count : rows));
    }

    if (split_count > 1)
    {
        record(impl.merge_pipe, {partial_out, partial_lse, gate, attended}, {1, 1, 1, 0},
               uints({plan.head_count, plan.head_dimension, split_count, has_gate ? 1u : 0u, g_offset}),
               plan.head_count);
    }

    if (!impl.output.record(attended, output, command, storage))
        return false;
    ticket.dispatches += impl.output.dispatches();

    const ncnn::VkMat* const keep[] = {
        &input, &norm, &query, &k, &v, &idx, &g, &rotated_query, &rotated_key, &rotated_index,
        &scores, &selected_blocks, &partial_out, &partial_lse, &attended, &mrope_staging, &mrope_gpu, &output};
    for (const auto* mat : keep)
    {
        if (!mat->empty())
            storage.push_back(*mat);
    }
    return true;
}

} // namespace moe
} // namespace ncnn
