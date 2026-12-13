#include "backends/vulkan/expert/host_offload.h"

#if NCNN_MOE_WITH_VULKAN

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/linear/qnk.h"
#include "engine/sessionstate.h"
#include "graph/compiledmodel.h"
#include "kernels/qnk.h"
#include "kernels/vulkan/host_offload.comp.hex.h"
#include "kernels/vulkan/host_offload_accum.comp.hex.h"
#include "storage/expertcache.h"

#include <allocator.h>
#include <command.h>
#include <gpu.h>
#include <mat.h>
#include <pipeline.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

constexpr uint32_t kDefaultMinRows = 32u;
constexpr uint64_t kDefaultSlabBytes = uint64_t(96) * 1024u * 1024u;
constexpr uint64_t kMinSlabBytes = uint64_t(8) * 1024u * 1024u;
constexpr uint64_t kMinFreeVramBytes = uint64_t(16) * 1024u * 1024u;
constexpr uint64_t kIntermediatesReserveBytes = uint64_t(48) * 1024u * 1024u;
constexpr uint32_t kTileRows = 8u;

static bool shader_weight_type(DType dtype, uint32_t& type_out, uint32_t& block_size_out, uint32_t& block_bytes_out) noexcept
{
    if (dtype == DType::BFloat16)
    {
        type_out = 7u;
        block_size_out = 1u;
        block_bytes_out = 2u;
        return true;
    }
    if (dtype == DType::Float32)
    {
        type_out = 8u;
        block_size_out = 1u;
        block_bytes_out = 4u;
        return true;
    }
    // The host-offload shaders implement the K-quant/32-value/FP4 and IQ slots
    // up to IQ3_S; MxFp4 (17) and the legacy TQ/Q1/Q2 slots are not handled.
    const uint32_t shader_type = qnk_shader_type(dtype);
    if (shader_type > 22u || shader_type == 17u)
        return false;
    block_size_out = qnk_block_size(dtype);
    block_bytes_out = static_cast<uint32_t>(qnk_block_bytes(dtype));
    if (block_size_out == 0u || block_bytes_out == 0u)
        return false;
    type_out = shader_type;
    return true;
}

static DType effective_storage_dtype(const TensorData& tensor) noexcept
{
    if (is_qnk_dtype(tensor.dtype))
        return tensor.dtype;
    if (tensor.dtype == DType::BFloat16 && tensor.bfloat16_data.empty() && is_qnk_dtype(tensor.qnk_dtype))
        return tensor.qnk_dtype;
    return tensor.dtype;
}

static std::span<const uint8_t> raw_tensor_bytes(const TensorData& tensor, DType& out_dtype) noexcept
{
    out_dtype = effective_storage_dtype(tensor);
    if (is_qnk_dtype(tensor.dtype))
        return tensor.qnk_values();
    if (tensor.dtype == DType::BFloat16)
    {
        if (!tensor.bfloat16_data.empty() || !is_qnk_dtype(tensor.qnk_dtype))
        {
            const auto vals = tensor.bfloat16_values();
            return {reinterpret_cast<const uint8_t*>(vals.data()), vals.size_bytes()};
        }
        return tensor.mapped_data
                   ? std::span<const uint8_t>(tensor.mapped_data.get(), static_cast<size_t>(tensor.mapped_size))
                   : std::span<const uint8_t>{};
    }
    if (tensor.dtype == DType::Float32)
    {
        const auto vals = tensor.float32_values();
        return {reinterpret_cast<const uint8_t*>(vals.data()), vals.size_bytes()};
    }
    return {};
}

static bool map_activation(ExpertActivation act, float limit, uint32_t layout_mode,
                           uint32_t& act_out, uint32_t& has_limit_out) noexcept
{
    if (layout_mode == 3u)
    {
        if (act != ExpertActivation::Relu2)
            return false;
        act_out = 4u;
        has_limit_out = 0u;
        return true;
    }
    switch (act)
    {
    case ExpertActivation::GptOssSwiGlu:
        act_out = 0u;
        has_limit_out = limit > 0.0f ? 1u : 0u;
        return true;
    case ExpertActivation::Silu:
    case ExpertActivation::DeepSeekSwiGlu:
        act_out = 1u;
        has_limit_out = 0u;
        return true;
    case ExpertActivation::ClampedSilu:
        act_out = 1u;
        has_limit_out = limit > 0.0f ? 1u : 0u;
        return true;
    case ExpertActivation::GeluTanh:
        act_out = 3u;
        has_limit_out = 0u;
        return true;
    default:
        return false;
    }
}

static uint32_t map_layout_mode(const ExpertPlan& ep) noexcept
{
    if (ffn_up_weight(ep) != invalid_tensor_handle)
        return 0u;
    if (ep.layout == ExpertLayout::UpDown)
        return 3u;
    if (ep.layout == ExpertLayout::PackedGateUpDown)
        return 1u;
    return 2u;
}

static uint64_t expected_matrix_bytes(DType dtype, uint32_t rows, uint32_t cols) noexcept
{
    uint32_t wt = 0;
    uint32_t bs = 0;
    uint32_t bb = 0;
    if (!shader_weight_type(dtype, wt, bs, bb))
        return 0;
    if (bs == 1u)
        return static_cast<uint64_t>(rows) * cols * bb;
    if (cols % bs != 0)
        return 0;
    return static_cast<uint64_t>(rows) * (cols / bs) * bb;
}

struct PingPongSlot
{
    std::unique_ptr<ncnn::VkCompute> cmd;
    bool in_flight = false;
    ncnn::VkMat staging_weights;
    ncnn::VkMat device_weights;
    ncnn::VkMat staging_tiles;
    ncnn::VkMat device_tiles;
    ncnn::VkMat staging_down_tiles;
    ncnn::VkMat device_down_tiles;
    ncnn::VkMat staging_routes;
    ncnn::VkMat device_routes;
    ncnn::VkMat staging_spans;
    ncnn::VkMat device_spans;
    ncnn::VkMat staging_ridx;
    ncnn::VkMat device_ridx;
    ncnn::VkMat activated;
    ncnn::VkMat route_out;

    void release_buffers() noexcept
    {
        staging_weights.release();
        device_weights.release();
        staging_tiles.release();
        device_tiles.release();
        staging_down_tiles.release();
        device_down_tiles.release();
        staging_routes.release();
        device_routes.release();
        staging_spans.release();
        device_spans.release();
        staging_ridx.release();
        device_ridx.release();
        activated.release();
        route_out.release();
    }
};

struct WaveExpertCopy
{
    size_t active_index = 0;
    const void* ptr_a = nullptr;
    size_t len_a = 0;
    size_t dst_off_a = 0;
    const void* ptr_b = nullptr;
    size_t len_b = 0;
    size_t dst_off_b = 0;
    const void* ptr_down = nullptr;
    size_t len_down = 0;
    size_t dst_off_down = 0;
};

struct Uvec4
{
    uint32_t x, y, z, w;
};

struct Uvec2
{
    uint32_t x, y;
};

struct HostOffloadPool
{
    const ncnn::VulkanDevice* device = nullptr;
    uint64_t half_slab_bytes = 0;
    uint32_t slot_count = 2;
    std::unique_ptr<VkWeightAllocator> device_alloc;
    std::unique_ptr<ncnn::VkWeightStagingAllocator> staging_alloc;
    ncnn::VkMat dummy_buf;
    std::vector<PingPongSlot> slots;
    // Scratch buffers reused under VulkanContext::command_mutex().
    std::vector<Uvec4> wave_tiles;
    std::vector<Uvec4> wave_down_tiles;
    std::vector<Uvec2> wave_routes;
    std::vector<Uvec4> wave_spans;
    std::vector<uint32_t> wave_route_indices;
    std::vector<int32_t> token_to_span;
    std::vector<uint32_t> token_counts;
    std::vector<uint32_t> span_cursors;
    std::vector<uint32_t> touched_tokens;
    std::vector<WaveExpertCopy> copy_ops;
    std::vector<ExpertCachePairRequest> cache_reqs;
    std::vector<ExpertCacheLease> cache_leases;
    std::vector<ExpertCachePairRequest> rem_reqs;
    std::vector<size_t> rem_slots;
    std::vector<ExpertCacheLease> rem_leases;
    std::vector<ncnn::vk_specialization_type> specs{7};
    std::vector<ncnn::vk_constant_type> pass_consts{7};
    std::vector<ncnn::vk_constant_type> acc_consts{3};

    explicit HostOffloadPool(const ncnn::VulkanDevice* dev, uint64_t slab_total_bytes)
        : device(dev)
    {
        half_slab_bytes = slab_total_bytes / slot_count;
        const size_t block_size = static_cast<size_t>(std::max<uint64_t>(half_slab_bytes, kMinSlabBytes / 2u));
        const uint64_t phys_limit = slab_total_bytes + kIntermediatesReserveBytes;
        device_alloc = std::make_unique<VkWeightAllocator>(dev, block_size, phys_limit);
        device_alloc->set_graph_mode(true);
        staging_alloc = std::make_unique<ncnn::VkWeightStagingAllocator>(dev);
        dummy_buf.create(4, sizeof(uint32_t), device_alloc.get());
        slots.resize(slot_count);
        for (auto& slot : slots)
            slot.cmd = std::make_unique<ncnn::VkCompute>(dev);
    }

    ~HostOffloadPool()
    {
        for (auto& slot : slots)
        {
            if (slot.cmd)
            {
                if (slot.in_flight)
                    (void)wait_cmd(*slot.cmd, device);
                (void)slot.cmd->reset();
            }
            slot.release_buffers();
            slot.cmd.reset();
        }
        dummy_buf.release();
        if (device_alloc)
        {
            device_alloc->set_graph_mode(false);
            device_alloc->clear();
            device_alloc.reset();
        }
        if (staging_alloc)
        {
            staging_alloc->clear();
            staging_alloc.reset();
        }
    }
};

struct BucketKey
{
    uint32_t type_a = 0;
    uint32_t type_b = 0;
    uint32_t type_down = 0;
    uint32_t layout_mode = 0;
    uint32_t activation = 0;
    uint32_t has_limit = 0;
    uint32_t inter_cols = 0;
    float activation_limit = 0.0f;

    bool operator==(const BucketKey& o) const noexcept
    {
        return type_a == o.type_a && type_b == o.type_b && type_down == o.type_down
               && layout_mode == o.layout_mode && activation == o.activation
               && has_limit == o.has_limit && inter_cols == o.inter_cols
               && activation_limit == o.activation_limit;
    }
};

struct ActiveJob
{
    size_t active_index = 0;
    BucketKey key;
    size_t byte_a = 0;
    size_t byte_b = 0;
    size_t byte_down = 0;
    size_t total_bytes = 0;
    uint32_t block_bytes_a = 0;
    uint32_t block_bytes_b = 0;
    uint32_t block_bytes_down = 0;
    uint32_t block_size_a = 0;
    uint32_t block_size_down = 0;
    bool file_backed = false;
};

static uint64_t compute_slab_budget_bytes(const ncnn::VulkanDevice* dev) noexcept
{
    const uint64_t requested = kDefaultSlabBytes;

    const uint64_t budget_mb = static_cast<uint64_t>(dev->get_heap_budget());
    const uint64_t usage_mb = static_cast<uint64_t>(dev->get_heap_usage());
    const uint64_t free_bytes = budget_mb > usage_mb ? (budget_mb - usage_mb) * 1024u * 1024u : 0;
    if (free_bytes < kMinFreeVramBytes)
        return 0;

    const uint64_t vram_cap = free_bytes / 4u;
    const uint64_t max_buf = dev->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    uint64_t chosen = std::min(requested, vram_cap);
    if (max_buf > 0)
        chosen = std::min(chosen, max_buf * 2u);
    if (chosen < kMinSlabBytes)
        return 0;
    // Align down to 64 KiB boundary so half_slab is clean.
    return chosen & ~uint64_t(65535);
}

static bool upload_struct_buffer(const void* data, size_t byte_size,
                                 ncnn::VkMat& staging, ncnn::VkMat& device_dst,
                                 ncnn::VkAllocator* staging_alloc, ncnn::VkAllocator* device_alloc,
                                 ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    const size_t words = std::max<size_t>(1, (byte_size + 3u) / 4u);
    staging.create(static_cast<int>(words), sizeof(uint32_t), staging_alloc);
    if (staging.empty() || !staging.mapped_ptr())
        return false;
    if (byte_size > 0)
        std::memcpy(staging.mapped_ptr(), data, byte_size);
    return record_mapped_upload(staging, device_dst, cmd, opt);
}

bool host_expert_gpu_offload_eligible(const CompiledModel& model,
                                      const MoeBlockPlan& moe,
                                      size_t token_rows,
                                      uint32_t residency_group) noexcept
{
    if (!uses_vulkan(model.opt.hybrid_mode) || !model.vulkan_runtime || moe.experts.empty())
        return false;

    if (token_rows < kDefaultMinRows)
        return false;

    const uint32_t dev_idx = (residency_group < model.net.layer_plans.size())
                                 ? model.net.layer_plans[residency_group].vulkan_device_index
                                 : model.opt.vulkan_device_index;
    const std::shared_ptr<VulkanContext> ctx = VulkanContext::find(dev_idx, model.vulkan_runtime,
                                                                   model.opt.optimization_flags);
    ncnn::VulkanDevice* vkdev = ctx ? ctx->device() : nullptr;
    if (!vkdev)
        return false;

    const auto& limits = vkdev->info.physicalDeviceProperties().limits;
    if (limits.maxPerStageDescriptorStorageBuffers < 6 || limits.maxDescriptorSetStorageBuffers < 6)
        return false;

    for (const ExpertPlan& ep : moe.experts)
    {
        if (ep.gate_bias != invalid_tensor_handle || ep.up_bias != invalid_tensor_handle
            || ep.gate_up_bias != invalid_tensor_handle || ep.down_bias != invalid_tensor_handle)
        {
            return false;
        }
        const TensorHandle gate_h = ffn_gate_weight(ep);
        const TensorHandle up_h = ffn_up_weight(ep);
        const TensorHandle down_h = ep.down_weight;
        if (gate_h == invalid_tensor_handle || down_h == invalid_tensor_handle)
            return false;

        const uint32_t layout_mode = map_layout_mode(ep);
        uint32_t act_id = 0;
        uint32_t has_limit = 0;
        if (!map_activation(ep.activation, ep.activation_limit, layout_mode, act_id, has_limit))
            return false;

        const TensorData& gate_t = model.weights.at(gate_h);
        const TensorData& down_t = model.weights.at(down_h);
        if (!gate_t.input_column_indices.empty() || !down_t.input_column_indices.empty())
            return false;

        const DType dg = effective_storage_dtype(gate_t);
        const DType dd = effective_storage_dtype(down_t);
        uint32_t wt_g = 0, bs_g = 0, bb_g = 0;
        uint32_t wt_d = 0, bs_d = 0, bb_d = 0;
        if (!shader_weight_type(dg, wt_g, bs_g, bb_g) || !shader_weight_type(dd, wt_d, bs_d, bb_d))
            return false;
        if ((qnk_uses_iq_grid(dg) || qnk_uses_iq_grid(dd)) && !ctx->has_iq_grids())
            return false;

        if (gate_t.shape.size() != 2 || down_t.shape.size() != 2)
            return false;
        const uint32_t inter_cols = layout_mode == 0u || layout_mode == 3u ? gate_t.shape[0] : gate_t.shape[0] / 2u;
        if (inter_cols == 0 || gate_t.shape[1] != model.descriptor.hidden_size
            || down_t.shape[0] != model.descriptor.hidden_size || down_t.shape[1] != inter_cols)
            return false;
        if ((bs_g > 1u && gate_t.shape[1] % bs_g != 0) || (bs_d > 1u && inter_cols % bs_d != 0))
            return false;

        if (up_h != invalid_tensor_handle)
        {
            const TensorData& up_t = model.weights.at(up_h);
            if (!up_t.input_column_indices.empty() || up_t.shape.size() != 2
                || up_t.shape[0] != inter_cols || up_t.shape[1] != model.descriptor.hidden_size)
                return false;
            const DType du = effective_storage_dtype(up_t);
            uint32_t wt_u = 0, bs_u = 0, bb_u = 0;
            if (!shader_weight_type(du, wt_u, bs_u, bb_u))
                return false;
            if (qnk_uses_iq_grid(du) && !ctx->has_iq_grids())
                return false;
            if (bs_u > 1u && up_t.shape[1] % bs_u != 0)
                return false;
        }
    }

    return true;
}

bool forward_moe_host_layer_vulkan(const CompiledModel& model,
                                   const MoeBlockPlan& moe,
                                   LayerState& layer_state,
                                   ExpertScratch& scratch,
                                   uint32_t residency_group)
{
    const auto active = layer_state.active_experts();
    const size_t active_count = active.size();
    const uint32_t hidden_cols = model.descriptor.hidden_size;
    const bool have_dev_in = layer_state.normalized_device && !layer_state.normalized_device->empty();
    const size_t token_rows = have_dev_in ? layer_state.normalized_device->rows()
                                          : layer_state.normalized.rows();
    if (token_rows == 0 || active_count == 0 || hidden_cols == 0)
        return false;

    const uint32_t dev_idx = (residency_group < model.net.layer_plans.size())
                                 ? model.net.layer_plans[residency_group].vulkan_device_index
                                 : model.opt.vulkan_device_index;
    const std::shared_ptr<VulkanContext> ctx = VulkanContext::acquire(dev_idx, model.vulkan_runtime,
                                                                      model.opt.optimization_flags);
    if (!ctx || !ctx->device())
        return false;
    ncnn::VulkanDevice* vkdev = ctx->device();

    const auto& limits = vkdev->info.physicalDeviceProperties().limits;
    if (limits.maxPerStageDescriptorStorageBuffers < 6 || limits.maxDescriptorSetStorageBuffers < 6)
        return false;

    const size_t storage_align = std::max<size_t>(16u, vkdev->info.buffer_offset_alignment());

    std::vector<ActiveJob> jobs;
    jobs.reserve(active_count);
    for (size_t i = 0; i < active_count; ++i)
    {
        if (active[i].batch.routes.empty())
            continue;
        const ExpertPlan& ep = moe.experts[active[i].batch.expert_id];
        const TensorHandle gate_h = ffn_gate_weight(ep);
        const TensorHandle up_h = ffn_up_weight(ep);
        const TensorHandle down_h = ep.down_weight;
        if (gate_h == invalid_tensor_handle || down_h == invalid_tensor_handle)
            return false;

        // host_expert_gpu_offload_eligible() already validated every Expert of
        // this block, including weight types, activation, layout and IQ grids.
        const uint32_t layout_mode = map_layout_mode(ep);
        uint32_t act_id = 0, has_limit = 0;
        (void)map_activation(ep.activation, ep.activation_limit, layout_mode, act_id, has_limit);

        const TensorData& gate_t = model.weights.at(gate_h);
        const TensorData& down_t = model.weights.at(down_h);
        const DType dg = effective_storage_dtype(gate_t);
        const DType dd = effective_storage_dtype(down_t);
        uint32_t wt_a = 0, bs_a = 0, bb_a = 0;
        uint32_t wt_d = 0, bs_d = 0, bb_d = 0;
        (void)shader_weight_type(dg, wt_a, bs_a, bb_a);
        (void)shader_weight_type(dd, wt_d, bs_d, bb_d);
        if ((qnk_uses_iq_grid(dg) || qnk_uses_iq_grid(dd)) && !ctx->has_iq_grids())
            return false;

        const uint32_t inter_cols = (layout_mode == 0u || layout_mode == 3u)
                                        ? gate_t.shape[0]
                                        : gate_t.shape[0] / 2u;
        const uint64_t bytes_a = expected_matrix_bytes(dg, gate_t.shape[0], gate_t.shape[1]);
        const uint64_t bytes_d = expected_matrix_bytes(dd, down_t.shape[0], down_t.shape[1]);

        uint32_t wt_b = wt_a, bb_b = bb_a;
        DType du = dg;
        uint64_t bytes_b = 0;
        if (up_h != invalid_tensor_handle)
        {
            const TensorData& up_t = model.weights.at(up_h);
            du = effective_storage_dtype(up_t);
            uint32_t bs_b = 0;
            (void)shader_weight_type(du, wt_b, bs_b, bb_b);
            bytes_b = expected_matrix_bytes(du, up_t.shape[0], up_t.shape[1]);
        }

        const TensorHandle primary_h = ffn_cache_primary_weight(ep);
        const bool file_backed = primary_h != invalid_tensor_handle
                                 && ExpertCache::is_file_backed_pair(model.weights.at(primary_h), down_t);
        if (file_backed && (!model.expert_cache || ep.cache_key.empty()))
            return false;

        ActiveJob job;
        job.active_index = i;
        job.key = {wt_a, wt_b, wt_d, layout_mode, act_id, has_limit, inter_cols, ep.activation_limit};
        job.byte_a = static_cast<size_t>(bytes_a);
        job.byte_b = static_cast<size_t>(bytes_b);
        job.byte_down = static_cast<size_t>(bytes_d);
        job.total_bytes = align_up(job.byte_a, storage_align)
                          + (job.byte_b > 0 ? align_up(job.byte_b, storage_align) : 0)
                          + align_up(job.byte_down, storage_align);
        job.block_bytes_a = (dg == DType::BFloat16 || dg == DType::Float32) ? hidden_cols * bb_a : bb_a;
        job.block_bytes_b = (du == DType::BFloat16 || du == DType::Float32) ? hidden_cols * bb_b : bb_b;
        job.block_bytes_down = (dd == DType::BFloat16 || dd == DType::Float32) ? inter_cols * bb_d : bb_d;
        job.block_size_a = bs_a;
        job.block_size_down = bs_d;
        job.file_backed = file_backed;
        jobs.push_back(job);
    }

    if (jobs.empty())
        return false;

    std::mutex& ctx_mutex = ctx->command_mutex();
    ctx_mutex.lock();
    const bool ok = [&]() -> bool {
        std::shared_ptr<HostOffloadPool> pool = std::static_pointer_cast<HostOffloadPool>(ctx->host_offload_state());
        if (!pool)
        {
            const uint64_t slab_total = compute_slab_budget_bytes(vkdev);
            if (slab_total == 0)
                return false;
            pool = std::make_shared<HostOffloadPool>(vkdev, slab_total);
            ctx->set_host_offload_state(pool);
        }

        for (const ActiveJob& job : jobs)
        {
            if (job.total_bytes > pool->half_slab_bytes)
                return false;
        }

        // Group active experts by bucket so each wave compiles/uses one gate_up and one down pipeline.
        std::stable_sort(jobs.begin(), jobs.end(), [](const ActiveJob& a, const ActiveJob& b) {
            if (a.key.type_a != b.key.type_a) return a.key.type_a < b.key.type_a;
            if (a.key.type_b != b.key.type_b) return a.key.type_b < b.key.type_b;
            if (a.key.type_down != b.key.type_down) return a.key.type_down < b.key.type_down;
            if (a.key.layout_mode != b.key.layout_mode) return a.key.layout_mode < b.key.layout_mode;
            if (a.key.activation != b.key.activation) return a.key.activation < b.key.activation;
            if (a.key.has_limit != b.key.has_limit) return a.key.has_limit < b.key.has_limit;
            return a.key.inter_cols < b.key.inter_cols;
        });

        ncnn::Option opt = make_vk_opt(*ctx);
        ncnn::Option slab_opt = opt;
        slab_opt.blob_vkallocator = pool->device_alloc.get();
        slab_opt.workspace_vkallocator = pool->device_alloc.get();
        slab_opt.staging_vkallocator = pool->staging_alloc.get();

        // Prepare input activation on GPU (borrow completed normalized_device directly or upload once).
        uint32_t input_dtype = 0u;
        ncnn::VkMat dev_input;
        ncnn::VkMat upload_staging;
        bool need_input_upload = false;
        if (have_dev_in && layer_state.normalized_device->value())
        {
            const ncnn::VkMat* src = layer_state.normalized_device->value();
            if (src && src->dims == 2 && src->elempack == 1 && src->elemsize == sizeof(float)
                && static_cast<size_t>(src->h) == token_rows
                && static_cast<uint32_t>(src->w) == hidden_cols
                && src->offset == 0
                && (!src->allocator || src->allocator->vkdev == vkdev))
            {
                layer_state.normalized_device->prepare_read();
                dev_input = *src;
                input_dtype = 0u;
            }
            else
            {
                need_input_upload = true;
            }
        }
        else
        {
            need_input_upload = true;
        }

        if (need_input_upload)
        {
            if (layer_state.normalized.rows() != token_rows || layer_state.normalized.columns() != hidden_cols)
                return false;
            if (!fill_staging_upload(layer_state.normalized, upload_staging, pool->staging_alloc.get()))
                return false;
            if (layer_state.normalized.dtype() == DType::Float16)
                input_dtype = 1u;
            else if (layer_state.normalized.dtype() == DType::BFloat16)
                input_dtype = 2u;
            else
                input_dtype = 0u;
        }

        // Create accum_out pipeline + persistent accum_out buffer (from ctx->blob_allocator() so
        // it can be handed directly to GatedResidualLayer_vulkan::defer_combine).
        std::shared_ptr<ncnn::Pipeline> accum_pipe;
        if (!create_pipeline(ctx, host_offload_accum_shader, sizeof(host_offload_accum_shader) - 1,
                             opt, 0, 0, 128, accum_pipe))
            return false;

        ncnn::VkMat accum_out;
        accum_out.create(static_cast<int>(hidden_cols), static_cast<int>(token_rows), sizeof(float),
                         ctx->blob_allocator());
        if (accum_out.empty())
            return false;

        VkQueue queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (!queue)
            return false;

        const auto fail_and_drain = [&]() -> bool {
            for (auto& slot : pool->slots)
            {
                if (slot.in_flight && slot.cmd)
                {
                    (void)wait_cmd(*slot.cmd, vkdev, queue);
                    slot.in_flight = false;
                }
                if (slot.cmd)
                    (void)slot.cmd->reset();
                slot.release_buffers();
            }
            vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), queue);
            return false;
        };

        // Only IQ2/IQ3/IQ1 formats (weight type 18..24) read the shared
        // codebook. The first fetch uploads it, which deadlocks against the
        // compute queue this layer already leases; other formats use the dummy
        // buffer.
        bool uses_iq_grids = false;
        for (const ActiveJob& job : jobs)
            uses_iq_grids = uses_iq_grids
                            || (job.key.type_a >= 18u && job.key.type_a <= 24u)
                            || (job.key.type_b >= 18u && job.key.type_b <= 24u)
                            || (job.key.type_down >= 18u && job.key.type_down <= 24u);
        const ncnn::VkMat& iq_grid_ref = uses_iq_grids ? ctx->iq_grids() : pool->dummy_buf;
        const ncnn::VkMat iq_grid = iq_grid_ref.empty() ? pool->dummy_buf : iq_grid_ref;

        // Issue initial upload (if needed) + clear accum_out on slot 0.
        {
            PingPongSlot& s0 = pool->slots[0];
            if (s0.cmd->reset() != 0)
                return fail_and_drain();
            if (need_input_upload)
            {
                if (!record_mapped_upload(upload_staging, dev_input, *s0.cmd, slab_opt))
                    return fail_and_drain();
            }
            std::vector<ncnn::vk_constant_type> zero_consts(3);
            zero_consts[0].u32 = hidden_cols;
            zero_consts[1].u32 = static_cast<uint32_t>(token_rows);
            zero_consts[2].u32 = 1u;
            record_dispatch(*s0.cmd, accum_pipe, {pool->dummy_buf, pool->dummy_buf, pool->dummy_buf, accum_out},
                            {1, 1, 1, 0}, zero_consts, (hidden_cols + 127u) / 128u,
                            static_cast<uint32_t>(token_rows));
            if (s0.cmd->submit(queue) != 0)
                return fail_and_drain();
            s0.in_flight = true;
        }

        if (pool->token_to_span.size() < token_rows)
            pool->token_to_span.assign(token_rows, -1);
        if (pool->token_counts.size() < token_rows)
            pool->token_counts.assign(token_rows, 0);
        auto& wave_tiles = pool->wave_tiles;
        auto& wave_down_tiles = pool->wave_down_tiles;
        auto& wave_routes = pool->wave_routes;
        auto& wave_spans = pool->wave_spans;
        auto& wave_route_indices = pool->wave_route_indices;
        auto& token_to_span = pool->token_to_span;
        auto& token_counts = pool->token_counts;
        auto& span_cursors = pool->span_cursors;
        auto& touched_tokens = pool->touched_tokens;
        auto& copy_ops = pool->copy_ops;
        auto& cache_reqs = pool->cache_reqs;
        auto& cache_leases = pool->cache_leases;
        auto& rem_reqs = pool->rem_reqs;
        auto& rem_slots = pool->rem_slots;
        auto& rem_leases = pool->rem_leases;
        auto& specs = pool->specs;
        auto& pass_consts = pool->pass_consts;
        auto& acc_consts = pool->acc_consts;

        size_t wave_idx = 1; // slot 0 ran init; start waves at slot 1
        size_t cursor = 0;
        while (cursor < jobs.size())
        {
            const BucketKey& bucket = jobs[cursor].key;

            // Gather as many consecutive jobs from this bucket as fit into half_slab_bytes
            // and the per-slot intermediate activation cap (16 MiB).
            constexpr size_t kMaxWaveInterBytes = size_t(16) * 1024u * 1024u;
            const size_t route_elem_bytes = static_cast<size_t>(bucket.inter_cols + hidden_cols) * sizeof(float);
            size_t wave_end = cursor;
            size_t slab_bytes = 0;
            size_t est_routes = 0;
            copy_ops.clear();
            size_t file_count = 0;
            while (wave_end < jobs.size() && jobs[wave_end].key == bucket)
            {
                const ActiveJob& j = jobs[wave_end];
                const size_t j_routes = active[j.active_index].batch.routes.size();
                const size_t next_inter = (est_routes + j_routes) * route_elem_bytes;
                if (wave_end > cursor
                    && (slab_bytes + j.total_bytes > pool->half_slab_bytes || next_inter > kMaxWaveInterBytes))
                {
                    break;
                }
                slab_bytes += j.total_bytes;
                est_routes += j_routes;
                if (j.file_backed)
                    ++file_count;
                ++wave_end;
            }

            // Acquire any file-backed host pairs for this wave before packing.
            cache_leases.clear();
            if (file_count > 0)
            {
                cache_reqs.clear();
                for (size_t k = cursor; k < wave_end; ++k)
                {
                    if (!jobs[k].file_backed)
                        continue;
                    const ExpertPlan& ep = moe.experts[active[jobs[k].active_index].batch.expert_id];
                    cache_reqs.push_back({&model.weights.at(ffn_cache_primary_weight(ep)),
                                          &model.weights.at(ep.down_weight),
                                          residency_group,
                                          ep.cache_key,
                                          {}});
                }
                cache_leases.resize(cache_reqs.size());
                size_t acquired_total = 0;
                uint32_t stalls = 0;
                while (acquired_total < cache_reqs.size())
                {
                    rem_reqs.clear();
                    rem_slots.clear();
                    for (size_t q = 0; q < cache_reqs.size(); ++q)
                    {
                        if (!cache_leases[q].gate_up || !cache_leases[q].down)
                        {
                            rem_reqs.push_back(cache_reqs[q]);
                            rem_slots.push_back(q);
                        }
                    }
                    if (rem_reqs.empty())
                        break;
                    rem_leases.resize(rem_reqs.size());
                    auto res = model.expert_cache->wait_acquire_host_pairs(rem_reqs, rem_leases, rem_reqs.size());
                    if (!res)
                        return fail_and_drain();
                    if (res.value() == 0)
                    {
                        if (++stalls > 2)
                            return fail_and_drain();
                        model.expert_cache->wait_for_background_work();
                        continue;
                    }
                    stalls = 0;
                    for (size_t r = 0; r < rem_slots.size(); ++r)
                    {
                        if (rem_leases[r].gate_up && rem_leases[r].down)
                        {
                            cache_leases[rem_slots[r]] = std::move(rem_leases[r]);
                            ++acquired_total;
                        }
                    }
                }
            }

            // Wait on the target ping-pong slot BEFORE touching its staging buffer.
            PingPongSlot& slot = pool->slots[wave_idx % pool->slot_count];
            if (slot.in_flight)
            {
                if (wait_cmd(*slot.cmd, vkdev, queue) != 0)
                    return fail_and_drain();
                slot.in_flight = false;
            }
            if (slot.cmd->reset() != 0)
                return fail_and_drain();
            slot.release_buffers();

            // Layout staging offsets and build wave tiles / down tiles / routes / CSR spans.
            wave_tiles.clear();
            wave_down_tiles.clear();
            wave_routes.clear();
            touched_tokens.clear();

            size_t offset_bytes = 0;
            size_t lease_cursor = 0;
            for (size_t k = cursor; k < wave_end; ++k)
            {
                const ActiveJob& j = jobs[k];
                const ExpertState& exp_state = active[j.active_index];
                const ExpertPlan& ep = moe.experts[exp_state.batch.expert_id];

                WaveExpertCopy cp;
                cp.active_index = j.active_index;
                if (j.file_backed)
                {
                    const ExpertCacheLease& lease = cache_leases[lease_cursor++];
                    DType d_dummy = DType::Float32;
                    const auto ba = raw_tensor_bytes(*lease.gate_up, d_dummy);
                    const auto bd = raw_tensor_bytes(*lease.down, d_dummy);
                    if (ba.size() < j.byte_a || bd.size() < j.byte_down)
                        return fail_and_drain();
                    cp.ptr_a = ba.data();
                    cp.len_a = j.byte_a;
                    cp.ptr_down = bd.data();
                    cp.len_down = j.byte_down;
                }
                else
                {
                    DType d_dummy = DType::Float32;
                    const auto ba = raw_tensor_bytes(model.weights.at(ffn_gate_weight(ep)), d_dummy);
                    const auto bd = raw_tensor_bytes(model.weights.at(ep.down_weight), d_dummy);
                    if (ba.size() < j.byte_a || bd.size() < j.byte_down)
                        return fail_and_drain();
                    cp.ptr_a = ba.data();
                    cp.len_a = j.byte_a;
                    cp.ptr_down = bd.data();
                    cp.len_down = j.byte_down;
                    if (j.byte_b > 0)
                    {
                        const auto bb = raw_tensor_bytes(model.weights.at(ffn_up_weight(ep)), d_dummy);
                        if (bb.size() < j.byte_b)
                            return fail_and_drain();
                        cp.ptr_b = bb.data();
                        cp.len_b = j.byte_b;
                    }
                }

                cp.dst_off_a = offset_bytes;
                const uint32_t word_off_a = static_cast<uint32_t>(cp.dst_off_a >> 2u);
                offset_bytes += align_up(cp.len_a, storage_align);

                uint32_t word_off_b = 0;
                if (cp.len_b > 0)
                {
                    cp.dst_off_b = offset_bytes;
                    word_off_b = static_cast<uint32_t>(cp.dst_off_b >> 2u);
                    offset_bytes += align_up(cp.len_b, storage_align);
                }

                cp.dst_off_down = offset_bytes;
                const uint32_t word_off_down = static_cast<uint32_t>(cp.dst_off_down >> 2u);
                offset_bytes += align_up(cp.len_down, storage_align);
                copy_ops.push_back(cp);

                // Split this expert's routes into tiles of up to kTileRows.
                const auto& routes = exp_state.batch.routes;
                for (size_t r0 = 0; r0 < routes.size(); r0 += kTileRows)
                {
                    const uint32_t rc = static_cast<uint32_t>(std::min<size_t>(kTileRows, routes.size() - r0));
                    const uint32_t base_r = static_cast<uint32_t>(wave_routes.size());
                    for (uint32_t ri = 0; ri < rc; ++ri)
                    {
                        const ExpertRoute& rt = routes[r0 + ri];
                        if (rt.token_index >= token_rows)
                            return fail_and_drain();
                        wave_routes.push_back({rt.token_index, std::bit_cast<uint32_t>(rt.weight)});
                        if (token_to_span[rt.token_index] < 0)
                        {
                            token_to_span[rt.token_index] = static_cast<int32_t>(touched_tokens.size());
                            touched_tokens.push_back(rt.token_index);
                            token_counts[rt.token_index] = 0u;
                        }
                        ++token_counts[rt.token_index];
                    }
                    wave_tiles.push_back({base_r, rc, word_off_a, word_off_b});
                    wave_down_tiles.push_back({base_r, rc, word_off_down, 0u});
                }
            }

            // Build flat CSR spans for touched tokens without nested std::vector allocations.
            wave_spans.clear();
            span_cursors.clear();
            uint32_t csr_offset = 0;
            for (uint32_t tok : touched_tokens)
            {
                const uint32_t count = token_counts[tok];
                wave_spans.push_back({tok, csr_offset, count, 0u});
                span_cursors.push_back(csr_offset);
                csr_offset += count;
                token_counts[tok] = 0u;
            }
            wave_route_indices.resize(csr_offset);
            for (uint32_t global_r = 0; global_r < static_cast<uint32_t>(wave_routes.size()); ++global_r)
            {
                const uint32_t tok = wave_routes[global_r].x;
                const uint32_t span_idx = static_cast<uint32_t>(token_to_span[tok]);
                wave_route_indices[span_cursors[span_idx]++] = global_r;
            }
            for (uint32_t tok : touched_tokens)
                token_to_span[tok] = -1;

            // Pack the wave's Expert blocks into the staging buffer, then clone them
            // to device memory once per wave.
            const size_t total_words = std::max<size_t>(1, (offset_bytes + 3u) / 4u);
            slot.staging_weights.create(static_cast<int>(total_words), sizeof(uint32_t), pool->staging_alloc.get());
            if (slot.staging_weights.empty() || !slot.staging_weights.mapped_ptr())
                return fail_and_drain();
            uint8_t* dst_bytes = static_cast<uint8_t*>(slot.staging_weights.mapped_ptr());

            const int num_copies = static_cast<int>(copy_ops.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) if (num_copies >= 2)
#endif
            for (int ci = 0; ci < num_copies; ++ci)
            {
                const WaveExpertCopy& cp = copy_ops[static_cast<size_t>(ci)];
                std::memcpy(dst_bytes + cp.dst_off_a, cp.ptr_a, cp.len_a);
                if (cp.len_b > 0)
                    std::memcpy(dst_bytes + cp.dst_off_b, cp.ptr_b, cp.len_b);
                std::memcpy(dst_bytes + cp.dst_off_down, cp.ptr_down, cp.len_down);
            }
            cache_leases.clear(); // Release file-backed cache leases immediately after the pack.

            if (!record_mapped_upload(slot.staging_weights, slot.device_weights, *slot.cmd, slab_opt))
                return fail_and_drain();

            if (!upload_struct_buffer(wave_tiles.data(), wave_tiles.size() * sizeof(Uvec4),
                                      slot.staging_tiles, slot.device_tiles,
                                      pool->staging_alloc.get(), pool->device_alloc.get(), *slot.cmd, slab_opt)
                || !upload_struct_buffer(wave_down_tiles.data(), wave_down_tiles.size() * sizeof(Uvec4),
                                         slot.staging_down_tiles, slot.device_down_tiles,
                                         pool->staging_alloc.get(), pool->device_alloc.get(), *slot.cmd, slab_opt)
                || !upload_struct_buffer(wave_routes.data(), wave_routes.size() * sizeof(Uvec2),
                                         slot.staging_routes, slot.device_routes,
                                         pool->staging_alloc.get(), pool->device_alloc.get(), *slot.cmd, slab_opt)
                || !upload_struct_buffer(wave_spans.data(), wave_spans.size() * sizeof(Uvec4),
                                         slot.staging_spans, slot.device_spans,
                                         pool->staging_alloc.get(), pool->device_alloc.get(), *slot.cmd, slab_opt)
                || !upload_struct_buffer(wave_route_indices.data(), wave_route_indices.size() * sizeof(uint32_t),
                                         slot.staging_ridx, slot.device_ridx,
                                         pool->staging_alloc.get(), pool->device_alloc.get(), *slot.cmd, slab_opt))
            {
                return fail_and_drain();
            }

            // Allocate intermediate wave activation buffers on device_alloc.
            const uint32_t wave_route_count = static_cast<uint32_t>(wave_routes.size());
            slot.activated.create(static_cast<int>(bucket.inter_cols), static_cast<int>(wave_route_count),
                                  sizeof(float), pool->device_alloc.get());
            slot.route_out.create(static_cast<int>(hidden_cols), static_cast<int>(wave_route_count),
                                  sizeof(float), pool->device_alloc.get());
            if (slot.activated.empty() || slot.route_out.empty())
                return fail_and_drain();

            // Lookup/compile specialized pipelines for gate_up (PASS_MODE = 0) and down (PASS_MODE = 1).
            std::shared_ptr<ncnn::Pipeline> gu_pipe;
            uint64_t gu_key = static_cast<uint64_t>(bucket.type_a);
            gu_key |= static_cast<uint64_t>(bucket.type_b) << 6;
            gu_key |= static_cast<uint64_t>(bucket.layout_mode) << 12;
            gu_key |= static_cast<uint64_t>(bucket.activation) << 15;
            gu_key |= static_cast<uint64_t>(bucket.has_limit) << 19;
            gu_key |= static_cast<uint64_t>(input_dtype) << 20;
            specs[0].u32 = bucket.type_a;
            specs[1].u32 = bucket.type_b;
            specs[2].u32 = bucket.layout_mode;
            specs[3].u32 = bucket.activation;
            specs[4].u32 = bucket.has_limit;
            specs[5].u32 = input_dtype;
            specs[6].u32 = 0u;
            if (!create_pipeline(ctx, host_offload_shader, sizeof(host_offload_shader) - 1,
                                 opt, 0, gu_key, 128, gu_pipe, specs, 32))
            {
                return fail_and_drain();
            }

            std::shared_ptr<ncnn::Pipeline> down_pipe;
            const uint64_t down_key = (uint64_t(1) << 22) | static_cast<uint64_t>(bucket.type_down);
            specs[0].u32 = bucket.type_down;
            specs[1].u32 = 0u;
            specs[2].u32 = 0u;
            specs[3].u32 = 0u;
            specs[4].u32 = 0u;
            specs[5].u32 = 0u;
            specs[6].u32 = 1u;
            if (!create_pipeline(ctx, host_offload_shader, sizeof(host_offload_shader) - 1,
                                 opt, 0, down_key, 128, down_pipe, specs, 32))
            {
                return fail_and_drain();
            }

            // Dispatch Gate+Up+Activation.
            const ActiveJob& first_job = jobs[cursor];
            const uint32_t tile_count = static_cast<uint32_t>(wave_tiles.size());
            const uint32_t block_count_in = (hidden_cols + first_job.block_size_a - 1u) / first_job.block_size_a;
            pass_consts[0].u32 = hidden_cols;
            pass_consts[1].u32 = bucket.inter_cols;
            pass_consts[2].u32 = block_count_in;
            pass_consts[3].u32 = first_job.block_bytes_a;
            pass_consts[4].u32 = first_job.block_bytes_b;
            pass_consts[5].u32 = tile_count;
            pass_consts[6].f = bucket.activation_limit;

            rearm_read(dev_input);
            record_dispatch(*slot.cmd, gu_pipe,
                            {dev_input, slot.device_weights, slot.device_tiles, slot.device_routes, iq_grid, slot.activated},
                            {1, 1, 1, 1, 1, 0}, pass_consts, (bucket.inter_cols + 3u) / 4u, tile_count);

            // Dispatch Down.
            const uint32_t block_count_inter = (bucket.inter_cols + first_job.block_size_down - 1u) / first_job.block_size_down;
            pass_consts[0].u32 = bucket.inter_cols;
            pass_consts[1].u32 = hidden_cols;
            pass_consts[2].u32 = block_count_inter;
            pass_consts[3].u32 = first_job.block_bytes_down;
            pass_consts[4].u32 = 0u;
            pass_consts[5].u32 = tile_count;
            pass_consts[6].f = 0.0f;
            record_dispatch(*slot.cmd, down_pipe,
                            {slot.activated, slot.device_weights, slot.device_down_tiles, slot.device_routes, iq_grid, slot.route_out},
                            {1, 1, 1, 1, 1, 0}, pass_consts, (hidden_cols + 3u) / 4u, tile_count);

            // Accumulate wave routes into accum_out.
            acc_consts[0].u32 = hidden_cols;
            acc_consts[1].u32 = static_cast<uint32_t>(wave_spans.size());
            acc_consts[2].u32 = 0u;
            rearm_read(accum_out);
            record_dispatch(*slot.cmd, accum_pipe,
                            {slot.route_out, slot.device_spans, slot.device_ridx, accum_out},
                            {1, 1, 1, 0}, acc_consts, (hidden_cols + 127u) / 128u,
                            static_cast<uint32_t>(wave_spans.size()));

            if (slot.cmd->submit(queue) != 0)
                return fail_and_drain();
            slot.in_flight = true;

            cursor = wave_end;
            ++wave_idx;
        }

        // Drain every slot that still has work in flight.
        for (PingPongSlot& slot : pool->slots)
        {
            if (!slot.in_flight)
                continue;
            if (wait_cmd(*slot.cmd, vkdev, queue) != 0)
                return fail_and_drain();
            slot.in_flight = false;
            if (slot.cmd->reset() != 0)
                return fail_and_drain();
            slot.release_buffers();
        }

        const bool publish_device = model.gated_residual_chain && have_dev_in;
        if (!publish_device)
        {
            PingPongSlot& s0 = pool->slots[0];
            ncnn::VkMat download_staging;
            if (!prepare_staging_batch(download_staging, token_rows, hidden_cols, pool->staging_alloc.get(), sizeof(float))
                || !record_staging_download(accum_out, token_rows, hidden_cols, download_staging,
                                            *s0.cmd, vkdev, opt, DType::Float32))
            {
                return fail_and_drain();
            }
            if (s0.cmd->submit(queue) != 0)
                return fail_and_drain();
            s0.in_flight = true;
            if (wait_cmd(*s0.cmd, vkdev, queue) != 0)
                return fail_and_drain();
            s0.in_flight = false;
            (void)s0.cmd->reset();

            scratch.backend_aggregated_output.reset(token_rows, hidden_cols, false);
            if (!copy_staging_to_cpu_batch(download_staging, scratch.backend_aggregated_output))
            {
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), queue);
                return false;
            }
            scratch.backend_aggregated.assign(active_count, 1);
            scratch.backend_aggregated_output_valid = true;
            layer_state.combined_device.reset();
        }
        else
        {
            auto combined = std::make_shared<DeviceTensor_vulkan>();
            if (!combined->assign_completed(accum_out, ctx))
            {
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), queue);
                return false;
            }
            layer_state.combined_device = std::move(combined);
            scratch.backend_aggregated_output_valid = false;
            scratch.backend_aggregated.clear();
        }

        vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), queue);

        VulkanRuntimeState& vk_stats = ctx->runtime_state();
        vk_stats.compute_submissions += wave_idx;
        vk_stats.dispatches += 1 + (wave_idx > 0 ? (wave_idx - 1) * 3 : 0);
        return true;
    }();
    ctx_mutex.unlock();
    return ok;
}

} // namespace moe
} // namespace ncnn

#else // !NCNN_MOE_WITH_VULKAN

namespace ncnn {
namespace moe {

bool host_expert_gpu_offload_eligible(const CompiledModel&,
                                      const MoeBlockPlan&,
                                      size_t,
                                      uint32_t) noexcept
{
    return false;
}

bool forward_moe_host_layer_vulkan(const CompiledModel&,
                                   const MoeBlockPlan&,
                                   LayerState&,
                                   ExpertScratch&,
                                   uint32_t)
{
    return false;
}

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_WITH_VULKAN
