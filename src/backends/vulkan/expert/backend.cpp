#include "backends/vulkan/expert/backend.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/kv_alloc.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/transfer.h"
#include "backends/vulkan/expert/bank.h"
#include "backends/vulkan/linear/internal.h"
#include "backends/vulkan/linear/linear.h"
#include "graph/compiledmodel.h"
#include "graph/resourceplan.h"
#include "kernels/int4.h"
#include "kernels/qnk.h"
#include "storage/expertcache.h"
#include "ncnn/moe/compat.h"

#include <allocator.h>
#include <command.h>
#include <gpu.h>
#include <option.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <utility>

namespace ncnn {
namespace moe {

// One demand window amortizes a transfer submission, its compute-visibility
// fence, the host round trip, and the caller's bookkeeping across every Expert
// it carries. The device cache bounds residency; these limits only bound one
// batch's staging footprint and admission bookkeeping, so a prefill layer's
// routed union can be admitted in as few waves as the cache allows. A window
// is capped by bytes first and requests second.
//
// The default request count matches the engine's current prefill wave ceiling.
// Each Expert contributes one staging buffer per quantized matrix, and the
// bounded admission staging cache retains 32, so a window beyond ~16 two-matrix
// Experts trades fewer host fences for more staging buffer churn. 32 matches the
// staging-cache capacity and approaches a whole-layer batch.
static const size_t default_demand_window_requests = 32;
static const uint64_t maximum_demand_window_bytes = UINT64_C(256) * 1024 * 1024;
// Foreground callers submit one demand wave at a time and wait before the next.
// Keeping two queued windows lets an engine pipeline a wave while the transfer
// lane still drains; the extra slot is advisory and never assumed by the wait
// contract.
static const size_t maximum_inflight_demand_windows = 2;
// Background admissions run between foreground waves and are deliberately
// narrower: they must not compete with a foreground cache reservation.
static const size_t maximum_background_admission_batch = 8;
static const uint64_t maximum_background_admission_bytes = UINT64_C(64) * 1024 * 1024;

static uint64_t resolve_physical_limit(uint64_t cache_size, uint64_t physical_limit_bytes) noexcept
{
    if (physical_limit_bytes != 0)
        return physical_limit_bytes;
    return gpu_cache_limit(cache_size);
}

static bool is_packed_mxfp4_expert(const TensorData* gate_up,
                                   const TensorData* up,
                                   const TensorData* down) noexcept
{
    return !up && gate_up && down
           && gate_up->dtype == DType::MxFp4 && down->dtype == DType::MxFp4
           && gate_up->input_column_indices.empty()
           && down->input_column_indices.empty();
}

static uint64_t native_expert_storage_bytes(const TensorData& gate_up, const TensorData* up,
                                            const TensorData& down, const VulkanContext& context,
                                            uint64_t optimization_flags)
{
    const uint64_t alignment = std::max<uint64_t>(4, context.device()->info.buffer_offset_alignment());
    const uint64_t maximum_range = context.device()->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    const uint32_t projection_lanes = std::max<uint32_t>(32, context.device()->info.subgroup_size());
    uint64_t size = 0;

    for (const TensorData* matrix : {&gate_up, up, &down})
    {
        if (!matrix)
            continue;
        if (matrix->shape.size() != 2 || matrix->shape[0] == 0 || matrix->shape[1] == 0
            || matrix->shape[0] > static_cast<uint32_t>(std::numeric_limits<int>::max()) / projection_lanes
            || matrix->shape[1] > static_cast<uint32_t>(std::numeric_limits<int>::max()))
        {
            return 0;
        }
        const uint64_t elements = static_cast<uint64_t>(matrix->shape[0]) * matrix->shape[1];
        if (matrix->dtype == DType::BFloat16 || matrix->dtype == DType::Float32)
        {
            const uint64_t element_size = matrix->dtype == DType::BFloat16 ? sizeof(uint16_t) : sizeof(float);
            const uint64_t count = matrix->dtype == DType::BFloat16 ? matrix->bfloat16_values().size()
                                                                    : matrix->float32_values().size();
            if (!matrix->input_column_indices.empty() || count != elements
                || elements > static_cast<uint64_t>(std::numeric_limits<int>::max()) / element_size)
            {
                return 0;
            }
        }
        else if (matrix->dtype == DType::Int4)
        {
            if (!validate_int4_tensor(*matrix))
                return 0;
        }
        else if (matrix->dtype == DType::MxFp4)
        {
            if (!has_flag(optimization_flags, OptimizationVulkanQnK)
                || !check_input_columns(*matrix))
                return 0;
        }
        else if (!has_flag(optimization_flags, OptimizationVulkanQnK)
                 || !is_qnk_dtype(matrix->dtype)
                 || !qnk_shape_supported(matrix->dtype, matrix->shape[0], matrix->shape[1])
                 || (!matrix->mxfp4_file_storage
                     && matrix->qnk_values().size() != qnk_storage_bytes(matrix->dtype, matrix->shape[0], matrix->shape[1]))
                 || !check_input_columns(*matrix))
        {
            return 0;
        }

        // Each projection owns one packed allocation containing the original
        // matrix, an aligned FP32 bias (also when absent), and its metadata.
        const uint64_t part = QnkLinear_vulkan::storage_bytes(*matrix, alignment);
        if (part == 0 || part > static_cast<uint64_t>(std::numeric_limits<int>::max())
            || part > maximum_range || part > std::numeric_limits<uint64_t>::max() - size)
        {
            return 0;
        }
        size += part;
    }
    return size;
}

// Packed blockwise FP8 gate/up rows (MTP draft block, packed Expert layouts)
// split into the two independent projections the Float8 macro chain consumes.
// Both halves keep their original bytes and 128-row scale blocks.
static bool split_float8_gate_up(const TensorData& fused, TensorData& gate, TensorData& up)
{
    if (fused.dtype != DType::Float8E4M3 || fused.shape.size() != 2
        || fused.shape[0] % 2 != 0 || fused.shape[1] == 0 || fused.shape[0] == 0)
        return false;
    const uint32_t rows = fused.shape[0] / 2;
    const uint32_t columns = fused.shape[1];
    if (rows % 128 != 0 || columns % 128 != 0 || fused.float8_scale_row_size != 128)
        return false;
    const Span<const uint8_t> values = fused.float8_values();
    const uint64_t half_bytes = static_cast<uint64_t>(rows) * columns;
    const uint64_t input_blocks = columns / 128;
    const uint64_t scale_blocks = static_cast<uint64_t>(rows) / 128;
    const uint64_t half_scales = scale_blocks * input_blocks;
    if (values.size() != 2 * half_bytes
        || fused.quantization_scales.size() != 2 * half_scales)
        return false;
    const Span<const float> scales(fused.quantization_scales);
    const auto make = [&](Span<const uint8_t> half_values, Span<const float> half_scale) {
        TensorData matrix;
        matrix.dtype = DType::Float8E4M3;
        matrix.shape = {rows, columns};
        matrix.float8_scale_row_size = 128;
        matrix.quantized_data.assign(half_values.begin(), half_values.end());
        matrix.quantization_scales.assign(half_scale.begin(), half_scale.end());
        return matrix;
    };
    gate = make(values.first(half_bytes), scales.first(half_scales));
    up = make(values.subspan(half_bytes), scales.subspan(half_scales));
    return true;
}

static uint64_t exec_expert_bytes(const TensorData& gate_up, const TensorData* up,
                                  const TensorData& down, const VulkanContext& context,
                                  uint64_t optimization_flags, const TensorData* gate_up_bias,
                                  const TensorData* up_bias, const TensorData* down_bias,
                                  ExpertActivation activation, float activation_limit)
{
    const auto valid_mxfp4_matrix = [](const TensorData& matrix) {
        if (matrix.shape[1] % 32 != 0
            || matrix.shape[0] > static_cast<uint32_t>(std::numeric_limits<int>::max() / 64)
            || matrix.shape[1] > static_cast<uint32_t>(std::numeric_limits<int>::max()))
            return false;
        const uint64_t scales = static_cast<uint64_t>(matrix.shape[0]) * (matrix.shape[1] / 32);
        const uint64_t blocks = scales * 16;
        if (blocks > static_cast<uint64_t>(std::numeric_limits<int>::max() - 3)
            || scales > static_cast<uint64_t>(std::numeric_limits<int>::max() - 3))
            return false;
        if (matrix.mxfp4_blocks.size() == blocks && matrix.mxfp4_scales.size() == scales)
            return true;
        if (!matrix.mxfp4_file_storage)
            return false;
        const WeightStorage& storage = *matrix.mxfp4_file_storage;
        const uint64_t expected_blocks = storage.layout == WeightLayout::GgufBlockInterleaved ? scales * 17 : blocks;
        return storage.blocks_size <= expected_blocks
               && storage.secondary_blocks_size == expected_blocks - storage.blocks_size
               && (storage.layout == WeightLayout::GgufBlockInterleaved
                   || (storage.scales_size <= scales && storage.secondary_scales_size == scales - storage.scales_size));
    };
    const auto valid_bias = [](const TensorData* bias, uint32_t columns) {
        if (!bias)
            return true;
        if (bias->shape.size() != 1 || bias->shape[0] != columns)
            return false;
        if (bias->dtype == DType::Float32)
            return bias->float32_values().size() == columns;
        return bias->dtype == DType::BFloat16 && bias->bfloat16_values().size() == columns;
    };

    const bool up_down = activation == ExpertActivation::Relu2;
    const uint32_t expected_down_in = up_down ? gate_up.shape[0] : gate_up.shape[0] / 2;
    // Separate-projection FP8 Experts run the whole gate/up/SwiGLU/down chain
    // through three Float8Linear macro operators. The cache entry does not
    // expand or re-encode the stored FP8 blocks.
    const auto float8_matrix = [](const TensorData& matrix) {
        return matrix.dtype == DType::Float8E4M3 && matrix.shape.size() == 2;
    };
    uint64_t float8_size = 0;
    const bool float8_activation = activation == ExpertActivation::Silu || activation == ExpertActivation::DeepSeekSwiGlu;
    bool fused_float8_expert = false;
    if (!up && !up_down && float8_activation && float8_matrix(gate_up) && float8_matrix(down)
        && gate_up.shape[0] % 2 == 0 && gate_up.shape[0] != 0 && gate_up.shape[1] != 0)
    {
        const uint32_t half_rows = gate_up.shape[0] / 2;
        const uint32_t cols = gate_up.shape[1];
        const uint64_t half_bytes = static_cast<uint64_t>(half_rows) * cols;
        const uint64_t half_scales = static_cast<uint64_t>(half_rows / 128) * (cols / 128);
        fused_float8_expert = half_rows % 128 == 0 && cols % 128 == 0 && gate_up.float8_scale_row_size == 128
                              && gate_up.float8_values().size() == 2 * half_bytes
                              && gate_up.quantization_scales.size() == 2 * half_scales;
    }
    const bool float8_expert = (up != nullptr && !up_down && float8_activation
                                && float8_matrix(gate_up) && float8_matrix(*up) && float8_matrix(down)
                                && gate_up.shape == up->shape && down.shape.size() == 2
                                && gate_up.shape[0] == down.shape[1])
                               || fused_float8_expert;
    if (float8_expert)
    {
        const uint64_t alignment = std::max<uint64_t>(4, context.device()->info.buffer_offset_alignment());
        const uint64_t gate_bytes = fused_float8_expert
                                        ? Float8Linear_vulkan::storage_bytes(gate_up.shape[0] / 2, gate_up.shape[1], 128, alignment)
                                        : Float8Linear_vulkan::storage_bytes(gate_up, alignment);
        const uint64_t up_bytes = fused_float8_expert
                                      ? gate_bytes
                                      : Float8Linear_vulkan::storage_bytes(*up, alignment);
        const uint64_t down_bytes = Float8Linear_vulkan::storage_bytes(down, alignment);
        if (gate_bytes == 0 || up_bytes == 0 || down_bytes == 0
            || gate_bytes > std::numeric_limits<uint64_t>::max() - up_bytes
            || gate_bytes + up_bytes > std::numeric_limits<uint64_t>::max() - down_bytes)
        {
            return 0;
        }
        float8_size = gate_bytes + up_bytes + down_bytes;
    }
    const bool bfloat16_expert = !up && gate_up.dtype == DType::BFloat16 && down.dtype == DType::BFloat16
                                 && (activation == ExpertActivation::Silu
                                     || activation == ExpertActivation::DeepSeekSwiGlu
                                     || activation == ExpertActivation::GeluTanh
                                     || activation == ExpertActivation::GptOssSwiGlu
                                     || up_down)
                                 && supports_subgroup_32(context.device()->info, 32)
                                 && (up_down || gate_up.shape[0] % 2 == 0)
                                 && gate_up.shape[1] % 4 == 0
                                 && expected_down_in % 4 == 0
                                 && down.shape[1] == expected_down_in
                                 && has_bf16_payload(gate_up)
                                 && has_bf16_payload(down);
    const bool mxfp4_expert = !up && gate_up.dtype == DType::MxFp4 && down.dtype == DType::MxFp4
                              && (up_down || gate_up.shape[0] % 2 == 0)
                              && down.shape[1] == expected_down_in
                              && valid_mxfp4_matrix(gate_up) && valid_mxfp4_matrix(down);
    const bool specialized_mxfp4_expert = mxfp4_expert && is_packed_mxfp4_expert(&gate_up, up, &down);
    const bool mapped_mxfp4_expert = mxfp4_expert && !specialized_mxfp4_expert;
    const auto quantized = [](DType dtype) { return dtype == DType::Int4 || is_qnk_dtype(dtype); };
    // A BF16 Expert whose fused macro chain is unavailable (for example a
    // non-32-wide subgroup device) can still execute through the native Qn_K
    // chain, which accepts BF16 storage; reserve for that representation.
    const bool native_bfloat16_fallback = !up && !bfloat16_expert
                                          && gate_up.dtype == DType::BFloat16 && down.dtype == DType::BFloat16;
    const uint64_t native_size = up || mapped_mxfp4_expert || native_bfloat16_fallback
                                         || quantized(gate_up.dtype) || quantized(down.dtype)
                                         || gate_up.dtype == DType::Float32 || down.dtype == DType::Float32
                                     ? native_expert_storage_bytes(gate_up, up, down, context, optimization_flags)
                                     : 0;
    if ((!specialized_mxfp4_expert && native_size == 0 && !bfloat16_expert && !float8_expert)
        || !valid_bias(gate_up_bias, gate_up.shape[0]) || !valid_bias(down_bias, down.shape[0])
        || (up && !valid_bias(up_bias, up->shape[0]))
        || (activation != ExpertActivation::Silu && activation != ExpertActivation::GptOssSwiGlu
            && activation != ExpertActivation::DeepSeekSwiGlu && activation != ExpertActivation::GeluTanh
            && activation != ExpertActivation::Relu2)
        || !std::isfinite(activation_limit) || activation_limit < 0.0f)
        return 0;

    if (float8_expert)
        return float8_size;
    if (native_size != 0)
        return native_size;

    const uint64_t alignment = std::max<uint64_t>(4, context.device()->info.buffer_offset_alignment());
    const auto aligned = [alignment](uint64_t bytes) {
        return bytes + (alignment - bytes % alignment) % alignment;
    };
    // The independent allocator suballocates aligned weight/scales/bias
    // segments. Both kernels own FP32 bias even when no model bias is present.
    const auto matrix_size = [&](const TensorData& matrix) {
        const uint64_t elements = matrix.element_count();
        const uint64_t payload = matrix.dtype == DType::BFloat16
                                     ? aligned(elements * sizeof(uint16_t))
                                     : aligned(elements / 2) + aligned(elements / 32);
        return payload + aligned(static_cast<uint64_t>(matrix.shape[0]) * sizeof(float));
    };
    uint64_t size = 0;
    for (uint64_t part : {matrix_size(gate_up), matrix_size(down)})
    {
        if (part > std::numeric_limits<uint64_t>::max() - size)
            return 0;
        size += part;
    }
    return size;
}

bool VulkanExpertBackend::aggregate_host_routes(Span<const ExpertRequest> requests,
                                                Span<const Selection> selected,
                                                uint32_t output_columns,
                                                ActivationBuffer* aggregated_output,
                                                uint32_t aggregated_token_count)
{
    if (!aggregated_output)
        return false;

    aggregated_output->reset(aggregated_token_count, output_columns, true);
    for (size_t i = 0; i < selected.size(); ++i)
    {
        const ExpertRequest& request = requests[selected[i].request_index];
        if (request.route_aggregation.routes.size() != request.rows())
            return false;
        for (size_t row = 0; row < request.rows(); ++row)
        {
            const ExpertRoute& route = request.route_aggregation.routes[row];
            if (route.token_index >= aggregated_output->rows())
                return false;
            float* destination = aggregated_output->row(route.token_index);
            const float* source = request.output->row(row);
            for (uint32_t column = 0; column < output_columns; ++column)
                destination[column] += route.weight * source[column];
        }
        if (request.route_aggregation.completed)
            *request.route_aggregation.completed = 1;
    }
    return true;
}

// --- VulkanExpertVictimCache -------------------------------------------------

static uint64_t reclaim_pool(VkWeightAllocator* allocator, uint64_t target,
                             bool (*evict_batch)(void*), void* user)
{
    if (!allocator)
        return 0;

    const uint64_t before = allocator->physical_bytes();
    (void)allocator->reclaim_empty();

    for (;;)
    {
        const uint64_t cur = allocator->physical_bytes();
        const uint64_t freed = before > cur ? before - cur : 0;
        if (target != 0 && freed >= target)
            return freed;
        if (!evict_batch(user))
            break;
        (void)allocator->reclaim_empty();
    }

    const uint64_t after = allocator->physical_bytes();
    return before > after ? before - after : 0;
}

uint64_t VulkanExpertVictimCache::reclaim_vram_callback(uint64_t target, void* userdata)
{
    return static_cast<VulkanExpertVictimCache*>(userdata)->reclaim_vram(target);
}

VulkanExpertVictimCache::VulkanExpertVictimCache(std::shared_ptr<VulkanContext> _context, uint64_t _cache_size,
                                                 uint64_t physical_limit_bytes)
    : context(std::move(_context)),
      cache_size(_cache_size)
{
    next_download_slot.init(0);
    try
    {
        const uint64_t physical_limit = resolve_physical_limit(cache_size, physical_limit_bytes);
        weight_allocator = std::make_shared<VkWeightAllocator>(context->device(),
                                                               static_cast<size_t>(std::min(cache_size, gpu_expert_block_size)),
                                                               physical_limit);
        upload_staging_allocator = context->device()->acquire_staging_allocator();
        for (DownloadSlot& slot : download_slots)
            slot.staging_allocator = context->device()->acquire_staging_allocator();
        if (VkKvAllocator* kv = context->kv_allocator())
            reclaim_id = kv->add_reclaimer(&VulkanExpertVictimCache::reclaim_vram_callback, this);
        worker = std::thread(&VulkanExpertVictimCache::worker_loop, this);
    }
    catch (...)
    {
        if (context && reclaim_id != 0)
        {
            if (VkKvAllocator* kv = context->kv_allocator())
                kv->remove_reclaimer(reclaim_id);
            reclaim_id = 0;
        }
        if (upload_staging_allocator)
            context->device()->reclaim_staging_allocator(upload_staging_allocator);
        for (DownloadSlot& slot : download_slots)
        {
            if (slot.staging_allocator)
                context->device()->reclaim_staging_allocator(slot.staging_allocator);
        }
        throw;
    }
}

VulkanExpertVictimCache::~VulkanExpertVictimCache()
{
    if (context && reclaim_id != 0)
    {
        if (VkKvAllocator* kv = context->kv_allocator())
            kv->remove_reclaimer(reclaim_id);
        reclaim_id = 0;
    }
    {
        mutex.lock();
        stopping = true;
        while (!pending.empty())
        {
            pending_size -= pending.front().size;
            pending_keys.erase(pending.front().key);
            pending.pop_front();
            ++dropped_admissions;
        }
        mutex.unlock();
    }
    work_available.broadcast();
    if (worker.joinable())
        worker.join();

    {
        mutex.lock();
        for (auto& kv : entries)
            kv.second->residency_token.reset();
        entries.clear();
        mutex.unlock();
    }
    context->device()->reclaim_staging_allocator(upload_staging_allocator);
    for (DownloadSlot& slot : download_slots)
    {
        slot.staging = ncnn::VkMat();
        context->device()->reclaim_staging_allocator(slot.staging_allocator);
    }
}

void VulkanExpertVictimCache::admit(std::string key, std::shared_ptr<const TensorData> gate_up,
                                    std::shared_ptr<const TensorData> down,
                                    ExpertVictimExecutionMetadata execution)
{
    if (!gate_up || !down)
        return;

    const uint64_t alignment = std::max<uint64_t>(4, context->device()->info.buffer_offset_alignment());
    uint64_t cursor = 0;
    uint64_t gate_blocks_offset = 0;
    uint64_t gate_scales_offset = 0;
    uint64_t down_blocks_offset = 0;
    uint64_t down_scales_offset = 0;
    uint64_t gate_blocks_size = 0;
    uint64_t gate_scales_size = 0;
    uint64_t down_blocks_size = 0;
    uint64_t down_scales_size = 0;
    const auto mxfp4_payload = [](const TensorData& tensor) {
        return tensor.dtype == DType::MxFp4
               && tensor.mxfp4_blocks.size() == tensor.element_count() / 2
               && tensor.mxfp4_scales.size() == tensor.element_count() / 32;
    };
    const auto qnk_payload = [](const TensorData& tensor) {
        if (!is_qnk_dtype(tensor.dtype) || tensor.shape.size() != 2)
            return false;
        return tensor.qnk_values().size() == qnk_storage_bytes(tensor.dtype, tensor.shape[0], tensor.shape[1]);
    };
    const auto bf16_payload = [](const TensorData& tensor) {
        return tensor.dtype == DType::BFloat16 && tensor.shape.size() == 2
               && tensor.bfloat16_values().size() == tensor.element_count();
    };

    DType dtype = gate_up->dtype;
    if (mxfp4_payload(*gate_up) && mxfp4_payload(*down))
    {
        gate_blocks_size = gate_up->mxfp4_blocks.size();
        gate_scales_size = gate_up->mxfp4_scales.size();
        down_blocks_size = down->mxfp4_blocks.size();
        down_scales_size = down->mxfp4_scales.size();
        if (!append_segment(gate_blocks_size, alignment, cursor, gate_blocks_offset)
            || !append_segment(gate_scales_size, alignment, cursor, gate_scales_offset)
            || !append_segment(down_blocks_size, alignment, cursor, down_blocks_offset)
            || !append_segment(down_scales_size, alignment, cursor, down_scales_offset))
        {
            return;
        }
    }
    else if (qnk_payload(*gate_up) && qnk_payload(*down))
    {
        gate_blocks_size = gate_up->qnk_values().size();
        down_blocks_size = down->qnk_values().size();
        if (!append_segment(gate_blocks_size, alignment, cursor, gate_blocks_offset)
            || !append_segment(down_blocks_size, alignment, cursor, down_blocks_offset))
        {
            return;
        }
    }
    else if (bf16_payload(*gate_up) && bf16_payload(*down))
    {
        gate_blocks_size = gate_up->element_count() * sizeof(uint16_t);
        down_blocks_size = down->element_count() * sizeof(uint16_t);
        if (!append_segment(gate_blocks_size, alignment, cursor, gate_blocks_offset)
            || !append_segment(down_blocks_size, alignment, cursor, down_blocks_offset))
        {
            return;
        }
    }
    else
    {
        return;
    }

    const uint64_t size = cursor;
    if (size == 0 || size > cache_size || size > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        return;

    mutex.lock();
    if (stopping || entries.find(key) != entries.end() || pending_keys.find(key) != pending_keys.end())
    {
        mutex.unlock();
        return;
    }

    while (!pending.empty() && pending_size > cache_size - size)
    {
        pending_size -= pending.front().size;
        pending_keys.erase(pending.front().key);
        pending.pop_front();
        ++dropped_admissions;
    }
    if (pending_size > cache_size - size)
    {
        ++dropped_admissions;
        mutex.unlock();
        return;
    }

    PendingAdmission admission;
    admission.key = std::move(key);
    admission.gate_up = std::move(gate_up);
    admission.down = std::move(down);
    admission.dtype = dtype;
    admission.size = size;
    admission.gate_blocks_offset = gate_blocks_offset;
    admission.gate_scales_offset = gate_scales_offset;
    admission.down_blocks_offset = down_blocks_offset;
    admission.down_scales_offset = down_scales_offset;
    admission.execution = execution;

    // Victim admission is best effort. Publish accounting only after both
    // allocations succeed, and roll back the key if deque growth fails.
    try
    {
        const auto inserted = pending_keys.insert(admission.key);
        if (!inserted.second)
        {
            mutex.unlock();
            return;
        }
        try
        {
            pending.push_back(std::move(admission));
        }
        catch (...)
        {
            pending_keys.erase(inserted.first);
            throw;
        }
    }
    catch (...)
    {
        ++dropped_admissions;
        mutex.unlock();
        return;
    }
    pending_size += size;
    ++admissions;
    mutex.unlock();
    work_available.signal();
}

Optional<VulkanExpertVictimCache::DeviceOperationLease> VulkanExpertVictimCache::find_device_operation(StringView key)
{
    std::shared_ptr<DeviceEntry> entry;
    {
        mutex.lock();
        const auto existing = entries.find(std::string(key));
        if (existing == entries.end() || !existing->second->execution.enabled
            || existing->second->dtype != DType::MxFp4)
        {
            mutex.unlock();
            return nullopt;
        }

        entry = existing->second;
        if (entry->operation)
        {
            // The returned operator itself retains the entry's allocator,
            // even when a caller keeps it after releasing the explicit pin.
            std::shared_ptr<Mxfp4Expert_vulkan> op_ptr(entry, entry->operation.get());
            mutex.unlock();
            return DeviceOperationLease{
                std::move(op_ptr),
                std::move(entry),
            };
        }
        if (entry->operation_attempted)
        {
            mutex.unlock();
            return nullopt;
        }
        entry->operation_attempted = true;
        mutex.unlock();
    }

    const Mxfp4DeviceMatrixView_vulkan gate_up{
        entry->gate_output_columns,
        entry->gate_input_columns,
        entry->gate_blocks_size,
        entry->gate_scales_size,
        static_cast<size_t>(entry->gate_blocks_offset),
        static_cast<size_t>(entry->gate_scales_offset),
    };
    const Mxfp4DeviceMatrixView_vulkan down{
        entry->down_output_columns,
        entry->down_input_columns,
        entry->down_blocks_size,
        entry->down_scales_size,
        static_cast<size_t>(entry->down_blocks_offset),
        static_cast<size_t>(entry->down_scales_offset),
    };
    auto operation = Mxfp4Expert_vulkan::create_from_device_storage(gate_up, entry->execution.gate_up_bias, down,
                                                                    entry->execution.down_bias,
                                                                    entry->execution.activation_limit,
                                                                    static_cast<uint32_t>(context->device()->info.device_index()),
                                                                    entry->data, entry->execution.activation,
                                                                    context->runtime(), context->optimization_flags());
    if (!operation)
        return nullopt;

    {
        mutex.lock();
        entry->operation = operation;
        mutex.unlock();
    }
    return DeviceOperationLease{
        std::shared_ptr<Mxfp4Expert_vulkan>(entry, operation.get()),
        std::move(entry),
    };
}

void VulkanExpertVictimCache::touch_device_operations(Span<const StringView> keys)
{
    mutex.lock();
    for (StringView key : keys)
    {
        const auto existing = entries.find(std::string(key));
        if (existing != entries.end())
            existing->second->used_at = ++clock;
    }
    mutex.unlock();
}

Optional<ExpertVictimPair> VulkanExpertVictimCache::restore(const std::string& key,
                                                            const TensorData& gate_up_source,
                                                            const TensorData& down_source)
{
    std::shared_ptr<DeviceEntry> entry;
    {
        mutex.lock();
        const auto existing = entries.find(key);
        if (existing == entries.end())
        {
            ++misses;
            mutex.unlock();
            return nullopt;
        }
        entry = existing->second;
        entry->used_at = ++clock;
        mutex.unlock();
    }

    ExpertVictimPair restored;
    const bool mapped_restore = entry->data.mapped_ptr() != nullptr;
    if (!download(*entry, gate_up_source, down_source, restored))
    {
        mutex.lock();
        ++restore_failures;
        const auto existing = entries.find(key);
        if (existing != entries.end() && existing->second == entry)
        {
            resident_size -= entry->size;
            entry->residency_token.reset();
            entries.erase(existing);
        }
        mutex.unlock();
        return nullopt;
    }

    {
        mutex.lock();
        ++hits;
        bytes_downloaded += entry->size;
        if (mapped_restore)
            ++mapped_restores;
        mutex.unlock();
    }
    return restored;
}

void VulkanExpertVictimCache::set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator)
{
    mutex.lock();
    residency_coordinator = std::move(coordinator);
    for (auto& kv : entries)
    {
        if (residency_coordinator)
            kv.second->residency_token.bind(*residency_coordinator, kv.first);
        else
            kv.second->residency_token.reset();
    }
    mutex.unlock();
}

void VulkanExpertVictimCache::wait_for_background_work()
{
    mutex.lock();
    while (!pending.empty() || active_admissions != 0)
        idle.wait(mutex);
    mutex.unlock();
}

ExpertVictimCacheStatistics VulkanExpertVictimCache::statistics() const
{
    mutex.lock();
    const ExpertVictimCacheStatistics stats{hits,
                                            misses,
                                            admissions,
                                            0,
                                            0,
                                            0,
                                            stores,
                                            evictions,
                                            dropped_admissions,
                                            restore_failures,
                                            bytes_uploaded,
                                            bytes_downloaded,
                                            mapped_stores,
                                            mapped_restores,
                                            resident_size,
                                            pending_size};
    mutex.unlock();
    return stats;
}

uint64_t VulkanExpertVictimCache::capacity() const noexcept
{
    return cache_size;
}

uint64_t VulkanExpertVictimCache::reclaim_vram(uint64_t target)
{
    auto* allocator = static_cast<VkWeightAllocator*>(weight_allocator.get());
    return reclaim_pool(allocator, target, [](void* user) -> bool {
                            auto* self = static_cast<VulkanExpertVictimCache*>(user);
                            std::array<std::shared_ptr<DeviceEntry>, 8> evicted;
                            size_t count = 0;
                            {
                                self->mutex.lock();
                                if (self->stopping || self->entries.empty())
                                {
                                    self->mutex.unlock();
                                    return false;
                                }

                                for (; count < evicted.size(); ++count)
                                {
                                    auto victim = self->entries.end();
                                    for (auto it = self->entries.begin(); it != self->entries.end(); ++it)
                                    {
                                        if (it->second.use_count() == 1
                                            && (victim == self->entries.end() || it->second->used_at < victim->second->used_at))
                                            victim = it;
                                    }
                                    if (victim == self->entries.end())
                                        break;
                                    self->resident_size -= victim->second->size;
                                    victim->second->residency_token.reset();
                                    evicted[count] = std::move(victim->second);
                                    self->entries.erase(victim);
                                    ++self->evictions;
                                }
                                self->mutex.unlock();
                            }
                            return count > 0; }, this);
}

bool VulkanExpertVictimCache::append_segment(uint64_t size, uint64_t alignment, uint64_t& cursor, uint64_t& offset)
{
    if (size == 0 || alignment == 0)
        return false;
    const uint64_t remainder = cursor % alignment;
    const uint64_t padding = remainder == 0 ? 0 : alignment - remainder;
    if (cursor > std::numeric_limits<uint64_t>::max() - padding)
        return false;
    cursor += padding;
    offset = cursor;
    if (cursor > std::numeric_limits<uint64_t>::max() - size)
        return false;
    cursor += size;
    return true;
}

MxFp4ByteBuffer VulkanExpertVictimCache::copy_bytes(const uint8_t* source, uint64_t offset, uint64_t byte_count)
{
    MxFp4ByteBuffer result;
    result.assign(source + offset, static_cast<size_t>(byte_count));
    return result;
}

void VulkanExpertVictimCache::materialize(const DeviceEntry& entry, const TensorData& gate_up_source,
                                          const TensorData& down_source, const uint8_t* source,
                                          ExpertVictimPair& restored)
{
    restored.gate_up = std::make_shared<TensorData>();
    restored.down = std::make_shared<TensorData>();
    if (entry.dtype == DType::MxFp4)
    {
        restored.gate_up->dtype = DType::MxFp4;
        restored.gate_up->shape = gate_up_source.shape;
        restored.gate_up->mxfp4_blocks = copy_bytes(source, entry.gate_blocks_offset, entry.gate_blocks_size);
        restored.gate_up->mxfp4_scales = copy_bytes(source, entry.gate_scales_offset, entry.gate_scales_size);
        restored.down->dtype = DType::MxFp4;
        restored.down->shape = down_source.shape;
        restored.down->mxfp4_blocks = copy_bytes(source, entry.down_blocks_offset, entry.down_blocks_size);
        restored.down->mxfp4_scales = copy_bytes(source, entry.down_scales_offset, entry.down_scales_size);
        return;
    }
    if (entry.dtype == DType::BFloat16)
    {
        restored.gate_up->dtype = DType::BFloat16;
        restored.gate_up->shape = gate_up_source.shape;
        restored.gate_up->bfloat16_data.resize(static_cast<size_t>(entry.gate_blocks_size / sizeof(uint16_t)));
        std::memcpy(restored.gate_up->bfloat16_data.data(), source + entry.gate_blocks_offset,
                    static_cast<size_t>(entry.gate_blocks_size));
        restored.down->dtype = DType::BFloat16;
        restored.down->shape = down_source.shape;
        restored.down->bfloat16_data.resize(static_cast<size_t>(entry.down_blocks_size / sizeof(uint16_t)));
        std::memcpy(restored.down->bfloat16_data.data(), source + entry.down_blocks_offset,
                    static_cast<size_t>(entry.down_blocks_size));
        return;
    }
    // Qn_K: the resident payload is one contiguous native block range. Keep it
    // as a mapped buffer so the restored operator decodes in place.
    restored.gate_up->dtype = entry.dtype;
    restored.gate_up->shape = gate_up_source.shape;
    restored.gate_up->qnk_interleave_rows = entry.qnk_interleave_rows;
    restored.gate_up->input_column_indices = entry.gate_input_column_indices;
    restored.down->dtype = entry.dtype;
    restored.down->shape = down_source.shape;
    restored.down->qnk_interleave_rows = entry.qnk_interleave_rows;
    restored.down->input_column_indices = entry.down_input_column_indices;
    if (entry.gate_blocks_size != 0)
    {
        auto bytes = std::make_shared<std::vector<uint8_t>>(source + entry.gate_blocks_offset,
                                                            source + entry.gate_blocks_offset + entry.gate_blocks_size);
        restored.gate_up->mapped_data = std::shared_ptr<const uint8_t>(bytes, bytes->data());
        restored.gate_up->mapped_size = entry.gate_blocks_size;
    }
    if (entry.down_blocks_size != 0)
    {
        auto bytes = std::make_shared<std::vector<uint8_t>>(source + entry.down_blocks_offset,
                                                            source + entry.down_blocks_offset + entry.down_blocks_size);
        restored.down->mapped_data = std::shared_ptr<const uint8_t>(bytes, bytes->data());
        restored.down->mapped_size = entry.down_blocks_size;
    }
}

std::shared_ptr<VulkanExpertVictimCache::DeviceEntry> VulkanExpertVictimCache::upload(const PendingAdmission& admission)
{
    if (admission.size > static_cast<uint64_t>(std::numeric_limits<int>::max()) - 15)
        return {};

    // Match the physical size of the previous one-dimensional host Mat.
    const size_t upload_size = (static_cast<size_t>(admission.size) + 15) / 16 * 16;
    auto entry = std::make_shared<DeviceEntry>();
    entry->size = admission.size;
    entry->dtype = admission.dtype;
    if (admission.dtype == DType::MxFp4)
    {
        entry->gate_blocks_size = admission.gate_up->mxfp4_blocks.size();
        entry->gate_scales_size = admission.gate_up->mxfp4_scales.size();
        entry->down_blocks_size = admission.down->mxfp4_blocks.size();
        entry->down_scales_size = admission.down->mxfp4_scales.size();
    }
    else if (admission.dtype == DType::BFloat16)
    {
        entry->gate_blocks_size = admission.gate_up->element_count() * sizeof(uint16_t);
        entry->down_blocks_size = admission.down->element_count() * sizeof(uint16_t);
    }
    else
    {
        entry->gate_blocks_size = admission.gate_up->qnk_values().size();
        entry->down_blocks_size = admission.down->qnk_values().size();
        entry->qnk_interleave_rows = admission.gate_up->qnk_interleave_rows;
        entry->gate_input_column_indices = admission.gate_up->input_column_indices;
        entry->down_input_column_indices = admission.down->input_column_indices;
    }
    entry->gate_blocks_offset = admission.gate_blocks_offset;
    entry->gate_scales_offset = admission.gate_scales_offset;
    entry->down_blocks_offset = admission.down_blocks_offset;
    entry->down_scales_offset = admission.down_scales_offset;
    if (admission.gate_up->shape.size() == 2)
    {
        entry->gate_output_columns = admission.gate_up->shape[0];
        entry->gate_input_columns = admission.gate_up->shape[1];
    }
    if (admission.down->shape.size() == 2)
    {
        entry->down_output_columns = admission.down->shape[0];
        entry->down_input_columns = admission.down->shape[1];
    }
    entry->execution = admission.execution;
    entry->weight_allocator = weight_allocator;

    auto* independent_allocator = static_cast<VkWeightAllocator*>(weight_allocator.get());
    VkWeightTransfer command(context, upload_staging_allocator);
    const auto payload = command.prepare_storage(upload_size, independent_allocator);
    if (payload.size() != upload_size)
        return {};

    // Zero only padding gaps between copied payloads rather than the full multi-MB buffer.
    const std::pair<uint64_t, uint64_t> raw_spans[] = {
        {admission.gate_blocks_offset, entry->gate_blocks_size},
        {admission.gate_scales_offset, entry->gate_scales_size},
        {admission.down_blocks_offset, entry->down_blocks_size},
        {admission.down_scales_offset, entry->down_scales_size},
    };
    std::pair<uint64_t, uint64_t> spans[4];
    size_t span_count = 0;
    for (const auto& s : raw_spans)
    {
        if (s.second != 0)
            spans[span_count++] = s;
    }
    std::sort(spans, spans + span_count);
    uint64_t cursor = 0;
    for (size_t i = 0; i < span_count; ++i)
    {
        if (spans[i].first > cursor)
            std::memset(payload.data() + cursor, 0, static_cast<size_t>(spans[i].first - cursor));
        cursor = std::max(cursor, spans[i].first + spans[i].second);
    }
    if (cursor < payload.size())
        std::memset(payload.data() + cursor, 0, static_cast<size_t>(payload.size() - cursor));
    if (admission.dtype == DType::MxFp4)
    {
        std::memcpy(payload.data() + admission.gate_blocks_offset,
                    admission.gate_up->mxfp4_blocks.data(),
                    admission.gate_up->mxfp4_blocks.size());
        std::memcpy(payload.data() + admission.gate_scales_offset,
                    admission.gate_up->mxfp4_scales.data(),
                    admission.gate_up->mxfp4_scales.size());
        std::memcpy(payload.data() + admission.down_blocks_offset,
                    admission.down->mxfp4_blocks.data(),
                    admission.down->mxfp4_blocks.size());
        std::memcpy(payload.data() + admission.down_scales_offset,
                    admission.down->mxfp4_scales.data(),
                    admission.down->mxfp4_scales.size());
    }
    else if (admission.dtype == DType::BFloat16)
    {
        const Span<const uint16_t> gate_values = admission.gate_up->bfloat16_values();
        const Span<const uint16_t> down_values = admission.down->bfloat16_values();
        std::memcpy(payload.data() + admission.gate_blocks_offset, gate_values.data(),
                    static_cast<size_t>(entry->gate_blocks_size));
        std::memcpy(payload.data() + admission.down_blocks_offset, down_values.data(),
                    static_cast<size_t>(entry->down_blocks_size));
    }
    else
    {
        const Span<const uint8_t> gate_values = admission.gate_up->qnk_values();
        const Span<const uint8_t> down_values = admission.down->qnk_values();
        std::memcpy(payload.data() + admission.gate_blocks_offset, gate_values.data(),
                    static_cast<size_t>(entry->gate_blocks_size));
        std::memcpy(payload.data() + admission.down_blocks_offset, down_values.data(),
                    static_cast<size_t>(entry->down_blocks_size));
    }
    if (!command.record_prepared_storage(entry->data, independent_allocator) || !command.submit_and_wait())
        return {};
    return entry;
}

bool VulkanExpertVictimCache::download(const DeviceEntry& entry, const TensorData& gate_up_source,
                                       const TensorData& down_source, ExpertVictimPair& restored)
{
    if (gate_up_source.shape.size() != 2 || gate_up_source.shape[0] != entry.gate_output_columns
        || gate_up_source.shape[1] != entry.gate_input_columns
        || down_source.shape.size() != 2 || down_source.shape[0] != entry.down_output_columns
        || down_source.shape[1] != entry.down_input_columns)
    {
        return false;
    }
    if (entry.dtype == DType::MxFp4)
    {
        if (!gate_up_source.mxfp4_file_storage || !down_source.mxfp4_file_storage)
            return false;
        const WeightStorage& gate_file = *gate_up_source.mxfp4_file_storage;
        const WeightStorage& down_file = *down_source.mxfp4_file_storage;
        if (gate_file.blocks_size != entry.gate_blocks_size || gate_file.scales_size != entry.gate_scales_size
            || down_file.blocks_size != entry.down_blocks_size || down_file.scales_size != entry.down_scales_size)
        {
            return false;
        }
    }
    else if (entry.dtype == DType::BFloat16)
    {
        if (gate_up_source.dtype != DType::BFloat16 || down_source.dtype != DType::BFloat16
            || gate_up_source.element_count() * sizeof(uint16_t) != entry.gate_blocks_size
            || down_source.element_count() * sizeof(uint16_t) != entry.down_blocks_size)
        {
            return false;
        }
    }
    else
    {
        if (gate_up_source.dtype != entry.dtype || down_source.dtype != entry.dtype
            || qnk_storage_bytes(gate_up_source.dtype, entry.gate_output_columns, entry.gate_input_columns)
                   != entry.gate_blocks_size
            || qnk_storage_bytes(down_source.dtype, entry.down_output_columns, entry.down_input_columns)
                   != entry.down_blocks_size)
        {
            return false;
        }
    }

    if (entry.data.mapped_ptr())
    {
        entry.data.allocator->invalidate(entry.data.data);
        materialize(entry, gate_up_source, down_source, static_cast<const uint8_t*>(entry.data.mapped_ptr()), restored);
        entry.data.data->access_flags = VK_ACCESS_HOST_READ_BIT;
        entry.data.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
        return true;
    }

    DownloadSlot& slot = download_slots[static_cast<size_t>(next_download_slot.fetch_add(1)) % download_slots.size()];
    slot.mutex.lock();
    slot.staging.create(static_cast<int>(entry.size), sizeof(uint8_t), slot.staging_allocator);
    if (slot.staging.empty() || !slot.staging.mapped_ptr())
    {
        slot.mutex.unlock();
        return false;
    }

    {
        Mutex& command_mutex = context->command_mutex();
        command_mutex.lock();
        ncnn::Option option = make_vk_opt(*context);
        option.blob_vkallocator = slot.staging_allocator;
        option.workspace_vkallocator = slot.staging_allocator;
        option.staging_vkallocator = slot.staging_allocator;
        ncnn::VkCompute command(context->device());
        command.record_clone(entry.data, slot.staging, option);
        const bool ok = !slot.staging.empty() && submit_wait(command, context->device()) == 0;
        command_mutex.unlock();
        if (!ok)
        {
            slot.mutex.unlock();
            return false;
        }
    }
    slot.staging.allocator->invalidate(slot.staging.data);
    const uint8_t* source = static_cast<const uint8_t*>(slot.staging.mapped_ptr());
    materialize(entry, gate_up_source, down_source, source, restored);
    slot.staging.data->access_flags = VK_ACCESS_HOST_READ_BIT;
    slot.staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    slot.mutex.unlock();
    return true;
}

void VulkanExpertVictimCache::worker_loop()
{
    for (;;)
    {
        PendingAdmission admission;
        {
            mutex.lock();
            while (!stopping && pending.empty())
                work_available.wait(mutex);
            if (stopping && pending.empty())
            {
                mutex.unlock();
                return;
            }
            admission = std::move(pending.front());
            pending.pop_front();
            ++active_admissions;
            mutex.unlock();
        }

        std::shared_ptr<DeviceEntry> entry;
        try
        {
            entry = upload(admission);
        }
        catch (...)
        {
            entry.reset();
        }
        {
            mutex.lock();
            pending_size -= admission.size;
            pending_keys.erase(admission.key);
            if (entry)
            {
                while (resident_size > cache_size - entry->size)
                {
                    auto victim = entries.end();
                    for (auto iterator = entries.begin(); iterator != entries.end(); ++iterator)
                    {
                        if (iterator->second.use_count() != 1)
                            continue;
                        if (victim == entries.end() || iterator->second->used_at < victim->second->used_at)
                            victim = iterator;
                    }
                    if (victim == entries.end())
                        break;
                    resident_size -= victim->second->size;
                    victim->second->residency_token.reset();
                    entries.erase(victim);
                    ++evictions;
                }
                if (resident_size <= cache_size - entry->size)
                {
                    bool installed = false;
                    try
                    {
                        installed = entries.emplace(admission.key, entry).second;
                    }
                    catch (...)
                    {
                        installed = false;
                    }
                    if (installed)
                    {
                        if (residency_coordinator)
                            entry->residency_token.bind(*residency_coordinator, admission.key);
                        entry->used_at = ++clock;
                        resident_size += entry->size;
                        bytes_uploaded += entry->size;
                        if (entry->data.mapped_ptr())
                            ++mapped_stores;
                        ++stores;
                    }
                    else
                    {
                        ++dropped_admissions;
                    }
                }
                else
                {
                    ++dropped_admissions;
                }
            }
            else
            {
                ++dropped_admissions;
            }
            --active_admissions;
            if (pending.empty() && active_admissions == 0)
                idle.broadcast();
            mutex.unlock();
        }
    }
}

std::shared_ptr<ExpertVictimCache> create_vulkan_victim_cache(uint64_t cache_size, uint32_t device_index,
                                                              const VulkanRuntimePtr& vulkan_runtime,
                                                              uint64_t optimization_flags,
                                                              uint64_t physical_limit_bytes)
{
    const std::shared_ptr<VulkanContext> context = VulkanContext::acquire(device_index,
                                                                          vulkan_runtime,
                                                                          optimization_flags);
    if (!context || cache_size == 0)
        return {};
    return std::make_shared<VulkanExpertVictimCache>(context, cache_size, physical_limit_bytes);
}

// --- VulkanExpertBackend -----------------------------------------------------

uint64_t VulkanExpertBackend::reclaim_vram_callback(uint64_t target, void* userdata)
{
    return static_cast<VulkanExpertBackend*>(userdata)->reclaim_vram(target);
}

// Foreground admissions hold admission_mutex. Retry only the allocation
// that hit the pool limit so earlier copies stay in the transfer batch.
struct VulkanExpertBackend::WeightAllocator final : VkWeightAllocator
{
    using VkWeightAllocator::block_count;
    using VkWeightAllocator::fastMalloc;
    using VkWeightAllocator::VkWeightAllocator;

    ncnn::VkBufferMemory* fastMalloc(size_t size) override
    {
        bool deferred = false;
        ncnn::VkBufferMemory* buffer = allocate(size, *this, false, cache && remaining ? &deferred : nullptr);
        while (!buffer && cache && remaining)
        {
            const uint64_t count = physical_limit_rejections();
            if (!deferred && count == rejected)
                break;

            // The allocator lock is released before taking the cache lock.
            bool evicted = false;
            cache->mutex.lock();
            try
            {
                const auto ghost = cache->entries.find(request->key);
                const bool frequent = ghost != cache->entries.end() && ghost->second->frequent;
                if (!cache->stopping)
                    evicted = cache->evict_one_locked(frequent, request->residency_group, request->size, true);
                cache->retired.swap(cache->retired_entries);
            }
            catch (...)
            {
                cache->mutex.unlock();
                throw;
            }
            cache->mutex.unlock();
            cache->recycle_entries();
            if (!evicted)
                return deferred ? VkWeightAllocator::fastMalloc(size) : nullptr;
            deferred = false;
            rejected = count;
            --remaining;
            buffer = VkWeightAllocator::fastMalloc(size);
        }
        return buffer;
    }

    // Entries can outlive the backend. Borrow it only while creating weights.
    VulkanExpertBackend* cache = nullptr;
    const PendingAdmission* request = nullptr;
    size_t remaining = 0;
    uint64_t rejected = 0;
};

VulkanExpertBackend::VulkanExpertBackend(uint64_t _cache_size,
                                         uint32_t _vulkan_device_index,
                                         std::shared_ptr<VulkanExpertVictimCache> _device_weight_source,
                                         VulkanRuntimePtr _vulkan_runtime,
                                         uint64_t _optimization_flags,
                                         uint64_t physical_limit_bytes)
    : cache_size(_cache_size),
      vulkan_device_index(_vulkan_device_index),
      vulkan_runtime(std::move(_vulkan_runtime)),
      optimization_flags(_optimization_flags),
      device_weight_source(std::move(_device_weight_source))
{
    vulkan_context = VulkanContext::acquire(vulkan_device_index,
                                            vulkan_runtime,
                                            optimization_flags);
    if (vulkan_context && cache_size != 0)
    {
        const uint64_t allocator_block_size = std::min(cache_size, gpu_expert_block_size);
        const uint64_t physical_limit = resolve_physical_limit(cache_size, physical_limit_bytes);
        expert_weight_allocator = std::make_shared<WeightAllocator>(vulkan_context->device(),
                                                                    static_cast<size_t>(allocator_block_size),
                                                                    physical_limit);
        admission_staging_allocator = std::unique_ptr<VkStagingAllocator>(new VkStagingAllocator(vulkan_context->device(), allocator_block_size));
        upload.reset(new VkWeightBatch(vulkan_context, admission_staging_allocator.get()));
        spare_entries.reserve(default_demand_window_requests);
        active_keys.reserve(default_demand_window_requests);
        if (VkKvAllocator* kv = vulkan_context->kv_allocator())
            reclaim_id = kv->add_reclaimer(&VulkanExpertBackend::reclaim_vram_callback, this);
    }
    try
    {
        worker = std::thread(&VulkanExpertBackend::worker_loop, this);
        execution_worker = std::thread(&VulkanExpertBackend::execution_loop, this);
        demand_worker = std::thread(&VulkanExpertBackend::demand_loop, this);
    }
    catch (...)
    {
        stop_workers();
        throw;
    }
}

VulkanExpertBackend::~VulkanExpertBackend()
{
    stop_workers();
    retired_entries.clear();
    entries.clear();
}

void VulkanExpertBackend::stop_workers()
{
    if (vulkan_context && reclaim_id != 0)
    {
        if (VkKvAllocator* kv = vulkan_context->kv_allocator())
            kv->remove_reclaimer(reclaim_id);
        reclaim_id = 0;
    }
    {
        mutex.lock();
        stopping = true;
        dropped_admissions += pending.size();
        for (const PendingAdmission& admission : pending)
            pending_size -= admission.size;
        pending_keys.clear();
        pending.clear();
        mutex.unlock();
        // Active uploads retain their own reservation until they finish;
        // remove only queued references from pending_size.
    }
    work_available.broadcast();
    execution_available.broadcast();
    demand_available.broadcast();
    demand_slot.broadcast();
    if (demand_worker.joinable())
        demand_worker.join();
    if (worker.joinable())
        worker.join();
    if (execution_worker.joinable())
        execution_worker.join();
}

void VulkanExpertBackend::set_foreground_active(bool active) noexcept
{
    mutex.lock();
    bool notify_worker = false;
    if (active)
    {
        // Background staging uses a distinct command/allocator domain. Stop
        // speculative admissions at the next queue boundary without waiting
        // for an already submitted independent transfer.
        ++foreground_depth;
    }
    else if (foreground_depth != 0)
    {
        if (--foreground_depth == 0)
            notify_worker = true;
    }
    mutex.unlock();
    if (notify_worker)
        work_available.broadcast();
}

bool VulkanExpertBackend::make_admission(const ExpertDemandRequest& request,
                                         PendingAdmission& admission) const
{
    if (!expert_weight_allocator
        || (request.gate_up && request.gate_up->mxfp4_file_storage)
        || (request.down && request.down->mxfp4_file_storage)
        || (request.up && request.up->mxfp4_file_storage))
        return false;
    if (request.key.empty() || !request.gate_up || !request.down)
        return false;

    const TensorData* up_bias = request.up ? request.up_bias : nullptr;
    const uint64_t size = exec_expert_bytes(*request.gate_up, request.up.get(), *request.down, *vulkan_context,
                                            optimization_flags, request.gate_up_bias, up_bias, request.down_bias,
                                            request.activation, request.activation_limit);
    if (size == 0 || size > cache_size)
        return false;

    admission.key.assign(request.key.data(), request.key.size());
    admission.gate_up = request.gate_up;
    admission.down = request.down;
    admission.up = request.up;
    const auto copy_bias = [](std::unique_ptr<TensorData>& dst, const TensorData* src) {
        if (!src)
        {
            dst.reset();
            return;
        }
        if (!dst)
            dst.reset(new TensorData);
        *dst = *src;
    };
    copy_bias(admission.gate_up_bias, request.gate_up_bias);
    copy_bias(admission.down_bias, request.down_bias);
    copy_bias(admission.up_bias, up_bias);
    admission.activation_limit = request.activation_limit;
    admission.activation = request.activation;
    admission.interleaved_gate_up_rows = request.interleaved_gate_up_rows;
    admission.residency_group = request.residency_group;
    admission.size = size;
    return true;
}

bool VulkanExpertBackend::pending_locked(StringView key) const
{
    return pending_keys.find(key) != pending_keys.end()
           || std::find(active_keys.begin(), active_keys.end(), key) != active_keys.end();
}

void VulkanExpertBackend::admit(const ExpertDemandRequest& request)
{
    {
        mutex.lock();
        const bool skip = stopping || find_entry_locked(request.key) || pending_locked(request.key);
        mutex.unlock();
        if (skip)
            return;
    }
    PendingAdmission admission;
    if (!make_admission(request, admission))
        return;
    enqueue_admission(std::move(admission));
}

void VulkanExpertBackend::enqueue_admission(PendingAdmission admission)
{
    const uint64_t size = admission.size;
    mutex.lock();
    if (stopping || find_entry_locked(admission.key) || pending_locked(admission.key))
    {
        mutex.unlock();
        return;
    }

    while (!pending.empty() && pending_size > cache_size - size)
    {
        pending_size -= pending.front().size;
        pending_keys.erase(pending.front().key);
        pending.pop_front();
        ++dropped_admissions;
    }
    if (pending_size > cache_size - size)
    {
        ++dropped_admissions;
        mutex.unlock();
        return;
    }
    auto pos = pending.end();
    try
    {
        pos = pending.insert(pos, std::move(admission));
        pending_keys.emplace(pos->key, pos);
    }
    catch (...)
    {
        if (pos != pending.end())
            pending.erase(pos);
        mutex.unlock();
        throw;
    }
    pending_size += size;
    ++admissions;
    mutex.unlock();
    work_available.signal();
}

bool VulkanExpertBackend::prepare_demand(const ExpertDemandRequest& request,
                                         std::shared_ptr<const void>& pin)
{
    pin.reset();
    PendingAdmission admission;
    try
    {
        if (!make_admission(request, admission))
            return false;
    }
    catch (...)
    {
        return false;
    }
    // A cache hit need not wait for an unrelated upload.
    mutex.lock();
    if (!stopping)
        pin = find_entry_locked(admission.key);
    mutex.unlock();
    return pin || prepare_batch({&admission, 1}, {&pin, 1}, false) == 1;
}

size_t VulkanExpertBackend::prepare_demand_batch(Span<const ExpertDemandRequest> requests,
                                                 Span<std::shared_ptr<const void>> pins)
{
    for (auto& pin : pins)
        pin.reset();
    if (requests.empty() || requests.size() != pins.size())
        return 0;

    std::vector<PendingAdmission> candidates;
    make_candidates(requests, candidates);
    return prepare_batch(candidates, pins);
}

size_t VulkanExpertBackend::make_candidates(Span<const ExpertDemandRequest> requests,
                                            std::vector<PendingAdmission>& candidates) const
{
    const size_t limit = std::min(requests.size(), default_demand_window_requests);
    if (candidates.size() < limit)
        candidates.resize(limit);
    size_t count = 0;
    try
    {
        while (count < limit && make_admission(requests[count], candidates[count]))
            ++count;
    }
    catch (...)
    {
        // Keep the valid prefix if a later snapshot could not be allocated.
    }
    if (count != limit)
        candidates.resize(count);
    return count;
}

size_t VulkanExpertBackend::prepare_batch(Span<const PendingAdmission> candidates,
                                          Span<std::shared_ptr<const void>> pins, bool retry_single)
{
    if (candidates.empty())
        return 0;

    // A larger upload would evict its own prefix before the caller submits it.
    const uint64_t limit = std::min(maximum_demand_window_bytes, cache_size);
    // Every entry point limits the window before reserving cache space.
    std::shared_ptr<Entry> loaded[default_demand_window_requests];
    size_t indices[default_demand_window_requests];
    size_t duplicate[default_demand_window_requests];
    size_t count = 0;
    admission_mutex.lock();
    size_t completed = 0;
    try
    {
        size_t maximum_physical_evictions = 0;

        uint64_t reserved_bytes = 0;
        size_t prefix = 0;
        {
            mutex.lock();
            try
            {
                // Protect this round's cache hits while choosing victims. On a tiny
                // cache, release later hits only if they block the current prefix.
                if (!stopping)
                {
                    for (size_t index = 0; index < candidates.size(); ++index)
                        pins[index] = find_entry_locked(candidates[index].key);
                }
                for (; prefix < candidates.size(); ++prefix)
                {
                    const auto& admission = candidates[prefix];
                    duplicate[prefix] = prefix;
                    if (stopping)
                        break;

                    // A previous reservation may have released later hit pins to
                    // reclaim capacity. Some of those entries can still be resident.
                    if (!pins[prefix])
                        pins[prefix] = find_entry_locked(admission.key);
                    if (pins[prefix])
                        continue;

                    for (size_t index : Span<const size_t>(indices, count))
                    {
                        if (candidates[index].key == admission.key)
                        {
                            duplicate[prefix] = index;
                            break;
                        }
                    }
                    if (duplicate[prefix] != prefix)
                        continue;

                    // An expert larger than the batching cap uploads alone.
                    if (count != 0 && (reserved_bytes >= limit || admission.size > limit - reserved_bytes))
                        break;

                    const auto queued = pending_keys.find(admission.key);
                    const bool already_queued = queued != pending_keys.end();
                    if (already_queued)
                    {
                        const auto pos = queued->second;
                        pending_size -= pos->size;
                        pending_keys.erase(queued);
                        pending.erase(pos);
                    }
                    while (!pending.empty() && pending_size > cache_size - admission.size)
                    {
                        pending_size -= pending.front().size;
                        pending_keys.erase(pending.front().key);
                        pending.pop_front();
                        ++dropped_admissions;
                    }

                    bool capacity_available = pending_size <= cache_size - admission.size
                                              && reserved_bytes <= cache_size - admission.size;
                    const auto ghost = entries.find(admission.key);
                    const bool from_frequent = ghost != entries.end() && ghost->second->frequent;
                    if (capacity_available)
                    {
                        const uint64_t available_resident = cache_size - reserved_bytes - admission.size;
                        while (resident_size > available_resident)
                        {
                            if (evict_one_locked(from_frequent, admission.residency_group, admission.size))
                                continue;
                            for (size_t index = prefix + 1; index < candidates.size(); ++index)
                                pins[index].reset();
                            if (!evict_one_locked(from_frequent, admission.residency_group, admission.size))
                            {
                                capacity_available = false;
                                break;
                            }
                        }
                    }
                    if (!capacity_available)
                    {
                        if (already_queued)
                            ++dropped_admissions;
                        break;
                    }

                    active_keys.push_back(admission.key);
                    pending_size += admission.size;
                    if (!already_queued)
                        ++admissions;
                    reserved_bytes += admission.size;
                    indices[count++] = prefix;
                }
                for (size_t index = prefix; index < pins.size(); ++index)
                    pins[index].reset();
                retired.swap(retired_entries);
                maximum_physical_evictions = recent.size() + frequent.size();
            }
            catch (...)
            {
                pending_size -= reserved_bytes;
                dropped_admissions += count;
                active_keys.clear();
                admission_idle.broadcast();
                mutex.unlock();
                throw;
            }
            mutex.unlock();
        }
        recycle_entries();

        bool upload_succeeded = true;
        if (count != 0)
        {
            auto& allocator = *expert_weight_allocator;
            for (;;)
            {
                allocator.cache = this;
                allocator.remaining = maximum_physical_evictions;
                allocator.rejected = allocator.physical_limit_rejections();
                upload_succeeded = true;
                try
                {
                    for (size_t index = 0; index < count; ++index)
                    {
                        allocator.request = &candidates[indices[index]];
                        loaded[index] = create_entry(*allocator.request);
                        if (!loaded[index])
                        {
                            upload_succeeded = false;
                            break;
                        }
                    }
                    if (upload_succeeded)
                        upload_succeeded = upload->submit();
                }
                catch (...)
                {
                    upload_succeeded = false;
                }
                allocator.cache = nullptr;
                allocator.request = nullptr;
                upload->reset();
                if (upload_succeeded)
                    break;

                std::fill_n(loaded, count, std::shared_ptr<Entry>());

                // A weight pool limit cannot be relieved by freeing host staging.
                // Keep those buffers for the retry, but release local memory and
                // clear the cache on actual upload failures.
                const bool limit_hit = allocator.physical_limit_rejections() != allocator.rejected;
                const uint32_t type = admission_staging_allocator->buffer_memory_type_index;
                if (!limit_hit || type == UINT32_MAX || vulkan_context->device()->is_device_local(type))
                    admission_staging_allocator->clear();

                if (!retry_single)
                    break;
                retry_single = false;
                if (count > 1)
                {
                    mutex.lock();
                    for (size_t index = 1; index < count; ++index)
                    {
                        const auto& dropped = candidates[indices[index]];
                        pending_size -= dropped.size;
                        ++dropped_admissions;
                    }
                    active_keys.resize(1);
                    retired.swap(retired_entries);
                    maximum_physical_evictions = recent.size() + frequent.size();
                    prefix = indices[0] + 1;
                    count = 1;
                    mutex.unlock();
                }
                recycle_entries();
                for (size_t index = indices[0] + 1; index < pins.size(); ++index)
                    pins[index].reset();
            }
        }

        completed = prefix;
        {
            mutex.lock();
            try
            {
                for (size_t index = 0; index < count; ++index)
                {
                    const size_t request_index = indices[index];
                    const auto& admission = candidates[request_index];
                    bool installed = false;
                    try
                    {
                        installed = upload_succeeded && !stopping && install_entry_locked(admission, loaded[index]);
                    }
                    catch (...)
                    {
                        // Installation keeps list/map/size accounting unchanged
                        // when its allocation fails. Release this reservation below.
                    }
                    pending_size -= admission.size;
                    if (installed)
                    {
                        pins[request_index] = std::move(loaded[index]);
                    }
                    else
                    {
                        ++dropped_admissions;
                        completed = std::min(completed, request_index);
                    }
                }
                if (count)
                {
                    active_keys.clear();
                    admission_idle.broadcast();
                }
                for (size_t index = 0; index < completed; ++index)
                {
                    if (duplicate[index] != index)
                        pins[index] = pins[duplicate[index]];
                }
                for (size_t index = completed; index < pins.size(); ++index)
                    pins[index].reset();
            }
            catch (...)
            {
                mutex.unlock();
                throw;
            }
            mutex.unlock();
        }
    }
    catch (...)
    {
        admission_mutex.unlock();
        throw;
    }
    admission_mutex.unlock();
    work_available.broadcast();
    return completed;
}

VulkanExpertBackend::DemandSubmission::~DemandSubmission()
{
    if (!idle)
        recycle();
}

bool VulkanExpertBackend::DemandSubmission::recycle() noexcept
{
    mutex.lock();
    while (!done)
        completed.wait(mutex);
    pins.clear();
    prefix = 0;
    idle = true;
    mutex.unlock();
    return true;
}

size_t VulkanExpertBackend::DemandSubmission::wait(Span<std::shared_ptr<const void>> outputs)
{
    for (auto& pin : outputs)
        pin.reset();
    mutex.lock();
    if (outputs.size() != pins.size())
    {
        mutex.unlock();
        return 0;
    }
    while (!done)
        completed.wait(mutex);
    const size_t count = aborted ? 0 : prefix;
    std::copy_n(pins.begin(), count, outputs.begin());
    mutex.unlock();
    return count;
}

void VulkanExpertBackend::DemandSubmission::abort() noexcept
{
    mutex.lock();
    aborted = true;
    if (done)
        pins.clear();
    mutex.unlock();
}

std::unique_ptr<ExpertDemandSubmission> VulkanExpertBackend::begin_demand_batch(Span<const ExpertDemandRequest> requests,
                                                                                std::unique_ptr<ExpertDemandSubmission> submission)
{
    auto* work = dynamic_cast<DemandSubmission*>(submission.get());
    if (!work || !work->idle)
    {
        work = new DemandSubmission;
        submission.reset(work);
    }

    work->prefix = make_candidates(requests, work->candidates);
    work->pins.resize(requests.size());
    work->aborted = false;
    work->idle = false;

    mutex.lock();
    while (!stopping && demand_pending.size() >= maximum_inflight_demand_windows)
        demand_slot.wait(mutex);
    if (stopping)
    {
        mutex.unlock();
        work->candidates.clear();
        work->prefix = 0;
        return submission;
    }
    try
    {
        demand_pending.push_back(work);
        work->done = false;
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
    demand_available.signal();
    return submission;
}

void VulkanExpertBackend::demand_loop()
{
    for (;;)
    {
        DemandSubmission* work;
        bool stopped = false;
        {
            mutex.lock();
            while (!stopping && demand_pending.empty())
                demand_available.wait(mutex);
            if (demand_pending.empty())
            {
                mutex.unlock();
                return;
            }
            work = demand_pending.front();
            demand_pending.pop_front();
            ++demand_active;
            stopped = stopping;
            demand_slot.signal();
            mutex.unlock();
        }
        bool cancelled = false;
        {
            work->mutex.lock();
            cancelled = work->aborted;
            work->mutex.unlock();
        }
        size_t prefix = 0;
        if (!stopped && !cancelled)
        {
            try
            {
                prefix = prepare_batch({work->candidates.data(), work->prefix}, work->pins);
            }
            catch (...)
            {
                for (auto& pin : work->pins)
                    pin.reset();
            }
        }
        // Reuse host metadata only. Never pin a mapped file or cached weight.
        for (auto& item : Span<PendingAdmission>(work->candidates.data(), work->prefix))
        {
            item.gate_up.reset();
            item.down.reset();
            item.up.reset();
            for (auto* bias : {item.gate_up_bias.get(), item.down_bias.get(), item.up_bias.get()})
            {
                if (!bias)
                    continue;
                TensorData empty;
                empty.shape.swap(bias->shape);
                *bias = std::move(empty);
            }
        }
        {
            work->mutex.lock();
            work->prefix = prefix;
            if (work->aborted)
                work->pins.clear();
            work->done = true;
            // The caller may destroy or reuse the handle after this unlock.
            work->completed.broadcast();
            work->mutex.unlock();
        }
        {
            mutex.lock();
            --demand_active;
            const bool is_idle = demand_pending.empty() && demand_active == 0;
            mutex.unlock();
            if (is_idle)
                admission_idle.broadcast();
        }
    }
}

void VulkanExpertBackend::set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator)
{
    mutex.lock();
    residency_coordinator = std::move(coordinator);
    for (auto& kv : entries)
    {
        const auto& entry = kv.second->entry;
        if (entry)
        {
            if (residency_coordinator)
                entry->residency_token.bind(*residency_coordinator, kv.first);
            else
                entry->residency_token.reset();
        }
    }
    mutex.unlock();
}

void VulkanExpertBackend::recycle_entries()
{
    // ARC only retires unpinned entries. Keep at most one window of host objects.
    for (auto& entry : retired)
    {
        if (spare_entries.size() == default_demand_window_requests)
            break;
        if (!entry->operation || entry.use_count() != 1 || entry->operation.use_count() != 1)
            continue;
        entry->operation->release_weights();
        spare_entries.push_back(std::move(entry));
    }
    retired.clear();
}

std::shared_ptr<VulkanExpertBackend::Entry> VulkanExpertBackend::create_entry(const PendingAdmission& admission)
{
    VkWeightBatch* upload_batch = upload.get();
    const bool mxfp4 = is_packed_mxfp4_expert(admission.gate_up.get(), admission.up.get(), admission.down.get());
    std::shared_ptr<Entry> entry;
    if (mxfp4 && !spare_entries.empty())
    {
        entry = std::move(spare_entries.back());
        spare_entries.pop_back();
    }
    else
    {
        entry = std::make_shared<Entry>();
    }

    if (mxfp4)
    {
        entry->operation = Mxfp4Expert_vulkan::create_with_allocator(*admission.gate_up,
                                                                     admission.gate_up_bias.get(),
                                                                     *admission.down,
                                                                     admission.down_bias.get(),
                                                                     admission.activation_limit,
                                                                     vulkan_device_index,
                                                                     expert_weight_allocator.get(),
                                                                     admission.activation,
                                                                     vulkan_runtime,
                                                                     optimization_flags,
                                                                     upload_batch,
                                                                     std::move(entry->operation));
    }
    else if (admission.up && admission.gate_up->dtype == DType::Float8E4M3
             && admission.up->dtype == DType::Float8E4M3 && admission.down->dtype == DType::Float8E4M3)
    {
        entry->float8_operation = Float8Expert_vulkan::create_with_allocator(*admission.gate_up,
                                                                             *admission.up,
                                                                             *admission.down,
                                                                             admission.activation_limit,
                                                                             vulkan_device_index,
                                                                             expert_weight_allocator.get(),
                                                                             admission.activation,
                                                                             vulkan_runtime,
                                                                             optimization_flags,
                                                                             upload_batch);
    }
    else if (!admission.up && admission.gate_up->dtype == DType::Float8E4M3
             && admission.down->dtype == DType::Float8E4M3
             && (admission.activation == ExpertActivation::Silu
                 || admission.activation == ExpertActivation::DeepSeekSwiGlu))
    {
        // Packed FP8 gate/up Experts (for example the MTP draft block) run the
        // macro chain over the two split row ranges without dequantizing.
        TensorData split_gate;
        TensorData split_up;
        if (split_float8_gate_up(*admission.gate_up, split_gate, split_up))
        {
            entry->float8_operation = Float8Expert_vulkan::create_with_allocator(split_gate,
                                                                                 split_up,
                                                                                 *admission.down,
                                                                                 admission.activation_limit,
                                                                                 vulkan_device_index,
                                                                                 expert_weight_allocator.get(),
                                                                                 admission.activation,
                                                                                 vulkan_runtime,
                                                                                 optimization_flags,
                                                                                 upload_batch);
        }
    }
    else if (!admission.up && admission.gate_up->dtype == DType::BFloat16
             && admission.down->dtype == DType::BFloat16)
    {
        entry->bfloat16_operation = Bfloat16Expert_vulkan::create_with_allocator(*admission.gate_up,
                                                                                 admission.gate_up_bias.get(),
                                                                                 *admission.down,
                                                                                 admission.down_bias.get(),
                                                                                 admission.activation_limit,
                                                                                 vulkan_device_index,
                                                                                 expert_weight_allocator.get(),
                                                                                 admission.activation,
                                                                                 vulkan_runtime,
                                                                                 optimization_flags,
                                                                                 upload_batch,
                                                                                 admission.interleaved_gate_up_rows);
        // The fused BF16 macro chain needs a 32-wide subgroup device and
        // 4-column divisibility. The native Qn_K chain also accepts BF16
        // weights, so keep the Expert on the GPU instead of falling back to
        // the CPU when that fused kernel cannot be created.
        if (!entry->bfloat16_operation)
        {
            entry->qnk_operation = QnkExpert_vulkan::create_impl(*admission.gate_up,
                                                                 admission.gate_up_bias.get(),
                                                                 nullptr,
                                                                 nullptr,
                                                                 *admission.down,
                                                                 admission.down_bias.get(),
                                                                 admission.activation_limit,
                                                                 vulkan_device_index,
                                                                 expert_weight_allocator.get(),
                                                                 admission_staging_allocator.get(),
                                                                 admission.activation,
                                                                 vulkan_runtime,
                                                                 optimization_flags,
                                                                 admission.interleaved_gate_up_rows,
                                                                 upload_batch);
        }
    }
    else
    {
        entry->qnk_operation = QnkExpert_vulkan::create_impl(*admission.gate_up,
                                                             admission.gate_up_bias.get(),
                                                             admission.up.get(),
                                                             admission.up_bias.get(),
                                                             *admission.down,
                                                             admission.down_bias.get(),
                                                             admission.activation_limit,
                                                             vulkan_device_index,
                                                             expert_weight_allocator.get(),
                                                             admission_staging_allocator.get(),
                                                             admission.activation,
                                                             vulkan_runtime,
                                                             optimization_flags,
                                                             admission.interleaved_gate_up_rows,
                                                             upload_batch);
    }
    if (!entry->operation && !entry->bfloat16_operation && !entry->qnk_operation && !entry->float8_operation)
        return {};
    if (entry->qnk_operation && entry->qnk_operation->device_bytes() != admission.size)
        return {};

    entry->weight_allocator = expert_weight_allocator;
    entry->residency_group = admission.residency_group;
    return entry;
}

// Called before publishing the backend. Bank views use the normal lookup
// table but never enter the replacement lists or consume cache capacity.
bool VulkanExpertBackend::bind_banks(const CompiledModel& model)
{
    for (size_t i = 0; i < model.gpu_expert_banks.size(); ++i)
    {
        const auto& bank = model.gpu_expert_banks[i];
        const auto& experts = model.net.layer_plans[i].moe.experts;
        for (uint32_t j = 0; j < experts.size(); ++j)
        {
            const ExpertPlan& expert = experts[j];
            const TensorHandle up = ffn_up_weight(expert);
            ncnn::VkMat views[2];
            bank->views(j, views);
            auto entry = std::make_shared<Entry>();
            auto* allocator = static_cast<ncnn::VkBlobAllocator*>(views[0].allocator);
            entry->weight_allocator = std::shared_ptr<ncnn::VkBlobAllocator>(bank, allocator);
            entry->qnk_operation = QnkExpert_vulkan::create_impl(model.weights.at(ffn_gate_weight(expert)), nullptr,
                                                                 up == invalid_tensor_handle ? nullptr : &model.weights.at(up), nullptr,
                                                                 model.weights.at(expert.down_weight), nullptr, expert.activation_limit,
                                                                 vulkan_device_index, nullptr, nullptr, expert.activation, vulkan_runtime,
                                                                 optimization_flags, true, nullptr, false, views);
            if (!entry->qnk_operation)
                return false;

            const auto& key = expert.cache_key;
            resident.emplace_back(std::string(key.data(), key.size()));
            entry->position = std::prev(resident.end());
            if (!entries.emplace(resident.back().key, entry->position).second)
                return false;
            resident.back().entry = std::move(entry);
        }
    }
    return true;
}

std::shared_ptr<VulkanExpertBackend::Entry> VulkanExpertBackend::find_entry_locked(StringView key) const
{
    const auto it = entries.find(key);
    return it == entries.end() ? nullptr : it->second->entry;
}

void VulkanExpertBackend::touch_locked(Entry& entry)
{
    auto pos = entry.position;
    if (pos->size)
    {
        frequent.splice(frequent.end(), pos->frequent ? frequent : recent, pos);
        if (!pos->frequent)
        {
            recent_size -= pos->size;
            frequent_size += pos->size;
            pos->frequent = true;
        }
    }
    ++hits;
}

bool VulkanExpertBackend::install_entry_locked(const PendingAdmission& admission, const std::shared_ptr<Entry>& entry)
{
    if (!entry)
        return false;

    const auto it = entries.find(admission.key);
    const bool promote = it != entries.end();
    if (promote && it->second->entry)
        return false;

    const uint64_t size = admission.size;
    const uint32_t group = admission.residency_group;
    if (group >= residency_group_sizes.size())
        residency_group_sizes.resize(static_cast<size_t>(group) + 1, 0);

    // Move a hit before replacement can trim its ghost. Empty nodes are
    // skipped during eviction until the upload is published.
    const bool from_frequent = promote && it->second->frequent;
    if (promote)
    {
        auto pos = it->second;
        if (from_frequent)
        {
            const uint64_t delta = arc_delta(size, recent_ghost_size, frequent_ghost_size);
            recent_target_size -= std::min(delta, recent_target_size);
            frequent_ghost_size -= pos->size;
            frequent.splice(frequent.end(), frequent_ghost, pos);
        }
        else
        {
            const uint64_t delta = arc_delta(size, frequent_ghost_size, recent_ghost_size);
            recent_target_size += std::min(delta, cache_size - recent_target_size);
            recent_ghost_size -= pos->size;
            frequent.splice(frequent.end(), recent_ghost, pos);
        }
    }
    else
    {
        recent.emplace_back(admission.key);
        try
        {
            entries.emplace(recent.back().key, std::prev(recent.end()));
        }
        catch (...)
        {
            recent.pop_back();
            throw;
        }
    }

    ArcList& list = promote ? frequent : recent;
    while (resident_size > cache_size - size)
    {
        if (!evict_one_locked(from_frequent, group, size))
        {
            entries.erase(admission.key);
            list.pop_back();
            return false;
        }
    }

    if (residency_coordinator)
        entry->residency_token.bind(*residency_coordinator, admission.key);
    entry->position = std::prev(list.end());
    ArcNode& node = list.back();
    node.entry = entry;
    node.size = size;
    node.frequent = promote;
    if (promote)
        frequent_size += size;
    else
        recent_size += size;
    resident_size += size;
    residency_group_sizes[group] += size;
    bytes_uploaded += size;
    ++stores;
    return true;
}

void VulkanExpertBackend::WorkItem::clear_references() noexcept
{
    selected.clear();
    dispatch.clear();
    bfloat16_experts.clear();
    float8_experts.clear();
    qnk_experts.clear();
    inputs.clear();
    outputs.clear();
    private_aggregation.clear();
    requests.clear();
    uint64_t size = private_aggregation.allocated_bytes()
                    + requests.capacity() * sizeof(ExpertRequest)
                    + targets.capacity() * sizeof(Target)
                    + selected.capacity() * sizeof(Selection)
                    + dispatch.capacity() * sizeof(Selection)
                    + bfloat16_experts.capacity() * sizeof(const Bfloat16Expert_vulkan*)
                    + float8_experts.capacity() * sizeof(const Float8Expert_vulkan*)
                    + qnk_experts.capacity() * sizeof(const QnkExpert_vulkan*)
                    + inputs.capacity() * sizeof(const ActivationBuffer*)
                    + outputs.capacity() * sizeof(ActivationBuffer*)
                    + route_offsets.capacity() * sizeof(uint32_t)
                    + tile_groups.capacity() * sizeof(TileGroup) + tile_slices.capacity() * sizeof(TileSlice)
                    + (device.storage.capacity() + device.views.capacity()) * sizeof(ncnn::VkMat)
                    + device.phases.capacity() * sizeof(QnkExpert_vulkan::PhaseScratch)
                    + device.results.capacity() * sizeof(ResidentFfnRegion_vulkan::Output)
                    + planned.capacity() * sizeof(ExpertStatus)
                    + final.capacity() * sizeof(ExpertStatus);
    for (auto& target : targets)
    {
        target.host.clear();
        target.device.reset();
        target.output = target.aggregate = nullptr;
        target.device_output = nullptr;
        target.completed = nullptr;
        size += target.host.allocated_bytes();
    }

    // Large prefill storage is reclaimed once its submission is released.
    static const uint64_t maximum_retained_host_size = 64 * 1024 * 1024;
    if (size > maximum_retained_host_size)
    {
        private_aggregation = {};
        decltype(requests)().swap(requests);
        decltype(targets)().swap(targets);
        decltype(selected)().swap(selected);
        decltype(dispatch)().swap(dispatch);
        decltype(bfloat16_experts)().swap(bfloat16_experts);
        decltype(float8_experts)().swap(float8_experts);
        decltype(qnk_experts)().swap(qnk_experts);
        decltype(inputs)().swap(inputs);
        decltype(outputs)().swap(outputs);
        decltype(route_offsets)().swap(route_offsets);
        decltype(tile_groups)().swap(tile_groups);
        decltype(tile_slices)().swap(tile_slices);
        device = {};
        decltype(planned)().swap(planned);
        decltype(final)().swap(final);
    }
}

std::unique_ptr<ExpertSubmission> VulkanExpertBackend::submit_batch(Span<const ExpertRequest> requests,
                                                                    std::unique_ptr<ExpertSubmission> submission)
{
    auto* handle = dynamic_cast<Submission*>(submission.get());
    if (!handle || handle->work)
    {
        handle = new Submission;
        submission.reset(handle);
    }
    std::shared_ptr<WorkItem> work;
    bool locked = false;
    try
    {
        mutex.lock();
        locked = true;
        for (auto& slot : execution_scratch)
        {
            if (!slot) slot = std::make_shared<WorkItem>();
            if (slot.use_count() != 1) continue;
            work = slot;
            break;
        }
        mutex.unlock();
        locked = false;
        if (!work) work = std::make_shared<WorkItem>();

        work->requests.assign(requests.begin(), requests.end());
        if (work->targets.size() < requests.size())
            work->targets.resize(requests.size());
        work->private_aggregation.clear();
        work->done = false;
        for (size_t i = 0; i < requests.size(); ++i)
        {
            ExpertRequest& request = work->requests[i];
            auto& target = work->targets[i];
            target.output = request.output;
            target.device_output = request.device_output;
            target.aggregate = request.route_aggregation.output;
            target.completed = request.route_aggregation.completed;
            target.routed = 0;
            request.output = &target.host;
            if (target.device_output)
                request.device_output = &target.device;
            if (target.aggregate)
            {
                if (!work->private_aggregation.rows())
                    work->private_aggregation.reset(target.aggregate->rows(), target.aggregate->columns(), true);
                request.route_aggregation.output = &work->private_aggregation;
                request.route_aggregation.completed = &target.routed;
            }
        }
        work->planned.assign(requests.size(), ExpertStatus::NotResident);
        work->selected.reserve(requests.size());
        mutex.lock();
        locked = true;
        // Select and pin resident experts before publishing the work.
        std::vector<Selection>& candidates = work->selected;
        for (size_t request_index = 0; request_index < requests.size(); ++request_index)
        {
            const ExpertRequest& request = requests[request_index];
            if (!request.output || request.rows() == 0 || request.columns() == 0
                || (!request.has_host_input() && !request.device_input && !request.region))
            {
                work->planned[request_index] = ExpertStatus::Failed;
                continue;
            }
            auto existing = find_entry_locked(request.key);
            if (!existing)
            {
                Optional<VulkanExpertVictimCache::DeviceOperationLease> device_lease;
                const std::shared_ptr<VulkanExpertVictimCache> victim_cache = device_weight_source;
                if (victim_cache)
                {
                    // Vulkan allocation must stay outside the scheduler lock.
                    mutex.unlock();
                    locked = false;
                    device_lease = victim_cache->find_device_operation(request.key);
                    mutex.lock();
                    locked = true;
                    existing = find_entry_locked(request.key);
                }
                if (existing)
                {
                    // Prefer an admission completed during victim lookup.
                    device_lease.reset();
                }
                else if (!device_lease)
                {
                    ++misses;
                    if (device_weight_source)
                        ++device_source_misses;
                    continue;
                }
                else
                {
                    std::shared_ptr<Entry> entry = std::make_shared<Entry>();
                    entry->source_key.assign(request.key.data(), request.key.size());
                    entry->operation = std::move(device_lease->operation);
                    entry->device_source_pin = std::move(device_lease->pin);
                    ++hits;
                    ++device_source_hits;
                    candidates.push_back({request_index, std::move(entry)});
                    work->planned[request_index] = ExpertStatus::Executed;
                    continue;
                }
            }
            touch_locked(*existing);
            candidates.push_back({request_index, std::move(existing)});
            work->planned[request_index] = ExpertStatus::Executed;
        }

        // A fully resident device batch has no admissions to overlap.
        // Keep partial hits queued while the foreground prepares the misses.
        const bool direct = foreground_depth && execution_pending.empty() && !requests.empty()
                            && candidates.size() == requests.size() && requests[0].device_input
                            && std::all_of(candidates.begin(), candidates.end(), [&](const Selection& item) {
                                   const auto& r = requests[item.request_index];
                                   return item.entry->qnk_operation && r.device_output && !r.region
                                          && r.device_input == requests[0].device_input;
                               });
        if (candidates.empty())
        {
            work->final = work->planned;
            work->done = true;
        }
        else if (!direct)
        {
            execution_pending.push_back(work);
            execution_available.signal();
        }
        mutex.unlock();
        locked = false;
        if (direct)
            execute_work_item(work);
        handle->work = std::move(work);
        return submission;
    }
    catch (...)
    {
        if (locked) mutex.unlock();
        if (work) work->clear_references();
        throw;
    }
}

void VulkanExpertBackend::wait_for_background_work()
{
    mutex.lock();
    // Existing block execution explicitly drains queued admissions while
    // holding a foreground scope. Permit only that explicit wait to resume
    // the worker; ordinary demand uploads remain independent of the queue.
    ++admission_drain_waiters;
    work_available.broadcast();
    while (!pending.empty() || !active_keys.empty() || !demand_pending.empty() || demand_active != 0)
        admission_idle.wait(mutex);
    --admission_drain_waiters;
    mutex.unlock();
}

ExpertBackendStatistics VulkanExpertBackend::statistics() const
{
    mutex.lock();
    ExpertBackendStatistics result;
    result.hits = hits;
    result.misses = misses;
    result.admissions = admissions;
    result.stores = stores;
    result.evictions = evictions;
    result.dropped_admissions = dropped_admissions;
    result.executions = executions;
    result.execution_failures = execution_failures;
    result.bytes_uploaded = bytes_uploaded;
    result.resident_size = resident_size;
    result.pending_size = pending_size;
    result.arc_recent_size = recent_size;
    result.arc_frequent_size = frequent_size;
    result.arc_recent_target_size = recent_target_size;
    result.arc_recent_ghost_size = recent_ghost_size;
    result.arc_frequent_ghost_size = frequent_ghost_size;
    result.device_source_hits = device_source_hits;
    result.device_source_misses = device_source_misses;
    result.device_source_executions = device_source_executions;
    result.device_source_execution_failures = device_source_execution_failures;
    result.route_aggregation_batches = route_aggregation_batches;
    result.route_aggregation_routes = route_aggregation_routes;
    result.route_aggregation_bytes_saved = route_aggregation_bytes_saved;
    mutex.unlock();
    return result;
}

uint64_t VulkanExpertBackend::physical_bytes() const
{
    return expert_weight_allocator ? expert_weight_allocator->physical_bytes() : 0;
}

uint64_t VulkanExpertBackend::physical_limit_rejections() const
{
    return expert_weight_allocator ? expert_weight_allocator->physical_limit_rejections() : 0;
}

// Only an empty slab can back a KV allocation. Look at the oldest cold
// buffers and require every allocation in the chosen slab to be unpinned.
bool VulkanExpertBackend::evict_block_locked(ArcList& list)
{
    VkBuffer slabs[8];
    size_t counts[8] = {};
    size_t n = 0;
    const auto eligible = [&](const ArcNode& node) {
        if (node.entry.use_count() != 1 || !node.entry->qnk_operation
            || node.entry->weight_allocator != expert_weight_allocator)
            return false;
        const auto& op = *node.entry->qnk_operation->d;
        return !op.gate_up->d->storage.empty() && !op.down->d->storage.empty();
    };
    for (const auto& node : list)
    {
        if (!eligible(node)) continue;
        const auto& op = *node.entry->qnk_operation->d;
        for (const auto* matrix : {op.gate_up.get(), op.down.get()})
        {
            const VkBuffer buffer = matrix->d->storage.buffer();
            size_t i = 0;
            while (i < n && slabs[i] != buffer) ++i;
            if (i == n)
            {
                if (n == 8) continue;
                slabs[n++] = buffer;
            }
            ++counts[i];
        }
    }

    size_t best = n;
    for (size_t i = 0; i < n; ++i)
    {
        if ((best == n || counts[i] < counts[best]) && expert_weight_allocator->block_count(slabs[i]) == counts[i])
            best = i;
    }
    if (best == n) return false;

    bool evicted = false;
    for (auto it = list.begin(); it != list.end();)
    {
        auto& node = *it++;
        if (!eligible(node)) continue;
        const auto& op = *node.entry->qnk_operation->d;
        if (op.gate_up->d->storage.buffer() != slabs[best] && op.down->d->storage.buffer() != slabs[best])
            continue;
        if (!evict_locked(node.entry.get())) break;
        evicted = true;
    }
    return evicted;
}

uint64_t VulkanExpertBackend::reclaim_vram(uint64_t target)
{
    {
        std::vector<std::shared_ptr<Entry>> released;
        mutex.lock();
        released.swap(retired_entries);
        mutex.unlock();
    }
    const auto evict = [](void* user) -> bool {
        auto* self = static_cast<VulkanExpertBackend*>(user);
        std::vector<std::shared_ptr<Entry>> evicted;
        self->mutex.lock();
        if (!self->stopping && self->resident_size)
        {
            auto& cold = self->recent_size > self->recent_target_size ? self->recent : self->frequent;
            if (!self->evict_block_locked(cold))
            {
                for (size_t i = 0; i < 8; ++i)
                    if (!self->evict_one_locked(false, std::numeric_limits<uint32_t>::max(), 0))
                        break;
            }
            evicted.swap(self->retired_entries);
        }
        self->mutex.unlock();
        return !evicted.empty();
    };
    return reclaim_pool(expert_weight_allocator.get(), target, evict, this);
}

VulkanExpertBackend::Submission::~Submission()
{
    if (!work) return;
    wait_completion();
    work->clear_references();
}

bool VulkanExpertBackend::Submission::recycle() noexcept
{
    if (!work || !waited || (!committed && !aborted)) return false;
    work->clear_references();
    work.reset();
    waited = committed = aborted = false;
    return true;
}

Span<const ExpertStatus> VulkanExpertBackend::Submission::reservations() const noexcept
{
    return work->planned;
}

void VulkanExpertBackend::Submission::wait_completion()
{
    if (waited) return;
    work->mutex.lock();
    while (!work->done)
        work->completed.wait(work->mutex);
    waited = true;
    work->mutex.unlock();
}

std::vector<ExpertStatus> VulkanExpertBackend::Submission::wait()
{
    std::vector<ExpertStatus> results;
    wait(results);
    return results;
}

void VulkanExpertBackend::Submission::wait(std::vector<ExpertStatus>& results)
{
    wait_completion();
    results.assign(work->final.begin(), work->final.end());
}

bool VulkanExpertBackend::Submission::commit()
{
    wait_completion();
    if (committed || aborted)
        return committed;

    // Validate every destination before publishing any part of the batch.
    ActivationBuffer* aggregate = nullptr;
    size_t requested = 0;
    size_t executed = 0;
    size_t routed = 0;
    bool require_all = false;
    for (size_t i = 0; i < work->final.size(); ++i)
    {
        const auto& target = work->targets[i];
        const bool done = work->final[i] == ExpertStatus::Executed;
        if (done && !target.output)
        {
            aborted = true;
            return false;
        }
        if (done && !target.device.empty()
            && (!target.device_output || target.device.rows() != work->requests[i].rows()))
        {
            aborted = true;
            return false;
        }
        if (target.aggregate)
        {
            ++requested;
            executed += done;
            require_all |= work->requests[i].route_aggregation.require_all_requests;
        }
        if (!target.routed) continue;
        if (!done || !target.aggregate || (aggregate && aggregate != target.aggregate))
        {
            aborted = true;
            return false;
        }
        aggregate = target.aggregate;
        ++routed;
    }
    if (routed && routed != (require_all ? requested : executed))
    {
        aborted = true;
        return false;
    }

    for (size_t index = 0; index < work->final.size(); ++index)
    {
        if (work->final[index] != ExpertStatus::Executed)
            continue;
        auto& target = work->targets[index];
        target.output->swap(target.host);
        if (target.device_output)
            *target.device_output = std::move(target.device);
        if (target.routed != 0)
        {
            if (aggregate)
            {
                aggregate->swap(work->private_aggregation);
                aggregate = nullptr;
            }
            if (target.completed)
                *target.completed = 1;
        }
    }
    committed = true;
    return true;
}

void VulkanExpertBackend::Submission::abort() noexcept
{
    if (committed || aborted)
        return;
    aborted = true;
}

bool VulkanExpertBackend::route_aggregation_enabled(Span<const ExpertRequest> requests,
                                                    Span<const Selection> selected,
                                                    uint32_t output_columns,
                                                    ActivationBuffer*& output,
                                                    uint32_t& token_count,
                                                    uint64_t optimization_flags)
{
    output = nullptr;
    token_count = 0;
    size_t route_count = 0;
    if (selected.empty() || !has_flag(optimization_flags, OptimizationVulkanRouteAggregation))
        return false;

    bool require_all_requests = false;
    for (const ExpertRequest& request : requests)
    {
        require_all_requests = require_all_requests
                               || request.route_aggregation.require_all_requests;
    }
    for (const Selection& selection : selected)
    {
        if (selection.request_index >= requests.size())
            return false;
        const ExpertRequest& request = requests[selection.request_index];
        if (request.device_output)
            return false;
        const ExpertRequest::RouteAggregation& aggregation = request.route_aggregation;
        if (request.rows() == 0 || !aggregation.output || !aggregation.completed || aggregation.token_count == 0
            || aggregation.routes.size() != request.rows()
            || aggregation.output->rows() != aggregation.token_count
            || aggregation.output->columns() != output_columns)
        {
            return false;
        }
        if (output && (output != aggregation.output || token_count != aggregation.token_count))
            return false;
        output = aggregation.output;
        token_count = aggregation.token_count;
        if (route_count > std::numeric_limits<uint32_t>::max() - aggregation.routes.size())
            return false;
        route_count += aggregation.routes.size();
        for (const ExpertRoute& route : aggregation.routes)
        {
            if (route.token_index >= token_count)
                return false;
        }
    }

    if (require_all_requests && selected.size() != requests.size())
        return false;

    // Keep single-token decode in canonical route order. Device-side
    // reduction remains useful for multi-token waves, where it amortizes the
    // metadata upload and output transfer without changing the next-token
    // decision at every layer.
    return token_count != 1 && route_count > token_count;
}

uint64_t VulkanExpertBackend::arc_delta(uint64_t required, uint64_t numerator, uint64_t denominator) const
{
    if (denominator == 0 || numerator <= denominator)
        return required;
    const uint64_t ratio = numerator / denominator;
    if (required != 0 && ratio > cache_size / required)
        return cache_size;
    return std::min(cache_size, std::max(required, required * ratio));
}

VulkanExpertBackend::Entry* VulkanExpertBackend::find_victim_locked(const ArcList& list, uint32_t residency_group)
{
    // Keep duplicate recovery cheap only among the oldest eligible entries.
    // Scanning the full ARC list would sacrifice newer GPU weights whenever
    // their host copies remain warm, increasing demand uploads under churn.
    static const size_t joint_eviction_candidate_limit = 4;
    const bool use_joint_eviction = residency_coordinator != nullptr;
    size_t candidate_count = 0;
    Entry* oldest = nullptr;
    for (const ArcNode& node : list)
    {
        if (node.entry.use_count() != 1
            || (residency_group != std::numeric_limits<uint32_t>::max() && node.entry->residency_group != residency_group))
            continue;
        if (!oldest)
            oldest = node.entry.get();
        if (!use_joint_eviction || residency_coordinator->host_resident(node.key))
            return node.entry.get();
        if (++candidate_count == joint_eviction_candidate_limit)
            break;
    }
    return oldest;
}

bool VulkanExpertBackend::evict_one_locked(bool incoming_from_frequent, uint32_t incoming_group, uint64_t required, bool reuse)
{
    const bool prefer_recent = recent_size > recent_target_size || (incoming_from_frequent && recent_size == recent_target_size);
    uint32_t preferred_group = std::numeric_limits<uint32_t>::max();
    if (!residency_group_sizes.empty())
    {
        const uint64_t fair_share = cache_size / residency_group_sizes.size();
        // An allocation retry needs a matching free range. Experts in the same
        // layer normally share both allocation sizes and quantization formats.
        if (incoming_group < residency_group_sizes.size() && (reuse || residency_group_sizes[incoming_group] + required > fair_share))
        {
            preferred_group = incoming_group;
        }
        else
        {
            uint64_t maximum_excess = 0;
            for (uint32_t group = 0; group < residency_group_sizes.size(); ++group)
            {
                const uint64_t size = residency_group_sizes[group];
                const uint64_t excess = size > fair_share ? size - fair_share : 0;
                if (excess > maximum_excess)
                {
                    maximum_excess = excess;
                    preferred_group = group;
                }
            }
        }
    }

    Entry* victim = prefer_recent ? find_victim_locked(recent, preferred_group)
                                  : find_victim_locked(frequent, preferred_group);
    // Keep ARC's reuse preference ahead of the layer fair-share tie-break.
    // A cold admission must not evict a hot entry while a recent entry in
    // another layer remains available.
    if (!victim && preferred_group != std::numeric_limits<uint32_t>::max())
    {
        victim = prefer_recent ? find_victim_locked(recent, std::numeric_limits<uint32_t>::max())
                               : find_victim_locked(frequent, std::numeric_limits<uint32_t>::max());
    }
    if (!victim)
    {
        victim = prefer_recent ? find_victim_locked(frequent, preferred_group)
                               : find_victim_locked(recent, preferred_group);
    }
    if (!victim && preferred_group != std::numeric_limits<uint32_t>::max())
    {
        victim = prefer_recent ? find_victim_locked(frequent, std::numeric_limits<uint32_t>::max())
                               : find_victim_locked(recent, std::numeric_limits<uint32_t>::max());
    }
    return victim && evict_locked(victim);
}

bool VulkanExpertBackend::evict_locked(Entry* victim)
{
    // Only metadata enters history. Release device storage outside the lock.
    auto pos = victim->position;
    try
    {
        retired_entries.push_back(std::move(pos->entry));
    }
    catch (const std::bad_alloc&)
    {
        return false;
    }
    victim->residency_token.reset();
    if (pos->frequent)
    {
        frequent_ghost.splice(frequent_ghost.end(), frequent, pos);
        frequent_size -= pos->size;
        frequent_ghost_size += pos->size;
    }
    else
    {
        recent_ghost.splice(recent_ghost.end(), recent, pos);
        recent_size -= pos->size;
        recent_ghost_size += pos->size;
    }
    resident_size -= pos->size;
    residency_group_sizes[victim->residency_group] -= pos->size;

    while (recent_ghost_size + frequent_ghost_size > cache_size)
    {
        const bool trim_recent = recent_ghost_size >= frequent_ghost_size;
        ArcList& ghosts = trim_recent ? recent_ghost : frequent_ghost;
        uint64_t& bytes = trim_recent ? recent_ghost_size : frequent_ghost_size;
        bytes -= ghosts.front().size;
        entries.erase(ghosts.front().key);
        ghosts.pop_front();
    }
    ++evictions;
    return true;
}

void VulkanExpertBackend::execute_work_item(const std::shared_ptr<WorkItem>& work)
{
    bool executed = work->selected.empty();
    if (!work->selected.empty())
    {
        const auto operation_kind = [](const std::shared_ptr<Entry>& entry) {
            return !entry ? 0 : entry->operation        ? 1
                            : entry->bfloat16_operation ? 2
                            : entry->qnk_operation      ? 3
                            : entry->float8_operation   ? 4
                                                        : 0;
        };
        const int kind = operation_kind(work->selected.front().entry);
        const bool homogeneous = std::all_of(work->selected.begin(), work->selected.end(), [&](const Selection& selection) {
            return operation_kind(selection.entry) == kind;
        });
        const auto forward = [&](int selected_kind, Span<const Selection> selected) {
            if (selected_kind == 1)
                return forward_batch(*work, selected);
            if (selected_kind == 0)
                return false;
            const bool device = std::any_of(selected.begin(), selected.end(), [&](const Selection& selection) {
                const auto& request = work->requests[selection.request_index];
                return request.device_output || request.region;
            });
            return device ? forward_device_batch(*work, selected) : forward_host_batch(*work, selected);
        };
        if (homogeneous)
        {
            executed = forward(kind, work->selected);
        }
        else
        {
            // Each family publishes its own host output. A shared aggregate
            // cannot be overwritten by independent family submissions.
            for (ExpertRequest& request : work->requests)
            {
                request.route_aggregation.output = nullptr;
                request.route_aggregation.completed = nullptr;
            }
            executed = std::all_of(work->selected.begin(), work->selected.end(), [&](const Selection& selection) {
                return operation_kind(selection.entry) != 0;
            });
            for (int selected_kind = 1; executed && selected_kind <= 4; ++selected_kind)
            {
                std::vector<Selection>& dispatch = work->dispatch;
                dispatch.clear();
                for (const Selection& selection : work->selected)
                {
                    if (operation_kind(selection.entry) == selected_kind)
                        dispatch.push_back(selection);
                }
                if (!dispatch.empty() && !forward(selected_kind, dispatch))
                {
                    executed = false;
                    break;
                }
            }
            work->dispatch.clear();
        }
    }

    uint64_t aggregated_route_count = 0;
    uint64_t device_source_count = 0;
    uint32_t route_aggregation_token_count = 0;
    uint32_t route_aggregation_columns = 0;
    bool route_aggregated = false;
    if (executed)
    {
        for (const Selection& selection : work->selected)
        {
            if (selection.entry->device_source_pin)
                ++device_source_count;
            if (selection.request_index >= work->requests.size())
                continue;
            const ExpertRequest& request = work->requests[selection.request_index];
            if (!request.route_aggregation.completed || *request.route_aggregation.completed == 0)
                continue;
            if (!route_aggregated)
            {
                route_aggregation_token_count = request.route_aggregation.token_count;
                route_aggregation_columns = request.route_aggregation.output
                                                ? request.route_aggregation.output->columns()
                                                : 0;
            }
            aggregated_route_count += request.route_aggregation.routes.size();
            route_aggregated = true;
        }
    }

    uint64_t saved_transfer_size = 0;
    if (route_aggregated && aggregated_route_count > route_aggregation_token_count && route_aggregation_columns != 0)
    {
        const uint64_t saved_rows = aggregated_route_count - route_aggregation_token_count;
        if (saved_rows <= std::numeric_limits<uint64_t>::max() / route_aggregation_columns / sizeof(float))
            saved_transfer_size = saved_rows * route_aggregation_columns * sizeof(float);
    }

    work->final.assign(work->planned.begin(), work->planned.end());
    auto& final = work->final;
    {
        mutex.lock();
        if (!executed)
        {
            execution_failures += work->selected.size();
            for (const Selection& selection : work->selected)
            {
                if (selection.entry->device_source_pin)
                    ++device_source_execution_failures;
                final[selection.request_index] = ExpertStatus::Failed;
            }
        }
        else
        {
            executions += work->selected.size();
            device_source_executions += device_source_count;
            if (route_aggregated)
            {
                ++route_aggregation_batches;
                route_aggregation_routes += aggregated_route_count;
                route_aggregation_bytes_saved += saved_transfer_size;
            }
        }
        mutex.unlock();
    }

    if (executed && device_weight_source)
    {
        static const size_t touch_batch_size = 256;
        std::array<StringView, touch_batch_size> keys;
        size_t key_count = 0;
        for (const Selection& selection : work->selected)
        {
            if (!selection.entry->device_source_pin)
                continue;
            keys[key_count++] = selection.entry->source_key;
            if (key_count == keys.size())
            {
                device_weight_source->touch_device_operations(Span<const StringView>(keys.data(), key_count));
                key_count = 0;
            }
        }
        if (key_count != 0)
            device_weight_source->touch_device_operations(Span<const StringView>(keys.data(), key_count));
    }

    {
        work->mutex.lock();
        work->selected.clear();
        work->dispatch.clear();
        work->bfloat16_experts.clear();
        work->float8_experts.clear();
        work->qnk_experts.clear();
        work->inputs.clear();
        work->outputs.clear();
        work->done = true;
        work->mutex.unlock();
    }
    work->completed.broadcast();
}

void VulkanExpertBackend::execution_loop()
{
    while (true)
    {
        std::shared_ptr<WorkItem> work;
        {
            mutex.lock();
            while (!stopping && execution_pending.empty())
                execution_available.wait(mutex);
            if (execution_pending.empty())
            {
                if (stopping)
                {
                    mutex.unlock();
                    return;
                }
                mutex.unlock();
                continue;
            }
            work = std::move(execution_pending.front());
            execution_pending.pop_front();
            mutex.unlock();
        }
        execute_work_item(work);
    }
}

void VulkanExpertBackend::worker_loop()
{
    static const size_t maximum_upload_batch = maximum_background_admission_batch;
    static const uint64_t maximum_upload_bytes = maximum_background_admission_bytes;
    PendingAdmission batch[maximum_upload_batch];
    std::shared_ptr<Entry> loaded[maximum_upload_batch];
    while (true)
    {
        {
            admission_mutex.lock();
            {
                mutex.lock();
                retired.swap(retired_entries);
                mutex.unlock();
            }
            recycle_entries();
            admission_mutex.unlock();
        }
        {
            mutex.lock();
            while (!stopping && !((foreground_depth == 0 || admission_drain_waiters != 0) && !pending.empty()))
                work_available.wait(mutex);
            if (stopping)
            {
                mutex.unlock();
                return;
            }
            mutex.unlock();
        }

        // Acquire admission_mutex before mutex. A foreground demand can remove
        // a queued pair while the worker waits, so recheck the queue.
        admission_mutex.lock();
        size_t count = 0;
        bool exit_worker = false;
        bool retry_wait = false;
        {
            mutex.lock();
            if (stopping)
            {
                exit_worker = true;
            }
            else if ((foreground_depth != 0 && admission_drain_waiters == 0) || pending.empty())
            {
                retry_wait = true;
            }
            else
            {
                uint64_t bytes = 0;
                while (count < maximum_upload_batch && !pending.empty())
                {
                    const auto& next = pending.front();
                    if (count && (bytes >= maximum_upload_bytes || next.size > maximum_upload_bytes - bytes))
                        break;
                    bytes += next.size;
                    pending_keys.erase(next.key);
                    batch[count] = std::move(pending.front());
                    pending.pop_front();
                    active_keys.push_back(batch[count].key);
                    ++count;
                }
            }
            mutex.unlock();
        }
        if (exit_worker)
        {
            admission_mutex.unlock();
            return;
        }
        if (retry_wait)
        {
            admission_mutex.unlock();
            continue;
        }

        bool upload_succeeded = true;
        try
        {
            for (size_t index = 0; index < count; ++index)
                loaded[index] = create_entry(batch[index]);
            upload_succeeded = upload->submit();
        }
        catch (...)
        {
            upload_succeeded = false;
        }
        upload->reset();
        if (!upload_succeeded)
            std::fill_n(loaded, count, std::shared_ptr<Entry>());

        mutex.lock();
        for (size_t index = 0; index < count; ++index)
        {
            pending_size -= batch[index].size;
            try
            {
                if (!stopping && !install_entry_locked(batch[index], loaded[index]))
                    ++dropped_admissions;
            }
            catch (...)
            {
                ++dropped_admissions;
            }
            loaded[index].reset();
        }
        active_keys.clear();
        admission_idle.broadcast();
        mutex.unlock();
        for (size_t index = 0; index < count; ++index)
            batch[index] = {};
        admission_mutex.unlock();
    }
}

bool VulkanExpertBackend::forward_host_batch(WorkItem& work, Span<const Selection> selected)
{
    const auto& requests = work.requests;
    const auto& first = *selected.front().entry;
    work.inputs.resize(selected.size());
    work.outputs.resize(selected.size());
    for (size_t i = 0; i < selected.size(); ++i)
    {
        const auto& request = requests[selected[i].request_index];
        if (!request.has_host_input() || !request.output)
            return false;
        work.inputs[i] = request.input;
        work.outputs[i] = request.output;
    }

    uint32_t columns;
    if (first.bfloat16_operation)
    {
        auto& experts = work.bfloat16_experts;
        experts.resize(selected.size());
        for (size_t i = 0; i < selected.size(); ++i)
            experts[i] = selected[i].entry->bfloat16_operation.get();
        columns = first.bfloat16_operation->output_columns();
        if (!Bfloat16Expert_vulkan::forward_batch(experts, work.inputs, work.outputs))
            return false;
    }
    else if (first.float8_operation)
    {
        auto& experts = work.float8_experts;
        experts.resize(selected.size());
        for (size_t i = 0; i < selected.size(); ++i)
            experts[i] = selected[i].entry->float8_operation.get();
        columns = first.float8_operation->output_columns();
        if (!Float8Expert_vulkan::forward_batch(experts, work.inputs, work.outputs))
            return false;
    }
    else
    {
        columns = first.qnk_operation->output_columns();
        if (selected.size() == 1)
        {
            if (!first.qnk_operation->forward(*work.inputs.front(), *work.outputs.front()))
                return false;
        }
        else
        {
            auto& experts = work.qnk_experts;
            experts.resize(selected.size());
            for (size_t i = 0; i < selected.size(); ++i)
                experts[i] = selected[i].entry->qnk_operation.get();
            if (!QnkExpert_vulkan::forward_batch(experts, work.inputs, work.outputs))
                return false;
        }
    }

    ActivationBuffer* output = nullptr;
    uint32_t tokens = 0;
    if (route_aggregation_enabled(requests, selected, columns, output, tokens, optimization_flags))
        return aggregate_host_routes(requests, selected, columns, output, tokens);
    return true;
}

// --- Public backend helpers --------------------------------------------------

uint64_t quant_expert_bytes(const TensorData& gate_up, const TensorData* up,
                            const TensorData& down, uint32_t device_index,
                            const VulkanRuntimePtr& vulkan_runtime, uint64_t optimization_flags)
{
    return quant_expert_bytes(gate_up, up, down, device_index, vulkan_runtime,
                              optimization_flags, nullptr, nullptr, nullptr, ExpertActivation::Silu, 0.0f);
}

uint64_t quant_expert_bytes(const TensorData& gate_up, const TensorData* up,
                            const TensorData& down, uint32_t device_index,
                            const VulkanRuntimePtr& vulkan_runtime, uint64_t optimization_flags,
                            const TensorData* gate_up_bias, const TensorData* up_bias,
                            const TensorData* down_bias, ExpertActivation activation,
                            float activation_limit)
{
    auto context = VulkanContext::acquire(device_index, vulkan_runtime, optimization_flags);
    if (!context)
        return 0;
    return exec_expert_bytes(gate_up, up, down, *context, optimization_flags,
                             gate_up_bias, up_bias, down_bias, activation, activation_limit);
}

std::shared_ptr<ExpertBackend> create_vulkan_expert_backend(uint64_t cache_size, uint32_t device_index,
                                                            std::shared_ptr<ExpertVictimCache> device_weight_source,
                                                            const VulkanRuntimePtr& vulkan_runtime,
                                                            uint64_t optimization_flags,
                                                            uint64_t physical_limit_bytes)
{
    auto source = std::dynamic_pointer_cast<VulkanExpertVictimCache>(std::move(device_weight_source));
    const int gpu_count = ncnn::get_gpu_count();
    if ((cache_size == 0 && !source) || gpu_count <= 0)
        return {};
    if (device_index == automatic_vulkan_device_index)
        device_index = static_cast<uint32_t>(ncnn::get_default_gpu_index());
    if (device_index >= static_cast<uint32_t>(gpu_count))
        return {};
    return std::make_shared<VulkanExpertBackend>(cache_size,
                                                 device_index,
                                                 std::move(source),
                                                 vulkan_runtime,
                                                 optimization_flags,
                                                 physical_limit_bytes);
}

} // namespace moe
} // namespace ncnn
