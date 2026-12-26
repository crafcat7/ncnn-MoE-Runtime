#include "backends/vulkan/expert/bank.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/core/transfer.h"
#include "backends/vulkan/linear/internal.h"
#include "backends/vulkan/linear/qnk_layout.h"
#include "kernels/int4.h"
#include "kernels/ops.h"
#include "kernels/qnk.h"
#include "kernels/vulkan/expertbank.comp.hex.h"
#include "kernels/vulkan/expertbank_combine.comp.hex.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#define NCNN_MOE_QNK_CM_BIT 26

namespace ncnn {
namespace moe {

class ExpertBank_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    ExpertBankPlan_vulkan plan;
    std::unique_ptr<VkWeightAllocator> allocator;
    ncnn::VkMat weights;
    std::shared_ptr<ncnn::Pipeline> gate_up;
    std::shared_ptr<ncnn::Pipeline> down;
    std::shared_ptr<ncnn::Pipeline> combine;
    std::shared_ptr<ncnn::Pipeline> down_sum;
    std::shared_ptr<ncnn::Pipeline> group;
    std::shared_ptr<ncnn::Pipeline> swiglu;
    std::shared_ptr<ncnn::Pipeline> cm[2];
    uint32_t cm_rows = 32;
    bool fused = false;
    // Short experts use the 8/4-row projections for both passes.
    std::shared_ptr<ncnn::Pipeline> prefill_gate[2];
    std::shared_ptr<ncnn::Pipeline> prefill_down[2];
};

ExpertBank_vulkan::ExpertBank_vulkan()
    : d(new Implementation)
{
}

ExpertBank_vulkan::~ExpertBank_vulkan()
{
    if (d->context)
    {
        // Pipeline deleters take the command mutex themselves.
        Mutex& cmd_mutex = d->context->command_mutex();
        cmd_mutex.lock();
        d->weights.release();
        d->allocator.reset();
        cmd_mutex.unlock();
    }
}

const std::shared_ptr<VulkanContext>& ExpertBank_vulkan::context() const noexcept
{
    return d->context;
}

const ExpertBankPlan_vulkan& ExpertBank_vulkan::description() const noexcept
{
    return d->plan;
}

uint64_t ExpertBank_vulkan::physical_size() const noexcept
{
    return d->allocator ? d->allocator->physical_bytes() : 0;
}

void ExpertBank_vulkan::views(uint32_t id, ncnn::VkMat* weights) const
{
    const auto& plan = description();
    for (int i = 0; i < 2; ++i)
    {
        const size_t stride = i ? plan.down_stride : plan.gate_stride;
        ncnn::VkMat& view = weights[i];
        view = d->weights;
        view.offset += (i ? plan.down_weights : 0) + id * stride;
        view.w = static_cast<int>(stride);
        view.cstep = stride;
#if NCNN_BATCH
        view.nstep = stride;
#endif
    }
}

static uint64_t bank_aligned(uint64_t bytes, uint64_t alignment) noexcept
{
    if (alignment == 0 || bytes > std::numeric_limits<uint64_t>::max() - alignment + 1)
        return 0;
    return ((bytes + alignment - 1) / alignment) * alignment;
}

// Shader specialization key. 0/1/2/3/4 are the dense scalar formats plus FP8
// and INT4; Qn_K uses 10 + its native decode type.
static uint32_t bank_weight_format(DType dtype) noexcept
{
    if (dtype == DType::Float32)
        return 0;
    if (dtype == DType::BFloat16)
        return 1;
    if (dtype == DType::MxFp4)
        return 2;
    if (dtype == DType::Float8E4M3)
        return 3;
    if (dtype == DType::Int4)
        return 4;
    return 10 + qnk_shader_type(dtype);
}

static bool bank_matrix_dtype(DType dtype) noexcept
{
    return dtype == DType::Float32 || dtype == DType::BFloat16 || dtype == DType::MxFp4
           || dtype == DType::Float8E4M3 || dtype == DType::Int4 || is_qnk_dtype(dtype);
}

// Payload and per-row metadata bytes of one stored row. Scale/zero bytes are
// counted per row; FP8 scale rows are packed separately by output-row group.
static bool bank_row_bytes(DType dtype, uint32_t columns, uint64_t& payload_bytes,
                           uint64_t& scale_bytes) noexcept
{
    payload_bytes = 0;
    scale_bytes = 0;
    switch (dtype)
    {
    case DType::Float32:
        payload_bytes = static_cast<uint64_t>(columns) * 4;
        return true;
    case DType::BFloat16:
        payload_bytes = static_cast<uint64_t>(columns) * 2;
        return true;
    case DType::MxFp4:
        if (columns % 32 != 0)
            return false;
        payload_bytes = columns / 2;
        // E8M0 block scales stay a byte stream, as in the streaming kernels.
        scale_bytes = columns / 32;
        return true;
    case DType::Float8E4M3:
        if (columns % 128 != 0)
            return false;
        payload_bytes = columns;
        return true;
    case DType::Int4:
        payload_bytes = (static_cast<uint64_t>(columns) + 1) / 2;
        return true;
    default:
        if (!is_qnk_dtype(dtype) || !qnk_shape_supported(dtype, 1, columns))
            return false;
        payload_bytes = qnk_storage_bytes(dtype, 1, columns);
        return payload_bytes != 0;
    }
}

static uint64_t bank_groups(uint64_t columns, uint32_t group_size) noexcept
{
    return group_size == 0 ? 0 : (columns + group_size - 1) / group_size;
}

static uint64_t bank_float8_block_count(uint64_t rows, uint32_t scale_row_size) noexcept
{
    return scale_row_size == 0 ? 0 : (rows + scale_row_size - 1) / scale_row_size;
}

static bool bank_bias_metadata(const TensorData* bias, uint32_t columns)
{
    return !bias || (bias->shape.size() == 1 && bias->shape[0] == columns && (bias->dtype == DType::Float32 || bias->dtype == DType::BFloat16));
}

static bool bank_matrix_metadata(const TensorData& matrix, DType dtype)
{
    if (matrix.dtype != dtype || matrix.shape.size() != 2 || matrix.shape[0] == 0 || matrix.shape[1] == 0
        || !matrix.input_column_indices.empty())
        return false;
    if (dtype == DType::Float8E4M3)
        return matrix.float8_scale_row_size != 0 && matrix.shape[1] % 128 == 0;
    if (dtype == DType::Int4)
        return matrix.quantization_group_size != 0 && matrix.quantization_group_indices.empty();
    return !is_qnk_dtype(dtype) || qnk_shape_supported(dtype, matrix.shape[0], matrix.shape[1]);
}

// Resolve the bank row of one Expert projection to its source matrix row.
static bool bank_row_source(const ExpertBankPlan_vulkan& plan, const ExpertBankWeights_vulkan& weights,
                            uint32_t bank_row, const TensorData*& matrix, uint32_t& source_row) noexcept
{
    if (plan.layout == ExpertLayout::UpDown)
    {
        if (bank_row >= plan.intermediate_columns || !weights.gate_up)
            return false;
        matrix = weights.gate_up;
        source_row = bank_row;
        return true;
    }
    const uint32_t column = bank_row / 2u;
    const bool up = (bank_row & 1u) != 0;
    if (column >= plan.intermediate_columns)
        return false;
    if (plan.layout == ExpertLayout::GateUpDown)
    {
        matrix = up ? weights.up : weights.gate_up;
        source_row = column;
        return matrix != nullptr;
    }
    matrix = weights.gate_up;
    if (!matrix)
        return false;
    // Qn_K experts carry an explicit row-interleave flag (the streaming
    // operator prefers it over the layout); honour it so bank hits decode the
    // same rows.
    const bool interleaved = plan.layout == ExpertLayout::InterleavedGateUpDown
                             || (is_qnk_dtype(plan.dtype) && weights.gate_up->qnk_interleave_rows);
    source_row = interleaved ? 2u * column + (up ? 1u : 0u)
                             : (up ? plan.intermediate_columns + column : column);
    return true;
}

static bool bank_metadata(const ExpertBankWeights_vulkan& weights, ExpertBankPlan_vulkan& plan)
{
    if (!weights.gate_up || !weights.down || weights.gate_up->shape.size() != 2 || weights.down->shape.size() != 2
        || !bank_matrix_dtype(weights.gate_up->dtype) || !bank_matrix_dtype(weights.down->dtype)
        || !weights.gate_up->input_column_indices.empty() || !weights.down->input_column_indices.empty()
        || !std::isfinite(weights.activation_limit)
        || (weights.activation != ExpertActivation::Silu && weights.activation != ExpertActivation::GptOssSwiGlu
            && weights.activation != ExpertActivation::GeluTanh
            && !(weights.activation == ExpertActivation::DeepSeekSwiGlu && weights.activation_limit <= 0.0f)
            && !(weights.activation == ExpertActivation::Relu2 && weights.layout == ExpertLayout::UpDown)))
        return false;

    const DType dtype = weights.gate_up->dtype;
    const DType down_dtype = weights.down->dtype;
    // FP8 and INT4 share scale metadata across both projections.
    if (down_dtype != dtype && (dtype == DType::Float8E4M3 || dtype == DType::Int4 || down_dtype == DType::Float8E4M3 || down_dtype == DType::Int4))
        return false;
    // Blockwise FP8 scales only exist for row-packed projections; row
    // interleaving would mix the two projections' scale groups. Every other
    // bank format stores row-self-contained payloads, so the interleaved fused
    // layout can be packed by bank_row_source() like the packed layout.
    if (dtype == DType::Float8E4M3 && weights.layout == ExpertLayout::InterleavedGateUpDown)
        return false;

    const bool up_down = weights.layout == ExpertLayout::UpDown;
    const bool separate = weights.layout == ExpertLayout::GateUpDown;
    // Bank rows are always emitted gate/up interleaved, which is exactly the
    // interleaved fused layout's row order. Accept it so full-resident banks no
    // longer reject GPT-OSS/DeepSeek style interleaved experts (Qn_K, INT4,
    // MXFP4, BF16 and F32 all keep one self-contained block payload per row).
    if (!up_down && !separate && weights.layout != ExpertLayout::PackedGateUpDown
        && weights.layout != ExpertLayout::InterleavedGateUpDown)
        return false;

    // A fused matrix's row order is explicit in the layout: interleaved keeps
    // gate/up pairs adjacent, packed keeps the gate half before the up half.
    if (!up_down && !separate)
    {
        const bool interleaved_layout = weights.layout == ExpertLayout::InterleavedGateUpDown;
        if ((weights.gate_up->mxfp4_file_storage
             && weights.gate_up->mxfp4_file_storage->interleave_rows != interleaved_layout)
            || (is_qnk_dtype(dtype) && weights.gate_up->qnk_interleave_rows != interleaved_layout))
            return false;
    }
    else if (weights.gate_up->mxfp4_file_storage && weights.gate_up->mxfp4_file_storage->interleave_rows)
    {
        return false;
    }
    if ((weights.up && weights.up->mxfp4_file_storage && weights.up->mxfp4_file_storage->interleave_rows)
        || (weights.down && weights.down->mxfp4_file_storage && weights.down->mxfp4_file_storage->interleave_rows))
        return false;

    if ((separate && (!weights.up || weights.up->dtype != dtype || weights.up->shape != weights.gate_up->shape))
        || (up_down && (weights.up || weights.up_bias || weights.activation != ExpertActivation::Relu2))
        || (!separate && !up_down && (weights.up || weights.up_bias || weights.gate_up->shape[0] % 2 != 0)))
        return false;

    plan.dtype = dtype;
    plan.down_dtype = down_dtype;
    plan.layout = weights.layout;
    plan.activation = weights.activation;
    plan.activation_limit = weights.activation_limit;
    plan.input_columns = weights.gate_up->shape[1];
    plan.intermediate_columns = (separate || up_down) ? weights.gate_up->shape[0] : weights.gate_up->shape[0] / 2u;
    plan.output_columns = weights.down->shape[0];
    if (plan.input_columns == 0 || plan.intermediate_columns == 0 || plan.output_columns == 0
        || plan.intermediate_columns > std::numeric_limits<uint32_t>::max() / 2
        || weights.down->shape[1] != plan.intermediate_columns
        || !bank_bias_metadata(weights.gate_up_bias, weights.gate_up->shape[0])
        || !bank_bias_metadata(weights.up_bias, plan.intermediate_columns)
        || !bank_bias_metadata(weights.down_bias, plan.output_columns))
        return false;

    if (!bank_matrix_metadata(*weights.gate_up, dtype) || !bank_matrix_metadata(*weights.down, down_dtype)
        || (weights.up && !bank_matrix_metadata(*weights.up, dtype)))
        return false;

    if (dtype == DType::Float8E4M3)
    {
        plan.scale_row_size = weights.gate_up->float8_scale_row_size;
        // A fused gate/up matrix keeps the gate scale blocks followed by the up
        // blocks; that split is only exact while one projection spans whole
        // scale rows.
        const bool fused = !separate && !up_down;
        if (plan.intermediate_columns % 128 != 0
            || (fused && plan.intermediate_columns % plan.scale_row_size != 0)
            || weights.down->float8_scale_row_size != plan.scale_row_size
            || (weights.up && weights.up->float8_scale_row_size != plan.scale_row_size))
            return false;
    }
    else if (dtype == DType::Int4)
    {
        plan.group_size = weights.gate_up->quantization_group_size;
        if (weights.down->quantization_group_size != plan.group_size
            || (weights.up && weights.up->quantization_group_size != plan.group_size))
            return false;
    }
    if (dtype == DType::MxFp4 && plan.input_columns % 32 != 0)
        return false;
    return down_dtype != DType::MxFp4 || plan.intermediate_columns % 32 == 0;
}

static bool same_bank_shape(const ExpertBankPlan_vulkan& a, const ExpertBankPlan_vulkan& b)
{
    return a.dtype == b.dtype && a.down_dtype == b.down_dtype && a.layout == b.layout && a.activation == b.activation
           && a.activation_limit == b.activation_limit && a.input_columns == b.input_columns
           && a.intermediate_columns == b.intermediate_columns && a.output_columns == b.output_columns
           && a.scale_row_size == b.scale_row_size && a.group_size == b.group_size;
}

static bool bank_storage_layout(ExpertBankPlan_vulkan& plan)
{
    const uint64_t row_mult = plan.layout == ExpertLayout::UpDown ? 1u : 2u;
    const uint64_t gate_rows = static_cast<uint64_t>(plan.intermediate_columns) * row_mult;
    const uint64_t input = plan.input_columns;
    const uint64_t intermediate = plan.intermediate_columns;
    const uint64_t output = plan.output_columns;
    const uint64_t maximum = static_cast<uint64_t>(std::numeric_limits<int>::max());

    uint64_t gate_payload, gate_scales;
    uint64_t down_payload, down_scales;
    if (!bank_row_bytes(plan.dtype, input, gate_payload, gate_scales)
        || !bank_row_bytes(plan.down_dtype, intermediate, down_payload, down_scales)
        || gate_payload > maximum / gate_rows || down_payload > maximum / output)
        return false;

    gate_payload *= gate_rows;
    down_payload *= output;
    gate_scales *= gate_rows;
    down_scales *= output;
    if (plan.dtype == DType::Float8E4M3)
    {
        gate_scales = bank_float8_block_count(intermediate, plan.scale_row_size) * (input / 128) * row_mult * sizeof(float);
        down_scales = bank_float8_block_count(output, plan.scale_row_size) * (intermediate / 128) * sizeof(float);
    }
    else if (plan.dtype == DType::Int4)
    {
        // Each group stores one scale and one zero point.
        gate_scales = gate_rows * bank_groups(input, plan.group_size) * (sizeof(float) + 1);
        down_scales = output * bank_groups(intermediate, plan.group_size) * (sizeof(float) + 1);
    }

    // QnK projections bind individual expert weights and biases during prefill.
    const bool qnk = is_qnk_dtype(plan.dtype) && is_qnk_dtype(plan.down_dtype);
    const bool bf16 = plan.dtype == DType::BFloat16 || plan.down_dtype == DType::BFloat16;
    const uint64_t alignment = qnk ? plan.alignment : bf16 ? 16
                                                           : 4;
    const uint64_t bias_alignment = qnk ? plan.alignment : 4;
    // Reserve a word for shifted reads before aligning the next expert.
    const uint64_t tail = is_qnk_dtype(plan.down_dtype) ? 4 : 0;
    plan.gate_scales = bank_aligned(gate_payload, 4);
    plan.gate_bias = bank_aligned(plan.gate_scales + gate_scales, bias_alignment);
    plan.gate_stride = bank_aligned(plan.gate_bias + gate_rows * sizeof(float), alignment);
    plan.down_scales = bank_aligned(down_payload, 4);
    plan.down_bias = bank_aligned(plan.down_scales + down_scales, bias_alignment);
    plan.down_stride = bank_aligned(plan.down_bias + output * sizeof(float) + tail, alignment);
    if (!plan.gate_stride || !plan.down_stride || plan.gate_stride > maximum / plan.expert_count
        || plan.down_stride > maximum / plan.expert_count)
        return false;

    plan.down_weights = plan.gate_stride * plan.expert_count;
    const uint64_t down_bank = plan.down_stride * plan.expert_count;
    if (plan.down_weights + down_bank + tail > maximum)
        return false;
    // VkMat rounds even a 1D byte buffer to a 16-byte cstep. Include this
    // padding when probing the physical limit on devices with smaller alignment.
    plan.storage_size = bank_aligned(plan.down_weights + down_bank + tail, std::max<uint64_t>(16, plan.alignment));
    return plan.storage_size != 0 && plan.storage_size <= maximum;
}

static Result<uint64_t> bank_physical_size(const ExpertBankPlan_vulkan& plan,
                                           const std::shared_ptr<VulkanContext>& context)
{
    // Match VkWeightAllocator's queue-sharing flags when probing required VRAM.
    const auto* device = context->device();
    const uint32_t families[] = {device->info.compute_queue_family_index(),
                                 device->info.transfer_queue_family_index()};
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = plan.storage_size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                 | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = families[0] == families[1] ? VK_SHARING_MODE_EXCLUSIVE : VK_SHARING_MODE_CONCURRENT;
    info.queueFamilyIndexCount = families[0] == families[1] ? 0 : 2;
    info.pQueueFamilyIndices = families[0] == families[1] ? nullptr : families;

    VkBuffer buffer = VK_NULL_HANDLE;
    if (vkCreateBuffer(device->vkdevice(), &info, nullptr, &buffer) != VK_SUCCESS)
        return Error{ErrorCode::InternalError, "cannot query full-resident Expert bank allocation requirements"};

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device->vkdevice(), buffer, &requirements);
    vkDestroyBuffer(device->vkdevice(), buffer, nullptr);
    if (requirements.size == 0)
        return Error{ErrorCode::InternalError, "Expert bank allocation requirements are empty"};
    return static_cast<uint64_t>(requirements.size);
}

static bool bank_payload(const TensorData& matrix)
{
    if (matrix.dtype == DType::Float32)
        return matrix.float32_values().size() == matrix.element_count();
    if (matrix.dtype == DType::BFloat16)
        return matrix.bfloat16_values().size() == matrix.element_count();
    if (matrix.dtype == DType::MxFp4)
        return matrix.mxfp4_blocks.size() == matrix.element_count() / 2
               && matrix.mxfp4_scales.size() == matrix.element_count() / 32;
    if (matrix.dtype == DType::Float8E4M3)
    {
        const uint64_t rows = matrix.shape[0];
        const uint64_t columns = matrix.shape[1];
        const uint64_t blocks = columns / 128;
        const uint64_t row_blocks = matrix.float8_scale_row_size == 0
                                        ? 0
                                        : (rows + matrix.float8_scale_row_size - 1) / matrix.float8_scale_row_size;
        return blocks != 0 && matrix.float8_values().size() == matrix.element_count()
               && matrix.quantization_scales.size() == row_blocks * blocks;
    }
    if (matrix.dtype == DType::Int4)
        return static_cast<bool>(validate_int4_tensor(matrix));
    if (!is_qnk_dtype(matrix.dtype) || matrix.shape.size() != 2)
        return false;
    return matrix.qnk_values().size() == qnk_storage_bytes(matrix.dtype, matrix.shape[0], matrix.shape[1]);
}

static bool bank_bias_payload(const TensorData* bias)
{
    return !bias || (bias->dtype == DType::Float32 ? bias->float32_values().size() == bias->element_count() : bias->bfloat16_values().size() == bias->element_count());
}

static float bank_bias_value(const TensorData* bias, size_t index)
{
    if (!bias)
        return 0.0f;
    return bias->dtype == DType::Float32 ? bias->float32_values()[index]
                                         : bfloat16_to_float(bias->bfloat16_values()[index]);
}

static const uint8_t* bank_native_values(const TensorData& matrix)
{
    return matrix.dtype == DType::Float32
               ? reinterpret_cast<const uint8_t*>(matrix.float32_values().data())
               : reinterpret_cast<const uint8_t*>(matrix.bfloat16_values().data());
}

// First byte of the packed row payload for every supported bank format.
static const uint8_t* bank_row_values(const TensorData& matrix, DType dtype) noexcept
{
    switch (dtype)
    {
    case DType::Float32:
    case DType::BFloat16:
        return bank_native_values(matrix);
    case DType::MxFp4:
        return matrix.mxfp4_blocks.data();
    case DType::Float8E4M3:
        return matrix.float8_values().data();
    case DType::Int4:
        return matrix.int4_values().data();
    default:
        return matrix.qnk_values().data();
    }
}

static bool pack_bank_expert(const ExpertBankWeights_vulkan& weights, const ExpertBankPlan_vulkan& plan,
                             uint32_t expert, Span<uint8_t> storage)
{
    ExpertBankPlan_vulkan actual;
    if (!bank_metadata(weights, actual) || !same_bank_shape(plan, actual)
        || !bank_payload(*weights.gate_up) || !bank_payload(*weights.down)
        || (weights.up && !bank_payload(*weights.up))
        || !bank_bias_payload(weights.gate_up_bias)
        || !bank_bias_payload(weights.up_bias)
        || !bank_bias_payload(weights.down_bias))
        return false;

    uint8_t* gate = storage.data() + expert * plan.gate_stride;
    uint8_t* down = storage.data() + plan.down_weights + expert * plan.down_stride;
    const auto zero_range = [](uint8_t* base, uint64_t begin, uint64_t end) noexcept {
        if (end > begin)
            std::memset(base + begin, 0, static_cast<size_t>(end - begin));
    };

    const DType dtype = plan.dtype;
    const DType down_dtype = plan.down_dtype;
    const bool up_down = plan.layout == ExpertLayout::UpDown;
    const bool separate = plan.layout == ExpertLayout::GateUpDown;
    const uint64_t gate_rows = up_down ? plan.intermediate_columns : 2u * plan.intermediate_columns;
    const uint32_t input = plan.input_columns;
    const uint32_t intermediate = plan.intermediate_columns;
    const uint32_t output = plan.output_columns;
    uint64_t gate_row_bytes = 0, gate_row_scales = 0;
    uint64_t down_row_bytes = 0, down_row_scales = 0;
    if (!bank_row_bytes(dtype, input, gate_row_bytes, gate_row_scales)
        || !bank_row_bytes(down_dtype, intermediate, down_row_bytes, down_row_scales))
        return false;
    zero_range(gate, gate_rows * gate_row_bytes, plan.gate_scales);
    zero_range(gate, plan.gate_bias > 4 ? plan.gate_bias - 4 : plan.gate_scales, plan.gate_bias);
    zero_range(gate, plan.gate_bias + gate_rows * sizeof(float), plan.gate_stride);
    zero_range(down, output * down_row_bytes, plan.down_scales);
    zero_range(down, plan.down_bias > 4 ? plan.down_bias - 4 : plan.down_scales, plan.down_bias);
    zero_range(down, plan.down_bias + output * sizeof(float), plan.down_stride);

    float* gate_bias = reinterpret_cast<float*>(gate + plan.gate_bias);
    const uint64_t gate_groups = dtype == DType::Int4 ? bank_groups(input, plan.group_size) : 0;
    uint8_t* gate_zeros = dtype == DType::Int4
                              ? gate + plan.gate_scales + static_cast<size_t>(gate_rows * gate_groups * sizeof(float))
                              : nullptr;

    for (uint32_t bank_row = 0; bank_row < gate_rows; ++bank_row)
    {
        const TensorData* matrix = nullptr;
        uint32_t source_row = 0;
        if (!bank_row_source(plan, weights, bank_row, matrix, source_row))
            return false;
        const uint8_t* payload = bank_row_values(*matrix, dtype);
        if (!payload || matrix->shape[0] <= source_row)
            return false;
        std::memcpy(gate + static_cast<size_t>(bank_row) * gate_row_bytes,
                    payload + static_cast<size_t>(source_row) * gate_row_bytes,
                    static_cast<size_t>(gate_row_bytes));
        if (dtype == DType::MxFp4 && gate_row_scales != 0)
        {
            std::memcpy(gate + plan.gate_scales + static_cast<size_t>(bank_row) * gate_row_scales,
                        matrix->mxfp4_scales.data() + static_cast<size_t>(source_row) * gate_row_scales,
                        static_cast<size_t>(gate_row_scales));
        }
        else if (dtype == DType::Int4)
        {
            std::memcpy(gate + plan.gate_scales + static_cast<size_t>(bank_row) * gate_groups * sizeof(float),
                        matrix->quantization_scales.data() + static_cast<size_t>(source_row) * gate_groups,
                        static_cast<size_t>(gate_groups * sizeof(float)));
            std::memcpy(gate_zeros + static_cast<size_t>(bank_row) * gate_groups,
                        matrix->quantization_zero_points.data() + static_cast<size_t>(source_row) * gate_groups,
                        static_cast<size_t>(gate_groups));
        }

        const bool up_half = (bank_row & 1u) != 0;
        const TensorData* bias_source = separate && up_half ? weights.up_bias : weights.gate_up_bias;
        const size_t bias_index = separate ? static_cast<size_t>(bank_row / 2u) : static_cast<size_t>(source_row);
        gate_bias[bank_row] = bank_bias_value(bias_source, bias_index);
    }

    if (dtype == DType::Float8E4M3)
    {
        // Packed gate/up scales are already contiguous in bank order.
        const size_t bytes = weights.gate_up->quantization_scales.size() * sizeof(float);
        std::memcpy(gate + plan.gate_scales, weights.gate_up->quantization_scales.data(), bytes);
        if (separate)
            std::memcpy(gate + plan.gate_scales + bytes, weights.up->quantization_scales.data(), bytes);
    }

    const uint8_t* down_payload = bank_row_values(*weights.down, down_dtype);
    if (!down_payload || weights.down->shape[0] != output)
        return false;
    std::memcpy(down, down_payload, static_cast<size_t>(down_row_bytes) * output);
    if (down_dtype == DType::MxFp4)
    {
        std::memcpy(down + plan.down_scales, weights.down->mxfp4_scales.data(), weights.down->mxfp4_scales.size());
    }
    else if (dtype == DType::Int4)
    {
        const uint64_t down_groups = bank_groups(intermediate, plan.group_size);
        std::memcpy(down + plan.down_scales, weights.down->quantization_scales.data(),
                    static_cast<size_t>(down_groups * output * sizeof(float)));
        std::memcpy(down + plan.down_scales + down_groups * output * sizeof(float),
                    weights.down->quantization_zero_points.data(),
                    static_cast<size_t>(down_groups * output));
    }
    else if (dtype == DType::Float8E4M3)
    {
        std::memcpy(down + plan.down_scales, weights.down->quantization_scales.data(),
                    weights.down->quantization_scales.size() * sizeof(float));
    }

    float* down_bias = reinterpret_cast<float*>(down + plan.down_bias);
    for (uint32_t column = 0; column < output; ++column)
        down_bias[column] = bank_bias_value(weights.down_bias, column);
    return true;
}

static bool create_bank_pipeline(const std::shared_ptr<VulkanContext>& context, const ncnn::Option& option,
                                 Span<const char> shader, uint32_t format, uint32_t pass,
                                 std::shared_ptr<ncnn::Pipeline>& output, const char* defines = nullptr,
                                 uint64_t variant = 0, int subgroup = 0, uint32_t threads = 128)
{
    // Reserve the low keys for dense projections sharing the same shader.
    const uint64_t key = (threads << 16) | format | (pass << 6) | (option.use_subgroup_ops << 8) | variant;
    ncnn::vk_specialization_type specs[2];
    specs[0].u32 = format;
    specs[1].u32 = pass;
    const int size = static_cast<int>(shader.size() - 1);
    if (defines)
        return create_pipeline_prefixed(context, shader.data(), size, defines, option, key, threads, output, specs, subgroup);
    return create_pipeline(context, shader.data(), size, option, 0, key, 128, output, specs, 0, 1, 1, true);
}

Result<ExpertBankPlan_vulkan> ExpertBank_vulkan::plan(Span<const ExpertBankWeights_vulkan> experts,
                                                      const std::shared_ptr<VulkanContext>& context)
{
    if (!context || experts.empty() || experts.size() > 2048
        || !has_flag(context->optimization_flags(), OptimizationVulkanIndexedExperts))
        return Error{ErrorCode::UnsupportedModel, "full-resident Expert bank capability is unavailable"};

    ExpertBankPlan_vulkan plan;
    if (!bank_metadata(experts.front(), plan))
        return Error{ErrorCode::UnsupportedModel, "unsupported full-resident Expert layout, dtype, or activation"};

    for (const auto& expert : experts)
    {
        ExpertBankPlan_vulkan current;
        if (!bank_metadata(expert, current) || !same_bank_shape(plan, current))
            return Error{ErrorCode::UnsupportedModel, "full-resident Expert bank requires homogeneous layer metadata"};
    }

    plan.expert_count = static_cast<uint32_t>(experts.size());
    plan.alignment = std::max<size_t>(4, context->device()->info.buffer_offset_alignment());
    // The IQ1/IQ2/IQ3 bank decoders read the shared codebook buffer; a context
    // without it cannot serve those formats.
    if ((qnk_uses_iq_grid(plan.dtype) || qnk_uses_iq_grid(plan.down_dtype)) && !context->has_iq_grids())
        return Error{ErrorCode::UnsupportedModel, "IQ grid codebooks are unavailable for the full-resident Expert bank"};
    const auto& limits = context->device()->info.physicalDeviceProperties().limits;
    if (limits.maxPerStageDescriptorStorageBuffers < 6 || limits.maxDescriptorSetStorageBuffers < 6
        || limits.maxPushConstantsSize < 68 || limits.maxComputeWorkGroupInvocations < 128
        || limits.maxComputeWorkGroupSize[0] < 128
        || limits.maxComputeWorkGroupCount[0] < (static_cast<uint64_t>(std::max(plan.intermediate_columns, plan.output_columns)) + 3) / 4
        || std::max(plan.intermediate_columns, plan.output_columns) > static_cast<uint32_t>((std::numeric_limits<int>::max() / 128) * 4)
        || !bank_storage_layout(plan) || plan.storage_size > limits.maxStorageBufferRange)
        return Error{ErrorCode::UnsupportedModel, "full-resident Expert bank exceeds device buffer or dispatch capability"};

    bool found_device = false;
    for (int i = 0; i < ncnn::get_gpu_count(); ++i)
    {
        if (ncnn::get_gpu_device(i) == context->device())
        {
            plan.device_index = static_cast<uint32_t>(i);
            found_device = true;
            break;
        }
    }
    if (!found_device)
        return Error{ErrorCode::InternalError, "full-resident Expert bank Context has no device index"};

    auto physical = bank_physical_size(plan, context);
    if (!physical)
        return physical.error();
    plan.physical_size = physical.value();
    return plan;
}

Result<std::shared_ptr<ExpertBank_vulkan>> ExpertBank_vulkan::create(const ExpertBankPlan_vulkan& plan,
                                                                     const std::shared_ptr<VulkanContext>& context,
                                                                     ExpertBankLoaderFunc_vulkan loader,
                                                                     void* userdata, bool shared)
{
    if (!context || !loader || plan.expert_count == 0 || plan.physical_size == 0 || plan.storage_size == 0
        || plan.device_index >= static_cast<uint32_t>(ncnn::get_gpu_count())
        || ncnn::get_gpu_device(static_cast<int>(plan.device_index)) != context->device())
        return Error{ErrorCode::InvalidArgument, "invalid selected full-resident Expert bank plan"};

    // Recheck the destination layout once. Packing validates each source matrix.
    ExpertBankPlan_vulkan expected = plan;
    if (!plan.input_columns || !plan.intermediate_columns || !plan.output_columns
        || plan.expert_count > 2048 || plan.alignment != std::max<size_t>(4, context->device()->info.buffer_offset_alignment())
        || !bank_storage_layout(expected) || plan.storage_size != expected.storage_size
        || plan.gate_stride != expected.gate_stride || plan.down_stride != expected.down_stride
        || plan.gate_scales != expected.gate_scales || plan.gate_bias != expected.gate_bias
        || plan.down_weights != expected.down_weights || plan.down_scales != expected.down_scales
        || plan.down_bias != expected.down_bias)
        return Error{ErrorCode::InvalidArgument, "selected full-resident Expert bank layout no longer matches its plan"};

    auto result = std::shared_ptr<ExpertBank_vulkan>(new ExpertBank_vulkan);
    auto& impl = *result->d;
    impl.context = context;
    impl.plan = plan;
    const ncnn::Option option = make_vk_opt(*context);
    const size_t storage_size = static_cast<size_t>(plan.storage_size);

    const int combine_size = sizeof(expertbank_combine_shader) - 1;
    if (!create_bank_pipeline(context, option, expertbank_shader, bank_weight_format(plan.dtype), 0, impl.gate_up)
        || !create_bank_pipeline(context, option, expertbank_shader, bank_weight_format(plan.down_dtype), 1, impl.down)
        || !create_pipeline(context, expertbank_combine_shader, combine_size, option, 0, 0, 128, impl.combine, {}, 0, 1, 1, true))
        return Error{ErrorCode::InternalError, "selected full-resident Expert bank pipeline preparation failed"};

    const auto& gpu = context->device()->info;
    const auto& limits = gpu.physicalDeviceProperties().limits;
    const uint32_t subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if ((plan.down_dtype == DType::Q4K || plan.down_dtype == DType::Q5K || plan.down_dtype == DType::Q6K)
        && plan.expert_count >= 8 && plan.intermediate_columns % 256 == 0
        && supports_subgroup_32(gpu, 256) && (gpu.support_subgroup_ops() & subgroup_ops) == subgroup_ops
        && limits.maxPerStageDescriptorStorageBuffers >= 8 && limits.maxDescriptorSetStorageBuffers >= 8
        && limits.maxPushConstantsSize >= 72 && plan.output_columns <= limits.maxComputeWorkGroupCount[0]
        && plan.output_columns <= static_cast<uint32_t>(std::numeric_limits<int>::max() / 256))
    {
        (void)create_bank_pipeline(context, option, expertbank_shader, bank_weight_format(plan.down_dtype), 1,
                                   impl.down_sum, "#define NCNN_EXPERT_SUM\n", 0, 32, 256);
    }

    VkWeightBatch upload(context);
    impl.allocator.reset(new VkWeightAllocator(context->device(), storage_size, plan.physical_size));
    const auto storage = upload.prepare_storage(storage_size, impl.allocator.get());
    if (storage.size() != plan.storage_size)
        return Error{ErrorCode::InternalError, "cannot allocate selected Expert bank upload storage"};

    bool mx = plan.dtype == DType::MxFp4 && plan.down_dtype == DType::MxFp4 && plan.layout != ExpertLayout::UpDown;
    for (uint32_t expert = 0; expert < plan.expert_count; ++expert)
    {
        auto loaded = loader(expert, userdata);
        if (!loaded)
            return loaded.error();
        if (!pack_bank_expert(loaded.value(), plan, expert, storage))
        {
            return Error{ErrorCode::InvalidModel,
                         "selected Expert bank payload does not match metadata for Expert " + std::to_string(expert)};
        }
        if (mx)
        {
            const uint8_t* gate = storage.data() + expert * plan.gate_stride + plan.gate_scales;
            const uint8_t* down = storage.data() + plan.down_weights + expert * plan.down_stride + plan.down_scales;
            mx = mxfp4_fits_fp32(gate, plan.gate_bias - plan.gate_scales)
                 && mxfp4_fits_fp32(down, plan.down_bias - plan.down_scales);
        }
    }

    const auto format = [](DType type) {
        return qnk_uses_iq_grid(type) ? static_cast<int>(qnk_shader_type(type)) : qnk_prefill_type(type);
    };
    const bool scaled = plan.activation == ExpertActivation::GptOssSwiGlu;
    const int gate = mx ? (scaled ? 5 : 4) : format(plan.dtype);
    const int down = mx ? 4 : format(plan.down_dtype);
    const bool iq = qnk_uses_iq_grid(plan.dtype) || qnk_uses_iq_grid(plan.down_dtype);
    const uint32_t words = mx || iq ? 2 : 1;
    const bool qnk = plan.input_columns % 256 == 0 && plan.intermediate_columns % 256 == 0
                     && (iq || context->device()->info.support_fp16_arithmetic());
    if (gate >= 0 && down >= 0 && (plan.activation == ExpertActivation::Silu || (mx && scaled))
        && plan.layout != ExpertLayout::UpDown && plan.output_columns % 2 == 0
        && (mx || qnk)
        && supports_workgroup(context->device()->info, 128, 2048 * sizeof(uint32_t))
        && create_pipeline_prefixed(context, expertbank_combine_shader, combine_size, "#define NCNN_EXPERT_ROUTES\n",
                                    option, 1, 128, impl.group))
    {
        const auto& info = context->device()->info;
        const uint32_t ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        const bool paired = (plan.dtype != DType::IQ4XS || info.vendor_id() == 0x10de) && supports_subgroup_32(info, 128)
                            && (info.support_subgroup_ops() & ops) == ops;
        if (shared && has_flag(context->optimization_flags(), OptimizationVulkanIndexedExperts)
            && !iq && !mx && plan.output_columns >= 2u * plan.intermediate_columns
            && plan.output_columns % 8u == 0 && supports_workgroup(info, 128, 12288)
            && (paired || create_qnk_swiglu_pipe(context, option, impl.swiglu, false, false, 1, plan.activation_limit > 0.f)))
        {
            // The first tiled projection probes arithmetic on the compute queue.
            Mutex& mutex = context->command_mutex();
            mutex.lock();
            try
            {
                impl.fused = paired;
                for (int i = 0; i < 2; ++i)
                {
                    const uint32_t rows = i ? 4 : 8;
                    if (!create_qnk_projection(context, option, plan.dtype, paired ? 2u : plan.dtype != DType::IQ4XS,
                                               rows, false, QnkBank, impl.prefill_gate[i])
                        || !create_qnk_projection(context, option, plan.down_dtype, plan.down_dtype != DType::IQ4XS,
                                                  rows, false, QnkBank, impl.prefill_down[i]))
                        break;
                }
            }
            catch (...)
            {
                mutex.unlock();
                throw;
            }
            mutex.unlock();
        }
        if (impl.prefill_down[1] && plan.output_columns % 64 == 0
            && has_flag(context->optimization_flags(), OptimizationVulkanBfloat16CoopMatrix)
            && supports_cm16(info, VK_COMPONENT_TYPE_BFLOAT16_KHR, (2 * 96 + 64) * 16 * sizeof(float)))
        {
            ncnn::Option cm = option;
            cm.use_bf16_storage = true;
            cm.use_cooperative_matrix = true;
            cm.use_subgroup_ops = true;
            const bool wide = info.vendor_id() == 0x10de && supports_workgroup(info, 128, (2 * 128 + 64) * 16 * sizeof(float));
            impl.cm_rows = wide ? 64 : 32;
            const char* defines = wide ? "#define NCNN_QNK_CM\n#define NCNN_QNK_CM64\n" : "#define NCNN_QNK_CM\n";
            const uint64_t variant = UINT64_C(1) << NCNN_MOE_QNK_CM_BIT;
            if (!create_bank_pipeline(context, cm, qnk_gemm, gate, 0, impl.cm[0], defines, variant, 32)
                || !create_bank_pipeline(context, cm, qnk_gemm, down, 1, impl.cm[1], defines, variant, 32))
                impl.cm[0].reset();
        }
        for (int i = 0; !shared && i < 2; ++i)
        {
            const uint32_t bytes = words * qnk_prefill_shared_bytes(i ? 32 : 64);
            if (!supports_workgroup(context->device()->info, 128, bytes))
                continue;
            const char* defines = i ? "#define BN 32u\n#define WN 16u\n" : nullptr;
            if (mx)
                defines = i ? "#define NCNN_MXFP4\n#define BN 32u\n#define WN 16u\n" : "#define NCNN_MXFP4\n";
            if (iq)
                defines = i ? "#define NCNN_IQ\n#define BN 32u\n#define WN 16u\n" : "#define NCNN_IQ\n";
            const uint64_t variant = (static_cast<uint64_t>(i) << 24) | (static_cast<uint64_t>(iq) << 25);
            if (!create_bank_pipeline(context, option, qnk_gemm, gate, 0, impl.prefill_gate[i], defines, variant)
                || !create_bank_pipeline(context, option, qnk_gemm, down, 1, impl.prefill_down[i], defines, variant))
                break;
        }
    }

    const uint64_t end = plan.down_weights + plan.down_stride * plan.expert_count;
    std::memset(storage.data() + end, 0, static_cast<size_t>(plan.storage_size - end));
    if (!upload.record_prepared_storage(impl.weights, impl.allocator.get()) || !upload.submit()
        || impl.weights.empty() || impl.allocator->physical_bytes() != plan.physical_size)
        return Error{ErrorCode::InternalError, "selected full-resident Expert bank upload or physical allocation failed"};

    return result;
}

uint32_t ExpertBank_vulkan::record(const ncnn::VkMat& normalized, const ncnn::VkMat& selected,
                                   uint32_t top_k, ncnn::VkMat& combined, ncnn::VkMat& validation,
                                   ncnn::VkCompute& command, std::vector<ncnn::VkMat>& workspace,
                                   const ncnn::VkMat* shared, const ncnn::VkMat* residual,
                                   bool grouped_only, VkWorkspace* scratch) const
{
    const auto& plan = d->plan;
    const uint32_t rows = static_cast<uint32_t>(normalized.h);
    const auto& limits = d->context->device()->info.physicalDeviceProperties().limits;
    const uint64_t route_rows = static_cast<uint64_t>(rows) * top_k;
    if (rows == 0 || !top_k || top_k > 64 || top_k > plan.expert_count
        || normalized.w != static_cast<int>(plan.input_columns) || normalized.elempack != 1
        || normalized.elemsize != sizeof(float) || selected.h != normalized.h
        || selected.w != static_cast<int>(2 * top_k + 1) || selected.elempack != 1
        || selected.elemsize != sizeof(float) || validation.empty())
        return 0;
    if (route_rows > static_cast<uint64_t>(std::numeric_limits<int>::max())
        || rows > limits.maxComputeWorkGroupCount[2]
        || top_k > limits.maxComputeWorkGroupCount[1]
        || rows > limits.maxComputeWorkGroupCount[1]
        || route_rows > std::numeric_limits<uint32_t>::max()
                            / std::max(plan.input_columns, std::max(plan.intermediate_columns, plan.output_columns))
        || static_cast<uint64_t>(rows) * (2 * top_k + 1) > std::numeric_limits<uint32_t>::max())
        return 0;
    if (route_rows * std::max(plan.intermediate_columns, plan.output_columns) * sizeof(float) > limits.maxStorageBufferRange
        || static_cast<uint64_t>(rows) * plan.input_columns * sizeof(float) > limits.maxStorageBufferRange
        || static_cast<uint64_t>(rows) * (2 * top_k + 1) * sizeof(float) > limits.maxStorageBufferRange)
        return 0;

    const bool indexed = d->fused || d->swiglu;
    const bool small = d->prefill_down[1] && (route_rows <= 32u * plan.expert_count || !d->prefill_down[0]);
    const bool ready = indexed ? d->prefill_down[1] != nullptr : d->prefill_down[small] != nullptr;
    const uint32_t width = indexed ? 8 : (small ? 32 : 64);
    const uint32_t active = std::min(plan.expert_count, static_cast<uint32_t>(route_rows));
    uint32_t blocks = 0;
    uint32_t batches = 0;
    uint32_t ids = 0;
    if (rows > 64 && ready && (grouped_only || route_rows >= 16u * plan.expert_count)
        && (normalized.offset & 15u) == 0 && (selected.offset & 3u) == 0
        && normalized.cstep == static_cast<size_t>(rows) * normalized.w
        && selected.cstep == static_cast<size_t>(rows) * selected.w)
    {
        // Each active expert needs a tile plus one per additional full tile.
        // At most two four-row tiles per short expert precede the route IDs.
        const uint64_t tiles = active + (route_rows - active) / width;
        const uint64_t offset = 1 + 3 * tiles + (indexed ? 1 + 6 * active : 0);
        const uint32_t max_y = limits.maxComputeWorkGroupCount[1];
        if (offset + route_rows <= static_cast<uint64_t>(rows) * plan.output_columns
            && (!indexed || (route_rows <= max_y && 2 * active <= max_y)))
        {
            batches = static_cast<uint32_t>(tiles);
            ids = static_cast<uint32_t>(offset);
            const uint64_t max_blocks = active + (route_rows - active) / d->cm_rows;
            if (d->cm[1] && route_rows >= 16u * plan.expert_count && max_blocks <= max_y
                && offset + route_rows + 1 + 3 * max_blocks <= static_cast<uint64_t>(rows) * plan.output_columns)
            {
                // Short runs also use the four- and eight-row lists. Reserve
                // fewer extra groups for the remaining 64-row tails.
                blocks = static_cast<uint32_t>((route_rows + d->cm_rows - 1) / d->cm_rows);
                if (d->cm_rows == 64)
                {
                    const uint32_t extra = route_rows <= 32u * active ? active / 8 : active / 4;
                    blocks = std::min(static_cast<uint32_t>(max_blocks), blocks + extra);
                }
                batches = std::min(batches, 2 * active);
            }
        }
    }
    if (grouped_only && !batches)
        return 0;

    const bool sum = rows == 1 && top_k == 8 && d->down_sum;
    ncnn::VkMat intermediate, outputs;
    if (scratch)
    {
        intermediate = scratch->view(VkWorkspace::ExpertIntermediate);
        if (!sum) outputs = scratch->view(VkWorkspace::ExpertOutputs);
    }
    auto* allocator = d->context->blob_allocator();
    intermediate.create(plan.intermediate_columns, static_cast<int>(route_rows), sizeof(float), allocator);
    if (!sum) outputs.create(plan.output_columns, static_cast<int>(route_rows), sizeof(float), allocator);
    // The next layer reads the combined output after this slot retires.
    ncnn::VkMat destination(plan.output_columns, rows, sizeof(float), allocator);
    if (intermediate.empty() || (!sum && outputs.empty()) || destination.empty())
        return 0;

    workspace.reserve(workspace.size() + 3);
    workspace.push_back(intermediate);
    if (!sum) workspace.push_back(outputs);
    workspace.push_back(destination);

    if (batches)
    {
        // Combine writes destination only after both GEMMs have read it.
        ncnn::vk_constant_type params[6];
        params[0].u32 = top_k;
        params[1].u32 = static_cast<uint32_t>(route_rows);
        params[2].u32 = plan.expert_count;
        params[3].u32 = width;
        params[4].u32 = ids;
        params[5].u32 = blocks ? d->cm_rows : 0;
        record_dispatch(command, d->group, {selected, destination}, {1, 0}, params, 1);
    }
    uint32_t dispatches = batches ? 4 : 3;
    if (batches && indexed)
    {
        // The fused gate and up projection assigns both columns to one subgroup.
        const bool fused = d->fused;
        dispatches = 7 - fused + (blocks ? 2 : 0);
        for (int pass = 0; pass < 2; ++pass)
        {
            const DType type = pass ? plan.down_dtype : plan.dtype;
            const uint32_t in = pass ? plan.intermediate_columns : plan.input_columns;
            const uint32_t out = pass ? plan.output_columns : 2u * plan.intermediate_columns;
            const uint32_t stride = !pass && fused ? plan.intermediate_columns : out;
            const auto& src = pass ? intermediate : normalized;
            const auto& dst = !pass && fused ? intermediate : outputs;
            ncnn::vk_constant_type c[14] = {};
            c[0].u32 = in;
            c[1].u32 = out;
            c[2].u32 = in / 256u;
            c[3].u32 = ids;
            c[4].u32 = static_cast<uint32_t>(qnk_block_bytes(type));
            c[5].u32 = static_cast<uint32_t>(pass ? plan.down_weights : 0);
            c[6].u32 = static_cast<uint32_t>(pass ? plan.down_stride : plan.gate_stride);
            c[7].u32 = static_cast<uint32_t>((pass ? plan.down_bias : plan.gate_bias) / 4);
            c[8].u32 = pass ? 1 : top_k;
            c[9].f = plan.activation_limit;
            c[10].u32 = ids + static_cast<uint32_t>(route_rows);
            c[11].u32 = stride;
            c[13].u32 = 1;
            // The GPU walks the short lists after CM takes the large tiles.
            // Account for the column groups already running in parallel.
            const auto& pipes = pass ? d->prefill_down : d->prefill_gate;
            const bool single = type == DType::IQ4XS && (pass || !fused);
            const uint32_t cols = pipes[0]->local_size_x() / (single ? 32 : 16);
            const uint32_t columns = (out + cols - 1) / cols;
            const uint32_t waves = blocks && route_rows <= 32u * active ? 64u : 16u;
            const uint32_t limit = blocks ? std::max(4u, (waves * d->context->device_parallelism() + columns - 1) / columns)
                                          : UINT32_MAX;
            for (int i = 0; i < 2; ++i)
            {
                const uint32_t groups = std::min(i ? 2 * active : batches, limit);
                record_dispatch(command, pipes[i],
                                {src, d->weights, destination, dst, d->weights},
                                {1, 1, 1, 0, 1}, c, columns, groups);
                // The short lists and the matrix tiles partition the routes.
                // Only the consumer needs a barrier for the complete pass.
                dst.data->access_flags = 0;
            }
            if (blocks)
                record_dispatch(command, d->cm[pass], {d->weights, src, dst, destination}, {1, 1, 0, 1},
                                c, out / 64, blocks);
            dst.data->access_flags = VK_ACCESS_SHADER_WRITE_BIT;
            if (!pass && !fused)
            {
                ncnn::vk_constant_type act[3];
                act[0].u32 = plan.intermediate_columns;
                act[1].u32 = static_cast<uint32_t>(route_rows);
                act[2].f = plan.activation_limit;
                record_pipeline(command, d->swiglu.get(), {outputs, intermediate, outputs}, {1, 0, 1},
                                act, plan.intermediate_columns, static_cast<uint32_t>(route_rows));
            }
        }
    }
    else if (batches)
    {
        ncnn::VkMat bindings[5] = {d->weights, normalized, intermediate, destination};
        ncnn::vk_constant_type constants[12];
        constants[0].u32 = 2 * plan.intermediate_columns;
        constants[1].u32 = plan.input_columns;
        constants[2].u32 = plan.input_columns;
        constants[3].u32 = plan.intermediate_columns;
        constants[4].u32 = static_cast<uint32_t>(plan.gate_stride / 4);
        constants[5].u32 = static_cast<uint32_t>(plan.gate_bias / 4);
        constants[6].u32 = static_cast<uint32_t>(plan.down_weights / 4);
        constants[7].u32 = static_cast<uint32_t>(plan.down_stride / 4);
        constants[8].u32 = static_cast<uint32_t>(plan.down_bias / 4);
        constants[9].f = plan.activation_limit;
        constants[10].u32 = top_k;
        const bool iq = qnk_uses_iq_grid(plan.dtype) || qnk_uses_iq_grid(plan.down_dtype);
        if (iq)
        {
            bindings[4] = d->context->iq_grids();
            constants[11].u32 = static_cast<uint32_t>(qnk_block_bytes(plan.dtype));
        }
        static const unsigned char ro[] = {1, 1, 0, 1, 1};
        const size_t n = iq ? 5 : 4;
        const size_t nc = iq ? 12 : 11;
        const uint32_t groups = std::min(batches, limits.maxComputeWorkGroupCount[1]);
        record_dispatch(command, d->prefill_gate[small], {bindings, n}, {ro, n}, {constants, nc},
                        (2 * plan.intermediate_columns + 63) / 64, groups);
        if (iq)
            constants[11].u32 = static_cast<uint32_t>(qnk_block_bytes(plan.down_dtype));
        constants[0].u32 = plan.output_columns;
        constants[1].u32 = plan.intermediate_columns;
        constants[2].u32 = plan.intermediate_columns;
        constants[3].u32 = plan.output_columns;
        bindings[1] = intermediate;
        bindings[2] = outputs;
        record_dispatch(command, d->prefill_down[small], {bindings, n}, {ro, n}, {constants, nc},
                        (plan.output_columns + 63) / 64, groups);
    }
    else
    {
        ncnn::vk_constant_type constants[18];
        constants[0].u32 = plan.input_columns;
        constants[1].u32 = plan.intermediate_columns;
        constants[2].u32 = plan.output_columns;
        constants[3].u32 = plan.expert_count;
        constants[4].u32 = top_k;
        constants[5].u32 = rows;
        constants[6].u32 = static_cast<uint32_t>(plan.gate_stride / 4);
        constants[7].u32 = static_cast<uint32_t>(plan.gate_scales / 4);
        constants[8].u32 = static_cast<uint32_t>(plan.gate_bias / 4);
        constants[9].u32 = static_cast<uint32_t>(plan.down_weights / 4);
        constants[10].u32 = static_cast<uint32_t>(plan.down_stride / 4);
        constants[11].u32 = static_cast<uint32_t>(plan.down_scales / 4);
        constants[12].u32 = static_cast<uint32_t>(plan.down_bias / 4);
        constants[13].u32 = plan.activation == ExpertActivation::GptOssSwiGlu ? 0u
                            : plan.activation == ExpertActivation::Relu2      ? 2u
                            : plan.activation == ExpertActivation::GeluTanh   ? 3u
                                                                              : 1u;
        constants[14].f = plan.activation_limit;
        constants[15].u32 = plan.scale_row_size;
        constants[16].u32 = plan.group_size;

        const ncnn::VkMat& grid = d->context->iq_grids();
        const ncnn::VkMat& lut = grid.empty() ? normalized : grid;
        record_dispatch(command, d->gate_up, {normalized, d->weights, selected, intermediate, lut},
                        {1, 1, 1, 0, 1}, {constants, 17}, (plan.intermediate_columns + 3) / 4, top_k, rows);
        if (sum)
        {
            constants[17].u32 = (shared ? 1u : 0u) | (residual ? 2u : 0u);
            record_dispatch(command, d->down_sum,
                            {intermediate, d->weights, selected, destination, lut, validation,
                             shared ? *shared : normalized, residual ? *residual : normalized},
                            {1, 1, 1, 0, 1, 0, 1, 1}, constants, plan.output_columns);
            combined = destination;
            return 2;
        }
        record_dispatch(command, d->down, {intermediate, d->weights, selected, outputs, lut},
                        {1, 1, 1, 0, 1}, {constants, 17}, (plan.output_columns + 3) / 4, top_k, rows);
    }

    ncnn::vk_constant_type constants[6];
    constants[0].u32 = plan.output_columns;
    constants[1].u32 = rows;
    constants[2].u32 = top_k;
    constants[3].u32 = plan.expert_count;
    constants[4].u32 = shared != nullptr;
    constants[5].u32 = residual != nullptr;
    record_pipeline(command, d->combine.get(),
                    {outputs, selected, destination, validation, shared ? *shared : outputs, residual ? *residual : outputs},
                    {1, 1, 0, 0, 1, 1}, constants, plan.output_columns, rows);
    combined = destination;
    return dispatches;
}

} // namespace moe
} // namespace ncnn
