#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/memory.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/core/transfer.h"
#include "backends/vulkan/linear/internal.h"
#include "backends/vulkan/linear/qnk.h"
#include "backends/vulkan/linear/qnk_layout.h"
#include "kernels/int4.h"
#include "kernels/mxfp4.h"
#include "kernels/ops.h"
#include "kernels/qnk.h"
#include "kernels/vulkan/qnk_decode_bf16.comp.hex.h"
#include "kernels/vulkan/qnk_decode_q8.comp.hex.h"
#include "kernels/vulkan/ggml_q8_0_matmul.comp.hex.h"
#include "kernels/vulkan/qnk_expert_gemm.comp.hex.h"
#include "kernels/vulkan/qnk_matrix_decode_f16.comp.hex.h"
#include "kernels/vulkan/qnk_projection.comp.hex.h"
#include "kernels/vulkan/qnk_swiglu.comp.hex.h"
#include "ncnn/moe/compat.h"

#include <allocator.h>
#include <command.h>
#include <gpu.h>
#include <mat.h>
#include <option.h>
#include <pipeline.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#define NCNN_MOE_QNK_INDEXED_BIT 16

namespace ncnn {
namespace moe {

// --- QnK pipeline & layout helpers -------------------------------------------

const Span<const char> qnk_gemm = qnk_expert_gemm_shader;

std::shared_ptr<ncnn::Pipeline> QnkLinear_vulkan::Implementation::create_up_gate() const
{
    std::shared_ptr<ncnn::Pipeline> pipe;
    if (block_size != 32 || !block_gemm || wide_tail || output_columns % 64
        || !supports_cm16(vulkan_context->device()->info, VK_COMPONENT_TYPE_FLOAT16_KHR, 40960))
        return pipe;

    ncnn::Option opt = option;
    opt.use_cooperative_matrix = true;
    opt.use_subgroup_ops = true;
    (void)create_pipeline_prefixed(vulkan_context, ggml_q8_0_matmul_shader, sizeof(ggml_q8_0_matmul_shader) - 1,
                                   "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_GATE\n#define WM 64u\n",
                                   opt, 133, 128, pipe, {}, 32);
    return pipe;
}

bool create_qnk_projection(const std::shared_ptr<VulkanContext>& context,
                           const ncnn::Option& option, DType dtype, uint32_t output_level,
                           uint32_t tile_rows, bool permuted_input, QnkInput input,
                           std::shared_ptr<ncnn::Pipeline>& pipe)
{
    const auto& info = context->device()->info;
    const int subgroup = supports_subgroup_32(info, 128) ? 32 : 0;
    const uint32_t ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool reduce = subgroup && option.use_subgroup_ops && (info.support_subgroup_ops() & ops) == ops;
    const bool tiled = input != QnkPlain && output_level && tile_rows >= 4u && reduce
                       && (input == QnkDense || dtype == DType::Q4K || dtype == DType::Q5K || dtype == DType::Q6K
                           || (input == QnkBank && dtype == DType::IQ4XS))
                       && info.vendor_id() == 0x10de && supports_subgroup_32(info, 256)
                       && info.max_shared_memory_size() >= 24576;
    // Shared reduction stores separate columns and handles at most eight rows.
    if ((!tiled && (input == QnkDense || tile_rows > 8u)) || (!reduce && output_level > 1u))
        return false;

    const bool wide = tiled && tile_rows == 16u && supports_subgroup_32(info, 512)
                      && info.max_shared_memory_size() >= 49152;
    if (input == QnkDense && tile_rows == 16u && !wide)
        tile_rows = 8;
    const uint32_t threads = tiled ? (wide ? 512 : 256) : 128;
    const uint32_t order = tiled ? context->sum_order() : 0u;
    const bool stage_input = dtype == DType::Q2K || dtype == DType::Q3K || dtype == DType::Q4K
                             || dtype == DType::Q5K || dtype == DType::IQ2S
                             || dtype == DType::IQ3XXS || dtype == DType::IQ3S;
    const bool smem = tiled || (output_level && tile_rows >= 4u && stage_input);
    const size_t shader_type = qnk_shader_type(dtype);
    const size_t tile_code = tile_rows == 16u ? 3u : tile_rows == 8u ? 2u
                                                 : tile_rows == 4u   ? 1u
                                                                     : 0u;
    const size_t pipeline_key = (static_cast<size_t>(input) << NCNN_MOE_QNK_INDEXED_BIT)
                                | (shader_type << 8u)
                                | (output_level << 6u)
                                | (order ? 32u : 0u)
                                | (smem << 4u)
                                | (tile_code << 2u)
                                | (permuted_input ? 2u : 0u)
                                | (option.use_subgroup_ops ? 1u : 0u);
    ncnn::vk_specialization_type specializations[7] = {};
    specializations[0].u32 = static_cast<uint32_t>(shader_type);
    specializations[1].u32 = permuted_input ? 1u : 0u;
    specializations[2].u32 = tile_rows;
    specializations[3].u32 = output_level;
    specializations[4].u32 = smem;
    specializations[5].u32 = order;
    specializations[6].u32 = threads;
    const int size = sizeof(qnk_projection_shader) - 1;
    if (input == QnkPlain)
        return create_pipeline(context, qnk_projection_shader, size, option, option.use_subgroup_ops, pipeline_key,
                               128, pipe, {specializations, 5}, subgroup);

    const char* defines = tiled ? "#define NCNN_QNK_TILE\n" : "#define NCNN_QNK_INDEXED\n";
    if (input == QnkDense)
        defines = "#define NCNN_QNK_DENSE\n";
    else if (input == QnkBank)
        defines = tiled ? "#define NCNN_QNK_TILE\n#define NCNN_QNK_BANK\n"
                        : "#define NCNN_QNK_INDEXED\n#define NCNN_QNK_BANK\n";
    else if (input == QnkMapped)
        defines = tiled ? "#define NCNN_QNK_TILE\n#define NCNN_QNK_MAPPED\n"
                        : "#define NCNN_QNK_INDEXED\n#define NCNN_QNK_MAPPED\n";
    return create_pipeline_prefixed(context, qnk_projection_shader, size, defines, option, pipeline_key,
                                    threads, pipe, {specializations, tiled ? 7u : 5u}, subgroup);
}

static bool create_decode_pipeline(const std::shared_ptr<VulkanContext>& context,
                                   const ncnn::Option& option,
                                   const char* shader,
                                   int shader_size,
                                   std::shared_ptr<ncnn::Pipeline>& destination,
                                   const char* defines = nullptr, uint64_t variant = 0)
{
    ncnn::VulkanDevice* device = context->device();
    const uint32_t required_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if (!supports_subgroup_32(device->info, 128)
        || (device->info.support_subgroup_ops() & required_ops) != required_ops)
    {
        return false;
    }

    ncnn::Option compile_option = option;
    compile_option.use_subgroup_ops = true;
    if (defines)
        return create_pipeline_prefixed(context, shader, shader_size, defines, compile_option, variant, 128, destination, {}, 32);
    return create_pipeline(context, shader, shader_size, compile_option, 0, 0, 128, destination, {}, 32);
}

// Split long reductions only when one subgroup per output leaves too few
// waves to keep the device busy.
static uint32_t q8_split_limit(const VulkanContext& ctx)
{
    return ctx.device()->info.vendor_id() == 0x10de ? std::min(8192u, std::max(512u, ctx.device_parallelism() * 64u)) : 512u;
}

bool QnkLinear_vulkan::prepare_qkv(uint32_t query, uint32_t key)
{
    if (d->dtype != DType::Q8_0 || !d->decode_pipe || d->q8_split_pipe || d->columns_offset
        || d->input_columns < 2048 || d->input_columns % 512 != 0)
        return true;

    const uint32_t limit = q8_split_limit(*d->vulkan_context);
    if (key > limit)
        return true;
    if (query > d->output_columns || key > (d->output_columns - query) / 2)
        return false;

    // Fusing Q/K/V/Gate must not change the reduction tree of a narrow K/V.
    const bool mixed = query > limit;
    if (mixed)
    {
        d->split_first = query;
        d->split_count = 2 * key;
    }
    const uint32_t groups = d->split_count + (d->output_columns - d->split_count + 3) / 4;
    if ((mixed ? groups : d->output_columns) > d->vulkan_context->device()->info.max_workgroup_count_x())
        return false;
    const bool planar = d->block_size == 32;
    const char* defines = mixed ? "#define NCNN_Q8_SPLIT\n#define NCNN_Q8_KV\n" : "#define NCNN_Q8_SPLIT\n";
    if (planar)
        defines = mixed ? "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_SPLIT\n#define NCNN_Q8_KV\n"
                        : "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_SPLIT\n";
    Mutex& mutex = d->vulkan_context->command_mutex();
    mutex.lock();
    bool ok = false;
    try
    {
        ok = create_decode_pipeline(d->vulkan_context, d->option, qnk_decode_q8_shader, sizeof(qnk_decode_q8_shader) - 1,
                                    d->q8_split_pipe, defines, (mixed ? 5 : 2) + (planar ? 8 : 0));
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
    return ok;
}

static bool create_matrix_decode_pipeline(const std::shared_ptr<VulkanContext>& context,
                                          const ncnn::Option& option,
                                          uint32_t type, bool permuted,
                                          std::shared_ptr<ncnn::Pipeline>& destination)
{
    ncnn::Option compile_option = option;
    compile_option.use_subgroup_ops = true;
    // Specialize on the uploaded format before create() restores the source dtype.
    ncnn::vk_specialization_type specs[3] = {};
    specs[0].u32 = type;
    specs[1].u32 = permuted ? 1u : 0u;
    specs[2].u32 = context->support_pack_half_rne() ? 1u : 0u;
    return create_pipeline(context,
                           qnk_matrix_decode_f16_shader,
                           static_cast<int>(sizeof(qnk_matrix_decode_f16_shader) - 1),
                           compile_option,
                           0,
                           type * 4u + specs[1].u32 * 2u + specs[2].u32,
                           128,
                           destination,
                           specs);
}

bool create_qnk_swiglu_pipe(const std::shared_ptr<VulkanContext>& context,
                            const ncnn::Option& option,
                            std::shared_ptr<ncnn::Pipeline>& destination,
                            bool bf16_out,
                            bool bf16_in,
                            uint32_t act,
                            bool has_limit,
                            uint32_t packed_mode)
{
    static const std::string variants[4] = {
        std::string(qnk_swiglu_shader, sizeof(qnk_swiglu_shader) - 1),
        prefix_shader(qnk_swiglu_shader, static_cast<int>(sizeof(qnk_swiglu_shader) - 1),
                      "#define NCNN_QNK_SWIGLU_BF16_OUT\n"),
        prefix_shader(qnk_swiglu_shader, static_cast<int>(sizeof(qnk_swiglu_shader) - 1),
                      "#define NCNN_QNK_SWIGLU_BF16_IN\n"),
        prefix_shader(qnk_swiglu_shader, static_cast<int>(sizeof(qnk_swiglu_shader) - 1),
                      "#define NCNN_QNK_SWIGLU_BF16_OUT\n#define NCNN_QNK_SWIGLU_BF16_IN\n"),
    };
    const std::string& source = variants[(bf16_out ? 1u : 0u) | (bf16_in ? 2u : 0u)];
    if (source.empty())
        return false;
    ncnn::vk_specialization_type specs[3] = {};
    specs[0].u32 = act;
    specs[1].u32 = has_limit ? 1u : 0u;
    specs[2].u32 = packed_mode;
    const uint64_t pipe_var = static_cast<uint64_t>(act)
                              | (has_limit ? 8ull : 0ull)
                              | (static_cast<uint64_t>(packed_mode) << 4);
    return create_pipeline(context, source.c_str(), static_cast<int>(source.size()),
                           option, 0, pipe_var, 128, destination, specs);
}

static bool qnk_has_metadata(const TensorData& matrix) noexcept
{
    return !matrix.quantization_scales.empty()
           || matrix.quantization_group_size != 0
           || !matrix.quantization_zero_points.empty()
           || !matrix.quantization_group_indices.empty()
           || !matrix.input_column_indices.empty();
}

static Span<const uint8_t> qnk_projection_values(const TensorData& matrix) noexcept
{
    if (matrix.dtype == DType::Int4)
        return matrix.int4_values();
    if (matrix.dtype == DType::BFloat16)
    {
        const auto values = matrix.bfloat16_values();
        return {reinterpret_cast<const uint8_t*>(values.data()), values.size_bytes()};
    }
    if (matrix.dtype == DType::Float32)
    {
        const auto values = matrix.float32_values();
        return {reinterpret_cast<const uint8_t*>(values.data()), values.size_bytes()};
    }
    return matrix.qnk_values();
}

static uint64_t qnk_mxfp4_native_size(const TensorData& matrix) noexcept
{
    if (matrix.dtype != DType::MxFp4 || matrix.shape.size() != 2
        || matrix.shape[0] == 0 || matrix.shape[1] == 0 || matrix.shape[1] % 32 != 0
        || matrix.mxfp4_file_storage || !matrix.quantization_scales.empty()
        || !matrix.float32_data.empty() || !matrix.bfloat16_data.empty()
        || !matrix.int8_data.empty() || !matrix.int64_data.empty()
        || !matrix.quantization_zero_points.empty() || matrix.quantization_group_size != 0
        || !matrix.quantization_group_indices.empty() || !matrix.quantized_data.empty()
        || matrix.mapped_data)
    {
        return 0;
    }

    const uint64_t blocks_per_row = matrix.shape[1] / 32;
    if (matrix.shape[0] > std::numeric_limits<uint64_t>::max() / blocks_per_row)
        return 0;

    const uint64_t block_count = static_cast<uint64_t>(matrix.shape[0]) * blocks_per_row;
    if (block_count > std::numeric_limits<uint64_t>::max() / 17
        || block_count > std::numeric_limits<size_t>::max() / 16
        || block_count > std::numeric_limits<size_t>::max() / 17)
    {
        return 0;
    }

    if (matrix.mxfp4_blocks.size() != static_cast<size_t>(block_count * 16)
        || matrix.mxfp4_scales.size() != static_cast<size_t>(block_count))
    {
        return 0;
    }
    return block_count * 17;
}

static bool valid_bias(const TensorData* bias, uint32_t expected_rows) noexcept
{
    if (!bias)
        return true;
    if (bias->shape.size() != 1 || bias->shape[0] != expected_rows)
        return false;
    if (bias->dtype == DType::Float32)
        return bias->float32_values().size() == expected_rows;
    if (bias->dtype == DType::BFloat16)
        return bias->bfloat16_values().size() == expected_rows;
    return false;
}

static void copy_bias_f32(const TensorData& bias, float* destination) noexcept
{
    if (bias.dtype == DType::Float32)
    {
        const Span<const float> values = bias.float32_values();
        std::copy(values.begin(), values.end(), destination);
        return;
    }
    const Span<const uint16_t> values = bias.bfloat16_values();
    for (size_t index = 0; index < values.size(); ++index)
        destination[index] = bfloat16_to_float(values[index]);
}

static uint64_t count_int4_ops(const std::shared_ptr<QnkLinear_vulkan>& gate_up,
                               const std::shared_ptr<QnkLinear_vulkan>& up,
                               const std::shared_ptr<QnkLinear_vulkan>& down) noexcept
{
    uint64_t count = 0;
    count += gate_up && gate_up->dtype() == DType::Int4 ? 1u : 0u;
    count += up && up->dtype() == DType::Int4 ? 1u : 0u;
    count += down && down->dtype() == DType::Int4 ? 1u : 0u;
    return count;
}

TensorData qnk_view(const TensorData& matrix)
{
    TensorData view;
    view.dtype = matrix.qnk_dtype;
    view.shape = matrix.shape;
    view.qnk_interleave_rows = matrix.qnk_interleave_rows;
    view.input_column_indices = matrix.input_column_indices;
    if (!matrix.quantized_data.empty())
    {
        view.mapped_data = std::shared_ptr<const uint8_t>(matrix.quantized_data.data(),
                                                          [](const uint8_t*) {});
        view.mapped_size = matrix.quantized_data.size();
    }
    else
    {
        view.mapped_data = matrix.mapped_data;
        view.mapped_size = matrix.mapped_size;
    }
    return view;
}

// --- QnkLinear_vulkan --------------------------------------------------------

uint64_t QnkLinear_vulkan::storage_bytes(const TensorData& matrix, uint64_t alignment) noexcept
{
    const bool mxfp4 = matrix.dtype == DType::MxFp4;
    if ((matrix.dtype != DType::Int4 && !is_qnk_dtype(matrix.dtype) && matrix.dtype != DType::BFloat16 && matrix.dtype != DType::Float32 && !mxfp4)
        || matrix.shape.size() != 2 || matrix.shape[0] == 0 || matrix.shape[1] == 0)
    {
        return 0;
    }

    alignment = std::max<uint64_t>(4, alignment);
    uint64_t raw = 0;
    if (mxfp4)
    {
        raw = qnk_mxfp4_native_size(matrix);
        if (raw == 0)
            return 0;
    }
    else
    {
        raw = qnk_projection_values(matrix).size();
    }

    if (matrix.mxfp4_file_storage)
    {
        const WeightStorage& file = *matrix.mxfp4_file_storage;
        if (mxfp4 || !is_qnk_dtype(matrix.dtype) || raw != 0
            || file.layout != WeightLayout::Separate || file.interleave_rows
            || file.blocks_path.empty() || file.blocks_size == 0
            || file.blocks_offset > std::numeric_limits<uint64_t>::max() - file.blocks_size
            || !file.scales_path.empty() || file.scales_offset != 0 || file.scales_size != 0
            || !file.secondary_scales_path.empty() || file.secondary_scales_offset != 0 || file.secondary_scales_size != 0
            || (file.secondary_blocks_size == 0
                    ? !file.secondary_blocks_path.empty() || file.secondary_blocks_offset != 0
                    : file.secondary_blocks_path.empty() || file.secondary_blocks_offset > std::numeric_limits<uint64_t>::max() - file.secondary_blocks_size)
            || file.blocks_size > std::numeric_limits<uint64_t>::max() - file.secondary_blocks_size)
        {
            return 0;
        }
        raw = qnk_storage_bytes(matrix.dtype, matrix.shape[0], matrix.shape[1]);
        if (raw != file.blocks_size + file.secondary_blocks_size)
            return 0;
    }
    else if (is_qnk_dtype(matrix.dtype)
             && raw != qnk_storage_bytes(matrix.dtype, matrix.shape[0], matrix.shape[1]))
    {
        return 0;
    }
    if (raw == 0)
        return 0;

    const uint64_t segments[] = {
        raw,
        static_cast<uint64_t>(matrix.shape[0]) * sizeof(float),
        static_cast<uint64_t>(matrix.quantization_scales.size()) * sizeof(float),
        matrix.quantization_zero_points.size(),
        static_cast<uint64_t>(matrix.quantization_group_indices.size()) * sizeof(uint32_t),
        static_cast<uint64_t>(matrix.input_column_indices.size()) * sizeof(uint32_t),
    };
    uint64_t total = 0;
    for (uint64_t bytes : segments)
    {
        const uint64_t padding = bytes % alignment == 0 ? 0 : alignment - bytes % alignment;
        if (bytes > std::numeric_limits<uint64_t>::max() - padding || total > std::numeric_limits<uint64_t>::max() - bytes - padding)
            return 0;
        total += bytes + padding;
    }
    return total;
}

uint64_t QnkLinear_vulkan::projection_storage_bytes(const TensorData& matrix, uint64_t alignment) noexcept
{
    const uint64_t native = storage_bytes(matrix, alignment);
    const DType dtype = qnk_storage_type(matrix.dtype);
    if (native == 0 || dtype == matrix.dtype)
        return native;

    alignment = std::max<uint64_t>(4, alignment);
    const uint64_t raw = qnk_storage_bytes(matrix.dtype, matrix.shape[0], matrix.shape[1]);
    const uint64_t packed = qnk_storage_bytes(dtype, matrix.shape[0], matrix.shape[1]);
    const uint64_t raw_aligned = raw + (alignment - raw % alignment) % alignment;
    const uint64_t packed_padding = (alignment - packed % alignment) % alignment;
    if (packed == 0 || packed > UINT64_MAX - packed_padding
        || native - raw_aligned > UINT64_MAX - packed - packed_padding)
    {
        return 0;
    }
    return native - raw_aligned + packed + packed_padding;
}

bool QnkLinear_vulkan::can_fuse(Span<const TensorData* const> matrices,
                                uint64_t alignment,
                                uint64_t storage_limit) noexcept
{
    if (matrices.empty() || !matrices.front())
        return false;

    const TensorData& first = *matrices.front();
    // Joining complete rows preserves the reduction order within each row.
    const bool dense = first.dtype == DType::BFloat16 || first.dtype == DType::Float32;
    const size_t elemsize = first.dtype == DType::Float32 ? sizeof(float) : sizeof(uint16_t);
    if (first.shape.size() != 2 || (!is_qnk_dtype(first.dtype) && !dense)
        || !check_input_columns(first))
    {
        return false;
    }
    if (dense && (first.shape[1] == 0 || first.shape[1] % 4 != 0))
        return false;

    uint64_t rows = 0;
    uint64_t bytes = 0;
    for (const TensorData* matrix : matrices)
    {
        if (!matrix || matrix->shape.size() != 2 || matrix->shape[1] != first.shape[1]
            || matrix->dtype != first.dtype
            || !matrix->quantization_scales.empty() || matrix->quantization_group_size != 0
            || !matrix->quantization_zero_points.empty() || !matrix->quantization_group_indices.empty()
            || matrix->input_column_indices != first.input_column_indices
            || (!dense && !qnk_shape_supported(matrix->dtype, matrix->shape[0], matrix->shape[1])))
        {
            return false;
        }

        rows += matrix->shape[0];
        const uint64_t size = dense ? qnk_projection_values(*matrix).size() : projection_storage_bytes(*matrix, alignment);
        if (!size || (dense && size / elemsize != static_cast<uint64_t>(matrix->shape[0]) * matrix->shape[1]))
            return false;
        bytes += size;
        if (rows > static_cast<uint64_t>(std::numeric_limits<int>::max() / 32)
            || bytes > std::min<uint64_t>(storage_limit, std::numeric_limits<int>::max()))
        {
            return false;
        }
    }
    return rows != 0;
}

std::shared_ptr<QnkLinear_vulkan> QnkLinear_vulkan::create_fused(Span<const TensorData* const> matrices,
                                                                 Span<const TensorData* const> biases,
                                                                 uint32_t vulkan_device_index,
                                                                 const VulkanRuntimePtr& vulkan_runtime,
                                                                 uint64_t optimization_flags,
                                                                 bool fp32_tile)
{
    if (matrices.empty() || !matrices.front() || matrices.size() != biases.size())
        return {};

    const auto context = VulkanContext::acquire(vulkan_device_index, vulkan_runtime, optimization_flags);
    if (!context)
        return {};

    const auto& device_info = context->device()->info;
    if (!can_fuse(matrices,
                  device_info.buffer_offset_alignment(),
                  device_info.physicalDeviceProperties().limits.maxStorageBufferRange))
    {
        return {};
    }

    size_t rows = 0;
    bool has_any_bias = false;
    for (size_t index = 0; index < matrices.size(); ++index)
    {
        if (!valid_bias(biases[index], matrices[index]->shape[0]))
            return {};
        has_any_bias = has_any_bias || biases[index] != nullptr;
        rows += matrices[index]->shape[0];
    }

    TensorData combined;
    combined.dtype = qnk_storage_type(matrices.front()->dtype);
    combined.shape = {0, matrices.front()->shape[1]};
    combined.input_column_indices = matrices.front()->input_column_indices;
    if (combined.dtype == DType::Float32)
        combined.float32_data.reserve(rows * combined.shape[1]);
    else if (combined.dtype == DType::BFloat16)
        combined.bfloat16_data.reserve(rows * combined.shape[1]);
    else
        combined.quantized_data.reserve(static_cast<size_t>(qnk_storage_bytes(combined.dtype, rows, combined.shape[1])));

    TensorData combined_bias;
    if (has_any_bias)
        combined_bias.float32_data.resize(rows, 0.0f);

    for (size_t index = 0; index < matrices.size(); ++index)
    {
        const TensorData& matrix = *matrices[index];
        if (combined.dtype == DType::Float32)
        {
            const auto values = matrix.float32_values();
            combined.float32_data.insert(combined.float32_data.end(), values.begin(), values.end());
        }
        else if (combined.dtype == DType::BFloat16)
        {
            const auto values = matrix.bfloat16_values();
            combined.bfloat16_data.insert(combined.bfloat16_data.end(), values.begin(), values.end());
        }
        else
        {
            TensorData prepared;
            const TensorData* storage = &matrix;
            if (qnk_storage_type(matrix.dtype) != matrix.dtype)
            {
                if (!qnk_unpack_q8(matrix, prepared))
                    return {};
                storage = &prepared;
            }
            const auto raw = storage->qnk_values();
            if (storage == &matrix
                && raw.size() != qnk_storage_bytes(storage->dtype, storage->shape[0], storage->shape[1]))
            {
                return {};
            }
            combined.quantized_data.insert(combined.quantized_data.end(), raw.begin(), raw.end());
        }

        const size_t offset = combined.shape[0];
        combined.shape[0] += matrix.shape[0];
        if (const TensorData* bias = biases[index])
            copy_bias_f32(*bias, combined_bias.float32_data.data() + offset);
    }

    if (has_any_bias)
    {
        combined_bias.dtype = DType::Float32;
        combined_bias.shape = {combined.shape[0]};
    }
    return create_with_allocator(combined,
                                 has_any_bias ? &combined_bias : nullptr,
                                 vulkan_device_index,
                                 nullptr,
                                 nullptr,
                                 vulkan_runtime,
                                 optimization_flags,
                                 1,
                                 nullptr,
                                 nullptr,
                                 true, fp32_tile);
}

std::shared_ptr<QnkLinear_vulkan> QnkLinear_vulkan::create(const TensorData& matrix,
                                                           const TensorData* bias,
                                                           uint32_t vulkan_device_index,
                                                           const VulkanRuntimePtr& vulkan_runtime,
                                                           uint64_t optimization_flags,
                                                           uint32_t input_group_count)
{
    if (qnk_storage_type(matrix.dtype) != matrix.dtype)
    {
        TensorData prepared;
        if (!qnk_unpack_q8(matrix, prepared))
            return {};
        auto result = create_with_allocator(prepared,
                                            bias,
                                            vulkan_device_index,
                                            nullptr,
                                            nullptr,
                                            vulkan_runtime,
                                            optimization_flags,
                                            input_group_count,
                                            nullptr,
                                            nullptr,
                                            true);
        if (result)
            result->d->dtype = matrix.dtype;
        return result;
    }

    return create_with_allocator(matrix,
                                 bias,
                                 vulkan_device_index,
                                 nullptr,
                                 nullptr,
                                 vulkan_runtime,
                                 optimization_flags,
                                 input_group_count,
                                 nullptr,
                                 nullptr,
                                 true);
}

std::shared_ptr<QnkLinear_vulkan> QnkLinear_vulkan::create_with_allocator(const TensorData& matrix,
                                                                          const TensorData* bias,
                                                                          uint32_t vulkan_device_index,
                                                                          ncnn::VkAllocator* weight_allocator,
                                                                          ncnn::VkAllocator* staging_allocator,
                                                                          const VulkanRuntimePtr& vulkan_runtime,
                                                                          uint64_t optimization_flags,
                                                                          uint32_t input_group_count,
                                                                          const TensorData* extra,
                                                                          VkWeightBatch* upload_batch,
                                                                          bool allow_decode_prefill,
                                                                          bool fp32_tile,
                                                                          const ncnn::VkMat* view)
{
    if (matrix.shape.size() != 2 || matrix.shape[0] == 0 || matrix.shape[1] == 0)
        return {};

    if (!matrix.input_column_indices.empty() && !check_input_columns(matrix))
        return {};

    const bool int4 = matrix.dtype == DType::Int4;
    if (int4 && matrix.quantization_group_size == 0)
        return {};

    const bool dense = matrix.dtype == DType::BFloat16 || matrix.dtype == DType::Float32;
    const bool mxfp4 = matrix.dtype == DType::MxFp4;
    const uint64_t mxfp4_size = mxfp4 ? qnk_mxfp4_native_size(matrix) : 0;
    const uint64_t rows = static_cast<uint64_t>(matrix.shape[0])
                          + (extra ? matrix.shape[0] : 0u);
    const Span<const uint8_t> raw_values = mxfp4 ? Span<const uint8_t>{}
                                                 : qnk_projection_values(matrix);
    const uint64_t first_size = int4    ? static_cast<uint64_t>(matrix.shape[0]) * (matrix.shape[1] / 2 + matrix.shape[1] % 2)
                                : dense ? static_cast<uint64_t>(matrix.shape[0]) * matrix.shape[1] * (matrix.dtype == DType::BFloat16 ? sizeof(uint16_t) : sizeof(float))
                                : mxfp4 ? mxfp4_size
                                        : qnk_storage_bytes(matrix.dtype, matrix.shape[0], matrix.shape[1]);
    const Span<const uint8_t> extra_values = extra && !mxfp4 ? qnk_projection_values(*extra)
                                                             : Span<const uint8_t>{};
    const uint64_t extra_size = extra ? first_size : 0;
    if (first_size == 0
        || (!view && !mxfp4 && first_size != raw_values.size())
        || (extra && (extra->dtype != matrix.dtype || extra->shape != matrix.shape || (!view && !mxfp4 && extra_size != extra_values.size())))
        || first_size > std::numeric_limits<uint64_t>::max() - extra_size)
    {
        return {};
    }

    const uint64_t expected_size = first_size + extra_size;
    if (expected_size > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        return {};

    const uint32_t output_columns = static_cast<uint32_t>(rows);
    const uint32_t input_columns = matrix.shape[1];
    if (!valid_bias(bias, output_columns))
        return {};

    auto owner = std::make_shared<Implementation>();
    std::shared_ptr<QnkLinear_vulkan> result(owner, &owner->op);
    if (upload_batch)
        upload_batch->retain_owner(result);

    Implementation& implementation = *owner;
    implementation.dtype = matrix.dtype;
    // A borrowed window can have a bias even without a host tensor.
    implementation.has_nonzero_bias = bias || view;
    implementation.input_columns = input_columns;
    implementation.input_group_count = input_group_count;
    implementation.output_columns = output_columns;
    implementation.block_count = int4 || dense ? 0 : input_columns / qnk_block_size(matrix.dtype);
    implementation.block_size = int4    ? input_columns / 2 + input_columns % 2
                                : dense ? input_columns * (matrix.dtype == DType::BFloat16 ? sizeof(uint16_t) : sizeof(float))
                                        : static_cast<uint32_t>(qnk_block_bytes(matrix.dtype));
    implementation.group_size = matrix.quantization_group_size;
    implementation.group_count = int4 ? input_columns / matrix.quantization_group_size + (input_columns % matrix.quantization_group_size != 0) : 0;
    implementation.optimization_flags = optimization_flags;
    implementation.vulkan_context = VulkanContext::acquire(vulkan_device_index,
                                                           vulkan_runtime,
                                                           optimization_flags);
    if (!implementation.vulkan_context)
        return {};

    if (qnk_uses_iq_grid(matrix.dtype) && !implementation.vulkan_context->has_iq_grids())
        return {};

    ncnn::VulkanDevice* device = implementation.vulkan_context->device();
    if (staging_allocator && staging_allocator->vkdev != device)
        return {};
    // qnk_projection binds the weights, bias, output, input and IQ grid
    // codebooks as five storage buffers.
    {
        const auto& limits = device->info.physicalDeviceProperties().limits;
        if (limits.maxPerStageDescriptorStorageBuffers < 5 || limits.maxDescriptorSetStorageBuffers < 5)
            return {};
    }

    implementation.option = make_vk_opt(*implementation.vulkan_context);
    implementation.option.use_cooperative_matrix = device->info.support_cooperative_matrix();

    const size_t raw_size = static_cast<size_t>(expected_size);
    const size_t bias_size = static_cast<size_t>(output_columns) * sizeof(float);
    const size_t storage_alignment = std::max<size_t>(4, device->info.buffer_offset_alignment());
    const auto aligned_segment = [storage_alignment](size_t bytes) -> size_t {
        const size_t remainder = bytes % storage_alignment;
        if (remainder == 0)
            return bytes;
        const size_t padding = storage_alignment - remainder;
        if (bytes > std::numeric_limits<size_t>::max() - padding)
            return 0;
        return bytes + padding;
    };
    const size_t raw_segment_size = aligned_segment(raw_size);
    const size_t bias_offset = raw_segment_size;
    const size_t bias_segment_size = aligned_segment(bias_size);
    if (raw_segment_size == 0
        || bias_segment_size == 0
        || raw_segment_size > std::numeric_limits<size_t>::max() - bias_segment_size)
    {
        return {};
    }

    uint64_t total_bytes = view ? raw_segment_size + bias_segment_size : storage_bytes(matrix, storage_alignment);
    if (extra && !view)
    {
        const uint64_t extra_bytes = storage_bytes(*extra, storage_alignment);
        if (extra_bytes == 0 || total_bytes > std::numeric_limits<uint64_t>::max() - extra_bytes)
            return {};
        total_bytes += extra_bytes;
    }
    if (total_bytes == 0
        || total_bytes > static_cast<uint64_t>(std::numeric_limits<int>::max())
        || static_cast<uint64_t>(raw_segment_size + bias_segment_size) > total_bytes
        || (extra
            && total_bytes > device->info.physicalDeviceProperties().limits.maxStorageBufferRange))
    {
        return {};
    }

    const size_t storage_size = static_cast<size_t>(total_bytes);
    implementation.device_size = storage_size;

    size_t metadata_offset = raw_segment_size + bias_segment_size;
    const auto segment_offset = [&](size_t bytes) -> uint32_t {
        if (bytes == 0)
            return 0;
        const uint32_t offset = static_cast<uint32_t>(metadata_offset);
        metadata_offset += aligned_segment(bytes);
        return offset;
    };
    implementation.scales_offset = segment_offset(matrix.quantization_scales.size() * sizeof(float));
    implementation.zeros_offset = segment_offset(matrix.quantization_zero_points.size());
    implementation.groups_offset = segment_offset(matrix.quantization_group_indices.size() * sizeof(uint32_t));
    implementation.columns_offset = segment_offset(matrix.input_column_indices.size() * sizeof(uint32_t));

    auto* independent_allocator = dynamic_cast<VkWeightAllocator*>(weight_allocator);
    Optional<VkWeightTransfer> transfer;
    ncnn::Mat combined;
    Span<uint8_t> packed_storage;
    std::vector<float> coop_bias;
    if (view)
    {
        if (view->empty() || view->buffer_offset() % storage_alignment || view->buffer_capacity() < storage_size
            || !is_qnk_dtype(matrix.dtype) || qnk_has_metadata(matrix) || upload_batch || bias)
            return {};
        implementation.storage = *view;
    }
    else
    {
        if (!weight_allocator)
        {
            implementation.weight_allocator.reset(new ncnn::VkWeightAllocator(device, storage_size));
            weight_allocator = implementation.weight_allocator.get();
        }
        if (!staging_allocator && !upload_batch)
        {
            implementation.weight_staging_allocator.reset(new ncnn::VkWeightStagingAllocator(device));
            staging_allocator = implementation.weight_staging_allocator.get();
        }

        if (upload_batch)
        {
            if (!independent_allocator)
                return {};
            packed_storage = upload_batch->prepare_storage(storage_size, independent_allocator);
        }
        else if (independent_allocator)
        {
            transfer.emplace(implementation.vulkan_context, staging_allocator);
            packed_storage = transfer->prepare_storage(storage_size, independent_allocator);
        }
        else
        {
            combined.create(static_cast<int>(storage_size), sizeof(uint8_t));
            if (!combined.empty())
                packed_storage = {static_cast<uint8_t*>(combined.data), storage_size};
        }
        if (packed_storage.size() != storage_size)
            return {};

        std::memset(packed_storage.data() + raw_size, 0, storage_size - raw_size);
        if (mxfp4)
        {
            if (!pack_gguf_mxfp4({matrix.mxfp4_blocks.data(), matrix.mxfp4_blocks.size()},
                                 {matrix.mxfp4_scales.data(), matrix.mxfp4_scales.size()},
                                 {packed_storage.data(), static_cast<size_t>(first_size)}))
            {
                return {};
            }
        }
        else if (matrix.dtype != DType::Q8_0)
        {
            std::memcpy(packed_storage.data(), raw_values.data(), static_cast<size_t>(first_size));
        }

        if (extra)
        {
            if (mxfp4)
            {
                if (!pack_gguf_mxfp4({extra->mxfp4_blocks.data(), extra->mxfp4_blocks.size()},
                                     {extra->mxfp4_scales.data(), extra->mxfp4_scales.size()},
                                     {packed_storage.data() + first_size, static_cast<size_t>(extra_size)}))
                {
                    return {};
                }
            }
            else
            {
                std::memcpy(packed_storage.data() + first_size,
                            extra_values.data(),
                            static_cast<size_t>(extra_size));
            }
        }

        if (bias)
        {
            float* bias_values = reinterpret_cast<float*>(packed_storage.data() + bias_offset);
            if (matrix.dtype == DType::BFloat16)
            {
                // Keep an FP32 host copy for cooperative Gemm and nonzero bias detection
                // without reading back from write-combined staging storage.
                coop_bias.resize(output_columns);
                copy_bias_f32(*bias, coop_bias.data());
                std::memcpy(bias_values, coop_bias.data(), bias_size);
            }
            else
            {
                copy_bias_f32(*bias, bias_values);
            }
        }

        const auto copy_metadata = [&](uint32_t offset, const void* data, size_t bytes) {
            if (bytes != 0)
                std::memcpy(packed_storage.data() + offset, data, bytes);
        };
        copy_metadata(implementation.scales_offset, matrix.quantization_scales.data(), matrix.quantization_scales.size() * sizeof(float));
        copy_metadata(implementation.zeros_offset, matrix.quantization_zero_points.data(), matrix.quantization_zero_points.size());
        copy_metadata(implementation.groups_offset, matrix.quantization_group_indices.data(), matrix.quantization_group_indices.size() * sizeof(uint32_t));
        copy_metadata(implementation.columns_offset, matrix.input_column_indices.data(), matrix.input_column_indices.size() * sizeof(uint32_t));
    }

    // The matrix decoder checks eight-column runs in a permuted input.
    // Decode can share those runs. Prefill stages only plain input rows.
    const DType type = matrix.dtype;
    const uint32_t decode_type = qnk_decode_type(matrix);
    const bool pair = input_group_count == 1 && output_columns % 2 == 0 && input_columns % 4 == 0;
    const bool plain = pair && !implementation.columns_offset;
    const bool k456 = type == DType::Q4K || type == DType::Q5K || type == DType::Q6K;
    const bool iq_type = type == DType::IQ2S || type == DType::IQ3XXS || type == DType::IQ3S;
    const bool fp4 = type == DType::NvFp4 || type == DType::MxFp4;
    const bool k23 = type == DType::Q2K || type == DType::Q3K;
    const bool low_bit = fp4 || iq_type || k23;
    // Fused projections can retain the original 32-value blocks.
    const bool q45 = type == DType::Q4_0 || type == DType::Q4_1 || type == DType::IQ4NL
                     || type == DType::Q5_0 || type == DType::Q5_1;
    const bool packed = type == DType::Q1_0 || type == DType::Q2_0 || type == DType::TQ1_0 || type == DType::TQ2_0;
    const bool int4_128 = int4 && implementation.group_size == 128 && !implementation.groups_offset;
    const bool q8 = type == DType::Q8_0;
    const bool full = input_columns % 256 == 0;
    const bool panel = full ? low_bit || qnk_uses_iq_grid(type) || q45 || packed || int4_128
                            : q8 && input_columns >= 256;
    // Keep more independent subgroups for projections that narrow the input.
    const bool expand = output_columns >= input_columns;
    const bool pair_low = k23 ? expand : q45 && (expand || type != DType::Q4_0);
    // A single column per subgroup is faster for the five-trit decoder.
    const bool short_pair = panel && (int4_128 || (packed && type != DType::TQ1_0));
    const bool pair32 = (fp4 || pair_low || short_pair) && implementation.option.use_subgroup_ops
                        && device->info.vendor_id() == 0x10de && supports_subgroup_32(device->info, 128);
    // Q8_0 decode pairs output columns only for complete 256-value panels.
    implementation.pair_cols = k456 ? pair && decode_type : plain && (iq_type || pair32 || (q8 && full));
    const bool prefill_pair = plain && (k456 || low_bit || q8 || type == DType::Q8K);
    const bool iq = implementation.pair_cols && iq_type;
    // Keep four-row tiles when each core would otherwise get fewer than four groups.
    if (iq && device->info.subgroup_size() == 32
        && (output_columns + 7u) / 8u < implementation.vulkan_context->device_parallelism() * 4u)
        implementation.tile_min_rows = 17;

    Mutex& command_mutex = implementation.vulkan_context->command_mutex();
    command_mutex.lock();
    try
    {
        for (int i = 0; i < 3; ++i)
        {
            const bool paired = i == 0 ? implementation.pair_cols : prefill_pair;
            auto& pipe = implementation.projection[i];
            if (i == 2 && plain && panel)
            {
                // A Q8 pair needs two complete blocks.
                const bool wide = k23 || q45 || packed || int4_128 || (q8 && input_columns % 64 == 0);
                if (create_qnk_projection(implementation.vulkan_context, implementation.option, type,
                                          1, wide ? 16 : 8, false, QnkDense, pipe))
                {
                    const uint32_t threads = pipe->local_size_x();
                    implementation.tile_rows[i] = threads / 32u;
                    implementation.tile_cols[i] = threads / 16u;
                    continue;
                }
            }
            if (!create_qnk_projection(implementation.vulkan_context, implementation.option, type, paired,
                                       implementation.tile_rows[i], implementation.columns_offset != 0, QnkPlain, pipe))
                break;
            implementation.tile_cols[i] = paired ? 8 : 4;
        }
        if (implementation.projection[2])
        {
            if (allow_decode_prefill && decode_type
                && has_flag(implementation.optimization_flags, OptimizationVulkanDenseDecodeF16)
                && implementation.input_group_count == 1 && implementation.groups_offset == 0
                && implementation.input_columns % 256u == 0u
                && implementation.block_size != 0u)
            {
                if (create_f16_cm2_gemm(implementation.vulkan_context, implementation.option,
                                        implementation.gemm_f16))
                {
                    (void)create_matrix_decode_pipeline(implementation.vulkan_context, implementation.option,
                                                        decode_type, implementation.columns_offset != 0,
                                                        implementation.decode_matrix_f16_pipeline);
                }
            }
            const bool plain_blocks = input_group_count == 1 && matrix.quantization_scales.empty()
                                      && matrix.quantization_zero_points.empty()
                                      && matrix.quantization_group_indices.empty() && !matrix.quantization_group_size;
            const int format = qnk_prefill_type(matrix.dtype);
            if (format >= 0 && plain_blocks && allow_decode_prefill && !fp32_tile
                && !implementation.decode_matrix_f16_pipeline && device->info.support_fp16_arithmetic()
                && has_flag(implementation.optimization_flags, OptimizationVulkanDenseDecodeF16)
                && input_columns % 256 == 0 && output_columns % 2 == 0
                && (!implementation.columns_offset || decode_type))
            {
                // Reuse the bank decoder without materializing an FP16 matrix.
                const auto& ctx = implementation.vulkan_context;
                ncnn::vk_specialization_type spec[1] = {};
                spec[0].u32 = static_cast<uint32_t>(format);
                // Bank variants always include a nonzero workgroup size in the high bits.
                const bool permuted = implementation.columns_offset != 0;
                const uint64_t key = spec[0].u32 | (permuted ? 8u : 0u);
                const uint32_t words = permuted ? 2 : 1;
                if (supports_workgroup(device->info, 128, qnk_prefill_shared_bytes(64, words)))
                    (void)create_pipeline_prefixed(ctx, qnk_expert_gemm_shader, sizeof(qnk_expert_gemm_shader) - 1,
                                                   permuted ? "#define NCNN_QNK_PERMUTED\n" : "#define NCNN_QNK_DENSE\n",
                                                   implementation.option, key, 128,
                                                   implementation.block_gemm, spec);
                if (((output_columns + 63) / 64 < ctx->device_parallelism() || !implementation.block_gemm)
                    && supports_workgroup(device->info, 128, qnk_prefill_shared_bytes(32, words)))
                    (void)create_pipeline_prefixed(ctx, qnk_expert_gemm_shader, sizeof(qnk_expert_gemm_shader) - 1,
                                                   permuted ? "#define NCNN_QNK_PERMUTED\n#define BN 32u\n#define WN 16u\n"
                                                            : "#define NCNN_QNK_DENSE\n#define BN 32u\n#define WN 16u\n",
                                                   implementation.option, key + 4, 128, implementation.block_gemm_small, spec);
                // Below one 64x32 tile per compute unit the row kernel is faster.
                implementation.block_min_outputs = static_cast<uint64_t>(ctx->device_parallelism()) * 64 * 32;
            }
            if (matrix.dtype == DType::Q8_0 && decode_type && plain_blocks && input_columns % 32 == 0)
            {
                const std::vector<uint32_t>& map = matrix.input_column_indices;

                const auto& ctx = implementation.vulkan_context;
                const auto& opt = implementation.option;
                const bool long_row = input_columns >= 2048 && input_columns % 512 == 0;
                const bool split = long_row && map.empty() && output_columns <= q8_split_limit(*ctx);
                const bool nvidia = device->info.vendor_id() == 0x10de;
                if (input_columns % 128 == 0 && (map.empty() || !extra))
                {
                    // The four injection columns keep the scalar accumulation order.
                    const bool tail = map.empty() && output_columns <= 512 && output_columns % 64 == 4;
                    const bool dense_tile = output_columns >= 2048 && output_columns % 64 == 0;
                    const bool compact = input_columns == 256 && dense_tile && map.empty();
                    if (nvidia && (long_row || compact) && !view && !extra && !bias && !fp32_tile && allow_decode_prefill
                        && device->info.support_fp16_arithmetic()
                        && ((tail && supports_workgroup(device->info, 128, 2 * 128 * 17 * 4))
                            || (dense_tile && has_flag(optimization_flags, OptimizationVulkanDenseDecodeF16)
                                && supports_cm16(device->info, VK_COMPONENT_TYPE_FLOAT16_KHR, 28672))))
                    {
                        ncnn::Option gemm = opt;
                        gemm.use_cooperative_matrix = !tail;
                        gemm.use_subgroup_ops = !tail;
                        const char* mm = tail          ? "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_TAIL\n"
                                         : map.empty() ? "#define NCNN_Q8_PLANAR\n"
                                                       : "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_MAPPED\n";
                        const bool scales = input_columns == 2048 && map.empty()
                                            && (device->info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
                        const char* mv = compact       ? "#define NCNN_Q8_PLANAR\n"
                                         : scales      ? "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_WIDE\n#define NCNN_Q8_SCALES\n"
                                         : map.empty() ? "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_WIDE\n"
                                                       : "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_PERMUTED\n";
                        const int mv_key = compact ? 8 : scales    ? 15
                                                     : map.empty() ? 14
                                                                   : 9;
                        const int mm_key = tail ? 66 : (map.empty() ? 131 : 132);
                        // Publish the packed layout only when every consumer is ready.
                        if (create_pipeline_prefixed(ctx, ggml_q8_0_matmul_shader, sizeof(ggml_q8_0_matmul_shader) - 1,
                                                     mm, gemm, mm_key, 128, implementation.block_gemm, {}, tail ? 0 : 32)
                            && create_decode_pipeline(ctx, opt, qnk_decode_q8_shader, sizeof(qnk_decode_q8_shader) - 1,
                                                      implementation.decode_pipe, mv, mv_key)
                            && (!split || create_decode_pipeline(ctx, opt, qnk_decode_q8_shader, sizeof(qnk_decode_q8_shader) - 1, implementation.q8_split_pipe, "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_SPLIT\n", 10)))
                        {
                            implementation.block_size = 32;
                            implementation.wide_tail = tail;
                            // Reuse the small tile when a short prompt cannot fill the device.
                            if (tail && (output_columns + 63) / 64 < ctx->device_parallelism())
                                (void)create_pipeline_prefixed(ctx, ggml_q8_0_matmul_shader, sizeof(ggml_q8_0_matmul_shader) - 1,
                                                               "#define NCNN_Q8_PLANAR\n#define NCNN_Q8_TAIL\n#define BM 32u\n#define WM 16u\n",
                                                               gemm, 34, 128, implementation.block_gemm_small);
                        }
                        else
                        {
                            implementation.block_gemm.reset();
                            implementation.decode_pipe.reset();
                            implementation.q8_split_pipe.reset();
                        }
                    }
                    if (implementation.block_size != 32)
                    {
                        const bool wide = map.empty() && input_columns % 512 == 0 && output_columns > q8_split_limit(*ctx) && nvidia;
                        const char* defines = wide ? "#define NCNN_Q8_WIDE\n" : map.empty() ? nullptr
                                                                                            : "#define NCNN_Q8_PERMUTED\n";
                        (void)create_decode_pipeline(ctx, opt, qnk_decode_q8_shader, sizeof(qnk_decode_q8_shader) - 1,
                                                     implementation.decode_pipe, defines, wide ? 6 : 1);
                        if (split)
                            (void)create_decode_pipeline(ctx, opt, qnk_decode_q8_shader, sizeof(qnk_decode_q8_shader) - 1,
                                                         implementation.q8_split_pipe, "#define NCNN_Q8_SPLIT\n", 2);
                    }
                }
                const bool compatible = !extra
                                        || (extra->dtype == matrix.dtype && extra->shape == matrix.shape
                                            && extra->input_column_indices == map
                                            && extra->quantization_scales.empty() && extra->quantization_zero_points.empty()
                                            && extra->quantization_group_indices.empty() && !extra->quantization_group_size);
                if (!implementation.block_gemm && !bias && compatible && !fp32_tile && device->info.support_fp16_arithmetic())
                {
                    if (allow_decode_prefill && has_flag(implementation.optimization_flags, OptimizationVulkanDenseDecodeF16)
                        && output_columns > 512 && supports_cm16(device->info, VK_COMPONENT_TYPE_FLOAT16_KHR, 12288))
                    {
                        ncnn::Option cm = opt;
                        cm.use_cooperative_matrix = true;
                        cm.use_subgroup_ops = true;
                        const bool dual = supports_workgroup(device->info, 128, 20480);
                        const bool aligned = dual && input_columns % 64 == 0 && output_columns % 64 == 0;
                        const bool mapped = aligned && !map.empty();
                        const char* defines = mapped    ? "#define NCNN_Q8_CM\n#define NCNN_Q8_DUAL\n#define NCNN_Q8_ALIGNED\n#define NCNN_Q8_MAPPED\n"
                                              : aligned ? "#define NCNN_Q8_CM\n#define NCNN_Q8_DUAL\n#define NCNN_Q8_ALIGNED\n"
                                              : dual    ? "#define NCNN_Q8_CM\n#define NCNN_Q8_DUAL\n"
                                                        : "#define NCNN_Q8_CM\n";
                        (void)create_pipeline_prefixed(ctx, ggml_q8_0_matmul_shader, sizeof(ggml_q8_0_matmul_shader) - 1,
                                                       defines, cm, mapped ? 130 : aligned ? 129
                                                                                           : 128,
                                                       128, implementation.block_gemm, {}, 32);
                    }
                    // The scalar fallback uses logical warps and workgroup barriers.
                    ncnn::Option gemm_opt = opt;
                    gemm_opt.use_subgroup_ops = false;
                    // Keep the four injection columns in the last workgroup of either grid.
                    const bool tail = output_columns % 32 == 4 && input_columns % 64 == 0 && map.empty()
                                      && supports_workgroup(device->info, 128, 2 * 96 * 17 * 4);
                    if (tail && !implementation.block_gemm && output_columns % 64 == 4 && output_columns <= 512
                        && device->info.vendor_id() == 0x10de && supports_workgroup(device->info, 128, 2 * 128 * 17 * 4))
                    {
                        implementation.wide_tail = create_pipeline_prefixed(ctx, ggml_q8_0_matmul_shader, sizeof(ggml_q8_0_matmul_shader) - 1,
                                                                            "#define NCNN_Q8_TAIL\n", gemm_opt, 65, 128,
                                                                            implementation.block_gemm);
                    }
                    if (!implementation.block_gemm && supports_workgroup(device->info, 128, 128 * 17 * 4))
                        (void)create_pipeline(ctx, ggml_q8_0_matmul_shader, sizeof(ggml_q8_0_matmul_shader) - 1,
                                              gemm_opt, 0, 64, 128, implementation.block_gemm);
                    if ((output_columns <= 512 || (output_columns + 63) / 64 < ctx->device_parallelism()
                         || !implementation.block_gemm)
                        && supports_workgroup(device->info, 128, 96 * 17 * 4))
                    {
                        const char* defines = tail ? "#define NCNN_Q8_TAIL\n#define BM 32u\n#define WM 16u\n"
                                                   : "#define BM 32u\n#define WM 16u\n";
                        (void)create_pipeline_prefixed(ctx, ggml_q8_0_matmul_shader, sizeof(ggml_q8_0_matmul_shader) - 1,
                                                       defines, gemm_opt, tail ? 33 : 32, 128, implementation.block_gemm_small);
                    }
                }
            }
            if (matrix.dtype == DType::BFloat16 && implementation.columns_offset == 0
                && implementation.input_group_count == 1 && implementation.block_count == 0
                && implementation.input_columns % 128u == 0u)
            {
                (void)create_decode_pipeline(implementation.vulkan_context, implementation.option,
                                             qnk_decode_bf16_shader,
                                             static_cast<int>(sizeof(qnk_decode_bf16_shader) - 1),
                                             implementation.decode_pipe);
            }
            if (matrix.dtype == DType::BFloat16)
            {
                implementation.has_nonzero_bias = view != nullptr;
                for (float value : coop_bias)
                {
                    if (value != 0.0f)
                    {
                        implementation.has_nonzero_bias = true;
                        break;
                    }
                }
                const bool plain_bf16 = activation_variant(implementation.option) == 0
                                        && implementation.block_count == 0
                                        && implementation.input_group_count == 1
                                        && implementation.columns_offset == 0
                                        && implementation.block_size == static_cast<uint64_t>(implementation.input_columns) * sizeof(uint16_t);
                if (plain_bf16 && !fp32_tile)
                {
                    implementation.cm2_ok = create_cm2_gemm(implementation.vulkan_context, implementation.option,
                                                            implementation.gemm_cm2);
                    if (implementation.cm2_ok)
                    {
                        implementation.cm2_bf16_ok = create_cm2_gemm(implementation.vulkan_context, implementation.option,
                                                                     implementation.gemm_cm2_bf16, true);
                    }
                }
                (void)create_tile_gemm(implementation.vulkan_context, implementation.option, implementation.tile_gemm, fp32_tile);
                // Plain BF16 rows are the only layout ncnn's Gemm can pack as-is.
                if (!fp32_tile && !implementation.cm2_ok && implementation.block_count == 0 && implementation.input_group_count == 1
                    && implementation.block_size == static_cast<uint64_t>(implementation.input_columns) * sizeof(uint16_t))
                {
                    (void)create_coop_gemm(implementation.vulkan_context, implementation.option,
                                           implementation.input_columns, implementation.output_columns,
                                           matrix.bfloat16_values(),
                                           Span<const float>(coop_bias),
                                           implementation.coop_gemm,
                                           implementation.coop_opt);
                }
            }
        }
    }
    catch (...)
    {
        command_mutex.unlock();
        throw;
    }
    command_mutex.unlock();
    if (!implementation.projection[2])
        return {};

    const uint32_t columns_per_group = implementation.tile_cols[0];
    if ((output_columns + columns_per_group - 1u) / columns_per_group
        > static_cast<uint32_t>(std::numeric_limits<int>::max()) / implementation.projection[0]->local_size_x())
        return {};

    if (!view)
    {
        if (matrix.dtype == DType::Q8_0)
        {
            // Put the original 32-byte codes first, then the FP16 scales.
            // Both planes fit the same allocation as the GGUF blocks.
            uint8_t* dst = packed_storage.data();
            if (implementation.block_size == 32)
            {
                uint8_t* scales = dst + static_cast<size_t>(input_columns) * output_columns;
                for (size_t i = 0; i < raw_size / 34; ++i)
                {
                    std::memcpy(dst + 32 * i, raw_values.data() + 34 * i + 2, 32);
                    std::memcpy(scales + 2 * i, raw_values.data() + 34 * i, 2);
                }
            }
            else
                std::memcpy(dst, raw_values.data(), static_cast<size_t>(first_size));
        }

        bool uploaded = false;
        if (upload_batch)
        {
            uploaded = upload_batch->record_prepared_storage(implementation.storage, weight_allocator);
        }
        else if (transfer)
        {
            uploaded = transfer->record_prepared_storage(implementation.storage, independent_allocator)
                       && transfer->submit_and_wait();
        }
        else
        {
            ncnn::Option upload_option = implementation.option;
            upload_option.blob_vkallocator = weight_allocator;
            upload_option.workspace_vkallocator = weight_allocator;
            upload_option.staging_vkallocator = staging_allocator;
            command_mutex.lock();
            try
            {
                ncnn::VkTransfer command(device);
                command.record_upload(combined, implementation.storage, upload_option);
                uploaded = !implementation.storage.empty() && command.submit_and_wait() == 0;
            }
            catch (...)
            {
                command_mutex.unlock();
                throw;
            }
            command_mutex.unlock();
        }
        transfer.reset();
        implementation.weight_staging_allocator.reset();
        if (!uploaded)
            return {};
    }

    // Weights, bias and optional column metadata share one read-only allocation.
    const auto storage_view = [&implementation](size_t offset, size_t bytes) {
        ncnn::VkMat view = implementation.storage;
        view.dims = 1;
        view.w = static_cast<int>(bytes);
        view.h = 1;
        view.d = 1;
        view.c = 1;
        view.elemsize = sizeof(uint8_t);
        view.elempack = 1;
        view.cstep = bytes;
#if NCNN_BATCH
        view.n = 1;
        view.nstep = bytes;
#endif
        view.offset += offset;
        return view;
    };
    implementation.quantized = storage_view(0, storage_size);
    implementation.bias = storage_view(bias_offset, bias_size);

    // Bank views can start inside an allocation. The entire weight and bias
    // window must remain addressable while the selected experts are pinned.
    const auto& storage = implementation.storage;
    const bool valid_view = !storage.empty() && !implementation.group_size && input_columns % qnk_block_elements == 0
                            && storage.buffer_offset() % storage_alignment == 0 && storage_size <= storage.buffer_capacity()
                            && storage.offset <= storage.data->capacity
                            && storage.buffer_capacity() <= storage.data->capacity - storage.offset;
    const bool k_type = qnk_prefill_type(matrix.dtype) >= 0;
    const bool native = !allow_decode_prefill && k_type && input_group_count == 1 && !qnk_has_metadata(matrix);
    implementation.indexed = valid_view && (iq || native) && output_columns % 8 == 0
                             && output_columns / columns_per_group <= device->info.max_workgroup_count_x();

    // Grouped decode binds weights and bias together. Validate this fixed
    // layout once so a route only has to match the first expert's shape and type.
    const uint32_t groups = (output_columns + 3u) / 4u;
    implementation.grouped = valid_view && (iq_type || k_type) && input_group_count == 1 && !implementation.columns_offset
                             && (!extra || extra->dtype == matrix.dtype) && bias_size % storage_alignment == 0
                             && groups <= device->info.max_workgroup_count_x()
                             && groups <= static_cast<uint32_t>(std::numeric_limits<int>::max()) / 128u;

    if (implementation.columns_offset != 0)
        implementation.columns = storage_view(implementation.columns_offset,
                                              matrix.input_column_indices.size() * sizeof(uint32_t));
    return result;
}

bool QnkLinear_vulkan::record_forward(const ncnn::VkMat& input, ncnn::VkMat& output,
                                      ncnn::VkCompute& command) const
{
    output.create(static_cast<int>(d->output_columns), input.h, sizeof(float), d->vulkan_context->blob_allocator());
    if (output.empty())
        return false;
    record(input, output, command);
    return true;
}

bool QnkLinear_vulkan::use_cm2() const noexcept
{
    return d->cm2_ok;
}

void QnkLinear_vulkan::record(const ncnn::VkMat& input, ncnn::VkMat& output, ncnn::VkCompute& command,
                              uint32_t offset, const ncnn::VkMat* res, bool* res_fused, bool bf16_out) const
{
    if (res_fused)
        *res_fused = false;

    const Implementation& op = *d;
    const uint32_t stride = static_cast<uint32_t>(output.w);
    const uint32_t rows = input.dims == 1 ? 1u : static_cast<uint32_t>(input.h);

    const bool add = res && rows == 1 && !res->empty() && res->elempack == 1 && res->elemsize == sizeof(float)
                     && res->w == output.w && (res->dims == 1 || res->h == 1);
    if (rows == 1 && op.decode_pipe && input.elemsize == sizeof(float)
        && input.elempack == 1 && input.w == static_cast<int>(op.input_columns)
        && output.elemsize == sizeof(float) && output.elempack == 1
        && offset <= stride && op.output_columns <= stride - offset)
    {
        const bool split = op.q8_split_pipe && (!res || res->empty());
        const uint32_t groups = !split           ? (op.output_columns + 3u) / 4u
                                : op.split_count ? op.split_count + (op.output_columns - op.split_count + 3) / 4
                                                 : op.output_columns;
        if ((split || offset == 0) && groups <= op.vulkan_context->device()->info.max_workgroup_count_x())
        {
            ncnn::vk_constant_type constants[4];
            constants[0].u32 = op.input_columns;
            constants[1].u32 = op.output_columns;
            const bool mixed = split && op.split_count;
            constants[2].u32 = mixed ? op.split_first : offset;
            constants[3].u32 = mixed ? op.split_count : add;
            if (split)
                record_dispatch(command, op.q8_split_pipe,
                                {input, op.quantized, op.bias, output},
                                {1, 1, 1, 0}, constants, groups);
            else if (op.columns_offset)
                record_dispatch(command, op.decode_pipe,
                                {input, op.quantized, op.bias, output, add ? *res : op.bias, op.columns},
                                {1, 1, 1, 0, 1, 1}, constants, groups);
            else
                record_dispatch(command, op.decode_pipe,
                                {input, op.quantized, op.bias, output, add ? *res : op.bias},
                                {1, 1, 1, 0, 1}, constants, groups);
            if (res_fused)
                *res_fused = add;
            return;
        }
    }

    // The caller adds the residual when the projection leaves res_fused false.
    if (rows >= 64u && (op.block_gemm || op.block_gemm_small) && !bf16_out
        && static_cast<uint64_t>(rows) * op.output_columns >= op.block_min_outputs
        && input.dims == 2 && input.elemsize == sizeof(float) && input.elempack == 1
        && input.w == static_cast<int>(op.input_columns)
        && static_cast<uint64_t>(input.cstep) == static_cast<uint64_t>(input.w) * static_cast<uint64_t>(input.h)
        && (input.offset & 15u) == 0u
        && output.dims == 2 && output.elemsize == sizeof(float) && output.elempack == 1
        && output.h == static_cast<int>(rows)
        && offset <= stride && op.output_columns <= stride - offset)
    {
        ncnn::vk_constant_type constants[8];
        constants[0].u32 = op.output_columns;
        constants[1].u32 = rows;
        constants[2].u32 = op.input_columns;
        constants[3].u32 = op.input_columns;
        constants[4].u32 = op.input_columns;
        constants[5].u32 = stride;
        constants[6].u32 = offset;
        constants[7].u32 = op.columns_offset / sizeof(uint32_t);
        const bool q8 = qnk_storage_type(op.dtype) == DType::Q8_0;
        const uint32_t n_tiles = q8 && op.block_size == 32 && !op.wide_tail ? (rows + 127u) / 128u : (rows + 63u) / 64u;
        const uint32_t m_tiles = (op.output_columns + 63u) / 64u;
        // Use the smaller FP32 tile when it saves a half tile and the
        // 64-column grid would spend at least one eighth on padding.
        const uint32_t padding = m_tiles * 64u - op.output_columns;
        const bool narrow = q8 && !op.wide_tail && op.output_columns <= 512 && padding >= 32u && padding >= m_tiles * 8u;
        const bool small = op.block_gemm_small
                           && (!op.block_gemm || narrow
                               || static_cast<uint64_t>(n_tiles) * m_tiles < op.vulkan_context->device_parallelism());
        // The small planar Q8 kernel halves both tile dimensions.
        const bool short_tile = small && (!q8 || (op.wide_tail && op.block_size == 32));
        record_dispatch(command, small ? op.block_gemm_small : op.block_gemm,
                        {op.quantized, input, output, q8 && op.columns_offset ? op.columns : op.bias},
                        {1, 1, 0, 1}, constants,
                        small && q8 ? (op.output_columns + 31u) / 32u : m_tiles,
                        short_tile ? (rows + 31u) / 32u : n_tiles);
        return;
    }
    // Decode rows into the shared F16 scratch and consume each chunk in command order.
    if (rows >= 64u && !bf16_out && op.decode_matrix_f16_pipeline
        && input.elemsize == sizeof(float) && output.elemsize == sizeof(float)
        && output.elempack == 1 && op.output_columns <= 65535u)
    {
        const uint64_t chunk_capacity = op.vulkan_context->bf16_weight_scratch_capacity() / sizeof(uint16_t) / op.input_columns;
        const uint32_t rows_per_chunk = static_cast<uint32_t>(std::min<uint64_t>(op.output_columns, chunk_capacity));
        bool decoded_ok = rows_per_chunk != 0;
        for (uint32_t chunk_start = 0; decoded_ok && chunk_start < op.output_columns;
             chunk_start += rows_per_chunk)
        {
            const uint32_t chunk_rows = std::min(rows_per_chunk, op.output_columns - chunk_start);
            const uint64_t chunk_bytes = static_cast<uint64_t>(chunk_rows) * op.input_columns
                                         * sizeof(uint16_t);
            ncnn::VkMat decoded = op.vulkan_context->bf16_weight_scratch(chunk_bytes);
            if (decoded.empty())
            {
                decoded_ok = false;
                break;
            }
            ncnn::vk_constant_type constants[6];
            constants[0].u32 = op.input_columns;
            constants[1].u32 = op.output_columns;
            constants[2].u32 = op.block_count;
            constants[3].u32 = op.block_size;
            constants[4].u32 = chunk_start;
            constants[5].u32 = op.columns_offset;
            record_dispatch(command, op.decode_matrix_f16_pipeline,
                            {op.quantized, decoded}, {1, 0}, constants,
                            (op.input_columns / 256u + 3u) / 4u, chunk_rows);

            // Each chunk reads its slice of the f32 bias segment.
            ncnn::VkMat chunk_bias = op.bias;
            chunk_bias.offset += static_cast<size_t>(chunk_start) * sizeof(float);
            const TileShape shape{rows, op.input_columns, chunk_rows, stride, offset + chunk_start, 1};
            if (!record_cm2_gemm(op.gemm_f16, input, decoded, chunk_bias, true,
                                 output, shape, op.vulkan_context.get(), command, res, res_fused))
            {
                decoded_ok = false;
                break;
            }
        }
        if (decoded_ok)
            return;
        // A failed chunk leaves the output partially written; the scalar path
        // below overwrites it completely.
        if (res_fused)
            *res_fused = false;
    }
    if (rows >= 8u && op.cm2_ok && !op.decode_matrix_f16_pipeline
        && (!bf16_out || (op.cm2_bf16_ok && output.elemsize == sizeof(uint16_t))))
    {
        const TileShape shape{rows, op.input_columns, op.output_columns, stride, offset, 1};
        const auto& pipes = bf16_out ? op.gemm_cm2_bf16 : op.gemm_cm2;
        if (record_cm2_gemm(pipes, input, op.quantized, op.bias, op.has_nonzero_bias, output,
                            shape, op.vulkan_context.get(), command, res, res_fused, bf16_out))
            return;
    }

    if (rows >= 32 && op.coop_gemm && op.block_count == 0
        && op.input_group_count == 1 && offset == 0
        && output.elemsize == sizeof(float) && output.elempack == 1
        && stride == op.output_columns
        && input.elemsize == sizeof(float) && input.elempack == 1
        && input.dims == 2)
    {
        const auto& gemm_option = op.coop_opt;
        ncnn::VulkanDevice* device = op.vulkan_context->device();
        ncnn::VkMat input_fp16;
        std::vector<ncnn::VkMat> tops(1);
        ncnn::VkMat projected;
        device->convert_packing(input, input_fp16, 1, 2, command, gemm_option);
        if (!input_fp16.empty()
            && op.coop_gemm->forward({input_fp16}, tops, command, gemm_option) == 0
            && !tops[0].empty())
        {
            device->convert_packing(tops[0], projected, 1, 1, command, gemm_option);
            if (!projected.empty())
            {
                output = projected;
                return;
            }
        }
    }

    if (rows >= 8 && (op.tile_gemm[0].pipeline || op.tile_gemm[1].pipeline)
        && activation_variant(op.option) == 0
        && op.block_count == 0
        && op.block_size == static_cast<uint64_t>(op.input_columns) * sizeof(uint16_t))
    {
        const TileShape shape{rows, op.input_columns, op.output_columns, stride, offset, op.input_group_count};
        if (record_tile_gemm(op.tile_gemm, input, op.quantized,
                             op.bias, ncnn::VkMat(), ncnn::VkMat(), output, shape, command))
        {
            return;
        }
    }

    ncnn::vk_constant_type constants[14];
    constants[0].u32 = op.input_columns;
    constants[1].u32 = op.output_columns;
    constants[2].u32 = op.block_count;
    constants[3].u32 = rows;
    constants[4].u32 = op.block_size;
    constants[5].u32 = op.group_size;
    constants[6].u32 = op.group_count;
    constants[7].u32 = op.scales_offset;
    constants[8].u32 = op.zeros_offset;
    constants[9].u32 = op.groups_offset;
    constants[10].u32 = op.columns_offset;
    constants[11].u32 = stride;
    constants[12].u32 = offset;
    constants[13].u32 = op.input_group_count;

    const int index = rows == 1 ? 0 : (rows < op.tile_min_rows ? 1 : 2);
    const uint32_t tile_rows = op.tile_rows[index];
    const uint32_t tile_cols = op.tile_cols[index];
    // Vocabulary projections can exceed the workgroup limit on X.
    const uint32_t output_groups = (op.output_columns + tile_cols - 1u) / tile_cols;
    const uint32_t max_groups = std::min(65535u, op.vulkan_context->device()->info.max_workgroup_count_x());
    const uint32_t column_groups = std::min(output_groups, max_groups);
    // The last operation after reduction adds one bias per column. A single
    // residual row can replace a zero bias without a separate dispatch.
    const bool fuse = add && res_fused && !op.has_nonzero_bias && !offset && stride == op.output_columns
                      && output.elempack == 1 && output.elemsize == sizeof(float) && res->data != output.data;
    if (fuse)
        *res_fused = true;
    const auto& grids = op.vulkan_context->iq_grids();
    record_dispatch(command, op.projection[index],
                    {input, op.quantized, fuse ? *res : op.bias, output, grids.empty() ? op.quantized : grids},
                    {1, 1, 1, 0, 1}, constants, column_groups, (rows + tile_rows - 1) / tile_rows,
                    (output_groups + column_groups - 1) / column_groups);
}

const std::shared_ptr<VulkanContext>& QnkLinear_vulkan::context() const noexcept
{
    return d->vulkan_context;
}

const ncnn::Option& QnkLinear_vulkan::option() const noexcept
{
    return d->option;
}

bool QnkLinear_vulkan::forward(const ActivationBuffer& input, ActivationBuffer& output) const
{
    const Implementation& implementation = *d;
    VulkanRuntimeState& runtime_state = implementation.vulkan_context->runtime_state();
    VkTransferLease transfer_lease = implementation.vulkan_context->acquire_transfer_slot();
    VkTransferSlot& transfer_slot = transfer_lease.slot();

    const size_t input_bytes = static_cast<size_t>(input.rows()) * input.columns() * sizeof(float);
    const size_t output_bytes = static_cast<size_t>(input.rows()) * implementation.output_columns * sizeof(float);
    const bool direct_host_input = implementation.vulkan_context->support_direct_host_buffer(input_bytes, input.dtype());
    const bool direct_host_output = implementation.vulkan_context->support_direct_host_buffer(output_bytes, output.dtype());
    if (!fill_staging_upload(input, transfer_slot.upload, transfer_slot.staging_allocator)
        || !prepare_staging_batch(transfer_slot.download, input.rows(), implementation.output_columns,
                                  transfer_slot.staging_allocator))
    {
        return false;
    }

    const DType output_dtype = output.dtype();
    output.reset(input.rows(), implementation.output_columns, false);

    Mutex& command_mutex = implementation.vulkan_context->command_mutex();
    command_mutex.lock();
    const bool ok = [&]() -> bool {
        ncnn::VkCompute& command = *transfer_slot.command;
        if (transfer_slot.command_used && command.reset() != 0)
            return false;
        transfer_slot.command_used = true;

        ncnn::VkMat input_gpu;
        if (direct_host_input)
            input_gpu = bind_host_in(transfer_slot.upload);
        else if (!record_mapped_upload(transfer_slot.upload, input_gpu, command, implementation.option))
            return false;

        ncnn::VkMat output_gpu;
        if (direct_host_output)
        {
            output_gpu = bind_host_out(transfer_slot.download);
        }
        else
        {
            output_gpu.create(static_cast<int>(implementation.output_columns), static_cast<int>(input.rows()),
                              sizeof(float), implementation.vulkan_context->blob_allocator());
        }
        if (output_gpu.empty())
            return false;

        record(input_gpu, output_gpu, command);
        if ((!direct_host_output
             && !record_staging_download(output_gpu,
                                         input.rows(),
                                         implementation.output_columns,
                                         transfer_slot.download,
                                         command,
                                         implementation.vulkan_context->device(),
                                         implementation.option,
                                         output_dtype))
            || submit_wait(command, implementation.vulkan_context->device()) != 0
            || !copy_staging_to_cpu_batch(transfer_slot.download, output))
        {
            return false;
        }

        ++runtime_state.dispatches;
        if (implementation.dtype == DType::Int4)
            ++runtime_state.int4_dispatches;
        ++runtime_state.compute_submissions;
        ++runtime_state.batch_uploads;
        ++runtime_state.batch_downloads;
        return true;
    }();
    command_mutex.unlock();
    return ok;
}

DType QnkLinear_vulkan::dtype() const noexcept
{
    return d->dtype;
}

uint32_t QnkLinear_vulkan::input_columns() const noexcept
{
    return d->input_columns * d->input_group_count;
}

uint32_t QnkLinear_vulkan::output_columns() const noexcept
{
    return d->output_columns;
}

uint64_t QnkLinear_vulkan::device_bytes() const noexcept
{
    return d->device_size;
}

// --- QnkExpert_vulkan --------------------------------------------------------

uint32_t QnkExpert_vulkan::output_columns() const noexcept
{
    return d->output_columns;
}

uint64_t QnkExpert_vulkan::device_bytes() const noexcept
{
    return (d->gate_up ? d->gate_up->device_bytes() : 0)
           + (d->up ? d->up->device_bytes() : 0)
           + (d->down ? d->down->device_bytes() : 0)
           + (d->router_gate ? d->router_gate->device_bytes() : 0);
}

std::shared_ptr<QnkExpert_vulkan> QnkExpert_vulkan::create(const TensorData& gate_up,
                                                           const TensorData* gate_up_bias,
                                                           const TensorData& down,
                                                           const TensorData* down_bias,
                                                           float activation_limit,
                                                           uint32_t vulkan_device_index,
                                                           ExpertActivation activation,
                                                           const VulkanRuntimePtr& vulkan_runtime,
                                                           uint64_t optimization_flags,
                                                           bool allow_decode_prefill)
{
    return create_impl(gate_up, gate_up_bias, nullptr, nullptr, down, down_bias,
                       activation_limit, vulkan_device_index, nullptr, nullptr, activation,
                       vulkan_runtime, optimization_flags, false, nullptr, allow_decode_prefill);
}

std::shared_ptr<QnkExpert_vulkan> QnkExpert_vulkan::create_separate(const TensorData& gate,
                                                                    const TensorData* gate_bias,
                                                                    const TensorData& up,
                                                                    const TensorData* up_bias,
                                                                    const TensorData& down,
                                                                    const TensorData* down_bias,
                                                                    float activation_limit,
                                                                    uint32_t vulkan_device_index,
                                                                    ExpertActivation activation,
                                                                    const VulkanRuntimePtr& vulkan_runtime,
                                                                    uint64_t optimization_flags,
                                                                    bool allow_decode_prefill)
{
    return create_impl(gate, gate_bias, &up, up_bias, down, down_bias,
                       activation_limit, vulkan_device_index, nullptr, nullptr, activation,
                       vulkan_runtime, optimization_flags, false, nullptr, allow_decode_prefill);
}

std::shared_ptr<QnkExpert_vulkan> QnkExpert_vulkan::create_impl(const TensorData& gate_up,
                                                                const TensorData* gate_up_bias,
                                                                const TensorData* up,
                                                                const TensorData* up_bias,
                                                                const TensorData& down,
                                                                const TensorData* down_bias,
                                                                float activation_limit,
                                                                uint32_t vulkan_device_index,
                                                                ncnn::VkAllocator* weight_allocator,
                                                                ncnn::VkAllocator* staging_allocator,
                                                                ExpertActivation activation,
                                                                const VulkanRuntimePtr& vulkan_runtime,
                                                                uint64_t optimization_flags,
                                                                bool interleaved_gate_up_rows,
                                                                VkWeightBatch* upload_batch,
                                                                bool allow_decode_prefill,
                                                                const ncnn::VkMat* views)
{
    const auto supported_dtype = [](DType dtype) {
        return dtype == DType::Int4 || is_qnk_dtype(dtype) || dtype == DType::MxFp4
               || dtype == DType::BFloat16 || dtype == DType::Float32;
    };
    const bool up_down = activation == ExpertActivation::Relu2 && !up;
    if ((activation != ExpertActivation::Silu
         && activation != ExpertActivation::GptOssSwiGlu
         && activation != ExpertActivation::DeepSeekSwiGlu
         && activation != ExpertActivation::GeluTanh
         && !up_down)
        || !supported_dtype(gate_up.dtype)
        || !supported_dtype(down.dtype)
        || gate_up.shape.size() != 2
        || down.shape.size() != 2
        || gate_up.shape[0] == 0
        || (!up && !up_down && gate_up.shape[0] % 2 != 0)
        || down.shape[0] == 0
        || down.shape[1] != ((up || up_down) ? gate_up.shape[0] : gate_up.shape[0] / 2)
        || down.shape[1] > static_cast<uint32_t>(std::numeric_limits<int>::max() / 128)
        || (up && (up->shape != gate_up.shape || !supported_dtype(up->dtype)))
        || activation_limit < 0.0f
        || !valid_bias(gate_up_bias, gate_up.shape[0])
        || (up && !valid_bias(up_bias, up->shape[0]))
        || !valid_bias(down_bias, down.shape[0]))
    {
        return {};
    }

    bool fuse_gate_up = up
                        && has_flag(optimization_flags, OptimizationVulkanQnK)
                        && (is_qnk_dtype(gate_up.dtype) || gate_up.dtype == DType::MxFp4 || gate_up.dtype == DType::Float32)
                        && up->dtype == gate_up.dtype
                        && !gate_up_bias
                        && !up_bias
                        && !qnk_has_metadata(gate_up)
                        && !qnk_has_metadata(*up);

    auto owner = std::make_shared<Implementation>();
    std::shared_ptr<QnkExpert_vulkan> result(owner, &owner->op);
    if (upload_batch)
        upload_batch->retain_owner(result);

    Implementation& implementation = *owner;
    implementation.device_index = vulkan_device_index;
    if (views && up && !fuse_gate_up)
        return {};
    if (fuse_gate_up)
    {
        implementation.gate_up = QnkLinear_vulkan::create_with_allocator(gate_up,
                                                                         nullptr,
                                                                         vulkan_device_index,
                                                                         weight_allocator,
                                                                         staging_allocator,
                                                                         vulkan_runtime,
                                                                         optimization_flags,
                                                                         1,
                                                                         up,
                                                                         upload_batch,
                                                                         allow_decode_prefill, false, views);
        if ((upload_batch || views) && !implementation.gate_up)
            return {};
        fuse_gate_up = static_cast<bool>(implementation.gate_up);
    }
    if (!fuse_gate_up)
    {
        implementation.gate_up = QnkLinear_vulkan::create_with_allocator(gate_up,
                                                                         gate_up_bias,
                                                                         vulkan_device_index,
                                                                         weight_allocator,
                                                                         staging_allocator,
                                                                         vulkan_runtime,
                                                                         optimization_flags,
                                                                         1,
                                                                         nullptr,
                                                                         upload_batch,
                                                                         allow_decode_prefill, false, views);
    }
    implementation.down = QnkLinear_vulkan::create_with_allocator(down,
                                                                  down_bias,
                                                                  vulkan_device_index,
                                                                  weight_allocator,
                                                                  staging_allocator,
                                                                  vulkan_runtime,
                                                                  optimization_flags,
                                                                  1,
                                                                  nullptr,
                                                                  upload_batch,
                                                                  allow_decode_prefill, false, views ? views + 1 : nullptr);
    if (up && !fuse_gate_up)
    {
        implementation.up = QnkLinear_vulkan::create_with_allocator(*up,
                                                                    up_bias,
                                                                    vulkan_device_index,
                                                                    weight_allocator,
                                                                    staging_allocator,
                                                                    vulkan_runtime,
                                                                    optimization_flags,
                                                                    1,
                                                                    nullptr,
                                                                    upload_batch,
                                                                    allow_decode_prefill);
        if (!implementation.up)
            return {};
    }
    if (!implementation.gate_up || !implementation.down)
        return {};

    const QnkLinear_vulkan::Implementation& gate = *implementation.gate_up->d;
    const QnkLinear_vulkan::Implementation& down_projection = *implementation.down->d;
    if (gate.vulkan_context != down_projection.vulkan_context
        || (implementation.up && implementation.up->d->vulkan_context != gate.vulkan_context))
    {
        return {};
    }

    implementation.vulkan_context = gate.vulkan_context;
    implementation.option = gate.option;
    implementation.intermediate_columns = (implementation.up || up_down) ? gate.output_columns : gate.output_columns / 2;
    implementation.output_columns = implementation.down->output_columns();
    implementation.activation_limit = (activation == ExpertActivation::Silu
                                       || activation == ExpertActivation::GeluTanh || up_down)
                                          ? 0.0f
                                          : activation_limit;
    implementation.activation = activation;
    // The bank stores adjacent gate and up rows even for separate tensors.
    implementation.interleave_gate_up_rows = views || (!fuse_gate_up && (gate_up.qnk_interleave_rows || interleaved_gate_up_rows));
    const uint32_t act_code = activation == ExpertActivation::GptOssSwiGlu ? 0u
                              : activation == ExpertActivation::GeluTanh   ? 3u
                              : activation == ExpertActivation::Relu2      ? 4u
                                                                           : 1u;
    const bool has_limit = implementation.activation_limit > 0.0f;
    const uint32_t packed_mode = implementation.up
                                     ? 2u
                                     : (implementation.interleave_gate_up_rows ? 0u : 1u);
    bool swiglu_ready = false;
    {
        Mutex& command_mutex = implementation.vulkan_context->command_mutex();
        command_mutex.lock();
        if (create_qnk_swiglu_pipe(implementation.vulkan_context,
                                   implementation.option,
                                   implementation.swiglu_pipe[0],
                                   false, false, act_code, has_limit, packed_mode))
        {
            swiglu_ready = true;
            if (implementation.down->use_cm2()
                && (implementation.intermediate_columns & 1u) == 0u)
            {
                (void)create_qnk_swiglu_pipe(implementation.vulkan_context,
                                             implementation.option,
                                             implementation.swiglu_pipe[1],
                                             true, false, act_code, has_limit, packed_mode);
                if (implementation.gate_up->d->cm2_bf16_ok)
                {
                    (void)create_qnk_swiglu_pipe(implementation.vulkan_context,
                                                 implementation.option,
                                                 implementation.swiglu_pipe[2],
                                                 true, true, act_code, has_limit, packed_mode);
                }
            }
        }
        if (packed_mode == 1 && activation == ExpertActivation::Silu && !has_limit
            && !gate.columns_offset && gate.input_group_count == 1 && gate.output_columns % 2 == 0)
        {
            if (gate.dtype == DType::Q8_0 && gate.decode_pipe && gate.block_size != 32)
                (void)create_decode_pipeline(implementation.vulkan_context, implementation.option,
                                             qnk_decode_q8_shader, sizeof(qnk_decode_q8_shader) - 1,
                                             implementation.gate_pipe, "#define NCNN_Q8_GATE_UP\n", 3);
            else if (gate.dtype == DType::Float32
                     && (implementation.intermediate_columns + 3) / 4 <= gate.vulkan_context->device()->info.max_workgroup_count_x())
                (void)create_qnk_projection(gate.vulkan_context, gate.option, gate.dtype, 3, 1, false, QnkPlain, implementation.gate_pipe);
        }
        command_mutex.unlock();
    }
    if (!swiglu_ready)
        return {};
    return result;
}

bool QnkExpert_vulkan::prepare_router_gate(const TensorData& weight)
{
    auto prepared = QnkLinear_vulkan::create(weight, nullptr, d->device_index,
                                             d->vulkan_context->runtime(), d->vulkan_context->optimization_flags());
    if (!prepared)
        return false;
    {
        Mutex& command_mutex = d->vulkan_context->command_mutex();
        command_mutex.lock();
        const bool created = create_qnk_swiglu_pipe(d->vulkan_context, d->option, d->router_gate_pipe,
                                                    false, false, 2u, false, 2u);
        const auto& down = *d->down->d;
        if (created && down.dtype == DType::Q8_0 && down.decode_pipe && !down.columns_offset && down.block_size != 32)
            (void)create_decode_pipeline(d->vulkan_context, d->option, qnk_decode_q8_shader,
                                         sizeof(qnk_decode_q8_shader) - 1, d->q8_gated_pipe,
                                         "#define NCNN_Q8_GATED\n", 4);
        command_mutex.unlock();
        if (!created)
            return false;
    }
    d->router_gate = std::move(prepared);
    return true;
}

bool QnkExpert_vulkan::has_router_gate() const noexcept
{
    return static_cast<bool>(d->router_gate);
}

uint32_t QnkExpert_vulkan::input_columns() const noexcept
{
    return d->gate_up ? d->gate_up->input_columns() : 0;
}

const std::shared_ptr<VulkanContext>& QnkExpert_vulkan::context() const noexcept
{
    return d->vulkan_context;
}

uint32_t QnkExpert_vulkan::int4_operations() const noexcept
{
    return static_cast<uint32_t>(count_int4_ops(d->gate_up, d->up, d->down))
           + (d->router_gate && d->router_gate->dtype() == DType::Int4 ? 1u : 0u);
}

uint32_t QnkExpert_vulkan::record_dispatches() const noexcept
{
    return (d->up ? 4u : 3u) + (d->router_gate ? 2u : 0u);
}

size_t QnkExpert_vulkan::scratch_columns(uint32_t intermediate_columns, uint32_t output_columns,
                                         bool separate_up, bool router_gate, uint64_t (&columns)[5],
                                         bool up_down) noexcept
{
    if (intermediate_columns == 0 || (router_gate && output_columns == 0))
        return 0;
    size_t count = 0;
    columns[count++] = (separate_up || up_down) ? intermediate_columns
                                                : saturating_multiply_u64(intermediate_columns, 2);
    if (separate_up)
        columns[count++] = intermediate_columns;
    columns[count++] = intermediate_columns;
    if (router_gate)
    {
        columns[count++] = output_columns;
        columns[count++] = 1;
    }
    return count;
}

bool VkFfnPlan::create(uint64_t alignment, uint32_t width, bool separate_up, bool up_down)
{
    total_elems = num_slices = 0;
    // VkMat rounds each FP32 row to 16 bytes. All operands overlap in time.
    const uint64_t limit = std::min<uint64_t>(SIZE_MAX, uint64_t(std::numeric_limits<int>::max()) * sizeof(float));
    if (!width || width % 4 || (separate_up && up_down)
        || !alignment || (alignment & (alignment - 1)) || alignment > limit)
        return false;

    uint64_t columns[5]{};
    const size_t n = QnkExpert_vulkan::scratch_columns(width, 0, separate_up, false, columns, up_down);
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i)
    {
        const uint64_t offset = align_up(bytes, alignment);
        bytes = offset + columns[i] * sizeof(float);
        if (bytes > limit)
            return false;
        slices[i] = {static_cast<size_t>(offset), static_cast<int>(columns[i])};
    }
    total_elems = static_cast<uint32_t>(bytes / sizeof(float));
    num_slices = static_cast<uint32_t>(n);
    return true;
}

bool VkFfnPlan::bind(ncnn::VkAllocator* allocator, VkFfnWorkspace& packed,
                     QnkExpert_vulkan::PhaseScratch& scratch, std::vector<ncnn::VkMat>& retained) const
{
    if (!total_elems)
        return false;
    if (packed.submission)
    {
        scratch.gate_gpu = packed.submission->view(VkWorkspace::FfnGate);
        scratch.intermediate_gpu = packed.submission->view(VkWorkspace::FfnActivation);
        if (num_slices == 3)
            scratch.up_gpu = packed.submission->view(VkWorkspace::FfnUp);
        return !scratch.gate_gpu.empty() && !scratch.intermediate_gpu.empty()
               && (num_slices != 3 || !scratch.up_gpu.empty());
    }
    retained.emplace_back(static_cast<int>(total_elems), sizeof(float), allocator);
    const auto& range = retained.back();
    if (range.empty())
    {
        retained.pop_back();
        return false; // A fragmented pool may still satisfy the individual requests.
    }
    // External VkMats borrow the range. Sharing range.data directly would
    // conflate access_flags and pipeline barriers for distinct descriptors.
    const auto view = [&](uint32_t i) {
        auto& binding = packed.bindings[i];
        binding = *range.data;
        binding.offset += slices[i].offset;
        binding.capacity = static_cast<size_t>(slices[i].columns) * sizeof(float);
        binding.refcount = 0;
        return ncnn::VkMat(slices[i].columns, 1, &binding, sizeof(float), allocator);
    };
    scratch.gate_gpu = view(0);
    if (num_slices == 3)
        scratch.up_gpu = view(1);
    scratch.intermediate_gpu = view(num_slices - 1);
    return true;
}

void QnkExpert_vulkan::create_workspace_plan()
{
    // Q8's fused decode produces only the activation, so there is no pair to pack.
    if (d->router_gate || (d->gate_pipe && d->gate_up->d->dtype == DType::Q8_0))
        return;
    const auto& info = d->vulkan_context->device()->info;
    // Gate is the widest descriptor. The backing range itself is never bound.
    if (d->gate_up->output_columns() > info.physicalDeviceProperties().limits.maxStorageBufferRange / sizeof(float))
        return;
    const auto alignment = std::max<uint64_t>(4, info.buffer_offset_alignment());
    std::unique_ptr<VkFfnPlan> plan(new VkFfnPlan);
    if (plan->create(alignment, d->intermediate_columns, d->up != nullptr,
                     d->activation == ExpertActivation::Relu2))
        d->ffn_plan = std::move(plan);
}

uint32_t QnkExpert_vulkan::fused_width() const noexcept
{
    return d->gate_pipe && !d->router_gate ? d->intermediate_columns : 0;
}

const VkFfnPlan* QnkExpert_vulkan::workspace_plan(uint32_t rows) const noexcept
{
    // Multi-row BF16 intermediates need a different layout.
    return rows >= 8 && d->swiglu_pipe[1] ? nullptr : d->ffn_plan.get();
}

bool QnkExpert_vulkan::use_cm2() const noexcept
{
    return d->gate_up && d->gate_up->use_cm2()
           && (!d->up || d->up->use_cm2())
           && (!d->router_gate || d->router_gate->use_cm2());
}

bool QnkExpert_vulkan::record_gate_up(const ncnn::VkMat& input, PhaseScratch& ps,
                                      ncnn::VkCompute& command, std::vector<ncnn::VkMat>& workspace,
                                      VkFfnWorkspace* packed) const
{
    const Implementation& implementation = *d;
    const QnkLinear_vulkan::Implementation& gate = *implementation.gate_up->d;
    ps.rows = input.dims == 1 ? 1u : static_cast<uint32_t>(input.h);
    ncnn::VkAllocator* alloc = implementation.vulkan_context->blob_allocator();
    ps.use_bf16_inter = ps.rows >= 8u && implementation.swiglu_pipe[1] != nullptr;
    ps.use_bf16_gate_up = ps.use_bf16_inter
                          && implementation.swiglu_pipe[2] != nullptr
                          && gate.cm2_bf16_ok
                          && (!implementation.up || implementation.up->d->cm2_bf16_ok);
    const bool single_gate = ps.rows == 1 && implementation.gate_pipe;
    const bool fused = single_gate && fp32_matrix(input, gate.input_columns);
    bool bound = false;
    if (packed && packed->submission && single_gate && !implementation.router_gate)
    {
        // The fused layout has no gate or up slice. Never fall through to
        // separate projections after borrowing its activation.
        if (!fused) return false;
        ps.intermediate_gpu = packed->submission->view(VkWorkspace::FfnActivation);
        if (!fp32_matrix(ps.intermediate_gpu, implementation.intermediate_columns) || ps.intermediate_gpu.h != 1)
            return false;
        bound = true;
    }
    else if (packed && (ps.rows == 1 || packed->submission))
    {
        const auto* plan = workspace_plan(ps.rows);
        bound = plan && plan->bind(alloc, *packed, ps, workspace);
        if (plan && !bound && packed->submission) return false;
    }
    if (!bound)
    {
        ps.intermediate_gpu.create(static_cast<int>(implementation.intermediate_columns), static_cast<int>(ps.rows),
                                   ps.use_bf16_inter ? sizeof(uint16_t) : sizeof(float), 1, alloc);
        if (ps.intermediate_gpu.empty())
            return false;
        command.retain_buffer(ps.intermediate_gpu);
    }

    if (fused)
    {
        const uint32_t width = implementation.intermediate_columns;
        const uint32_t groups = (width + 3) / 4;
        if (gate.dtype == DType::Float32)
        {
            ncnn::vk_constant_type constants[14] = {};
            constants[0].u32 = gate.input_columns;
            constants[1].u32 = gate.output_columns;
            constants[3].u32 = 1;
            constants[4].u32 = gate.block_size;
            constants[11].u32 = width;
            constants[13].u32 = 1;
            record_dispatch(command, implementation.gate_pipe, {input, gate.quantized, gate.bias, ps.intermediate_gpu, gate.quantized},
                            {1, 1, 1, 0, 1}, constants, groups);
        }
        else
        {
            ncnn::vk_constant_type constants[4] = {};
            constants[0].u32 = gate.input_columns;
            constants[1].u32 = width;
            record_dispatch(command, implementation.gate_pipe, {input, gate.quantized, gate.bias, ps.intermediate_gpu},
                            {1, 1, 1, 0}, constants, groups);
        }
        ps.gate_gpu.release();
        return true;
    }

    if (!bound)
    {
        const size_t elem_size = ps.use_bf16_gate_up ? sizeof(uint16_t) : sizeof(float);
        ps.gate_gpu.create(static_cast<int>(gate.output_columns), static_cast<int>(ps.rows), elem_size, 1, alloc);
        if (ps.gate_gpu.empty())
            return false;
        command.retain_buffer(ps.gate_gpu);
        if (implementation.up)
        {
            ps.up_gpu.create(static_cast<int>(implementation.intermediate_columns), static_cast<int>(ps.rows), elem_size, 1, alloc);
            if (ps.up_gpu.empty())
                return false;
            command.retain_buffer(ps.up_gpu);
        }
    }

    implementation.gate_up->record(input, ps.gate_gpu, command, 0, nullptr, nullptr, ps.use_bf16_gate_up);
    if (implementation.up)
        implementation.up->record(input, ps.up_gpu, command, 0, nullptr, nullptr, ps.use_bf16_gate_up);
    return true;
}

void QnkExpert_vulkan::record_swiglu(const PhaseScratch& ps, ncnn::VkCompute& command) const
{
    if (ps.gate_gpu.empty())
        return;
    const Implementation& implementation = *d;
    ncnn::vk_constant_type constants[3];
    constants[0].u32 = implementation.intermediate_columns;
    constants[1].u32 = ps.rows;
    constants[2].f = implementation.activation_limit;

    const uint32_t width = ps.use_bf16_inter ? implementation.intermediate_columns >> 1u : implementation.intermediate_columns;
    const size_t swiglu_idx = ps.use_bf16_gate_up ? 2u : (ps.use_bf16_inter ? 1u : 0u);
    record_pipeline(command, implementation.swiglu_pipe[swiglu_idx].get(),
                    {ps.gate_gpu, ps.intermediate_gpu, implementation.up ? ps.up_gpu : ps.gate_gpu},
                    {1, 0, 1}, constants, static_cast<int>(width), static_cast<int>(ps.rows));
}

bool QnkExpert_vulkan::record_down(const ncnn::VkMat& input, const PhaseScratch& ps,
                                   ncnn::VkMat& output, ncnn::VkCompute& command,
                                   std::vector<ncnn::VkMat>& workspace,
                                   const ncnn::VkMat* res,
                                   bool* res_fused,
                                   const ncnn::VkMat* precomputed_router_logits) const
{
    if (res_fused)
        *res_fused = false;

    const Implementation& implementation = *d;
    if (!implementation.router_gate)
    {
        implementation.down->record(ps.intermediate_gpu, output, command, 0, res, res_fused);
        return true;
    }

    const int rows = static_cast<int>(ps.rows);
    ncnn::VkAllocator* alloc = implementation.vulkan_context->blob_allocator();
    ncnn::VkMat logits;
    if (precomputed_router_logits && !precomputed_router_logits->empty()
        && precomputed_router_logits->w == 1 && precomputed_router_logits->h == rows
        && precomputed_router_logits->elemsize == sizeof(float) && precomputed_router_logits->elempack == 1)
    {
        logits = *precomputed_router_logits;
    }
    else
    {
        logits.create(1, rows, sizeof(float), 1, alloc);
        if (logits.empty())
            return false;
        workspace.push_back(logits);
        implementation.router_gate->record(input, logits, command);
    }

    const QnkLinear_vulkan::Implementation& down = *implementation.down->d;
    if (rows == 1 && implementation.q8_gated_pipe && !res
        && output.elemsize == sizeof(float) && output.elempack == 1
        && output.w == static_cast<int>(down.output_columns) && (output.dims == 1 || output.h == 1))
    {
        ncnn::vk_constant_type constants[4];
        constants[0].u32 = down.input_columns;
        constants[1].u32 = down.output_columns;
        constants[2].u32 = 0;
        constants[3].u32 = 0;
        record_dispatch(command, implementation.q8_gated_pipe,
                        {ps.intermediate_gpu, down.quantized, down.bias, output, logits},
                        {1, 0, 0, 0, 1}, constants, (down.output_columns + 3) / 4);
        return true;
    }

    ncnn::VkMat unscaled(static_cast<int>(down.output_columns), rows, sizeof(float), 1, alloc);
    if (unscaled.empty())
        return false;
    workspace.push_back(unscaled);
    implementation.down->record(ps.intermediate_gpu, unscaled, command);
    ncnn::vk_constant_type constants[3];
    constants[0].u32 = down.output_columns;
    constants[1].u32 = ps.rows;
    constants[2].f = 0.f;
    record_pipeline(command, implementation.router_gate_pipe.get(), {unscaled, output, logits},
                    {}, constants, static_cast<int>(down.output_columns), rows);
    return true;
}

bool QnkExpert_vulkan::record(const ncnn::VkMat& input, ncnn::VkMat& output,
                              ncnn::VkCompute& command,
                              std::vector<ncnn::VkMat>& workspace,
                              const ncnn::VkMat* res,
                              bool* res_fused,
                              const ncnn::VkMat* router_logits, VkFfnWorkspace* packed) const
{
    PhaseScratch ps;
    if (!record_gate_up(input, ps, command, workspace, packed))
        return false;
    record_swiglu(ps, command);
    return record_down(input, ps, output, command, workspace, res, res_fused, router_logits);
}

bool QnkExpert_vulkan::forward_batch(Span<const QnkExpert_vulkan*> experts,
                                     Span<const ActivationBuffer*> inputs,
                                     Span<ActivationBuffer*> outputs)
{
    const Implementation* first_expert_ptr = nullptr;
    const QnkLinear_vulkan::Implementation* first_gate_ptr = nullptr;
    const QnkLinear_vulkan::Implementation* first_down_ptr = nullptr;
    uint32_t input_columns = 0;
    uint32_t output_columns = 0;
    size_t total_rows = 0;
    bool shared_input = true;
    bool batch_compatible = true;
    uint64_t int4_ops = 0;
    for (size_t index = 0; index < experts.size(); ++index)
    {
        const QnkExpert_vulkan* operator_instance = experts[index];
        const ActivationBuffer* input = inputs[index];
        const ActivationBuffer* output = outputs[index];
        if (output->dtype() != DType::Float32)
            batch_compatible = false;

        const Implementation& expert = *operator_instance->d;
        const QnkLinear_vulkan::Implementation& gate = *expert.gate_up->d;
        const QnkLinear_vulkan::Implementation& down = *expert.down->d;
        if (!first_expert_ptr)
        {
            first_expert_ptr = &expert;
            first_gate_ptr = &gate;
            first_down_ptr = &down;
            input_columns = gate.input_columns;
            output_columns = down.output_columns;
        }
        int4_ops += count_int4_ops(expert.gate_up, expert.up, expert.down);
        total_rows += input->rows();
        shared_input = shared_input && input == inputs.front();
    }
    if (!batch_compatible)
    {
        // Complete the inexpensive validation pass before allowing any
        // per-Expert execution, then fall back once for static incompatibility.
        for (size_t index = 0; index < experts.size(); ++index)
            if (!experts[index]->forward(*inputs[index], *outputs[index]))
                return false;
        return true;
    }

    const Implementation& first_expert = *first_expert_ptr;
    const QnkLinear_vulkan::Implementation& first_gate = *first_gate_ptr;
    const QnkLinear_vulkan::Implementation& first_down = *first_down_ptr;
    const DType output_dtype = DType::Float32;

    const size_t upload_rows = shared_input ? inputs.front()->rows() : total_rows;
    VulkanRuntimeState& runtime_state = first_expert.vulkan_context->runtime_state();
    VkTransferLease transfer_lease = first_expert.vulkan_context->acquire_transfer_slot();
    VkTransferSlot& transfer_slot = transfer_lease.slot();
    if (!prepare_staging_batch(transfer_slot.upload,
                               upload_rows,
                               input_columns,
                               transfer_slot.staging_allocator,
                               sizeof(float))
        || !prepare_staging_batch(transfer_slot.download,
                                  total_rows,
                                  output_columns,
                                  transfer_slot.staging_allocator,
                                  sizeof(float)))
    {
        return false;
    }

    ncnn::Mat mapped_input = transfer_slot.upload.mapped();
    if (mapped_input.empty())
        return false;
    auto* mapped_input_data = static_cast<uint8_t*>(mapped_input.data);
    size_t row_offset = 0;
    for (const ActivationBuffer* input : inputs)
    {
        const size_t input_size = input->rows() * static_cast<size_t>(input_columns) * sizeof(float);
        std::memcpy(mapped_input_data + row_offset * static_cast<size_t>(input_columns) * sizeof(float),
                    input->bytes().data(),
                    input_size);
        if (shared_input)
            break;
        row_offset += input->rows();
    }

    Mutex& command_mutex = first_expert.vulkan_context->command_mutex();
    command_mutex.lock();
    const bool ok = [&]() -> bool {
        ncnn::VkCompute& command = *transfer_slot.command;
        if (transfer_slot.command_used && command.reset() != 0)
            return false;
        transfer_slot.command_used = true;

        ncnn::VkMat input_gpu;
        if (!record_mapped_upload(transfer_slot.upload, input_gpu, command, first_gate.option))
            return false;

        ncnn::VkMat output_gpu;
        output_gpu.create(static_cast<int>(output_columns),
                          static_cast<int>(total_rows),
                          sizeof(float),
                          first_expert.vulkan_context->blob_allocator());
        if (output_gpu.empty())
            return false;

        const size_t descriptor_alignment = std::max<size_t>(4, first_expert.vulkan_context->device()->info.buffer_offset_alignment());
        const bool align_output_rows = experts.size() > 1
                                       && (static_cast<size_t>(output_columns) * output_gpu.elemsize) % descriptor_alignment != 0;
        const size_t workspace_count = first_expert.up ? 4u : 3u;
        std::vector<ncnn::VkMat> workspace;
        if (experts.size() > workspace.max_size() / workspace_count)
            return false;
        workspace.reserve(experts.size() * workspace_count);

        std::vector<ncnn::VkMat> aligned_inputs;

        row_offset = 0;
        for (size_t index = 0; index < experts.size(); ++index)
        {
            const size_t rows = inputs[index]->rows();
            ncnn::VkMat input_view = aligned_row_view(input_gpu, shared_input ? 0 : row_offset, rows, command,
                                                      first_gate.option, first_expert.vulkan_context,
                                                      aligned_inputs, experts.size());
            ncnn::VkMat output_view = row_view(output_gpu, row_offset, rows);
            if (input_view.empty() || output_view.empty())
                return false;
            if (align_output_rows)
            {
                ncnn::VkMat aligned_output;
                aligned_output.create(output_view.w, output_view.h, output_view.elemsize,
                                      first_expert.vulkan_context->blob_allocator());
                if (aligned_output.empty())
                    return false;
                output_view = aligned_output;
                workspace.push_back(aligned_output);
            }

            if (!experts[index]->record(input_view, output_view, command, workspace))
                return false;
            if (align_output_rows)
            {
                ncnn::VkMat destination = row_view(output_gpu, row_offset, rows);
                if (!record_row_copy(output_view, destination, command, first_gate.option))
                    return false;
            }
            row_offset += rows;
        }

        if (!record_staging_download(output_gpu,
                                     total_rows,
                                     output_columns,
                                     transfer_slot.download,
                                     command,
                                     first_expert.vulkan_context->device(),
                                     first_down.option,
                                     output_dtype)
            || submit_wait(command, first_expert.vulkan_context->device()) != 0
            || !copy_staging_to_cpu_batches(transfer_slot.download,
                                            inputs,
                                            outputs,
                                            output_columns))
        {
            return false;
        }

        return true;
    }();
    command_mutex.unlock();
    if (!ok)
        return false;

    runtime_state.dispatches += static_cast<uint64_t>(experts.size()) * (first_expert.up ? 4u : 3u);
    if (int4_ops != 0)
        runtime_state.int4_dispatches += int4_ops;
    ++runtime_state.compute_submissions;
    ++runtime_state.batch_uploads;
    ++runtime_state.batch_downloads;
    return true;
}

bool QnkExpert_vulkan::forward(const ActivationBuffer& input, ActivationBuffer& output) const
{
    const Implementation& implementation = *d;
    const QnkLinear_vulkan::Implementation& gate = *implementation.gate_up->d;
    const QnkLinear_vulkan::Implementation& down = *implementation.down->d;
    VulkanRuntimeState& runtime_state = implementation.vulkan_context->runtime_state();
    VkTransferLease transfer_lease = implementation.vulkan_context->acquire_transfer_slot();
    VkTransferSlot& transfer_slot = transfer_lease.slot();

    const size_t input_bytes = static_cast<size_t>(input.rows()) * gate.input_columns * sizeof(float);
    const size_t output_bytes = static_cast<size_t>(input.rows()) * down.output_columns * sizeof(float);
    const bool direct_host_input = implementation.vulkan_context->support_direct_host_buffer(input_bytes, input.dtype());
    const bool direct_host_output = implementation.vulkan_context->support_direct_host_buffer(output_bytes, output.dtype());
    if (!fill_staging_upload(input, transfer_slot.upload, transfer_slot.staging_allocator)
        || !prepare_staging_batch(transfer_slot.download,
                                  input.rows(),
                                  down.output_columns,
                                  transfer_slot.staging_allocator))
    {
        return false;
    }

    const DType output_dtype = output.dtype();
    output.reset(input.rows(), down.output_columns, false);

    Mutex& command_mutex = implementation.vulkan_context->command_mutex();
    command_mutex.lock();
    const bool ok = [&]() -> bool {
        ncnn::VkCompute& command = *transfer_slot.command;
        if (transfer_slot.command_used && command.reset() != 0)
            return false;
        transfer_slot.command_used = true;

        ncnn::VkMat input_gpu;
        if (direct_host_input)
            input_gpu = bind_host_in(transfer_slot.upload);
        else if (!record_mapped_upload(transfer_slot.upload, input_gpu, command, gate.option))
            return false;

        ncnn::VkMat output_gpu;
        if (direct_host_output)
        {
            output_gpu = bind_host_out(transfer_slot.download);
        }
        else
        {
            output_gpu.create(static_cast<int>(down.output_columns),
                              static_cast<int>(input.rows()),
                              sizeof(float),
                              implementation.vulkan_context->blob_allocator());
        }
        if (output_gpu.empty())
            return false;

        std::vector<ncnn::VkMat> workspace;
        workspace.reserve(implementation.up ? 3u : 2u);
        if (!record(input_gpu, output_gpu, command, workspace))
            return false;

        if ((!direct_host_output
             && !record_staging_download(output_gpu,
                                         input.rows(),
                                         down.output_columns,
                                         transfer_slot.download,
                                         command,
                                         implementation.vulkan_context->device(),
                                         down.option,
                                         output_dtype))
            || submit_wait(command, implementation.vulkan_context->device()) != 0
            || !copy_staging_to_cpu_batch(transfer_slot.download, output))
        {
            return false;
        }

        const uint64_t int4_ops = count_int4_ops(implementation.gate_up, implementation.up, implementation.down);
        runtime_state.dispatches += record_dispatches();
        if (int4_ops != 0)
            runtime_state.int4_dispatches += int4_ops;
        ++runtime_state.compute_submissions;
        ++runtime_state.batch_uploads;
        ++runtime_state.batch_downloads;
        return true;
    }();
    command_mutex.unlock();
    return ok;
}

bool QnkExpert_vulkan::forward_device(const DeviceTensor_vulkan& input, DeviceTensor_vulkan& output) const
{
    const Implementation& implementation = *d;
    const ncnn::VkMat* source = input.value();
    if (!source)
        return false;
    const ncnn::VkMat retained_input = *source;

    auto lease = implementation.vulkan_context->acquire_transfer_slot();
    auto& slot = lease.slot();
    Mutex& command_mutex = implementation.vulkan_context->command_mutex();
    command_mutex.lock();
    const bool ok = [&]() -> bool {
        if (slot.command_used && slot.command->reset() != 0)
            return false;
        slot.command_used = true;

        auto& command = *slot.command;
        input.prepare_read();
        ncnn::VkMat input_gpu = retained_input;
        if (input_gpu.elempack != 1)
        {
            implementation.vulkan_context->device()->convert_packing(retained_input, input_gpu, 1, 1, command, implementation.option);
            if (input_gpu.empty())
                return false;
        }

        ncnn::VkMat output_gpu;
        output_gpu.create(static_cast<int>(implementation.output_columns), input_gpu.h, sizeof(float),
                          implementation.vulkan_context->blob_allocator());
        if (output_gpu.empty())
            return false;

        std::vector<ncnn::VkMat> workspace;
        if (!record(input_gpu, output_gpu, command, workspace)
            || submit_wait(command, implementation.vulkan_context->device()) != 0)
        {
            return false;
        }

        DeviceTensor_vulkan completed;
        if (!completed.assign_completed(output_gpu, implementation.vulkan_context))
            return false;
        output = std::move(completed);

        auto& state = implementation.vulkan_context->runtime_state();
        state.dispatches += record_dispatches();
        state.int4_dispatches += count_int4_ops(implementation.gate_up, implementation.up, implementation.down);
        ++state.compute_submissions;
        return true;
    }();
    command_mutex.unlock();
    return ok;
}

bool QnkExpert_vulkan::materialize(const DeviceTensor_vulkan& input, ActivationBuffer& output) const
{
    return input.materialize(output);
}

} // namespace moe
} // namespace ncnn
