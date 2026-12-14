#include "ops.h"

#include "backends/dispatch.h"
#include "float8.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ops_internal.h"
#include "vector.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace ncnn {
namespace moe {

static void apply_float8_gate_up_activation(float* output,
                                            const float* gate,
                                            const float* up,
                                            uint32_t count,
                                            ExpertActivation activation,
                                            float activation_limit,
                                            uint64_t optimization_flags)
{
    if (has_flag(optimization_flags, OptimizationCpuFastSilu)
        && activation_limit <= 0.0f
        && (activation == ExpertActivation::Silu
            || activation == ExpertActivation::DeepSeekSwiGlu))
    {
        float_silu_mul(output, gate, up, 1.0f, 0.0f, count);
        return;
    }

    for (uint32_t column = 0; column < count; ++column)
    {
        float up_value = up[column];
        if (activation == ExpertActivation::DeepSeekSwiGlu
            && activation_limit > 0.0f)
        {
            up_value = clamp_f32(up_value, -activation_limit,
                                 activation_limit);
        }
        if (activation == ExpertActivation::GptOssSwiGlu)
        {
            const float gate_value = activation_limit > 0.0f ? std::min(gate[column], activation_limit) : gate[column];
            if (activation_limit > 0.0f)
                up_value = clamp_f32(up_value, -activation_limit, activation_limit);
            output[column] = scaled_silu(gate_value, 1.702f, optimization_flags) * (up_value + 1.0f);
        }
        else
            output[column] = up_value * expert_activation(gate[column], activation, activation_limit, optimization_flags);
    }
}

void prepare_quantized_float8_input(ActivationBuffer& scratch, const ActivationBuffer& input, uint64_t optimization_flags)
{
    scratch.reset(input.rows(), input.columns(), false);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        quantize_float8_e4m3(input.row(row), scratch.row(row), input.columns(), 128, true, optimization_flags);
    }
}

bool cpu_float8_fused_projections_enabled(uint64_t optimization_flags) noexcept
{
    return has_flag(optimization_flags,
                    OptimizationCpuFloat8FusedProjections);
}

void float8_linear_group_into(const TensorData& matrix,
                              const ActivationBuffer& quantized_input,
                              ActivationBuffer& output,
                              uint32_t first_output_column,
                              uint32_t group_size,
                              uint32_t input_blocks,
                              uint32_t block_size,
                              uint64_t optimization_flags)
{
    const uint32_t input_columns = matrix.shape[1];
    const Span<const uint8_t> matrix_values = matrix.float8_values();
    const uint8_t* weights = matrix_values.data()
                             + static_cast<size_t>(first_output_column) * input_columns;
    const float* scales = matrix.quantization_scales.data()
                          + static_cast<size_t>(first_output_column / matrix.float8_scale_row_size) * input_blocks;
    if (quantized_input.rows() > 1)
    {
        float8_e4m3_quantized_input_dot_rows_batch(weights, input_columns, scales, quantized_input.row(0),
                                                   quantized_input.columns(), input_columns, block_size, group_size,
                                                   output.columns(), quantized_input.rows(),
                                                   output.row(0) + first_output_column, optimization_flags);
        return;
    }
    for (size_t token_index = 0; token_index < quantized_input.rows();
         ++token_index)
    {
        if (group_size == 1)
        {
            output.row(token_index)[first_output_column] = float8_e4m3_quantized_input_dot(weights, scales, quantized_input.row(token_index),
                                                                                           input_columns, block_size, optimization_flags);
        }
        else
        {
            float8_e4m3_quantized_input_dot_rows(weights, input_columns, scales,
                                                 quantized_input.row(token_index), input_columns, block_size,
                                                 group_size, output.row(token_index) + first_output_column,
                                                 optimization_flags);
        }
    }
}

uint32_t float8_linear_row_group_size_for_shape(const TensorData& matrix,
                                                size_t token_count,
                                                uint64_t optimization_flags) noexcept
{
    const uint32_t kernel_group = float8_linear_row_group_size(optimization_flags);
    if (matrix.float8_scale_row_size == 1)
        return 1;
    if (token_count == 1 || matrix.shape[0] < 8)
        return kernel_group;
    // Use a wider output tile when activation reuse is available.
    return std::max(8u, kernel_group);
}

void float8_linear_quantized_into(const TensorData& matrix,
                                  const ActivationBuffer& quantized_input,
                                  ActivationBuffer& output,
                                  uint64_t optimization_flags)
{
    assert(matrix.shape.size() == 2);
    const uint32_t output_columns = matrix.shape[0];
    const uint32_t input_columns = matrix.shape[1];
    assert(quantized_input.columns() == input_columns);
    constexpr uint32_t block_size = 128;
    const uint32_t input_blocks = (input_columns + block_size - 1) / block_size;
    const uint32_t output_blocks = (output_columns + matrix.float8_scale_row_size - 1) / matrix.float8_scale_row_size;
    assert(matrix.float8_values().size() == matrix.element_count());
    assert(matrix.quantization_scales.size()
           == static_cast<size_t>(output_blocks) * input_blocks);
    (void)output_blocks;

    output.reset(quantized_input.rows(), output_columns, false);
    const uint64_t operation_count = static_cast<uint64_t>(output_columns) * input_columns
                                     * quantized_input.rows();
    const int linear_team_size = cpu_linear_team_size(operation_count, matrix.dtype);
    const bool parallelize_linear = linear_team_size > 1;
    const int64_t parallel_output_columns = static_cast<int64_t>(output_columns);

    const uint32_t row_group_size = float8_linear_row_group_size_for_shape(matrix, quantized_input.rows(), optimization_flags);
#pragma omp parallel for num_threads(linear_team_size) if (parallelize_linear)
    for (int64_t output_group = 0;
         output_group < (parallel_output_columns + row_group_size - 1)
                            / row_group_size;
         ++output_group)
    {
        const uint32_t first_output_column = static_cast<uint32_t>(output_group) * row_group_size;
        const uint32_t group_size = std::min(row_group_size,
                                             output_columns - first_output_column);
        float8_linear_group_into(matrix, quantized_input, output, first_output_column, group_size,
                                 input_blocks, block_size, optimization_flags);
    }
}

bool forward_gate_up_float8(const TensorData& gate,
                            const TensorData& up,
                            const ActivationBuffer& input,
                            ExpertActivation activation,
                            float activation_limit,
                            ActivationBuffer& output,
                            uint64_t optimization_flags,
                            const CompiledOperator* gate_executable,
                            const CompiledOperator* up_executable,
                            ActivationBuffer* quantized_input_scratch)
{
    if (gate.dtype != DType::Float8E4M3
        || up.dtype != DType::Float8E4M3
        || gate.shape.size() != 2
        || up.shape != gate.shape
        || gate.shape[1] != input.columns()
        || has_vulkan_float8_or_linear_operator(gate_executable)
        || has_vulkan_float8_or_linear_operator(up_executable)
        || !dense_host_storage_available(gate)
        || !dense_host_storage_available(up))
    {
        return false;
    }

    constexpr uint32_t block_size = 128;
    const uint32_t output_columns = gate.shape[0];
    const uint32_t input_columns = gate.shape[1];
    const uint32_t input_blocks = (input_columns + block_size - 1) / block_size;
    if ((gate.float8_scale_row_size != 1 && gate.float8_scale_row_size != 128)
        || (up.float8_scale_row_size != 1 && up.float8_scale_row_size != 128))
        return false;
    const uint32_t gate_output_blocks = (output_columns + gate.float8_scale_row_size - 1) / gate.float8_scale_row_size;
    const uint32_t up_output_blocks = (output_columns + up.float8_scale_row_size - 1) / up.float8_scale_row_size;
    if (gate.float8_values().size() != gate.element_count()
        || up.float8_values().size() != up.element_count()
        || gate.quantization_scales.size()
               != static_cast<size_t>(gate_output_blocks) * input_blocks
        || up.quantization_scales.size()
               != static_cast<size_t>(up_output_blocks) * input_blocks)
    {
        return false;
    }

    assert(!quantized_input_scratch
           || (quantized_input_scratch != &input
               && quantized_input_scratch != &output));
    if (quantized_input_scratch == &input
        || quantized_input_scratch == &output)
        quantized_input_scratch = nullptr;
    ActivationBuffer local_quantized_input;
    ActivationBuffer& quantized_input = quantized_input_scratch
                                            ? *quantized_input_scratch
                                            : local_quantized_input;
    prepare_quantized_float8_input(quantized_input, input, optimization_flags);

    output.reset(input.rows(), output_columns, false);
    const uint32_t row_group_size = std::min(float8_linear_row_group_size(optimization_flags),
                                             std::min(gate.float8_scale_row_size, up.float8_scale_row_size));
    const int64_t output_group_count = (static_cast<int64_t>(output_columns) + row_group_size - 1)
                                       / row_group_size;
    const uint64_t operation_count = static_cast<uint64_t>(output_columns) * input_columns * input.rows()
                                     * 2;
    const int team_size = cpu_linear_team_size(operation_count, DType::Float8E4M3);
    const bool parallelize = team_size > 1;
    const Span<const uint8_t> gate_values = gate.float8_values();
    const Span<const uint8_t> up_values = up.float8_values();
#pragma omp parallel for num_threads(team_size) if (parallelize)
    for (int64_t output_group = 0; output_group < output_group_count;
         ++output_group)
    {
        const uint32_t first_output_column = static_cast<uint32_t>(output_group) * row_group_size;
        const uint32_t group_size = std::min(row_group_size, output_columns - first_output_column);
        const uint8_t* gate_weights = gate_values.data()
                                      + static_cast<size_t>(first_output_column) * input_columns;
        const uint8_t* up_weights = up_values.data()
                                    + static_cast<size_t>(first_output_column) * input_columns;
        const float* gate_scales = gate.quantization_scales.data()
                                   + static_cast<size_t>(first_output_column / gate.float8_scale_row_size)
                                         * input_blocks;
        const float* up_scales = up.quantization_scales.data()
                                 + static_cast<size_t>(first_output_column / up.float8_scale_row_size)
                                       * input_blocks;
        for (size_t token_index = 0; token_index < input.rows();
             ++token_index)
        {
            float gate_output[8] = {};
            float up_output[8] = {};
            if (row_group_size == 1)
            {
                gate_output[0] = float8_e4m3_quantized_input_dot(gate_weights, gate_scales,
                                                                 quantized_input.row(token_index), input_columns,
                                                                 block_size, optimization_flags);
                up_output[0] = float8_e4m3_quantized_input_dot(up_weights, up_scales,
                                                               quantized_input.row(token_index), input_columns,
                                                               block_size, optimization_flags);
            }
            else
            {
                float8_e4m3_quantized_input_dot_rows(gate_weights, input_columns, gate_scales,
                                                     quantized_input.row(token_index), input_columns,
                                                     block_size, group_size, gate_output, optimization_flags);
                float8_e4m3_quantized_input_dot_rows(up_weights, input_columns, up_scales,
                                                     quantized_input.row(token_index), input_columns,
                                                     block_size, group_size, up_output, optimization_flags);
            }
            float* destination = output.row(token_index)
                                 + first_output_column;
            apply_float8_gate_up_activation(destination, gate_output, up_output, group_size, activation,
                                            activation_limit, optimization_flags);
        }
    }
    return true;
}

} // namespace moe
} // namespace ncnn
