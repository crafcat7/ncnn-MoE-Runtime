#include "ops.h"

#include "activation.h"
#include "fastmath.h"
#include "kernels/cpu/cpu_macro_ops.h"
#include "mxfp4.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ops_internal.h"
#include "vector.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

bool cpu_mxfp4_q8_enabled(uint64_t optimization_flags) noexcept
{
    return has_flag(optimization_flags, OptimizationCpuMxfp4Q8) && mxfp4_q8_ready();
}

static float mxfp4_gated(float gate,
                         float up,
                         ExpertActivation activation,
                         float clamp_limit,
                         uint64_t optimization_flags,
                         bool approximate) noexcept
{
    // Callers pass FLT_MAX when no activation limit applies.
    gate = std::min(gate, clamp_limit);
    up = clamp_f32(up, -clamp_limit, clamp_limit);
    if (activation == ExpertActivation::Silu
        || activation == ExpertActivation::DeepSeekSwiGlu)
        return gate / (1.0f + float_approximate_exp(-gate)) * up;
    if (activation == ExpertActivation::GptOssSwiGlu)
        return (approximate ? float_silu(gate, 1.702f) : exact_scaled_silu(gate, 1.702f))
               * (up + 1.0f);
    // Already clamped above; the generic path must not clamp a second time.
    return expert_activation(gate, activation, 0.0f, optimization_flags) * up;
}

static bool support_experts_mxfp4(Span<const Mxfp4Task> tasks)
{
    for (const Mxfp4Task& task : tasks)
    {
        if (!task.gate_up
            || !task.down
            || !task.input
            || !task.output
            || task.input->rows() == 0
            || task.gate_up->dtype != DType::MxFp4
            || task.down->dtype != DType::MxFp4
            || task.gate_up->shape.size() != 2
            || task.down->shape.size() != 2
            || !task.gate_up->input_column_indices.empty()
            || !task.down->input_column_indices.empty()
            || task.gate_up->shape[0] % 2 != 0
            || task.gate_up->shape[1] != task.input->columns()
            || task.down->shape[1] != task.gate_up->shape[0] / 2
            || (task.activation != ExpertActivation::Silu
                && task.activation != ExpertActivation::GptOssSwiGlu
                && task.activation != ExpertActivation::DeepSeekSwiGlu
                && task.activation != ExpertActivation::Gelu
                && task.activation != ExpertActivation::GeluTanh))
        {
            return false;
        }
        if (task.gate_up_bias
            && (task.gate_up_bias->shape.size() != 1
                || task.gate_up_bias->shape[0] != task.gate_up->shape[0]))
        {
            return false;
        }
        if (task.down_bias
            && (task.down_bias->shape.size() != 1
                || task.down_bias->shape[0] != task.down->shape[0]))
        {
            return false;
        }
    }
    return true;
}

static void locate_mxfp4_group(uint64_t flat_index, Span<const Mxfp4Task> tasks, bool gate_stage, uint32_t pair_group_size, bool uniform,
                               uint64_t groups_per_task, size_t& task_index, uint32_t& local_index)
{
    if (uniform && groups_per_task != 0)
    {
        task_index = static_cast<size_t>(flat_index / groups_per_task);
        local_index = static_cast<uint32_t>(flat_index % groups_per_task);
        if (task_index < tasks.size())
            return;
    }

    uint64_t offset = 0;
    for (task_index = 0; task_index < tasks.size(); ++task_index)
    {
        const TensorData& matrix = gate_stage ? *tasks[task_index].gate_up : *tasks[task_index].down;
        const uint64_t work_items = gate_stage ? ((matrix.shape[0] / 2) + pair_group_size - 1) / pair_group_size
                                               : (((matrix.shape[0] + 1) / 2) + pair_group_size - 1) / pair_group_size;
        if (flat_index < offset + work_items)
        {
            local_index = static_cast<uint32_t>(flat_index - offset);
            return;
        }
        offset += work_items;
    }
    local_index = 0;
}

static void prepare_q8(Span<const Mxfp4Task> tasks, Mxfp4Scratch& buffers, size_t i)
{
    const ActivationBuffer& x = *tasks[i].input;
    std::vector<size_t>& owners = buffers.q8_input_owner;
    // Routed experts can share a buffer or receive copies of the same token.
    for (size_t j = 0; j < i; ++j)
    {
        if (owners[j] != j)
            continue;
        const ActivationBuffer& prev = *tasks[j].input;
        const bool single = x.rows() == 1 && prev.rows() == 1 && prev.columns() == x.columns();
        if (&prev == &x || (single && std::memcmp(prev.row(0), x.row(0), x.columns() * sizeof(float)) == 0))
        {
            owners[i] = j;
            return;
        }
    }
    owners[i] = i;
    mxfp4_q8_quantize_batch(x.row(0), x.columns(), x.rows(), x.columns(), buffers.q8_inputs[i]);
}

static bool forward_mxfp4_decode(Span<const Mxfp4Task> tasks, Mxfp4Scratch& buffers, uint64_t optimization_flags)
{
    if (buffers.activated.size() < tasks.size())
        buffers.activated.resize(tasks.size());
    std::vector<ActivationBuffer>& activated = buffers.activated;
    std::vector<ActivationBuffer>& packed_gate_up = buffers.packed_gate_up;
    std::vector<Mxfp4Q8Batch>& q8_inputs = buffers.q8_inputs;
    // Single-token AVX512 keeps the FP32 row-pair path.
    const bool use_q8 = cpu_mxfp4_q8_enabled(optimization_flags)
                        && mxfp4_kernel_kind() != MxFp4KernelKind::X86Avx512;
    const size_t invalid_q8_owner = tasks.size();
    std::vector<size_t>& q8_input_owner = buffers.q8_input_owner;
    std::vector<Mxfp4Q8Batch>& q8_activated = buffers.q8_activated;
    const bool packed = use_q8 && has_flag(optimization_flags, OptimizationCpuPackedWeights);
    if (packed)
    {
        if (packed_gate_up.size() < tasks.size())
            packed_gate_up.resize(tasks.size());
        buffers.gate_pack.resize(tasks.size());
        buffers.down_pack.resize(tasks.size());
    }
    if (use_q8)
    {
        if (buffers.q8_activated.size() < tasks.size())
            buffers.q8_activated.resize(tasks.size());
        // Keep quantized storage across calls, but rebuild ownership for this input.
        if (q8_inputs.size() < tasks.size())
            q8_inputs.resize(tasks.size());
        q8_input_owner.assign(tasks.size(), invalid_q8_owner);
    }
    const bool approximate_activation = has_flag(optimization_flags, OptimizationCpuFastSilu);
    const uint32_t tile = mxfp4_decode_row_pair_group_size();
    const uint32_t gate_tiles = (tasks[0].gate_up->shape[0] / 2 + tile - 1) / tile;
    const uint32_t down_tiles = ((tasks[0].down->shape[0] + 1) / 2 + tile - 1) / tile;
    bool uniform_gate = true;
    bool uniform_down = true;
    int64_t gate_count = 0;
    int64_t down_count = 0;
    uint64_t operation_count = 0;
    for (size_t task_index = 0; task_index < tasks.size(); ++task_index)
    {
        const Mxfp4Task& task = tasks[task_index];
        const uint32_t intermediate_size = task.gate_up->shape[0] / 2;
        activated[task_index].reset(1, intermediate_size, false);
        if (packed)
        {
            buffers.gate_pack[task_index] = mxfp4_pack(*task.gate_up, task.gate_up_operator);
            buffers.down_pack[task_index] = mxfp4_pack(*task.down, task.down_operator);
            if (buffers.gate_pack[task_index])
                packed_gate_up[task_index].reset(1, task.gate_up->shape[0], false);
        }
        if (use_q8 && intermediate_size % 32 == 0)
            q8_activated[task_index].reset(1, intermediate_size);
        if (use_q8 && task.input->columns() % 32 == 0)
            prepare_q8(tasks, buffers, task_index);
        task.output->reset(1, task.down->shape[0], false);
        const uint32_t ng = (intermediate_size + tile - 1) / tile;
        const uint32_t nd = ((task.down->shape[0] + 1) / 2 + tile - 1) / tile;
        gate_count += ng;
        down_count += nd;
        uniform_gate = uniform_gate && ng == gate_tiles;
        uniform_down = uniform_down && nd == down_tiles;
        const uint64_t gate_operations = static_cast<uint64_t>(task.gate_up->shape[0]) * task.gate_up->shape[1];
        const uint64_t down_operations = static_cast<uint64_t>(task.down->shape[0]) * task.down->shape[1];
        const uint64_t maximum_operations = std::numeric_limits<uint64_t>::max();
        operation_count += std::min(gate_operations, maximum_operations - operation_count);
        operation_count += std::min(down_operations, maximum_operations - operation_count);
    }

    const int group_team_size = cpu_linear_team_size(operation_count, DType::MxFp4);
#pragma omp parallel num_threads(group_team_size) if (group_team_size > 1)
    {
        if (packed)
        {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(tasks.size()); ++i)
            {
                if (!buffers.gate_pack[i])
                    continue;
                const Mxfp4Q8Batch& x = q8_inputs[q8_input_owner[i]];
                mxfp4_q8_packed_gemv(*buffers.gate_pack[i], x.row(0), x.row_scales(0), packed_gate_up[i].row(0));
            }
        }

#pragma omp for schedule(static)
        for (int64_t i = 0; i < gate_count; ++i)
        {
            size_t task_index;
            uint32_t group;
            locate_mxfp4_group(i, tasks, true, tile, uniform_gate, gate_tiles, task_index, group);
            const Mxfp4Task& task = tasks[task_index];
            const TensorData& matrix = *task.gate_up;
            const uint32_t input_columns = matrix.shape[1];
            const uint32_t blocks_per_row = input_columns / 32;
            const uint32_t intermediate_size = matrix.shape[0] / 2;
            const uint32_t first_column = group * tile;
            const uint32_t column_count = std::min(tile, intermediate_size - first_column);
            const size_t gate_row = static_cast<size_t>(first_column) * 2;
            const float clamp_limit = task.activation_limit > 0.0f
                                          ? task.activation_limit
                                          : std::numeric_limits<float>::max();
            float gates[2] = {};
            float linears[2] = {};
            if (packed && buffers.gate_pack[task_index])
            {
                for (uint32_t local_column = 0;
                     local_column < column_count;
                     ++local_column)
                {
                    const uint32_t column = first_column + local_column;
                    gates[local_column] = packed_gate_up[task_index].row(0)[column * 2];
                    linears[local_column] = packed_gate_up[task_index].row(0)[column * 2 + 1];
                }
            }
            else if (use_q8 && input_columns % 32 == 0)
            {
                const size_t input_owner = q8_input_owner[task_index];
                mxfp4_q8_matmul_row_pairs(matrix.mxfp4_blocks.data() + gate_row * input_columns / 2,
                                          matrix.mxfp4_scales.data() + gate_row * blocks_per_row,
                                          blocks_per_row,
                                          column_count,
                                          q8_inputs[input_owner].row(0),
                                          input_columns,
                                          q8_inputs[input_owner].row_scales(0),
                                          (input_columns + 31) / 32,
                                          1,
                                          gates,
                                          1,
                                          1,
                                          linears,
                                          1,
                                          1);
            }
            else
            {
                mxfp4_matmul_row_pairs(matrix.mxfp4_blocks.data() + gate_row * input_columns / 2,
                                       matrix.mxfp4_scales.data() + gate_row * blocks_per_row,
                                       blocks_per_row,
                                       column_count,
                                       task.input->row(0),
                                       task.input->columns(),
                                       1,
                                       gates,
                                       1,
                                       1,
                                       linears,
                                       1,
                                       1);
            }
            for (uint32_t local_column = 0; local_column < column_count; ++local_column)
            {
                const uint32_t column = first_column + local_column;
                const size_t local_gate_row = static_cast<size_t>(column) * 2;
                float gate = gates[local_column];
                float linear = linears[local_column];
                if (task.gate_up_bias)
                {
                    gate += tensor_value(*task.gate_up_bias, local_gate_row);
                    linear += tensor_value(*task.gate_up_bias, local_gate_row + 1);
                }
                activated[task_index].row(0)[column] = mxfp4_gated(gate, linear, task.activation,
                                                                   clamp_limit,
                                                                   optimization_flags,
                                                                   approximate_activation);
            }
        }

        if (use_q8)
        {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(tasks.size()); ++i)
            {
                const ActivationBuffer& x = activated[i];
                if (x.columns() % 32)
                    continue;
                Mxfp4Q8Batch& q = q8_activated[i];
                mxfp4_q8_quantize_batch(x.row(0), x.columns(), 1, x.columns(), q);
                if (!packed || !buffers.down_pack[i])
                    continue;
                const Mxfp4Task& task = tasks[i];
                float* dst = task.output->row(0);
                mxfp4_q8_packed_gemv(*buffers.down_pack[i], q.row(0), q.row_scales(0), dst);
                if (task.down_bias)
                {
                    for (uint32_t j = 0; j < task.down->shape[0]; ++j)
                        dst[j] += tensor_value(*task.down_bias, j);
                }
            }
        }

#pragma omp for schedule(static)
        for (int64_t i = 0; i < down_count; ++i)
        {
            size_t task_index;
            uint32_t group;
            locate_mxfp4_group(i, tasks, false, tile, uniform_down, down_tiles, task_index, group);
            if (packed && buffers.down_pack[task_index])
                continue;
            const Mxfp4Task& task = tasks[task_index];
            const TensorData& matrix = *task.down;
            const uint32_t input_columns = matrix.shape[1];
            const uint32_t blocks_per_row = input_columns / 32;
            const uint32_t first_pair = group * tile;
            const uint32_t full_pair_count = matrix.shape[0] / 2;
            const uint32_t pair_count = first_pair < full_pair_count ? std::min(tile, full_pair_count - first_pair) : 0;
            const uint32_t first_row = first_pair * 2;
            float* first_output = task.output->row(0) + first_row;
            if (pair_count != 0)
            {
                if (use_q8 && input_columns % 32 == 0)
                {
                    mxfp4_q8_matmul_row_pairs(matrix.mxfp4_blocks.data() + static_cast<size_t>(first_row) * input_columns / 2,
                                              matrix.mxfp4_scales.data() + static_cast<size_t>(first_row) * blocks_per_row,
                                              blocks_per_row,
                                              pair_count,
                                              q8_activated[task_index].row(0),
                                              activated[task_index].columns(),
                                              q8_activated[task_index].row_scales(0),
                                              (activated[task_index].columns() + 31) / 32,
                                              1,
                                              first_output,
                                              2,
                                              1,
                                              first_output + 1,
                                              2,
                                              1);
                }
                else
                {
                    mxfp4_matmul_row_pairs(matrix.mxfp4_blocks.data() + static_cast<size_t>(first_row) * input_columns / 2,
                                           matrix.mxfp4_scales.data() + static_cast<size_t>(first_row) * blocks_per_row, blocks_per_row, pair_count,
                                           activated[task_index].row(0), activated[task_index].columns(), 1, first_output, 2, 1, first_output + 1, 2, 1);
                }
                if (task.down_bias)
                {
                    for (uint32_t row = 0; row < pair_count * 2; ++row)
                    {
                        first_output[row] += tensor_value(*task.down_bias, first_row + row);
                    }
                }
            }
            const uint32_t odd_row = full_pair_count * 2;
            // Only the group containing the last unpaired row writes it.
            if (odd_row < matrix.shape[0] && pair_count < tile)
            {
                float* odd_output = task.output->row(0) + odd_row;
                if (use_q8 && input_columns % 32 == 0)
                {
                    odd_output[0] = mxfp4_q8_dot(matrix.mxfp4_blocks.data() + static_cast<size_t>(odd_row) * input_columns / 2,
                                                 matrix.mxfp4_scales.data() + static_cast<size_t>(odd_row) * blocks_per_row,
                                                 blocks_per_row,
                                                 q8_activated[task_index].row(0),
                                                 q8_activated[task_index].row_scales(0));
                }
                else
                {
                    odd_output[0] = mxfp4_dot(matrix.mxfp4_blocks.data() + static_cast<size_t>(odd_row) * input_columns / 2,
                                              matrix.mxfp4_scales.data() + static_cast<size_t>(odd_row) * blocks_per_row, blocks_per_row, activated[task_index].row(0));
                }
                if (task.down_bias)
                {
                    odd_output[0] += tensor_value(*task.down_bias, odd_row);
                }
            }
        }
    }
    buffers.gate_pack.clear();
    buffers.down_pack.clear();
    return true;
}

// Split gate/up pairs across two buffers. Down pairs share one output row.
static void mxfp4_gemm(const TensorData& w, const ActivationBuffer& x, const Mxfp4Q8Batch* q8,
                       uint32_t first, uint32_t count, ActivationBuffer& y, ActivationBuffer* up)
{
    const uint32_t step = up ? 1 : 2;
#if defined(__APPLE__)
    if (!q8 && gemm_blas(w, x, y, 1, first * step, count * step, up))
        return;
#endif

    const uint32_t blocks = x.columns() / 32;
    const size_t row = static_cast<size_t>(first) * 2;
    const uint8_t* data = w.mxfp4_blocks.data() + row * x.columns() / 2;
    const uint8_t* scales = w.mxfp4_scales.data() + row * blocks;
    float* a = y.row(0) + first * step;
    float* b = up ? up->row(0) + first : a + 1;
    if (q8)
        mxfp4_q8_matmul_row_pairs(data, scales, blocks, count, q8->row(0), x.columns(), q8->row_scales(0),
                                  blocks, x.rows(), a, step, y.columns(), b, step, y.columns());
    else
        mxfp4_matmul_row_pairs(data, scales, blocks, count, x.row(0), x.columns(), x.rows(),
                               a, step, y.columns(), b, step, y.columns());
}

bool forward_experts_mxfp4(Span<const Mxfp4Task> tasks, Mxfp4Scratch* scratch, uint64_t optimization_flags)
{
    if (!support_experts_mxfp4(tasks))
        return false;
    if (tasks.empty())
        return true;
    bool single_token = true;
    for (const Mxfp4Task& task : tasks)
    {
        if (task.input->rows() != 1)
            single_token = false;
    }
    Mxfp4Scratch local_scratch;
    Mxfp4Scratch& buffers = scratch ? *scratch : local_scratch;
    if (single_token)
        return forward_mxfp4_decode(tasks, buffers, optimization_flags);

    if (buffers.activated.size() < tasks.size())
        buffers.activated.resize(tasks.size());
    if (buffers.linear.size() < tasks.size())
        buffers.linear.resize(tasks.size());
    const bool use_q8 = cpu_mxfp4_q8_enabled(optimization_flags);

    const bool use_q8_single = mxfp4_kernel_kind() != MxFp4KernelKind::X86Avx512;
    std::vector<Mxfp4Q8Batch>& q8_inputs = buffers.q8_inputs;
    const size_t invalid_q8_owner = tasks.size();
    std::vector<size_t>& q8_input_owner = buffers.q8_input_owner;
    if (use_q8)
    {
        if (q8_inputs.size() < tasks.size())
            q8_inputs.resize(tasks.size());
        q8_input_owner.assign(tasks.size(), invalid_q8_owner);
        if (buffers.q8_activated.size() < tasks.size())
            buffers.q8_activated.resize(tasks.size());
    }
    std::vector<ActivationBuffer>& activated = buffers.activated;
    std::vector<ActivationBuffer>& linear = buffers.linear;
    std::vector<Mxfp4Q8Batch>& q8_activated = buffers.q8_activated;
    const bool approximate_activation = has_flag(optimization_flags, OptimizationCpuFastSilu);
    // Divide each expert into output tiles so a busy expert can use multiple workers.
    const uint32_t tile = 128;
    const uint32_t gate_tiles = (tasks[0].gate_up->shape[0] / 2 + tile - 1) / tile;
    const uint32_t down_tiles = ((tasks[0].down->shape[0] + 1) / 2 + tile - 1) / tile;
    bool uniform = true;
    int64_t gates = 0;
    int64_t downs = 0;
    uint64_t operation_count = 0;
    for (size_t task_index = 0; task_index < tasks.size(); ++task_index)
    {
        const Mxfp4Task& task = tasks[task_index];
        const uint32_t intermediate_size = task.gate_up->shape[0] / 2;
        activated[task_index].reset(task.input->rows(), intermediate_size, false);
        linear[task_index].reset(task.input->rows(), intermediate_size, false);
        // Match single-token decode on AVX512.
        const bool task_use_q8 = use_q8 && (task.input->rows() > 1 || use_q8_single);
        if (task_use_q8 && intermediate_size % 32 == 0)
            q8_activated[task_index].reset(task.input->rows(), intermediate_size);
        if (task_use_q8 && task.input->columns() % 32 == 0)
            prepare_q8(tasks, buffers, task_index);
        task.output->reset(task.input->rows(), task.down->shape[0], false);
        const uint32_t ng = (intermediate_size + tile - 1) / tile;
        const uint32_t nd = ((task.down->shape[0] + 1) / 2 + tile - 1) / tile;
        gates += ng;
        downs += nd;
        uniform = uniform && ng == gate_tiles && nd == down_tiles;
        const uint64_t gate_operations = static_cast<uint64_t>(task.gate_up->shape[0]) * task.gate_up->shape[1];
        const uint64_t down_operations = static_cast<uint64_t>(task.down->shape[0]) * task.down->shape[1];
        const uint64_t maximum_operations = std::numeric_limits<uint64_t>::max();
        operation_count += std::min(gate_operations, maximum_operations - operation_count);
        operation_count += std::min(down_operations, maximum_operations - operation_count);
    }

    const int group_team_size = cpu_linear_team_size(operation_count, DType::MxFp4);
#pragma omp parallel num_threads(group_team_size) if (group_team_size > 1)
    {
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < gates; ++i)
        {
            size_t task_index;
            uint32_t group;
            locate_mxfp4_group(i, tasks, true, tile, uniform, gate_tiles, task_index, group);
            const Mxfp4Task& task = tasks[task_index];
            const uint32_t first = group * tile;
            const uint32_t count = std::min(tile, task.gate_up->shape[0] / 2 - first);
            const size_t owner = use_q8 ? q8_input_owner[task_index] : invalid_q8_owner;
            const Mxfp4Q8Batch* q8 = owner == invalid_q8_owner ? nullptr : &q8_inputs[owner];
            mxfp4_gemm(*task.gate_up, *task.input, q8, first, count, activated[task_index], &linear[task_index]);
        }

        // Apply activation after all gate writes so SIMD tails stay independent
        // of the column partition and single-row tasks keep decode semantics.
#pragma omp for schedule(dynamic, 1)
        for (int64_t task_index = 0; task_index < static_cast<int64_t>(tasks.size()); ++task_index)
        {
            const size_t index = static_cast<size_t>(task_index);
            const Mxfp4Task& task = tasks[index];
            const bool use_vector_activation = approximate_activation
                                               && task.input->rows() > 1
                                               && task.gate_up_bias == nullptr
                                               && task.activation_limit <= 0.0f
                                               && (task.activation == ExpertActivation::Silu
                                                   || task.activation == ExpertActivation::DeepSeekSwiGlu
                                                   || task.activation == ExpertActivation::GptOssSwiGlu);
            const float clamp_limit = task.activation_limit > 0.0f
                                          ? task.activation_limit
                                          : std::numeric_limits<float>::max();
            for (size_t token_index = 0; token_index < task.input->rows(); ++token_index)
            {
                float* gate_values = activated[index].row(token_index);
                float* linear_values = linear[index].row(token_index);
                if (use_vector_activation)
                {
                    const float sigmoid_scale = task.activation == ExpertActivation::GptOssSwiGlu ? 1.702f : 1.0f;
                    const float up_offset = task.activation == ExpertActivation::GptOssSwiGlu ? 1.0f : 0.0f;
                    float_silu_mul(gate_values,
                                   gate_values,
                                   linear_values,
                                   sigmoid_scale,
                                   up_offset,
                                   static_cast<uint32_t>(task.gate_up->shape[0] / 2));
                    continue;
                }
                for (uint32_t column = 0; column < task.gate_up->shape[0] / 2; ++column)
                {
                    const size_t gate_row = static_cast<size_t>(column) * 2;
                    float gate = gate_values[column];
                    float up = linear_values[column];
                    if (task.gate_up_bias)
                    {
                        gate += tensor_value(*task.gate_up_bias, gate_row);
                        up += tensor_value(*task.gate_up_bias, gate_row + 1);
                    }
                    gate_values[column] = mxfp4_gated(gate, up, task.activation,
                                                      clamp_limit,
                                                      optimization_flags,
                                                      approximate_activation);
                }
            }
            if (use_q8 && (task.input->rows() > 1 || use_q8_single) && activated[index].columns() % 32 == 0)
            {
                const ActivationBuffer& x = activated[index];
                mxfp4_q8_quantize_batch(x.row(0), x.columns(), x.rows(), x.columns(), q8_activated[index]);
            }
        }

#pragma omp for schedule(dynamic, 1) nowait
        for (int64_t i = 0; i < downs; ++i)
        {
            size_t task_index;
            uint32_t group;
            locate_mxfp4_group(i, tasks, false, tile, uniform, down_tiles, task_index, group);
            const Mxfp4Task& task = tasks[task_index];
            const TensorData& matrix = *task.down;
            const uint32_t local_begin = group * tile;
            const uint32_t local_end = std::min(local_begin + tile, matrix.shape[0] / 2);
            if (local_begin == local_end)
                continue;
            const bool quantize = use_q8 && (task.input->rows() > 1 || use_q8_single) && matrix.shape[1] % 32 == 0;
            mxfp4_gemm(matrix, activated[task_index], quantize ? &q8_activated[task_index] : nullptr,
                       local_begin, local_end - local_begin, *task.output, nullptr);
            if (task.down_bias)
            {
                for (size_t token_index = 0; token_index < task.output->rows(); ++token_index)
                {
                    float* output = task.output->row(token_index);
                    for (uint64_t row_pair = local_begin; row_pair < local_end; ++row_pair)
                    {
                        const size_t row = static_cast<size_t>(row_pair) * 2;
                        output[row] += tensor_value(*task.down_bias, row);
                        output[row + 1] += tensor_value(*task.down_bias, row + 1);
                    }
                }
            }
        }
    }

    for (size_t task_index = 0; task_index < tasks.size(); ++task_index)
    {
        const Mxfp4Task& task = tasks[task_index];
        const TensorData& matrix = *task.down;
        if (matrix.shape[0] % 2 == 0)
            continue;
        const uint32_t row = matrix.shape[0] - 1;
        const uint32_t blocks_per_row = matrix.shape[1] / 32;
        const bool task_use_q8 = use_q8 && (task.input->rows() > 1 || use_q8_single);
        if (task_use_q8 && matrix.shape[1] % 32 == 0)
        {
            mxfp4_q8_gemm_row(matrix.mxfp4_blocks.data() + static_cast<size_t>(row) * matrix.shape[1] / 2,
                              matrix.mxfp4_scales.data() + static_cast<size_t>(row) * blocks_per_row,
                              blocks_per_row,
                              q8_activated[task_index].row(0),
                              activated[task_index].columns(),
                              q8_activated[task_index].row_scales(0),
                              (activated[task_index].columns() + 31) / 32,
                              activated[task_index].rows(),
                              task.output->row(0) + row,
                              task.output->columns());
        }
        else
        {
            mxfp4_gemm_row(matrix.mxfp4_blocks.data() + static_cast<size_t>(row) * matrix.shape[1] / 2,
                           matrix.mxfp4_scales.data() + static_cast<size_t>(row) * blocks_per_row,
                           blocks_per_row,
                           activated[task_index].row(0),
                           activated[task_index].columns(),
                           activated[task_index].rows(),
                           task.output->row(0) + row,
                           task.output->columns());
        }
        if (task.down_bias)
        {
            const float bias = tensor_value(*task.down_bias, row);
            for (size_t token_index = 0; token_index < task.output->rows(); ++token_index)
                task.output->row(token_index)[row] += bias;
        }
    }
    return true;
}

void forward_gate_up_mxfp4(const TensorData& matrix, const TensorData* bias, const ActivationBuffer& input, ExpertActivation activation, float activation_limit,
                           ActivationBuffer& output, uint64_t optimization_flags, ActivationBuffer* scratch)
{
    if (!matrix.input_column_indices.empty())
        throw std::runtime_error("MXFP4 fused gate/up does not support input column maps");
    assert(!scratch || (scratch != &input && scratch != &output && scratch->dtype() == DType::Float32));
    assert(&input != &output && input.dtype() == DType::Float32 && output.dtype() == DType::Float32);
    assert(matrix.dtype == DType::MxFp4 && matrix.shape.size() == 2);
    assert(matrix.shape[0] % 2 == 0 && matrix.shape[1] == input.columns());
    const bool approximate_activation = has_flag(optimization_flags, OptimizationCpuFastSilu);
    const float clamp_limit = activation_limit > 0.0f
                                  ? activation_limit
                                  : std::numeric_limits<float>::max();
    const uint32_t intermediate_size = matrix.shape[0] / 2;
    const uint32_t input_columns = matrix.shape[1];
    const uint32_t blocks_per_row = input_columns / 32;
    if (bias)
        assert(bias->shape.size() == 1 && bias->shape[0] == matrix.shape[0]);

    output.reset(input.rows(), intermediate_size, false);
    const int8_t* codes = nullptr;
    const float* input_scales = nullptr;
    const bool use_q8 = cpu_mxfp4_q8_enabled(optimization_flags)
                        && input_columns % 32 == 0;
    if (use_q8)
    {
        static thread_local Mxfp4Q8Batch q8_input;
        mxfp4_q8_quantize_batch(input.row(0),
                                input.columns(),
                                input.rows(),
                                input_columns,
                                q8_input);
        codes = q8_input.row(0);
        input_scales = q8_input.row_scales(0);
    }
    const auto matmul_rows2 = [&](const uint8_t* first_packed,
                                  const uint8_t* first_scales,
                                  const uint8_t* second_packed,
                                  const uint8_t* second_scales,
                                  uint32_t block_count,
                                  const float* float_input,
                                  size_t input_stride,
                                  size_t token_count,
                                  float* first_output,
                                  size_t first_output_stride,
                                  float* second_output,
                                  size_t second_output_stride) {
        if (use_q8)
        {
            mxfp4_q8_matmul_rows2(first_packed,
                                  first_scales,
                                  second_packed,
                                  second_scales,
                                  block_count,
                                  codes,
                                  input.columns(),
                                  input_scales,
                                  (input_columns + 31) / 32,
                                  token_count,
                                  first_output,
                                  first_output_stride,
                                  second_output,
                                  second_output_stride);
        }
        else
        {
            mxfp4_matmul_rows2(first_packed,
                               first_scales,
                               second_packed,
                               second_scales,
                               block_count,
                               float_input,
                               input_stride,
                               token_count,
                               first_output,
                               first_output_stride,
                               second_output,
                               second_output_stride);
        }
    };
    const auto matmul_row_pairs = [&](const uint8_t* packed,
                                      const uint8_t* scales,
                                      uint32_t block_count,
                                      uint32_t row_pair_count,
                                      const float* float_input,
                                      size_t input_stride,
                                      size_t token_count,
                                      float* first_output,
                                      size_t first_pair_stride,
                                      size_t first_token_stride,
                                      float* second_output,
                                      size_t second_pair_stride,
                                      size_t second_token_stride) {
        if (use_q8)
        {
            mxfp4_q8_matmul_row_pairs(packed,
                                      scales,
                                      block_count,
                                      row_pair_count,
                                      codes,
                                      input.columns(),
                                      input_scales,
                                      (input_columns + 31) / 32,
                                      token_count,
                                      first_output,
                                      first_pair_stride,
                                      first_token_stride,
                                      second_output,
                                      second_pair_stride,
                                      second_token_stride);
        }
        else
        {
            mxfp4_matmul_row_pairs(packed,
                                   scales,
                                   block_count,
                                   row_pair_count,
                                   float_input,
                                   input_stride,
                                   token_count,
                                   first_output,
                                   first_pair_stride,
                                   first_token_stride,
                                   second_output,
                                   second_pair_stride,
                                   second_token_stride);
        }
    };

    const uint64_t work = static_cast<uint64_t>(input_columns) * matrix.shape[0] * input.rows();
    const int linear_team_size = cpu_linear_team_size(work, DType::MxFp4);

    // Keep the row-pair producer and apply the activation epilogue in chunks.
    if (input.rows() == 1)
    {
        const uint32_t pair_chunk_size = 16;
        const int64_t pair_group_count = (static_cast<int64_t>(intermediate_size) + pair_chunk_size - 1)
                                         / pair_chunk_size;
        const bool fast = has_flag(optimization_flags, OptimizationCpuFastSilu)
                          && !bias && activation_limit <= 0.0f
                          && (activation == ExpertActivation::Silu || activation == ExpertActivation::DeepSeekSwiGlu
                              || activation == ExpertActivation::GptOssSwiGlu);
#pragma omp parallel for schedule(static) num_threads(linear_team_size) if (linear_team_size > 1)
        for (int64_t pair_group = 0; pair_group < pair_group_count; ++pair_group)
        {
            const uint32_t first_column = static_cast<uint32_t>(pair_group) * pair_chunk_size;
            const uint32_t pair_count = std::min(pair_chunk_size, intermediate_size - first_column);
            const size_t first_row = static_cast<size_t>(first_column) * 2;
            float linear[pair_chunk_size];
            matmul_row_pairs(matrix.mxfp4_blocks.data() + first_row * input_columns / 2,
                             matrix.mxfp4_scales.data() + first_row * blocks_per_row,
                             blocks_per_row,
                             pair_count,
                             input.row(0),
                             input.columns(),
                             1,
                             output.row(0) + first_column,
                             1,
                             output.columns(),
                             linear,
                             1,
                             1);

            if (fast)
            {
                const float sigmoid_scale = activation == ExpertActivation::GptOssSwiGlu ? 1.702f : 1.0f;
                const float up_offset = activation == ExpertActivation::GptOssSwiGlu ? 1.0f : 0.0f;
                float_silu_mul(output.row(0) + first_column,
                               output.row(0) + first_column,
                               linear,
                               sigmoid_scale,
                               up_offset,
                               pair_count);
                continue;
            }

            for (uint32_t local_column = 0; local_column < pair_count;
                 ++local_column)
            {
                const uint32_t column = first_column + local_column;
                const size_t gate_row = static_cast<size_t>(column) * 2;
                float gate = output.row(0)[column];
                float up = linear[local_column];
                if (bias)
                {
                    gate += tensor_value(*bias, gate_row);
                    up += tensor_value(*bias, gate_row + 1);
                }
                output.row(0)[column] = mxfp4_gated(gate, up, activation, clamp_limit,
                                                    optimization_flags, approximate_activation);
            }
        }
        return;
    }

    ActivationBuffer local_scratch;
    ActivationBuffer& linear_scratch = scratch ? *scratch : local_scratch;
    linear_scratch.reset(input.rows(), static_cast<uint32_t>(linear_team_size), false);
    const int64_t parallel_columns = static_cast<int64_t>(intermediate_size);
#pragma omp parallel for num_threads(linear_team_size) if (linear_team_size > 1)
    for (int64_t column = 0; column < parallel_columns; ++column)
    {
        const size_t gate_row = static_cast<size_t>(column) * 2;
        const size_t up_row = gate_row + 1;
        const uint8_t* gate_blocks = matrix.mxfp4_blocks.data() + gate_row * input_columns / 2;
        const uint8_t* up_blocks = matrix.mxfp4_blocks.data() + up_row * input_columns / 2;
        const uint8_t* gate_scales = matrix.mxfp4_scales.data() + gate_row * blocks_per_row;
        const uint8_t* up_scales = matrix.mxfp4_scales.data() + up_row * blocks_per_row;
        const float gate_bias = bias ? tensor_value(*bias, gate_row) : 0.0f;
        const float up_bias = bias ? tensor_value(*bias, up_row) : 0.0f;
        size_t scratch_worker = 0;
#if defined(_OPENMP)
        scratch_worker = static_cast<size_t>(omp_get_thread_num());
#endif
        float* linear = linear_scratch.row(0) + scratch_worker * input.rows();
        matmul_rows2(gate_blocks, gate_scales, up_blocks, up_scales, blocks_per_row, input.row(0), input.columns(), input.rows(),
                     output.row(0) + column, output.columns(), linear, 1);
        for (size_t token_index = 0; token_index < input.rows(); ++token_index)
        {
            const float gate = output.row(token_index)[column] + gate_bias;
            const float up = linear[token_index] + up_bias;
            output.row(token_index)[column] = mxfp4_gated(gate, up, activation, clamp_limit,
                                                          optimization_flags, approximate_activation);
        }
    }
}

} // namespace moe
} // namespace ncnn
