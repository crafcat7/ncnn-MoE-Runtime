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
    return has_flag(optimization_flags,
                    OptimizationCpuMxfp4Q8)
           && mxfp4_q8_kernel_available();
}

static float mxfp4_gated(float gate,
                         float up,
                         ExpertActivation activation,
                         float clamp_limit,
                         uint64_t optimization_flags,
                         bool approximate) noexcept
{
    // Branch-less clamp: callers pass FLT_MAX when no activation limit applies.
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

static int mxfp4_group_threads(uint64_t operation_count) noexcept
{
#if defined(_OPENMP)
    static const uint64_t minimum_operations_per_thread = 128 * 1024;
    const int maximum_threads = static_cast<int>(cpu_linear_num_threads());
    const uint64_t useful_threads = std::max<uint64_t>(1, (operation_count + minimum_operations_per_thread - 1) / minimum_operations_per_thread);
    return std::max(1, std::min(maximum_threads, static_cast<int>(std::min<uint64_t>(useful_threads, static_cast<uint64_t>(std::numeric_limits<int>::max())))));
#else
    (void)operation_count;
    return 1;
#endif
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

static size_t find_q8_owner(Span<const Mxfp4Task> tasks,
                            Span<const size_t> owners,
                            size_t task_index,
                            size_t invalid_owner) noexcept
{
    const Mxfp4Task& task = tasks[task_index];
    if (!task.input)
        return task_index;

    const size_t row_bytes = task.input->rows() == 1
                                 ? static_cast<size_t>(task.input->columns()) * sizeof(float)
                                 : 0;
    for (size_t previous = 0; previous < task_index; ++previous)
    {
        if (owners[previous] == invalid_owner || !tasks[previous].input)
            continue;
        const ActivationBuffer& candidate = *tasks[previous].input;
        if (&candidate == task.input)
            return owners[previous];
        if (task.input->rows() != 1 || candidate.rows() != 1
            || candidate.columns() != task.input->columns())
            continue;
        if (candidate.row(0) == task.input->row(0)
            || std::memcmp(candidate.row(0), task.input->row(0), row_bytes) == 0)
            return owners[previous];
    }
    return task_index;
}

static void clear_mxfp4_packed_weights(Mxfp4Scratch& scratch) noexcept
{
    for (size_t i = 0; i < scratch.q8_down_packed.size(); ++i)
        scratch.q8_down_packed[i] = 0;
}

const Mxfp4Q8PackedMatrix*
get_mxfp4_q8_packed_weights(const TensorData& matrix,
                            AtomicPtr* sidecar,
                            Mxfp4Q8PackedMatrix* fallback_storage,
                            uint32_t block_count,
                            size_t row_count)
{
    // steady-state read is lock-free via AtomicPtr
    if (sidecar != 0)
    {
        const Mxfp4Q8PackedMatrix* fast = static_cast<const Mxfp4Q8PackedMatrix*>(sidecar->load());
        if (fast != 0 && fast->valid() && fast->rows == row_count && fast->block_count == block_count)
            return fast;
    }
    else
    {
        if (fallback_storage == 0)
            return 0;
        if (!mxfp4_q8_pack_weights(matrix.mxfp4_blocks.data(),
                                   matrix.mxfp4_scales.data(),
                                   block_count,
                                   row_count,
                                   *fallback_storage))
        {
            return 0;
        }
        return fallback_storage;
    }

    static Mutex build_locks[64];
    const uintptr_t storage_key = reinterpret_cast<uintptr_t>(matrix.mxfp4_blocks.data());
    Mutex& build_mutex = build_locks[(storage_key >> 6) & 63u];
    build_mutex.lock();
    const Mxfp4Q8PackedMatrix* result = 0;
    Mxfp4Q8PackedMatrix* packed = 0;
    try
    {
        const Mxfp4Q8PackedMatrix* cached = static_cast<const Mxfp4Q8PackedMatrix*>(sidecar->load());
        if (cached != 0 && cached->valid() && cached->rows == row_count && cached->block_count == block_count)
        {
            result = cached;
        }
        else
        {
            packed = new Mxfp4Q8PackedMatrix();
            if (mxfp4_q8_pack_weights(matrix.mxfp4_blocks.data(),
                                      matrix.mxfp4_scales.data(),
                                      block_count,
                                      row_count,
                                      *packed))
            {
                sidecar->store(packed);
                result = packed;
                packed = 0;
            }
        }
    }
    catch (...)
    {
        delete packed;
        build_mutex.unlock();
        throw;
    }
    delete packed;
    build_mutex.unlock();
    return result;
}

static bool forward_mxfp4_decode_impl(Span<const Mxfp4Task> tasks,
                                      Mxfp4Scratch& buffers,
                                      uint64_t optimization_flags)
{
    if (buffers.activated.size() < tasks.size())
        buffers.activated.resize(tasks.size());
    if (buffers.packed_gate_up.size() < tasks.size())
        buffers.packed_gate_up.resize(tasks.size());
    std::vector<ActivationBuffer>& activated = buffers.activated;
    std::vector<ActivationBuffer>& packed_gate_up = buffers.packed_gate_up;
    std::vector<Mxfp4Q8Batch>& q8_inputs = buffers.q8_inputs;
    // Single-token AVX512 keeps the FP32 row-pair path.
    const bool use_q8 = cpu_mxfp4_q8_enabled(optimization_flags)
                        && mxfp4_kernel_kind() != MxFp4KernelKind::X86Avx512;
    const size_t invalid_q8_owner = tasks.size();
    std::vector<size_t>& q8_input_owner = buffers.q8_input_owner;
    std::vector<Mxfp4Q8Batch>& q8_activated = buffers.q8_activated;
    std::vector<uint8_t>& q8_down_enabled = buffers.q8_down_enabled;
    std::vector<uint8_t>& q8_gate_packed = buffers.q8_gate_packed;
    std::vector<const Mxfp4Q8PackedMatrix*>& q8_down_packed = buffers.q8_down_packed;
    std::vector<Mxfp4Q8PackedMatrix>& q8_down_fallback = buffers.q8_down_fallback;
    if (q8_down_enabled.size() < tasks.size())
        q8_down_enabled.resize(tasks.size(), 0);
    if (q8_gate_packed.size() < tasks.size())
        q8_gate_packed.resize(tasks.size(), 0);
    if (q8_down_packed.size() < tasks.size())
        q8_down_packed.resize(tasks.size(), 0);
    if (q8_down_fallback.size() < tasks.size())
        q8_down_fallback.resize(tasks.size());
    std::fill(q8_down_enabled.begin(), q8_down_enabled.end(), uint8_t{0});
    std::fill(q8_gate_packed.begin(), q8_gate_packed.end(), uint8_t{0});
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
    const uint32_t pair_group_size = mxfp4_decode_row_pair_group_size();
    uint64_t gate_pair_group_count = 0;
    uint64_t down_pair_group_count = 0;
    uint64_t uniform_gate_pair_group_count = 0;
    uint64_t uniform_down_pair_group_count = 0;
    bool uniform_gate_pair_groups = true;
    bool uniform_down_pair_groups = true;
    uint64_t operation_count = 0;
    for (size_t task_index = 0; task_index < tasks.size(); ++task_index)
    {
        const Mxfp4Task& task = tasks[task_index];
        const uint32_t intermediate_size = task.gate_up->shape[0] / 2;
        activated[task_index].reset(1, intermediate_size, false);
        if (use_q8 && intermediate_size % 32 == 0)
        {
            q8_down_enabled[task_index] = 1;
            const CpuOperatorArtifacts* down_art = cpu_artifacts(task.down_operator);
            if (has_flag(optimization_flags, OptimizationCpuPackedWeights)
                && (!down_art || down_art->allows_cpu_pack())
                && task.down->shape[0] >= 4
                && mxfp4_q8_ready())
            {
                q8_down_packed[task_index] = get_mxfp4_q8_packed_weights(*task.down,
                                                                         down_art ? &down_art->mxfp4_q8_packed : 0,
                                                                         &q8_down_fallback[task_index],
                                                                         intermediate_size / 32,
                                                                         task.down->shape[0]);
            }
        }
        if (use_q8 && task.input->columns() % 32 == 0)
        {
            const size_t input_owner = find_q8_owner(tasks,
                                                     q8_input_owner,
                                                     task_index,
                                                     invalid_q8_owner);
            q8_input_owner[task_index] = input_owner;
            if (input_owner == task_index)
            {
                mxfp4_q8_quantize_batch(task.input->row(0),
                                        task.input->columns(),
                                        1,
                                        task.input->columns(),
                                        q8_inputs[input_owner]);
            }
            const CpuOperatorArtifacts* gate_art = cpu_artifacts(task.gate_up_operator);
            if (has_flag(optimization_flags, OptimizationCpuPackedWeights)
                && (!gate_art || gate_art->allows_cpu_pack())
                && task.gate_up->shape[0] >= 4
                && mxfp4_q8_ready())
            {
                q8_gate_packed[task_index] = 1;
            }
        }
        task.output->reset(1, task.down->shape[0], false);
        const uint64_t task_gate_pair_groups = (intermediate_size + pair_group_size - 1) / pair_group_size;
        const uint64_t task_down_pair_groups = ((task.down->shape[0] + 1) / 2 + pair_group_size - 1) / pair_group_size;
        gate_pair_group_count += task_gate_pair_groups;
        down_pair_group_count += task_down_pair_groups;
        if (task_index == 0)
        {
            uniform_gate_pair_group_count = task_gate_pair_groups;
            uniform_down_pair_group_count = task_down_pair_groups;
        }
        else
        {
            uniform_gate_pair_groups = uniform_gate_pair_groups && task_gate_pair_groups == uniform_gate_pair_group_count;
            uniform_down_pair_groups = uniform_down_pair_groups && task_down_pair_groups == uniform_down_pair_group_count;
        }
        const uint64_t gate_operations = static_cast<uint64_t>(task.gate_up->shape[0]) * task.gate_up->shape[1];
        const uint64_t down_operations = static_cast<uint64_t>(task.down->shape[0]) * task.down->shape[1];
        const uint64_t maximum_operations = std::numeric_limits<uint64_t>::max();
        if (gate_operations > maximum_operations - down_operations)
        {
            operation_count = std::numeric_limits<uint64_t>::max();
        }
        else
        {
            const uint64_t task_operations = gate_operations + down_operations;
            if (operation_count > maximum_operations - task_operations)
            {
                operation_count = maximum_operations;
            }
            else
            {
                operation_count += task_operations;
            }
        }
    }

    const int group_team_size = mxfp4_group_threads(operation_count);
    const bool parallelize_group = group_team_size > 1 && allow_openmp_parallel_region();
    const int64_t parallel_gate_pair_groups = static_cast<int64_t>(gate_pair_group_count);
    const int64_t parallel_down_pair_groups = static_cast<int64_t>(down_pair_group_count);
#pragma omp parallel num_threads(group_team_size) if (parallelize_group)
    {
#pragma omp for schedule(static)
        for (int64_t task_index = 0;
             task_index < static_cast<int64_t>(tasks.size());
             ++task_index)
        {
            if (!q8_gate_packed[static_cast<size_t>(task_index)])
                continue;
            const Mxfp4Task& task = tasks[static_cast<size_t>(task_index)];
            const size_t input_owner = q8_input_owner[static_cast<size_t>(task_index)];
            const CpuOperatorArtifacts* gate_art = cpu_artifacts(task.gate_up_operator);
            Mxfp4Q8PackedMatrix gate_fallback;
            const Mxfp4Q8PackedMatrix*
                packed_weights = get_mxfp4_q8_packed_weights(*task.gate_up,
                                                             gate_art ? &gate_art->mxfp4_q8_packed : 0,
                                                             &gate_fallback,
                                                             task.input->columns() / 32,
                                                             task.gate_up->shape[0]);
            if (!packed_weights)
            {
                q8_gate_packed[static_cast<size_t>(task_index)] = 0;
                continue;
            }
            packed_gate_up[static_cast<size_t>(task_index)].reset(1,
                                                                  task.gate_up->shape[0],
                                                                  false);
            mxfp4_q8_packed_gemv(*packed_weights,
                                 q8_inputs[input_owner].row(0),
                                 q8_inputs[input_owner].row_scales(0),
                                 packed_gate_up[static_cast<size_t>(task_index)].row(0));
        }

#pragma omp for schedule(static)
        for (int64_t flat_group = 0; flat_group < parallel_gate_pair_groups; ++flat_group)
        {
            size_t task_index = 0;
            uint32_t pair_group = 0;
            locate_mxfp4_group(static_cast<uint64_t>(flat_group), tasks, true, pair_group_size, uniform_gate_pair_groups, uniform_gate_pair_group_count,
                               task_index, pair_group);
            const Mxfp4Task& task = tasks[task_index];
            const TensorData& matrix = *task.gate_up;
            const uint32_t input_columns = matrix.shape[1];
            const uint32_t blocks_per_row = input_columns / 32;
            const uint32_t intermediate_size = matrix.shape[0] / 2;
            const uint32_t first_column = pair_group * pair_group_size;
            const uint32_t column_count = std::min<uint32_t>(pair_group_size, intermediate_size - first_column);
            const size_t gate_row = static_cast<size_t>(first_column) * 2;
            const float clamp_limit = task.activation_limit > 0.0f
                                          ? task.activation_limit
                                          : std::numeric_limits<float>::max();
            float gates[2] = {};
            float linears[2] = {};
            if (q8_gate_packed[task_index])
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
            for (int64_t task_index = 0;
                 task_index < static_cast<int64_t>(tasks.size());
                 ++task_index)
            {
                if (q8_down_enabled[static_cast<size_t>(task_index)])
                {
                    const ActivationBuffer& task_activated = activated[static_cast<size_t>(task_index)];
                    mxfp4_q8_quantize_batch(task_activated.row(0),
                                            task_activated.columns(),
                                            task_activated.rows(),
                                            task_activated.columns(),
                                            q8_activated[static_cast<size_t>(task_index)]);
                }
            }
        }

#pragma omp for schedule(static)
        for (int64_t task_index = 0;
             task_index < static_cast<int64_t>(tasks.size());
             ++task_index)
        {
            if (!q8_down_packed[static_cast<size_t>(task_index)])
                continue;
            const Mxfp4Task& task = tasks[static_cast<size_t>(task_index)];
            mxfp4_q8_packed_gemv(*q8_down_packed[static_cast<size_t>(task_index)],
                                 q8_activated[static_cast<size_t>(task_index)].row(0),
                                 q8_activated[static_cast<size_t>(task_index)].row_scales(0),
                                 task.output->row(0));
        }

#pragma omp for schedule(static)
        for (int64_t flat_group = 0; flat_group < parallel_down_pair_groups; ++flat_group)
        {
            size_t task_index = 0;
            uint32_t pair_group = 0;
            locate_mxfp4_group(static_cast<uint64_t>(flat_group), tasks, false, pair_group_size, uniform_down_pair_groups, uniform_down_pair_group_count,
                               task_index, pair_group);
            const Mxfp4Task& task = tasks[task_index];
            const TensorData& matrix = *task.down;
            const uint32_t input_columns = matrix.shape[1];
            const uint32_t blocks_per_row = input_columns / 32;
            const uint32_t first_pair = pair_group * pair_group_size;
            const uint32_t full_pair_count = matrix.shape[0] / 2;
            const uint32_t pair_count = first_pair < full_pair_count ? std::min<uint32_t>(pair_group_size, full_pair_count - first_pair) : 0;
            const uint32_t first_row = first_pair * 2;
            float* first_output = task.output->row(0) + first_row;
            if (pair_count != 0)
            {
                if (q8_down_packed[task_index])
                {
                    // The complete down projection was written above.
                }
                else if (q8_down_enabled[task_index])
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
            if (odd_row < matrix.shape[0] && first_pair + pair_count == full_pair_count)
            {
                float* odd_output = task.output->row(0) + odd_row;
                if (q8_down_packed[task_index])
                {
                    // The packed GEMV already produced the odd output row.
                }
                else if (q8_down_enabled[task_index])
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
    return true;
}

static bool forward_mxfp4_decode(Span<const Mxfp4Task> tasks,
                                 Mxfp4Scratch* scratch,
                                 uint64_t optimization_flags)
{
    Mxfp4Scratch local_scratch;
    Mxfp4Scratch& buffers = scratch ? *scratch : local_scratch;
    clear_mxfp4_packed_weights(buffers);
    bool status = false;
    try
    {
        status = forward_mxfp4_decode_impl(tasks, buffers, optimization_flags);
    }
    catch (...)
    {
        clear_mxfp4_packed_weights(buffers);
        throw;
    }
    clear_mxfp4_packed_weights(buffers);
    return status;
}

static uint64_t exact_row_hash(const float* values, uint32_t count) noexcept
{
    uint64_t hash = UINT64_C(1469598103934665603);
    for (uint32_t index = 0; index < count; ++index)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, values + index, sizeof(bits));
        hash ^= bits;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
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
    if (single_token)
    {
        if (scratch)
        {
            scratch->physical_input_rows.assign(tasks.size(), 1);
            if (scratch->unique_row_maps.size() < tasks.size())
                scratch->unique_row_maps.resize(tasks.size());
            for (size_t task_index = 0; task_index < tasks.size(); ++task_index)
                scratch->unique_row_maps[task_index].clear();
        }
        return forward_mxfp4_decode(tasks, scratch, optimization_flags);
    }

    Mxfp4Scratch local_scratch;
    Mxfp4Scratch& buffers = scratch ? *scratch : local_scratch;
    if (buffers.unique_input.size() < tasks.size())
        buffers.unique_input.resize(tasks.size());
    if (buffers.unique_output.size() < tasks.size())
        buffers.unique_output.resize(tasks.size());
    if (buffers.unique_row_maps.size() < tasks.size())
        buffers.unique_row_maps.resize(tasks.size());
    buffers.effective_tasks.assign(tasks.begin(), tasks.end());
    buffers.physical_input_rows.resize(tasks.size());
    std::vector<uint32_t>& representatives = buffers.representatives;
    std::vector<uint64_t>& representative_hashes = buffers.representative_hashes;
    for (size_t task_index = 0; task_index < tasks.size(); ++task_index)
    {
        const Mxfp4Task& task = tasks[task_index];
        std::vector<uint32_t>& row_map = buffers.unique_row_maps[task_index];
        row_map.clear();
        if (!task.input || task.input->rows() <= 1)
        {
            buffers.physical_input_rows[task_index] = task.input
                                                          ? static_cast<uint32_t>(task.input->rows())
                                                          : 0;
            continue;
        }

        representatives.clear();
        representative_hashes.clear();
        representatives.reserve(task.input->rows());
        representative_hashes.reserve(task.input->rows());
        row_map.resize(task.input->rows());
        const size_t row_bytes = static_cast<size_t>(task.input->columns()) * sizeof(float);
        for (size_t row = 0; row < task.input->rows(); ++row)
        {
            uint32_t selected = static_cast<uint32_t>(representatives.size());
            const uint64_t row_hash = exact_row_hash(task.input->row(row), task.input->columns());
            for (size_t unique_row = 0; unique_row < representatives.size(); ++unique_row)
            {
                if (representative_hashes[unique_row] == row_hash
                    && std::memcmp(task.input->row(row),
                                   task.input->row(representatives[unique_row]),
                                   row_bytes)
                           == 0)
                {
                    selected = static_cast<uint32_t>(unique_row);
                    break;
                }
            }
            if (selected == representatives.size())
            {
                representatives.push_back(static_cast<uint32_t>(row));
                representative_hashes.push_back(row_hash);
            }
            row_map[row] = selected;
        }
        buffers.physical_input_rows[task_index] = static_cast<uint32_t>(representatives.size());
        if (representatives.size() == task.input->rows())
        {
            row_map.clear();
            continue;
        }

        ActivationBuffer& unique_input = buffers.unique_input[task_index];
        unique_input.reset(representatives.size(), task.input->columns(), false);
        for (size_t unique_row = 0; unique_row < representatives.size(); ++unique_row)
        {
            std::copy_n(task.input->row(representatives[unique_row]),
                        task.input->columns(),
                        unique_input.row(unique_row));
        }
        buffers.effective_tasks[task_index].input = &unique_input;
        buffers.effective_tasks[task_index].output = &buffers.unique_output[task_index];
    }
    representatives.clear();
    representative_hashes.clear();
    const Span<const Mxfp4Task> execution_tasks = buffers.effective_tasks;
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
    uint64_t gate_column_count = 0;
    uint64_t down_row_pair_count = 0;
    uint64_t operation_count = 0;
    for (size_t task_index = 0; task_index < execution_tasks.size(); ++task_index)
    {
        const Mxfp4Task& task = execution_tasks[task_index];
        const uint32_t intermediate_size = task.gate_up->shape[0] / 2;
        activated[task_index].reset(task.input->rows(), intermediate_size, false);
        linear[task_index].reset(task.input->rows(), intermediate_size, false);
        // Match single-token decode on AVX512. Use the original task row count
        // because row deduplication may reduce a multi-row task to one row.
        const bool task_use_q8 = use_q8
                                 && (tasks[task_index].input->rows() > 1
                                     || use_q8_single);
        if (task_use_q8 && task.input->columns() % 32 == 0)
        {
            const size_t input_owner = find_q8_owner(execution_tasks,
                                                     q8_input_owner,
                                                     task_index,
                                                     invalid_q8_owner);
            q8_input_owner[task_index] = input_owner;
            if (input_owner == task_index)
            {
                mxfp4_q8_quantize_batch(task.input->row(0),
                                        task.input->columns(),
                                        task.input->rows(),
                                        task.input->columns(),
                                        q8_inputs[input_owner]);
            }
        }
        task.output->reset(task.input->rows(), task.down->shape[0], false);
        gate_column_count += intermediate_size;
        down_row_pair_count += (task.down->shape[0] + 1) / 2;
        const uint64_t gate_operations = static_cast<uint64_t>(task.gate_up->shape[0]) * task.gate_up->shape[1];
        const uint64_t down_operations = static_cast<uint64_t>(task.down->shape[0]) * task.down->shape[1];
        const uint64_t maximum_operations = std::numeric_limits<uint64_t>::max();
        if (gate_operations > maximum_operations - down_operations)
        {
            operation_count = maximum_operations;
        }
        else
        {
            const uint64_t task_operations = gate_operations + down_operations;
            if (operation_count > maximum_operations - task_operations)
                operation_count = maximum_operations;
            else
                operation_count += task_operations;
        }
    }

    const int group_team_size = mxfp4_group_threads(operation_count);
    const bool parallelize_group = group_team_size > 1 && allow_openmp_parallel_region();
#pragma omp parallel num_threads(group_team_size) if (parallelize_group)
    {
        uint64_t thread_index = 0;
        uint64_t actual_team_size = 1;
#if defined(_OPENMP)
        thread_index = static_cast<uint64_t>(omp_get_thread_num());
        actual_team_size = static_cast<uint64_t>(omp_get_num_threads());
#endif
        const uint64_t gate_begin = gate_column_count * thread_index / actual_team_size;
        const uint64_t gate_end = gate_column_count * (thread_index + 1) / actual_team_size;
        uint64_t task_begin = 0;
        for (size_t task_index = 0; task_index < execution_tasks.size(); ++task_index)
        {
            const Mxfp4Task& task = execution_tasks[task_index];
            const TensorData& matrix = *task.gate_up;
            const uint64_t task_end = task_begin + matrix.shape[0] / 2;
            const uint64_t intersection_begin = std::max(gate_begin, task_begin);
            const uint64_t intersection_end = std::min(gate_end, task_end);
            if (intersection_begin >= intersection_end)
            {
                task_begin = task_end;
                continue;
            }
            const uint64_t local_begin = intersection_begin - task_begin;
            const uint64_t local_end = intersection_end - task_begin;
            const uint32_t input_columns = matrix.shape[1];
            const uint32_t blocks_per_row = input_columns / 32;
            const size_t first_row = static_cast<size_t>(local_begin) * 2;
            const bool task_use_q8 = use_q8
                                     && (tasks[task_index].input->rows() > 1
                                         || use_q8_single);
            if (task_use_q8 && input_columns % 32 == 0)
            {
                const size_t input_owner = q8_input_owner[task_index];
                mxfp4_q8_matmul_row_pairs(matrix.mxfp4_blocks.data() + first_row * input_columns / 2,
                                          matrix.mxfp4_scales.data() + first_row * blocks_per_row,
                                          blocks_per_row,
                                          static_cast<uint32_t>(local_end - local_begin),
                                          q8_inputs[input_owner].row(0),
                                          task.input->columns(),
                                          q8_inputs[input_owner].row_scales(0),
                                          (task.input->columns() + 31) / 32,
                                          task.input->rows(),
                                          activated[task_index].row(0) + local_begin,
                                          1,
                                          activated[task_index].columns(),
                                          linear[task_index].row(0) + local_begin,
                                          1,
                                          linear[task_index].columns());
            }
            else
            {
                mxfp4_matmul_row_pairs(matrix.mxfp4_blocks.data() + first_row * input_columns / 2,
                                       matrix.mxfp4_scales.data() + first_row * blocks_per_row,
                                       blocks_per_row,
                                       static_cast<uint32_t>(local_end - local_begin),
                                       task.input->row(0),
                                       task.input->columns(),
                                       task.input->rows(),
                                       activated[task_index].row(0) + local_begin,
                                       1,
                                       activated[task_index].columns(),
                                       linear[task_index].row(0) + local_begin,
                                       1,
                                       linear[task_index].columns());
            }
            task_begin = task_end;
        }

        // Apply activation after all gate writes so SIMD tails stay independent
        // of the column partition and single-row tasks keep decode semantics.
#pragma omp barrier

#pragma omp for schedule(static)
        for (int64_t task_index = 0; task_index < static_cast<int64_t>(execution_tasks.size()); ++task_index)
        {
            const size_t index = static_cast<size_t>(task_index);
            const Mxfp4Task& task = execution_tasks[index];
            const bool use_vector_activation = approximate_activation
                                               && tasks[index].input->rows() > 1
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
        }
    }

    if (use_q8)
    {
#pragma omp parallel for num_threads(group_team_size) if (parallelize_group) schedule(static)
        for (int64_t task_index = 0; task_index < static_cast<int64_t>(execution_tasks.size()); ++task_index)
        {
            const ActivationBuffer& task_activated = activated[static_cast<size_t>(task_index)];
            const bool task_use_q8 = use_q8
                                     && (tasks[static_cast<size_t>(task_index)].input->rows() > 1
                                         || use_q8_single);
            if (task_use_q8 && task_activated.columns() % 32 == 0)
            {
                mxfp4_q8_quantize_batch(task_activated.row(0),
                                        task_activated.columns(),
                                        task_activated.rows(),
                                        task_activated.columns(),
                                        q8_activated[static_cast<size_t>(task_index)]);
            }
        }
    }

#pragma omp parallel num_threads(group_team_size) if (parallelize_group)
    {
        uint64_t thread_index = 0;
        uint64_t actual_team_size = 1;
#if defined(_OPENMP)
        thread_index = static_cast<uint64_t>(omp_get_thread_num());
        actual_team_size = static_cast<uint64_t>(omp_get_num_threads());
#endif
        const uint64_t down_begin = down_row_pair_count * thread_index / actual_team_size;
        const uint64_t down_end = down_row_pair_count * (thread_index + 1) / actual_team_size;
        uint64_t task_begin = 0;
        for (size_t task_index = 0; task_index < execution_tasks.size(); ++task_index)
        {
            const Mxfp4Task& task = execution_tasks[task_index];
            const TensorData& matrix = *task.down;
            const uint64_t task_pair_count = matrix.shape[0] / 2;
            const uint64_t task_end = task_begin + (matrix.shape[0] + 1) / 2;
            const uint64_t intersection_begin = std::max(down_begin, task_begin);
            const uint64_t intersection_end = std::min(down_end, task_end);
            const uint64_t local_begin = intersection_begin > task_begin ? intersection_begin - task_begin : 0;
            const uint64_t local_end = intersection_end > task_begin ? std::min<uint64_t>(task_pair_count, intersection_end - task_begin) : 0;
            if (intersection_begin >= intersection_end || local_begin >= local_end)
            {
                task_begin = task_end;
                continue;
            }
            const uint32_t input_columns = matrix.shape[1];
            const uint32_t blocks_per_row = input_columns / 32;
            const size_t first_row = static_cast<size_t>(local_begin) * 2;
            const bool task_use_q8 = use_q8
                                     && (tasks[task_index].input->rows() > 1
                                         || use_q8_single);
            if (task_use_q8 && input_columns % 32 == 0)
            {
                mxfp4_q8_matmul_row_pairs(matrix.mxfp4_blocks.data() + first_row * input_columns / 2,
                                          matrix.mxfp4_scales.data() + first_row * blocks_per_row,
                                          blocks_per_row,
                                          static_cast<uint32_t>(local_end - local_begin),
                                          q8_activated[task_index].row(0),
                                          activated[task_index].columns(),
                                          q8_activated[task_index].row_scales(0),
                                          (activated[task_index].columns() + 31) / 32,
                                          activated[task_index].rows(),
                                          task.output->row(0) + first_row,
                                          2,
                                          task.output->columns(),
                                          task.output->row(0) + first_row + 1,
                                          2,
                                          task.output->columns());
            }
            else
            {
                mxfp4_matmul_row_pairs(matrix.mxfp4_blocks.data() + first_row * input_columns / 2,
                                       matrix.mxfp4_scales.data() + first_row * blocks_per_row,
                                       blocks_per_row,
                                       static_cast<uint32_t>(local_end - local_begin),
                                       activated[task_index].row(0),
                                       activated[task_index].columns(),
                                       activated[task_index].rows(),
                                       task.output->row(0) + first_row,
                                       2,
                                       task.output->columns(),
                                       task.output->row(0) + first_row + 1,
                                       2,
                                       task.output->columns());
            }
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
            task_begin = task_end;
        }
    }

    for (size_t task_index = 0; task_index < execution_tasks.size(); ++task_index)
    {
        const Mxfp4Task& task = execution_tasks[task_index];
        const TensorData& matrix = *task.down;
        if (matrix.shape[0] % 2 == 0)
            continue;
        const uint32_t row = matrix.shape[0] - 1;
        const uint32_t blocks_per_row = matrix.shape[1] / 32;
        const bool task_use_q8 = use_q8
                                 && (tasks[task_index].input->rows() > 1
                                     || use_q8_single);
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
    for (size_t task_index = 0; task_index < tasks.size(); ++task_index)
    {
        const std::vector<uint32_t>& row_map = buffers.unique_row_maps[task_index];
        if (row_map.empty())
            continue;
        const Mxfp4Task& task = tasks[task_index];
        const ActivationBuffer& unique_output = buffers.unique_output[task_index];
        task.output->reset(row_map.size(), unique_output.columns(), false);
        for (size_t row = 0; row < row_map.size(); ++row)
            std::copy_n(unique_output.row(row_map[row]), unique_output.columns(), task.output->row(row));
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
    Mxfp4Q8Batch q8_input;
    const bool use_q8 = cpu_mxfp4_q8_enabled(optimization_flags)
                        && input_columns % 32 == 0;
    if (use_q8)
    {
        mxfp4_q8_quantize_batch(input.row(0),
                                input.columns(),
                                input.rows(),
                                input_columns,
                                q8_input);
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
                                  q8_input.row(0),
                                  input.columns(),
                                  q8_input.row_scales(0),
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
                                      q8_input.row(0),
                                      input.columns(),
                                      q8_input.row_scales(0),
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

    // Keep the row-pair producer and apply the activation epilogue in chunks.
    if (input.rows() == 1)
    {
        const uint32_t pair_chunk_size = 16;
        const int64_t pair_group_count = (static_cast<int64_t>(intermediate_size) + pair_chunk_size - 1)
                                         / pair_chunk_size;
#pragma omp parallel for if (allow_openmp_parallel_region())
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

            if (has_flag(optimization_flags, OptimizationCpuFastSilu)
                && bias == nullptr
                && activation_limit <= 0.0f
                && (activation == ExpertActivation::Silu
                    || activation == ExpertActivation::DeepSeekSwiGlu
                    || activation == ExpertActivation::GptOssSwiGlu))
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

    const bool parallel_enabled = allow_openmp_parallel_region();
    const int linear_team_size = parallel_enabled
                                     ? static_cast<int>(cpu_linear_num_threads())
                                     : 1;
    size_t scratch_worker_count = 1;
#if defined(_OPENMP)
    if (parallel_enabled)
        scratch_worker_count = static_cast<size_t>(linear_team_size);
#endif
    ActivationBuffer local_scratch;
    ActivationBuffer& linear_scratch = scratch ? *scratch : local_scratch;
    linear_scratch.reset(input.rows(), static_cast<uint32_t>(scratch_worker_count), false);
    const int64_t parallel_columns = static_cast<int64_t>(intermediate_size);
#pragma omp parallel for num_threads(linear_team_size) if (parallel_enabled)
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
        if (parallel_enabled)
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
