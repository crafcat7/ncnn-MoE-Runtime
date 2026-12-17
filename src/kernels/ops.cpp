#include "ops.h"

#include "bfloat16.h"
#include "float8.h"
#include "int4.h"
#include "kernels/cpu/cpu_macro_ops.h"
#include "kernels/cpu/ncnn/ncnn_macro.h"
#include "mxfp4.h"
#include "ops_internal.h"
#include "qnk.h"
#include "vector.h"
#include "backends/dispatch.h"
#include "engine/cpu.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

CpuOperatorArtifacts::CpuOperatorArtifacts() noexcept
    : residency(WeightResidencyPolicy::HostOnly)
{
    mxfp4_q8_packed.init(0);
    qnk_packed.active.init(0);
    packed.init(0);
}

CpuOperatorArtifacts::~CpuOperatorArtifacts()
{
    release_host_packs();
}

CpuOperatorArtifacts::CpuOperatorArtifacts(const CpuOperatorArtifacts& other) noexcept
    : residency(other.residency)
{
    mxfp4_q8_packed.init(0);
    qnk_packed.active.init(0);
    packed.init(0);
}

CpuOperatorArtifacts& CpuOperatorArtifacts::operator=(const CpuOperatorArtifacts& other) noexcept
{
    if (this != &other)
    {
        release_host_packs();
        residency = other.residency;
    }
    return *this;
}

CpuOperatorArtifacts::CpuOperatorArtifacts(CpuOperatorArtifacts&& other) noexcept
    : residency(other.residency)
{
    mxfp4_q8_packed.init(other.mxfp4_q8_packed.exchange(0));
    qnk_packed.active.init(other.qnk_packed.active.exchange(0));
    qnk_packed.retired = std::move(other.qnk_packed.retired);
    packed.init(other.packed.exchange(0));
}

CpuOperatorArtifacts& CpuOperatorArtifacts::operator=(CpuOperatorArtifacts&& other) noexcept
{
    if (this != &other)
    {
        release_host_packs();
        mxfp4_q8_packed.store(other.mxfp4_q8_packed.exchange(0));
        qnk_packed.active.store(other.qnk_packed.active.exchange(0));
        qnk_packed.retired = std::move(other.qnk_packed.retired);
        packed.store(other.packed.exchange(0));
        residency = other.residency;
    }
    return *this;
}

void CpuOperatorArtifacts::release_host_packs() const noexcept
{
    delete static_cast<const Mxfp4Q8PackedMatrix*>(mxfp4_q8_packed.exchange(0));
    delete static_cast<const QnKPack*>(qnk_packed.active.exchange(0));
    for (size_t i = 0; i < qnk_packed.retired.size(); ++i)
        delete qnk_packed.retired[i];
    qnk_packed.retired.clear();
    delete static_cast<const CpuPack*>(packed.exchange(0));
}

static uint32_t performance_core_count() noexcept
{
#if defined(__APPLE__)
    uint32_t count = 0;
    size_t size = sizeof(count);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &count, &size, nullptr, 0) == 0)
        return count;
#endif
    return 0;
}

uint32_t cpu_linear_num_threads() noexcept
{
#if defined(_OPENMP)
    const uint32_t maximum_threads = cpu_openmp_thread_limit();
    static const uint32_t core_count = get_physical_cpu_count();
    static const uint32_t performance_cores = performance_core_count();
    // Apple Silicon performance cores are the fast path; spilling onto the
    // efficiency cluster costs far more than the extra workers gain.
    const uint32_t usable_cores = performance_cores == 0
                                      ? core_count
                                      : std::min(core_count, performance_cores);
    return usable_cores == 0 ? maximum_threads : std::min(maximum_threads, usable_cores);
#else
    return 1;
#endif
}

int cpu_linear_team_size(uint64_t operation_count, DType dtype) noexcept
{
#if defined(_OPENMP)
    if (omp_in_parallel() != 0 || cpu_openmp_thread_limit() <= 1)
        return 1;
    uint64_t min_ops = dtype == DType::Float8E4M3 ? 1024u * 1024u : 2u * 1024u * 1024u;
    uint64_t full_ops = 8u * 1024u * 1024u;
#if defined(__x86_64__) || defined(_M_X64)
    if (dtype == DType::BFloat16)
    {
        min_ops = 128u * 1024u;
        full_ops = 512u * 1024u;
    }
#endif
    // Small low-precision teams pay off only with the short execution wait policy.
    if ((dtype == DType::BFloat16 || is_qnk_dtype(dtype)) && ncnn_kmp_blocktime() == 1)
    {
        min_ops = 64u * 1024u;
        full_ops = 512u * 1024u;
    }
    if (operation_count < min_ops)
        return 1;
    const int num_threads = static_cast<int>(cpu_linear_num_threads());
    return operation_count < full_ops ? std::min(4, num_threads) : num_threads;

#else
    (void)operation_count;
    (void)dtype;
    return 1;
#endif
}

bool forward_linear(std::initializer_list<const TensorData*> matrices,
                    const ActivationBuffer& input,
                    std::initializer_list<ActivationBuffer*> outputs,
                    uint64_t optimization_flags,
                    std::initializer_list<const CompiledOperator*> ops,
                    ActivationBuffer* quantized_input_scratch,
                    QnkQ8Input* q8_input)
{
    const size_t matrix_count = matrices.size();
    if ((matrix_count != 2 && matrix_count != 4)
        || outputs.size() != matrix_count
        || (ops.size() != 0 && ops.size() != matrix_count))
    {
        return false;
    }

    const TensorData* const* weights = matrices.begin();
    ActivationBuffer* const* result = outputs.begin();
    const CompiledOperator* const* owners = ops.size() == 0 ? nullptr : ops.begin();
    for (size_t i = 0; i < matrix_count; ++i)
    {
        if (!weights[i] || !result[i] || !weights[i]->input_column_indices.empty())
            return false;
    }

    if (input.dtype() != DType::Float32)
        return false;
    for (size_t i = 0; i < matrix_count; ++i)
    {
        if (result[i]->dtype() != DType::Float32
            || result[i] == &input
            || (quantized_input_scratch && result[i] == quantized_input_scratch))
        {
            return false;
        }
        for (size_t j = 0; j < i; ++j)
        {
            if (result[i] == result[j])
                return false;
        }
    }
    if (quantized_input_scratch == &input)
        return false;
    const DType dtype = weights[0]->dtype;
    if (is_qnk_dtype(dtype))
    {
        // Paired QnK GEMMs share activation quantization; 4-way QKV+gate splits into two pairs via q8_input.
        for (size_t i = 1; i < matrix_count; ++i)
        {
            if (weights[i]->dtype != dtype)
                return false;
        }
        for (size_t i = 0; i < matrix_count; ++i)
        {
            const CompiledOperator* op = owners ? owners[i] : nullptr;
            if (has_vulkan_linear_operator(op))
                return false;
        }
        CpuQnkSidecar* sidecars[4] = {0, 0, 0, 0};
        bool allow_pack = true;
        if (owners)
        {
            for (size_t i = 0; i < matrix_count; ++i)
            {
                const CpuOperatorArtifacts* art = cpu_artifacts(owners[i]);
                const bool owner_allows = !art || art->allows_cpu_pack();
                allow_pack = allow_pack && owner_allows;
                sidecars[i] = art && owner_allows ? &art->qnk_packed : 0;
            }
        }
        const Span<CpuQnkSidecar* const> sidecar_span(sidecars, matrix_count);
        const bool packed = allow_pack && has_flag(optimization_flags, OptimizationCpuPackedWeights);
        const bool use_q8 = qnk_q8_enabled(optimization_flags) && qnk_q8_act(&dtype, 1, true);
        if (matrix_count == 2)
            return forward_linear_qnk(matrices, input, outputs, packed, sidecar_span, use_q8, q8_input);
        const bool first_pair = forward_linear_qnk({weights[0], weights[1]}, input,
                                                   {result[0], result[1]}, packed,
                                                   sidecar_span.first(2), use_q8, q8_input);
        if (!first_pair)
            return false;
        return forward_linear_qnk({weights[2], weights[3]}, input,
                                  {result[2], result[3]}, packed,
                                  sidecar_span.subspan(2, 2), use_q8, q8_input);
    }
    bool use_bfloat16 = false;
#if defined(__aarch64__) || defined(_M_ARM64)
    use_bfloat16 = dtype == DType::BFloat16;
#endif
    const bool use_float8 = dtype == DType::Float8E4M3;
    if (!use_bfloat16
        && (!use_float8 || !cpu_float8_fused_projections_enabled(optimization_flags)))
    {
        return false;
    }

    const uint32_t input_columns = input.columns();
    for (size_t i = 0; i < matrix_count; ++i)
    {
        const TensorData& matrix = *weights[i];
        const CompiledOperator* op = owners ? owners[i] : nullptr;
        if (matrix.dtype != dtype
            || matrix.shape.size() != 2
            || matrix.shape[1] != input_columns
            || has_vulkan_linear_operator(op)
            || !dense_host_storage_available(matrix))
        {
            return false;
        }
    }
    if (use_float8 && quantized_input_scratch
        && quantized_input_scratch->dtype() != DType::Float32)
    {
        return false;
    }

    const uint32_t block_size = 128;
    const uint32_t input_blocks = input_columns / block_size
                                  + (input_columns % block_size != 0);
    uint32_t row_group_size = 8;
    uint64_t workload = 0;
    if (use_bfloat16)
    {
        if (input.rows() != 1 || input_columns < 16)
            return false;
        const uint64_t max_elements = input_columns <= 1024
                                          ? 4u * 1024u * 1024u
                                          : 512u * 1024u;
        for (size_t i = 0; i < matrix_count; ++i)
        {
            if (weights[i]->shape[0] < 2
                || weights[i]->element_count() > max_elements)
            {
                return false;
            }
        }

        for (size_t i = 0; i < matrix_count; ++i)
        {
            const uint64_t elements = weights[i]->element_count();
            if (matrix_count == 2)
                workload = std::max(workload, elements);
            else if (workload > std::numeric_limits<uint64_t>::max() - elements)
                workload = std::numeric_limits<uint64_t>::max();
            else
                workload += elements;
        }
    }
    else
    {
        row_group_size = float8_linear_row_group_size(optimization_flags);
        for (size_t i = 0; i < matrix_count; ++i)
        {
            const TensorData& matrix = *weights[i];
            if (matrix.float8_scale_row_size != 1 && matrix.float8_scale_row_size != 128)
                return false;
            row_group_size = std::min(row_group_size, matrix.float8_scale_row_size);
            const uint32_t output_blocks = matrix.shape[0] / matrix.float8_scale_row_size
                                           + (matrix.shape[0] % matrix.float8_scale_row_size != 0);
            const uint64_t scale_count = static_cast<uint64_t>(output_blocks) * input_blocks;
            if (matrix.float8_values().size() != matrix.element_count()
                || matrix.quantization_scales.size() != scale_count)
            {
                return false;
            }

            uint64_t operations = matrix.shape[0];
            if (input_columns != 0
                && operations > std::numeric_limits<uint64_t>::max() / input_columns)
            {
                operations = std::numeric_limits<uint64_t>::max();
            }
            else
                operations *= input_columns;
            if (input.rows() != 0
                && operations > std::numeric_limits<uint64_t>::max() / input.rows())
            {
                operations = std::numeric_limits<uint64_t>::max();
            }
            else
                operations *= input.rows();
            if (workload > std::numeric_limits<uint64_t>::max() - operations)
                workload = std::numeric_limits<uint64_t>::max();
            else
                workload += operations;
        }
    }

    const int team_size = cpu_linear_team_size(workload, dtype);
    if (matrix_count == 4 && team_size == 1)
        return false;

    for (size_t i = 0; i < matrix_count; ++i)
        result[i]->reset(input.rows(), weights[i]->shape[0], false);

    ActivationBuffer local_quantized_input;
    ActivationBuffer* quantized_input = nullptr;
    if (use_float8)
    {
        quantized_input = quantized_input_scratch
                              ? quantized_input_scratch
                              : &local_quantized_input;
        prepare_quantized_float8_input(*quantized_input, input, optimization_flags);
    }

    std::array<int64_t, 5> group_offsets{};
    for (size_t i = 0; i < matrix_count; ++i)
    {
        const int64_t rows = weights[i]->shape[0];
        const int64_t group_count = (rows + row_group_size - 1) / row_group_size;
        group_offsets[i + 1] = group_offsets[i] + group_count;
    }
    const int64_t groups = group_offsets[matrix_count];
    std::array<Span<const uint16_t>, 4> bfloat16{};
    if (use_bfloat16)
    {
        for (size_t i = 0; i < matrix_count; ++i)
            bfloat16[i] = weights[i]->bfloat16_values();
    }
    const auto forward = [&](int64_t group) {
        size_t matrix_index = 0;
        while (matrix_index + 1 < matrix_count
               && group >= group_offsets[matrix_index + 1])
        {
            ++matrix_index;
        }
        const uint32_t group_index = static_cast<uint32_t>(group - group_offsets[matrix_index]);
        const uint32_t first_output = group_index * row_group_size;
        const uint32_t group_size = std::min(row_group_size,
                                             weights[matrix_index]->shape[0] - first_output);
        ActivationBuffer& output = *result[matrix_index];
        if (use_bfloat16)
        {
            bfloat16_gemm_4x8(bfloat16[matrix_index].data()
                                  + static_cast<size_t>(first_output) * input_columns,
                              input_columns,
                              input.row(0),
                              input_columns,
                              input_columns,
                              group_size,
                              1,
                              output.row(0) + first_output,
                              output.columns());
        }
        else
        {
            float8_linear_group_into(*weights[matrix_index], *quantized_input, output, first_output,
                                     group_size, input_blocks, block_size, optimization_flags);
        }
    };
    if (team_size == 1)
    {
        for (int64_t group = 0; group < groups; ++group)
            forward(group);
    }
    else
    {
#pragma omp parallel for schedule(static) num_threads(team_size)
        for (int64_t group = 0; group < groups; ++group)
            forward(group);
    }
    return true;
}

void forward_linear(const TensorData& matrix, const ActivationBuffer& input, ActivationBuffer& output, uint64_t optimization_flags, const CompiledOperator* op, ExecutionBackend backend, ActivationBuffer* quantized_input_scratch, QnkQ8Input* q8_input)
{
    assert(!quantized_input_scratch
           || (quantized_input_scratch != &input
               && quantized_input_scratch != &output));
    if (quantized_input_scratch == &input
        || quantized_input_scratch == &output)
        quantized_input_scratch = nullptr;
    assert(matrix.shape.size() == 2);
    const uint32_t output_columns = matrix.shape[0];
    const uint32_t input_columns = matrix.shape[1];
    assert(input.columns() == input_columns);
    if (input.rows() == 0)
    {
        output.reset(0, output_columns, false);
        return;
    }

    // Vulkan QnKLinear applies input_column_indices in its shader, so pass it
    // the original activation buffer. CPU kernels gather below when needed.
    if (dispatch_vulkan_linear(op, input, output, backend))
        return;

    const ActivationBuffer* linear_input = &input;
    ActivationBuffer local_input;
    if (!matrix.input_column_indices.empty())
    {
        if (!check_input_columns(matrix)
            || input.dtype() != DType::Float32)
        {
            throw std::runtime_error("invalid quantized linear input column map");
        }
        ActivationBuffer& prepared = quantized_input_scratch && quantized_input_scratch->dtype() == DType::Float32
                                         ? *quantized_input_scratch
                                         : local_input;
        prepared.reset(input.rows(), input_columns, false);
        for (size_t row = 0; row < input.rows(); ++row)
        {
            const float* source = input.row(row);
            float* destination = prepared.row(row);
            for (uint32_t column = 0; column < input_columns; ++column)
                destination[column] = source[matrix.input_column_indices[column]];
        }
        linear_input = &prepared;
    }
    if (matrix.dtype == DType::Int4)
    {
        if (!forward_linear_int4(matrix, *linear_input, output))
            throw std::runtime_error("invalid INT4 linear weight or activation shape");
        return;
    }
    if (is_qnk_dtype(matrix.dtype))
    {
        require_dense_host_storage(matrix, "linear weight");
        const CpuOperatorArtifacts* art = cpu_artifacts(op);
        const bool allow_pack = !art || art->allows_cpu_pack();
        CpuQnkSidecar* sidecars[1] = {art && allow_pack ? &art->qnk_packed : 0};
        const Span<CpuQnkSidecar* const> sidecar_span(sidecars, 1);
        if (forward_linear_qnk({&matrix},
                               *linear_input,
                               {&output},
                               allow_pack && has_flag(optimization_flags, OptimizationCpuPackedWeights),
                               sidecar_span,
                               // Strictly opt-in int8 activations; see the fused
                               // path above.
                               qnk_q8_enabled(optimization_flags)
                                   && qnk_q8_act(&matrix.dtype, 1, true),
                               q8_input))
            return;
        throw std::runtime_error("invalid native quantized linear weight or activation shape");
    }
    if (!matrix.input_column_indices.empty() && matrix.dtype != DType::MxFp4)
        throw std::runtime_error("invalid quantized linear weight layout");
    require_dense_host_storage(matrix, "linear weight");
    output.reset(input.rows(), output_columns, false);
    const int64_t parallel_output_columns = static_cast<int64_t>(output_columns);
    const uint64_t operation_count = static_cast<uint64_t>(output_columns) * input_columns * input.rows();
    const int linear_team_size = cpu_linear_team_size(operation_count, matrix.dtype);
    if (matrix.dtype == DType::BFloat16
        && forward_linear_bf16(matrix.bfloat16_values().data(),
                               input.row(0),
                               input.columns(),
                               input.rows(),
                               output_columns,
                               input_columns,
                               output.row(0),
                               output.columns(),
                               linear_team_size,
                               optimization_flags))
    {
        return;
    }
    if (matrix.dtype == DType::Float32)
    {
        const CpuOperatorArtifacts* art = cpu_artifacts(op);
        const auto f32_fn = cpu_macro_ops().f32_linear;
        const uint64_t weight_bytes = static_cast<uint64_t>(output_columns) * input_columns * sizeof(float);
        const bool allow_pack = art != nullptr
                                && art->allows_cpu_pack(weight_bytes,
                                                        has_flag(optimization_flags, OptimizationCpuPackedWeights));
        if (f32_fn != nullptr
            && f32_fn(matrix.float32_values().data(),
                      output_columns,
                      input_columns,
                      input.row(0),
                      input.columns(),
                      input.rows(),
                      output.row(0),
                      output.columns(),
                      linear_team_size,
                      art ? &art->packed : nullptr,
                      allow_pack))
        {
            return;
        }
        if (float32_linear_gemm_tile_into(matrix, input, output, linear_team_size))
            return;
    }
    if (matrix.dtype == DType::BFloat16
        && bfloat16_linear_gemm_tile_into(matrix, input, output, linear_team_size))
    {
        return;
    }
    if (matrix.dtype == DType::Float32)
    {
        const Span<const float> matrix_values = matrix.float32_values();
        const auto forward = [&](int64_t output_column) {
            const float* weights = matrix_values.data() + static_cast<size_t>(output_column) * input_columns;
            for (size_t token_index = 0; token_index < input.rows(); ++token_index)
            {
                const float* token = input.row(token_index);
                output.row(token_index)[output_column] = float_dot(weights, token, input_columns);
            }
        };
        if (linear_team_size == 1)
        {
            for (int64_t output_column = 0; output_column < parallel_output_columns; ++output_column)
                forward(output_column);
            return;
        }
#pragma omp parallel for num_threads(linear_team_size)
        for (int64_t output_column = 0; output_column < parallel_output_columns; ++output_column)
            forward(output_column);
    }
    else if (matrix.dtype == DType::BFloat16)
    {
        const Span<const uint16_t> matrix_values = matrix.bfloat16_values();
        const auto forward = [&](int64_t output_column) {
            const uint16_t* weights = matrix_values.data()
                                      + static_cast<size_t>(output_column) * input_columns;
            for (size_t token_index = 0; token_index < input.rows(); ++token_index)
            {
                const float* token = input.row(token_index);
                output.row(token_index)[output_column] = bfloat16_dot(weights, token, input_columns);
            }
        };
        if (linear_team_size == 1)
        {
            for (int64_t output_column = 0; output_column < parallel_output_columns; ++output_column)
                forward(output_column);
            return;
        }
#pragma omp parallel for num_threads(linear_team_size)
        for (int64_t output_column = 0;
             output_column < parallel_output_columns; ++output_column)
            forward(output_column);
    }
    else if (matrix.dtype == DType::Float8E4M3)
    {
        ActivationBuffer local_quantized_input;
        ActivationBuffer& quantized_input = quantized_input_scratch
                                                ? *quantized_input_scratch
                                                : local_quantized_input;
        prepare_quantized_float8_input(quantized_input, input, optimization_flags);
        float8_linear_quantized_into(matrix, quantized_input, output, optimization_flags);
    }
    else if (matrix.dtype == DType::Int8)
    {
        const Span<const int8_t> matrix_values = matrix.int8_values();
        const auto forward = [&](int64_t output_column) {
            const int8_t* weights = matrix_values.data() + static_cast<size_t>(output_column) * input_columns;
            const float scale = matrix.quantization_scales[output_column];
            for (size_t token_index = 0; token_index < input.rows(); ++token_index)
            {
                const float* token = input.row(token_index);
                output.row(token_index)[output_column] = int8_float_dot(weights, token, input_columns) * scale;
            }
        };
        if (linear_team_size == 1)
        {
            for (int64_t output_column = 0; output_column < parallel_output_columns; ++output_column)
                forward(output_column);
            return;
        }
#pragma omp parallel for num_threads(linear_team_size)
        for (int64_t output_column = 0; output_column < parallel_output_columns; ++output_column)
            forward(output_column);
    }
    else if (matrix.dtype == DType::MxFp4)
    {
        const ActivationBuffer& mxfp_input = *linear_input;
        const uint32_t blocks_per_row = input_columns / 32;
        const int64_t full_pair_count = static_cast<int64_t>(output_columns / 2);
        const bool has_tail = (output_columns & 1u) != 0;
        Mxfp4Q8Batch q8_input;
        const bool use_q8 = cpu_mxfp4_q8_enabled(optimization_flags)
                            && input_columns % 32 == 0;
        if (use_q8)
        {
            mxfp4_q8_quantize_batch(mxfp_input.row(0),
                                    mxfp_input.columns(),
                                    mxfp_input.rows(),
                                    input_columns,
                                    q8_input);
            const CpuOperatorArtifacts* art = cpu_artifacts(op);
            if (has_flag(optimization_flags, OptimizationCpuPackedWeights)
                && (!art || art->allows_cpu_pack())
                && output_columns >= 4
                && mxfp4_q8_ready())
            {
                Mxfp4Q8PackedMatrix fallback_packed;
                const Mxfp4Q8PackedMatrix*
                    packed_weights = get_mxfp4_q8_packed_weights(matrix,
                                                                 art ? &art->mxfp4_q8_packed : 0,
                                                                 &fallback_packed,
                                                                 blocks_per_row,
                                                                 output_columns);
                if (packed_weights)
                {
                    mxfp4_q8_packed_gemm(*packed_weights,
                                         q8_input.row(0),
                                         q8_input.columns,
                                         q8_input.row_scales(0),
                                         (input_columns + 31) / 32,
                                         mxfp_input.rows(),
                                         output.row(0),
                                         output.columns());
                    return;
                }
            }
            const uint32_t q8_stride = (input_columns + 31) / 32;
#pragma omp parallel for num_threads(linear_team_size) if (linear_team_size > 1)
            for (int64_t row_pair = 0; row_pair < full_pair_count; ++row_pair)
            {
                const uint32_t first_row = static_cast<uint32_t>(row_pair) * 2;
                const uint32_t second_row = first_row + 1;
                const uint8_t* first_blocks = matrix.mxfp4_blocks.data() + static_cast<size_t>(first_row) * input_columns / 2;
                const uint8_t* first_scales = matrix.mxfp4_scales.data() + static_cast<size_t>(first_row) * blocks_per_row;
                const uint8_t* second_blocks = matrix.mxfp4_blocks.data() + static_cast<size_t>(second_row) * input_columns / 2;
                const uint8_t* second_scales = matrix.mxfp4_scales.data() + static_cast<size_t>(second_row) * blocks_per_row;
                mxfp4_q8_matmul_rows2(first_blocks,
                                      first_scales,
                                      second_blocks,
                                      second_scales,
                                      blocks_per_row,
                                      q8_input.row(0),
                                      mxfp_input.columns(),
                                      q8_input.row_scales(0),
                                      q8_stride,
                                      mxfp_input.rows(),
                                      output.row(0) + first_row,
                                      output.columns(),
                                      output.row(0) + second_row,
                                      output.columns());
            }
            if (has_tail)
            {
                const uint32_t last_row = output_columns - 1;
                const uint8_t* blocks = matrix.mxfp4_blocks.data() + static_cast<size_t>(last_row) * input_columns / 2;
                const uint8_t* scales = matrix.mxfp4_scales.data() + static_cast<size_t>(last_row) * blocks_per_row;
                if (mxfp_input.rows() == 1)
                {
                    output.row(0)[last_row] = mxfp4_q8_dot(blocks, scales, blocks_per_row, q8_input.row(0), q8_input.row_scales(0));
                }
                else
                {
                    mxfp4_q8_gemm_row(blocks,
                                      scales,
                                      blocks_per_row,
                                      q8_input.row(0),
                                      mxfp_input.columns(),
                                      q8_input.row_scales(0),
                                      q8_stride,
                                      mxfp_input.rows(),
                                      output.row(0) + last_row,
                                      output.columns());
                }
            }
            return;
        }
#pragma omp parallel for num_threads(linear_team_size) if (linear_team_size > 1)
        for (int64_t row_pair = 0; row_pair < full_pair_count; ++row_pair)
        {
            const uint32_t first_row = static_cast<uint32_t>(row_pair) * 2;
            const uint32_t second_row = first_row + 1;
            const uint8_t* first_blocks = matrix.mxfp4_blocks.data() + static_cast<size_t>(first_row) * input_columns / 2;
            const uint8_t* first_scales = matrix.mxfp4_scales.data() + static_cast<size_t>(first_row) * blocks_per_row;
            const uint8_t* second_blocks = matrix.mxfp4_blocks.data() + static_cast<size_t>(second_row) * input_columns / 2;
            const uint8_t* second_scales = matrix.mxfp4_scales.data() + static_cast<size_t>(second_row) * blocks_per_row;
            mxfp4_matmul_rows2(first_blocks, first_scales, second_blocks, second_scales, blocks_per_row, mxfp_input.row(0), mxfp_input.columns(), mxfp_input.rows(),
                               output.row(0) + first_row, output.columns(), output.row(0) + second_row, output.columns());
        }
        if (has_tail)
        {
            const uint32_t last_row = output_columns - 1;
            const uint8_t* blocks = matrix.mxfp4_blocks.data() + static_cast<size_t>(last_row) * input_columns / 2;
            const uint8_t* scales = matrix.mxfp4_scales.data() + static_cast<size_t>(last_row) * blocks_per_row;
            if (mxfp_input.rows() == 1)
            {
                output.row(0)[last_row] = mxfp4_dot(blocks, scales, blocks_per_row, mxfp_input.row(0));
            }
            else
            {
                mxfp4_gemm_row(blocks, scales, blocks_per_row, mxfp_input.row(0), mxfp_input.columns(), mxfp_input.rows(), output.row(0) + last_row,
                               output.columns());
            }
        }
    }
    else
    {
        assert(false && "unsupported matrix dtype");
    }
}

ActivationBuffer forward_linear(const TensorData& matrix, const ActivationBuffer& input, uint64_t optimization_flags, const CompiledOperator* op, ExecutionBackend backend)
{
    ActivationBuffer output;
    forward_linear(matrix, input, output, optimization_flags, op, backend);
    return output;
}

} // namespace moe
} // namespace ncnn
