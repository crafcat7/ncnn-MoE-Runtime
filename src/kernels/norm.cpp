#include "ops.h"

#include "kernels/cpu/cpu_macro_ops.h"
#include "ops_internal.h"
#include "vector.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ncnn {
namespace moe {

void forward_rms_norm(const ActivationBuffer& input, const TensorData& weight, float epsilon, ActivationBuffer& output, float weight_offset)
{
    assert(weight.element_count() == input.columns());
    require_dense_host_storage(weight, "normalization weight");
    output.reset(input.rows(), input.columns(), false);
    const size_t rows = input.rows();
    const uint32_t cols = input.columns();
    if (rows == 0 || cols == 0)
        return;

    if (cpu_macro_ops().rms_norm(input.row(0), rows, cols, weight, epsilon, weight_offset, output.row(0)))
        return;

    const int64_t n = static_cast<int64_t>(rows);
    const int team = static_cast<int>(std::min<int64_t>(std::max<int64_t>(1, n), cpu_linear_num_threads()));
    const bool parallel = team > 1 && allow_openmp_parallel_region();
#pragma omp parallel for schedule(static) num_threads(team) if (parallel)
    for (int64_t r = 0; r < n; ++r)
    {
        const size_t idx = static_cast<size_t>(r);
        const float* src = input.row(idx);
        float* dst = output.row(idx);
        float sq = 0.0f;
        for (uint32_t c = 0; c < cols; ++c)
            sq += src[c] * src[c];
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(cols) + epsilon);
        for (uint32_t c = 0; c < cols; ++c)
            dst[c] = src[c] * inv * (tensor_value(weight, c) + weight_offset);
    }
}

ActivationBuffer forward_rms_norm(const ActivationBuffer& input, const TensorData& weight, float epsilon, float weight_offset)
{
    ActivationBuffer output;
    forward_rms_norm(input, weight, epsilon, output, weight_offset);
    return output;
}

void forward_layer_norm(const ActivationBuffer& input, const TensorData& weight, const TensorData& bias, float epsilon, ActivationBuffer& output)
{
    assert(weight.element_count() == input.columns());
    assert(bias.element_count() == input.columns());
    require_dense_host_storage(weight, "normalization weight");
    require_dense_host_storage(bias, "normalization bias");
    output.reset(input.rows(), input.columns(), false);
    const size_t rows = input.rows();
    const uint32_t cols = input.columns();
    if (rows == 0 || cols == 0)
        return;

    if (cpu_macro_ops().layer_norm(input.row(0), rows, cols, weight, bias, epsilon, output.row(0)))
        return;

    const int64_t n = static_cast<int64_t>(rows);
    const int team = static_cast<int>(std::min<int64_t>(std::max<int64_t>(1, n), cpu_linear_num_threads()));
    const bool parallel = team > 1 && allow_openmp_parallel_region();
#pragma omp parallel for schedule(static) num_threads(team) if (parallel)
    for (int64_t r = 0; r < n; ++r)
    {
        const size_t idx = static_cast<size_t>(r);
        const float* src = input.row(idx);
        float* dst = output.row(idx);
        float sum = 0.0f;
        float sq = 0.0f;
        for (uint32_t c = 0; c < cols; ++c)
        {
            const float v = src[c];
            sum += v;
            sq += v * v;
        }
        const float mean = sum / static_cast<float>(cols);
        const float var = sq / static_cast<float>(cols) - mean * mean;
        const float inv = 1.0f / std::sqrt(var + epsilon);
        for (uint32_t c = 0; c < cols; ++c)
            dst[c] = (src[c] - mean) * inv * tensor_value(weight, c) + tensor_value(bias, c);
    }
}

ActivationBuffer forward_layer_norm(const ActivationBuffer& input, const TensorData& weight, const TensorData& bias, float epsilon)
{
    ActivationBuffer output;
    forward_layer_norm(input, weight, bias, epsilon, output);
    return output;
}

void add_bias_inplace(ActivationBuffer& destination, const TensorData& bias)
{
    assert(bias.shape.size() == 1 && bias.shape[0] == destination.columns());
    require_dense_host_storage(bias, "bias");
    const size_t rows = destination.rows();
    const uint32_t cols = destination.columns();
    if (bias.dtype == DType::Float32)
    {
        const Span<const float> vals = bias.float32_values();
        for (size_t r = 0; r < rows; ++r)
            float_scaled_add(destination.row(r), vals.data(), 1.0f, cols);
        return;
    }
    if (bias.dtype == DType::BFloat16)
    {
        const Span<const uint16_t> vals = bias.bfloat16_values();
        for (size_t r = 0; r < rows; ++r)
            bfloat16_scaled_add(destination.row(r), vals.data(), 1.0f, cols);
        return;
    }
    for (size_t r = 0; r < rows; ++r)
    {
        float* out = destination.row(r);
        for (uint32_t c = 0; c < cols; ++c)
            out[c] += tensor_value(bias, c);
    }
}

void add_batch_inplace(ActivationBuffer& destination, const ActivationBuffer& source)
{
    assert(destination.rows() == source.rows() && destination.columns() == source.columns());
    // Keep contiguous rows in one SIMD call. Leave room for the vector
    // loop's final index increment on very large buffers.
    const size_t count = destination.values().size();
    for (size_t i = 0; i < count;)
    {
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(count - i, INT32_MAX));
        float_scaled_add(destination.row(0) + i, source.row(0) + i, 1.0f, n);
        i += n;
    }
}

} // namespace moe
} // namespace ncnn
