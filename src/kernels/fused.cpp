#include "ops.h"

#include "backends/dispatch.h"
#include "float8.h"
#include "ops_internal.h"
#include "vector.h"

#include <cassert>
#include <cstdint>

namespace ncnn {
namespace moe {

bool forward_linear_rms_norm_float8(const TensorData& matrix,
                                    const ActivationBuffer& input,
                                    const TensorData& norm_weight,
                                    float epsilon,
                                    ActivationBuffer& output,
                                    uint64_t optimization_flags,
                                    const CompiledOperator* op,
                                    ActivationBuffer* quantized_input_scratch)
{
    assert(!quantized_input_scratch
           || (quantized_input_scratch != &input
               && quantized_input_scratch != &output));
    if (quantized_input_scratch == &input
        || quantized_input_scratch == &output)
        quantized_input_scratch = nullptr;
    if (!cpu_float8_fused_projections_enabled(optimization_flags)
        || matrix.dtype != DType::Float8E4M3 || matrix.shape.size() != 2
        || matrix.shape[1] != input.columns()
        || has_vulkan_float8_or_linear_operator(op)
        || (norm_weight.dtype != DType::Float32
            && norm_weight.dtype != DType::BFloat16)
        || norm_weight.element_count() != input.columns()
        || !dense_host_storage_available(matrix)
        || !dense_host_storage_available(norm_weight))
    {
        return false;
    }

    ActivationBuffer local_quantized_input;
    ActivationBuffer& quantized_input = quantized_input_scratch
                                            ? *quantized_input_scratch
                                            : local_quantized_input;
    quantized_input.reset(input.rows(), input.columns(), false);
    for (size_t token_index = 0; token_index < input.rows(); ++token_index)
    {
        const float* source = input.row(token_index);
        float* destination = quantized_input.row(token_index);
        if (norm_weight.dtype == DType::Float32)
        {
            float_rms_norm(destination,
                           source,
                           norm_weight.float32_values().data(),
                           epsilon,
                           0.0f,
                           input.columns());
        }
        else
        {
            bfloat16_rms_norm(destination,
                              source,
                              norm_weight.bfloat16_values().data(),
                              epsilon,
                              0.0f,
                              input.columns());
        }
        quantize_float8_e4m3_inplace(destination, input.columns(), 128, true, optimization_flags);
    }

    float8_linear_quantized_into(matrix, quantized_input, output, optimization_flags);
    return true;
}

} // namespace moe
} // namespace ncnn
