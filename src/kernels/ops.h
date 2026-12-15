#ifndef NCNN_MOE_OPS_H
#define NCNN_MOE_OPS_H

#include "activationbuffer.h"
#include "bfloat16.h"
#include "graph/executionbackend.h"
#include "mxfp4.h"

#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

struct CompiledOperator;
struct QnkQ8Input;

struct Mxfp4Task
{
    const TensorData* gate_up = nullptr;
    const TensorData* gate_up_bias = nullptr;
    const CompiledOperator* gate_up_operator = nullptr;
    const TensorData* down = nullptr;
    const TensorData* down_bias = nullptr;
    const CompiledOperator* down_operator = nullptr;
    const ActivationBuffer* input = nullptr;
    ActivationBuffer* output = nullptr;
    ExpertActivation activation = ExpertActivation::GptOssSwiGlu;
    float activation_limit = 0.0f;
};

struct Mxfp4Scratch
{
    std::vector<ActivationBuffer> activated;
    std::vector<ActivationBuffer> linear;
    // Temporary full gate/up output used when the immutable MXFP4 weights
    // have a persistent 4/8-row Q8 packed sidecar.  The sidecar itself lives
    // on the compiled operator owner; these buffers are reused by the
    // caller's scratch.
    std::vector<ActivationBuffer> packed_gate_up;
    std::vector<Mxfp4Q8Batch> q8_inputs;
    std::vector<size_t> q8_input_owner;
    std::vector<Mxfp4Q8Batch> q8_activated;
    std::vector<ActivationBuffer> unique_input;
    std::vector<ActivationBuffer> unique_output;
    std::vector<std::vector<uint32_t>> unique_row_maps;
    std::vector<Mxfp4Task> effective_tasks;
    std::vector<uint32_t> physical_input_rows;
    std::vector<uint32_t> representatives;
    std::vector<uint64_t> representative_hashes;
    std::vector<uint8_t> q8_down_enabled;
    std::vector<uint8_t> q8_gate_packed;
    std::vector<const Mxfp4Q8PackedMatrix*> q8_down_packed;
    std::vector<Mxfp4Q8PackedMatrix> q8_down_fallback;
};

NCNN_MOE_NODISCARD float scaled_silu(float value,
                                     float sigmoid_scale,
                                     uint64_t optimization_flags) noexcept;
NCNN_MOE_NODISCARD const char* scaled_silu_kernel_name(uint64_t optimization_flags) noexcept;
NCNN_MOE_NODISCARD uint32_t cpu_linear_num_threads() noexcept;
// Shares Linear's workload threshold and current thread budget with callers
// choosing between operator-level and outer task parallelism.
NCNN_MOE_NODISCARD int cpu_linear_team_size(uint64_t operation_count, DType dtype) noexcept;
void forward_embedding_row(const TensorData& embedding, uint32_t row, float* output);
void forward_embedding(const TensorData& embedding, Span<const int32_t> input_ids, ActivationBuffer& output, float scale = 1.0f);
// Replaces contiguous rows of a float32 embedding result with caller-supplied
// vectors (row-major, columns == output.columns()). Used by multimodal prefill
// to inject image/video features in place of token-table lookups.
void overwrite_embedding_rows(ActivationBuffer& output, size_t row_begin, Span<const float> values);
NCNN_MOE_NODISCARD ActivationBuffer forward_linear(const TensorData& matrix, const ActivationBuffer& input, uint64_t optimization_flags, const CompiledOperator* op = nullptr, ExecutionBackend backend = ExecutionBackend::Cpu);
// A quantized input scratch, when supplied, must not alias input or output.
// Float32 scratch also holds gathered inputs for quantized column permutations.
void forward_linear(const TensorData& matrix, const ActivationBuffer& input, ActivationBuffer& output, uint64_t optimization_flags, const CompiledOperator* op = nullptr, ExecutionBackend backend = ExecutionBackend::Cpu, ActivationBuffer* quantized_input_scratch = nullptr, QnkQ8Input* q8_input = nullptr);
NCNN_MOE_NODISCARD bool forward_linear(std::initializer_list<const TensorData*> matrices,
                                       const ActivationBuffer& input,
                                       std::initializer_list<ActivationBuffer*> outputs,
                                       uint64_t optimization_flags,
                                       std::initializer_list<const CompiledOperator*> ops = {},
                                       ActivationBuffer* quantized_input_scratch = nullptr,
                                       QnkQ8Input* q8_input = nullptr);
NCNN_MOE_NODISCARD bool forward_linear_rms_norm_float8(const TensorData& matrix,
                                                       const ActivationBuffer& input,
                                                       const TensorData& norm_weight,
                                                       float epsilon,
                                                       ActivationBuffer& output,
                                                       uint64_t optimization_flags,
                                                       const CompiledOperator* op = nullptr,
                                                       ActivationBuffer* quantized_input_scratch = nullptr);
NCNN_MOE_NODISCARD ActivationBuffer forward_linear(const TensorData& matrix, const TensorData& bias, const ActivationBuffer& input, uint64_t optimization_flags, const CompiledOperator* op = nullptr, ExecutionBackend backend = ExecutionBackend::Cpu);
void forward_linear(const TensorData& matrix, const TensorData& bias, const ActivationBuffer& input, ActivationBuffer& output, uint64_t optimization_flags, const CompiledOperator* op = nullptr, ExecutionBackend backend = ExecutionBackend::Cpu, ActivationBuffer* quantized_input_scratch = nullptr, QnkQ8Input* q8_input = nullptr);
NCNN_MOE_NODISCARD bool forward_gate_up_float8(const TensorData& gate, const TensorData& up, const ActivationBuffer& input,
                                               ExpertActivation activation, float activation_limit, ActivationBuffer& output, uint64_t optimization_flags,
                                               const CompiledOperator* gate_executable = nullptr,
                                               const CompiledOperator* up_executable = nullptr,
                                               ActivationBuffer* quantized_input_scratch = nullptr);
// Input, output, and supplied scratch must be distinct Float32 buffers.
// The fused MXFP4 gate/up kernel requires an empty input_column_indices map;
// mapped weights must use the generic linear path before the activation epilogue.
void forward_gate_up_mxfp4(const TensorData& matrix, const TensorData* bias, const ActivationBuffer& input, ExpertActivation activation, float activation_limit,
                           ActivationBuffer& output, uint64_t optimization_flags, ActivationBuffer* scratch = nullptr);
NCNN_MOE_NODISCARD bool forward_experts_mxfp4(Span<const Mxfp4Task> tasks, Mxfp4Scratch* scratch, uint64_t optimization_flags);
NCNN_MOE_NODISCARD ActivationBuffer forward_rms_norm(const ActivationBuffer& input, const TensorData& weight, float epsilon, float weight_offset);
// Input and output may be the same buffer; each row's RMS is computed before writing it.
void forward_rms_norm(const ActivationBuffer& input, const TensorData& weight, float epsilon, ActivationBuffer& output, float weight_offset);
NCNN_MOE_NODISCARD ActivationBuffer forward_layer_norm(const ActivationBuffer& input, const TensorData& weight, const TensorData& bias, float epsilon);
// Input and output may be the same buffer; each row's statistics are computed before writing it.
void forward_layer_norm(const ActivationBuffer& input, const TensorData& weight, const TensorData& bias, float epsilon, ActivationBuffer& output);
void add_bias_inplace(ActivationBuffer& destination, const TensorData& bias);
void add_batch_inplace(ActivationBuffer& destination, const ActivationBuffer& source);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_OPS_H
