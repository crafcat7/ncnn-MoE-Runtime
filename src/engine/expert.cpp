#include "expert.h"

#include "sessionstate.h"
#include "expertbackend.h"
#include "graph/compiledmodel.h"
#include "kernels/bfloat16.h"
#include "kernels/activation.h"
#include "kernels/fastmath.h"
#include "kernels/ops.h"
#include "kernels/ops_internal.h"
#include "kernels/qnk.h"
#include "kernels/int4.h"
#include "kernels/vector.h"
#include "storage/expertcache.h"
#include "storage/weightstore.h"
#include "backends/capabilities.h"
#include "backends/vulkan/linear/linear.h"
#include "backends/vulkan/vulkan.h"
#include "backends/vulkan/expert/ffn_region.h"
#include "backends/vulkan/expert/host_offload.h"
#include "backends/vulkan/expert/shared_ffn.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/session.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

static const size_t expert_prefetch_limit_size = 4 * 1024;
static const size_t cache_line_size = 64;

static void prefetch_address(const void* address)
{
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(address, 0, 3);
#else
    (void)address;
#endif
}

static void prefetch_buffer(const void* data, size_t size)
{
    if (!data || size == 0)
        return;
    const size_t hinted_size = std::min(size, expert_prefetch_limit_size);
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    for (size_t offset = 0; offset < hinted_size; offset += cache_line_size)
        prefetch_address(ptr + offset);
}

static void prefetch_tensor(const TensorData& tensor)
{
    if (tensor.dtype == DType::Float32)
    {
        const Span<const float> values = tensor.float32_values();
        prefetch_buffer(values.data(), values.size() * sizeof(float));
        return;
    }
    if (tensor.dtype == DType::BFloat16)
    {
        const Span<const uint16_t> values = tensor.bfloat16_values();
        prefetch_buffer(values.data(), values.size() * sizeof(uint16_t));
        return;
    }
    if (tensor.dtype == DType::Int8)
    {
        const Span<const int8_t> values = tensor.int8_values();
        prefetch_buffer(values.data(), values.size());
        return;
    }
    if (tensor.dtype == DType::Float8E4M3)
    {
        const Span<const uint8_t> values = tensor.float8_values();
        prefetch_buffer(values.data(), values.size());
        return;
    }
    if (tensor.dtype == DType::Int64)
    {
        const Span<const int64_t> values = tensor.int64_values();
        prefetch_buffer(values.data(), values.size() * sizeof(int64_t));
        return;
    }
    if (tensor.dtype == DType::MxFp4)
    {
        prefetch_buffer(tensor.mxfp4_blocks.data(), tensor.mxfp4_blocks.size());
        prefetch_buffer(tensor.mxfp4_scales.data(), tensor.mxfp4_scales.size());
        return;
    }
    if (is_qnk_dtype(tensor.dtype))
    {
        const Span<const uint8_t> values = tensor.qnk_values();
        prefetch_buffer(values.data(), values.size());
        return;
    }
    return;
}

static void prefetch_weight(const WeightStore& weights, TensorHandle handle)
{
    if (handle != invalid_tensor_handle) prefetch_tensor(weights.at(handle));
}

static float gated_product(float gate, float up, ExpertActivation activation,
                           float limit, uint64_t flags)
{
    if (activation == ExpertActivation::GptOssSwiGlu)
    {
        if (limit > 0.0f)
        {
            gate = std::min(gate, limit);
            up = clamp_f32(up, -limit, limit);
        }
        return scaled_silu(gate, 1.702f, flags) * (up + 1.0f);
    }
    if (activation == ExpertActivation::DeepSeekSwiGlu && limit > 0.0f)
        up = clamp_f32(up, -limit, limit);
    return expert_activation(gate, activation, limit, flags) * up;
}

static void expert_linear(const TensorData& matrix,
                          const TensorData* bias,
                          const CompiledOperator* executable,
                          const ActivationBuffer& input,
                          ActivationBuffer& output,
                          uint64_t optimization_flags,
                          ActivationBuffer* quantized_input_scratch)
{
    if (bias)
        forward_linear(matrix, *bias, input, output, optimization_flags, executable,
                       ExecutionBackend::Cpu, quantized_input_scratch);
    else
        forward_linear(matrix, input, output, optimization_flags, executable,
                       ExecutionBackend::Cpu, quantized_input_scratch);
}

static void forward_expert(const CompiledModel& model,
                           const ExpertPlan& expert,
                           const ExpertCacheLease* cached_weights,
                           const ActivationBuffer& input,
                           ActivationBuffer& output,
                           ExpertWorkspace& workspace,
                           bool prefetch,
                           uint64_t optimization_flags)
{
    assert(&input != &output);
    const CompiledOperatorTable& operators = model.operators;
    if (expert.gate_up_weight != invalid_tensor_handle)
    {
        const TensorData& gate_up_weight = cached_weights && cached_weights->gate_up ? *cached_weights->gate_up : model.weights.at(expert.gate_up_weight);
        const CompiledOperator* gate_up_operator = cached_weights && cached_weights->gate_up
                                                       ? cached_weights->gate_up_operator
                                                       : operators.find_weight(expert.gate_up_weight);
        if (prefetch)
            prefetch_tensor(gate_up_weight);
        const TensorData* gate_up_bias = expert.gate_up_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.gate_up_bias);
        ActivationBuffer& activated = workspace.projection;
        if (gate_up_weight.dtype == DType::MxFp4 && gate_up_weight.input_column_indices.empty())
        {
            forward_gate_up_mxfp4(gate_up_weight,
                                  gate_up_bias,
                                  input,
                                  expert.activation,
                                  expert.activation_limit,
                                  activated,
                                  optimization_flags,
                                  &workspace.gate);
        }
        else if (expert.layout == ExpertLayout::PackedGateUpDown)
        {
            expert_linear(gate_up_weight, gate_up_bias, gate_up_operator, input, activated,
                          optimization_flags, &workspace.quantized_input);
            const size_t rows = activated.rows();
            const uint32_t intermediate_size = activated.columns() / 2;
            const bool vector_silu = intermediate_size >= 4
                                     && expert.activation_limit <= 0.0f
                                     && has_flag(optimization_flags, OptimizationCpuFastSilu)
                                     && (expert.activation == ExpertActivation::Silu
                                         || expert.activation == ExpertActivation::DeepSeekSwiGlu);
#if defined(_OPENMP)
            if (rows >= 8 && omp_in_parallel() == 0 && cpu_linear_num_threads() > 1)
            {
                workspace.gate.reset(rows, intermediate_size, false);
                const int threads = static_cast<int>(std::min<size_t>(rows, cpu_linear_num_threads()));
#pragma omp parallel for schedule(static) num_threads(threads)
                for (int64_t token_index = 0; token_index < static_cast<int64_t>(rows); ++token_index)
                {
                    const float* source = activated.row(static_cast<size_t>(token_index));
                    float* destination = workspace.gate.row(static_cast<size_t>(token_index));
                    if (vector_silu)
                    {
                        float_silu_mul(destination,
                                       source,
                                       source + intermediate_size,
                                       1.0f,
                                       0.0f,
                                       intermediate_size);
                        continue;
                    }
                    for (uint32_t column = 0; column < intermediate_size; ++column)
                    {
                        const float gate = source[column];
                        const float up = source[intermediate_size + column];
                        destination[column] = gated_product(gate, up, expert.activation,
                                                            expert.activation_limit, optimization_flags);
                    }
                }
                activated.swap(workspace.gate);
            }
            else
#endif
            {
                // Sequential: in-place compaction reuses row 0 storage.
                for (size_t token_index = 0; token_index < rows; ++token_index)
                {
                    const float* source = activated.row(token_index);
                    float* destination = activated.row(0) + token_index * intermediate_size;
                    if (vector_silu)
                    {
                        // FastSilu's stable negative-gate form and this vector
                        // form are algebraically equal but round differently.
                        float_silu_mul(destination,
                                       source,
                                       source + intermediate_size,
                                       1.0f,
                                       0.0f,
                                       intermediate_size);
                        continue;
                    }
                    for (uint32_t column = 0; column < intermediate_size; ++column)
                    {
                        const float gate = source[column];
                        const float up = source[intermediate_size + column];
                        destination[column] = gated_product(gate, up, expert.activation,
                                                            expert.activation_limit, optimization_flags);
                    }
                }
                activated.reset(rows, intermediate_size, false);
            }
        }
        else
        {
            expert_linear(gate_up_weight, gate_up_bias, gate_up_operator, input, activated,
                          optimization_flags, &workspace.quantized_input);
            const size_t rows = activated.rows();
            const uint32_t intermediate_size = activated.columns() / 2;
            for (size_t token_index = 0; token_index < rows; ++token_index)
            {
                const float* source = activated.row(token_index);
                float* destination = activated.row(0) + token_index * intermediate_size;
                for (uint32_t column = 0; column < intermediate_size; ++column)
                {
                    destination[column] = gated_product(source[column * 2], source[column * 2 + 1],
                                                        expert.activation, expert.activation_limit,
                                                        optimization_flags);
                }
            }
            activated.reset(rows, intermediate_size, false);
        }
        const TensorData& down_weight = cached_weights && cached_weights->down ? *cached_weights->down : model.weights.at(expert.down_weight);
        const CompiledOperator* down_operator = cached_weights && cached_weights->down
                                                    ? cached_weights->down_operator
                                                    : operators.find_weight(expert.down_weight);
        if (prefetch)
            prefetch_tensor(down_weight);
        expert_linear(down_weight,
                      expert.down_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.down_bias),
                      down_operator,
                      activated,
                      output,
                      optimization_flags,
                      &workspace.quantized_input);
        return;
    }

    // Cached leases only exist for fused or UpDown experts; both store their
    // pre-down projection in up_weight.
    const bool cached_pair = cached_weights && cached_weights->gate_up && cached_weights->down;
    const TensorData& up_weight = cached_pair
                                      ? *cached_weights->gate_up
                                      : model.weights.at(expert.up_weight);
    const CompiledOperator* up_operator = cached_pair
                                              ? cached_weights->gate_up_operator
                                              : operators.find_weight(expert.up_weight);
    if (prefetch)
        prefetch_tensor(up_weight);
    bool gate_prefetched = false;
    if (expert.gate_weight != invalid_tensor_handle)
    {
        const TensorData& gate_weight = model.weights.at(expert.gate_weight);
        const TensorData& down_weight = model.weights.at(expert.down_weight);
        const CompiledOperator* gate_operator = operators.find_weight(expert.gate_weight);
        const CompiledOperator* down_operator = operators.find_weight(expert.down_weight);
        if (gate_weight.dtype == DType::Float8E4M3
            && up_weight.dtype == DType::Float8E4M3
            && expert.gate_bias == invalid_tensor_handle
            && expert.up_bias == invalid_tensor_handle)
        {
            if (prefetch)
            {
                prefetch_weight(model.weights, expert.gate_weight);
                gate_prefetched = true;
            }
            ActivationBuffer& activated = workspace.projection;
            if (forward_gate_up_float8(gate_weight,
                                       up_weight,
                                       input,
                                       expert.activation,
                                       expert.activation_limit,
                                       activated,
                                       optimization_flags,
                                       gate_operator,
                                       up_operator,
                                       &workspace.quantized_input))
            {
                if (prefetch)
                {
                    prefetch_weight(model.weights, expert.down_weight);
                }
                expert_linear(down_weight,
                              nullptr,
                              down_operator,
                              activated,
                              output,
                              optimization_flags,
                              &workspace.quantized_input);
                return;
            }
        }
    }
    ActivationBuffer& up = workspace.projection;
    if (prefetch && !gate_prefetched && expert.gate_weight != invalid_tensor_handle)
        prefetch_weight(model.weights, expert.gate_weight);
    const bool paired = expert.gate_weight != invalid_tensor_handle
                        && expert.gate_bias == invalid_tensor_handle
                        && expert.up_bias == invalid_tensor_handle
                        && (up_weight.dtype == DType::BFloat16 || up_weight.dtype == DType::Float8E4M3
                            || (up_weight.dtype == model.weights.at(expert.gate_weight).dtype
                                && qnk_q8_enabled(optimization_flags)
                                && qnk_has_q8k(up_weight.dtype))
#if defined(__aarch64__) || defined(_M_ARM64)
                            || is_qnk_dtype(up_weight.dtype)
#endif
                                )
                        && forward_linear({&up_weight, &model.weights.at(expert.gate_weight)}, input,
                                          {&up, &workspace.gate}, optimization_flags,
                                          {operators.find_weight(expert.up_weight),
                                           operators.find_weight(expert.gate_weight)},
                                          &workspace.quantized_input);
    if (!paired)
        expert_linear(up_weight,
                      expert.up_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.up_bias),
                      up_operator,
                      input,
                      up,
                      optimization_flags,
                      &workspace.quantized_input);
    const size_t act_rows = up.rows();
#if defined(_OPENMP)
    const bool nested = omp_in_parallel() != 0;
#else
    const bool nested = false;
#endif
    const int act_threads = act_rows > 1 && !nested
                                ? static_cast<int>(std::min<size_t>(act_rows, static_cast<size_t>(cpu_linear_num_threads())))
                                : 1;
    if (expert.gate_weight != invalid_tensor_handle)
    {
        ActivationBuffer& gate = workspace.gate;
        if (!paired)
            expert_linear(model.weights.at(expert.gate_weight),
                          expert.gate_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.gate_bias),
                          operators.find_weight(expert.gate_weight),
                          input,
                          gate,
                          optimization_flags,
                          &workspace.quantized_input);
        const bool vector_silu = up.columns() >= 4
                                 && expert.activation_limit <= 0.0f
                                 && has_flag(optimization_flags, OptimizationCpuFastSilu)
                                 && (expert.activation == ExpertActivation::Silu
                                     || expert.activation == ExpertActivation::DeepSeekSwiGlu);
#pragma omp parallel for schedule(static) num_threads(act_threads) if (act_threads > 1)
        for (int64_t index = 0; index < static_cast<int64_t>(act_rows); ++index)
        {
            const size_t token = static_cast<size_t>(index);
            float* up_row = up.row(token);
            const float* gate_row = gate.row(token);
            if (vector_silu)
            {
                float_silu_mul(up_row,
                               gate_row,
                               up_row,
                               1.0f,
                               0.0f,
                               up.columns());
                continue;
            }
            for (uint32_t column = 0; column < up.columns(); ++column)
            {
                up_row[column] = gated_product(gate_row[column], up_row[column], expert.activation,
                                               expert.activation_limit, optimization_flags);
            }
        }
    }
    else
    {
#pragma omp parallel for schedule(static) num_threads(act_threads) if (act_threads > 1)
        for (int64_t index = 0; index < static_cast<int64_t>(act_rows); ++index)
        {
            float* token = up.row(static_cast<size_t>(index));
            for (uint32_t column = 0; column < up.columns(); ++column)
                token[column] = expert_activation(token[column],
                                                  expert.activation,
                                                  expert.activation_limit,
                                                  optimization_flags);
        }
    }
    const TensorData& down_weight = cached_pair
                                        ? *cached_weights->down
                                        : model.weights.at(expert.down_weight);
    const CompiledOperator* down_operator = cached_pair
                                                ? cached_weights->down_operator
                                                : operators.find_weight(expert.down_weight);
    if (prefetch)
        prefetch_tensor(down_weight);
    expert_linear(down_weight,
                  expert.down_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.down_bias),
                  down_operator,
                  up,
                  output,
                  optimization_flags,
                  &workspace.quantized_input);
}

// The model owns these tensors until its backend has drained all uploads.
// Borrowing avoids a host copy while the asynchronous demand retains them.
static std::shared_ptr<const TensorData> borrow_resident_tensor(const TensorData& tensor)
{
    return std::shared_ptr<const TensorData>(std::shared_ptr<const TensorData>{}, &tensor);
}

static std::string gpu_expert_error(const CompiledModel& model, uint32_t group,
                                    const char* operation, const char* reason)
{
    uint32_t device = model.opt.vulkan_device_index;
    if (group < model.net.layer_plans.size())
        device = model.net.layer_plans[group].vulkan_device_index;
    else if (group - model.net.layer_plans.size() < model.speculative.net.layer_plans.size())
        device = model.speculative.net.layer_plans[group - model.net.layer_plans.size()].vulkan_device_index;
    return std::string(reason) + " (layer " + std::to_string(group) + ", op " + operation
           + ", Vulkan device " + std::to_string(device) + ")";
}

static ExpertDemandRequest expert_demand(const CompiledModel& model, const ExpertPlan& expert,
                                         uint32_t group, const ExpertCacheLease& lease = {})
{
    const auto& weights = model.weights;
    const TensorHandle gate_bias = ffn_gate_bias(expert);
    const TensorHandle up = ffn_up_weight(expert);
    return {expert.cache_key,
            lease.gate_up ? lease.gate_up : borrow_resident_tensor(weights.at(ffn_gate_weight(expert))),
            gate_bias == invalid_tensor_handle ? nullptr : &weights.at(gate_bias),
            lease.down ? lease.down : borrow_resident_tensor(weights.at(expert.down_weight)),
            expert.down_bias == invalid_tensor_handle ? nullptr : &weights.at(expert.down_bias),
            group, expert.activation_limit, expert.activation,
            up == invalid_tensor_handle ? nullptr : borrow_resident_tensor(weights.at(up)),
            up == invalid_tensor_handle || expert.up_bias == invalid_tensor_handle ? nullptr : &weights.at(expert.up_bias),
            expert.layout == ExpertLayout::InterleavedGateUpDown};
}

static bool forward_cached_dense_ffn(const CompiledModel& model,
                                     const ExpertPlan& ffn,
                                     const ActivationBuffer& input,
                                     ActivationBuffer& output,
                                     std::vector<ExpertStatus>& results)
{
    if (!model.expert_backend || ffn.cache_key.empty()
        || !uses_vulkan(model.opt.hybrid_mode)
        || has_flag(model.opt.flags, OptionDisableGpuExpertExecution))
        return false;

    ExpertRequest request;
    request.key = ffn.cache_key;
    request.input = &input;
    request.output = &output;
    request.weight_size = ffn.weight_size;
    const auto execute = [&]() {
        auto submission = model.expert_backend->submit_batch({&request, 1});
        if (!submission)
            return ExpertStatus::Failed;
        const auto reservations = submission->reservations();
        if (reservations.size() != 1)
        {
            submission->abort();
            return ExpertStatus::Failed;
        }
        if (reservations.front() != ExpertStatus::Executed)
        {
            const auto result = reservations.front();
            submission->abort();
            return result;
        }
        results.clear();
        submission->wait(results);
        if (results.size() != 1 || results.front() != ExpertStatus::Executed
            || !submission->commit())
        {
            submission->abort();
            return ExpertStatus::Failed;
        }
        return output.rows() == input.rows()
                       && output.columns() == model.weights.at(ffn.down_weight).shape[0]
                   ? ExpertStatus::Executed
                   : ExpertStatus::Failed;
    };
    const ExpertStatus resident = execute();
    if (resident == ExpertStatus::Executed)
        return true;
    if (resident != ExpertStatus::NotResident)
        return false;

    auto demand = expert_demand(model, ffn, ffn.residency_group);
    auto upload = model.expert_backend->begin_demand_batch({&demand, 1});
    if (!upload)
        return false;
    std::array<std::shared_ptr<const void>, 1> pins;
    if (upload->wait(pins) != 1 || !pins.front())
    {
        upload->abort();
        return false;
    }
    upload.reset();
    // Keep the demand pin until the execution submission has captured and
    // completed its entry. Both use the same eviction and publication rules.
    return execute() == ExpertStatus::Executed;
}

Result<void> forward_dense_ffn(const CompiledModel& model,
                               const ExpertPlan& ffn,
                               const ActivationBuffer& input,
                               ActivationBuffer& output,
                               ExpertWorkspace& workspace,
                               ExecutionBackend backend)
{
    try
    {
        const bool require_gpu_execution = backend == ExecutionBackend::Vulkan
                                           && uses_vulkan(model.opt.hybrid_mode);
        if (ffn.use_gpu_cache)
        {
            if (backend == ExecutionBackend::Vulkan
                && forward_cached_dense_ffn(model, ffn, input, output, workspace.results))
                return {};
            if (require_gpu_execution)
                return Error{ErrorCode::InternalError, gpu_expert_error(model, ffn.residency_group, "DenseFfn",
                                                                        "Vulkan dense FFN demand upload, execution or publication failed")};
            forward_expert(model, ffn, nullptr, input, output, workspace, false, model.opt.optimization_flags);
            return {};
        }
        if (backend == ExecutionBackend::Vulkan)
        {
            const CompiledOperator& fused = model.operators.at(ffn.vulkan_operator);
            if (fused.qnk_expert)
            {
                if (fused.qnk_expert->forward(input, output))
                    return {};
                return Error{ErrorCode::InternalError, gpu_expert_error(model, ffn.residency_group, "DenseFfn", "Vulkan dense FFN execution failed")};
            }
            const auto& float8_up = model.operators.at_weight(ffn.up_weight).float8;
            const auto& float8_down = model.operators.at_weight(ffn.down_weight).float8;
            if (fused.float8 && float8_up && float8_down)
            {
                // Unclamped SwiGLU has identical Silu and DeepSeek semantics.
                const float limit = ffn.activation == ExpertActivation::Silu ? 0.f : ffn.activation_limit;
                if (fused.float8->forward_swiglu_chain(input, *float8_up, *float8_down,
                                                       ExpertActivation::DeepSeekSwiGlu, limit, output))
                    return {};
                return Error{ErrorCode::InternalError, gpu_expert_error(model, ffn.residency_group, "DenseFfn", "Vulkan FP8 FFN execution failed")};
            }
            const CompiledOperator& down = model.operators.at_weight(ffn.down_weight);
            if (fused.bfloat16 && down.bfloat16)
            {
                if (fused.bfloat16->forward_swiglu_chain(input, *down.bfloat16,
                                                         model.weights.at(ffn.up_weight).shape[0],
                                                         ffn.activation, ffn.activation_limit, false, output))
                    return {};
                return Error{ErrorCode::InternalError, gpu_expert_error(model, ffn.residency_group, "DenseFfn", "Vulkan dense FFN execution failed")};
            }
            if (require_gpu_execution)
                return Error{ErrorCode::InternalError, gpu_expert_error(model, ffn.residency_group, "DenseFfn", "Vulkan dense FFN has no complete GPU operator")};
            const TensorHandle gate_handle = ffn_gate_weight(ffn);
            const TensorHandle up_handle = ffn_up_weight(ffn);
            if (up_handle != invalid_tensor_handle)
            {
                const uint64_t flags = model.opt.optimization_flags;
                forward_linear(model.weights.at(gate_handle), input, workspace.gate,
                               flags, model.operators.find_weight(gate_handle), backend, &workspace.quantized_input);
                forward_linear(model.weights.at(up_handle), input, workspace.projection,
                               flags, model.operators.find_weight(up_handle), backend, &workspace.quantized_input);
                for (size_t row = 0; row < input.rows(); ++row)
                {
                    float* up = workspace.projection.row(row);
                    const float* gate = workspace.gate.row(row);
                    for (uint32_t column = 0; column < workspace.projection.columns(); ++column)
                        up[column] = gated_product(gate[column], up[column], ffn.activation,
                                                   ffn.activation_limit, flags);
                }
                forward_linear(model.weights.at(ffn.down_weight), workspace.projection, output,
                               flags, &down, backend, &workspace.quantized_input);
                return {};
            }
        }
        forward_expert(model, ffn, nullptr, input, output, workspace, false, model.opt.optimization_flags);
        return {};
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        return Error{ErrorCode::InternalError, "dense FFN execution failed"};
    }
}

static Result<void> forward_shared_expert(const CompiledModel& model, const CompiledLayerPlan& layer, LayerState& state)
{
    ActivationBuffer& output = state.shared_expert_output;
    const MoeBlockPlan& moe = layer.moe;
    const ActivationBuffer& input = state.normalized;
    assert(moe.has_shared_expert && input.columns() == model.descriptor.hidden_size);
    const auto& device_input = state.normalized_device;
    const bool on_device = device_input && !device_input->empty();
    const bool require_device = state.require_device_execution;
    try
    {
        const ExpertPlan& expert = moe.shared_expert;
        const uint64_t optimization_flags = model.opt.optimization_flags;
        const bool has_router_gate = moe.shared_expert_gate_weight != invalid_tensor_handle;
        const auto& qnk_shared = model.operators.at(expert.vulkan_operator).qnk_expert;
        if (require_device && !on_device)
            return Error{ErrorCode::InternalError, gpu_expert_error(model, expert.residency_group, "SharedExpert", "Vulkan Shared Expert requires a completed device input and output")};
        if (qnk_shared && (!has_router_gate || qnk_shared->has_router_gate()))
        {
            if (on_device)
            {
                auto completed = std::make_shared<DeviceTensor_vulkan>();
                if (qnk_shared->forward_device(*device_input, *completed))
                {
                    state.shared_expert_device_output = std::move(completed);
                    return {};
                }
                return Error{ErrorCode::InternalError, gpu_expert_error(model, expert.residency_group, "SharedExpert", "Vulkan native Shared Expert device execution failed")};
            }
            if (qnk_shared->forward(input, output))
                return {};
            return Error{ErrorCode::InternalError, gpu_expert_error(model, expert.residency_group, "SharedExpert", "Vulkan native Shared Expert execution failed")};
        }
        const auto& float8_gate = model.operators.at_weight(expert.gate_weight).float8;
        const auto& float8_up = model.operators.at_weight(expert.up_weight).float8;
        const auto& float8_down = model.operators.at_weight(expert.down_weight).float8;
        if (!has_router_gate && float8_gate && float8_up && float8_down && expert.activation == ExpertActivation::DeepSeekSwiGlu)
        {
            if (on_device)
            {
                auto completed = std::make_shared<DeviceTensor_vulkan>();
                if (float8_gate->forward_swiglu_chain_device(*device_input, *float8_up, *float8_down, expert.activation, expert.activation_limit, *completed))
                {
                    state.shared_expert_device_output = std::move(completed);
                    return {};
                }
            }
            if (!require_device && float8_gate->forward_swiglu_chain(input, *float8_up, *float8_down, expert.activation, expert.activation_limit, output))
                return {};
        }
        const CompiledOperator& fused_shared_operator = model.operators.at(moe.fused_shared_input_bfloat16_operator);
        bool shared_bfloat_chain_attempted = false;
        if (fused_shared_operator.bfloat16
            && expert.down_weight != invalid_tensor_handle)
        {
            const CompiledOperator& down_operator = model.operators.at_weight(expert.down_weight);
            if (down_operator.bfloat16)
            {
                shared_bfloat_chain_attempted = true;
                const uint32_t intermediate = model.weights.at(expert.up_weight).shape[0];
                if (on_device)
                {
                    auto completed = std::make_shared<DeviceTensor_vulkan>();
                    if (fused_shared_operator.bfloat16->forward_swiglu_chain_device(*device_input,
                                                                                    *down_operator.bfloat16,
                                                                                    intermediate,
                                                                                    expert.activation,
                                                                                    expert.activation_limit,
                                                                                    has_router_gate,
                                                                                    *completed))
                    {
                        state.shared_expert_device_output = std::move(completed);
                        return {};
                    }
                }
                if (!require_device && fused_shared_operator.bfloat16->forward_swiglu_chain(input, *down_operator.bfloat16, intermediate, expert.activation, expert.activation_limit, has_router_gate, output))
                {
                    return {};
                }
            }
        }
        if (layer.shared_backend == ExecutionBackend::Vulkan || require_device)
            return Error{ErrorCode::InternalError, gpu_expert_error(model, expert.residency_group, "SharedExpert", "Vulkan Shared Expert has no completed GPU chain or router gate")};
        if (!state.shared)
            state.shared.reset(new ExpertWorkspace);
        ExpertWorkspace& workspace = *state.shared;
        if (fused_shared_operator.bfloat16)
        {
            ActivationBuffer& fused = workspace.projection;
            if (fused_shared_operator.bfloat16->forward(input,
                                                        fused))
            {
                const uint32_t intermediate = model.weights.at(expert.up_weight).shape[0];
                const uint32_t expected_columns = intermediate * 2 + (has_router_gate ? 1 : 0);
                if (fused.columns() == expected_columns)
                {
                    ActivationBuffer& activated = workspace.gate;
                    activated.reset(fused.rows(), intermediate, false);
                    for (size_t token_index = 0;
                         token_index < fused.rows();
                         ++token_index)
                    {
                        const float* source = fused.row(token_index);
                        float* destination = activated.row(token_index);
                        for (uint32_t column = 0;
                             column < intermediate;
                             ++column)
                        {
                            destination[column] = gated_product(source[column],
                                                                source[intermediate + column],
                                                                expert.activation,
                                                                expert.activation_limit,
                                                                optimization_flags);
                        }
                    }
                    expert_linear(model.weights.at(expert.down_weight),
                                  nullptr,
                                  model.operators.find_weight(expert.down_weight),
                                  activated,
                                  output,
                                  optimization_flags,
                                  &workspace.quantized_input);
                    if (has_router_gate)
                    {
                        for (size_t token_index = 0;
                             token_index < output.rows();
                             ++token_index)
                        {
                            const float scale = 1.0f
                                                / (1.0f
                                                   + float_approximate_exp(-fused.row(token_index)
                                                                                [intermediate * 2]));
                            float* token = output.row(token_index);
                            for (uint32_t column = 0;
                                 column < output.columns();
                                 ++column)
                            {
                                token[column] *= scale;
                            }
                        }
                    }
                    return {};
                }
            }
        }

        const ExecutionBackend backend = !shared_bfloat_chain_attempted
                                                 && support_vulkan_shared_experts(model.operators, moe)
                                             ? ExecutionBackend::Vulkan
                                             : ExecutionBackend::Cpu;
        auto dense = forward_dense_ffn(model, moe.shared_expert, input, output, workspace,
                                       backend);
        if (!dense)
            return dense;
        if (!has_router_gate)
            return {};
        ActivationBuffer& gate = workspace.gate;
        forward_linear(model.weights.at(moe.shared_expert_gate_weight),
                       input,
                       gate,
                       optimization_flags,
                       model.operators.find_weight(moe.shared_expert_gate_weight),
                       backend,
                       &workspace.quantized_input);
        assert(gate.columns() == 1);
        for (size_t token_index = 0; token_index < output.rows(); ++token_index)
        {
            const float scale = 1.0f / (1.0f + float_approximate_exp(-gate.row(token_index)[0]));
            float* token = output.row(token_index);
            for (uint32_t column = 0; column < output.columns(); ++column)
                token[column] *= scale;
        }
        return {};
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        return Error{ErrorCode::InternalError, "shared Expert execution failed"};
    }
}

static uint64_t microseconds_since(uint64_t start_us)
{
    if (start_us == 0)
        return 0;
    const uint64_t now_us = monotonic_time_us();
    return now_us >= start_us ? now_us - start_us : 0;
}

static void gather_tokens(const ActivationBuffer& source, Span<const ExpertRoute> routes, ActivationBuffer& gathered)
{
    gathered.reset(routes.size(), source.columns(), false);
    for (size_t route_index = 0; route_index < routes.size(); ++route_index)
    {
        std::copy_n(source.row(routes[route_index].token_index), source.columns(), gathered.row(route_index));
    }
}

// expert_host_layers is resolved at load time into EffectiveOption. Host
// placement is layer-granular for main-graph layers only: speculative (MTP
// draft) layers keep their Expert groups on the device cache.
bool is_host_expert_layer(const CompiledModel& model,
                          const MoeBlockPlan& moe,
                          uint32_t residency_group) noexcept
{
    if (model.opt.expert_host_layers == 0
        || model.opt.hybrid_mode != HybridMode::HybridExperts
        || residency_group >= model.opt.expert_host_layers
        || residency_group >= model.net.layer_plans.size()
        || moe.experts.empty())
    {
        return false;
    }
    // Residency groups are main-graph layer ids here. Pointer identity keeps a
    // speculative Expert group that happens to reuse a prefix layer id from
    // matching a host-placed main-graph layer.
    return &model.net.layer_plans[residency_group].moe == &moe;
}

struct SharedOverlap
{
    const CompiledModel& model;
    const CompiledLayerPlan* layer;
    LayerState& state;
    Result<void> result;
};

static void run_shared_overlap(void* data)
{
    SharedOverlap& work = *static_cast<SharedOverlap*>(data);
    work.result = forward_shared_expert(work.model, *work.layer, work.state);
    work.layer = nullptr;
}

// A host wave can run alongside both the Shared Expert and a prediction.
// Keep its worker separate and drain it on every early return.
class HostOverlapLane
{
public:
    explicit HostOverlapLane(SharedOverlap* overlap)
    {
        if (!overlap) return;
        static thread_local CpuTaskWorker lane;
        if (lane.try_submit(run_shared_overlap, overlap))
            worker = &lane;
        else
            run_shared_overlap(overlap);
    }

    ~HostOverlapLane()
    {
        if (worker) worker->wait();
    }

private:
    HostOverlapLane(const HostOverlapLane&);
    HostOverlapLane& operator=(const HostOverlapLane&);

    CpuTaskWorker* worker = nullptr;
};

static void forward_experts(const CompiledModel& model,
                            const MoeBlockPlan& moe,
                            const ActivationBuffer& normalized,
                            Span<ExpertState> slots,
                            Span<const size_t> indices,
                            ExpertScratch& scratch,
                            bool prefetch)
{
    const uint64_t optimization_flags = model.opt.optimization_flags;

    const bool single = normalized.rows() == 1 && normalized.dtype() == DType::Float32;
    const bool direct_input = single
                              && std::all_of(indices.begin(), indices.end(), [&](size_t i) {
                                     const auto& routes = slots[i].batch.routes;
                                     return routes.size() == 1 && routes.front().token_index == 0;
                                 });
    if (!direct_input)
    {
        for (size_t i : indices)
        {
            auto& slot = slots[i];
            if (!slot.input.rows())
                gather_tokens(normalized, slot.batch.routes, slot.input);
        }
    }
    std::vector<Mxfp4Task>& decode_tasks = scratch.decode_tasks;
    decode_tasks.clear();
    bool prefetched_batch_weights = false;
    const ExpertState& first_active = slots[indices.front()];
    const ExpertPlan& first_expert = moe.experts[first_active.batch.expert_id];
    const TensorData* first_gate_up = first_active.lease.gate_up.get();
    if (!first_gate_up && first_expert.gate_up_weight != invalid_tensor_handle)
        first_gate_up = &model.weights.at(first_expert.gate_up_weight);
    if (first_expert.gate_up_weight != invalid_tensor_handle && first_gate_up && first_gate_up->dtype == DType::MxFp4)
    {
        decode_tasks.reserve(indices.size());
        for (size_t i : indices)
        {
            ExpertState& active = slots[i];
            const ActivationBuffer& input = direct_input ? normalized : active.input;
            const ExpertPlan& expert = moe.experts[active.batch.expert_id];
            Mxfp4Task task;
            if (active.lease.gate_up)
            {
                task.gate_up = active.lease.gate_up.get();
                task.gate_up_operator = active.lease.gate_up_operator;
            }
            else if (expert.gate_up_weight != invalid_tensor_handle)
            {
                task.gate_up = &model.weights.at(expert.gate_up_weight);
                task.gate_up_operator = model.operators.find_weight(expert.gate_up_weight);
            }
            task.gate_up_bias = expert.gate_up_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.gate_up_bias);
            if (active.lease.down)
            {
                task.down = active.lease.down.get();
                task.down_operator = active.lease.down_operator;
            }
            else if (expert.down_weight != invalid_tensor_handle)
            {
                task.down = &model.weights.at(expert.down_weight);
                task.down_operator = model.operators.find_weight(expert.down_weight);
            }
            task.down_bias = expert.down_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.down_bias);
            task.input = &input;
            task.output = &active.output;
            task.activation = expert.activation;
            task.activation_limit = expert.activation_limit;
            decode_tasks.push_back(task);
        }

        prefetched_batch_weights = prefetch
                                   && std::all_of(decode_tasks.begin(),
                                                  decode_tasks.end(),
                                                  [](const Mxfp4Task& task) {
                                                      return task.gate_up
                                                             && task.down
                                                             && task.gate_up->dtype == DType::MxFp4
                                                             && task.down->dtype == DType::MxFp4;
                                                  });
        if (prefetched_batch_weights)
        {
            for (size_t task_index = 0; task_index < decode_tasks.size(); ++task_index)
            {
                prefetch_tensor(*decode_tasks[task_index].gate_up);
                prefetch_tensor(*decode_tasks[task_index].down);
            }
        }

        if (!scratch.kernels)
            scratch.kernels.reset(new Mxfp4Scratch);
        if (forward_experts_mxfp4(decode_tasks, scratch.kernels.get(), optimization_flags))
            return;
    }

    bool parallelize_experts = false;
    int expert_team_size = 1;
#if defined(_OPENMP)
    bool parallelize_matrices = false;
    expert_team_size = std::min(static_cast<int>(indices.size()), static_cast<int>(cpu_linear_num_threads()));
    parallelize_experts = expert_team_size > 1;
    if (parallelize_experts
        && expert_team_size <= static_cast<int>(cpu_linear_num_threads() / 2))
    {
        // BF16 Experts may underfill the outer team. Prefer matrix teams
        // only when every projection can use at least twice as many threads.
        parallelize_matrices = true;
        for (size_t i : indices)
        {
            const ExpertState& active = slots[i];
            const ActivationBuffer& input = direct_input ? normalized : active.input;
            const ExpertPlan& expert = moe.experts[active.batch.expert_id];
            const TensorData* gate_up = active.lease.gate_up.get();
            if (!gate_up && expert.gate_up_weight != invalid_tensor_handle)
                gate_up = &model.weights.at(expert.gate_up_weight);
            const TensorData* down = active.lease.down.get();
            if (!down && expert.down_weight != invalid_tensor_handle)
                down = &model.weights.at(expert.down_weight);
            for (const TensorData* matrix : {gate_up, down})
            {
                if (!matrix || matrix->shape.size() != 2 || matrix->dtype != DType::BFloat16)
                {
                    parallelize_matrices = false;
                    break;
                }
                const uint64_t operation_count = static_cast<uint64_t>(matrix->shape[0])
                                                 * matrix->shape[1] * input.rows();
                if (cpu_linear_team_size(operation_count, matrix->dtype) / 2 < expert_team_size)
                {
                    parallelize_matrices = false;
                    break;
                }
            }
            if (!parallelize_matrices)
                break;
        }
        parallelize_experts = !parallelize_matrices;
    }
#endif
#if defined(_OPENMP) && (defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || defined(_M_X64))
    if (parallelize_matrices && indices.size() >= 2 && !prefetch && single)
    {
        const size_t active_count = indices.size();
        const uint32_t input_columns = normalized.columns();
        const auto executable = [](const CompiledOperator* op) {
            return op && (op->command_graph_linear || op->bfloat16 || op->float8 || op->qnk || op->attention || op->latent_attention || op->latent_layer || op->layer_head || op->gated_delta);
        };
        const TensorData* first_gate_up = nullptr;
        const TensorData* first_down = nullptr;
        bool grouped_bfloat16 = input_columns != 0;
        for (size_t i : indices)
        {
            const ExpertState& active = slots[i];
            const ActivationBuffer& input = direct_input ? normalized : active.input;
            const ExpertPlan& expert = moe.experts[active.batch.expert_id];
            if (expert.layout != ExpertLayout::PackedGateUpDown
                || expert.gate_up_weight == invalid_tensor_handle
                || expert.down_weight == invalid_tensor_handle
                || active.batch.routes.size() != 1 || input.rows() != 1
                || input.columns() != input_columns
                || input.dtype() != DType::Float32
                || active.output.dtype() != DType::Float32
                || input.bytes().data() == active.output.bytes().data())
            {
                grouped_bfloat16 = false;
                break;
            }

            const TensorData& gate_up = active.lease.gate_up
                                            ? *active.lease.gate_up
                                            : model.weights.at(expert.gate_up_weight);
            const TensorData& down = active.lease.down
                                         ? *active.lease.down
                                         : model.weights.at(expert.down_weight);
            // The matrix-team check above already requires 2D BF16 weights.
            const CompiledOperator* gate_op = active.lease.gate_up
                                                  ? active.lease.gate_up_operator
                                                  : model.operators.find_weight(expert.gate_up_weight);
            const CompiledOperator* down_op = active.lease.down
                                                  ? active.lease.down_operator
                                                  : model.operators.find_weight(expert.down_weight);
            if (expert.gate_up_bias != invalid_tensor_handle
                || expert.down_bias != invalid_tensor_handle
                || gate_up.shape[0] % 2 != 0 || gate_up.shape[1] != input_columns
                || down.shape[0] != input_columns
                || down.shape[1] != gate_up.shape[0] / 2
                || gate_up.bfloat16_values().size() != gate_up.element_count()
                || down.bfloat16_values().size() != down.element_count()
                || executable(gate_op) || executable(down_op))
            {
                grouped_bfloat16 = false;
                break;
            }
            if (!first_gate_up)
            {
                first_gate_up = &gate_up;
                first_down = &down;
            }
            else if (gate_up.shape != first_gate_up->shape
                     || down.shape != first_down->shape)
            {
                grouped_bfloat16 = false;
                break;
            }
        }

        if (grouped_bfloat16)
        {
            const uint32_t intermediate_size = first_gate_up->shape[0] / 2;
            const uint32_t gate_rows = first_gate_up->shape[0];
            const uint32_t gate_groups = gate_rows / 8 + (gate_rows % 8 != 0);
            const uint32_t down_groups = input_columns / 8 + (input_columns % 8 != 0);
            const int64_t gate_tasks = static_cast<int64_t>(active_count * gate_groups);
            const int64_t down_tasks = static_cast<int64_t>(active_count * down_groups);
            const size_t gate_limit = input_columns <= 1024
                                          ? 4u * 1024u * 1024u
                                          : 512u * 1024u;
            const size_t down_limit = intermediate_size <= 1024
                                          ? 4u * 1024u * 1024u
                                          : 512u * 1024u;
            const bool gate_gemm = gate_rows >= 2 && input_columns >= 16
                                   && first_gate_up->element_count() <= gate_limit;
            const bool down_gemm = input_columns >= 2 && intermediate_size >= 16
                                   && first_down->element_count() <= down_limit;
            if (scratch.expert_workspaces.size() < active_count)
                scratch.expert_workspaces.resize(active_count);
            for (size_t slot = 0; slot < active_count; ++slot)
            {
                ExpertState& active = slots[indices[slot]];
                // Retain the gate/up stride across decode calls; down reads its first half.
                scratch.expert_workspaces[slot].projection.reset(1, gate_rows, false);
                active.output.reset(1, input_columns, false);
            }

#if defined(__GNUC__) || defined(__clang__)
            const auto forward = [&](size_t slot, uint32_t group, bool gate) __attribute__((always_inline)) {
#else
            const auto forward = [&](size_t slot, uint32_t group, bool gate) {
#endif
                ExpertState& active = slots[indices[slot]];
                const ExpertPlan& expert = moe.experts[active.batch.expert_id];
                const TensorData& matrix = gate
                                               ? (active.lease.gate_up
                                                      ? *active.lease.gate_up
                                                      : model.weights.at(expert.gate_up_weight))
                                               : (active.lease.down
                                                      ? *active.lease.down
                                                      : model.weights.at(expert.down_weight));
                const uint32_t columns = gate ? input_columns : intermediate_size;
                const uint32_t output_columns = gate ? gate_rows : input_columns;
                const uint32_t first_row = group * 8;
                const uint32_t rows = std::min(8u, output_columns - first_row);
                const bool use_gemm = gate ? gate_gemm : down_gemm;
                const ActivationBuffer& source = direct_input ? normalized : active.input;
                const float* input = gate
                                         ? source.row(0)
                                         : scratch.expert_workspaces[slot].projection.row(0);
                float* output = gate
                                    ? scratch.expert_workspaces[slot].projection.row(0)
                                    : active.output.row(0);
                const Span<const uint16_t> weights = matrix.bfloat16_values();
                const uint16_t* weight = weights.data() + static_cast<size_t>(first_row) * columns;
                if (use_gemm)
                    bfloat16_gemm_4x8(weight, columns, input, columns, columns,
                                      rows, 1, output + first_row, output_columns);
                else
                    for (uint32_t row = 0; row < rows; ++row)
                        output[first_row + row] = bfloat16_dot(weights.data() + static_cast<size_t>(first_row + row) * columns,
                                                               input, columns);
            };

#pragma omp parallel num_threads(cpu_linear_num_threads())
            {
#pragma omp for schedule(static)
                for (int64_t task = 0; task < gate_tasks; ++task)
                    forward(static_cast<size_t>(task) / gate_groups,
                            static_cast<uint32_t>(task % gate_groups), true);

#pragma omp for schedule(static)
                for (int64_t task = 0; task < static_cast<int64_t>(active_count); ++task)
                {
                    const size_t slot = static_cast<size_t>(task);
                    ExpertState& active = slots[indices[slot]];
                    const ExpertPlan& expert = moe.experts[active.batch.expert_id];
                    float* values = scratch.expert_workspaces[slot].projection.row(0);
                    const bool vector_silu = intermediate_size >= 4
                                             && expert.activation_limit <= 0.0f
                                             && has_flag(model.opt.optimization_flags,
                                                         OptimizationCpuFastSilu)
                                             && (expert.activation == ExpertActivation::Silu
                                                 || expert.activation == ExpertActivation::DeepSeekSwiGlu);
                    if (vector_silu)
                        float_silu_mul(values, values, values + intermediate_size,
                                       1.0f, 0.0f, intermediate_size);
                    else
                        for (uint32_t column = 0; column < intermediate_size; ++column)
                            values[column] = expert_activation(values[column], expert.activation,
                                                               expert.activation_limit,
                                                               model.opt.optimization_flags)
                                             * values[intermediate_size + column];
                }

#pragma omp for schedule(static)
                for (int64_t task = 0; task < down_tasks; ++task)
                    forward(static_cast<size_t>(task) / down_groups,
                            static_cast<uint32_t>(task % down_groups), false);
            }
            return;
        }
    }
#endif
    const int64_t count = static_cast<int64_t>(indices.size());
    const size_t workspace_count = parallelize_experts
                                       ? static_cast<size_t>(expert_team_size)
                                       : 1;
    if (scratch.expert_workspaces.size() < workspace_count)
        scratch.expert_workspaces.resize(workspace_count);
    const auto forward = [&](int64_t task_index, size_t workspace_index) {
        ExpertState& active = slots[indices[static_cast<size_t>(task_index)]];
        const uint32_t expert_id = active.batch.expert_id;
        const ActivationBuffer& input = direct_input ? normalized : active.input;
        forward_expert(model,
                       moe.experts[expert_id],
                       active.lease.gate_up ? &active.lease : nullptr,
                       input,
                       active.output,
                       scratch.expert_workspaces[workspace_index],
                       prefetch && !prefetched_batch_weights,
                       optimization_flags);
    };
    if (!parallelize_experts)
    {
        for (int64_t task_index = 0; task_index < count; ++task_index)
            forward(task_index, 0);
        return;
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(expert_team_size)
    for (int64_t task_index = 0; task_index < count; ++task_index)
    {
        size_t workspace_index = 0;
#if defined(_OPENMP)
        workspace_index = static_cast<size_t>(omp_get_thread_num());
#endif
        forward(task_index, workspace_index);
    }
    return;
}

// Append leased slots after any model-owned rows. Compact outstanding
// requests in route order, including the unexamined tail.
static void take_ready(ExpertScratch& scratch, Span<ExpertState> slots)
{
    auto& pending = scratch.pending_indices;
    auto& ready = scratch.ready_indices;
    auto& requests = scratch.cache_requests;
    auto& leases = scratch.cache_leases;
    size_t left = 0;
    for (size_t i = 0; i < pending.size(); ++i)
    {
        if (i < leases.size() && leases[i].gate_up && leases[i].down)
        {
            slots[pending[i]].lease = std::move(leases[i]);
            ready.push_back(pending[i]);
            continue;
        }
        if (left != i)
        {
            requests[left] = requests[i];
            pending[left] = pending[i];
        }
        ++left;
    }
    assert(left < pending.size());
    pending.resize(left);
    requests.resize(left);
}

bool support_vulkan_expert(const ExpertPlan& expert,
                           const TensorData& gate_up,
                           const TensorData& down,
                           uint64_t optimization_flags,
                           const TensorData* up)
{
    if (gate_up.shape.size() != 2 || down.shape.size() != 2)
        return false;

    // UpDown experts keep only the ungated projection in their primary handle.
    const bool up_down = expert.layout == ExpertLayout::UpDown && !up;
    const uint32_t intermediate_columns = (up || up_down) ? gate_up.shape[0] : gate_up.shape[0] / 2;
    const bool gated_activation = expert.activation == ExpertActivation::Silu
                                  || expert.activation == ExpertActivation::GptOssSwiGlu
                                  || expert.activation == ExpertActivation::DeepSeekSwiGlu
                                  || expert.activation == ExpertActivation::GeluTanh;
    if (up_down ? expert.activation != ExpertActivation::Relu2 : !gated_activation)
        return false;
    if (gate_up.shape[0] == 0 || gate_up.shape[1] == 0
        || down.shape[0] == 0 || down.shape[1] != intermediate_columns
        || (up ? up->shape != gate_up.shape : !up_down && gate_up.shape[0] % 2 != 0))
        return false;

    if (!up && gate_up.dtype == DType::MxFp4 && down.dtype == DType::MxFp4)
    {
        if (gate_up.input_column_indices.empty() && down.input_column_indices.empty())
            return true;
        return !up_down && has_flag(optimization_flags, OptimizationVulkanQnK);
    }
    if (!up && gate_up.dtype == DType::BFloat16 && down.dtype == DType::BFloat16)
    {
        return gate_up.shape[1] % 4 == 0
               && intermediate_columns % 4 == 0
               && has_bf16_payload(gate_up)
               && has_bf16_payload(down);
    }
    if (gate_up.dtype == DType::Float8E4M3)
    {
        if (down.dtype != DType::Float8E4M3 || (expert.activation != ExpertActivation::Silu && expert.activation != ExpertActivation::DeepSeekSwiGlu)
            || intermediate_columns % 128 != 0 || gate_up.shape[1] % 128 != 0)
            return false;
        if (up) return up->dtype == DType::Float8E4M3;

        // A packed draft expert must split into two complete FP8 projections.
        const uint64_t elements = static_cast<uint64_t>(gate_up.shape[0]) * gate_up.shape[1];
        return gate_up.float8_scale_row_size == 128 && gate_up.float8_values().size() == elements
               && gate_up.quantization_scales.size() == elements / (128 * 128);
    }
    const auto supported = [optimization_flags](const TensorData& weight) {
        if (weight.dtype == DType::BFloat16 || weight.dtype == DType::Float32 || weight.dtype == DType::MxFp4)
            return true;
        if (weight.dtype == DType::Int4)
            return weight.quantization_group_size != 0;
        return has_flag(optimization_flags, OptimizationVulkanQnK)
               && is_qnk_dtype(weight.dtype)
               && qnk_shape_supported(weight.dtype, weight.shape[0], weight.shape[1]);
    };
    return supported(gate_up) && supported(down) && (!up || supported(*up));
}

bool support_vulkan_experts(const WeightStore& weights,
                            const MoeBlockPlan& moe,
                            uint64_t optimization_flags) noexcept
{
    for (const auto& expert : moe.experts)
    {
        const TensorHandle gate = ffn_gate_weight(expert);
        const TensorHandle up = ffn_up_weight(expert);
        if (gate == invalid_tensor_handle || expert.down_weight == invalid_tensor_handle
            || !support_vulkan_expert(expert, weights.at(gate), weights.at(expert.down_weight), optimization_flags,
                                      up == invalid_tensor_handle ? nullptr : &weights.at(up)))
            return false;
    }
    return !moe.experts.empty();
}

ExpertVictimExecutionMetadata victim_metadata(const CompiledModel& model,
                                              const ExpertPlan& expert,
                                              size_t token_count)
{
    ExpertVictimExecutionMetadata metadata;
    if (token_count < vulkan_expert_gpu_victim_min_rows
        && !uses_vulkan(model.opt.hybrid_mode))
        return metadata;
    if (expert.gate_up_weight == invalid_tensor_handle || expert.down_weight == invalid_tensor_handle)
        return metadata;
    const auto& gate = model.weights.at(expert.gate_up_weight);
    const auto& down = model.weights.at(expert.down_weight);
    if (gate.dtype != DType::MxFp4 || down.dtype != DType::MxFp4
        || !support_vulkan_expert(expert, gate, down, model.opt.optimization_flags))
        return metadata;
    metadata.gate_up_bias = expert.gate_up_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.gate_up_bias);
    metadata.down_bias = expert.down_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.down_bias);
    metadata.activation_limit = expert.activation_limit;
    metadata.activation = expert.activation;
    metadata.enabled = true;
    return metadata;
}

void prepare_experts(const MoeBlockPlan& moe,
                     LayerState& layer_state,
                     SessionStatistics* stats)
{
    ExpertDispatchPlan& plan = layer_state.dispatch_plan;
    if (stats)
        stats->expert_assignments += plan.assignment_count;
    layer_state.resize_experts(plan.batches.size());
    for (size_t batch_index = 0; batch_index < plan.batches.size(); ++batch_index)
    {
        ExpertBatch& batch = plan.batches[batch_index];
        if (stats)
        {
            const uint64_t bytes = moe.experts[batch.expert_id].weight_size;
            const uint64_t routed = saturating_multiply_u64(bytes, batch.routes.size());
            stats->expert_batch_weight_bytes = saturating_add_u64(stats->expert_batch_weight_bytes, bytes);
            stats->expert_route_weight_bytes = saturating_add_u64(stats->expert_route_weight_bytes, routed);
        }
        layer_state.active_experts()[batch_index].prepare(batch);
    }
}

// CPU fallback can pin a full hit under one lock. Otherwise start exact
// reads for the requested prefix and take any pairs already available.
static Result<void> request_experts(ExpertCache& cache,
                                    ExpertScratch& scratch,
                                    Span<ExpertState> slots,
                                    size_t count,
                                    bool enqueue)
{
    const auto& requests = scratch.cache_requests;
    auto& leases = scratch.cache_leases;
    leases.resize(count);
    if (enqueue)
    {
        auto ready = cache.wait_acquire_ready_pairs({requests.data(), count}, leases, true, 1, false, false);
        if (!ready) return ready.error();
        if (!ready.value()) return {};
    }
    else
    {
        auto hit = cache.try_acquire_ready_pairs(requests, leases);
        if (!hit) return hit.error();
        if (!hit.value()) return {};
    }
    take_ready(scratch, slots);
    return {};
}

static Result<void> forward_moe_wave(const CompiledModel& model,
                                     const MoeBlockPlan& moe,
                                     LayerState& layer_state,
                                     ExpertScratch& scratch,
                                     uint32_t residency_group,
                                     ExecutionBackend backend,
                                     bool host,
                                     bool prefetch,
                                     bool time_wait,
                                     SharedOverlap* overlap)
{
    const auto slots = layer_state.active_experts();
    if (slots.empty()) return {};

    const auto& opt = model.opt;
    const auto& weights = model.weights;
    const auto& device = model.expert_backend;
    const auto& cache = model.expert_cache;
    auto& input = layer_state.normalized;
    const auto& src = layer_state.normalized_device;
    const bool on_device = src && !src->empty();
    const size_t rows = on_device && (host || !input.rows()) ? src->rows() : input.rows();
    const uint32_t columns = on_device && !input.columns() ? src->columns() : input.columns();
    if (host)
    {
        if (!rows) return {};
        if (host_expert_gpu_offload_eligible(model, moe, rows, residency_group))
        {
            HostOverlapLane lane(overlap);
            if (forward_moe_host_layer_vulkan(model, moe, layer_state, scratch, residency_group))
                return {};
            scratch.aggregate.clear();
            overlap = nullptr;
        }
    }

    const auto gpu_error = [&](const char* reason) {
        return Error{ErrorCode::InternalError, gpu_expert_error(model, residency_group, "ExpertGroup", reason)};
    };

    // Only short gated BF16 batches can run device misses on the CPU.
    const bool hybrid = uses_vulkan(opt.hybrid_mode);
    const bool vulkan = !host && backend == ExecutionBackend::Vulkan;
    const bool available = vulkan && device;
    const bool probe = available && !has_flag(opt.flags, OptionDisableGpuExpertExecution)
                       && (hybrid || rows >= resolve_vulkan_expert_min_rows(query_backend_capabilities(opt.vulkan_device_index), opt.hybrid_mode));
    const auto bf16_pair = [](const TensorData& gate, const TensorData& down) {
        return gate.dtype == DType::BFloat16 && down.dtype == DType::BFloat16
               && has_bf16_payload(gate) && has_bf16_payload(down);
    };
    bool cpu_miss = false;
    if (available && opt.hybrid_mode == HybridMode::HybridExperts && model.gated_residual_chain
        && !layer_state.require_device_execution && rows && rows <= 4 && !moe.experts.empty())
    {
        const auto& first = moe.experts.front();
        const TensorHandle gate = ffn_gate_weight(first);
        if (gate != invalid_tensor_handle && first.down_weight != invalid_tensor_handle)
            cpu_miss = bf16_pair(weights.at(gate), weights.at(first.down_weight));
    }
    const bool gpu = opt.hybrid_mode == HybridMode::GpuOnly || (vulkan && hybrid && !cpu_miss);
    if (gpu && !probe)
        return gpu_error("Selected Vulkan Expert backend is unavailable");
    if (layer_state.require_device_execution && (!gpu || !on_device))
        return gpu_error("Vulkan routed Experts require GPU-priority execution and completed device input");

    const auto materialize = [&] {
        return input.rows() || !on_device || MoeCombine_vulkan::materialize(*src, input);
    };
    const bool device_input = probe && (layer_state.region || on_device);
    const bool direct = !host && rows == 1 && !src && input.dtype() == DType::Float32
                        && std::all_of(slots.begin(), slots.end(), [](const ExpertState& slot) {
                               return slot.batch.routes.size() == 1 && slot.batch.routes.front().token_index == 0;
                           });
    if (!device_input && !materialize())
    {
        if (host)
            return Error{ErrorCode::InternalError, "failed to materialize normalized activations for CPU fallback at host layer "
                                                       + std::to_string(residency_group)};
        return gpu_error("failed to materialize normalized activations for CPU Expert input");
    }
    if (!host && !device_input && !direct)
    {
#if defined(_OPENMP)
        const int threads = std::min(static_cast<int>(slots.size()), static_cast<int>(cpu_linear_num_threads()));
        uint64_t elements = 0;
        if (threads > 1)
            for (const auto& slot : slots)
                elements += static_cast<uint64_t>(slot.batch.routes.size()) * columns;
#pragma omp parallel for schedule(static) num_threads(threads) if (elements >= 256 * 1024)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(slots.size()); ++i)
        {
            auto& slot = slots[static_cast<size_t>(i)];
            gather_tokens(input, slot.batch.routes, slot.input);
        }
    }

    auto& status = scratch.backend_status;
    auto& batch = scratch.backend_requests;
    const auto append = [&](size_t index) {
        auto& slot = slots[index];
        const auto& expert = moe.experts[slot.batch.expert_id];
        const auto* data = direct ? &input : slot.input.rows() ? &slot.input
                                                               : nullptr;
        batch.emplace_back(expert.cache_key, data, &slot.output, expert.weight_size);
        auto& request = batch.back();
        request.input_rows = slot.batch.routes.size();
        request.input_columns = columns;
        request.device_routes = slot.batch.routes;
        request.region = layer_state.region;
        request.region_index = index;
        if (!request.region)
        {
            request.device_input = src;
            if (on_device && !data)
                request.device_output = &slot.device_output;
        }
    };

    // Keep live submissions local. Their destructors drain borrowed requests
    // before forward_moe releases any leases on an early return.
    uint8_t aggregated = 0;
    size_t resident = 0;
    std::unique_ptr<ExpertSubmission> submission;
    if (probe)
    {
        batch.reserve(slots.size());
        status.assign(slots.size(), ExpertStatus::NotResident);
        for (size_t i = 0; i < slots.size(); ++i)
        {
            auto& slot = slots[i];
            if (direct || device_input) slot.input.clear();
            const auto& expert = moe.experts[slot.batch.expert_id];
            const TensorHandle gate_handle = ffn_gate_weight(expert);
            if (expert.cache_key.empty() || gate_handle == invalid_tensor_handle || expert.down_weight == invalid_tensor_handle)
            {
                if (gpu) return gpu_error("Vulkan Expert weights or cache key are missing");
                continue;
            }

            const auto& gate = weights.at(gate_handle);
            const auto& down = weights.at(expert.down_weight);
            const TensorHandle up_handle = ffn_up_weight(expert);
            const auto* up = up_handle == invalid_tensor_handle ? nullptr : &weights.at(up_handle);
            if (!support_vulkan_expert(expert, gate, down, opt.optimization_flags, up))
            {
                if (gpu) return gpu_error("Vulkan Expert weights, shape or placement is unsupported");
                continue;
            }

            // Packed FP8 and mixed BF16/MXFP4 need gathered host rows.
            const DType a = gate.dtype;
            const DType b = down.dtype;
            const bool mixed = (a == DType::BFloat16 && b == DType::MxFp4) || (a == DType::MxFp4 && b == DType::BFloat16);
            if (device_input && (mixed || (!up && a == DType::Float8E4M3)))
            {
                if (layer_state.require_device_execution)
                    return gpu_error("Vulkan routed Expert does not support device input for its native weight format or shape");
                if (!materialize())
                    return gpu_error("failed to materialize normalized activations for CPU Expert input");
                gather_tokens(input, slot.batch.routes, slot.input);
            }

            // GPU-required misses upload on demand. Only CPU fallback benefits
            // from asynchronous admission before the resident probe.
            if (!gpu && !gate.mxfp4_file_storage && !down.mxfp4_file_storage && (!up || !up->mxfp4_file_storage)
                && (up || !cache || (a == DType::BFloat16 && b == DType::BFloat16)
                    || a == DType::Int4 || b == DType::Int4 || is_qnk_dtype(a) || is_qnk_dtype(b)))
                device->admit(expert_demand(model, expert, residency_group));
            append(i);
        }
        if (!device_input && rows > 1 && batch.size() == slots.size()
            && has_flag(opt.optimization_flags, OptimizationVulkanRouteAggregation))
        {
            scratch.aggregate.reset(rows, model.descriptor.hidden_size, false);
            for (auto& request : batch)
            {
                auto& reduction = request.route_aggregation;
                reduction.output = &scratch.aggregate;
                reduction.routes = request.device_routes;
                reduction.token_count = static_cast<uint32_t>(rows);
                reduction.completed = &aggregated;
                reduction.require_all_requests = true;
            }
        }
        if (!batch.empty())
        {
            submission = device->submit_batch(batch, std::move(scratch.idle_submission));
            const auto planned = submission ? submission->reservations() : Span<const ExpertStatus>();
            if (planned.size() != batch.size())
            {
                if (submission) submission->abort();
                submission.reset();
                for (const auto& request : batch)
                    status[request.region_index] = ExpertStatus::Failed;
            }
            else
            {
                for (size_t i = 0; i < batch.size(); ++i)
                {
                    status[batch[i].region_index] = planned[i];
                    resident += planned[i] == ExpertStatus::Executed;
                }
            }
        }
    }

    static const char resident_error[] = "Vulkan resident Expert execution or publication failed";
    static const char demand_error[] = "Vulkan demand Expert execution or publication failed";

    // A probe may miss. An uploaded batch must execute in full.
    const auto finish = [&](bool demand) {
        const size_t count = batch.size();
        if (!count) return true;

        const auto complete = [count](Span<const ExpertStatus> states) {
            return states.size() == count
                   && std::all_of(states.begin(), states.end(), [](ExpertStatus s) { return s == ExpertStatus::Executed; });
        };
        auto& results = scratch.backend_results;
        bool ok = false;
        bool publish = false;
        if (submission)
        {
            ok = !demand || complete(submission->reservations());
            submission->wait(results);
            if (demand)
                publish = ok && complete(results);
            else if (results.size() != count)
                ok = false;
            else
            {
                for (size_t i = 0; i < count; ++i)
                {
                    auto& state = status[batch[i].region_index];
                    if (results[i] == ExpertStatus::Executed)
                    {
                        publish = state == ExpertStatus::Executed;
                        if (publish) continue;
                        ok = false;
                        break;
                    }
                    // CPU misses have already run while the probe was in flight.
                    if (state == ExpertStatus::NotResident && (!gpu || results[i] == ExpertStatus::NotResident)) continue;
                    state = ExpertStatus::Failed;
                    ok = false;
                }
            }
            if (publish && !submission->commit())
                ok = publish = false;
            if (!publish) submission->abort();
            if (!submission->recycle()) submission.reset();
        }

        if (demand)
        {
            if (!publish) return false;
            for (const auto& request : batch)
            {
                status[request.region_index] = ExpertStatus::Executed;
                slots[request.region_index].lease = {};
            }
        }
        else
        {
            if (!publish && resident)
                std::replace(status.begin(), status.end(), ExpertStatus::Executed, ExpertStatus::Failed);
            if (!publish || !aggregated) scratch.aggregate.clear();
        }
        batch.clear();
        return ok;
    };

    static const size_t step = 8;
    static const size_t max_upload = 32;
    const auto run = [&](Span<const size_t> indices, bool resident_batch) -> Result<void> {
        if (!gpu)
        {
            if (available)
            {
                for (size_t index : indices)
                {
                    const auto& slot = slots[index];
                    const auto& lease = slot.lease;
                    if (!lease.gate_up || !lease.down || (probe && status[index] == ExpertStatus::Failed))
                        continue;
                    const auto& expert = moe.experts[slot.batch.expert_id];
                    const bool bf16 = lease.gate_up->dtype == DType::BFloat16 && lease.down->dtype == DType::BFloat16;
                    if (!hybrid && rows < (bf16 ? vulkan_expert_gpu_admission_min_rows : vulkan_expert_gpu_victim_min_rows))
                        continue;
                    if (support_vulkan_expert(expert, *lease.gate_up, *lease.down, opt.optimization_flags))
                        device->admit(expert_demand(model, expert, residency_group, lease));
                }
            }
            forward_experts(model, moe, input, slots, indices, scratch, prefetch);
            for (size_t index : indices)
            {
                slots[index].device_output.reset();
                slots[index].lease = {};
            }
            return {};
        }

        size_t limit = std::min(max_upload, std::max(step, static_cast<size_t>(moe.top_k) * 2));
        auto& demands = scratch.wave_demands;
        demands.reserve(std::min(indices.size(), max_upload));
        while (!indices.empty())
        {
            const auto window = indices.first(limit);
            for (size_t index : window)
            {
                const auto& slot = slots[index];
                demands.push_back(expert_demand(model, moe.experts[slot.batch.expert_id], residency_group, slot.lease));
            }
            auto upload = device->begin_demand_batch(demands, std::move(scratch.idle_upload));
            demands.clear();
            if (upload && overlap && overlap->layer)
                run_shared_overlap(overlap);

            // The first upload overlaps the resident probe. Later windows
            // overlap the previous demand batch.
            const bool retry = !batch.empty();
            if (resident_batch && !finish(false)) return gpu_error(resident_error);

            // Pins protect the uploaded prefix until submit_batch takes over.
            std::shared_ptr<const void> pins[max_upload];
            size_t prepared = upload ? upload->wait({pins, window.size()}) : 0;
            if (prepared > window.size() || std::find(pins, pins + prepared, nullptr) != pins + prepared)
            {
                upload->abort();
                prepared = 0;
            }
            if (upload && !upload->recycle()) upload.reset();
            scratch.idle_upload = std::move(upload);

            // Retry a full cache only after draining the competing batch.
            if (!resident_batch && !finish(true)) return gpu_error(demand_error);
            resident_batch = false;
            if (!prepared)
            {
                if (retry) continue;
                return gpu_error("Vulkan Expert demand upload could not reserve device cache capacity or prepare native weights");
            }
            for (size_t index : indices.first(prepared))
                append(index);
            submission = device->submit_batch(batch, std::move(submission));
            indices = indices.subspan(prepared);
            limit = prepared < window.size() ? prepared : std::min(max_upload, limit + step);
        }
        return {};
    };

    const auto run_pending = [&](ExpertStatus wanted) -> Result<void> {
        auto& ready = scratch.ready_indices;
        auto& pending = scratch.pending_indices;
        auto& requests = scratch.cache_requests;
        auto& leases = scratch.cache_leases;
        const size_t count = wanted == ExpertStatus::Failed ? slots.size() : slots.size() - resident;
        const size_t early = gpu && resident ? step : 0;
        scratch.prepare_queues(count, cache && !cpu_miss);

        for (size_t i = 0; i < slots.size(); ++i)
        {
            if (probe && status[i] != wanted) continue;
            auto& slot = slots[i];
            // Host placement gathers after reads start, even for unchanged shapes.
            if (host) slot.input.clear();
            const auto& expert = moe.experts[slot.batch.expert_id];
            const TensorHandle primary = ffn_cache_primary_weight(expert);
            if (primary == invalid_tensor_handle || expert.down_weight == invalid_tensor_handle
                || (!host && (expert.cache_key.empty() || (!cache && pending.size() >= early))))
            {
                ready.push_back(i);
                continue;
            }
            const auto& gate = weights.at(primary);
            const auto& down = weights.at(expert.down_weight);
            if ((!expert.cache_size.resident && !ExpertCache::is_file_backed_pair(gate, down))
                || (cpu_miss && wanted == ExpertStatus::NotResident && bf16_pair(gate, down))
                || (host && !cache && is_mapped_bf16(gate) && is_mapped_bf16(down)))
            {
                ready.push_back(i);
                continue;
            }
            if (host && (!cache || expert.cache_key.empty()))
                return Error{ErrorCode::InternalError, "host-placed Expert layer " + std::to_string(residency_group)
                                                           + " requires the host Expert cache for its file-backed payloads"};
            pending.push_back(i);
            if (cache)
                requests.emplace_back(&gate, &down, residency_group, expert.cache_key,
                                      host ? ExpertVictimExecutionMetadata{} : victim_metadata(model, expert, rows), expert.cache_size);
        }

        if (!gpu && device_input && (!ready.empty() || !pending.empty()) && !materialize())
            return gpu_error("failed to materialize normalized activations for CPU Expert fallback");

        // Start exact reads before the CPU shared FFN or the host overlap lane.
        // GPU staging polls only the first window during the resident batch.
        const bool cpu_shared = overlap && overlap->layer && opt.hybrid_mode == HybridMode::CpuOnly;
        const size_t local = ready.size();
        const size_t poll = gpu ? std::min(early, requests.size()) : requests.size();
        if (poll)
        {
            auto ret = request_experts(*cache, scratch, slots, poll, gpu || host || cpu_shared);
            if (!ret) return ret;
        }
        if (cpu_shared)
        {
            run_shared_overlap(overlap);
            if (!overlap->result) return overlap->result.error();
        }
        HostOverlapLane lane(host ? overlap : nullptr);

        // Start with staged rows on GPU and model-owned rows on CPU.
        const Span<const size_t> all = ready;
        auto first = all.first(local);
        auto second = cache ? all.subspan(local) : Span<const size_t>(pending);
        if (gpu) std::swap(first, second);
        if (!first.empty())
        {
            auto ret = run(first, gpu);
            if (!ret) return ret;
        }
        else if (gpu && !finish(false)) return gpu_error(resident_error);
        if (!second.empty())
        {
            auto ret = run(second, false);
            if (!ret) return ret;
        }

        unsigned stalled = 0;
        uint64_t start = 0;
        while (!requests.empty())
        {
            ready.clear();
            if (time_wait && !stalled) start = monotonic_time_us();
            leases.resize(requests.size());
            auto acquired = cache->wait_acquire_ready_pairs(requests, leases, true, 1, true, !host && !device);
            if (!acquired) return acquired.error();
            if (!acquired.value())
            {
                if (gpu && !finish(true)) return gpu_error(demand_error);
                if (stalled == 2)
                {
                    if (host)
                        return Error{ErrorCode::InternalError, "host Expert payload admission made no progress at layer "
                                                                   + std::to_string(residency_group)};
                    if (gpu)
                        return gpu_error("Vulkan Expert host staging made no progress after draining uploads");
                }
                if (host)
                    cache->wait_for_background_work();
                else
                {
                    if (stalled) sleep_ms(1);
                    if (device) device->wait_for_background_work();
                }
                ++stalled;
                continue;
            }
            take_ready(scratch, slots);
            slots[ready.front()].cache_wait_us += microseconds_since(start);
            stalled = 0;
            auto ret = run(ready, false);
            if (!ret) return ret;
        }
        return {};
    };

    const bool misses = resident != slots.size();
    if (misses)
    {
        auto ret = run_pending(ExpertStatus::NotResident);
        if (!ret) return ret;
    }
    if (!finish(gpu && misses))
    {
        if (gpu) return gpu_error(misses ? demand_error : resident_error);
        auto ret = run_pending(ExpertStatus::Failed);
        if (!ret) return ret;
    }
    if (submission) scratch.idle_submission = std::move(submission);

    if (layer_state.region)
    {
        if (!layer_state.region->finish(scratch.aggregate, layer_state.combined_device))
            return gpu_error("Vulkan resident FFN region did not publish its complete aggregate");
        return {};
    }
    if (!gpu || scratch.aggregate.rows()) return {};

    const uint32_t hidden = model.descriptor.hidden_size;
    for (const auto& slot : slots)
    {
        const size_t count = slot.batch.routes.size();
        const auto& output = slot.device_output;
        if (!output.empty() && output.rows() == count && output.columns() == hidden) continue;
        if (layer_state.require_device_execution)
            return gpu_error("Vulkan Expert completed without publishing its device output");
        if (slot.output.rows() != count || slot.output.columns() != hidden)
            return gpu_error("Vulkan Expert backend did not publish a complete route output");
    }
    return {};
}

Result<void> forward_moe(const CompiledModel& model,
                         const MoeBlockPlan& moe,
                         LayerState& layer_state,
                         SessionStatistics* stats,
                         ExpertScratch& scratch,
                         uint32_t residency_group,
                         ExecutionBackend backend,
                         bool prefetch,
                         const CompiledLayerPlan* shared)
{
    const bool host = is_host_expert_layer(model, moe, residency_group);
    if (host && (layer_state.require_device_execution || layer_state.region))
    {
        return Error{ErrorCode::InternalError,
                     "host-placed Expert layer " + std::to_string(residency_group)
                         + " was configured with device execution (resident Expert bank/graph chains are incompatible with expert_host_layers)"};
    }

    scratch.aggregate.clear();
    scratch.backend_status.clear();

    SharedOverlap task{model, shared, layer_state, {}};
    const bool overlap = shared
                         && (model.opt.hybrid_mode == HybridMode::CpuOnly
                             || (shared->shared_backend == ExecutionBackend::Vulkan
                                 && (host || backend == ExecutionBackend::Vulkan)
                                 && has_flag(model.opt.optimization_flags, OptimizationVulkanSharedExpertOverlap)));

    const bool track_ranks = !host && has_flag(model.opt.flags, OptionRouterPrediction)
                             && has_flag(model.opt.flags, OptionRankAdaptivePrefetch);
    const bool profile_time = stats && has_flag(model.opt.flags, OptionProfileExpertTime);
    const uint64_t start = profile_time ? monotonic_time_us() : 0;
    // Submission handles drain before we release their borrowed inputs.
    const auto finish = [&](bool completed) {
        if (!completed)
        {
            scratch.backend_requests.clear();
            scratch.wave_demands.clear();
            for (ExpertState& active : layer_state.active_experts())
            {
                active.lease = {};
                active.device_output.reset();
            }
        }
        else if (layer_state.region)
            scratch.region = std::move(layer_state.region);
        scratch.cache_leases.clear();
        if (profile_time)
        {
            auto& elapsed = host ? stats->expert_host_layer_microseconds : stats->expert_device_layer_microseconds;
            elapsed += microseconds_since(start);
        }
    };

    Result<void> status;
    try
    {
        status = forward_moe_wave(model, moe, layer_state, scratch, residency_group, backend,
                                  host, prefetch, track_ranks, overlap ? &task : nullptr);
    }
    catch (const std::exception& error)
    {
        finish(false);
        if (host) throw;
        if (backend == ExecutionBackend::Vulkan && uses_vulkan(model.opt.hybrid_mode))
            return Error{ErrorCode::InternalError, gpu_expert_error(model, residency_group, "ExpertGroup", error.what())};
        return Error{ErrorCode::InternalError, error.what()};
    }
    catch (...)
    {
        finish(false);
        if (host) throw;
        return Error{ErrorCode::InternalError, gpu_expert_error(model, residency_group, "ExpertGroup", "Expert backend raised an unknown execution error")};
    }
    finish(static_cast<bool>(status));
    if (status && stats)
    {
        const auto slots = layer_state.active_experts();
        const auto& results = scratch.backend_status;
        const bool aggregate = scratch.aggregate.rows() || layer_state.combined_device;
        stats->expert_batches += slots.size();
        for (size_t i = 0; i < slots.size(); ++i)
        {
            const auto& slot = slots[i];
            const bool device = aggregate || (!results.empty() && results[i] == ExpertStatus::Executed);
            auto& routes = device ? stats->expert_gpu_routes : stats->expert_cpu_routes;
            routes += slot.batch.routes.size();
            if (!device && !host)
            {
                ++stats->expert_cpu_batches;
                stats->expert_cpu_fallbacks += backend == ExecutionBackend::Vulkan;
            }
            if (!track_ranks) continue;
            for (const auto& route : slot.batch.routes)
            {
                if (route.rank >= maximum_expert_route_ranks) continue;
                ++stats->routing.expert_route_rank_demands[route.rank];
                stats->routing.expert_route_rank_demand_queue_time_microseconds[route.rank] += slot.cache_wait_us;
            }
        }
    }
    if (!task.result) return task.result.error();
    if (!status || !task.layer) return status;
    return forward_shared_expert(model, *task.layer, layer_state);
}

} // namespace moe
} // namespace ncnn
