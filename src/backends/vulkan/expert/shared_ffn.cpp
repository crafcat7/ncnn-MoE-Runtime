#include "backends/vulkan/expert/shared_ffn.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/linear/dense_projection.h"
#include "backends/vulkan/linear/internal.h"
#include "backends/vulkan/linear/linear.h"
#include "graph/compiledmodel.h"

#include <command.h>
#include <mat.h>
#include <pipeline.h>

namespace ncnn {
namespace moe {

// Must stay in sync with prepare_ffn_operators()/ffn_kernel_ready(): the fused
// gated-down BF16 shader and the native Qn_K Expert macro chain implement the
// Silu/DeepSeek/GELU-tanh/GPT-OSS SwiGLU epilogues, while the ungated UpDown
// layout is only implemented for Relu2.
static bool ffn_layout_activation_supported(ExpertLayout layout, ExpertActivation activation) noexcept
{
    if (layout == ExpertLayout::UpDown)
        return activation == ExpertActivation::Relu2;
    return activation == ExpertActivation::Silu || activation == ExpertActivation::DeepSeekSwiGlu
           || activation == ExpertActivation::GeluTanh || activation == ExpertActivation::GptOssSwiGlu;
}

bool support_vulkan_ffn(const CompiledOperatorTable& operators, const ExpertPlan& ffn) noexcept
{
    const CompiledOperator& fused = operators.at(ffn.vulkan_operator);
    // The native Qn_K Expert chain decodes every Qn_K block format (including
    // Q4_0/Q5_0/Q8_0/IQ4_NL/Q5_1, IQ4_XS and NVFP4) and owns the complete
    // gate/up -> activation -> down -> router-gate chain, so a prepared chain is
    // a complete FFN for gated and ungated (UpDown Relu2) layouts alike.
    if (fused.qnk_expert && ffn_layout_activation_supported(ffn.layout, ffn.activation))
        return true;
    if (fused.bfloat16 && operators.at_weight(ffn.down_weight).bfloat16
        && ffn_layout_activation_supported(ffn.layout, ffn.activation))
        return true;
    return ffn.layout != ExpertLayout::UpDown
           && fused.float8 && operators.at_weight(ffn.up_weight).float8
           && operators.at_weight(ffn.down_weight).float8
           && (ffn.activation == ExpertActivation::Silu || ffn.activation == ExpertActivation::DeepSeekSwiGlu);
}

bool support_vulkan_shared_experts(const CompiledOperatorTable& operators,
                                   const MoeBlockPlan& moe) noexcept
{
    const ExpertPlan& shared = moe.shared_expert;
    if (moe.fused_shared_input_bfloat16_operator != invalid_compiled_operator_handle
        && operators.at(moe.fused_shared_input_bfloat16_operator).bfloat16
        && ffn_layout_activation_supported(shared.layout, shared.activation))
        return static_cast<bool>(operators.at_weight(shared.down_weight).bfloat16);

    const auto& qnk = operators.at(shared.vulkan_operator).qnk_expert;
    if (qnk && ffn_layout_activation_supported(shared.layout, shared.activation))
        return moe.shared_expert_gate_weight == invalid_tensor_handle || qnk->has_router_gate();

    if (shared.layout == ExpertLayout::UpDown || shared.activation == ExpertActivation::Relu2)
        return false;

    // Per-projection dense chain: blockwise FP8 and native dense shared Expert
    // weights may be mixed within one Expert. An optional router gate is a
    // second dense projection whose scalar output scales the chain.
    if (shared.activation == ExpertActivation::DeepSeekSwiGlu)
    {
        const auto dense_operator = [&operators](TensorHandle handle) {
            if (handle == invalid_tensor_handle)
                return false;
            const CompiledOperator& executable = operators.at_weight(handle);
            return executable.has_device_dense();
        };
        if (dense_operator(shared.gate_weight) && dense_operator(shared.up_weight)
            && dense_operator(shared.down_weight))
        {
            return moe.shared_expert_gate_weight == invalid_tensor_handle
                   || dense_operator(moe.shared_expert_gate_weight);
        }
    }
    return false;
}

class SharedFfn_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    std::shared_ptr<QnkExpert_vulkan> qnk;
    std::shared_ptr<Bfloat16Linear_vulkan> bfloat16;
    std::shared_ptr<Bfloat16Linear_vulkan> bfloat16_down;
    std::shared_ptr<Float8Linear_vulkan> float8;
    std::shared_ptr<Float8Linear_vulkan> float8_up;
    std::shared_ptr<Float8Linear_vulkan> float8_down;
    std::shared_ptr<Float8Linear_vulkan> float8_router_gate;
    std::shared_ptr<ncnn::Pipeline> router_scale_pipeline;
    // Per-projection mixed chain for shared Experts whose gate/up/down weights
    // use different dense dtypes.
    DenseProjection mixed_gate;
    DenseProjection mixed_up;
    DenseProjection mixed_down;
    DenseProjection mixed_router_gate;
    std::shared_ptr<ncnn::Pipeline> mixed_swiglu_pipeline;
    bool mixed = false;
    ExpertActivation activation = ExpertActivation::Silu;
    float activation_limit = 0.0f;
    uint32_t input_columns = 0;
    uint32_t output_columns = 0;
    uint32_t intermediate_columns = 0;
    bool router_gate = false;
};

SharedFfn_vulkan::SharedFfn_vulkan()
    : d(new Implementation)
{
}

SharedFfn_vulkan::~SharedFfn_vulkan()
{
}

std::shared_ptr<SharedFfn_vulkan> SharedFfn_vulkan::create(const CompiledModel& model, const MoeBlockPlan& moe)
{
    if (!uses_vulkan(model.opt.hybrid_mode) || !moe.has_shared_expert
        || !support_vulkan_shared_experts(model.operators, moe))
        return {};

    auto result = std::shared_ptr<SharedFfn_vulkan>(new SharedFfn_vulkan);
    auto& prepared = *result->d;
    const auto& expert = moe.shared_expert;
    prepared.activation = expert.activation;
    prepared.activation_limit = expert.activation_limit;
    prepared.router_gate = moe.shared_expert_gate_weight != invalid_tensor_handle;

    // The native Qn_K Expert chain covers gated and ungated (UpDown) chains; a
    // missing product keeps the BF16/FP8/mixed selection below in charge.
    const auto& native = model.operators.at(expert.vulkan_operator).qnk_expert;
    if (native && (!prepared.router_gate || native->has_router_gate()))
    {
        prepared.qnk = native;
        prepared.context = native->context();
        prepared.input_columns = native->input_columns();
        prepared.output_columns = native->output_columns();
    }
    else if (expert.layout == ExpertLayout::UpDown)
    {
        const auto& bf16_up = model.operators.at(moe.fused_shared_input_bfloat16_operator).bfloat16;
        const auto& bf16_down = model.operators.at_weight(expert.down_weight).bfloat16;
        if (expert.activation == ExpertActivation::Relu2
            && bf16_up && bf16_down && bf16_up->context() == bf16_down->context()
            && bf16_down->input_columns() != 0 && bf16_down->input_columns() % 4 == 0
            && static_cast<uint64_t>(bf16_up->output_columns())
                   == static_cast<uint64_t>(bf16_down->input_columns()) + (prepared.router_gate ? 1u : 0u))
        {
            prepared.bfloat16 = bf16_up;
            prepared.bfloat16_down = bf16_down;
            prepared.context = bf16_up->context();
            prepared.input_columns = bf16_up->input_columns();
            prepared.output_columns = bf16_down->output_columns();
            prepared.intermediate_columns = bf16_down->input_columns();
        }
    }
    else
    {
        const auto& fp8_gate = model.operators.at_weight(expert.gate_weight).float8;
        const auto& fp8_up = model.operators.at_weight(expert.up_weight).float8;
        const auto& fp8_down = model.operators.at_weight(expert.down_weight).float8;
        const std::shared_ptr<Float8Linear_vulkan> fp8_router = prepared.router_gate
                                                                    ? model.operators.at_weight(moe.shared_expert_gate_weight).float8
                                                                    : nullptr;
        const auto& bf16_gate = model.operators.at(moe.fused_shared_input_bfloat16_operator).bfloat16;
        const auto& bf16_down = model.operators.at_weight(expert.down_weight).bfloat16;
        const auto per_projection = [](const CompiledOperator& executable) {
            DenseProjection projection = DenseProjection::from_operator(executable);
            projection.linear.reset();
            return projection;
        };
        const DenseProjection mixed_gate = per_projection(model.operators.at_weight(expert.gate_weight));
        const DenseProjection mixed_up = per_projection(model.operators.at_weight(expert.up_weight));
        const DenseProjection mixed_down = per_projection(model.operators.at_weight(expert.down_weight));
        const DenseProjection mixed_router = prepared.router_gate
                                                 ? per_projection(model.operators.at_weight(moe.shared_expert_gate_weight))
                                                 : DenseProjection{};

        if (expert.activation == ExpertActivation::DeepSeekSwiGlu
            && fp8_gate && fp8_up && fp8_down
            && (!prepared.router_gate || fp8_router)
            && fp8_gate->context() == fp8_up->context()
            && fp8_gate->context() == fp8_down->context()
            && (!prepared.router_gate || fp8_gate->context() == fp8_router->context())
            && fp8_gate->input_columns() == fp8_up->input_columns()
            && fp8_gate->output_columns() == fp8_up->output_columns()
            && fp8_gate->output_columns() == fp8_down->input_columns()
            && fp8_gate->input_columns() % 128 == 0 && fp8_gate->output_columns() % 128 == 0
            && (!prepared.router_gate
                || (fp8_router->input_columns() == fp8_gate->input_columns()
                    && fp8_router->output_columns() == 1)))
        {
            prepared.float8 = fp8_gate;
            prepared.float8_up = fp8_up;
            prepared.float8_down = fp8_down;
            prepared.context = fp8_gate->context();
            prepared.input_columns = fp8_gate->input_columns();
            prepared.output_columns = fp8_down->output_columns();
            if (prepared.router_gate)
            {
                prepared.float8_router_gate = fp8_router;
                const ncnn::Option scale_option = make_vk_opt(*prepared.context);
                Mutex& cmd_mutex = prepared.context->command_mutex();
                cmd_mutex.lock();
                bool pipe_ok = false;
                try
                {
                    pipe_ok = create_qnk_swiglu_pipe(prepared.context, scale_option, prepared.router_scale_pipeline,
                                                     false, false, 2u, false, 2u);
                }
                catch (...)
                {
                    cmd_mutex.unlock();
                    throw;
                }
                cmd_mutex.unlock();
                if (!pipe_ok)
                {
                    return {};
                }
            }
        }
        else if (expert.activation == ExpertActivation::DeepSeekSwiGlu
                 && mixed_gate.valid() && mixed_up.valid() && mixed_down.valid()
                 && (!prepared.router_gate || mixed_router.valid())
                 && mixed_gate.context() == mixed_up.context()
                 && mixed_gate.context() == mixed_down.context()
                 && (!prepared.router_gate || mixed_gate.context() == mixed_router.context())
                 && mixed_gate.input_columns() == mixed_up.input_columns()
                 && mixed_gate.output_columns() == mixed_up.output_columns()
                 && mixed_down.input_columns() == mixed_gate.output_columns()
                 && mixed_down.output_columns() != 0
                 && (!prepared.router_gate
                     || (mixed_router.input_columns() == mixed_gate.input_columns()
                         && mixed_router.output_columns() == 1)))
        {
            prepared.mixed = true;
            prepared.mixed_gate = mixed_gate;
            prepared.mixed_up = mixed_up;
            prepared.mixed_down = mixed_down;
            prepared.mixed_router_gate = mixed_router;
            prepared.context = mixed_gate.context();
            prepared.input_columns = mixed_gate.input_columns();
            prepared.output_columns = mixed_down.output_columns();
            prepared.intermediate_columns = mixed_gate.output_columns();
            const ncnn::Option pipeline_option = make_vk_opt(*prepared.context);
            const bool activation_limited = prepared.activation_limit > 0.0f;
            Mutex& cmd_mutex = prepared.context->command_mutex();
            cmd_mutex.lock();
            bool pipes_ok = false;
            try
            {
                pipes_ok = create_qnk_swiglu_pipe(prepared.context, pipeline_option, prepared.mixed_swiglu_pipeline,
                                                  false, false, 1u, activation_limited, 2u)
                           && (!prepared.router_gate
                               || create_qnk_swiglu_pipe(prepared.context, pipeline_option, prepared.router_scale_pipeline,
                                                         false, false, 2u, false, 2u));
            }
            catch (...)
            {
                cmd_mutex.unlock();
                throw;
            }
            cmd_mutex.unlock();
            if (!pipes_ok)
            {
                return {};
            }
        }
        else if ((expert.activation == ExpertActivation::Silu || expert.activation == ExpertActivation::DeepSeekSwiGlu
                  || expert.activation == ExpertActivation::GeluTanh
                  || expert.activation == ExpertActivation::GptOssSwiGlu)
                 && bf16_gate && bf16_down && bf16_gate->context() == bf16_down->context()
                 && bf16_down->input_columns() != 0 && bf16_down->input_columns() % 4 == 0
                 && static_cast<uint64_t>(bf16_gate->output_columns())
                        == static_cast<uint64_t>(bf16_down->input_columns()) * 2 + (prepared.router_gate ? 1u : 0u))
        {
            prepared.bfloat16 = bf16_gate;
            prepared.bfloat16_down = bf16_down;
            prepared.context = bf16_gate->context();
            prepared.input_columns = bf16_gate->input_columns();
            prepared.output_columns = bf16_down->output_columns();
            prepared.intermediate_columns = bf16_down->input_columns();
        }
    }

    if (!prepared.context || prepared.input_columns == 0 || prepared.output_columns == 0)
        return {};
    return result;
}

std::shared_ptr<SharedFfn_vulkan> SharedFfn_vulkan::create(const CompiledModel& model, const ExpertPlan& ffn)
{
    if (!uses_vulkan(model.opt.hybrid_mode) || ffn.use_gpu_cache
        || !support_vulkan_ffn(model.operators, ffn))
        return {};

    auto result = std::shared_ptr<SharedFfn_vulkan>(new SharedFfn_vulkan);
    auto& prepared = *result->d;
    prepared.activation = ffn.activation;
    prepared.activation_limit = ffn.activation_limit;

    // The native Qn_K Expert chain covers gated and ungated (UpDown) chains, so
    // a quantized ungated dense FFN no longer silently falls back to the CPU.
    const auto& native = model.operators.at(ffn.vulkan_operator).qnk_expert;
    if (native && native->context())
    {
        prepared.qnk = native;
        prepared.context = native->context();
        prepared.input_columns = native->input_columns();
        prepared.output_columns = native->output_columns();
    }
    else
    {
        const auto& bf16_gate = model.operators.at(ffn.vulkan_operator).bfloat16;
        const auto& bf16_down = model.operators.at_weight(ffn.down_weight).bfloat16;
        const uint64_t down_columns = bf16_down ? bf16_down->input_columns() : 0;
        const uint64_t expected_cols = ffn.layout == ExpertLayout::UpDown ? down_columns : down_columns * 2;
        if (ffn_layout_activation_supported(ffn.layout, ffn.activation)
            && bf16_gate && bf16_down && bf16_gate->context() == bf16_down->context()
            && bf16_down->input_columns() != 0 && bf16_down->input_columns() % 4 == 0
            && static_cast<uint64_t>(bf16_gate->output_columns()) == expected_cols)
        {
            prepared.bfloat16 = bf16_gate;
            prepared.bfloat16_down = bf16_down;
            prepared.context = bf16_gate->context();
            prepared.input_columns = bf16_gate->input_columns();
            prepared.output_columns = bf16_down->output_columns();
            prepared.intermediate_columns = bf16_down->input_columns();
        }
    }

    if (!prepared.context || prepared.input_columns == 0 || prepared.output_columns == 0)
        return {};
    return result;
}

const std::shared_ptr<VulkanContext>& SharedFfn_vulkan::context() const noexcept
{
    return d->context;
}

bool SharedFfn_vulkan::use_cm2() const noexcept
{
    if (d->bfloat16)
        return d->bfloat16->use_cm2();
    if (d->qnk)
        return d->qnk->use_cm2();
    return false;
}

bool SharedFfn_vulkan::has_router_gate() const noexcept
{
    return d->qnk != nullptr && d->qnk->has_router_gate();
}

bool SharedFfn_vulkan::record(const ncnn::VkMat& normalized, ncnn::VkMat& output,
                              ncnn::VkCompute& command, std::vector<ncnn::VkMat>& workspace,
                              FfnRecordStatistics_vulkan& statistics,
                              const ncnn::VkMat* res,
                              bool* res_fused,
                              const ncnn::VkMat* router_logits, VkFfnWorkspace* packed) const
{
    if (res_fused)
        *res_fused = false;

    if (d->qnk)
    {
        workspace.reserve(workspace.size() + 7);
        ncnn::VkMat result;
        if (packed && packed->submission)
            result = packed->submission->view(VkWorkspace::Result);
        result.create(static_cast<int>(d->output_columns), normalized.h, sizeof(float), d->context->blob_allocator());
        if (result.empty())
            return false;
        workspace.push_back(result);

        static thread_local std::vector<ncnn::VkMat> bindings;
        static thread_local std::vector<ncnn::vk_constant_type> constants;
        bindings.clear();
        constants.clear();
        const bool ok = d->qnk->record(normalized, result, command, workspace, bindings, constants,
                                       res, res_fused, router_logits, packed);
        bindings.clear();
        if (!ok)
            return false;

        output = result;
        statistics.dispatches += d->qnk->record_dispatches();
        statistics.int4_dispatches += d->qnk->int4_operations();
        return true;
    }

    if (d->bfloat16)
    {
        return d->bfloat16->record_swiglu_chain(normalized, *d->bfloat16_down, d->intermediate_columns,
                                                d->activation, d->activation_limit, d->router_gate,
                                                output, command, workspace, statistics, res, res_fused);
    }

    if (d->float8)
    {
        if (d->float8_router_gate)
        {
            return d->float8->record_swiglu_chain_router_gate(normalized, *d->float8_up, *d->float8_down,
                                                              *d->float8_router_gate, d->activation,
                                                              d->activation_limit, *d->router_scale_pipeline,
                                                              output, command, workspace, statistics);
        }
        return d->float8->record_swiglu_chain(normalized, *d->float8_up, *d->float8_down,
                                              d->activation, d->activation_limit, output, command,
                                              workspace, statistics);
    }
    if (d->mixed)
    {
        workspace.reserve(workspace.size() + 6);
        ncnn::VkMat gate_gpu;
        ncnn::VkMat up_gpu;
        if (!d->mixed_gate.record(normalized, gate_gpu, command, workspace)
            || !d->mixed_up.record(normalized, up_gpu, command, workspace))
        {
            return false;
        }
        workspace.push_back(gate_gpu);
        workspace.push_back(up_gpu);

        ncnn::VkMat activated;
        activated.create(static_cast<int>(d->intermediate_columns), normalized.h, sizeof(float),
                         d->context->blob_allocator());
        if (activated.empty())
            return false;
        workspace.push_back(activated);
        static thread_local std::vector<ncnn::VkMat> bindings(3);
        static thread_local std::vector<ncnn::vk_constant_type> constants(3);
        bindings = {gate_gpu, activated, up_gpu};
        constants.resize(3);
        constants[0].u32 = d->intermediate_columns;
        constants[1].u32 = static_cast<uint32_t>(normalized.h);
        constants[2].f = d->activation_limit;
        ncnn::VkMat dispatcher;
        dispatcher.w = static_cast<int>(d->intermediate_columns);
        dispatcher.h = normalized.h;
        dispatcher.c = 1;
        command.record_pipeline(d->mixed_swiglu_pipeline.get(), bindings, constants, dispatcher);
        bindings.clear();

        ncnn::VkMat unscaled;
        if (!d->mixed_down.record(activated, unscaled, command, workspace))
            return false;
        workspace.push_back(unscaled);

        ncnn::VkMat result = unscaled;
        if (d->mixed_router_gate.valid())
        {
            ncnn::VkMat router_logits;
            if (!d->mixed_router_gate.record(normalized, router_logits, command, workspace))
                return false;
            workspace.push_back(router_logits);
            result.create(static_cast<int>(d->output_columns), normalized.h, sizeof(float),
                          d->context->blob_allocator());
            if (result.empty())
                return false;
            workspace.push_back(result);
            bindings = {unscaled, result, router_logits};
            constants.resize(3);
            constants[0].u32 = d->output_columns;
            constants[1].u32 = static_cast<uint32_t>(normalized.h);
            constants[2].f = 0.0f;
            ncnn::VkMat scale_dispatcher;
            scale_dispatcher.w = static_cast<int>(d->output_columns);
            scale_dispatcher.h = normalized.h;
            scale_dispatcher.c = 1;
            command.record_pipeline(d->router_scale_pipeline.get(), bindings, constants,
                                    scale_dispatcher);
            bindings.clear();
        }
        output = result;
        statistics.dispatches += 6;
        ++statistics.shared_expert_swiglu_fusions;
        return true;
    }

    return false;
}

} // namespace moe
} // namespace ncnn
