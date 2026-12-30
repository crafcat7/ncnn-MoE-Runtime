#include "backends/vulkan/layer/router_vulkan.h"

#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/linear/linear.h"
#include "kernels/vulkan/router_select.comp.hex.h"
#include "kernels/vulkan/router_select_raw.comp.hex.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class Router_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    std::shared_ptr<Linear> projection;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    std::shared_ptr<ncnn::Pipeline> pipeline_gate;
    std::shared_ptr<ncnn::Pipeline> raw_pipeline;
    ncnn::Option opt;
    std::vector<float> selection_values;
    ncnn::VkMat selection_bias;
    ncnn::VkMat dummy;
    ncnn::VkMat shared_gate_weight;
    uint32_t expert_count = 0;
    uint32_t input_columns = 0;
};

static uint32_t router_raw_subgroup_size(const ncnn::GpuInfo& info, const ncnn::Option& option)
{
    const uint32_t subgroup = info.subgroup_size();
    const uint32_t required_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT
                                  | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if (!option.use_subgroup_ops || (info.support_subgroup_ops() & required_ops) != required_ops
        || !info.queryMaintenance4Features().maintenance4
        || !info.support_subgroup_size_control() || !info.support_compute_full_subgroups()
        || (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0
        || subgroup < 32 || subgroup > 128 || (subgroup & (subgroup - 1)) != 0
        || subgroup < info.min_subgroup_size() || subgroup > info.max_subgroup_size()
        || subgroup > info.max_workgroup_invocations() || subgroup > info.max_workgroup_size_x())
        return 0;
    return subgroup;
}

Router_vulkan::Router_vulkan()
    : d(new Implementation)
{
}

Router_vulkan::~Router_vulkan()
{
}

std::shared_ptr<Router_vulkan> Router_vulkan::create(const TensorData& weight,
                                                     const TensorData* bias,
                                                     const TensorData* selection_bias,
                                                     uint32_t device_index,
                                                     const VulkanRuntimePtr& runtime,
                                                     uint64_t optimization_flags,
                                                     const TensorData* shared_gate_weight)
{
    const auto projection = Linear::create(weight, bias, device_index, runtime, optimization_flags, /*router=*/true);
    if (!projection)
        return {};

    std::shared_ptr<Router_vulkan> result(new Router_vulkan);
    Implementation& impl = *result->d;
    impl.projection = projection;
    impl.context = projection->context();
    impl.opt = projection->option();
    impl.expert_count = weight.shape[0];
    impl.input_columns = weight.shape[1];
    ncnn::Mat bias_host;
    if (selection_bias)
    {
        if (!prepare_float_upload(*selection_bias, bias_host) || bias_host.w != static_cast<int>(impl.expert_count))
            return {};
        const float* values = static_cast<const float*>(bias_host.data);
        impl.selection_values.assign(values, values + impl.expert_count);
        for (float value : impl.selection_values)
        {
            if (!std::isfinite(value))
                return {};
        }
    }

    ncnn::Mat shared_gate_host;
    const bool shared_gate_requested = shared_gate_weight != nullptr
                                       && prepare_float_upload(*shared_gate_weight, shared_gate_host)
                                       && shared_gate_host.w == static_cast<int>(impl.input_columns);

    if (!create_pipeline(impl.context, router_select_shader,
                         static_cast<int>(sizeof(router_select_shader) - 1),
                         impl.opt, 0, 0, 128, impl.pipeline))
        return {};

    if (shared_gate_requested)
    {
        const auto& info = impl.context->device()->info;
        const uint32_t gate_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        if (info.subgroup_size() == 32 && (info.support_subgroup_ops() & gate_ops) == gate_ops)
        {
            ncnn::Option gate_opt = impl.opt;
            gate_opt.use_subgroup_ops = true;
            (void)create_pipeline_prefixed(impl.context, router_select_shader,
                                           static_cast<int>(sizeof(router_select_shader) - 1),
                                           "#define NCNN_ROUTER_SHARED_GATE\n", gate_opt, 1, 128,
                                           impl.pipeline_gate);
        }
    }

    const uint32_t subgroup = router_raw_subgroup_size(impl.context->device()->info, impl.opt);
    if (subgroup != 0)
    {
        const uint32_t experts_per_lane = (impl.expert_count + subgroup - 1) / subgroup;
        const uint64_t variant = (static_cast<uint64_t>(experts_per_lane) << 32) | subgroup;
        ncnn::Option compile_opt = impl.opt;
        compile_opt.use_subgroup_ops = true;

        // maintenance4 triggers SPIR-V 1.6 so local_size_x == subgroup makes all lanes active.
        ncnn::vk_specialization_type specs[1] = {};
        specs[0].u32 = experts_per_lane;
        if (!create_pipeline(impl.context, router_select_raw_shader,
                             static_cast<int>(sizeof(router_select_raw_shader) - 1),
                             compile_opt, 0, variant, static_cast<int>(subgroup),
                             impl.raw_pipeline, specs, static_cast<int>(subgroup)))
            return {};
    }

    Mutex& cmd_mutex = impl.context->command_mutex();
    cmd_mutex.lock();
    bool ok = false;
    try
    {
        ncnn::VkTransfer transfer(impl.context->device());
        ncnn::Mat dummy(1, sizeof(float));
        dummy[0] = 0.0f;
        transfer.record_upload(dummy, impl.dummy, impl.opt);
        if (shared_gate_requested)
            transfer.record_upload(shared_gate_host, impl.shared_gate_weight, impl.opt);

        if (selection_bias)
            transfer.record_upload(bias_host, impl.selection_bias, impl.opt);
        ok = transfer.submit_and_wait() == 0 && !impl.dummy.empty()
             && (!selection_bias || !impl.selection_bias.empty());
    }
    catch (...)
    {
        cmd_mutex.unlock();
        throw;
    }
    cmd_mutex.unlock();
    if (!ok)
        return {};
    return result;
}

Result<void> Router_vulkan::decode_selected(const ncnn::VkMat& staging,
                                            const ExpertDispatchOptions& options,
                                            ExpertDispatchPlan& result)
{
    if (options.top_k > options.expert_count || staging.empty() || !staging.allocator
        || staging.dims != 2 || staging.elempack != 1 || staging.elemsize != sizeof(float)
        || staging.w != static_cast<int>(selected_columns(options.top_k)) || !staging.mapped_ptr())
        return Error{ErrorCode::InvalidArgument, "invalid GPU router shape"};

    if (staging.allocator->invalidate(staging.data) != 0)
        return Error{ErrorCode::InternalError, "cannot invalidate GPU router output"};
    staging.data->access_flags = VK_ACCESS_HOST_READ_BIT;
    staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    const float* values = static_cast<const float*>(staging.mapped_ptr());
    if (staging.h == 1 && options.top_k <= ExpertDispatchPlan::single_top_k)
    {
        if (values[2 * options.top_k] != 0.f)
            return Error{ErrorCode::InvalidModel, "GPU router rejected a token"};
        RouteCandidate row[ExpertDispatchPlan::single_top_k];
        for (uint32_t rank = 0; rank < options.top_k; ++rank)
        {
            const float id = values[rank];
            const float weight = values[options.top_k + rank];
            if (!(id >= 0 && id < options.expert_count) || id != static_cast<uint32_t>(id) || !std::isfinite(weight))
                return Error{ErrorCode::InvalidModel, "invalid GPU expert id or weight"};
            row[rank] = {static_cast<uint32_t>(id), weight, rank};
        }
        result.publish({row, options.top_k});
        return {};
    }

    if (result.route_scratch.size() < options.expert_count)
        result.route_scratch.resize(options.expert_count);
    for (uint32_t expert = 0; expert < options.expert_count; ++expert)
        result.route_scratch[expert].clear();

    for (int row = 0; row < staging.h; ++row, values += staging.w)
    {
        if (values[2 * options.top_k] != 0.f)
            return Error{ErrorCode::InvalidModel, "GPU router rejected a token"};
        for (uint32_t rank = 0; rank < options.top_k; ++rank)
        {
            const float id = values[rank];
            const float weight = values[options.top_k + rank];
            if (!(id >= 0 && id < options.expert_count) || id != static_cast<uint32_t>(id) || !std::isfinite(weight))
                return Error{ErrorCode::InvalidModel, "invalid GPU expert id or weight"};
            result.route_scratch[static_cast<uint32_t>(id)].push_back({static_cast<uint32_t>(row), rank, weight});
        }
    }

    result.publish(options.expert_count, static_cast<size_t>(staging.h) * options.top_k);
    return {};
}

const std::shared_ptr<VulkanContext>& Router_vulkan::context() const noexcept
{
    return d->context;
}

bool Router_vulkan::record(const ncnn::VkMat& input,
                           const ExpertDispatchOptions& options,
                           RouterWorkspace_vulkan& workspace,
                           ncnn::VkCompute& cmd, VkWorkspace* scratch, const ncnn::VkMat* mapped) const
{
    const Implementation& impl = *d;
    const uint32_t width = selected_columns(options.top_k);
    if (options.expert_count != impl.expert_count || !width || options.top_k > impl.expert_count)
        return false;
    if (options.score_function == RouterScoreFunction::SparseMixer
        && (options.top_k != 2 || !std::isfinite(options.jitter) || options.jitter < 0.f))
        return false;
    workspace.context = impl.context;
    workspace.shared_gate_logits.release();

    if (!options.selection_bias.empty())
    {
        if (options.selection_bias.size() != impl.expert_count)
            return false;
        const bool same_as_weights = impl.selection_values.size() == options.selection_bias.size()
                                     && std::equal(impl.selection_values.begin(),
                                                   impl.selection_values.end(),
                                                   options.selection_bias.begin());
        if (same_as_weights)
        {
            workspace.selection_bias = impl.selection_bias;
        }
        else
        {
            workspace.selection_bias = {};
            if (!fill_staging_values(options.selection_bias.data(), options.selection_bias.size(),
                                     sizeof(float), workspace.selection_bias_staging,
                                     impl.opt.staging_vkallocator)
                || !record_mapped_upload(workspace.selection_bias_staging,
                                         workspace.selection_bias, cmd, impl.opt))
                return false;
        }
    }

    if (!options.explicit_expert_ids.empty())
    {
        if (options.explicit_expert_ids.size() != static_cast<size_t>(input.h) * options.top_k)
            return false;
        workspace.explicit_ids = {};
        if (!fill_staging_values(options.explicit_expert_ids.data(),
                                 options.explicit_expert_ids.size(),
                                 sizeof(uint32_t), workspace.explicit_ids_staging,
                                 impl.opt.staging_vkallocator)
            || !record_mapped_upload(workspace.explicit_ids_staging,
                                     workspace.explicit_ids, cmd, impl.opt))
            return false;
    }

    if (scratch)
        workspace.projected = scratch->view(VkWorkspace::RouterLogits);
    if (impl.projection->forward(input, workspace.projected, cmd, impl.opt) != 0
        || workspace.projected.empty())
        return false;

    const bool packed = workspace.projected.elempack != 1;
    if (packed)
        impl.context->device()->convert_packing(workspace.projected, workspace.logits, 1, cmd, impl.opt);
    const auto& logits = packed ? workspace.logits : workspace.projected;

    if (mapped)
    {
        if (mapped->w != static_cast<int>(width) || mapped->h != input.h || mapped->elemsize != sizeof(float)
            || mapped->dims != 2 || mapped->elempack != 1)
            return false;
        workspace.selected = *mapped;
    }
    else
    {
        if (scratch) workspace.selected = scratch->view(VkWorkspace::Routes);
        workspace.selected.create(static_cast<int>(width), input.h, sizeof(float), impl.opt.blob_vkallocator);
    }
    if (workspace.selected.empty())
        return false;

    const bool raw_topk = options.score_function == RouterScoreFunction::Softmax
                          && options.normalization == RouterNormalization::SelectedExperts
                          && options.group_count == 0
                          && options.selection_bias.empty() && options.explicit_expert_ids.empty();
    const bool raw = raw_topk && impl.raw_pipeline;
    if (!impl.shared_gate_weight.empty() && (raw || impl.pipeline_gate))
    {
        if (scratch) workspace.shared_gate_logits = scratch->view(VkWorkspace::SharedGate);
        workspace.shared_gate_logits.create(1, input.h, sizeof(float), impl.opt.blob_vkallocator);
    }
    const bool has_gate = !workspace.shared_gate_logits.empty();
    ncnn::vk_constant_type constants[12];
    constants[0].u32 = options.expert_count;
    constants[1].u32 = options.top_k;
    if (raw)
    {
        constants[2].f = options.routed_scaling_factor;
        constants[3].u32 = has_gate ? impl.input_columns : 0u;

        record_dispatch(cmd, impl.raw_pipeline,
                        {logits, workspace.selected, input, has_gate ? impl.shared_gate_weight : impl.dummy,
                         has_gate ? workspace.shared_gate_logits : impl.dummy},
                        {1, 0, 1, 1, 0}, {constants, 4}, 1, input.h);
        return true;
    }

    constants[2].u32 = static_cast<uint32_t>(options.score_function);
    constants[3].u32 = options.normalization == RouterNormalization::SelectedExperts ? 1u : 0u;
    constants[4].u32 = !options.selection_bias.empty() ? 1u : 0u;
    constants[5].u32 = !options.explicit_expert_ids.empty() ? 1u : 0u;
    constants[6].f = options.routed_scaling_factor;
    constants[7].f = options.jitter;
    constants[8].u32 = options.group_count;
    constants[9].u32 = options.top_k_groups;

    const auto& bias = options.selection_bias.empty() ? impl.dummy : workspace.selection_bias;
    const auto& ids = options.explicit_expert_ids.empty() ? impl.dummy : workspace.explicit_ids;
    if (has_gate)
    {
        constants[10].u32 = impl.input_columns;
        constants[11].u32 = static_cast<uint32_t>(input.h);
        record_dispatch(cmd, impl.pipeline_gate,
                        {logits, bias, ids, workspace.selected,
                         input, impl.shared_gate_weight, workspace.shared_gate_logits},
                        {1, 1, 1, 0, 1, 1, 0}, constants, 1, input.h + (input.h + 3) / 4);
    }
    else
    {
        record_dispatch(cmd, impl.pipeline, {logits, bias, ids, workspace.selected},
                        {1, 1, 1, 0}, {constants, 10}, 1, input.h);
    }
    return true;
}

} // namespace moe
} // namespace ncnn
