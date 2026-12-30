#include "backends/vulkan/net/layer_head.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/layer/hyperconnection_vulkan.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/linear/dense_projection.h"
#include "backends/vulkan/linear/linear.h"
#include "graph/compiledoperator.h"
#include "ncnn/moe/types.h"

namespace ncnn {
namespace moe {

class LayerHead_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    ncnn::Option opt;
    std::shared_ptr<HyperConnection_vulkan> hyper;
    std::shared_ptr<RmsNorm_vulkan> norm;
    DenseProjection dense;
};

LayerHead_vulkan::LayerHead_vulkan()
    : d(new Implementation)
{
}

LayerHead_vulkan::~LayerHead_vulkan()
{
}

uint32_t LayerHead_vulkan::int4_ops(bool include_logits) const noexcept
{
    return d->hyper->int4_ops()
           + (include_logits && d->dense.dtype() == DType::Int4 ? 1u : 0u);
}

std::shared_ptr<LayerHead_vulkan> LayerHead_vulkan::create(const TensorData& function,
                                                           const TensorData& scale,
                                                           const TensorData& base,
                                                           const TensorData& norm_weight,
                                                           const CompiledOperator& lm_head,
                                                           uint32_t multiplier,
                                                           float norm_epsilon,
                                                           float hyper_epsilon,
                                                           uint32_t vulkan_device_index,
                                                           const VulkanRuntimePtr& vulkan_runtime,
                                                           uint64_t optimization_flags)
{
    const uint32_t hidden_size = function.shape[1] / multiplier;
    auto result = std::shared_ptr<LayerHead_vulkan>(new LayerHead_vulkan);
    Implementation& impl = *result->d;

    impl.dense = DenseProjection::from_operator(lm_head);
    const DenseProjection& projection = impl.dense;
    if (!projection.valid() || !projection.context()
        || projection.input_columns() != hidden_size
        || activation_variant(projection.option()) != 0
        || (projection.float8 && hidden_size % 128 != 0))
    {
        return {};
    }
    impl.context = projection.context();
    impl.opt = make_vk_opt(*impl.context);
    impl.hyper = HyperConnection_vulkan::create(function, scale, base, multiplier, 0,
                                                norm_epsilon, hyper_epsilon,
                                                vulkan_device_index, vulkan_runtime,
                                                optimization_flags);
    if (!impl.hyper || impl.hyper->context() != impl.context)
        return {};

    impl.norm = RmsNorm_vulkan::create(norm_weight, norm_epsilon, 0.0f, impl.context, impl.opt);
    if (!impl.norm)
        return {};

    return result;
}

const std::shared_ptr<VulkanContext>& LayerHead_vulkan::context() const noexcept
{
    return d->context;
}

const ncnn::Option& LayerHead_vulkan::option() const noexcept
{
    return d->opt;
}

bool LayerHead_vulkan::record_hidden(const ncnn::VkMat& input,
                                     ncnn::VkMat& normalized,
                                     HyperConnectionWorkspace_vulkan& hc_workspace,
                                     ncnn::VkCompute& cmd) const
{
    ncnn::VkMat headed;
    if (!d->hyper->record_head(input, headed, hc_workspace, cmd))
        return false;
    cmd.retain_buffer(headed);
    return d->norm->record(headed, normalized, cmd);
}

bool LayerHead_vulkan::record_logits(const ncnn::VkMat& normalized,
                                     ncnn::VkMat& logits,
                                     ncnn::VkCompute& cmd) const
{
    return d->dense.record(normalized, logits, cmd, &d->opt);
}

} // namespace moe
} // namespace ncnn
