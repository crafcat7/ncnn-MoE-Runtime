#include "backends/vulkan/net/segment.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/expert/bank.h"
#include "backends/vulkan/expert/shared_ffn.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/latentattention_vulkan.h"
#include "backends/vulkan/layer/layernorm_vulkan.h"
#include "backends/vulkan/layer/mamba2_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/layer/router_vulkan.h"
#include "backends/vulkan/linear/dense_projection.h"
#include "backends/vulkan/linear/linear.h"
#include "backends/vulkan/net/workspaceplan.h"
#include "graph/compiledmodel.h"
#include "graph/memoryplan.h"
#include "kernels/statecache.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <layer_shader_type.h>

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

// Projection costs are fixed at load time. Scale them by the current row
// and route counts before deciding where to submit the recording.
struct LayerWork
{
    double attention_per_row = 0;
    double ffn_per_row = 0;
    double route_per_row = 0;
    uint32_t expert_count = 0;
    uint32_t bank_end = 0;
};

// All segment residuals are unpacked FP32 matrices. The context owns the
// cached pipeline for the lifetime of its segments and pending recordings.
static const ncnn::Pipeline* segment_add(VulkanContext& context)
{
    static const char key[] = "binaryop";
    auto pipe = context.find_pipeline(key, 0);
    if (pipe) return pipe.get();

    // Keep ncnn's ADD defaults and dynamic shapes. A decode row only spans x.
    pipe = std::make_shared<ncnn::Pipeline>(context.device());
    pipe->set_optimal_local_size_xyz(128, 1, 1);
    const std::vector<ncnn::vk_specialization_type> specs(3 + 15);
    if (pipe->create(ncnn::LayerShaderType::binaryop, make_vk_opt(context), specs) != 0)
        return nullptr;
    return context.cache_pipeline(key, 0, std::move(pipe)).get();
}

static bool record_add(const ncnn::Pipeline* add,
                       const ncnn::VkMat& left,
                       const ncnn::VkMat& right,
                       ncnn::VkMat& output,
                       ncnn::VkCompute& command,
                       const ncnn::Option& option,
                       FfnRecordStatistics_vulkan& statistics,
                       ncnn::VkMat dst = {})
{
    if (left.dims != 2 || right.dims != 2 || left.w != right.w || left.h != right.h
        || left.elempack != 1 || right.elempack != 1
        || left.elemsize != sizeof(float) || right.elemsize != sizeof(float))
        return false;

    // The shared expert sum can alias left. Keep both inputs until recorded.
    dst.create(left.w, left.h, sizeof(float), 1, option.blob_vkallocator);
    if (dst.empty()) return false;

    // BinaryOp takes five shape constants per binding, including the output.
    ncnn::vk_constant_type constants[15];
    const ncnn::VkMat* mats[] = {&left, &right, &dst};
    for (int i = 0; i < 3; ++i)
    {
        const auto& m = *mats[i];
        constants[i * 5].i = m.dims;
        constants[i * 5 + 1].i = m.w;
        constants[i * 5 + 2].i = m.h * m.d;
        constants[i * 5 + 3].i = m.c;
        constants[i * 5 + 4].i = static_cast<int>(m.cstep);
    }
    record_pipeline(command, add, {left, right, dst}, {1, 1, 0}, constants, dst.w, dst.h);
    output = dst;
    ++statistics.dispatches;
    return true;
}

static bool segment_float_vector(const CompiledModel& model, TensorHandle handle, uint32_t columns) noexcept
{
    if (handle >= model.weights.size()) return false;
    const auto& value = model.weights.at(handle);
    return value.shape.size() == 1 && value.shape[0] == columns
           && ((value.dtype == DType::Float32 && value.float32_values().size() == columns)
               || (value.dtype == DType::BFloat16 && value.bfloat16_values().size() == columns));
}

static bool segment_norm_supported(const CompiledModel& model, TensorHandle weight,
                                   TensorHandle bias, uint32_t columns) noexcept
{
    return segment_float_vector(model, weight, columns)
           && (bias == invalid_tensor_handle || segment_float_vector(model, bias, columns));
}

class GpuSegment_vulkan::Implementation
{
public:
    Implementation();
    ~Implementation();

    class ResidentWorkspace;

    std::shared_ptr<VulkanContext> context;
    std::unique_ptr<ResidentWorkspace> resident_workspace;
    const CompiledModel* loaded = nullptr;
    ncnn::Option option;
    std::shared_ptr<Attention_vulkan> attention;
    std::shared_ptr<GatedDeltaNet_vulkan> delta;
    std::shared_ptr<Mamba2_vulkan> mamba2;
    std::shared_ptr<LatentAttention_vulkan> mla;
    std::shared_ptr<QsaAttention_vulkan> qsa;
    std::shared_ptr<RmsNorm_vulkan> attention_norm;
    std::shared_ptr<RmsNorm_vulkan> ffn_norm;
    std::shared_ptr<LayerNorm_vulkan> layer_norm;
    std::shared_ptr<Router_vulkan> router;
    std::shared_ptr<SharedFfn_vulkan> shared;
    std::shared_ptr<SharedFfn_vulkan> dense;
    const ncnn::Pipeline* add = nullptr;
    DenseProjection lm_head;
    uint32_t hidden = 0;
    bool add_norm = false;
    bool head = false;
    bool direct_logits = false;
};

class GpuSegmentWorkspace_vulkan::Implementation
{
public:
    // A continuation keeps only its operands and the layer that produced them.
    struct Input
    {
        std::shared_ptr<GpuSegment_vulkan::Implementation> layer;
        std::shared_ptr<DeviceTensor_vulkan> normalized;
        ncnn::VkMat residual;
        std::shared_ptr<const DeviceTensor_vulkan> combined;
        bool dense_ready = false;

        bool record_hidden(ncnn::VkMat& output, ncnn::VkCompute& command,
                           std::vector<ncnn::VkMat>& storage, FfnRecordStatistics_vulkan& statistics,
                           const ncnn::VkMat* recorded_combined = nullptr) const
        {
            rearm_read(residual);
            if (!recorded_combined)
            {
                if (dense_ready)
                {
                    output = residual;
                    return true;
                }
                if (!combined) return false;
                combined->prepare_read();
                recorded_combined = combined->value();
            }
            ncnn::VkMat sum = *recorded_combined;
            const auto& shared = layer->shared;
            if (shared)
            {
                normalized->prepare_read();
                ncnn::VkMat shared_output;
                if (!shared->record(*normalized->value(), shared_output, command, storage, statistics)) return false;
                storage.push_back(shared_output);
                if (!record_add(layer->add, sum, shared_output, sum, command, layer->option, statistics)) return false;
                storage.push_back(sum);
            }
            if (!record_add(layer->add, residual, sum, output, command, layer->option, statistics)) return false;
            storage.push_back(output);
            return true;
        }
    };

    Input current;
    VkWorkspaceUsage submission;
    VkHostOutput output;
    uint64_t host_output_slot_size = 0;
};

GpuSegmentWorkspace_vulkan::GpuSegmentWorkspace_vulkan()
    : d(new Implementation)
{
}

GpuSegmentWorkspace_vulkan::~GpuSegmentWorkspace_vulkan()
{
}

VkWorkspaceUsage GpuSegmentWorkspace_vulkan::submission_usage() const noexcept
{
    return d->submission;
}

void GpuSegmentWorkspace_vulkan::reserve_host_output(uint64_t slot_capacity) noexcept
{
    d->host_output_slot_size = std::max(d->host_output_slot_size, slot_capacity);
}

void GpuSegmentWorkspace_vulkan::reuse_output(GpuSegmentWorkspace_vulkan& previous, uint32_t columns)
{
    // Keep at most two rows across session resets. A held output still
    // belongs to the caller, even after its session has been reset.
    auto& output = previous.d->output;
    const uint64_t bytes = output.allocated_bytes();
    if (!bytes || output.borrowed_slots()) return;
    const auto slot = plan_host_output_slot_size(1, columns);
    if (slot && bytes <= 2 * slot.value())
        d->output = std::move(output);
}

const VkHostOutput& GpuSegmentWorkspace_vulkan::host_output() const noexcept
{
    return d->output;
}

bool GpuSegmentWorkspace_vulkan::active() const noexcept
{
    return d->current.layer && !d->current.residual.empty();
}

std::shared_ptr<const DeviceTensor_vulkan> GpuSegmentWorkspace_vulkan::device_input() const noexcept
{
    return active() ? d->current.normalized : nullptr;
}

GpuSegment_vulkan::GpuSegment_vulkan()
    : d(new Implementation)
{
}

GpuSegment_vulkan::~GpuSegment_vulkan()
{
}

const std::shared_ptr<VulkanContext>& GpuSegment_vulkan::context() const noexcept
{
    return d->context;
}

bool GpuSegment_vulkan::supports(const CompiledModel& model, const CompiledLayerPlan& layer) noexcept
{
    if (!uses_vulkan(model.opt.hybrid_mode) || has_flag(model.opt.flags, OptionRouterPrediction)
        || !has_flag(model.opt.optimization_flags, OptimizationVulkanCommandGraph)
        || model.opt.vulkan_device_indices.size() > 1 || model.descriptor.hyper_connection_kind != HyperConnectionKind::None
        || model.descriptor.hyper_connection_multiplier != 1 || layer.ple.enabled())
        return false;

    const bool dense = layer.dense_ffn.down_weight != invalid_tensor_handle;
    if (dense)
    {
        const auto& operation = model.operators.at(layer.dense_ffn.vulkan_operator);
        const bool dense_ffn = operation.qnk_expert
                                   ? operation.qnk_expert->context() != nullptr
                                   : operation.bfloat16
                                         && model.operators.at_weight(layer.dense_ffn.down_weight).bfloat16;
        if (layer.dense_ffn.use_gpu_cache || !dense_ffn
            || model.speculative.enabled()
            || !segment_norm_supported(model, layer.dense_pre_ffn_norm_weight, layer.dense_pre_ffn_norm_bias,
                                       model.descriptor.hidden_size))
            return false;
    }
    else
    {
        if (layer.moe.experts.empty() || layer.moe.top_k == 0 || layer.moe.top_k > 64 || layer.moe.experts.size() > 2048
            || !segment_norm_supported(model, layer.moe.pre_ffn_norm_weight, layer.moe.pre_ffn_norm_bias,
                                       model.descriptor.hidden_size)
            || layer.moe.router_weight >= model.weights.size())
            return false;

        const auto& router = model.weights.at(layer.moe.router_weight);
        if (router.shape.size() != 2 || router.shape[0] != layer.moe.experts.size()
            || router.shape[1] != model.descriptor.hidden_size
            || (router.dtype != DType::Float32 && router.dtype != DType::BFloat16))
            return false;

        if (layer.moe.has_shared_expert && !support_vulkan_shared_experts(model.operators, layer.moe)) return false;
    }

    if (layer.attention.kind == AttentionKind::GatedDeltaNet)
    {
        const auto& operation = model.operators.at(layer.attention.gated_delta_vulkan_operator).gated_delta;
        return operation && activation_variant(operation->option()) == 0;
    }
    if (layer.attention.kind == AttentionKind::Mamba2)
    {
        const auto& operation = model.operators.at(layer.attention.mamba_vulkan_operator).mamba2;
        return operation && activation_variant(operation->option()) == 0;
    }
    if (layer.attention.kind == AttentionKind::MultiHeadLatent)
    {
        if (!has_flag(layer.attention.flags, AttentionBlockLatentValue)) return false;
        const auto& operation = model.operators.at_weight(layer.attention.query_a_weight).latent_attention;
        return operation && operation->can_record() && activation_variant(operation->option()) == 0;
    }
    if (layer.attention.kind != AttentionKind::Standard) return false;

    const auto& operation = model.operators.at(layer.attention.vulkan_attention_operator);
    return has_flag(layer.attention.flags, AttentionBlockQsa)
               ? operation.qsa_attention && activation_variant(operation.qsa_attention->option()) == 0
               : operation.attention && activation_variant(operation.attention->option()) == 0;
}

bool GpuSegment_vulkan::supports_head(const CompiledModel& model) noexcept
{
    if (!uses_vulkan(model.opt.hybrid_mode)
        || !has_flag(model.opt.optimization_flags, OptimizationVulkanCommandGraph)
        || model.descriptor.hyper_connection_kind != HyperConnectionKind::None
        || model.descriptor.hyper_connection_multiplier != 1
        || !segment_norm_supported(model, model.final_norm_weight, model.final_norm_bias,
                                   model.descriptor.hidden_size))
        return false;

    const auto& operation = model.operators.at_weight(model.lm_head_weight);
    const DenseProjection projection = DenseProjection::from_operator(operation);
    return projection.valid() && projection.context()
           && activation_variant(projection.option()) == 0;
}

std::shared_ptr<GpuSegment_vulkan> GpuSegment_vulkan::create(const CompiledModel& model, const CompiledLayerPlan& layer)
{
    if (!supports(model, layer)) return {};

    auto result = std::shared_ptr<GpuSegment_vulkan>(new GpuSegment_vulkan);
    auto& impl = *result->d;
    const auto& attention = layer.attention;
    if (attention.kind == AttentionKind::GatedDeltaNet)
    {
        impl.delta = model.operators.at(attention.gated_delta_vulkan_operator).gated_delta;
        impl.context = impl.delta->context();
        impl.option = impl.delta->option();
        if (!impl.delta->has_input_rms_norm() && attention.pre_attention_norm_weight != invalid_tensor_handle)
        {
            impl.attention_norm = RmsNorm_vulkan::create(model.weights.at(attention.pre_attention_norm_weight),
                                                         attention.norm_epsilon, attention.norm_weight_offset,
                                                         impl.context, impl.option);
            if (!impl.attention_norm) return {};
        }
    }
    else if (attention.kind == AttentionKind::Mamba2)
    {
        impl.mamba2 = model.operators.at(attention.mamba_vulkan_operator).mamba2;
        impl.context = impl.mamba2->context();
        impl.option = impl.mamba2->option();
        if (!impl.mamba2->has_input_rms_norm() && attention.pre_attention_norm_weight != invalid_tensor_handle)
        {
            impl.attention_norm = RmsNorm_vulkan::create(model.weights.at(attention.pre_attention_norm_weight),
                                                         attention.norm_epsilon, attention.norm_weight_offset,
                                                         impl.context, impl.option);
            if (!impl.attention_norm) return {};
        }
    }
    else if (attention.kind == AttentionKind::MultiHeadLatent)
    {
        impl.mla = model.operators.at_weight(attention.query_a_weight).latent_attention;
        impl.context = impl.mla->context();
        impl.option = impl.mla->option();
        if (attention.pre_attention_norm_weight != invalid_tensor_handle)
        {
            impl.attention_norm = RmsNorm_vulkan::create(model.weights.at(attention.pre_attention_norm_weight),
                                                         attention.norm_epsilon, attention.norm_weight_offset,
                                                         impl.context, impl.option);
            if (!impl.attention_norm) return {};
        }
    }
    else if (has_flag(attention.flags, AttentionBlockQsa))
    {
        impl.qsa = model.operators.at(attention.vulkan_attention_operator).qsa_attention;
        impl.context = impl.qsa->context();
        impl.option = impl.qsa->option();
    }
    else
    {
        impl.attention = model.operators.at(attention.vulkan_attention_operator).attention;
        impl.context = impl.attention->context();
        impl.option = impl.attention->option();
    }

    impl.hidden = model.descriptor.hidden_size;
    const auto& limits = impl.context->device()->info.physicalDeviceProperties().limits;
    const bool dense = layer.dense_ffn.down_weight != invalid_tensor_handle;
    const TensorHandle ffn_norm_weight = dense ? layer.dense_pre_ffn_norm_weight : layer.moe.pre_ffn_norm_weight;
    const TensorHandle ffn_norm_bias = dense ? layer.dense_pre_ffn_norm_bias : layer.moe.pre_ffn_norm_bias;
    const bool use_layer_norm = ffn_norm_bias != invalid_tensor_handle;
    impl.add_norm = !use_layer_norm
                    && limits.maxPerStageDescriptorStorageBuffers >= 5
                    && limits.maxDescriptorSetStorageBuffers >= 5;
    if (use_layer_norm)
    {
        impl.layer_norm = LayerNorm_vulkan::create(model.weights.at(ffn_norm_weight),
                                                   model.weights.at(ffn_norm_bias),
                                                   model.descriptor.norm_epsilon,
                                                   impl.context, impl.option);
    }
    else
    {
        impl.ffn_norm = RmsNorm_vulkan::create(model.weights.at(ffn_norm_weight), model.descriptor.norm_epsilon,
                                               model.descriptor.norm_weight_offset, impl.context, impl.option,
                                               nullptr, impl.add_norm);
    }

    if (dense)
    {
        impl.dense = SharedFfn_vulkan::create(model, layer.dense_ffn);
    }
    else
    {
        impl.router = Router_vulkan::create(model.weights.at(layer.moe.router_weight),
                                            layer.moe.router_bias == invalid_tensor_handle ? nullptr : &model.weights.at(layer.moe.router_bias),
                                            layer.moe.router_selection_bias == invalid_tensor_handle ? nullptr : &model.weights.at(layer.moe.router_selection_bias),
                                            layer.vulkan_device_index, model.vulkan_runtime, model.opt.optimization_flags);
        if (layer.moe.has_shared_expert) impl.shared = SharedFfn_vulkan::create(model, layer.moe);
    }

    impl.add = segment_add(*impl.context);
    if ((!impl.ffn_norm && !impl.layer_norm) || !impl.add
        || (dense ? !impl.dense || impl.dense->context() != impl.context
                  : !impl.router || impl.router->context() != impl.context)
        || (layer.moe.has_shared_expert && (!impl.shared || impl.shared->context() != impl.context)))
        return {};

    return result;
}

std::shared_ptr<GpuSegment_vulkan> GpuSegment_vulkan::create_head(const CompiledModel& model)
{
    if (!supports_head(model)) return {};

    auto result = std::shared_ptr<GpuSegment_vulkan>(new GpuSegment_vulkan);
    auto& impl = *result->d;
    impl.head = true;
    impl.hidden = model.descriptor.hidden_size;
    impl.lm_head = DenseProjection::from_operator(model.operators.at_weight(model.lm_head_weight));
    impl.context = impl.lm_head.context();
    impl.option = impl.lm_head.option();
    impl.option.use_packing_layout = false;
    impl.direct_logits = (impl.lm_head.linear || impl.lm_head.qnk) && !impl.lm_head.float8 && !impl.lm_head.bfloat16
                         && impl.context->support_direct_host_buffer(impl.lm_head.output_columns() * sizeof(float));

    if (model.final_norm_bias != invalid_tensor_handle)
    {
        impl.layer_norm = LayerNorm_vulkan::create(model.weights.at(model.final_norm_weight),
                                                   model.weights.at(model.final_norm_bias),
                                                   model.descriptor.norm_epsilon,
                                                   impl.context, impl.option);
    }
    else
    {
        impl.ffn_norm = RmsNorm_vulkan::create(model.weights.at(model.final_norm_weight), model.descriptor.norm_epsilon,
                                               model.descriptor.norm_weight_offset, impl.context, impl.option);
    }

    if (!impl.ffn_norm && !impl.layer_norm) return {};
    return result;
}

class GpuSegmentContinuation_vulkan::Implementation
{
public:
    std::shared_ptr<GpuSegment_vulkan::Implementation> target;
    std::string error;
    GpuSegmentWorkspace_vulkan::Implementation::Input previous;
    // Forward holds these rows and route inputs until publication or abort.
    Span<const uint64_t> row_positions;
    Span<LayerCache* const> row_caches;
    ExpertDispatchOptions options;
    const ActivationBuffer* initial_hidden = nullptr;
    std::vector<ncnn::VkMat> storage;
    // One layer records a single kind of work, one slot per contiguous cache.
    std::vector<AttentionWork_vulkan> attention_work;
    std::vector<RecurrentWork_vulkan> recurrent_work;
    std::vector<LatentValueWork_vulkan> mla_work;
    std::vector<QsaAttentionWork_vulkan> qsa_work;
    size_t used = 0;
    RouterWorkspace_vulkan router_work;
    FfnRecordStatistics_vulkan ffn_statistics;
    VkFfnWorkspace dense_workspace;
    ActivationBuffer pending_logits;
    // Keep upload and route readback private to this recording until publication.
    ncnn::VkMat upload, selected_staging;
    ncnn::VkMat input, normalized_attention, branch, residual, normalized, output, logits_staging;

    const char* commit(uint32_t dispatches, VulkanStatistics& totals)
    {
        if (target->attention)
        {
            for (size_t i = 0; i < used; ++i)
                if (!attention_work[i].commit(&totals)) return "Standard Attention cache publication failed";
        }
        else if (target->mla)
        {
            for (size_t i = 0; i < used; ++i)
                if (!mla_work[i].commit()) return "Expanded-value latent attention cache publication failed";
        }
        else if (target->qsa)
        {
            for (size_t i = 0; i < used; ++i)
                if (!qsa_work[i].commit()) return "QSA cache publication failed";
        }
        else
        {
            for (size_t i = 0; i < used; ++i)
                if (!recurrent_work[i].commit()) return "Recurrent state publication failed";
        }
        totals.dispatches += ffn_statistics.dispatches + dispatches;
        totals.int4_dispatches += ffn_statistics.int4_dispatches;
        totals.shared_expert_swiglu_fusions += ffn_statistics.shared_expert_swiglu_fusions;
        return nullptr;
    }

    void abort_caches() noexcept
    {
        if (!used) return;
        if (target->qsa || target->mla)
        {
            // A failed submission can leave device writes in flight.
            for (auto* cache : row_caches) cache->vulkan_attention_state_unknown = true;
            return;
        }
        for (size_t i = 0; i < used; ++i)
        {
            if (target->attention)
                attention_work[i].mark_submit_failed();
            else
                recurrent_work[i].mark_submit_failed();
        }
    }

    // A split FFN only needs the residual, its norm and unpublished cache state.
    void release_attention() noexcept
    {
        if (target->attention)
        {
            for (size_t i = 0; i < used; ++i)
                attention_work[i].release_scratch();
        }
        else if (target->qsa)
        {
            for (size_t i = 0; i < used; ++i)
                qsa_work[i].release_scratch();
        }
        else if (!target->mla)
        {
            for (size_t i = 0; i < used; ++i)
                recurrent_work[i].release_scratch();
        }
        storage.clear();
        input.release();
        normalized_attention.release();
        branch.release();
    }

    // Release operands after the fence and cache publication or abort.
    void retire() noexcept
    {
        if (used)
        {
            if (target->attention)
                while (used) attention_work[--used].reset();
            else if (target->mla)
                while (used) mla_work[--used].reset();
            else if (target->qsa)
                while (used) qsa_work[--used].reset();
            else
                while (used) recurrent_work[--used].reset();
        }
        storage.clear();
        router_work.clear();
        for (auto* value : {&input, &normalized_attention, &branch,
                            &residual, &normalized, &output, &logits_staging})
            value->release();
        // Return oversized prompt buffers to the shared allocator after the fence.
        for (auto* slot : {&upload, &selected_staging})
            if (slot->data && slot->data->capacity > 64u * 1024 * 1024)
                slot->release();
        pending_logits.clear();
        options = {};
        previous = {};
        row_positions = {};
        row_caches = {};
        initial_hidden = nullptr;
        ffn_statistics = {};
        dense_workspace.submission = nullptr;
        error.clear();
        // In particular, a head-owned pool must not retain its own target.
        target.reset();
    }

    bool record_dense(ncnn::VkCompute& command, VkFfnWorkspace* packed = nullptr)
    {
        auto* scratch = dense_workspace.submission;
        ncnn::VkMat ffn;
        bool fused = false;
        if (!target->dense->record(normalized, ffn, command, storage, ffn_statistics,
                                   &residual, &fused, nullptr, packed))
        {
            error = "cannot record Vulkan dense FFN";
            return false;
        }
        if (fused)
            output = ffn;
        else if (!record_add(target->add, residual, ffn, output, command, target->option, ffn_statistics,
                             scratch ? scratch->view(VkWorkspace::Sum) : ncnn::VkMat{}))
        {
            error = "cannot record Vulkan dense FFN residual";
            return false;
        }
        return true;
    }

    // A resident chain records its FFN separately and consumes routes on device.
    bool record_layer(ncnn::VkCompute& command, Span<const uint64_t> positions,
                      Span<LayerCache* const> caches, size_t resident_rows = 0)
    {
        const size_t rows = resident_rows ? resident_rows : positions.size();
        const auto* d = target.get();
        auto* scratch = dense_workspace.submission;
        auto fail = [&](const char* reason) {
            error = reason;
            return false;
        };
        // A resident prefill can describe all rows with a single cache and position.
        size_t groups = 1;
        for (size_t i = 1; i < caches.size(); ++i)
        {
            if (caches[i] == caches[i - 1] && positions[i] == positions[i - 1] + 1) continue;
            if (std::find(caches.begin(), caches.begin() + i, caches[i]) != caches.begin() + i)
                return fail("interleaved rows of one cache require contiguous Vulkan recording");
            ++groups;
        }

        if (input.empty())
        {
            // Only the first layer uploads hidden rows. Its retired FP32 slots
            // can change height without a round trip through the staging pool.
            if (upload.h != static_cast<int>(rows) && upload.data)
            {
                for (auto* slot : {&upload, &selected_staging})
                {
                    const uint64_t bytes = align_up(static_cast<uint64_t>(slot->w) * rows * sizeof(float), 16);
                    if (!slot->refcount || bytes > slot->data->capacity || NCNN_XADD(slot->refcount, 0) != 1)
                        continue;

                    slot->h = static_cast<int>(rows);
                    slot->cstep = static_cast<size_t>(bytes / sizeof(float));
#if NCNN_BATCH
                    slot->nstep = slot->cstep;
#endif
                }
            }
            if (!fill_staging_upload(*initial_hidden, upload, d->context->staging_allocator()))
                return fail("cannot stage initial Vulkan hidden");
            // The recording owns the flushed rows through the last read.
            if (d->context->support_direct_host_buffer(upload.buffer_capacity()))
                input = upload;
            else
            {
                command.record_clone(upload, input, d->option);
                if (input.empty()) return fail("cannot upload initial Vulkan hidden");
            }
        }

        if (d->attention_norm)
        {
            if (scratch) normalized_attention = scratch->view(VkWorkspace::InputNorm);
            if (!d->attention_norm->record(input, normalized_attention, command))
                return fail("cannot record pre-attention RMSNorm");
            ++ffn_statistics.dispatches;
        }
        else
        {
            normalized_attention = input;
        }

        if (groups > 1)
        {
            branch.create(d->hidden, static_cast<int>(rows), sizeof(float), d->context->blob_allocator());
            if (branch.empty()) return fail("cannot allocate Vulkan Attention branch");
        }

        // Group adjacent rows from one cache. Prefill retains native multi-row
        // kernels; independent Session rows are all recorded into this command.
        for (size_t first = 0; first < rows;)
        {
            size_t count = groups == 1 ? rows : 1;
            while (first + count < rows && caches[first + count] == caches[first]) ++count;
            ncnn::VkMat view;
            if (groups > 1)
            {
                view = aligned_row_view(normalized_attention, first, count, command, d->option, d->context);
                if (view.empty()) return fail("cannot bind Vulkan Session rows");
            }
            const auto& source = groups == 1 ? normalized_attention : view;

            ncnn::VkMat part;
            auto& attn_output = groups == 1 ? branch : part;
            if (d->attention)
            {
                if (attention_work.size() < groups) attention_work.resize(groups);
                auto& work = attention_work[used++];
                if (!d->attention->record_forward(positions[first], *caches[first], source, attn_output, command, work, false, scratch))
                    return fail("Standard Attention device recording failed");
            }
            else if (d->delta || d->mamba2)
            {
                if (positions[first] != caches[first]->recurrent_tokens)
                    return fail("unexpected Vulkan recurrent position");
                if (recurrent_work.size() < groups) recurrent_work.resize(groups);
                auto& work = recurrent_work[used++];
                if (d->delta)
                {
                    if (!d->delta->record_forward(source, *caches[first], count, attn_output, command,
                                                  work, d->delta->has_input_rms_norm(), false, scratch))
                        return fail("GatedDeltaNet device recording failed");
                }
                else if (!d->mamba2->record_forward(source, *caches[first], count, attn_output, command, work, d->mamba2->has_input_rms_norm()))
                    return fail("Mamba2 device recording failed");
            }
            else if (d->mla)
            {
                if (mla_work.size() < groups) mla_work.resize(groups);
                auto& work = mla_work[used++];
                if (!d->mla->record_value_forward(source, positions[first], *caches[first], count,
                                                  attn_output, command, work, storage))
                    return fail("expanded-value latent attention device recording failed");
            }
            else
            {
                if (qsa_work.size() < groups) qsa_work.resize(groups);
                auto& work = qsa_work[used++];
                if (!d->qsa->record_forward(source, *caches[first], positions[first], attn_output, command, work))
                    return fail("QSA device recording failed");
            }

            if (groups > 1)
            {
                storage.push_back(attn_output);
                ncnn::VkMat destination = row_view(branch, first, count);
                if (!record_row_copy(row_view(attn_output, 0, count), destination, command, d->option))
                    return fail("cannot copy Vulkan Attention Session output into its planned row range");
            }
            first += count;
        }

        const bool bf16_ffn_norm = d->dense && rows >= 16 && d->ffn_norm && d->dense->use_cm2();
        if (scratch)
        {
            residual = scratch->view(VkWorkspace::Residual);
            if (!bf16_ffn_norm) normalized = scratch->view(VkWorkspace::FfnNorm);
        }
        if (d->add_norm)
        {
            if (!d->ffn_norm->record(input, normalized, command, &branch, &residual, bf16_ffn_norm))
                return fail("cannot record fused Vulkan Attention residual and FFN norm");
        }
        else
        {
            if (!record_add(d->add, input, branch, residual, command, d->option, ffn_statistics, residual))
                return fail("cannot record Attention residual");
            const bool norm_recorded = d->layer_norm
                                           ? d->layer_norm->record(residual, normalized, command)
                                           : d->ffn_norm->record(residual, normalized, command, nullptr, nullptr, bf16_ffn_norm);
            if (!norm_recorded) return fail("cannot record Vulkan FFN norm");
        }

        if (d->dense) return resident_rows || record_dense(command);

        // Resident banks consume the device table. Otherwise the host reads
        // the same compact output once the layer fence signals.
        if (!resident_rows && !prepare_staging_batch(selected_staging, rows, Router_vulkan::selected_columns(options.top_k), d->context->staging_allocator()))
            return fail("cannot allocate Vulkan routes");
        if (!d->router->record(normalized, options, router_work, command, nullptr, resident_rows ? nullptr : &selected_staging))
            return fail("cannot record Vulkan router");
        return true;
    }

    bool prepare_logits(GpuSegmentWorkspace_vulkan::Implementation& workspace, size_t rows, std::string& message)
    {
        const uint32_t cols = target->lm_head.output_columns();
        // Direct compiler clients have no admitted host allocation.
        const uint64_t limit = workspace.host_output_slot_size ? workspace.host_output_slot_size : UINT64_MAX;
        if (!workspace.output.prepare(target->context, rows, cols, limit, logits_staging, pending_logits))
        {
            message = "cannot prepare Vulkan logits download";
            return false;
        }
        return true;
    }

    bool record_head(ncnn::VkCompute& command, VkWorkspace* scratch = nullptr)
    {
        const auto* d = target.get();
        if (logits_staging.empty()) return true;

        if (logits_staging.h == 1 && input.h > 1)
        {
            input = aligned_row_view(input, input.h - 1, 1, command, d->option, d->context);
            if (input.empty())
            {
                error = "cannot bind final Vulkan hidden row";
                return false;
            }
        }

        // Last-token prefill and decode share the same one-row destination.
        const bool direct = logits_staging.h == 1 && d->direct_logits;
        if (scratch && !direct) output = scratch->view(VkWorkspace::Logits);
        bool recorded_projection = false;
        const bool fused_head = d->lm_head.bfloat16 && d->lm_head.bfloat16->has_rms_norm_chain();
        if (fused_head)
        {
            recorded_projection = d->lm_head.bfloat16->record_rms_norm_chain(input, output, command);
        }
        else
        {
            if (scratch) normalized = scratch->view(VkWorkspace::HeadNorm);
            const bool norm_recorded = d->layer_norm
                                           ? d->layer_norm->record(input, normalized, command)
                                           : d->ffn_norm->record(input, normalized, command);
            if (!norm_recorded)
            {
                error = "cannot record final Vulkan normalization";
                return false;
            }
            if (direct)
            {
                // Linear accepts a borrowed destination. The output slot owns
                // the storage through the fence and the caller's logits lease.
                ncnn::Option opt = d->option;
                opt.blob_vkallocator = logits_staging.allocator;
                output = ncnn::VkMat(logits_staging.w, 1, logits_staging.data, sizeof(float), opt.blob_vkallocator);
                recorded_projection = d->lm_head.qnk ? d->lm_head.record_slice(normalized, output, command, 0)
                                                     : d->lm_head.record(normalized, output, command, &opt);
            }
            else
                recorded_projection = d->lm_head.record(normalized, output, command, &d->option);
        }
        if (!recorded_projection || output.empty())
        {
            error = "cannot record resident Vulkan LM projection";
            return false;
        }

        if (output.elempack != 1)
        {
            ncnn::VkMat unpacked;
            d->context->device()->convert_packing(output, unpacked, 1, command, d->option);
            if (unpacked.empty())
            {
                error = "cannot unpack Vulkan logits";
                return false;
            }
            storage.push_back(output);
            output = unpacked;
        }

        // Both output paths publish unpacked FP32 logits.
        if (output.dims != 2 || output.w != logits_staging.w || output.h != logits_staging.h
#if NCNN_BATCH
            || output.n != 1
#endif
            || output.elemsize != sizeof(float) || output.elempack != 1)
        {
            error = "invalid Vulkan logits shape";
            return false;
        }
        if (output.data != logits_staging.data && !record_row_copy(output, logits_staging, command, d->option))
        {
            error = "cannot record Vulkan logits download";
            return false;
        }
        // ncnn tracks the last writer (compute or transfer). Both paths use
        // coherent slots and publish only after this command's fence.
        command.record_host_read(logits_staging);
        ffn_statistics.dispatches += fused_head ? 1 : 2;
        ffn_statistics.int4_dispatches += d->lm_head.qnk && d->lm_head.qnk->dtype() == DType::Int4;
        return true;
    }

    bool record_work(ncnn::VkCompute& command, const ncnn::VkMat* combined, VkTransferSlot* slot = nullptr)
    {
        if (previous.layer && !previous.record_hidden(input, command, storage, ffn_statistics, combined))
        {
            error = "cannot record Vulkan FFN residual";
            return false;
        }
        if (!slot)
            return target->head ? record_head(command) : record_layer(command, row_positions, row_caches);

        if (!prepare_staging_batch(slot->download, input.h, input.w, slot->staging_allocator)
            || !record_staging_download(input, input.h, input.w, slot->download, command, target->context->device(), target->option))
        {
            error = "cannot record Vulkan hidden download";
            return false;
        }
        return true;
    }

    // The lease and command lock cover both the fence and publication.
    bool submit(VkTransferSlot& slot, bool download, std::string& message)
    {
        auto& command = *slot.command;
        if (slot.command_used && command.reset() != 0)
        {
            message = "cannot reset Vulkan segment command";
            return false;
        }
        slot.command_used = true;
        if (!record_work(command, nullptr, download ? &slot : nullptr))
        {
            message = error;
            if (command.reset() == 0) retire();
            return false;
        }
        if (submit_wait(command, target->context->device()) != 0)
        {
            (void)command.reset();
            abort_caches();
            message = "Vulkan segment submit or fence wait failed";
            return false;
        }
        return true;
    }

    bool publish_layer(ExpertDispatchPlan& routes, ExpertDispatchPlan& next_routes, GpuSegmentWorkspace_vulkan& workspace, VulkanStatistics& totals)
    {
        if (!target->dense)
        {
            const auto decoded_result = Router_vulkan::decode_selected(selected_staging, options, next_routes);
            if (!decoded_result)
            {
                error = decoded_result.error().message;
                return false;
            }
        }

        DeviceTensor_vulkan next;
        const auto& hidden = target->dense ? output : residual;
        if (!next.assign_completed(target->dense ? output : normalized, target->context)
            || hidden.empty() || hidden.elempack != 1 || hidden.elemsize != sizeof(float)
            || hidden.w != static_cast<int>(next.columns()) || hidden.h != static_cast<int>(next.rows()))
        {
            error = "cannot publish completed Vulkan segment activations";
            return false;
        }

        // The previous command has retired. Other readers still own their views.
        auto& current = workspace.d->current;
        previous.normalized.reset();
        std::shared_ptr<DeviceTensor_vulkan> replacement;
        if (current.normalized.use_count() != 1) replacement = std::make_shared<DeviceTensor_vulkan>();

        if (const char* reason = commit(3, totals))
        {
            error = reason;
            return false;
        }
        if (replacement) current.normalized = std::move(replacement);
        *current.normalized = std::move(next);
        current.layer = target;
        current.residual = hidden;
        current.combined.reset();
        current.dense_ready = target->dense != nullptr;
        if (target->dense)
        {
            routes.batches.clear();
            routes.assignment_count = 0;
        }
        else
            std::swap(routes, next_routes);

        return true;
    }

    bool same_workspace(const GpuSegmentWorkspace_vulkan::Implementation::Input& current) const noexcept
    {
        return current.layer == previous.layer && current.normalized == previous.normalized
               && current.residual.data == previous.residual.data && current.residual.offset == previous.residual.offset
               && current.combined == previous.combined;
    }
};

class GpuSegment_vulkan::Implementation::ResidentWorkspace
{
public:
    // A head owns the largest recorded chunk. Only the active prefix
    // participates in cache publication and command retirement.
    typedef GpuSegmentContinuation_vulkan::Implementation Recording;
    std::vector<Recording> slots;
    Span<Recording> work;
    VkWorkspace fixed;
    ncnn::VkMat validation;
    std::vector<LayerWork> layer_work;
    double head_work_per_row = 0;
    double work_per_row = 0;
    const CompiledModel* owner = nullptr;
    VkWorkspacePlans layouts;

    bool prepare(const CompiledModel& model, size_t limit)
    {
        // Copies can replace operators or banks while keeping their layout.
        // Only the loaded model can skip the compatibility checks.
        const bool same = owner == &model && layer_work.size() == limit;
        if (same && owner == model.gpu_head->d->loaded) return true;

        owner = nullptr;
        // One row per layer gives the largest chunk. Reserve the head with it
        // so the first decode can reuse the prompt's recording slots.
        const size_t count = std::min<size_t>(limit, model.resident_submission_rows) + 1;
        if (slots.size() < count)
            std::vector<Recording>(count).swap(slots);
        layer_work.resize(limit);
        const auto& context = model.gpu_head->context();
        work_per_row = 0;
        uint32_t bank_end = 0;
        const auto projection_work = [&](TensorHandle handle) -> double {
            if (handle == invalid_tensor_handle) return 0;
            const auto& shape = model.weights.at(handle).shape;
            return shape.size() == 2 ? 2.0 * shape[0] * shape[1] : 0;
        };
        const auto expert_work = [&](const ExpertPlan& expert) {
            return projection_work(expert.gate_weight) + projection_work(expert.up_weight)
                   + projection_work(expert.gate_up_weight) + projection_work(expert.down_weight);
        };
        for (size_t layer = 0; layer < limit; ++layer)
        {
            const auto& segment = model.gpu_segments[layer];
            if (!segment || segment->context() != context) return false;
            const auto& target = *segment->d;
            // A prompt can use fewer slots than the first single-row chunk.
            if (target.attention && layer < count - 1 && slots[layer].attention_work.empty())
                slots[layer].attention_work.resize(1);
            const auto* bank = model.gpu_expert_banks.empty() ? nullptr : model.gpu_expert_banks[layer].get();
            const auto& plan = model.net.layer_plans[layer];
            const auto& a = plan.attention;
            auto& cost = layer_work[layer];
            cost = {};
            for (auto handle : {a.query_weight, a.key_weight, a.value_weight, a.output_weight, a.output_gate_weight,
                                a.delta_qkv_weight, a.delta_z_weight, a.delta_beta_weight, a.delta_alpha_weight,
                                a.query_a_weight, a.query_b_weight, a.key_value_weight, a.output_a_weight, a.output_b_weight,
                                a.qsa_query_key_weight, plan.moe.router_weight})
                cost.attention_per_row += projection_work(handle);
            if (plan.dense_ffn.down_weight != invalid_tensor_handle)
            {
                if (!target.dense || (!target.attention && !target.delta && !target.qsa) || bank)
                    return false;
                cost.ffn_per_row = expert_work(plan.dense_ffn);
            }
            else
            {
                if (target.dense || !bank || bank->context() != context) return false;
                const auto& desc = bank->description();
                if (!desc.expert_count || desc.expert_count != plan.moe.experts.size()) return false;
                cost.expert_count = desc.expert_count;
                cost.route_per_row = 2.0 * desc.intermediate_columns * (2.0 * desc.input_columns + desc.output_columns);
                if (plan.moe.has_shared_expert)
                    cost.ffn_per_row = expert_work(plan.moe.shared_expert);
                bank_end = static_cast<uint32_t>(layer + 1);
            }
            cost.bank_end = bank_end;
            work_per_row += cost.attention_per_row + cost.ffn_per_row;
        }
        head_work_per_row = projection_work(model.lm_head_weight);
        if (!same) layouts.prefill.rows = 0;
        owner = &model;
        return true;
    }

    size_t bind(const CompiledModel& model, const ActivationBuffer& input, uint32_t logits_rows,
                size_t limit, bool packed)
    {
        const uint32_t rows = static_cast<uint32_t>(input.rows());
        size_t chunk = std::min(limit, static_cast<size_t>(std::max(1u, model.submission_rows() / rows)));
        if (packed)
        {
            // Copies and alternate shapes may replace the prompt layout.
            // The loader's single-row layout stays fixed across graph growth.
            const bool decode = rows == 1 && logits_rows == 1 && model.gpu_head->d->loaded == &model && layouts.decode.bytes;
            auto& plan = decode ? layouts.decode : layouts.prefill;
            if (plan.rows != rows || plan.logits_rows != logits_rows)
                plan.create(model, rows, logits_rows);

            if (plan.bytes && !plan.bind(fixed, model.gpu_head->context()->blob_allocator(), input.bytes().size()))
                chunk = 1;
        }

        return chunk;
    }

    Recording& acquire(const std::shared_ptr<GpuSegment_vulkan::Implementation>& target,
                       const ncnn::VkMat& input, VkWorkspace* scratch, size_t layer)
    {
        work = {slots.data(), work.size() + 1};
        auto& current = work.back();
        current.target = target;
        current.input = input;
        current.dense_workspace.submission = scratch;
        if (scratch) scratch->set_layer(layer);
        return current;
    }

    void retire() noexcept
    {
        for (auto& pending : work) pending.retire();
        work = {};
    }
};

bool GpuSegment_vulkan::prepare_resident(const CompiledModel& model, VkWorkspacePlans&& layouts)
{
    // The model is still private to the loader. No command owns the slices.
    auto& pool = d->resident_workspace;
    pool.reset(new Implementation::ResidentWorkspace);
    if (!pool->prepare(model, model.resident_bank_layers)) return false;
    pool->layouts = std::move(layouts);
    d->loaded = &model;
    return true;
}

uint64_t GpuSegment_vulkan::decode_bytes(const CompiledModel& model) const noexcept
{
    return d->loaded == &model ? d->resident_workspace->layouts.decode.bytes : 0;
}

GpuSegment_vulkan::Implementation::Implementation()
{
}

GpuSegment_vulkan::Implementation::~Implementation()
{
    if (!resident_workspace) return;
    Mutex& lock = context->command_mutex();
    lock.lock();
    resident_workspace.reset();
    lock.unlock();
}

GpuSegmentContinuation_vulkan::GpuSegmentContinuation_vulkan(const std::shared_ptr<VulkanContext>& context)
    : owner(context), d(new Implementation)
{
}

GpuSegmentContinuation_vulkan::~GpuSegmentContinuation_vulkan()
{
    abort();
    // Keep pipeline owners alive until the allocator lock is released.
    const auto target = d->target;
    const auto layer = d->previous.layer;
    Mutex& lock = owner->command_mutex();
    lock.lock();
    d.reset();
    lock.unlock();
}

const std::shared_ptr<VulkanContext>& GpuSegmentContinuation_vulkan::context() const noexcept
{
    return owner;
}

void GpuSegmentContinuation_vulkan::mark_submit_attempted() noexcept
{
    if (status == Recorded) status = Submitted;
}

bool GpuSegmentContinuation_vulkan::mark_completed() noexcept
{
    if (status != Submitted) return false;
    status = Completed;
    return true;
}

void GpuSegmentContinuation_vulkan::abort() noexcept
{
    if (!d->target || status == Failed) return;
    if (status == Submitted || status == Completed) d->abort_caches();
    status = Failed;
}

bool GpuSegmentContinuation_vulkan::record(const ncnn::VkMat& combined, ncnn::VkCompute& command, const ncnn::Option& option)
{
    if (status != Ready || !d->previous.layer || d->previous.combined || combined.empty() || activation_variant(option) != 0)
        return false;
    status = d->record_work(command, &combined) ? Recorded : Failed;
    return status == Recorded;
}

void GpuSegmentWorkspace_vulkan::reset()
{
    // Discard failed recordings. A successful fence already retired its views.
    if (recording && recording->d->target)
        recording.reset();
    auto& current = d->current;
    if (!current.layer) return;
    if (current.normalized.use_count() == 1)
        *current.normalized = DeviceTensor_vulkan();
    else
        current.normalized.reset();
    current.residual.release();
    current.combined.reset();
    current.dense_ready = false;
    current.layer.reset();
}

GpuSegmentContinuation_vulkan& GpuSegment_vulkan::begin(GpuSegmentWorkspace_vulkan& workspace,
                                                        const std::shared_ptr<Implementation>& target)
{
    // A submitted wave may still own the old transaction on an error path.
    auto& recording = workspace.recording;
    if (recording.use_count() != 1 || recording->d->target || recording->owner != target->context)
        recording = std::make_shared<GpuSegmentContinuation_vulkan>(target->context);
    recording->status = GpuSegmentContinuation_vulkan::Ready;
    auto& work = *recording->d;
    work.target = target;
    work.previous = workspace.d->current;
    return *recording;
}

std::shared_ptr<GpuSegmentContinuation_vulkan> GpuSegment_vulkan::prepare_continuation(Span<const uint64_t> positions,
                                                                                       Span<LayerCache* const> caches,
                                                                                       const ExpertDispatchOptions& options,
                                                                                       GpuSegmentWorkspace_vulkan& workspace,
                                                                                       std::string& error) const
{
    const auto& current = workspace.d->current;
    if (d->head || !workspace.active() || current.combined || current.layer->context != d->context
        || positions.empty() || positions.size() != caches.size() || positions.size() != static_cast<size_t>(current.residual.h))
    {
        error = "invalid Vulkan continuation inputs";
        return {};
    }

    auto& work = *begin(workspace, d).d;
    work.row_positions = positions;
    work.row_caches = caches;
    work.options = options;
    return workspace.recording;
}

std::shared_ptr<GpuSegmentContinuation_vulkan> GpuSegment_vulkan::prepare_head_continuation(bool produce_logits, bool last_row_only,
                                                                                            GpuSegmentWorkspace_vulkan& workspace,
                                                                                            std::string& error) const
{
    const auto& current = workspace.d->current;
    if (!d->head || !workspace.active() || current.combined || current.layer->context != d->context)
    {
        error = "invalid Vulkan head continuation inputs";
        return {};
    }

    auto& work = *begin(workspace, d).d;
    if (produce_logits && !work.prepare_logits(*workspace.d, last_row_only ? 1 : work.previous.residual.h, error))
        return {};
    return workspace.recording;
}

bool GpuSegmentContinuation_vulkan::publish(ExpertDispatchPlan& routes, GpuSegmentWorkspace_vulkan& workspace, std::string& error)
{
    return run(workspace, &routes, nullptr, error, false);
}

bool GpuSegmentContinuation_vulkan::publish_head(ActivationBuffer& logits, GpuSegmentWorkspace_vulkan& workspace, std::string& error)
{
    return run(workspace, nullptr, &logits, error, false);
}

bool GpuSegmentContinuation_vulkan::run(GpuSegmentWorkspace_vulkan& workspace, ExpertDispatchPlan* routes,
                                        ActivationBuffer* output, std::string& error, bool standalone)
{
    VkTransferLease lease;
    if (standalone)
        lease = owner->acquire_transfer_slot();
    else if (status != Completed || !d->target || d->target->head != (output != nullptr)
             || workspace.recording.get() != this || !d->same_workspace(workspace.d->current))
    {
        error = d->error.empty() ? "Vulkan continuation is not publishable" : d->error;
        return false;
    }

    const bool download = output && !d->target->head;
    Mutex& lock = owner->command_mutex();
    lock.lock();
    bool ok = !standalone;
    try
    {
        VulkanStatistics totals;
        if (standalone) ok = d->submit(lease.slot(), download, error);
        if (ok && routes)
        {
            ok = d->publish_layer(*routes, next_routes, workspace, totals);
            if (!ok)
            {
                d->abort_caches();
                status = Failed;
                error = d->error;
            }
        }
        else if (ok && download)
        {
            output->reset(d->input.h, d->input.w, false);
            ok = copy_staging_to_cpu_batch(lease.slot().download, *output);
            if (!ok) error = "cannot read materialized Vulkan hidden";
        }
        else if (ok && !d->logits_staging.empty())
            output->swap(d->pending_logits);

        if (ok)
        {
            if (output) d->commit(0, totals);
            auto& counters = owner->runtime_state();
            counters.record_layers(totals);
            counters.batch_uploads += !d->previous.layer;
            counters.batch_downloads += routes || download || !d->logits_staging.empty();
            counters.compute_submissions += standalone;
            ++counters.resident_graph_submissions;
            d->retire();
            if (output) workspace.reset();
        }
    }
    catch (...)
    {
        if (standalone && !ok) (void)lease.slot().command->reset();
        if (ok && d->target) d->abort_caches();
        status = Failed;
        lock.unlock();
        throw;
    }
    lock.unlock();
    return ok;
}

bool GpuSegment_vulkan::forward_resident(const CompiledModel& model, const ActivationBuffer& initial_hidden,
                                         Span<const uint64_t> positions, Span<LayerCache* const> caches,
                                         Span<const ExpertDispatchOptions> options,
                                         bool produce_logits, bool last_row_only, ActivationBuffer& logits, std::string& error,
                                         GpuSegmentWorkspace_vulkan* workspace, uint32_t layer_limit, uint64_t reserve)
{
    const size_t layers = model.net.layer_plans.size();
    const size_t rows = initial_hidden.rows();
    const size_t sessions = positions.size();
    const size_t limit = layer_limit == 0 ? layers : std::min(layers, static_cast<size_t>(layer_limit));
    if (layers == 0 || rows == 0 || rows > static_cast<size_t>(std::numeric_limits<int>::max())
        || (sessions != 1 && sessions != rows) || limit > SIZE_MAX / sessions || caches.size() != limit * sessions
        || (sessions == 1 && positions.front() > UINT64_MAX - rows)
        || (!options.empty() && options.size() != limit)
        || (!model.gpu_expert_banks.empty() && model.gpu_expert_banks.size() != layers)
        || !model.resident_submission_rows || !model.gpu_head || model.gpu_segments.size() < limit
        || (limit < layers && produce_logits)
        || initial_hidden.dtype() != DType::Float32 || initial_hidden.columns() != model.descriptor.hidden_size)
    {
        error = "invalid resident graph chain inputs";
        return false;
    }

    for (LayerCache* cache : caches)
    {
        if (!cache || cache->vulkan_attention_state_unknown)
        {
            error = "invalid resident graph chain inputs";
            return false;
        }
        cache->reserved_tokens = std::max(cache->reserved_tokens, reserve);
    }

    const auto& context = model.gpu_head->context();
    Optional<GpuSegmentWorkspace_vulkan> local_workspace;
    if (!workspace) local_workspace.emplace();
    auto& output_workspace = workspace ? *workspace : *local_workspace;
    output_workspace.d->submission = {};
    const uint32_t logits_rows = produce_logits ? static_cast<uint32_t>(last_row_only ? 1 : rows) : 0;

    auto& pool = model.gpu_head->d->resident_workspace;
    size_t first = 0;
    size_t issued = 0;
    const auto fail = [&](const std::string& reason) {
        error = reason;
        return false;
    };
    const auto run = [&]() -> bool {
        if (!pool) pool.reset(new Implementation::ResidentWorkspace);
        if (!pool->prepare(model, limit))
            return fail("incompatible resident graph segment or Expert bank");

        const double head_work = pool->head_work_per_row * logits_rows;
        double total_work = head_work + rows * pool->work_per_row;
        const size_t bank_end = pool->layer_work.back().bank_end;
        if (bank_end && (options.empty() || model.gpu_expert_banks.empty()))
            return fail("missing resident Expert bank or options");
        for (size_t layer = 0; layer < bank_end; ++layer)
        {
            const auto& cost = pool->layer_work[layer];
            if (!cost.expert_count) continue;
            const uint32_t routes = options[layer].top_k;
            if (options[layer].expert_count != cost.expert_count || !routes || routes > cost.expert_count)
                return fail("resident graph chain has incompatible routing metadata");
            total_work += rows * cost.route_per_row * routes;
        }

        const bool packed = !bank_end && sessions == 1 && limit == layers
                            && has_flag(model.opt.optimization_flags, OptimizationVulkanPackedSubmission);
        const size_t chunk = pool->bind(model, initial_hidden, logits_rows, limit, packed);
        auto& usage = pool->fixed.usage;
        VkWorkspace* scratch = usage.bound_bytes ? &pool->fixed : nullptr;
        const bool split = !scratch && usage.planned_bytes;

        // Below the minimum budget the context length cannot change the split.
        const double min_work = 8e6;
        double divisor = 4.0;
        if (total_work > divisor * min_work && context->device()->info.type() == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
        {
            const uint64_t context_tokens = caches.front()->token_count;
            const double scaled = static_cast<double>(context_tokens) / 64.0;
            if (context_tokens < 2048)
                divisor = 64.0;
            else if (context_tokens < 8192)
                divisor = clamp_f64(scaled, 256.0, 512.0);
            else
                divisor = clamp_f64(scaled, 512.0, 1024.0);
        }

        double budget = clamp_f64(total_work / divisor, min_work, 200e9);
        const double ceiling = std::min(8.0 * budget, 200e9);

        // Drain the queue before releasing any operand, including on exceptions.
        ncnn::VkMat hidden;
        VkComputeBatch batches(*context);
        const auto submit = [&](bool wait) {
            ++issued;
            if (batches.submit() != 0) return fail("resident graph submit failed");
            budget = std::min(2.0 * budget, ceiling);
            return !wait || batches.reset() == 0 || fail("resident graph fence wait failed");
        };

        for (; first < limit; first += chunk)
        {
            issued = 0;
            const size_t end = std::min(limit, first + chunk);
            const bool routed = pool->layer_work[end - 1].bank_end > first;
            auto& validation = pool->validation;
            const uint32_t zero = 0;
            if (routed && !fill_staging_values(&zero, 1, sizeof(zero), validation, context->staging_allocator()))
                return fail("cannot initialize resident Expert bank validation");

            // The leased queue and live VkMat bindings span chunk fences.
            // Preserve ncnn's producer stages for the next consumer.
            auto* cmd = batches.next();
            if (!cmd) return fail("cannot acquire ordered resident graph command");
            double work = 0;
            const auto stage = [&](double cost, bool wait) {
                // A workspace handoff always waits, even for a small stage.
                if (wait || (work >= min_work && work + cost >= budget))
                {
                    if (!submit(wait)) return false;
                    cmd = batches.next();
                    if (!cmd) return fail("cannot acquire next resident graph command");
                    work = 0;
                }
                work += cost;
                return true;
            };

            for (size_t layer = first; layer < end; ++layer)
            {
                const auto& cost = pool->layer_work[layer];
                if (!stage(rows * cost.attention_per_row, false)) return false;
                auto& current = pool->acquire(model.gpu_segments[layer]->d, hidden, scratch, layer);
                const auto& target = *current.target;
                double ffn = cost.ffn_per_row;
                if (!target.dense)
                {
                    current.options = options[layer];
                    ffn += cost.route_per_row * current.options.top_k;
                }
                current.initial_hidden = &initial_hidden;
                if (!current.record_layer(*cmd, positions, {caches.data() + layer * sessions, sessions}, rows))
                    return fail(current.error);

                if (!stage(rows * ffn, split)) return false;
                if (split)
                {
                    ++usage.fallback_fences;
                    hidden.release();
                    current.release_attention();
                }
                if (target.dense)
                {
                    if (!current.record_dense(*cmd, &current.dense_workspace)) return fail(current.error);
                    hidden = current.output;
                    continue;
                }

                if (target.shared && !target.shared->record(current.normalized, current.output, *cmd, current.storage, current.ffn_statistics))
                    return fail("cannot record resident shared Expert");
                const uint32_t count = model.gpu_expert_banks[layer]->record(current.normalized, current.router_work.selected,
                                                                             current.options.top_k, hidden, validation, *cmd, current.storage,
                                                                             target.shared ? &current.output : nullptr, &current.residual);
                if (!count)
                    return fail("cannot record resident indexed Expert bank");
                current.ffn_statistics.dispatches += count;
            }

            const bool download = end == limit && produce_logits;
            if (download)
            {
                if (head_work >= min_work && !stage(head_work, false)) return false;
                auto& head = pool->acquire(model.gpu_head->d, hidden, scratch, layers);
                if (!head.prepare_logits(*output_workspace.d, logits_rows, head.error)
                    || !head.record_head(*cmd, scratch))
                    return fail(head.error);
            }

            // The validation word already lives in mapped staging. Read it
            // only after the last writer and the batch fence have completed.
            if (routed) cmd->record_host_read(validation);
            if (!submit(true)) return false;
            if (routed)
            {
                if (validation.allocator->invalidate(validation.data) != 0)
                    return fail("cannot read resident Expert bank validation");
                if (*static_cast<const uint32_t*>(validation.mapped_ptr()))
                    return fail("resident Expert bank rejected invalid GPU routing data");
            }

            VulkanStatistics totals;
            for (auto& pending : pool->work)
            {
                const auto& target = *pending.target;
                if (const char* reason = pending.commit(target.head ? 0 : (target.dense ? 1 : 3), totals))
                    return fail(reason);
            }
            auto& counters = context->runtime_state();
            counters.record_layers(totals);
            counters.compute_submissions += issued;
            counters.resident_graph_submissions += issued;
            counters.batch_uploads += first == 0;
            counters.batch_downloads += download;
            if (download) logits.swap(pool->work.back().pending_logits);
            pool->retire();
        }

        if (limit < layers)
        {
            if (hidden.empty() || hidden.dims != 2 || hidden.elempack != 1 || hidden.elemsize != sizeof(float))
                return fail("cannot publish resident graph prefix hidden");
            auto& current = output_workspace.d->current;
            current.layer = model.gpu_segments[limit - 1]->d;
            current.residual = hidden;
            current.dense_ready = true;
        }
        if (!produce_logits) logits.clear();
        output_workspace.d->submission = usage;
        return true;
    };

    Mutex& lock = context->command_mutex();
    const auto finish = [&](bool ok) noexcept {
        if (pool)
        {
            if (!ok)
            {
                if (issued)
                {
                    for (auto& pending : pool->work) pending.abort_caches();
                }
                // Earlier chunks may have advanced in-place caches already.
                if (first || issued)
                {
                    for (auto* cache : caches) cache->vulkan_attention_state_unknown = true;
                }
                pool->retire();
            }
            pool->fixed.clear();
        }
        lock.unlock();
        return ok;
    };

    lock.lock();
    try
    {
        return finish(run());
    }
    catch (...)
    {
        // A failed allocation may have left a partially built layout.
        if (pool) pool->owner = nullptr;
        finish(false);
        throw;
    }
}

bool GpuSegment_vulkan::forward(const ActivationBuffer& initial_hidden, Span<const uint64_t> positions,
                                Span<LayerCache* const> caches, const ExpertDispatchOptions& options,
                                ExpertDispatchPlan& routes, GpuSegmentWorkspace_vulkan& workspace, std::string& error) const
{
    const auto& previous = workspace.d->current.layer;
    if (d->head || !d->context || positions.empty() || positions.size() != caches.size()
        || positions.size() > static_cast<size_t>(std::numeric_limits<int>::max())
        || (previous && previous->context != d->context)
        || (!previous
            && (initial_hidden.dtype() != DType::Float32 || initial_hidden.rows() != positions.size() || initial_hidden.columns() != d->hidden)))
    {
        error = "invalid Vulkan segment inputs";
        return false;
    }

    auto& pending = begin(workspace, d);
    auto& work = *pending.d;
    work.row_positions = positions;
    work.row_caches = caches;
    work.options = options;
    work.initial_hidden = &initial_hidden;
    return pending.run(workspace, &routes, nullptr, error, true);
}

bool GpuSegment_vulkan::defer_combine(std::shared_ptr<const DeviceTensor_vulkan> combined, GpuSegmentWorkspace_vulkan& workspace)
{
    auto& current = workspace.d->current;
    if (!workspace.active() || current.combined || !combined || combined->empty() || !combined->value()
        || combined->context() != current.layer->context || combined->rows() != static_cast<size_t>(current.residual.h)
        || combined->columns() != static_cast<uint32_t>(current.residual.w))
        return false;

    current.combined = std::move(combined);
    return true;
}

bool GpuSegment_vulkan::materialize_hidden(GpuSegmentWorkspace_vulkan& workspace, ActivationBuffer& hidden, std::string& error)
{
    auto& current = workspace.d->current;
    if (!workspace.active())
    {
        error = "no resident Vulkan hidden at CPU boundary";
        return false;
    }

    return begin(workspace, current.layer).run(workspace, nullptr, &hidden, error, true);
}

bool GpuSegment_vulkan::finish(bool produce_logits, bool last_row_only, ActivationBuffer& logits,
                               GpuSegmentWorkspace_vulkan& workspace, std::string& error) const
{
    if (!d->head || !workspace.active() || workspace.d->current.layer->context != d->context)
    {
        error = "Vulkan head has no compatible resident segment";
        return false;
    }

    auto& pending = begin(workspace, d);
    auto& work = *pending.d;
    if (produce_logits && !work.prepare_logits(*workspace.d, last_row_only ? 1 : work.previous.residual.h, error))
        return false;
    return pending.run(workspace, nullptr, &logits, error, true);
}

} // namespace moe
} // namespace ncnn
