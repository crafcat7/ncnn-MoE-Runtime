#include "backends/vulkan/net/residual_layer.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/expert/bank.h"
#include "backends/vulkan/expert/shared_ffn.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/gatedresidual_vulkan.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/layer/router_vulkan.h"
#include "backends/vulkan/linear/dense_projection.h"
#include "backends/vulkan/net/workspaceplan.h"
#include "graph/compiledmodel.h"
#include "kernels/bfloat16.h"
#include "kernels/float8.h"
#include "kernels/mxfp4.h"
#include "kernels/qnk.h"
#include "kernels/statecache.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <command.h>
#include <gpu.h>
#include <pipeline.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class PleState_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    ncnn::Option opt;
    ncnn::VkMat convolution;
    uint32_t slot = 0;
    bool valid = true;
    bool tx_active = false;
    bool tx_initial_recorded = false;
    uint32_t tx_initial_slot = 0;
    size_t tx_expected_rows = 0;
    size_t tx_recorded_rows = 0;
    ncnn::VkMat tx_initial;
    std::vector<ncnn::VkMat> tx_rows;
    std::vector<uint32_t> tx_slots;

    bool allocate_snapshot_storage(ncnn::VkMat& target, int width, size_t elemsize) noexcept
    {
        if (!context || !context->blob_allocator() || width <= 0)
            return false;
        target.create(width, elemsize, context->blob_allocator());
        return !target.empty();
    }

    bool begin_transaction_locked(size_t expected_rows, bool capture_initial) noexcept
    {
        if (!valid || !context || tx_active)
            return false;
        tx_initial_recorded = false;
        tx_initial_slot = slot;
        tx_expected_rows = expected_rows;
        tx_recorded_rows = 0;
        tx_initial.release();
        tx_rows.clear();
        tx_slots.clear();
        if (capture_initial && expected_rows > 0 && !convolution.empty())
        {
            if (!allocate_snapshot_storage(tx_initial, convolution.w, convolution.elemsize))
                return false;
            ncnn::VkCompute cmd(context->device());
            rearm_read(convolution);
            cmd.record_clone(convolution, tx_initial, opt);
            if (submit_wait(cmd, context->device()) != 0)
            {
                tx_initial.release();
                return false;
            }
            tx_initial_recorded = true;
        }
        try
        {
            const size_t snapshot_count = expected_rows > 1 ? expected_rows - 1 : 0;
            tx_rows.resize(snapshot_count);
            tx_slots.resize(snapshot_count, 0);
        }
        catch (...)
        {
            tx_initial.release();
            tx_rows.clear();
            tx_slots.clear();
            return false;
        }
        tx_active = true;
        return true;
    }

    bool record_row_locked(ncnn::VkCompute& cmd, size_t row_count, uint32_t next_slot) noexcept
    {
        if (!tx_active || row_count == 0)
            return true;
        const size_t target_index = tx_recorded_rows + row_count - 1;
        if (row_count == 1 && target_index < tx_rows.size())
        {
            if (convolution.empty() || !allocate_snapshot_storage(tx_rows[target_index], convolution.w, convolution.elemsize))
                return false;
            rearm_read(convolution);
            cmd.record_clone(convolution, tx_rows[target_index], opt);
            tx_slots[target_index] = next_slot;
        }
        return true;
    }

    // Verification window: rows are recorded one at a time, so the snapshot
    // index advances while recording instead of at publication.
    bool record_window_row_locked(ncnn::VkCompute& cmd, uint32_t next_slot) noexcept
    {
        if (!tx_active)
            return true;
        const size_t index = tx_recorded_rows;
        if (index < tx_rows.size())
        {
            if (convolution.empty() || !allocate_snapshot_storage(tx_rows[index], convolution.w, convolution.elemsize))
                return false;
            rearm_read(convolution);
            cmd.record_clone(convolution, tx_rows[index], opt);
            tx_slots[index] = next_slot;
        }
        ++tx_recorded_rows;
        return true;
    }

    // A window may have created the PLE state itself (no state existed when the
    // transaction began); capture its ring before the first row write so an abort
    // can restore the pre-window state.
    bool capture_window_initial_locked(ncnn::VkCompute& cmd) noexcept
    {
        if (!tx_active || tx_initial_recorded || tx_expected_rows == 0)
            return true;
        if (convolution.empty())
            return true;
        if (!allocate_snapshot_storage(tx_initial, convolution.w, convolution.elemsize))
            return false;
        rearm_read(convolution);
        cmd.record_clone(convolution, tx_initial, opt);
        tx_initial_recorded = true;
        return true;
    }
};

PleState_vulkan::PleState_vulkan()
    : d(new Implementation)
{
}

PleState_vulkan::~PleState_vulkan()
{
    if (d->context)
    {
        Mutex& command_mutex = d->context->command_mutex();
        command_mutex.lock();
        d->convolution.release();
        d->tx_initial.release();
        d->tx_rows.clear();
        command_mutex.unlock();
    }
}

uint64_t PleState_vulkan::allocated_bytes() const noexcept
{
    uint64_t bytes = d->convolution.empty() ? 0 : d->convolution.total() * d->convolution.elemsize;
    if (!d->tx_initial.empty())
        bytes += d->tx_initial.total() * d->tx_initial.elemsize;
    for (const ncnn::VkMat& snapshot : d->tx_rows)
    {
        if (!snapshot.empty())
            bytes += snapshot.total() * snapshot.elemsize;
    }
    return bytes;
}

bool PleState_vulkan::begin_transaction(size_t expected_rows) noexcept
{
    if (!d->context)
        return false;
    Mutex& command_mutex = d->context->command_mutex();
    command_mutex.lock();
    const bool ok = d->begin_transaction_locked(expected_rows, true);
    command_mutex.unlock();
    return ok;
}

bool PleState_vulkan::prepare_transaction_finish(size_t committed_rows, size_t recorded_rows) noexcept
{
    if (!d->context || !d->tx_active
        || recorded_rows != d->tx_recorded_rows
        || committed_rows > recorded_rows
        || !d->valid)
    {
        return false;
    }
    if (committed_rows == recorded_rows)
        return true;
    if (committed_rows == 0)
    {
        if (!d->tx_initial_recorded)
        {
            d->slot = d->tx_initial_slot;
            return true;
        }
        Mutex& command_mutex = d->context->command_mutex();
        command_mutex.lock();
        ncnn::VkCompute cmd(d->context->device());
        rearm_read(d->tx_initial);
        cmd.record_clone(d->tx_initial, d->convolution, d->opt);
        const int wait_ret = submit_wait(cmd, d->context->device());
        command_mutex.unlock();
        if (wait_ret != 0)
            return false;
        d->slot = d->tx_initial_slot;
        return true;
    }
    const size_t snapshot_index = committed_rows - 1;
    if (snapshot_index >= d->tx_rows.size() || d->tx_rows[snapshot_index].empty())
        return false;
    Mutex& command_mutex = d->context->command_mutex();
    command_mutex.lock();
    ncnn::VkCompute cmd(d->context->device());
    rearm_read(d->tx_rows[snapshot_index]);
    cmd.record_clone(d->tx_rows[snapshot_index], d->convolution, d->opt);
    const int wait_ret = submit_wait(cmd, d->context->device());
    command_mutex.unlock();
    if (wait_ret != 0)
        return false;
    d->slot = d->tx_slots[snapshot_index];
    return true;
}

void PleState_vulkan::complete_transaction() noexcept
{
    if (d->context)
    {
        Mutex& command_mutex = d->context->command_mutex();
        command_mutex.lock();
        d->tx_initial.release();
        d->tx_rows.clear();
        command_mutex.unlock();
    }
    d->tx_slots.clear();
    d->tx_active = false;
    d->tx_initial_recorded = false;
    d->tx_expected_rows = 0;
    d->tx_recorded_rows = 0;
}

class GatedResidualWorkspace_vulkan::Implementation
{
public:
    std::shared_ptr<const DeviceTensor_vulkan> normalized;
    std::shared_ptr<const DeviceTensor_vulkan> shared;
    ncnn::VkMat combined;
    ncnn::VkMat validation;
    ActivationBuffer normalized_host;

    std::shared_ptr<VulkanContext> context;
    std::shared_ptr<GatedResidual_vulkan> post;
    std::shared_ptr<MoeCombine_vulkan> combiner;
    std::shared_ptr<MoeCombinePending_vulkan> pending;
    uint64_t pending_dispatches = 0;
    ActivationBuffer packed;
    std::vector<int32_t> history;
    ncnn::VkMat residual;
    ncnn::VkMat injection;
    std::vector<VkWorkspacePlan> plans[2];
    Span<VkWorkspacePlan> layer_plans;
    VkWorkspaceUsage usage;

    struct WorkSlot
    {
        VkWorkspace fixed;
        RecurrentWork_vulkan delta;
        QsaAttentionWork_vulkan qsa;
        RouterWorkspace_vulkan router;
        std::vector<ncnn::VkMat> buffers;

        void clear() noexcept
        {
            delta.reset();
            qsa.reset();
            router.clear();
            buffers.clear();
            fixed.clear();
        }
    };

    WorkSlot slots[2];
    uint32_t active_slot = 0;
    VkTransferLease inflight_lease;

    bool wait_inflight()
    {
        if (!inflight_lease.valid())
            return true;
        const int ret = wait_cmd(*inflight_lease.slot().command, context->device());
        inflight_lease.release();
        slots[active_slot ^ 1u].clear();
        return ret == 0;
    }

    bool record_hidden(ncnn::VkMat& result,
                       ncnn::VkCompute& cmd,
                       std::vector<ncnn::VkMat>& storage,
                       uint64_t& uploads,
                       ncnn::VkMat& normalized,
                       const GatedResidual_vulkan* next = nullptr)
    {
        if (!post)
            return false;

        ncnn::VkMat branch = combined;
        if (branch.empty())
        {
            if (!pending || !combiner || !combiner->record(*pending, branch, cmd, storage, uploads))
                return false;
        }
        else
        {
            rearm_read(branch);
        }
        rearm_read(residual);
        rearm_read(injection);
        // The next command may outlive these workspace fields.
        storage.push_back(branch);
        storage.push_back(residual);
        storage.push_back(injection);
        return post->record_post(branch, residual, injection, result, cmd, next, normalized);
    }

    void clear()
    {
        pending_dispatches = 0;
        normalized.reset();
        shared.reset();
        combined.release();
        normalized_host.clear();
        pending.reset();
        residual.release();
        injection.release();
        packed.clear();
        history.clear();
    }
};

GatedResidualWorkspace_vulkan::GatedResidualWorkspace_vulkan()
    : d(new Implementation)
{
}

GatedResidualWorkspace_vulkan::~GatedResidualWorkspace_vulkan()
{
    reset();
}

void GatedResidualWorkspace_vulkan::reset()
{
    // Retain operator owners past command_mutex() so their deleters do not re-enter it.
    const auto context = d->context;
    const auto post = d->post;
    const auto combiner = d->combiner;
    if (context)
    {
        Mutex& command_mutex = context->command_mutex();
        command_mutex.lock();
        (void)d->wait_inflight();
        d->slots[d->active_slot].clear();
        d->validation.release();
        d->clear();
        command_mutex.unlock();
    }
    d->active_slot = 0;
    d->layer_plans = {};
    d->post.reset();
    d->combiner.reset();
    d->context.reset();
}

constexpr uint32_t GatedResidualWorkspace_vulkan::direct_bank_rows;

void GatedResidualWorkspace_vulkan::prepare(const CompiledModel& model, uint32_t rows)
{
    d->usage = {};
    d->layer_plans = {};
    if (model.gpu_expert_banks.empty() || !has_flag(model.opt.optimization_flags, OptimizationVulkanPackedSubmission))
        return;
    // Each session owns its descriptor headers. reset() has drained both
    // slots before a shape change can replace the cached plans.
    auto& plans = d->plans[rows > 1];
    if (plans.empty() || plans.front().rows != rows)
        VkWorkspacePlan::create_moe(model, rows, plans);
    d->layer_plans = plans;
}

VkWorkspaceUsage GatedResidualWorkspace_vulkan::submission_usage() const noexcept
{
    return d->usage;
}

bool GatedResidualWorkspace_vulkan::active() const noexcept
{
    return d->context && d->post && !d->residual.empty();
}

const std::shared_ptr<const DeviceTensor_vulkan>& GatedResidualWorkspace_vulkan::device_input() const noexcept
{
    return d->normalized;
}

bool GatedResidualWorkspace_vulkan::combined() const noexcept
{
    return !d->combined.empty();
}

const std::shared_ptr<const DeviceTensor_vulkan>& GatedResidualWorkspace_vulkan::device_shared() const noexcept
{
    return d->shared;
}

const ActivationBuffer& GatedResidualWorkspace_vulkan::host_input() const noexcept
{
    return d->normalized_host;
}

class GatedResidualLayer_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> context;
    ncnn::Option opt;
    const WeightStore* weights = nullptr;
    uint32_t layer_id = 0;
    PleBlockPlan ple;
    uint32_t hidden = 0;
    uint32_t copies = 0;
    float epsilon = 0.0f;
    float offset = 0.0f;
    std::shared_ptr<GatedResidual_vulkan> attention_hyper;
    std::shared_ptr<GatedResidual_vulkan> ffn_hyper;
    std::shared_ptr<GatedDeltaNet_vulkan> delta;
    std::shared_ptr<QsaAttention_vulkan> qsa;
    std::shared_ptr<Router_vulkan> router;
    std::shared_ptr<SharedFfn_vulkan> shared_ffn;
    bool async_decode = false;
    bool packed = false;
    std::shared_ptr<MoeCombine_vulkan> combiner;
    // PLE key/value projections select the FP8 or Qn_K operator per weight, so a
    // shard may serve FP8 tables next to a Qn_K/BF16 projection.
    DenseProjection ple_key;
    DenseProjection ple_value;
    // The chain head adopts the shared LM-head operator: the FP8 macro operator
    // for blockwise FP8 vocabulary matrices, the BF16-expanded macro operator
    // for INT8 ones, and the Qn_K projection otherwise.
    DenseProjection lm_head;
    std::shared_ptr<RmsNorm_vulkan> final_norm;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    bool ple_uses_iq = false;
    ncnn::VkMat key_norm;
    ncnn::VkMat query_norm;
    ncnn::VkMat conv_norm;
    ncnn::VkMat convolution_weight;
};

GatedResidualLayer_vulkan::GatedResidualLayer_vulkan()
    : d(new Implementation)
{
}

GatedResidualLayer_vulkan::~GatedResidualLayer_vulkan()
{
    if (d->context)
    {
        Mutex& command_mutex = d->context->command_mutex();
        command_mutex.lock();
        d->key_norm.release();
        d->query_norm.release();
        d->conv_norm.release();
        d->convolution_weight.release();
        command_mutex.unlock();
    }
}

std::shared_ptr<GatedResidualLayer_vulkan> GatedResidualLayer_vulkan::create(const CompiledModel& model, const CompiledLayerPlan& layer)
{
    auto result = std::shared_ptr<GatedResidualLayer_vulkan>(new GatedResidualLayer_vulkan);
    auto& impl = *result->d;
    impl.weights = &model.weights;
    impl.layer_id = layer.layer_id;
    impl.ple = layer.ple;
    impl.hidden = model.descriptor.hidden_size;
    impl.copies = model.descriptor.hyper_connection_multiplier;
    impl.epsilon = model.descriptor.norm_epsilon;
    impl.offset = model.descriptor.norm_weight_offset;
    impl.attention_hyper = GatedResidual_vulkan::create(model.weights, layer.attention_gated_residual,
                                                        model.descriptor, layer.vulkan_device_index,
                                                        model.vulkan_runtime, model.opt.optimization_flags);
    impl.ffn_hyper = GatedResidual_vulkan::create(model.weights, layer.ffn_gated_residual,
                                                  model.descriptor, layer.vulkan_device_index,
                                                  model.vulkan_runtime, model.opt.optimization_flags);
    if (!impl.attention_hyper || !impl.ffn_hyper)
        return {};

    impl.context = impl.attention_hyper->context();
    impl.opt = impl.attention_hyper->option();
    impl.packed = has_flag(model.opt.optimization_flags, OptimizationVulkanPackedSubmission);
    // Overlap recording only when both transfer slots belong to one session
    // and successive submissions use the same compute queue.
    impl.async_decode = model.opt.num_concurrent_sessions <= 1 && !impl.ple.enabled()
                        && impl.context->device()->info.compute_queue_count() == 1;
    if (layer.attention.kind == AttentionKind::GatedDeltaNet)
        impl.delta = model.operators.at(layer.attention.gated_delta_vulkan_operator).gated_delta;
    else
        impl.qsa = model.operators.at(layer.attention.vulkan_attention_operator).qsa_attention;

    impl.combiner = MoeCombine_vulkan::create(impl.context);
    if (layer.moe.has_shared_expert)
        impl.shared_ffn = SharedFfn_vulkan::create(model, layer.moe);
    const TensorData* shared_gate_weight = nullptr;
    if (impl.shared_ffn && impl.shared_ffn->has_router_gate()
        && layer.moe.shared_expert_gate_weight != invalid_tensor_handle)
        shared_gate_weight = &model.weights.at(layer.moe.shared_expert_gate_weight);
    impl.router = Router_vulkan::create(model.weights.at(layer.moe.router_weight),
                                        layer.moe.router_bias == invalid_tensor_handle ? nullptr : &model.weights.at(layer.moe.router_bias),
                                        layer.moe.router_selection_bias == invalid_tensor_handle ? nullptr : &model.weights.at(layer.moe.router_selection_bias),
                                        layer.vulkan_device_index, model.vulkan_runtime, model.opt.optimization_flags,
                                        shared_gate_weight);
    if (!impl.router || !impl.combiner || (layer.moe.has_shared_expert && !impl.shared_ffn))
        return {};

    if (impl.ple.enabled())
    {
        impl.ple_key = DenseProjection::create(model.weights.at(impl.ple.key_weight), nullptr,
                                               layer.vulkan_device_index, model.vulkan_runtime,
                                               model.opt.optimization_flags);
        impl.ple_value = DenseProjection::create(model.weights.at(impl.ple.value_weight), nullptr,
                                                 layer.vulkan_device_index, model.vulkan_runtime,
                                                 model.opt.optimization_flags);
        if (!impl.ple_key.valid() || !impl.ple_value.valid()
            || impl.ple_key.context() != impl.context || impl.ple_value.context() != impl.context)
        {
            return {};
        }

        uint32_t ple_encoding = 0xffffffffu;
        if (!impl.ple.embedding_shards.empty())
        {
            const TensorData& first = model.weights.at(impl.ple.embedding_shards.front());
            const uint32_t heads = (impl.ple.ngram_size - 1) * impl.ple.heads_per_ngram;
            const uint32_t dim = heads != 0 ? impl.ple.embedding_dimension / heads : 0;
            uint32_t encoding = 0;
            uint32_t stride = 0;
            if (ple_row_encoding(first.dtype, dim, first.quantization_group_size, encoding, stride))
                ple_encoding = encoding;
            impl.ple_uses_iq = qnk_uses_iq_grid(first.dtype);
            if (impl.ple_uses_iq && !impl.context->has_iq_grids())
                return {};
        }

        Mutex& command_mutex = impl.context->command_mutex();
        command_mutex.lock();
        const bool ok = [&]() -> bool {
            impl.pipeline = residual_pipeline(impl.context, impl.opt, ple_encoding);
            if (!impl.pipeline)
                return false;

            ncnn::VkCompute cmd(impl.context->device());
            if (!residual_float_weight(model.weights.at(impl.ple.key_norm_weight), impl.key_norm, cmd, impl.opt)
                || !residual_float_weight(model.weights.at(impl.ple.query_norm_weight), impl.query_norm, cmd, impl.opt)
                || !residual_float_weight(model.weights.at(impl.ple.convolution_norm_weight), impl.conv_norm, cmd, impl.opt)
                || !residual_float_weight(model.weights.at(impl.ple.convolution_weight), impl.convolution_weight, cmd, impl.opt)
                || submit_wait(cmd, impl.context->device()) != 0)
            {
                return false;
            }
            return true;
        }();
        command_mutex.unlock();
        if (!ok)
            return {};
    }

    return result;
}

std::shared_ptr<GatedResidualLayer_vulkan> GatedResidualLayer_vulkan::create_head(const CompiledModel& model,
                                                                                  const GatedResidualPlan* head)
{
    const GatedResidualPlan& head_plan = head ? *head : model.gated_residual_head;
    auto result = std::shared_ptr<GatedResidualLayer_vulkan>(new GatedResidualLayer_vulkan);
    auto& impl = *result->d;
    impl.attention_hyper = GatedResidual_vulkan::create(model.weights, head_plan,
                                                        model.descriptor, model.opt.vulkan_device_index,
                                                        model.vulkan_runtime, model.opt.optimization_flags);
    if (!impl.attention_hyper)
        return {};

    impl.context = impl.attention_hyper->context();
    impl.opt = impl.attention_hyper->option();
    const TensorData& lm_head_weight = model.weights.at(model.lm_head_weight);
    const CompiledOperator& head_op = model.operators.at_weight(model.lm_head_weight);
    // The model preparation already stored the LM-head family chosen for this
    // weight, so the chain head adopts that device product instead of creating a
    // second one.
    impl.lm_head = DenseProjection::from_operator(head_op);
    impl.lm_head.linear.reset();
    if (!impl.lm_head.valid())
    {
        if (lm_head_weight.dtype == DType::Int8)
        {
            // INT8 vocabulary matrices run through the BF16-expanded macro
            // operator, which has no dense-projection placeholder.
            impl.lm_head.bfloat16 = Bfloat16Linear_vulkan::create_int8(lm_head_weight, nullptr,
                                                                       model.opt.vulkan_device_index,
                                                                       model.vulkan_runtime,
                                                                       model.opt.optimization_flags);
        }
        else
        {
            impl.lm_head = DenseProjection::create(lm_head_weight, nullptr,
                                                   model.opt.vulkan_device_index,
                                                   model.vulkan_runtime,
                                                   model.opt.optimization_flags);
        }
    }
    if (!impl.lm_head.valid() || impl.lm_head.context() != impl.context)
        return {};

    if (model.descriptor.final_norm == NormType::RmsNorm)
    {
        if (model.final_norm_weight >= model.weights.size())
            return {};
        impl.final_norm = RmsNorm_vulkan::create(model.weights.at(model.final_norm_weight),
                                                 model.descriptor.norm_epsilon,
                                                 model.descriptor.norm_weight_offset,
                                                 impl.context, impl.opt);
        if (!impl.final_norm)
            return {};
    }
    else if (model.descriptor.final_norm != NormType::None)
    {
        return {};
    }

    return result;
}

static size_t ple_row_bytes(DType dtype, uint32_t dimension) noexcept
{
    // FP8 shards are dequantized to BF16 while the selected rows are packed, so
    // the device decodes the same dense BF16 row as every other table. INT4 and
    // INT8 rows carry their scale metadata inline (see ple_row_encoding), so
    // the returned size is only the packed payload.
    switch (dtype)
    {
    case DType::BFloat16: return static_cast<size_t>(dimension) * sizeof(uint16_t);
    case DType::Float32: return static_cast<size_t>(dimension) * sizeof(float);
    case DType::Float8E4M3: return static_cast<size_t>(dimension) * sizeof(uint16_t);
    case DType::Int4: return static_cast<size_t>(dimension + 1) / 2;
    case DType::Int8: return dimension;
    case DType::MxFp4:
        return dimension % 32 == 0 ? static_cast<size_t>(dimension / 32) * 17 : 0;
    default:
        return static_cast<size_t>(qnk_storage_bytes(dtype, 1, dimension));
    }
}

bool ple_row_encoding(DType dtype, uint32_t dimension, uint32_t group_size, uint32_t& encoding, uint32_t& stride)
{
    size_t bytes = ple_row_bytes(dtype, dimension);
    if (dtype == DType::Int4)
    {
        if (group_size == 0 || dimension == 0)
            return false;
        const size_t groups = (static_cast<size_t>(dimension) + group_size - 1) / group_size;
        bytes += groups * 8;
    }
    else if (dtype == DType::Int8)
    {
        if (dimension == 0)
            return false;
        bytes += sizeof(float);
    }
    if (bytes == 0 || bytes > std::numeric_limits<uint32_t>::max() - 3)
        return false;

    stride = static_cast<uint32_t>((bytes + 3) / 4 * 4);
    // Quantization ids consumed by residual_ple.comp mode 7; K-quant entries
    // select native 256-value block decoders, and INT4/INT8 append scale
    // metadata (plus group zero points for INT4) after the packed payload.
    switch (dtype)
    {
    case DType::Float32: encoding = 0; break;
    case DType::Q4_0: encoding = 2; break;
    case DType::Q4_1: encoding = 3; break;
    case DType::Q5_0: encoding = 6; break;
    case DType::Q5_1: encoding = 7; break;
    case DType::Q8_0: encoding = 8; break;
    case DType::Q2K: encoding = 10; break;
    case DType::Q3K: encoding = 11; break;
    case DType::Q4K: encoding = 12; break;
    case DType::Q5K: encoding = 13; break;
    case DType::Q6K: encoding = 14; break;
    case DType::Q8K: encoding = 15; break;
    case DType::IQ4NL: encoding = 20; break;
    case DType::IQ4XS: encoding = 23; break;
    // Extended block families matching the mode-7 decoders in residual_ple.comp.
    case DType::IQ2XXS: encoding = 16; break;
    case DType::IQ2XS: encoding = 17; break;
    case DType::IQ3XXS: encoding = 18; break;
    case DType::IQ1S: encoding = 19; break;
    case DType::IQ3S: encoding = 21; break;
    case DType::IQ2S: encoding = 22; break;
    case DType::IQ1M: encoding = 29; break;
    case DType::TQ1_0: encoding = 34; break;
    case DType::TQ2_0: encoding = 35; break;
    case DType::Q1_0: encoding = 41; break;
    case DType::Q2_0: encoding = 42; break;
    case DType::BFloat16: encoding = 30; break;
    case DType::Float8E4M3: encoding = 30; break;
    case DType::MxFp4: encoding = 39; break;
    case DType::NvFp4: encoding = 40; break;
    case DType::Int4: encoding = 100; break;
    case DType::Int8: encoding = 101; break;
    default: return false;
    }
    return true;
}

static bool ple_rows(const WeightStore& weights,
                     const PleBlockPlan& plan,
                     Span<const uint64_t> shard_ends,
                     Span<const int32_t> tokens,
                     const LayerCache& cache,
                     ActivationBuffer& packed,
                     uint32_t& encoding,
                     uint32_t& stride,
                     std::vector<int32_t>& next_history)
{
    if (cache.ple_token_history.size() > plan.ngram_size - 1)
        return false;

    const uint32_t heads = (plan.ngram_size - 1) * plan.heads_per_ngram;
    const uint32_t dimension = plan.embedding_dimension / heads;
    const auto& first = weights.at(plan.embedding_shards.front());
    const size_t bytes = ple_row_bytes(first.dtype, dimension);
    if (bytes == 0)
        return false;
    if (!ple_row_encoding(first.dtype, dimension, first.quantization_group_size, encoding, stride))
        return false;

    packed.reset(tokens.size() * heads, stride / sizeof(float), true);
    const auto multipliers = weights.at(plan.hash_multipliers).int64_values();
    const auto sizes = weights.at(plan.head_vocabulary_sizes).int64_values();
    const auto offsets = weights.at(plan.head_offsets).int64_values();
    if (multipliers.size() != plan.ngram_size || sizes.size() != heads || offsets.size() != heads)
        return false;

    for (size_t row = 0; row < tokens.size(); ++row)
    {
        uint64_t mixed = static_cast<uint64_t>(tokens[row]) * static_cast<uint64_t>(multipliers[0]);
        bool eos = false;
        uint32_t head = 0;
        for (uint32_t ngram = 2; ngram <= plan.ngram_size; ++ngram)
        {
            const uint32_t shift = ngram - 1;
            int32_t previous = static_cast<int32_t>(plan.eos_token_id);
            if (row >= shift)
                previous = tokens[row - shift];
            else if (shift - row <= cache.ple_token_history.size())
                previous = cache.ple_token_history[cache.ple_token_history.size() - (shift - row)];
            eos = eos || previous == static_cast<int32_t>(plan.eos_token_id);
            const int64_t token = eos ? static_cast<int64_t>(plan.eos_token_id) : previous;
            mixed ^= static_cast<uint64_t>(token) * static_cast<uint64_t>(multipliers[shift]);

            for (uint32_t local = 0; local < plan.heads_per_ngram; ++local, ++head)
            {
                if (sizes[head] <= 0 || offsets[head] < 0)
                    return false;
                int64_t remainder = bit_cast_u64_to_i64(mixed) % sizes[head];
                if (remainder < 0)
                    remainder += sizes[head];
                const uint64_t global_index = static_cast<uint64_t>(remainder + offsets[head]);
                const auto shard_it = std::upper_bound(shard_ends.begin(), shard_ends.end(), global_index);
                if (shard_it == shard_ends.end())
                    return false;
                const size_t shard_index = static_cast<size_t>(std::distance(shard_ends.begin(), shard_it));
                const uint64_t shard_base = shard_index == 0 ? 0 : shard_ends[shard_index - 1];
                const uint64_t index = global_index - shard_base;
                const auto& table = weights.at(plan.embedding_shards[shard_index]);
                if (table.dtype != first.dtype || table.shape[1] != dimension)
                    return false;
                if (table.dtype == DType::MxFp4)
                {
                    const size_t blocks = dimension / 32;
                    const size_t offset = static_cast<size_t>(index) * blocks;
                    auto destination = packed.mutable_row_bytes(row * heads + head);
                    if (offset > table.mxfp4_scales.size() || blocks > table.mxfp4_scales.size() - offset
                        || offset * 16 > table.mxfp4_blocks.size() || blocks * 16 > table.mxfp4_blocks.size() - offset * 16
                        || !pack_gguf_mxfp4(Span<const uint8_t>(table.mxfp4_blocks.data() + offset * 16, blocks * 16),
                                            Span<const uint8_t>(table.mxfp4_scales.data() + offset, blocks),
                                            {reinterpret_cast<uint8_t*>(destination.data()), bytes}))
                    {
                        return false;
                    }
                }
                else if (table.dtype == DType::Float8E4M3)
                {
                    const auto view = table.float8_values();
                    const uint32_t input_blocks = dimension / 128 + (dimension % 128 != 0);
                    const bool scale_row_size_valid = table.float8_scale_row_size == 1
                                                      || table.float8_scale_row_size == 128;
                    const size_t scale_row = scale_row_size_valid
                                                 ? static_cast<size_t>(index / table.float8_scale_row_size)
                                                 : std::numeric_limits<size_t>::max();
                    if (view.size() != static_cast<uint64_t>(table.shape[0]) * dimension
                        || !scale_row_size_valid || input_blocks == 0
                        || scale_row > std::numeric_limits<size_t>::max() / input_blocks
                        || (scale_row + 1) * input_blocks > table.quantization_scales.size())
                        return false;
                    const auto destination = packed.mutable_row_bytes(row * heads + head);
                    if (destination.size() < static_cast<size_t>(dimension) * sizeof(uint16_t))
                        return false;
                    const uint8_t* source = view.data() + static_cast<size_t>(index) * dimension;
                    const float* scales = table.quantization_scales.data() + scale_row * input_blocks;
                    auto* decoded = reinterpret_cast<uint16_t*>(destination.data());
                    for (uint32_t column = 0; column < dimension; ++column)
                        decoded[column] = float_to_bfloat16(float8_e4m3_to_float(source[column])
                                                            * scales[column / 128]);
                }
                else if (table.dtype == DType::Int4)
                {
                    // Self-contained row: packed low-nibble-first codes followed
                    // by f32 group scales and f32 group zero points, matching the
                    // residual_ple.comp encoding-100 decoder.
                    const uint32_t group_size = table.quantization_group_size;
                    const size_t groups = (static_cast<size_t>(dimension) + group_size - 1) / group_size;
                    const size_t packed_bytes = (static_cast<size_t>(dimension) + 1) / 2;
                    const auto source = table.int4_values();
                    if (group_size == 0 || !table.quantization_group_indices.empty()
                        || !table.input_column_indices.empty()
                        || source.size() != static_cast<uint64_t>(table.shape[0]) * packed_bytes
                        || table.quantization_scales.size() != static_cast<size_t>(table.shape[0]) * groups
                        || table.quantization_zero_points.size() != static_cast<size_t>(table.shape[0]) * groups)
                        return false;
                    const auto destination = packed.mutable_row_bytes(row * heads + head);
                    if (destination.size() < packed_bytes + groups * 8)
                        return false;
                    uint8_t* target = destination.data();
                    std::memcpy(target, source.data() + static_cast<size_t>(index) * packed_bytes, packed_bytes);
                    const float* scales = table.quantization_scales.data() + static_cast<size_t>(index) * groups;
                    const uint8_t* zeros = table.quantization_zero_points.data() + static_cast<size_t>(index) * groups;
                    for (size_t group = 0; group < groups; ++group)
                    {
                        std::memcpy(target + packed_bytes + group * sizeof(float), &scales[group], sizeof(float));
                        const float zero = static_cast<float>(zeros[group]);
                        std::memcpy(target + packed_bytes + (groups + group) * sizeof(float), &zero, sizeof(float));
                    }
                }
                else if (table.dtype == DType::Int8)
                {
                    // Self-contained row: one signed byte per column followed by
                    // one f32 row scale, matching the encoding-101 decoder.
                    const auto source = table.int8_values();
                    if (source.size() != static_cast<uint64_t>(table.shape[0]) * dimension
                        || table.quantization_scales.size() != table.shape[0]
                        || !table.input_column_indices.empty())
                        return false;
                    const auto destination = packed.mutable_row_bytes(row * heads + head);
                    if (destination.size() < static_cast<size_t>(dimension) + sizeof(float))
                        return false;
                    uint8_t* target = destination.data();
                    std::memcpy(target, source.data() + static_cast<size_t>(index) * dimension, dimension);
                    const float scale = table.quantization_scales[index];
                    std::memcpy(target + dimension, &scale, sizeof(float));
                }
                else
                {
                    const uint8_t* source = nullptr;
                    size_t source_size = 0;
                    if (table.dtype == DType::BFloat16)
                    {
                        const auto view = table.bfloat16_values();
                        source = reinterpret_cast<const uint8_t*>(view.data());
                        source_size = view.size_bytes();
                    }
                    else if (table.dtype == DType::Float32)
                    {
                        const auto view = table.float32_values();
                        source = reinterpret_cast<const uint8_t*>(view.data());
                        source_size = view.size_bytes();
                    }
                    else
                    {
                        const auto view = table.qnk_values();
                        source = view.data();
                        source_size = view.size();
                    }
                    if (!source || index * bytes > source_size || bytes > source_size - index * bytes)
                        return false;
                    std::memcpy(packed.mutable_row_bytes(row * heads + head).data(), source + index * bytes, bytes);
                }
            }
        }
    }

    const size_t length = plan.ngram_size - 1;
    next_history = cache.ple_token_history;
    if (tokens.size() >= length)
    {
        next_history.assign(tokens.end() - length, tokens.end());
    }
    else
    {
        next_history.insert(next_history.begin(), length - next_history.size(), static_cast<int32_t>(plan.eos_token_id));
        std::move(next_history.begin() + tokens.size(), next_history.end(), next_history.begin());
        std::copy(tokens.begin(), tokens.end(), next_history.end() - tokens.size());
    }
    return true;
}

bool GatedResidualLayer_vulkan::forward(const ActivationBuffer& initial_hidden,
                                        Span<const int32_t> tokens,
                                        uint64_t position,
                                        LayerCache& cache,
                                        const ExpertDispatchOptions& options,
                                        ExpertDispatchPlan& routes,
                                        GatedResidualWorkspace_vulkan& workspace,
                                        std::string& error,
                                        Span<const int64_t> mrope_positions,
                                        bool download_normalized,
                                        bool attn_only,
                                        const ExpertBank_vulkan* bank) const
{
    error.clear();
    const auto fail = [&](const char* stage) { error = stage; return false; };
    const auto& impl = *d;
    auto& previous = *workspace.d;
    const bool has_previous = static_cast<bool>(previous.context);

    uint32_t encoding = 0;
    uint32_t stride = 0;
    auto& packed = previous.packed;
    auto& history = previous.history;
    if (impl.ple.enabled()
        && ((!cache.ple_device_state && !cache.ple_convolution_state.empty())
            || !ple_rows(*impl.weights, impl.ple, impl.ple.shard_ends, tokens, cache, packed, encoding, stride, history)))
    {
        return fail("PLE row selection or incompatible prefix");
    }

    auto transfer = impl.context->acquire_transfer_slot();
    auto& slot = transfer.slot();
    const auto previous_post = previous.post;
    const auto previous_combiner = previous.combiner;
    const uint64_t previous_dispatches = has_previous ? previous.pending_dispatches + 1 : 0;
    auto ple_state = cache.ple_device_state;
    Mutex& command_mutex = impl.context->command_mutex();
    command_mutex.lock();
    GatedResidualWorkspace_vulkan::Implementation::WorkSlot& cur = previous.slots[previous.active_slot];
    const uint32_t slot_index = previous.active_slot;
    bool ok = false;
    try
    {
        ok = [&]() -> bool {
            if (slot.command_used && slot.command->reset() != 0)
                return fail("command buffer reset");
            slot.command_used = true;
            auto& cmd = *slot.command;

            auto& buffers = cur.buffers;
            buffers.reserve(32);
            // Keep the owner available for workspace.reset() if recording fails before publication.
            previous.context = impl.context;
            VkWorkspace* scratch = nullptr;
            if (bank && !attn_only && impl.layer_id < previous.layer_plans.size())
            {
                auto& plan = previous.layer_plans[impl.layer_id];
                if (plan.bind(cur.fixed, impl.context->blob_allocator()))
                    scratch = &cur.fixed;
                const auto& usage = cur.fixed.usage;
                auto& total = previous.usage;
                total.planned_bytes = std::max(total.planned_bytes, usage.planned_bytes);
                total.bound_bytes = std::max(total.bound_bytes, usage.bound_bytes);
                total.segments = std::max(total.segments, usage.segments);
                total.moe_peak_bytes = std::max(total.moe_peak_bytes, usage.bound_bytes + previous.slots[slot_index ^ 1u].fixed.usage.bound_bytes);
                ++total.moe_layers;
                if (!scratch) ++total.moe_fallbacks;
            }

            uint64_t uploads = 0;
            ncnn::VkMat input;
            ncnn::VkMat cross_normalized;
            ncnn::VkMat residual;
            ncnn::VkMat attention_input;
            ncnn::VkMat attention_inject;
            ncnn::VkMat attention_output;
            ncnn::VkMat normalized;
            ncnn::VkMat ffn_inject;
            ncnn::VkMat packed_gpu;
            ncnn::VkMat packed_staging;
            ncnn::VkMat ple_norm;
            ncnn::VkMat ple_key;
            ncnn::VkMat ple_query;
            ncnn::VkMat ple_value;
            ncnn::VkMat gated;
            ncnn::VkMat conv_input;

            if (has_previous)
            {
                if (!previous.record_hidden(input, cmd, buffers, uploads, cross_normalized,
                                            impl.ple.enabled() ? nullptr : impl.attention_hyper.get()))
                    return fail("previous FFN combine and residual");
            }
            else
            {
                if (!fill_staging_upload(initial_hidden, slot.upload, slot.staging_allocator)
                    || !record_mapped_act_upload(slot.upload, input, cmd, impl.context->device(), impl.opt, DType::Float32))
                {
                    return fail("initial activation upload");
                }
                ++uploads;
            }

            const uint64_t old_ple_bytes = ple_state ? ple_state->allocated_bytes() : 0;
            uint32_t next_slot = 0;
            if (impl.ple.enabled())
            {
                const uint32_t heads = (impl.ple.ngram_size - 1) * impl.ple.heads_per_ngram;
                const uint32_t length = (impl.ple.convolution_kernel_size - 1) * impl.ple.ngram_size;
                const uint32_t expanded = impl.hidden * impl.copies;
                if (ple_state && (!ple_state->d->valid || ple_state->d->context != impl.context))
                    return fail("invalid PLE device state");
                if (!ple_state)
                {
                    ple_state = std::make_shared<PleState_vulkan>();
                    ple_state->d->context = impl.context;
                    ple_state->d->opt = impl.opt;
                    ncnn::Mat zero(static_cast<int>(std::max(1u, length) * expanded), sizeof(float));
                    zero.fill(0.0f);
                    cmd.record_upload(zero, ple_state->d->convolution, impl.opt);
                }
                if (cache.transaction.active && !ple_state->d->tx_active
                    && !ple_state->d->begin_transaction_locked(cache.transaction.expected_rows, false))
                {
                    return fail("PLE transaction setup");
                }
                if (!fill_staging_upload(packed, packed_staging, slot.staging_allocator)
                    || !record_mapped_upload(packed_staging, packed_gpu, cmd, impl.opt)
                    || !residual_allocate(ple_norm, impl.ple.embedding_dimension, input.h, impl.context))
                {
                    return fail("PLE selected-row upload or workspace allocation");
                }
                ++uploads;

                // INT4 PLE rows carry their scale/zero metadata inline; the number of
                // groups is derived from the group size forwarded as the mode-7 slot.
                uint32_t row_group_size = 0;
                if (encoding == 100 && impl.weights != nullptr && !impl.ple.embedding_shards.empty())
                    row_group_size = impl.weights->at(impl.ple.embedding_shards.front()).quantization_group_size;
                if (impl.ple_uses_iq)
                {
                    residual_record(impl.pipeline.get(), 7, impl.ple.embedding_dimension, heads, input.h, impl.ple.embedding_dimension,
                                    0, 0, {packed_gpu, packed_gpu, packed_gpu, packed_gpu, packed_gpu, ple_norm, impl.context->iq_grids()}, cmd,
                                    encoding, impl.ple.embedding_dimension / heads, stride, row_group_size);
                }
                else
                {
                    residual_record(impl.pipeline.get(), 7, impl.ple.embedding_dimension, heads, input.h, impl.ple.embedding_dimension,
                                    0, 0, {packed_gpu, packed_gpu, packed_gpu, packed_gpu, packed_gpu, ple_norm}, cmd,
                                    encoding, impl.ple.embedding_dimension / heads, stride, row_group_size);
                }
                if (!impl.ple_key.record(ple_norm, ple_key, cmd, buffers)
                    || !impl.ple_value.record(ple_norm, ple_value, cmd, buffers))
                {
                    return fail("PLE key/value projection");
                }

                ncnn::VkMat key_normalized;
                ncnn::VkMat query_normalized;
                const bool reuse = impl.packed && impl.delta && GatedResidualWorkspace_vulkan::pack_ple(input.h);
                if (reuse && scratch)
                {
                    key_normalized = scratch->view(VkWorkspace::PleKeyNorm);
                    gated = scratch->view(VkWorkspace::PleGated);
                }
                if (!residual_allocate(key_normalized, expanded, input.h, impl.context)
                    || !residual_allocate(query_normalized, expanded, input.h, impl.context)
                    || !residual_allocate(gated, expanded, input.h, impl.context))
                {
                    return fail("PLE workspace allocation");
                }

                // Mode 5 consumes both norms before convolution. Share the
                // headers so subsequent writes see the original access flags.
                if (reuse)
                {
                    conv_input = key_normalized;
                    ple_query = query_normalized;
                }
                else if (!residual_allocate(conv_input, expanded, input.h, impl.context)
                         || !residual_allocate(ple_query, expanded, input.h, impl.context))
                {
                    return fail("PLE convolution workspace allocation");
                }
                rearm_read(impl.key_norm);
                rearm_read(impl.query_norm);
                rearm_read(impl.conv_norm);
                rearm_read(impl.convolution_weight);
                rearm_read(ple_state->d->convolution);
                residual_record(impl.pipeline.get(), 0, impl.hidden, impl.copies, input.h, expanded, impl.epsilon, impl.offset,
                                {ple_key, impl.key_norm, ple_key, ple_key, ple_key, key_normalized}, cmd);
                residual_record(impl.pipeline.get(), 0, impl.hidden, impl.copies, input.h, expanded, impl.epsilon, impl.offset,
                                {input, impl.query_norm, input, input, input, query_normalized}, cmd);
                residual_record(impl.pipeline.get(), 5, impl.hidden, impl.copies, input.h, expanded, 0, 0,
                                {key_normalized, query_normalized, ple_value, ple_value, ple_value, gated}, cmd);
                residual_record(impl.pipeline.get(), 0, impl.hidden, impl.copies, input.h, expanded, impl.epsilon, impl.offset,
                                {gated, impl.conv_norm, gated, gated, gated, conv_input}, cmd);
                const bool window_ple = cache.transaction.active && cache.transaction.window && length != 0;
                if (window_ple)
                {
                    // One dispatch per row: the single-row variant writes the ring slot
                    // in place, which lets each row's PLE state be snapshotted for a
                    // partial-acceptance commit.
                    if (!ple_state->d->capture_window_initial_locked(cmd))
                        return fail("PLE window initial snapshot");
                    std::vector<int32_t> row_history = cache.ple_token_history;
                    const size_t history_size = impl.ple.ngram_size > 0 ? impl.ple.ngram_size - 1 : 0;
                    for (int row = 0; row < input.h; ++row)
                    {
                        const uint32_t row_slot = length == 0 ? 0 : static_cast<uint32_t>((ple_state->d->slot + static_cast<uint32_t>(row)) % length);
                        residual_record(impl.pipeline.get(), 6, impl.hidden, impl.copies, 1, expanded, 0, 0,
                                        {row_view(conv_input, static_cast<size_t>(row), 1),
                                         row_view(gated, static_cast<size_t>(row), 1),
                                         impl.convolution_weight,
                                         row_view(input, static_cast<size_t>(row), 1),
                                         ple_state->d->convolution,
                                         row_view(ple_query, static_cast<size_t>(row), 1)},
                                        cmd, impl.ple.convolution_kernel_size, impl.ple.ngram_size, length, row_slot);
                        const uint32_t slot_after = length == 0 ? 0 : static_cast<uint32_t>((row_slot + 1) % length);
                        if (!ple_state->d->record_window_row_locked(cmd, slot_after))
                            return fail("PLE window transaction snapshot");
                        row_history.push_back(tokens[static_cast<size_t>(row)]);
                        if (row_history.size() > history_size)
                            row_history.erase(row_history.begin());
                        record_ple_window_row(cache, row_history, slot_after);
                    }
                    next_slot = length == 0 ? 0 : static_cast<uint32_t>((ple_state->d->slot + tokens.size()) % length);
                }
                else
                {
                    residual_record(impl.pipeline.get(), 6, impl.hidden, impl.copies, input.h, expanded, 0, 0,
                                    {conv_input, gated, impl.convolution_weight, input, ple_state->d->convolution, ple_query}, cmd,
                                    impl.ple.convolution_kernel_size, impl.ple.ngram_size, length, ple_state->d->slot);
                    if (input.h > 1 && length != 0)
                    {
                        residual_record(impl.pipeline.get(), 8, impl.hidden, impl.copies, input.h, expanded, 0, 0,
                                        {conv_input, gated, impl.convolution_weight, input, ple_state->d->convolution, ple_query}, cmd,
                                        impl.ple.convolution_kernel_size, impl.ple.ngram_size, length, ple_state->d->slot);
                    }
                    next_slot = length == 0 ? 0 : static_cast<uint32_t>((ple_state->d->slot + tokens.size()) % length);
                    if (cache.transaction.active
                        && !ple_state->d->record_row_locked(cmd, tokens.size(), next_slot))
                    {
                        return fail("PLE transaction snapshot");
                    }
                }
                buffers.insert(buffers.end(), {input, key_normalized, query_normalized});
                input = ple_query;
            }

            if (!impl.attention_hyper->record_pre(input, attention_input, attention_inject, cmd, buffers, cross_normalized))
                return fail("attention gated residual pre");

            if (impl.delta)
            {
                if (!impl.delta->record_forward(attention_input, cache, tokens.size(), attention_output, cmd, cur.delta,
                                                false, cache.transaction.active && cache.transaction.window, scratch))
                    return fail("Gated DeltaNet recording");
            }
            else if (!impl.qsa->record_forward(attention_input, cache, position, attention_output, cmd, cur.qsa, mrope_positions, scratch))
            {
                return fail("QSA recording");
            }

            // MTP draft context appends only record Attention and commit its cache
            // before the FFN half of the chain.
            if (attn_only)
            {
                if (submit_wait(cmd, impl.context->device()) != 0)
                {
                    if (impl.delta)
                        cur.delta.mark_submit_failed();
                    cache.vulkan_attention_state_unknown = true;
                    return fail("Vulkan command submission");
                }
                if (!previous.wait_inflight())
                {
                    if (impl.delta)
                        cur.delta.mark_submit_failed();
                    cache.vulkan_attention_state_unknown = true;
                    return fail("previous command wait");
                }
                if (impl.delta ? !cur.delta.commit() : !cur.qsa.commit())
                    return fail("attention cache commit");
                previous.clear();
                auto& counters = impl.context->runtime_state();
                ++counters.compute_submissions;
                counters.batch_uploads += uploads;
                counters.dispatches += previous_dispatches + 1;
                return true;
            }

            ncnn::VkMat ffn_normalized;
            if (!impl.attention_hyper->record_post(attention_output, input, attention_inject, residual,
                                                   cmd, impl.ffn_hyper.get(), ffn_normalized)
                || !impl.ffn_hyper->record_pre(residual, normalized, ffn_inject, cmd, buffers, ffn_normalized))
                return fail("attention post or FFN pre");

            if (!impl.router->record(normalized, options, cur.router, cmd, scratch))
                return fail("GPU router");
            ncnn::VkMat shared_output;
            FfnRecordStatistics_vulkan shared_stats;
            if (impl.shared_ffn
                && !impl.shared_ffn->record(normalized, shared_output, cmd, buffers, shared_stats,
                                            nullptr, nullptr, &cur.router.shared_gate_logits))
                return fail("shared FFN recording");

            // All layers in this session OR invalid routes into one mapped word.
            if (bank && previous.validation.empty())
            {
                const uint32_t zero = 0;
                if (!fill_staging_values(&zero, 1, sizeof(zero), previous.validation, impl.context->staging_allocator()))
                    return fail("Expert bank validation");
            }
            const bool decode = bank && tokens.size() <= GatedResidualWorkspace_vulkan::direct_bank_rows;
            const ncnn::VkMat* shared = impl.shared_ffn ? &shared_output : nullptr;
            ncnn::VkMat combined;
            if (decode && !bank->record(normalized, cur.router.selected, options.top_k, combined, previous.validation, cmd, buffers, shared, nullptr, nullptr, scratch))
                return fail("Expert bank recording");

            ncnn::VkMat normalized_staging;
            if (download_normalized)
            {
                if (!prepare_staging_batch(normalized_staging, tokens.size(), impl.hidden, slot.staging_allocator)
                    || !record_staging_download(normalized, tokens.size(), impl.hidden,
                                                normalized_staging, cmd, impl.context->device(), impl.opt))
                {
                    return fail("normalized activation staging");
                }
            }

            const uint32_t selected_columns = cur.router.selected.w;
            if (!decode
                && (!prepare_staging_batch(slot.download, tokens.size(), selected_columns, slot.staging_allocator)
                    || !record_staging_download(cur.router.selected, tokens.size(), selected_columns,
                                                slot.download, cmd, impl.context->device(), impl.router->option())))
            {
                return fail("route metadata staging");
            }

            const bool defer_wait = decode && impl.async_decode && !download_normalized && !previous.pending
                                    && !cache.transaction.active && !cache.transaction.window;
            if (defer_wait)
            {
                buffers.push_back(input);
                buffers.push_back(attention_input);
                buffers.push_back(attention_inject);
                buffers.push_back(attention_output);
                buffers.push_back(normalized);
                buffers.push_back(shared_output);
            }
            const int submission_ret = defer_wait ? cmd.submit()
                                                  : submit_wait(cmd, impl.context->device());
            if (submission_ret != 0)
            {
                if (impl.delta)
                    cur.delta.mark_submit_failed();
                if (ple_state)
                    ple_state->d->valid = false;
                cache.vulkan_attention_state_unknown = true;
                return fail("Vulkan command submission");
            }
            if (!previous.wait_inflight())
            {
                if (defer_wait)
                    (void)wait_cmd(cmd, impl.context->device());
                if (impl.delta)
                    cur.delta.mark_submit_failed();
                if (ple_state)
                    ple_state->d->valid = false;
                cache.vulkan_attention_state_unknown = true;
                return fail("previous command wait");
            }

            auto fail_publication = [&](const char* stage) noexcept {
                if (defer_wait)
                {
                    const int wait_ret = wait_cmd(cmd, impl.context->device());
                    if (wait_ret != 0 && impl.delta)
                        cur.delta.mark_submit_failed();
                }
                cache.vulkan_attention_state_unknown = true;
                if (ple_state)
                    ple_state->d->valid = false;
                return fail(stage);
            };

            try
            {
                if (!decode)
                {
                    auto decoded = Router_vulkan::decode_selected(slot.download, options, routes);
                    if (!decoded)
                        return fail_publication("invalid GPU route selection");

                    // The route download already waited for this slot. Retire
                    // its private scratch before grouped GEMM, but keep the
                    // state tickets and the selection's backing until commit.
                    if (bank)
                    {
                        if (cmd.reset() != 0)
                            return fail_publication("prefill command reset");
                        auto selected = std::move(cur.router.selected);
                        if (!scratch && impl.packed)
                        {
                            if (impl.delta)
                                cur.delta.release_scratch();
                            else
                                cur.qsa.release_scratch();
                            cur.router.clear();
                            buffers.clear();
                            // Drop the local references too. The expert inputs,
                            // residual and FFN injection have separate owners.
                            for (auto* mat : {&input, &cross_normalized, &attention_input, &attention_inject, &attention_output,
                                              &ffn_normalized, &packed_gpu, &packed_staging, &ple_norm, &ple_key, &ple_query,
                                              &ple_value, &gated, &conv_input})
                                mat->release();
                        }
                        rearm_read(normalized);
                        rearm_read(selected);
                        rearm_read(shared_output);
                        if (bank->record(normalized, selected, options.top_k, combined,
                                         previous.validation, cmd, buffers, shared, nullptr, &routes, scratch))
                        {
                            if (submit_wait(cmd, impl.context->device()) != 0)
                                return fail_publication("Expert bank prefill");
                            ++impl.context->runtime_state().compute_submissions;
                            uploads += 2;
                        }
                    }
                }

                std::shared_ptr<DeviceTensor_vulkan> device_input, device_shared;
                if (combined.empty())
                {
                    device_input = std::make_shared<DeviceTensor_vulkan>();
                    if (!device_input->assign_completed(normalized, impl.context))
                        return fail_publication("normalized device publication");
                    if (impl.shared_ffn)
                    {
                        device_shared = std::make_shared<DeviceTensor_vulkan>();
                        if (!device_shared->assign_completed(shared_output, impl.context))
                            return fail_publication("shared FFN device publication");
                    }
                }
                ActivationBuffer downloaded_normalized;
                if (download_normalized)
                {
                    downloaded_normalized.reset(tokens.size(), impl.hidden, false);
                    if (!copy_staging_to_cpu_batch(normalized_staging, downloaded_normalized))
                        return fail_publication("normalized activation download");
                }
                if (impl.delta ? !cur.delta.commit() : !cur.qsa.commit())
                    return fail_publication("attention cache commit");

                if (impl.ple.enabled())
                {
                    ple_state->d->slot = next_slot;
                    cache.ple_device_state = ple_state;
                    cache.ple_token_history.swap(history);
                    cache.ple_first_slot = next_slot;
                    cache.device_allocated_size += ple_state->allocated_bytes() - old_ple_bytes;
                    if (cache.transaction.active && !cache.transaction.window)
                    {
                        ple_state->d->tx_recorded_rows += tokens.size();
                        for (size_t row = 0; row < tokens.size(); ++row)
                            record_ple_cache_row(cache);
                    }
                    // With a verification window the per-row snapshots were recorded while
                    // the rows were dispatched; the window history is restored at commit.
                }

                if (defer_wait)
                {
                    previous.inflight_lease = std::move(transfer);
                    previous.active_slot ^= 1u;
                }

                previous.clear();
                previous.context = impl.context;
                previous.post = impl.ffn_hyper;
                previous.combiner = impl.combiner;
                previous.normalized = std::move(device_input);
                previous.shared = std::move(device_shared);
                previous.combined = std::move(combined);
                previous.normalized_host = std::move(downloaded_normalized);
                previous.residual = std::move(residual);
                previous.injection = std::move(ffn_inject);
            }
            catch (...)
            {
                if (defer_wait && previous.active_slot == slot_index)
                {
                    if (wait_cmd(cmd, impl.context->device()) != 0 && impl.delta)
                        cur.delta.mark_submit_failed();
                }
                cache.vulkan_attention_state_unknown = true;
                if (ple_state)
                    ple_state->d->valid = false;
                throw;
            }

            auto& counters = impl.context->runtime_state();
            ++counters.compute_submissions;
            counters.batch_uploads += uploads;
            counters.batch_downloads += !decode + download_normalized;
            if (!previous.combined.empty())
                counters.dispatches += 3;
            counters.dispatches += previous_dispatches + (impl.ple.enabled() ? 25 : 17) + shared_stats.dispatches;
            counters.int4_dispatches += shared_stats.int4_dispatches;
            return true;
        }();
    }
    catch (...)
    {
        if (previous.active_slot == slot_index)
            cur.clear();
        command_mutex.unlock();
        throw;
    }
    if (previous.active_slot == slot_index)
        cur.clear();
    command_mutex.unlock();
    return ok;
}

bool GatedResidualLayer_vulkan::defer_combine(Span<const MoeCombineInput_vulkan> inputs,
                                              size_t rows,
                                              uint32_t columns,
                                              std::shared_ptr<const DeviceTensor_vulkan> shared,
                                              GatedResidualWorkspace_vulkan& workspace)
{
    if (!workspace.active())
        return false;

    for (const auto& input : inputs)
    {
        const bool has_device = input.device && !input.device->empty();
        const bool has_host = input.host && input.host->rows() != 0;
        if (!has_device && !has_host)
            return false;
    }

    const bool has_shared = static_cast<bool>(shared);
    auto pending = workspace.d->combiner->prepare(inputs, rows, columns, nullptr, std::move(shared));
    if (!pending)
        return false;

    Mutex& command_mutex = workspace.d->context->command_mutex();
    command_mutex.lock();
    workspace.d->pending = std::move(pending);
    workspace.d->pending_dispatches = inputs.size() + (has_shared ? 1 : 0);
    command_mutex.unlock();
    return true;
}

bool GatedResidualLayer_vulkan::finish(const CompiledModel& model,
                                       bool produce_logits,
                                       bool last_only,
                                       ActivationBuffer& logits,
                                       GatedResidualWorkspace_vulkan& workspace,
                                       ActivationBuffer* pre_head_hidden,
                                       const GatedResidualLayer_vulkan* head_layer)
{
    if (!head_layer)
        head_layer = model.gated_residual_device_head.get();
    if (!workspace.active())
        return false;
    const auto& context = workspace.d->context;
    context->command_mutex().lock();
    bool valid = workspace.d->wait_inflight();
    ncnn::VkMat& validation = workspace.d->validation;
    if (valid && !validation.empty())
    {
        validation.allocator->invalidate(validation.data);
        valid = *static_cast<const uint32_t*>(validation.mapped_ptr()) == 0;
    }
    context->command_mutex().unlock();
    if (!valid)
        return false;
    if (!produce_logits && !pre_head_hidden)
        return true;

    if (!head_layer || head_layer->d->context != context)
        return false;
    auto& head = *head_layer->d;

    auto transfer = head.context->acquire_transfer_slot();
    auto& slot = transfer.slot();
    Mutex& command_mutex = head.context->command_mutex();
    command_mutex.lock();
    const bool ok = [&]() -> bool {
        if (slot.command_used && slot.command->reset() != 0)
            return false;
        slot.command_used = true;
        auto& cmd = *slot.command;

        auto& buffers = workspace.d->slots[workspace.d->active_slot].buffers;
        // Any previous recording on this slot has been reset above.
        buffers.clear();
        ncnn::VkMat hidden;
        ncnn::VkMat reduced;
        ncnn::VkMat unused_injection;
        ncnn::VkMat normalized;
        ncnn::VkMat output;
        ncnn::VkMat pre_head_staging;
        uint64_t uploads = 0;
        if (!workspace.d->record_hidden(hidden, cmd, buffers, uploads, normalized))
            return false;
        buffers.push_back(hidden);
        const size_t pre_head_rows = static_cast<size_t>(hidden.h);
        const size_t pre_head_columns = static_cast<size_t>(hidden.w);
        if (pre_head_hidden)
        {
            if (!prepare_staging_batch(pre_head_staging, pre_head_rows, pre_head_columns, slot.staging_allocator)
                || !record_staging_download(hidden, pre_head_rows, pre_head_columns, pre_head_staging,
                                            cmd, head.context->device(), head.opt))
            {
                return false;
            }
        }
        if (produce_logits)
        {
            if (last_only)
                hidden = row_view(hidden, static_cast<size_t>(hidden.h - 1), 1);
            if (!head.attention_hyper->record_pre(hidden, reduced, unused_injection, cmd, buffers))
                return false;

            if (head.final_norm)
            {
                if (!head.final_norm->record(reduced, normalized, cmd))
                    return false;
            }
            else
            {
                normalized = reduced;
            }

            if (!head.lm_head.record(normalized, output, cmd, buffers))
                return false;

            if (!prepare_staging_batch(slot.download, output.h, output.w, slot.staging_allocator)
                || !record_staging_download(output, output.h, output.w, slot.download, cmd, head.context->device(), head.opt))
            {
                return false;
            }
        }

        if (submit_wait(cmd, head.context->device()) != 0)
            return false;

        if (pre_head_hidden)
        {
            pre_head_hidden->reset(pre_head_rows, pre_head_columns, false);
            if (!copy_staging_to_cpu_batch(pre_head_staging, *pre_head_hidden))
                return false;
        }
        if (produce_logits)
        {
            logits.reset(output.h, output.w, false);
            if (!copy_staging_to_cpu_batch(slot.download, logits))
                return false;
        }

        auto& counters = head.context->runtime_state();
        ++counters.compute_submissions;
        counters.batch_uploads += uploads;
        counters.batch_downloads += (pre_head_hidden ? 1 : 0) + (produce_logits ? 1 : 0);
        counters.dispatches += workspace.d->pending_dispatches + (produce_logits ? (1 + 6 + (head.final_norm ? 1 : 0)) : 0);

        // Logits and pre-head hidden states have been copied out after the command fence.
        buffers.clear();
        return true;
    }();
    command_mutex.unlock();
    return ok;
}

} // namespace moe
} // namespace ncnn
