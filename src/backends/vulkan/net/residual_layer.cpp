#include "backends/vulkan/net/residual_layer.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/expert/backend.h"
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
#include <array>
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
    std::shared_ptr<DeviceTensor_vulkan> normalized;
    std::shared_ptr<DeviceTensor_vulkan> shared;
    ncnn::VkMat combined;
    ncnn::VkMat validation;

    std::shared_ptr<VulkanContext> context;
    std::shared_ptr<GatedResidual_vulkan> post;
    std::shared_ptr<MoeCombine_vulkan> combiner;
    MoeCombinePending_vulkan pending;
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

    // Up to three recurrent layers can precede the attention layer or
    // streaming router that closes a single decode command.
    struct CommandSlot
    {
        WorkSlot tail;
        std::array<WorkSlot, 3> prefix;
        unsigned count = 0;

        void clear() noexcept
        {
            tail.clear();
            while (count)
                prefix[--count].clear();
        }

        void mark_submit_failed() noexcept
        {
            for (unsigned i = 0; i < count; ++i)
                prefix[i].delta.mark_submit_failed();
        }
    };

    CommandSlot slots[2];
    VkTransferLease recording;
    VulkanExpertBackend* backend = nullptr;
    VulkanExpertBackend::DeviceWork cached;
    std::vector<VulkanExpertBackend::Selection> pins;
    uint32_t active_slot = 0;
    bool decode = false;
    Span<const std::shared_ptr<ExpertBank_vulkan>> banks;
    size_t async_end = 0;
    VkTransferLease inflight_lease;
    VkQueue queue = VK_NULL_HANDLE;

    bool wait_inflight(bool keep_queue = false, ncnn::VkCompute* current = nullptr)
    {
        int ret = 0;
        if (inflight_lease.valid())
        {
            ret = wait_cmd(*inflight_lease.slot().command, context->device(), queue);
            inflight_lease.release();
            auto& done = slots[active_slot ^ 1u];
            if (ret)
                done.mark_submit_failed();
            done.clear();
        }
        // Retire the previous slot while the streaming router runs. Keep
        // the borrowed queue until both commands have completed.
        if (current && wait_cmd(*current, context->device(), queue) != 0)
            ret = -1;
        if (queue && !keep_queue)
        {
            const auto* dev = context->device();
            dev->reclaim_queue(dev->info.compute_queue_family_index(), queue);
            queue = VK_NULL_HANDLE;
        }
        return ret == 0;
    }

    bool validate()
    {
        if (!wait_inflight())
            return false;
        if (validation.empty())
            return true;

        return validation.allocator->invalidate(validation.data) == 0
               && *static_cast<const uint32_t*>(validation.mapped_ptr()) == 0;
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
            if (!combiner || !combiner->record(pending, branch, cmd, storage, uploads))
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
        cached.storage.clear();
        cached.results.clear();
        normalized.reset();
        shared.reset();
        combined.release();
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
        d->recording.release();
        d->slots[d->active_slot].clear();
        d->validation.release();
        d->clear();
        d->cached.phases.clear();
        d->cached.views.clear();
        command_mutex.unlock();
    }
    d->pins.clear();
    d->backend = nullptr;
    d->active_slot = 0;
    d->decode = false;
    d->banks = {};
    d->async_end = 0;
    d->layer_plans = {};
    d->post.reset();
    d->combiner.reset();
    d->context.reset();
}

constexpr uint32_t GatedResidualWorkspace_vulkan::direct_bank_rows;

void GatedResidualWorkspace_vulkan::prepare(const CompiledModel& model, uint32_t rows, bool decode)
{
    // The model owns the backend for the duration of this forward pass.
    const bool single = decode && model.opt.num_concurrent_sessions <= 1;
    d->backend = nullptr;
    if (single && model.resident_bank_layers < model.net.layer_plans.size()
        && !has_flag(model.opt.flags, OptionDisableGpuExpertExecution)
        && !has_flag(model.opt.flags, OptionRouterPrediction))
    {
        d->backend = dynamic_cast<VulkanExpertBackend*>(model.expert_backend.get());
        if (d->backend)
            d->pins.reserve(VulkanExpertBackend::group_size);
    }

    d->decode = decode;
    d->usage = {};
    d->layer_plans = {};
    // Small prompt batches keep their ordinary per-expert views.
    d->banks = {};
    d->async_end = 0;
    if (model.gpu_expert_banks.empty() || (model.resident_bank_layers && !decode && !grouped_bank_rows(rows)))
        return;
    d->banks = model.gpu_expert_banks;
    if (single)
    {
        d->async_end = d->banks.size();
        // The first streaming router can finish the preceding command.
        if (model.resident_bank_layers && d->async_end < model.net.layer_plans.size())
            ++d->async_end;
    }
    if (!has_flag(model.opt.optimization_flags, OptimizationVulkanPackedSubmission))
        return;
    // Each session owns its descriptor headers. reset() has drained both
    // slots before a shape change can replace the cached plans.
    auto& plans = d->plans[rows > 1];
    if (plans.empty() || plans.front().rows != rows)
        VkWorkspacePlan::create_moe(model, rows, plans);
    d->layer_plans = plans;
}

// Keep an all-hit decode in the next layer's command. A miss leaves the
// original device input and route plan intact for the streaming scheduler.
bool GatedResidualWorkspace_vulkan::try_cached(const CompiledLayerPlan& layer, const ExpertDispatchPlan& routes)
{
    const auto& batches = routes.batches;
    auto* backend = d->backend;
    if (!backend || layer.expert_backend != ExecutionBackend::Vulkan || backend->vulkan_context != d->context
        || !d->normalized || !d->combiner || (layer.moe.has_shared_expert && !d->shared)
        || batches.empty() || batches.size() > VulkanExpertBackend::group_size || batches.size() != routes.assignment_count
        || d->recording.valid() || d->inflight_lease.valid())
        return false;

    const auto* input = d->normalized->value();
    if (!input || input->dims != 2 || input->h != 1
        || (input->buffer_offset() & 15u) || input->elempack != 1 || input->elemsize != sizeof(float))
        return false;

    auto& work = d->cached;
    auto& pins = d->pins;
    const uint32_t width = d->normalized->columns();
    backend->mutex.lock();
    if (backend->foreground_depth && backend->execution_pending.empty())
    {
        for (size_t i = 0; i < batches.size(); ++i)
        {
            const auto& batch = batches[i];
            if (batch.expert_id >= layer.moe.experts.size() || batch.routes.size() != 1 || batch.routes[0].token_index)
                break;
            auto entry = backend->find_entry_locked(layer.moe.experts[batch.expert_id].cache_key);
            if (!entry || !entry->qnk_operation)
                break;
            pins.push_back({i, std::move(entry)});
        }
    }
    backend->mutex.unlock();
    // record_grouped checks every projection against the first expert.
    if (pins.size() != batches.size() || pins.front().entry->qnk_operation->input_columns() != width
        || pins.front().entry->qnk_operation->output_columns() != width)
    {
        pins.clear();
        // Return the previous group's scratch before the streaming path
        // reserves space for a different set of experts.
        if (!work.phases.empty())
        {
            Mutex& mutex = d->context->command_mutex();
            mutex.lock();
            work.phases.clear();
            work.views.clear();
            mutex.unlock();
        }
        return false;
    }

    // The cache pins outlive the command. Never hold the cache lock while
    // recording or release the last operator owner under the command lock.
    work.results.resize(batches.size());
    auto transfer = d->context->acquire_transfer_slot();
    auto& slot = transfer.slot();
    Mutex& command_mutex = d->context->command_mutex();
    command_mutex.lock();
    try
    {
        auto& cmd = *slot.command;
        uint64_t dispatches = 0;
        uint64_t combine = 0;
        ncnn::VkMat output;
        d->normalized->prepare_read();
        if (d->shared) d->shared->prepare_read();
        if ((!slot.command_used || cmd.reset() == 0)
            && backend->record_grouped(work, pins, *input, cmd, dispatches) && dispatches)
        {
            MoeCombineDeviceInput_vulkan views[VulkanExpertBackend::group_size];
            for (size_t i = 0; i < batches.size(); ++i)
                views[i] = {&work.results[i].value, batches[i].routes};
            if (d->combiner->record_device_inputs({views, batches.size()}, 1, width, output, cmd, work.storage,
                                                  d->shared ? d->shared->value() : nullptr, &combine))
            {
                d->combined = std::move(output);
                d->pending_dispatches = dispatches + combine;
                d->recording = std::move(transfer);
            }
        }
        slot.command_used = true;
        if (!d->recording.valid())
        {
            (void)cmd.reset();
            work.storage.clear();
            work.phases.clear();
            work.views.clear();
            work.results.clear();
        }
    }
    catch (...)
    {
        (void)slot.command->reset();
        command_mutex.unlock();
        throw;
    }
    command_mutex.unlock();
    if (!d->recording.valid())
    {
        pins.clear();
        return false;
    }

    backend->mutex.lock();
    for (const auto& item : pins)
        backend->touch_locked(*item.entry);
    backend->mutex.unlock();
    return true;
}

VkWorkspaceUsage GatedResidualWorkspace_vulkan::submission_usage() const noexcept
{
    return d->usage;
}

bool GatedResidualWorkspace_vulkan::active() const noexcept
{
    return d->context && d->post && !d->residual.empty();
}

std::shared_ptr<const DeviceTensor_vulkan> GatedResidualWorkspace_vulkan::device_input() const noexcept
{
    return d->normalized;
}

bool GatedResidualWorkspace_vulkan::combined() const noexcept
{
    return !d->combined.empty();
}

std::shared_ptr<const DeviceTensor_vulkan> GatedResidualWorkspace_vulkan::device_shared() const noexcept
{
    return d->shared;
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
    case DType::Int4: return (static_cast<size_t>(dimension) + 1) / 2;
    case DType::Int8: return dimension;
    case DType::MxFp4:
        return dimension % 32 == 0 ? static_cast<size_t>(dimension / 32) * 17 : 0;
    default:
        return static_cast<size_t>(qnk_storage_bytes(dtype, 1, dimension));
    }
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
    bool async = false;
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
    uint32_t ple_heads = 0;
    uint32_t ple_encoding = 0;
    uint32_t ple_stride = 0;
    uint32_t ple_group = 0;
    size_t ple_bytes = 0;
    bool ple_uses_iq = false;
    ncnn::VkMat key_norm;
    ncnn::VkMat query_norm;
    ncnn::VkMat conv_norm;
    ncnn::VkMat convolution_weight;

    bool pack_ple(Span<const int32_t> tokens, const LayerCache& cache, ActivationBuffer& packed) const;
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
    // A single queue already orders submissions without an explicit lease.
    impl.async = model.opt.num_concurrent_sessions <= 1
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

        // One shader decodes every shard. Check its row layout before
        // packing tokens, including the divisor used by the INT4 decoder.
        const auto& ple = impl.ple;
        impl.ple_heads = (ple.ngram_size - 1) * ple.heads_per_ngram;
        if (!impl.ple_heads || ple.embedding_shards.empty() || ple.embedding_shards.size() != ple.shard_ends.size())
            return {};
        const auto& first = model.weights.at(ple.embedding_shards.front());
        const uint32_t dim = ple.embedding_dimension / impl.ple_heads;
        impl.ple_group = first.dtype == DType::Int4 ? first.quantization_group_size : 0;
        impl.ple_uses_iq = qnk_uses_iq_grid(first.dtype);
        if (!ple_row_encoding(first.dtype, dim, impl.ple_group, impl.ple_encoding, impl.ple_stride)
            || (impl.ple_uses_iq && !impl.context->has_iq_grids()))
            return {};
        impl.ple_bytes = ple_row_bytes(first.dtype, dim);
        for (const auto id : ple.embedding_shards)
        {
            const auto& table = model.weights.at(id);
            if (table.dtype != first.dtype || table.shape.size() != 2 || table.shape[1] != dim
                || (table.dtype == DType::Int4 && table.quantization_group_size != impl.ple_group))
                return {};
        }

        Mutex& command_mutex = impl.context->command_mutex();
        command_mutex.lock();
        const bool ok = [&]() -> bool {
            impl.pipeline = residual_pipeline(impl.context, impl.opt, impl.ple_encoding);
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
    else if (impl.layer_id == 0 && impl.copies > 1)
    {
        Mutex& command_mutex = impl.context->command_mutex();
        command_mutex.lock();
        impl.pipeline = residual_pipeline(impl.context, impl.opt, 0xfffffffeU);
        command_mutex.unlock();
        if (!impl.pipeline)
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

bool GatedResidualLayer_vulkan::Implementation::pack_ple(Span<const int32_t> tokens, const LayerCache& cache,
                                                         ActivationBuffer& packed) const
{
    const auto& plan = ple;
    const auto& shard_ends = plan.shard_ends;
    if (cache.ple_token_history.size() > plan.ngram_size - 1)
        return false;

    const uint32_t heads = ple_heads;
    const uint32_t dimension = plan.embedding_dimension / heads;
    const size_t bytes = ple_bytes;
    packed.reset(tokens.size() * heads, ple_stride / sizeof(float), true);
    const auto multipliers = weights->at(plan.hash_multipliers).int64_values();
    const auto sizes = weights->at(plan.head_vocabulary_sizes).int64_values();
    const auto offsets = weights->at(plan.head_offsets).int64_values();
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
                const uint64_t global_index = static_cast<uint64_t>(offsets[head]) + static_cast<uint64_t>(remainder);
                const auto shard_it = std::upper_bound(shard_ends.begin(), shard_ends.end(), global_index);
                if (shard_it == shard_ends.end())
                    return false;
                const size_t shard_index = static_cast<size_t>(std::distance(shard_ends.begin(), shard_it));
                const uint64_t shard_base = shard_index == 0 ? 0 : shard_ends[shard_index - 1];
                const uint64_t index = global_index - shard_base;
                const auto& table = weights->at(plan.embedding_shards[shard_index]);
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
                    const size_t groups = (static_cast<size_t>(dimension) + ple_group - 1) / ple_group;
                    const auto source = table.int4_values();
                    if (!table.quantization_group_indices.empty()
                        || !table.input_column_indices.empty()
                        || source.size() != static_cast<uint64_t>(table.shape[0]) * bytes
                        || table.quantization_scales.size() != static_cast<size_t>(table.shape[0]) * groups
                        || table.quantization_zero_points.size() != static_cast<size_t>(table.shape[0]) * groups)
                        return false;
                    const auto destination = packed.mutable_row_bytes(row * heads + head);
                    if (destination.size() < bytes + groups * 8)
                        return false;
                    uint8_t* target = destination.data();
                    std::memcpy(target, source.data() + static_cast<size_t>(index) * bytes, bytes);
                    const float* scales = table.quantization_scales.data() + static_cast<size_t>(index) * groups;
                    const uint8_t* zeros = table.quantization_zero_points.data() + static_cast<size_t>(index) * groups;
                    std::memcpy(target + bytes, scales, groups * sizeof(float));
                    for (size_t group = 0; group < groups; ++group)
                    {
                        const float zero = static_cast<float>(zeros[group]);
                        std::memcpy(target + bytes + (groups + group) * sizeof(float), &zero, sizeof(float));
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
                                        ActivationBuffer* host_input,
                                        bool attn_only, bool last_only) const
{
    error.clear();
    const auto fail = [&](const char* stage) { error = stage; return false; };
    const auto& impl = *d;
    auto& previous = *workspace.d;
    const bool has_previous = static_cast<bool>(previous.context);
    const bool ple = impl.ple.enabled();
    const auto* bank = impl.layer_id < previous.banks.size() ? previous.banks[impl.layer_id].get() : nullptr;
    const bool direct = bank && tokens.size() <= GatedResidualWorkspace_vulkan::direct_bank_rows;
    // The first streaming router drains the borrowed queue before its CPU lookup.
    const bool chain = impl.layer_id + 1 < previous.async_end;
    bool defer_wait = direct && (impl.async || chain) && !host_input
                      && previous.pending.empty() && previous.pins.empty()
                      && !cache.transaction.active && !cache.transaction.window;

    auto& packed = previous.packed;
    auto& history = previous.history;
    if (ple)
    {
        // The first upload initializes the convolution state synchronously.
        defer_wait = defer_wait && previous.decode && cache.ple_device_state;
        if (!cache.ple)
            cache.ple.reset(new PleCache);
        if ((!cache.ple_device_state && !cache.ple->convolution.empty())
            || !impl.pack_ple(tokens, cache, packed))
            return fail("PLE row selection or incompatible prefix");
        history.resize(impl.ple.ngram_size - 1);
    }

    // Only the last layer submits the command and publishes recurrent state.
    const uint32_t slot_index = previous.active_slot;
    auto& batch = previous.slots[slot_index];
    const bool append = previous.recording.valid();
    const bool extend = defer_wait && impl.delta && !ple && !impl.packed && !attn_only
                        && tokens.size() == 1 && chain
                        && batch.count < batch.prefix.size();
    auto transfer = append ? std::move(previous.recording) : impl.context->acquire_transfer_slot();
    auto& slot = transfer.slot();
    const auto previous_post = previous.post;
    const auto previous_combiner = previous.combiner;
    const uint64_t previous_dispatches = has_previous ? previous.pending_dispatches + 1 : 0;
    auto ple_state = cache.ple_device_state;
    Mutex& command_mutex = impl.context->command_mutex();
    command_mutex.lock();
    auto& cur = extend ? batch.prefix[batch.count] : batch.tail;
    if (extend)
        ++batch.count;
    bool ok = false;
    try
    {
        ok = [&]() -> bool {
            if (!append && slot.command_used && slot.command->reset() != 0)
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
                total.moe_peak_bytes = std::max(total.moe_peak_bytes, usage.bound_bytes + previous.slots[slot_index ^ 1u].tail.fixed.usage.bound_bytes);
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

            if (has_previous)
            {
                if (!previous.record_hidden(input, cmd, buffers, uploads, cross_normalized,
                                            ple ? nullptr : impl.attention_hyper.get()))
                    return fail("previous FFN combine and residual");
            }
            else
            {
                if (!fill_staging_upload(initial_hidden, slot.upload, slot.staging_allocator))
                    return fail("initial activation upload");
                if (impl.copies > 1 && initial_hidden.columns() == impl.hidden)
                {
                    if (!impl.pipeline || !residual_allocate(input, impl.hidden * impl.copies, slot.upload.h, impl.context))
                        return fail("initial activation expansion");
                    const auto& src = slot.upload;
                    residual_record(impl.pipeline.get(), 9, impl.hidden, impl.copies, src.h, impl.hidden, 0, 0,
                                    {src, src, src, src, src, input, src}, cmd);
                }
                else if (!record_mapped_act_upload(slot.upload, input, cmd, impl.context->device(), impl.opt, DType::Float32))
                    return fail("initial activation upload");
                ++uploads;
            }

            const uint64_t old_ple_bytes = ple_state ? ple_state->allocated_bytes() : 0;
            uint32_t next_slot = 0;
            if (ple)
            {
                if (input.h != static_cast<int>(tokens.size()))
                    return fail("PLE token count");
                const uint32_t heads = impl.ple_heads;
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

                ncnn::VkMat packed_gpu, packed_staging, ple_norm;
                if (!fill_staging_upload(packed, packed_staging, slot.staging_allocator)
                    || !record_mapped_upload(packed_staging, packed_gpu, cmd, impl.opt)
                    || !residual_allocate(ple_norm, impl.ple.embedding_dimension, input.h, impl.context))
                {
                    return fail("PLE selected-row upload or workspace allocation");
                }
                ++uploads;

                const auto& grids = impl.ple_uses_iq ? impl.context->iq_grids() : packed_gpu;
                residual_record(impl.pipeline.get(), 7, impl.ple.embedding_dimension, heads, input.h, impl.ple.embedding_dimension,
                                0, 0, {packed_gpu, packed_gpu, packed_gpu, packed_gpu, packed_gpu, ple_norm, grids}, cmd,
                                impl.ple_encoding, impl.ple.embedding_dimension / heads, impl.ple_stride, impl.ple_group);

                ncnn::VkMat ple_key, ple_value;
                if (!impl.ple_key.record(ple_norm, ple_key, cmd, buffers)
                    || !impl.ple_value.record(ple_norm, ple_value, cmd, buffers))
                {
                    return fail("PLE key/value projection");
                }

                ncnn::VkMat key_normalized, query_normalized, gated;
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
                ncnn::VkMat conv_input, ple_query;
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
                                {ple_key, impl.key_norm, ple_key, ple_key, ple_key, key_normalized, ple_key}, cmd);
                residual_record(impl.pipeline.get(), 0, impl.hidden, impl.copies, input.h, expanded, impl.epsilon, impl.offset,
                                {input, impl.query_norm, input, input, input, query_normalized, input}, cmd);
                residual_record(impl.pipeline.get(), 5, impl.hidden, impl.copies, input.h, expanded, 0, 0,
                                {key_normalized, query_normalized, ple_value, ple_value, ple_value, gated, key_normalized}, cmd);
                residual_record(impl.pipeline.get(), 0, impl.hidden, impl.copies, input.h, expanded, impl.epsilon, impl.offset,
                                {gated, impl.conv_norm, gated, gated, gated, conv_input, gated}, cmd);
                // Snapshots keep the available prefix. Only the published
                // history needs new EOS padding for the next n-gram lookup.
                const auto update_history = [&](size_t rows) -> Span<const int32_t> {
                    const auto& prefix = cache.ple_token_history;
                    const size_t added = std::min(history.size(), rows);
                    const size_t kept = std::min(history.size() - added, prefix.size());
                    auto start = history.end() - added;
                    std::fill(history.begin(), start - kept, static_cast<int32_t>(impl.ple.eos_token_id));
                    std::copy(prefix.end() - kept, prefix.end(), start - kept);
                    std::copy(tokens.begin() + rows - added, tokens.begin() + rows, start);
                    return Span<const int32_t>(history).last(kept + added);
                };
                if (cache.transaction.active && cache.transaction.window && length)
                {
                    // Save each ring update so a partial commit can restore it.
                    if (!ple_state->d->capture_window_initial_locked(cmd))
                        return fail("PLE window initial snapshot");
                    next_slot = ple_state->d->slot;
                    for (size_t row = 0; row < tokens.size(); ++row)
                    {
                        const auto conv_row = row_view(conv_input, row, 1);
                        residual_record(impl.pipeline.get(), 6, impl.hidden, impl.copies, 1, expanded, 0, 0,
                                        {conv_row,
                                         row_view(gated, row, 1),
                                         impl.convolution_weight,
                                         row_view(input, row, 1),
                                         ple_state->d->convolution,
                                         row_view(ple_query, row, 1), conv_row},
                                        cmd, impl.ple.convolution_kernel_size, impl.ple.ngram_size, length, next_slot);
                        next_slot = (next_slot + 1) % length;
                        if (!ple_state->d->record_window_row_locked(cmd, next_slot))
                            return fail("PLE window transaction snapshot");
                        record_ple_window_row(cache, update_history(row + 1), next_slot);
                    }
                }
                else
                {
                    residual_record(impl.pipeline.get(), 6, impl.hidden, impl.copies, input.h, expanded, 0, 0,
                                    {conv_input, gated, impl.convolution_weight, input, ple_state->d->convolution, ple_query, conv_input}, cmd,
                                    impl.ple.convolution_kernel_size, impl.ple.ngram_size, length, ple_state->d->slot);
                    if (input.h > 1 && length != 0)
                    {
                        residual_record(impl.pipeline.get(), 8, impl.hidden, impl.copies, input.h, expanded, 0, 0,
                                        {conv_input, gated, impl.convolution_weight, input, ple_state->d->convolution, ple_query, conv_input}, cmd,
                                        impl.ple.convolution_kernel_size, impl.ple.ngram_size, length, ple_state->d->slot);
                    }
                    update_history(tokens.size());
                    next_slot = length == 0 ? 0 : static_cast<uint32_t>((ple_state->d->slot + tokens.size()) % length);
                    if (cache.transaction.active
                        && !ple_state->d->record_row_locked(cmd, tokens.size(), next_slot))
                    {
                        return fail("PLE transaction snapshot");
                    }
                }
                // The slot owns the PLE buffers until its fence signals.
                for (const auto* mat : {&input, &packed_gpu, &packed_staging, &ple_norm, &ple_key, &ple_value,
                                        &key_normalized, &query_normalized, &gated, &conv_input})
                    buffers.push_back(*mat);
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

            const auto commit = [&]() {
                for (unsigned i = 0; i < batch.count; ++i)
                {
                    if (!batch.prefix[i].delta.commit())
                        return false;
                }
                if (impl.delta ? !cur.delta.commit() : !cur.qsa.commit())
                    return false;

                if (ple)
                {
                    ple_state->d->slot = next_slot;
                    cache.ple_device_state = ple_state;
                    cache.ple_token_history.swap(history);
                    cache.ple->first_slot = next_slot;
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
                return true;
            };

            // MTP draft context appends and intermediate prompt tails have
            // no consumer for the last FFN. Drain and validate earlier banks.
            if (attn_only)
            {
                int ret = cmd.submit(previous.queue);
                if (!ret)
                    ret = wait_cmd(cmd, impl.context->device(), previous.queue);
                if (ret || !previous.validate())
                {
                    batch.mark_submit_failed();
                    if (impl.delta) cur.delta.mark_submit_failed();
                    if (ple_state) ple_state->d->valid = false;
                    cache.vulkan_attention_state_unknown = true;
                    return fail("attention submission or route validation");
                }
                if (!commit())
                {
                    cache.vulkan_attention_state_unknown = true;
                    return fail("attention cache commit");
                }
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

            // Streaming layers consume the route table on the host. Write
            // directly to staging unless the final FFN needs a cropped row.
            const bool mapped = !bank && (!last_only || tokens.size() == 1);
            if (mapped && !prepare_staging_batch(slot.download, tokens.size(), Router_vulkan::selected_columns(options.top_k), slot.staging_allocator))
                return fail("route metadata staging");
            if (!impl.router->record(normalized, options, cur.router, cmd, scratch, mapped ? &slot.download : nullptr))
                return fail("GPU router");
            ncnn::VkMat shared_output;
            FfnRecordStatistics_vulkan shared_stats;
            if (impl.shared_ffn
                && !impl.shared_ffn->record(normalized, shared_output, cmd, buffers, shared_stats,
                                            nullptr, nullptr, &cur.router.shared_gate_logits))
                return fail("shared FFN recording");

            // Preserve the full attention, router and shared FFN tiles. Only
            // the final token needs routed experts for last-token logits.
            if (last_only)
            {
                for (auto* mat : {&normalized, &residual, &ffn_inject, &cur.router.selected, &shared_output})
                {
                    if (mat->empty())
                        continue;
                    *mat = aligned_row_view(*mat, tokens.size() - 1, 1, cmd, impl.opt, impl.context, buffers);
                    if (mat->empty())
                        return fail("final FFN row");
                }
            }
            // All layers in this session OR invalid routes into one mapped word.
            if (bank && previous.validation.empty())
            {
                const uint32_t zero = 0;
                if (!fill_staging_values(&zero, 1, sizeof(zero), previous.validation, impl.context->staging_allocator()))
                    return fail("Expert bank validation");
            }
            const ncnn::VkMat* shared = impl.shared_ffn ? &shared_output : nullptr;
            ncnn::VkMat combined;
            // A failed packed binding needs the attention buffers to retire
            // before the expert allocations. Otherwise keep both in one command.
            const bool split = bank && !direct && impl.packed && !scratch;
            uint32_t bank_dispatches = 0;
            if (bank && !split)
            {
                bank_dispatches = bank->record(normalized, cur.router.selected, options.top_k, combined,
                                               previous.validation, cmd, buffers, shared, nullptr, !direct, scratch);
                if (!bank_dispatches && direct)
                    return fail("Expert bank recording");
            }

            ncnn::VkMat normalized_staging;
            if (host_input)
            {
                if (!prepare_staging_batch(normalized_staging, tokens.size(), impl.hidden, slot.staging_allocator)
                    || !record_staging_download(normalized, tokens.size(), impl.hidden,
                                                normalized_staging, cmd, impl.context->device(), impl.opt))
                {
                    return fail("normalized activation staging");
                }
            }

            const uint32_t selected_columns = cur.router.selected.w;
            const bool download = combined.empty();
            if (download && !mapped
                && (!prepare_staging_batch(slot.download, normalized.h, selected_columns, slot.staging_allocator)
                    || !record_row_copy(cur.router.selected, slot.download, cmd, impl.opt)))
            {
                return fail("route metadata staging");
            }

            if (defer_wait)
            {
                for (const auto* mat : {&input, &attention_input, &attention_inject, &attention_output, &normalized, &shared_output})
                    buffers.push_back(*mat);
            }
            auto& counters = impl.context->runtime_state();
            counters.batch_uploads += uploads;
            counters.batch_downloads += download + (host_input != nullptr);
            counters.dispatches += previous_dispatches + (ple ? 25 : 17)
                                   + shared_stats.dispatches + bank_dispatches;
            counters.int4_dispatches += shared_stats.int4_dispatches;
            if (extend)
            {
                previous.recording = std::move(transfer);
                previous.clear();
                previous.post = impl.ffn_hyper;
                previous.combined = std::move(combined);
                previous.residual = std::move(residual);
                previous.injection = std::move(ffn_inject);
                return true;
            }
            const auto* dev = impl.context->device();
            if (defer_wait && !impl.async && !previous.queue)
            {
                previous.queue = dev->acquire_queue(dev->info.compute_queue_family_index());
                if (!previous.queue)
                    return fail("compute queue unavailable");
            }
            const int submission_ret = cmd.submit(previous.queue);
            if (submission_ret || !previous.wait_inflight(defer_wait, defer_wait ? nullptr : &cmd))
            {
                if (!submission_ret && defer_wait)
                    (void)wait_cmd(cmd, dev, previous.queue);
                batch.mark_submit_failed();
                if (impl.delta)
                    cur.delta.mark_submit_failed();
                if (ple_state)
                    ple_state->d->valid = false;
                cache.vulkan_attention_state_unknown = true;
                return fail(submission_ret ? "Vulkan command submission" : "Vulkan command wait");
            }

            auto fail_publication = [&](const char* stage) noexcept {
                if (defer_wait)
                {
                    const int wait_ret = wait_cmd(cmd, dev, previous.queue);
                    if (wait_ret != 0)
                    {
                        batch.mark_submit_failed();
                        if (impl.delta) cur.delta.mark_submit_failed();
                    }
                }
                cache.vulkan_attention_state_unknown = true;
                if (ple_state)
                    ple_state->d->valid = false;
                return fail(stage);
            };

            try
            {
                if (download)
                {
                    auto decoded = Router_vulkan::decode_selected(slot.download, options, routes);
                    if (!decoded)
                        return fail_publication("invalid GPU route selection");
                }
                if (split)
                {
                    if (cmd.reset() != 0)
                        return fail_publication("prefill command reset");
                    auto selected = std::move(cur.router.selected);
                    if (impl.delta)
                        cur.delta.release_scratch();
                    else
                        cur.qsa.release_scratch();
                    cur.router.clear();
                    buffers.clear();
                    // The expert inputs, residual and FFN injection have separate owners.
                    for (auto* mat : {&input, &cross_normalized, &attention_input, &attention_inject, &attention_output,
                                      &ffn_normalized})
                        mat->release();
                    rearm_read(normalized);
                    rearm_read(selected);
                    rearm_read(shared_output);
                    bank_dispatches = bank->record(normalized, selected, options.top_k, combined,
                                                   previous.validation, cmd, buffers, shared, nullptr, true);
                    if (bank_dispatches)
                    {
                        if (submit_wait(cmd, impl.context->device()) != 0)
                            return fail_publication("Expert bank prefill");
                        ++impl.context->runtime_state().compute_submissions;
                    }
                }

                std::shared_ptr<DeviceTensor_vulkan> device_input, device_shared;
                if (combined.empty())
                {
                    // Both commands have retired. Reuse only unshared wrappers
                    // and leave outstanding consumer views untouched.
                    previous.pending.reset();
                    device_input = previous.normalized.use_count() == 1 ? std::move(previous.normalized)
                                                                        : std::make_shared<DeviceTensor_vulkan>();
                    if (!device_input->assign_completed(normalized, impl.context))
                        return fail_publication("normalized device publication");
                    if (impl.shared_ffn)
                    {
                        device_shared = previous.shared.use_count() == 1 ? std::move(previous.shared)
                                                                         : std::make_shared<DeviceTensor_vulkan>();
                        if (!device_shared->assign_completed(shared_output, impl.context))
                            return fail_publication("shared FFN device publication");
                    }
                }
                if (host_input)
                {
                    host_input->reset(tokens.size(), impl.hidden, false);
                    if (!copy_staging_to_cpu_batch(normalized_staging, *host_input))
                        return fail_publication("normalized activation download");
                }
                if (!commit())
                    return fail_publication("attention cache commit");

                if (defer_wait)
                {
                    previous.inflight_lease = std::move(transfer);
                    previous.active_slot ^= 1u;
                }

                previous.clear();
                previous.post = impl.ffn_hyper;
                previous.combiner = impl.combiner;
                previous.normalized = std::move(device_input);
                previous.shared = std::move(device_shared);
                previous.combined = std::move(combined);
                previous.residual = std::move(residual);
                previous.injection = std::move(ffn_inject);
            }
            catch (...)
            {
                if (defer_wait && previous.active_slot == slot_index)
                {
                    if (wait_cmd(cmd, dev, previous.queue) != 0)
                    {
                        batch.mark_submit_failed();
                        if (impl.delta) cur.delta.mark_submit_failed();
                    }
                }
                cache.vulkan_attention_state_unknown = true;
                if (ple_state)
                    ple_state->d->valid = false;
                throw;
            }

            ++counters.compute_submissions;
            return true;
        }();
    }
    catch (...)
    {
        if (previous.active_slot == slot_index)
            batch.clear();
        command_mutex.unlock();
        throw;
    }
    if (previous.active_slot == slot_index && !previous.recording.valid())
        batch.clear();
    command_mutex.unlock();
    if (append)
        previous.pins.clear();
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

    const bool has_shared = static_cast<bool>(shared);
    if (!workspace.d->pending.prepare(inputs, rows, columns, nullptr, std::move(shared)))
        return false;

    workspace.d->pending_dispatches = inputs.size() + (has_shared ? 1 : 0);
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

    auto& ws = *workspace.d;
    Mutex& command_mutex = ws.context->command_mutex();

    // On a single queue, the head can use the free slot while the last layer runs.
    const bool overlap = ws.decode && ws.inflight_lease.valid();
    if (!overlap)
    {
        command_mutex.lock();
        const bool valid = ws.validate();
        command_mutex.unlock();
        if (!valid)
            return false;
        if (!produce_logits && !pre_head_hidden)
            return true;
    }

    if (!head_layer || head_layer->d->context != ws.context)
        return false;
    auto& head = *head_layer->d;

    const bool append = ws.recording.valid();
    auto transfer = append ? std::move(ws.recording) : head.context->acquire_transfer_slot();
    auto& slot = transfer.slot();
    const auto run = [&]() -> bool {
        if (!append && slot.command_used && slot.command->reset() != 0)
            return false;
        slot.command_used = true;
        auto& cmd = *slot.command;

        auto& buffers = ws.slots[ws.active_slot].tail.buffers;
        // Any previous recording on this slot has been reset above.
        buffers.clear();
        ncnn::VkMat hidden;
        ncnn::VkMat reduced;
        ncnn::VkMat unused_injection;
        ncnn::VkMat normalized;
        ncnn::VkMat output;
        ncnn::VkMat pre_head_staging;
        uint64_t uploads = 0;
        if (!ws.record_hidden(hidden, cmd, buffers, uploads, normalized))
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
        if (overlap && !ws.validate())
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
        counters.dispatches += ws.pending_dispatches + (produce_logits ? (1 + 6 + (head.final_norm ? 1 : 0)) : 0);

        // Logits and pre-head hidden states have been copied out after the command fence.
        buffers.clear();
        return true;
    };

    bool ok;
    command_mutex.lock();
    try
    {
        ok = run();
    }
    catch (...)
    {
        command_mutex.unlock();
        throw;
    }
    command_mutex.unlock();
    return ok;
}

} // namespace moe
} // namespace ncnn
