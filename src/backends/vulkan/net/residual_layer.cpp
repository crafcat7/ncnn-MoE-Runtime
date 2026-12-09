#include "backends/vulkan/net/residual_layer.h"

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/expert/shared_ffn.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/gatedresidual_vulkan.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/layer/router_vulkan.h"
#include "backends/vulkan/linear/linear.h"
#include "graph/compiledmodel.h"
#include "kernels/mxfp4.h"
#include "kernels/qnk.h"
#include "kernels/statecache.h"

#include <command.h>
#include <gpu.h>
#include <pipeline.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <mutex>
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
};

PleState_vulkan::PleState_vulkan()
    : d(new Implementation)
{
}

PleState_vulkan::~PleState_vulkan()
{
    if (d->context)
    {
        const std::lock_guard<std::mutex> lock(d->context->command_mutex());
        d->convolution.release();
        d->tx_initial.release();
        d->tx_rows.clear();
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
    const std::lock_guard<std::mutex> lock(d->context->command_mutex());
    return d->begin_transaction_locked(expected_rows, true);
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
        const std::lock_guard<std::mutex> lock(d->context->command_mutex());
        ncnn::VkCompute cmd(d->context->device());
        rearm_read(d->tx_initial);
        cmd.record_clone(d->tx_initial, d->convolution, d->opt);
        if (submit_wait(cmd, d->context->device()) != 0)
            return false;
        d->slot = d->tx_initial_slot;
        return true;
    }
    const size_t snapshot_index = committed_rows - 1;
    if (snapshot_index >= d->tx_rows.size() || d->tx_rows[snapshot_index].empty())
        return false;
    const std::lock_guard<std::mutex> lock(d->context->command_mutex());
    ncnn::VkCompute cmd(d->context->device());
    rearm_read(d->tx_rows[snapshot_index]);
    cmd.record_clone(d->tx_rows[snapshot_index], d->convolution, d->opt);
    if (submit_wait(cmd, d->context->device()) != 0)
        return false;
    d->slot = d->tx_slots[snapshot_index];
    return true;
}

void PleState_vulkan::complete_transaction() noexcept
{
    if (d->context)
    {
        const std::lock_guard<std::mutex> lock(d->context->command_mutex());
        d->tx_initial.release();
        d->tx_rows.clear();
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
    ActivationBuffer normalized_host;
    ActivationBuffer selected;

    std::shared_ptr<VulkanContext> context;
    std::shared_ptr<GatedResidual_vulkan> post;
    std::shared_ptr<MoeCombine_vulkan> combiner;
    std::shared_ptr<MoeCombinePending_vulkan> pending;
    uint64_t pending_dispatches = 0;
    std::vector<ncnn::VkMat> buffers;
    ActivationBuffer packed;
    std::vector<int32_t> history;
    ncnn::VkMat residual;
    ncnn::VkMat injection;

    bool record_hidden(ncnn::VkMat& result,
                       ncnn::VkCompute& cmd,
                       std::vector<ncnn::VkMat>& storage,
                       uint64_t& uploads)
    {
        if (!pending || !post || !combiner)
            return false;

        ncnn::VkMat combined;
        rearm_read(residual);
        rearm_read(injection);
        if (!combiner->record(*pending, combined, cmd, storage, uploads)
            || !post->record_post(combined, residual, injection, result, cmd))
        {
            return false;
        }
        storage.push_back(combined);
        return true;
    }

    void clear()
    {
        pending_dispatches = 0;
        normalized.reset();
        shared.reset();
        normalized_host.clear();
        pending.reset();
        residual.release();
        injection.release();
        buffers.clear();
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
        const std::lock_guard<std::mutex> lock(context->command_mutex());
        d->clear();
    }
    else
    {
        d->clear();
    }
    d->post.reset();
    d->combiner.reset();
    d->context.reset();
}

bool GatedResidualWorkspace_vulkan::active() const noexcept
{
    return d->context && d->post && !d->residual.empty();
}

const std::shared_ptr<const DeviceTensor_vulkan>& GatedResidualWorkspace_vulkan::device_input() const noexcept
{
    return d->normalized;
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
    std::shared_ptr<MoeCombine_vulkan> combiner;
    std::shared_ptr<QnkLinear_vulkan> ple_key;
    std::shared_ptr<QnkLinear_vulkan> ple_value;
    std::shared_ptr<QnkLinear_vulkan> lm_head;
    std::shared_ptr<RmsNorm_vulkan> final_norm;
    std::shared_ptr<ncnn::Pipeline> pipeline;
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
        const std::lock_guard<std::mutex> lock(d->context->command_mutex());
        d->key_norm.release();
        d->query_norm.release();
        d->conv_norm.release();
        d->convolution_weight.release();
    }
}

std::shared_ptr<GatedResidualLayer_vulkan> GatedResidualLayer_vulkan::create(const CompiledModel& model, const CompiledLayerPlan& layer)
{
    auto result = std::shared_ptr<GatedResidualLayer_vulkan>(new GatedResidualLayer_vulkan);
    auto& impl = *result->d;
    impl.weights = &model.weights;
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
    if (layer.attention.kind == AttentionKind::GatedDeltaNet)
        impl.delta = model.operators.at(layer.attention.gated_delta_vulkan_operator).gated_delta;
    else
        impl.qsa = model.operators.at(layer.attention.vulkan_attention_operator).qsa_attention;

    impl.router = Router_vulkan::create(model.weights.at(layer.moe.router_weight),
                                        layer.moe.router_bias == invalid_tensor_handle ? nullptr : &model.weights.at(layer.moe.router_bias),
                                        layer.moe.router_selection_bias == invalid_tensor_handle ? nullptr : &model.weights.at(layer.moe.router_selection_bias),
                                        layer.vulkan_device_index, model.vulkan_runtime, model.opt.optimization_flags);
    impl.combiner = MoeCombine_vulkan::create(impl.context);
    if (!impl.router || !impl.combiner)
        return {};
    if (layer.moe.has_shared_expert)
        impl.shared_ffn = SharedFfn_vulkan::create(model, layer.moe);

    if (impl.ple.enabled())
    {
        impl.ple_key = QnkLinear_vulkan::create(model.weights.at(impl.ple.key_weight), nullptr,
                                                layer.vulkan_device_index, model.vulkan_runtime,
                                                model.opt.optimization_flags);
        impl.ple_value = QnkLinear_vulkan::create(model.weights.at(impl.ple.value_weight), nullptr,
                                                  layer.vulkan_device_index, model.vulkan_runtime,
                                                  model.opt.optimization_flags);
        if (!impl.ple_key || !impl.ple_value)
            return {};

        const std::lock_guard<std::mutex> lock(impl.context->command_mutex());
        impl.pipeline = residual_pipeline(impl.context, impl.opt);
        if (!impl.pipeline)
            return {};

        ncnn::VkCompute cmd(impl.context->device());
        if (!residual_float_weight(model.weights.at(impl.ple.key_norm_weight), impl.key_norm, cmd, impl.opt)
            || !residual_float_weight(model.weights.at(impl.ple.query_norm_weight), impl.query_norm, cmd, impl.opt)
            || !residual_float_weight(model.weights.at(impl.ple.convolution_norm_weight), impl.conv_norm, cmd, impl.opt)
            || !residual_float_weight(model.weights.at(impl.ple.convolution_weight), impl.convolution_weight, cmd, impl.opt)
            || submit_wait(cmd, impl.context->device()) != 0)
        {
            return {};
        }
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
    impl.lm_head = model.operators.at_weight(model.lm_head_weight).qnk;
    if (!impl.lm_head)
    {
        impl.lm_head = QnkLinear_vulkan::create(model.weights.at(model.lm_head_weight), nullptr,
                                                model.opt.vulkan_device_index, model.vulkan_runtime,
                                                model.opt.optimization_flags);
    }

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

    if (!impl.lm_head)
        return {};
    return result;
}

static bool ple_rows(const WeightStore& weights,
                     const PleBlockPlan& plan,
                     std::span<const uint64_t> shard_ends,
                     std::span<const int32_t> tokens,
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
    const size_t bytes = first.dtype == DType::BFloat16  ? dimension * sizeof(uint16_t)
                         : first.dtype == DType::Float32 ? dimension * sizeof(float)
                         : first.dtype == DType::MxFp4   ? (dimension % 32 == 0 ? static_cast<size_t>(dimension / 32) * 17 : 0)
                                                         : qnk_storage_bytes(first.dtype, 1, dimension);
    if (bytes == 0 || bytes > std::numeric_limits<uint32_t>::max() - 3)
        return false;

    stride = static_cast<uint32_t>((bytes + 3) / 4 * 4);
    switch (first.dtype)
    {
    case DType::Float32: encoding = 0; break;
    case DType::Q4_0: encoding = 2; break;
    case DType::Q4_1: encoding = 3; break;
    case DType::Q5_0: encoding = 6; break;
    case DType::Q5_1: encoding = 7; break;
    case DType::Q8_0: encoding = 8; break;
    case DType::IQ4NL: encoding = 20; break;
    case DType::IQ4XS: encoding = 23; break;
    case DType::BFloat16: encoding = 30; break;
    case DType::MxFp4: encoding = 39; break;
    case DType::NvFp4: encoding = 40; break;
    default: return false;
    }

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
                int64_t remainder = std::bit_cast<int64_t>(mixed) % sizes[head];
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
                        || !pack_gguf_mxfp4(std::span<const uint8_t>(table.mxfp4_blocks.data() + offset * 16, blocks * 16),
                                            std::span<const uint8_t>(table.mxfp4_scales.data() + offset, blocks),
                                            {reinterpret_cast<uint8_t*>(destination.data()), bytes}))
                    {
                        return false;
                    }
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
                                        std::span<const int32_t> tokens,
                                        uint64_t position,
                                        LayerCache& cache,
                                        const ExpertDispatchOptions& options,
                                        ExpertDispatchPlan& routes,
                                        GatedResidualWorkspace_vulkan& workspace,
                                        std::string& error,
                                        std::span<const int64_t> mrope_positions,
                                        bool download_normalized,
                                        bool attention_only) const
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
    const std::lock_guard<std::mutex> lock(impl.context->command_mutex());

    if (slot.command_used && slot.command->reset() != 0)
        return fail("command buffer reset");
    slot.command_used = true;
    auto& cmd = *slot.command;

    auto& buffers = previous.buffers;
    // The old recording is reset (or unused), so its retained buffers can be dropped.
    buffers.clear();
    buffers.reserve(16);
    // Keep the owner available for workspace.reset() if recording fails before publication.
    previous.context = impl.context;

    RecurrentWork_vulkan delta_work;
    QsaAttentionWork_vulkan qsa_work;
    RouterWorkspace_vulkan router_work;
    uint64_t uploads = 0;
    ncnn::VkMat input;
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
        if (!previous.record_hidden(input, cmd, buffers, uploads))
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

        residual_record(impl.pipeline.get(), 7, impl.ple.embedding_dimension, heads, input.h, impl.ple.embedding_dimension,
                        0, 0, {packed_gpu, packed_gpu, packed_gpu, packed_gpu, packed_gpu, ple_norm}, cmd,
                        encoding, impl.ple.embedding_dimension / heads, stride);
        if (!impl.ple_key->record_forward(ple_norm, ple_key, cmd)
            || !impl.ple_value->record_forward(ple_norm, ple_value, cmd))
        {
            return fail("PLE key/value projection");
        }

        ncnn::VkMat key_normalized;
        ncnn::VkMat query_normalized;
        if (!residual_allocate(key_normalized, expanded, input.h, impl.context)
            || !residual_allocate(query_normalized, expanded, input.h, impl.context)
            || !residual_allocate(gated, expanded, input.h, impl.context)
            || !residual_allocate(conv_input, expanded, input.h, impl.context)
            || !residual_allocate(ple_query, expanded, input.h, impl.context))
        {
            return fail("PLE workspace allocation");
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
        buffers.insert(buffers.end(), {input, key_normalized, query_normalized});
        input = ple_query;
    }

    if (!impl.attention_hyper->record_pre(input, attention_input, attention_inject, cmd, buffers))
        return fail("attention gated residual pre");

    if (impl.delta)
    {
        if (!impl.delta->record_forward(attention_input, cache, tokens.size(), attention_output, cmd, delta_work))
            return fail("Gated DeltaNet recording");
    }
    else if (!impl.qsa->record_forward(attention_input, cache, position, attention_output, cmd, qsa_work, mrope_positions))
    {
        return fail("QSA recording");
    }

    // MTP draft context appends only record Attention and commit its cache
    // before the FFN half of the chain.
    if (attention_only)
    {
        if (submit_wait(cmd, impl.context->device()) != 0)
        {
            if (impl.delta)
                delta_work.mark_submit_failed();
            cache.vulkan_attention_state_unknown = true;
            return fail("Vulkan command submission");
        }
        if (impl.delta ? !delta_work.commit() : !qsa_work.commit())
            return fail("attention cache commit");
        previous.clear();
        auto& counters = impl.context->runtime_state();
        ++counters.compute_submissions;
        counters.batch_uploads += uploads;
        counters.dispatches += previous_dispatches + 1;
        return true;
    }

    if (!impl.attention_hyper->record_post(attention_output, input, attention_inject, residual, cmd)
        || !impl.ffn_hyper->record_pre(residual, normalized, ffn_inject, cmd, buffers)
        || !impl.router->record(normalized, options, router_work, cmd))
    {
        return fail("attention post, FFN pre or GPU router");
    }

    ncnn::VkMat shared_output;
    FfnRecordStatistics_vulkan shared_stats;
    if (impl.shared_ffn
        && !impl.shared_ffn->record(normalized, shared_output, cmd, buffers, shared_stats))
    {
        return fail("shared FFN recording");
    }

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

    const uint32_t selected_columns = Router_vulkan::selected_columns(options.top_k);
    if (!prepare_staging_batch(slot.download, tokens.size(), selected_columns, slot.staging_allocator)
        || !record_staging_download(router_work.selected, tokens.size(), selected_columns,
                                    slot.download, cmd, impl.context->device(), impl.router->option()))
    {
        return fail("route metadata staging");
    }

    if (submit_wait(cmd, impl.context->device()) != 0)
    {
        if (impl.delta)
            delta_work.mark_submit_failed();
        if (ple_state)
            ple_state->d->valid = false;
        cache.vulkan_attention_state_unknown = true;
        return fail("Vulkan command submission");
    }

    struct PublicationGuard
    {
        LayerCache& cache;
        bool* ple_valid;
        bool committed = false;

        ~PublicationGuard()
        {
            if (!committed)
            {
                cache.vulkan_attention_state_unknown = true;
                if (ple_valid)
                    *ple_valid = false;
            }
        }
    } publication{cache, ple_state ? &ple_state->d->valid : nullptr};

    previous.selected.reset(tokens.size(), selected_columns, false);
    auto device_input = std::make_shared<DeviceTensor_vulkan>();
    if (!copy_staging_to_cpu_batch(slot.download, previous.selected))
        return fail("route metadata download");

    ActivationBuffer downloaded_normalized;
    if (download_normalized)
    {
        downloaded_normalized.reset(tokens.size(), impl.hidden, false);
        if (!copy_staging_to_cpu_batch(normalized_staging, downloaded_normalized))
            return fail("normalized activation download");
    }

    auto decoded = Router_vulkan::decode_selected(previous.selected, options, routes);
    if (!decoded)
    {
        error = "GPU route selection: " + decoded.error().message;
        return false;
    }

    if (!device_input->assign_completed(normalized, impl.context))
        return fail("normalized device publication");
    std::shared_ptr<DeviceTensor_vulkan> device_shared;
    if (impl.shared_ffn)
    {
        device_shared = std::make_shared<DeviceTensor_vulkan>();
        if (!device_shared->assign_completed(shared_output, impl.context))
            return fail("shared FFN device publication");
    }
    if (impl.delta ? !delta_work.commit() : !qsa_work.commit())
        return fail("attention cache commit");

    if (impl.ple.enabled())
    {
        ple_state->d->slot = next_slot;
        cache.ple_device_state = ple_state;
        cache.ple_token_history.swap(history);
        cache.ple_first_slot = next_slot;
        cache.device_allocated_size += ple_state->allocated_bytes() - old_ple_bytes;
        if (cache.transaction.active)
        {
            ple_state->d->tx_recorded_rows += tokens.size();
            for (size_t row = 0; row < tokens.size(); ++row)
                record_ple_cache_row(cache);
        }
    }

    // The fence completed; clear recorded buffers before publishing the next workspace state.
    previous.clear();
    previous.context = impl.context;
    previous.post = impl.ffn_hyper;
    previous.combiner = impl.combiner;
    previous.normalized = std::move(device_input);
    previous.shared = std::move(device_shared);
    previous.normalized_host = std::move(downloaded_normalized);
    previous.residual = std::move(residual);
    previous.injection = std::move(ffn_inject);
    publication.committed = true;

    auto& counters = impl.context->runtime_state();
    ++counters.compute_submissions;
    counters.batch_uploads += uploads;
    counters.batch_downloads += download_normalized ? 2 : 1;
    counters.dispatches += previous_dispatches + (impl.ple.enabled() ? 25 : 17) + shared_stats.dispatches;
    counters.int4_dispatches += shared_stats.int4_dispatches;
    return true;
}

bool GatedResidualLayer_vulkan::defer_combine(std::span<const MoeCombineInput_vulkan> inputs,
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

    const std::lock_guard<std::mutex> lock(workspace.d->context->command_mutex());
    workspace.d->pending = std::move(pending);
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
    if (!head_layer || !workspace.active())
        return false;
    if (!produce_logits && !pre_head_hidden)
        return true;

    auto& head = *head_layer->d;
    if (head.context != workspace.d->context)
        return false;

    auto transfer = head.context->acquire_transfer_slot();
    auto& slot = transfer.slot();
    const std::lock_guard<std::mutex> lock(head.context->command_mutex());

    if (slot.command_used && slot.command->reset() != 0)
        return false;
    slot.command_used = true;
    auto& cmd = *slot.command;

    auto& buffers = workspace.d->buffers;
    // Any previous recording on this slot has been reset above.
    buffers.clear();
    ncnn::VkMat hidden;
    ncnn::VkMat reduced;
    ncnn::VkMat unused_injection;
    ncnn::VkMat normalized;
    ncnn::VkMat output;
    ncnn::VkMat pre_head_staging;
    uint64_t uploads = 0;
    if (!workspace.d->record_hidden(hidden, cmd, buffers, uploads))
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

        if (!head.lm_head->record_forward(normalized, output, cmd))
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
}

} // namespace moe
} // namespace ncnn
