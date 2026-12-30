#ifndef NCNN_MOE_SESSIONSTATE_H
#define NCNN_MOE_SESSIONSTATE_H

#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/net/latent_layer.h"
#include "backends/vulkan/layer/moecombine_vulkan.h"
#include "backends/vulkan/net/residual_layer.h"
#include "backends/vulkan/net/segment.h"
#include "kernels/attention.h"
#include "kernels/gateddeltanet.h"
#include "kernels/mamba2.h"
#include "kernels/hyperconnection.h"
#include "kernels/ops.h"
#include "kernels/statecache.h"
#include "cpu.h"
#include "expertbackend.h"
#include "storage/expertcache.h"

#include "graph/router.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class WeightStore;

struct SessionStatistics;

struct ExpertWorkspace
{
    ActivationBuffer projection;
    ActivationBuffer gate;
    ActivationBuffer quantized_input;
    std::vector<ExpertStatus> results;
};

struct ExpertState
{
    ExpertBatch batch;
    ActivationBuffer input;
    ActivationBuffer output;
    DeviceTensor_vulkan device_output;
    ExpertCacheLease lease;
    uint64_t cache_wait_us = 0;

    void prepare(ExpertBatch& next_batch)
    {
        // Consume next_batch.routes and return the old buffer for dispatch reuse.
        batch.expert_id = next_batch.expert_id;
        batch.routes.swap(next_batch.routes);
        next_batch.routes.clear();
        cache_wait_us = 0;
    }
};

struct LayerState
{
    ActivationBuffer normalized;
    std::shared_ptr<ResidentFfnRegion_vulkan> region;
    std::shared_ptr<const DeviceTensor_vulkan> normalized_device;
    std::shared_ptr<const DeviceTensor_vulkan> combined_device;
    ActivationBuffer router_logits;
    ActivationBuffer shared_expert_output;
    std::shared_ptr<const DeviceTensor_vulkan> shared_expert_device_output;
    std::unique_ptr<ExpertWorkspace> shared;
    ExpertDispatchPlan dispatch_plan;
    // Keep inactive slots too, so changing route counts does not free buffers.
    std::vector<ExpertState> expert_slots;
    size_t active_expert_count = 0;
    bool require_device_execution = false;

    void resize_experts(size_t count)
    {
        if (expert_slots.size() < count)
            expert_slots.resize(count);
        active_expert_count = count;
    }

    Span<ExpertState> active_experts() noexcept
    {
        return {expert_slots.data(), active_expert_count};
    }

    Span<const ExpertState> active_experts() const noexcept
    {
        return {expert_slots.data(), active_expert_count};
    }

    void reset()
    {
        // Empty shared output means Shared Expert has not run for this pass.
        shared_expert_output.clear();
        shared_expert_device_output.reset();
        normalized_device.reset();
        combined_device.reset();
        region.reset();
        for (ExpertState& active : active_experts())
        {
            active.lease = {};
            active.device_output.reset();
        }
        require_device_execution = false;
    }
};

struct ExpertScratch
{
    std::vector<ExpertWorkspace> expert_workspaces;
    std::unique_ptr<Mxfp4Scratch> kernels;
    std::vector<Mxfp4Task> decode_tasks;
    std::vector<size_t> pending_indices;
    std::vector<size_t> ready_indices;
    std::vector<ExpertCachePairRequest> cache_requests;
    std::vector<ExpertCacheLease> cache_leases;
    std::vector<ExpertStatus> backend_status;
    std::vector<ExpertRequest> backend_requests;
    std::unique_ptr<ExpertSubmission> idle_submission;
    std::unique_ptr<ExpertDemandSubmission> idle_upload;
    // Recycle only regions whose last wave has finished and published.
    std::shared_ptr<ResidentFfnRegion_vulkan> region;
    // Final arrays are consumed synchronously before the next wait. Pending
    // submissions keep their own reservations and never borrow this storage.
    std::vector<ExpertStatus> backend_results;
    // The upload takes ownership of the requested weights at submission.
    std::vector<ExpertDemandRequest> wave_demands;
    std::vector<MoeCombineInput_vulkan> combine_inputs;
    std::vector<ExpertRoute> identity_routes;
    // Nonempty only when the backend published all routed rows.
    ActivationBuffer aggregate;

    void prepare_queues(size_t count, bool reserve_cache)
    {
        ready_indices.clear();
        pending_indices.clear();
        cache_requests.clear();
        ready_indices.reserve(count);
        if (!reserve_cache) return;
        pending_indices.reserve(count);
        cache_requests.reserve(count);
    }
};

// A session and a staged batch each own their forward buffers. KV and
// recurrent caches always belong to the individual sessions.
struct ForwardWorkspace
{
    LayerState execution_state;
    ExpertScratch expert_scratch;
    AttentionScratch attention_scratch;
    LatentLayerWorkspace_vulkan latent_layer;
    GpuSegmentWorkspace_vulkan gpu_segment;
    std::vector<uint64_t> attention_positions;
    std::vector<LayerCache*> attention_caches;
    ActivationBuffer hidden;
    ActivationBuffer logits;
    ActivationBuffer staged_merged;
    ActivationBuffer staged_output;
    std::vector<uint32_t> explicit_expert_ids;
    std::vector<uint8_t> vision_mask;
    // Full-bank routing spans are borrowed only through forward_resident.
    std::vector<std::vector<uint32_t>> bank_ids;
    std::vector<ExpertDispatchOptions> bank_options;

    // Attention finishes its mix before the FFN starts the next one.
    HyperConnectionScratch& hc()
    {
        if (!hyper_scratch)
            hyper_scratch.reset(new HyperConnectionScratch);
        return *hyper_scratch;
    }

private:
    std::unique_ptr<HyperConnectionScratch> hyper_scratch;
};

struct BatchWorkspace : ForwardWorkspace
{
    std::vector<int32_t> input_ids;
    std::vector<ActivationBuffer> rows;
    std::vector<GatedDeltaBatchEntry> gated_delta_entries;
    std::vector<GatedDeltaBatchEntry_vulkan> gated_delta_device_entries;
#if NCNN_MOE_WITH_VULKAN
    std::vector<AttentionWork_vulkan> attention_work;
#endif
};

struct CompiledModel;
struct CompiledLayerPlan;

struct RouterHistory
{
    uint32_t top_k = 0;
    uint32_t width = 0;
    uint64_t decisions = 0;
    uint64_t last_adjustment = 0;
};

// A session can have one outstanding prediction. Its input and route plan
// stay separate from the layer that is currently executing.
struct RouterPrediction
{
    const CompiledModel* model = nullptr;
    const CompiledLayerPlan* target = nullptr;
    uint32_t width = 0;
    ActivationBuffer input;
    ActivationBuffer logits;
    ExpertDispatchPlan plan;
    std::vector<RouterHistory> history;
    std::vector<uint32_t> ids;
    // The caller resolves the current layer while the worker predicts the next.
    std::vector<uint32_t> predicted;
    std::vector<StringView> demanded;
    Result<void> result;
    std::unique_ptr<CpuTaskWorker> worker;
};

// Only draft execution and verification need these rows. The input token IDs
// are borrowed from the prompt or the verified prefix for the current call.
struct DraftState
{
    ActivationBuffer hidden;
    ActivationBuffer pending;
    ActivationBuffer input;
    ActivationBuffer previous;
    uint64_t position = 0;
    uint64_t pending_position = 0;
    bool enabled = false;
};

class SessionState : public ForwardWorkspace
{
public:
    bool prepare(const CompiledModel& model, size_t rows, uint64_t position, uint64_t reserve, size_t resident);

    std::vector<LayerCache> layers;
    std::vector<LayerCache> speculative_layers;
    GatedResidualWorkspace_vulkan gated_residual_layer;
    std::unique_ptr<GatedDeltaScratch> gated_delta;
    std::unique_ptr<Mamba2Scratch> mamba2;
    std::unique_ptr<RouterPrediction> prediction;
    DraftState draft;
    uint64_t planned_context = 0;
    // Conservative marker armed before execution and cleared after commit/reset.
    bool execution_failed = false;

private:
    void prepare_draft(const CompiledModel& model, size_t rows, uint64_t position, uint64_t context);
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_SESSIONSTATE_H
