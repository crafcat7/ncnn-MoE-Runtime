#ifndef NCNN_MOE_EXPERTBACKEND_VULKAN_H
#define NCNN_MOE_EXPERTBACKEND_VULKAN_H

#include "engine/expertbackend.h"
#include "backends/vulkan/vulkan.h"
#include "backends/vulkan/expert/ffn_region.h"
#include "storage/expertcache_victim.h"
#include "storage/expertresidency.h"
#include "ncnn/moe/compat.h"

#if NCNN_MOE_WITH_VULKAN
#include "backends/vulkan/core/tensor.h"
#include "backends/vulkan/linear/qnk.h"
#include <mat.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#endif // NCNN_MOE_WITH_VULKAN

namespace ncnn {

#if NCNN_MOE_WITH_VULKAN
class Pipeline;
class VkBlobAllocator;
#endif // NCNN_MOE_WITH_VULKAN

namespace moe {

#if NCNN_MOE_WITH_VULKAN
class VulkanContext;
struct CompiledModel;
struct VkTransferSlot;
class Mxfp4Expert_vulkan;
class Bfloat16Expert_vulkan;
class Float8Expert_vulkan;
class VkWeightBatch;
class MoeCombine_vulkan;
class VkStagingAllocator;

class VulkanExpertVictimCache final : public ExpertVictimCache
{
public:
    VulkanExpertVictimCache(std::shared_ptr<VulkanContext> _context, uint64_t _cache_size,
                            uint64_t physical_limit_bytes = 0);

    ~VulkanExpertVictimCache() override;

    void admit(std::string key, std::shared_ptr<const TensorData> gate_up, std::shared_ptr<const TensorData> down,
               ExpertVictimExecutionMetadata execution) override;

    void set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator) override;

    struct DeviceOperationLease
    {
        std::shared_ptr<Mxfp4Expert_vulkan> operation;
        std::shared_ptr<const void> pin;
    };

    Optional<DeviceOperationLease> find_device_operation(StringView key);

    void touch_device_operations(Span<const StringView> keys);

    Optional<ExpertVictimPair> restore(const std::string& key, const TensorData& gate_up_source, const TensorData& down_source) override;

    void wait_for_background_work() override;

    ExpertVictimCacheStatistics statistics() const override;

    uint64_t capacity() const noexcept override;

private:
    static uint64_t reclaim_vram_callback(uint64_t target, void* userdata);
    uint64_t reclaim_vram(uint64_t target);
    struct DeviceEntry
    {
        std::shared_ptr<ncnn::VkBlobAllocator> weight_allocator;
        ncnn::VkMat data;
        ResidencyRegistration residency_token{true};
        std::shared_ptr<Mxfp4Expert_vulkan> operation;
        uint64_t size = 0;
        // MXFP4 keeps separate block/scale segments so the device operation can
        // alias them; Qn_K and BF16 keep one raw payload segment per matrix.
        DType dtype = DType::MxFp4;
        uint64_t gate_blocks_size = 0;
        uint64_t gate_scales_size = 0;
        uint64_t down_blocks_size = 0;
        uint64_t down_scales_size = 0;
        uint64_t gate_blocks_offset = 0;
        uint64_t gate_scales_offset = 0;
        uint64_t down_blocks_offset = 0;
        uint64_t down_scales_offset = 0;
        uint32_t gate_output_columns = 0;
        uint32_t gate_input_columns = 0;
        uint32_t down_output_columns = 0;
        uint32_t down_input_columns = 0;
        bool qnk_interleave_rows = true;
        std::vector<uint32_t> gate_input_column_indices;
        std::vector<uint32_t> down_input_column_indices;
        uint64_t used_at = 0;
        ExpertVictimExecutionMetadata execution;
        bool operation_attempted = false;
    };

    struct PendingAdmission
    {
        std::string key;
        std::shared_ptr<const TensorData> gate_up;
        std::shared_ptr<const TensorData> down;
        DType dtype = DType::MxFp4;
        uint64_t size = 0;
        uint64_t gate_blocks_offset = 0;
        uint64_t gate_scales_offset = 0;
        uint64_t down_blocks_offset = 0;
        uint64_t down_scales_offset = 0;
        ExpertVictimExecutionMetadata execution;
    };

    struct DownloadSlot
    {
        Mutex mutex;
        ncnn::VkAllocator* staging_allocator = nullptr;
        ncnn::VkMat staging;
    };

    static bool append_segment(uint64_t size, uint64_t alignment, uint64_t& cursor, uint64_t& offset);

    static MxFp4ByteBuffer copy_bytes(const uint8_t* source, uint64_t offset, uint64_t byte_count);

    static void materialize(const DeviceEntry& entry, const TensorData& gate_up_source, const TensorData& down_source, const uint8_t* source,
                            ExpertVictimPair& restored);

    std::shared_ptr<DeviceEntry> upload(const PendingAdmission& admission);

    bool download(const DeviceEntry& entry, const TensorData& gate_up_source, const TensorData& down_source, ExpertVictimPair& restored);

    void worker_loop();

    std::shared_ptr<VulkanContext> context;
    std::shared_ptr<ncnn::VkBlobAllocator> weight_allocator;
    std::shared_ptr<ExpertResidencyCoordinator> residency_coordinator;
    // Bounds both resident data and queued host-weight references.
    uint64_t cache_size = 0;
    ncnn::VkAllocator* upload_staging_allocator = nullptr;
    mutable Mutex mutex;
    ConditionVariable work_available;
    ConditionVariable idle;
    std::deque<PendingAdmission> pending;
    std::unordered_set<std::string> pending_keys;
    std::unordered_map<std::string, std::shared_ptr<DeviceEntry>> entries;
    uint64_t pending_size = 0;
    uint32_t active_admissions = 0;
    uint64_t resident_size = 0;
    uint64_t clock = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t admissions = 0;
    uint64_t stores = 0;
    uint64_t evictions = 0;
    uint64_t dropped_admissions = 0;
    uint64_t restore_failures = 0;
    uint64_t bytes_uploaded = 0;
    uint64_t bytes_downloaded = 0;
    uint64_t mapped_stores = 0;
    uint64_t mapped_restores = 0;
    bool stopping = false;
    std::array<DownloadSlot, 2> download_slots;
    AtomicUint64 next_download_slot;
    uint64_t reclaim_id = 0;
    std::thread worker;
};

class VulkanExpertBackend final : public ExpertBackend
{
public:
    // The optional internal ceiling is for bounded allocator verification;
    // normal callers use zero to derive logical capacity plus its allowance.
    VulkanExpertBackend(uint64_t _cache_size,
                        uint32_t _vulkan_device_index,
                        std::shared_ptr<VulkanExpertVictimCache> _device_weight_source,
                        VulkanRuntimePtr _vulkan_runtime,
                        uint64_t _optimization_flags,
                        uint64_t physical_limit_bytes = 0);

    ~VulkanExpertBackend() override;
    NCNN_MOE_NODISCARD bool bind_banks(const CompiledModel& model);

    void set_foreground_active(bool active) noexcept override;

    void admit(const ExpertDemandRequest& request) override;

    bool prepare_demand(const ExpertDemandRequest& request,
                        std::shared_ptr<const void>& pin) override;

    size_t prepare_demand_batch(Span<const ExpertDemandRequest> requests,
                                Span<std::shared_ptr<const void>> pins) override;

    std::unique_ptr<ExpertDemandSubmission> begin_demand_batch(Span<const ExpertDemandRequest> requests,
                                                               std::unique_ptr<ExpertDemandSubmission> idle = {}) override;
    void set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator) override;

    std::unique_ptr<ExpertSubmission> submit_batch(Span<const ExpertRequest> requests) override
    {
        return submit_batch(requests, {});
    }
    std::unique_ptr<ExpertSubmission> submit_batch(Span<const ExpertRequest> requests,
                                                   std::unique_ptr<ExpertSubmission> idle) override;

    void wait_for_background_work() override;

    bool supports_resident_region() const noexcept override
    {
        return true;
    }

    ExpertBackendStatistics statistics() const override;
    NCNN_MOE_NODISCARD uint64_t physical_bytes() const;
    uint64_t cache_physical_bytes(uint32_t device) const override
    {
        return device == vulkan_device_index ? physical_bytes() : 0;
    }
    NCNN_MOE_NODISCARD uint64_t physical_limit_rejections() const;

private:
    static uint64_t reclaim_vram_callback(uint64_t target, void* userdata);
    uint64_t reclaim_vram(uint64_t target);
    struct Entry;

    // The key stays in the same node across resident and ghost lists.
    struct ArcNode
    {
        explicit ArcNode(const std::string& name)
            : key(name)
        {
        }

        std::string key;
        std::shared_ptr<Entry> entry;
        uint64_t size = 0;
        bool frequent = false;
    };
    typedef std::list<ArcNode> ArcList;

    struct Entry
    {
        std::string source_key;
        // Submissions may outlive the backend; release operators before their allocator.
        std::shared_ptr<ncnn::VkBlobAllocator> weight_allocator;
        std::shared_ptr<Mxfp4Expert_vulkan> operation;
        std::shared_ptr<QnkExpert_vulkan> qnk_operation;
        std::shared_ptr<Bfloat16Expert_vulkan> bfloat16_operation;
        std::shared_ptr<Float8Expert_vulkan> float8_operation;
        std::shared_ptr<const void> device_source_pin;
        ResidencyRegistration residency_token{true};
        uint32_t residency_group = 0;
        ArcList::iterator position;
    };

    struct Selection
    {
        size_t request_index;
        std::shared_ptr<Entry> entry;
    };

    struct TileGroup
    {
        ncnn::VkBufferMemory window{};
        std::shared_ptr<ncnn::Pipeline> pipeline;
        size_t end = 0;
        const QnkLinear_vulkan::Implementation* op = nullptr;
        uint32_t layout = 0;
        uint32_t rows = 0;
        uint32_t tiles = 0;
        uint32_t cursor = 0;
    };

    struct TileSlice
    {
        size_t group;
        size_t weight;
        size_t bias;
        uint32_t first;
        uint32_t end;
    };

    enum
    {
        group_size = 8
    };

    // Cached decode records into the caller's command without a submission.
    struct DeviceWork
    {
        std::vector<ncnn::VkMat> storage;
        std::vector<ncnn::VkMat> views;
        std::vector<QnkExpert_vulkan::PhaseScratch> phases;
        std::vector<ResidentFfnRegion_vulkan::Output> results;
    };

    struct WorkItem
    {
        // Keep caller destinations separate until the entire submission can commit.
        struct Target
        {
            ActivationBuffer* output;
            DeviceTensor_vulkan* device_output;
            ActivationBuffer* aggregate;
            uint8_t* completed;
            ActivationBuffer host;
            DeviceTensor_vulkan device;
            uint8_t routed;
        };

        std::vector<ExpertRequest> requests;
        std::vector<Target> targets;
        ActivationBuffer private_aggregation;
        std::vector<Selection> selected;
        std::vector<Selection> dispatch;
        std::vector<const Bfloat16Expert_vulkan*> bfloat16_experts;
        std::vector<const Float8Expert_vulkan*> float8_experts;
        std::vector<const QnkExpert_vulkan*> qnk_experts;
        std::vector<const ActivationBuffer*> inputs;
        std::vector<ActivationBuffer*> outputs;
        std::vector<uint32_t> route_offsets;
        std::vector<TileGroup> tile_groups;
        std::vector<TileSlice> tile_slices;
        DeviceWork device;
        std::vector<ExpertStatus> planned;
        std::vector<ExpertStatus> final;
        Mutex mutex;
        ConditionVariable completed;
        bool done = false;

        bool prepare_rows(Span<const Selection> selected, size_t available, size_t count, VkTransferSlot& slot) const;
        // Keep host capacity, but release cache pins and device activations.
        void clear_references() noexcept;
    };

    class Submission final : public ExpertSubmission
    {
    public:
        ~Submission() override;

        Span<const ExpertStatus> reservations() const noexcept override;

        std::vector<ExpertStatus> wait() override;
        void wait(std::vector<ExpertStatus>& results) override;

        bool commit() override;

        void abort() noexcept override;
        bool recycle() noexcept override;

        std::shared_ptr<WorkItem> work;

    private:
        void wait_completion();

        bool waited = false;
        bool committed = false;
        bool aborted = false;
    };

    struct PendingAdmission
    {
        std::string key;
        std::shared_ptr<const TensorData> gate_up;
        std::shared_ptr<const TensorData> down;
        std::unique_ptr<TensorData> gate_up_bias;
        std::unique_ptr<TensorData> down_bias;
        std::shared_ptr<const TensorData> up;
        std::unique_ptr<TensorData> up_bias;
        float activation_limit = 0.0f;
        ExpertActivation activation = ExpertActivation::GptOssSwiGlu;
        bool interleaved_gate_up_rows = false;
        uint32_t residency_group = 0;
        uint64_t size = 0;
    };

    class DemandSubmission final : public ExpertDemandSubmission
    {
    public:
        ~DemandSubmission() override;
        size_t wait(Span<std::shared_ptr<const void>> pins) override;
        void abort() noexcept override;
        bool recycle() noexcept override;

        std::vector<PendingAdmission> candidates;
        std::vector<std::shared_ptr<const void>> pins;
        Mutex mutex;
        ConditionVariable completed;
        size_t prefix = 0;
        bool done = true;
        bool aborted = false;
        bool idle = true;
    };

    bool make_admission(const ExpertDemandRequest& request, PendingAdmission& admission) const;
    size_t make_candidates(Span<const ExpertDemandRequest> requests, std::vector<PendingAdmission>& candidates) const;
    size_t prepare_batch(Span<const PendingAdmission> candidates, Span<std::shared_ptr<const void>> pins,
                         bool retry_single = true);
    void enqueue_admission(PendingAdmission admission);
    void recycle_entries();
    std::shared_ptr<Entry> create_entry(const PendingAdmission& admission);
    bool install_entry_locked(const PendingAdmission& admission, const std::shared_ptr<Entry>& entry);
    friend class GatedResidualWorkspace_vulkan;
    std::shared_ptr<Entry> find_entry_locked(StringView key) const;
    void touch_locked(Entry& entry);

    static bool route_aggregation_enabled(Span<const ExpertRequest> requests,
                                          Span<const Selection> selected,
                                          uint32_t output_columns,
                                          ActivationBuffer*& output,
                                          uint32_t& token_count,
                                          uint64_t optimization_flags);

    static bool aggregate_host_routes(Span<const ExpertRequest> requests,
                                      Span<const Selection> selected,
                                      uint32_t output_columns,
                                      ActivationBuffer* aggregated_output,
                                      uint32_t aggregated_token_count);

    static uint64_t mxfp4_bytes(const TensorData& tensor);

    static uint64_t qnk_bytes(const TensorData& tensor);

    static uint64_t expert_matrix_bytes(const TensorData& tensor);

    static uint64_t tensor_bytes(const TensorData* tensor);

    uint64_t arc_delta(uint64_t required, uint64_t numerator, uint64_t denominator) const;

    Entry* find_victim_locked(const ArcList& list, uint32_t residency_group);
    bool evict_locked(Entry* victim);
    bool evict_block_locked(ArcList& list);

    bool evict_one_locked(bool incoming_from_frequent, uint32_t incoming_group, uint64_t required, bool reuse = false);

    bool forward_batch(WorkItem& work, Span<const Selection> selected);
    bool forward_host_batch(WorkItem& work, Span<const Selection> selected);
    bool forward_device_batch(WorkItem& work, Span<const Selection> selected);
    bool record_indexed(WorkItem& work, Span<const Selection> selected, const ncnn::VkMat& input,
                        const uint32_t* row_ids, const ncnn::VkMat& output, VkTransferSlot& slot, uint64_t& dispatches);
    bool record_grouped(DeviceWork& work, Span<const Selection> selected, const ncnn::VkMat& input,
                        ncnn::VkCompute& cmd, uint64_t& dispatches);

    void execute_work_item(const std::shared_ptr<WorkItem>& work);

    void execution_loop();

    bool pending_locked(StringView key) const;

    void worker_loop();
    void demand_loop();
    void stop_workers();

    // Bounds both resident data and queued host-weight references.
    const uint64_t cache_size;
    const uint32_t vulkan_device_index;
    VulkanRuntimePtr vulkan_runtime;
    const uint64_t optimization_flags;
    std::shared_ptr<VulkanContext> vulkan_context;
    struct WeightAllocator;
    std::shared_ptr<WeightAllocator> expert_weight_allocator;
    std::unique_ptr<VkStagingAllocator> admission_staging_allocator;
    uint64_t reclaim_id = 0;
    // All admissions share one batch under admission_mutex.
    std::unique_ptr<VkWeightBatch> upload;
    std::vector<std::shared_ptr<Entry>> spare_entries;
    std::vector<std::shared_ptr<Entry>> retired;
    std::shared_ptr<ncnn::Pipeline> indexed_pipeline;
    std::shared_ptr<ncnn::Pipeline> input_gather_pipeline;
    std::shared_ptr<ncnn::Pipeline> route_aggregation_pipeline;
    std::shared_ptr<MoeCombine_vulkan> resident_combiner;
    std::shared_ptr<VulkanExpertVictimCache> device_weight_source;
    // Always acquired before mutex and never held by command execution.
    Mutex admission_mutex;
    mutable Mutex mutex;
    ConditionVariable work_available;
    ConditionVariable execution_available;
    ConditionVariable demand_available;
    // Wakes a demand producer blocked on the bounded in-flight window queue.
    ConditionVariable demand_slot;
    ConditionVariable admission_idle;
    bool stopping = false;
    uint32_t foreground_depth = 0;
    uint32_t admission_drain_waiters = 0;
    typedef std::list<PendingAdmission> PendingList;
    PendingList pending;
    std::unordered_map<StringView, PendingList::iterator, StringViewHash> pending_keys;
    // One upload owns the keys for the duration of admission_mutex.
    std::vector<StringView> active_keys;
    // Only the pool's final owner may recycle a submission's private storage.
    std::array<std::shared_ptr<WorkItem>, 4> execution_scratch;
    std::deque<std::shared_ptr<WorkItem>> execution_pending;
    // The caller owns the handle. Its destructor drains a queued upload.
    std::deque<DemandSubmission*> demand_pending;
    uint32_t demand_active = 0;
    std::shared_ptr<ExpertResidencyCoordinator> residency_coordinator;
    uint64_t pending_size = 0;
    ArcList resident;
    ArcList recent;
    ArcList frequent;
    ArcList recent_ghost;
    ArcList frequent_ghost;
    std::unordered_map<StringView, ArcList::iterator, StringViewHash> entries;
    std::vector<std::shared_ptr<Entry>> retired_entries;
    uint64_t recent_size = 0;
    uint64_t frequent_size = 0;
    uint64_t recent_target_size = 0;
    uint64_t recent_ghost_size = 0;
    uint64_t frequent_ghost_size = 0;
    std::vector<uint64_t> residency_group_sizes;
    uint64_t resident_size = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t admissions = 0;
    uint64_t stores = 0;
    uint64_t evictions = 0;
    uint64_t dropped_admissions = 0;
    uint64_t executions = 0;
    uint64_t execution_failures = 0;
    uint64_t bytes_uploaded = 0;
    uint64_t device_source_hits = 0;
    uint64_t device_source_misses = 0;
    uint64_t device_source_executions = 0;
    uint64_t device_source_execution_failures = 0;
    uint64_t route_aggregation_batches = 0;
    uint64_t route_aggregation_routes = 0;
    uint64_t route_aggregation_bytes_saved = 0;
    std::thread worker;
    std::thread execution_worker;
    std::thread demand_worker;
};

#endif // NCNN_MOE_WITH_VULKAN

// The executable cache's exact admission charge, shared with make_admission.
// Native projections include aligned bias/metadata; packed BF16 and MXFP4
// preserve their existing payload and explicit-bias residency accounting.
// Returns zero when any matrix cannot be admitted or dispatched on this device.
NCNN_MOE_NODISCARD uint64_t quant_expert_bytes(const TensorData& gate_up, const TensorData* up,
                                               const TensorData& down, uint32_t device_index,
                                               const VulkanRuntimePtr& vulkan_runtime, uint64_t optimization_flags);
NCNN_MOE_NODISCARD uint64_t quant_expert_bytes(const TensorData& gate_up, const TensorData* up,
                                               const TensorData& down, uint32_t device_index,
                                               const VulkanRuntimePtr& vulkan_runtime, uint64_t optimization_flags,
                                               const TensorData* gate_up_bias, const TensorData* up_bias,
                                               const TensorData* down_bias, ExpertActivation activation,
                                               float activation_limit);

NCNN_MOE_NODISCARD std::shared_ptr<ExpertBackend> create_vulkan_expert_backend(uint64_t cache_size, uint32_t device_index,
                                                                               std::shared_ptr<ExpertVictimCache> device_weight_source,
                                                                               const VulkanRuntimePtr& vulkan_runtime, uint64_t optimization_flags,
                                                                               uint64_t physical_limit_bytes = 0);

NCNN_MOE_NODISCARD std::shared_ptr<ExpertVictimCache> create_vulkan_victim_cache(uint64_t cache_size, uint32_t device_index,
                                                                                 const VulkanRuntimePtr& vulkan_runtime, uint64_t optimization_flags,
                                                                                 uint64_t physical_limit_bytes = 0);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_EXPERTBACKEND_VULKAN_H
