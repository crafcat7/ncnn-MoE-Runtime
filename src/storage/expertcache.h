#ifndef NCNN_MOE_EXPERTCACHE_H
#define NCNN_MOE_EXPERTCACHE_H

#include "expertcache_victim.h"
#include "weightstore.h"

#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#define NCNN_MOE_EXPERT_CACHE_FORWARD_ARC_BIT       0
#define NCNN_MOE_EXPERT_CACHE_READ_MERGE_BIT        1
#define NCNN_MOE_EXPERT_CACHE_SPECULATIVE_EVICT_BIT 2

namespace ncnn {
namespace moe {

struct CompiledOperator;
class ExpertResidencyCoordinator;

struct ExpertCacheLease
{
    std::shared_ptr<const TensorData> gate_up;
    std::shared_ptr<const TensorData> down;
    // Either tensor alias keeps the Entry fields and these operators alive.
    const CompiledOperator* gate_up_operator = nullptr;
    const CompiledOperator* down_operator = nullptr;
};

struct ExpertCacheStatistics
{
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t bytes_read = 0;
    uint64_t resident_size = 0;
    uint64_t queued_reads = 0;
    uint64_t speculative_reads = 0;
    uint64_t cancelled_speculative_reads = 0;
    uint64_t dropped_speculative_admissions = 0;
    uint64_t unused_speculative_reads = 0;
    uint64_t short_term_reloads = 0;
    uint64_t arc_recent_size = 0;
    uint64_t arc_frequent_size = 0;
    uint64_t arc_recent_target_size = 0;
    uint64_t arc_recent_ghost_size = 0;
    uint64_t arc_frequent_ghost_size = 0;
    uint64_t arc_recent_ghost_hits = 0;
    uint64_t arc_frequent_ghost_hits = 0;
    uint64_t mapped_ranges = 0;
    uint64_t mapped_bytes = 0;
    uint64_t direct_read_ranges = 0;
    uint64_t direct_read_bytes = 0;
    uint64_t direct_read_fallbacks = 0;
    uint64_t buffered_read_ranges = 0;
    uint64_t buffered_read_bytes = 0;
    uint64_t coalesced_read_batches = 0;
    uint64_t coalesced_experts = 0;
    uint64_t coalesced_read_ranges_saved = 0;
    uint32_t adaptive_read_policy = 0;
    uint32_t num_io_threads = 0;
    ExpertVictimCacheStatistics victim{};
};

struct ExpertCachePairRequest
{
    ExpertCachePairRequest() = default;
    ExpertCachePairRequest(const TensorData* gate, const TensorData* proj, uint32_t group, StringView key,
                           const ExpertVictimExecutionMetadata& metadata = {}, ExpertPairSize bytes = {})
        : gate_up(gate), down(proj), residency_group(group), prepared_key(key), victim_execution(metadata), size(bytes)
    {
    }

    const TensorData* gate_up = nullptr;
    const TensorData* down = nullptr;
    uint32_t residency_group = std::numeric_limits<uint32_t>::max();
    StringView prepared_key;
    ExpertVictimExecutionMetadata victim_execution;
    ExpertPairSize size;
};

enum ExpertCacheOptionFlag : uint32_t
{
    ExpertCacheForwardAwareEviction = UINT32_C(1) << NCNN_MOE_EXPERT_CACHE_FORWARD_ARC_BIT,
    ExpertCacheCrossExpertReadCoalescing = UINT32_C(1) << NCNN_MOE_EXPERT_CACHE_READ_MERGE_BIT,
    ExpertCacheAllowSpeculativeEviction = UINT32_C(1) << NCNN_MOE_EXPERT_CACHE_SPECULATIVE_EVICT_BIT
};

class ExpertCache
{
public:
    explicit ExpertCache(uint64_t _cache_size,
                         uint32_t num_io_threads = 0,
                         std::shared_ptr<ExpertVictimCache> _victim_cache = {},
                         ExpertIoMode _io_mode = ExpertIoMode::Auto,
                         uint32_t _flags = 0,
                         uint32_t num_residency_groups = 0,
                         bool _reserve_cpu_packed_weights = false);
    ~ExpertCache();

    // Queues an exact read and reports readiness at the same lock point.
    NCNN_MOE_NODISCARD Result<bool> request_pair(const TensorData& gate_up,
                                                 const TensorData& down,
                                                 uint32_t residency_group = std::numeric_limits<uint32_t>::max(),
                                                 StringView prepared_key = {},
                                                 ExpertVictimExecutionMetadata victim_execution = {});
    // Submit a capacity-bounded prefix of exact reads without waiting. A
    // temporarily full cache returns a short count, including zero.
    NCNN_MOE_NODISCARD Result<size_t> request_pairs(Span<const ExpertCachePairRequest> requests);
    // Best-effort admission; exact reads retain priority.
    NCNN_MOE_NODISCARD Result<bool> prefetch_pair(const TensorData& gate_up,
                                                  const TensorData& down,
                                                  uint32_t residency_group = std::numeric_limits<uint32_t>::max(),
                                                  StringView prepared_key = {}, ExpertPairSize size = {});
    NCNN_MOE_NODISCARD Result<ExpertCacheLease> acquire_pair(const TensorData& gate_up,
                                                             const TensorData& down,
                                                             uint32_t residency_group = std::numeric_limits<uint32_t>::max(),
                                                             StringView prepared_key = {},
                                                             ExpertVictimExecutionMetadata victim_execution = {});
    // Host-CPU payload acquisition for expert_host_layers placement. Enqueues
    // every request (a capacity-bounded prefix) and waits for at least
    // target_ready_count ready pairs. Ready pairs beyond the target are
    // returned too, which is how a host compute wave coalesces its first-ready
    // set. Pairs page into host memory in their native block encoding through
    // the same file-backed read path and ARC policy as device staging, but they
    // never enter a device cache and no upload/victim execution is scheduled.
    NCNN_MOE_NODISCARD Result<size_t> wait_acquire_host_pairs(Span<const ExpertCachePairRequest> requests,
                                                              Span<ExpertCacheLease> leases,
                                                              size_t target_ready_count = 1);
    // Acquires a ready group under one cache lock.
    NCNN_MOE_NODISCARD Result<bool> try_acquire_ready_pairs(Span<const ExpertCachePairRequest> requests, Span<ExpertCacheLease> leases);
    // Enqueues a capacity-bounded prefix and acquires all ready pairs. The
    // default target preserves any/first completion selection. A target > 1
    // waits for min(target, admitted prefix size) ready pairs instead, failing
    // immediately when any admitted read fails. Unadmitted pairs are not waited
    // on; callers bound the request span to their desired read-ahead wave.
    // wait_for_ready=false polls a bounded prefix without waiting for capacity
    // or I/O completion. Set wait_for_capacity=false to return a short prefix
    // when capacity is unavailable while still waiting for admitted reads.
    NCNN_MOE_NODISCARD Result<size_t> wait_acquire_ready_pairs(Span<const ExpertCachePairRequest> requests, Span<ExpertCacheLease> leases, bool wait_for_any = true, size_t target_ready_count = 1, bool wait_for_ready = true, bool wait_for_capacity = true);
    NCNN_MOE_NODISCARD bool is_ready(const TensorData& gate_up, const TensorData& down, StringView prepared_key = {}) const;
    // True when both matrices carry a deferred file-backed payload the cache can
    // page; resident or upload-only Expert pairs must bypass cache admission.
    NCNN_MOE_NODISCARD static bool is_file_backed_pair(const TensorData& gate_up, const TensorData& down) noexcept;
    NCNN_MOE_NODISCARD static std::string make_pair_key(const TensorData& gate_up, const TensorData& down);
    void resolve_predictions(uint32_t residency_group, Span<const StringView> demanded_keys);
    void wait_for_background_work();
    // Enable pressure-based host/device duplicate reclamation. CPU-only caches
    // retain their existing ARC policy when no coordinator is attached.
    void set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator);
    NCNN_MOE_NODISCARD ExpertCacheStatistics statistics() const;
    NCNN_MOE_NODISCARD uint64_t capacity() const noexcept
    {
        return cache_size;
    }

private:
    ExpertCache(const ExpertCache&);
    ExpertCache& operator=(const ExpertCache&);

    static const uint32_t invalid_residency_group = 0xffffffffu;

    struct Entry;
    struct FileRangeReader;
    struct ArcNode;
    typedef std::list<ArcNode> ArcList;
    struct ArcNode
    {
        std::string key;
        std::shared_ptr<Entry> entry;
        uint64_t size;
        bool frequent;
        ArcList::iterator position;
        ArcNode* next;
    };

    NCNN_MOE_NODISCARD Result<void> load_tensor(TensorData& tensor, uint64_t& mapped_range_count, uint64_t& mapped_size);
    NCNN_MOE_NODISCARD Result<void> load_pair(Entry& entry, uint64_t& mapped_ranges, uint64_t& mapped_bytes);
    NCNN_MOE_NODISCARD Result<size_t> load_coalesced_pairs(Span<Entry*> batch);

    enum Admission
    {
        Demand,
        Prefetch,
        Batch
    };

    // A full cache is an error for Demand and a short admission for Batch or Prefetch.
    NCNN_MOE_NODISCARD Result<std::shared_ptr<Entry>> enqueue_pair(const ExpertCachePairRequest& request,
                                                                   Admission mode,
                                                                   bool* already_ready = nullptr);
    NCNN_MOE_NODISCARD bool evict_one_locked(bool incoming_from_frequent_ghost, bool speculative_admission, uint32_t incoming_group, uint64_t required_size,
                                             std::shared_ptr<Entry>& retired);
    NCNN_MOE_NODISCARD ArcNode* find_locked(StringView key, bool ghost = false) const;
    void insert_resident_locked(const std::shared_ptr<Entry>& entry, StringView key, uint64_t size, bool frequent);
    void touch_resident_locked(Entry& entry, bool repeated);
    void acquire_locked(const std::shared_ptr<Entry>& entry, ExpertCacheLease& lease);
    void remove_resident_locked(ArcNode& node, bool add_ghost);
    void erase_locked(ArcNode& node, ArcList& list);
    NCNN_MOE_NODISCARD uint64_t arc_delta(uint64_t required_size, uint64_t numerator, uint64_t denominator) const;
    NCNN_MOE_NODISCARD bool consume_ghost_locked(StringView key, uint64_t required_size, bool& from_frequent_ghost);
    NCNN_MOE_NODISCARD Entry* find_victim_locked(const ArcList& list,
                                                 bool speculative,
                                                 uint32_t residency_group,
                                                 uint32_t forward_anchor = invalid_residency_group,
                                                 bool allow_predicted_victim = false);
    void stop_workers();
    void worker_loop();

    uint64_t cache_size = 0;
    uint64_t resident_size = 0;
    uint64_t arc_recent_size = 0;
    uint64_t arc_frequent_size = 0;
    uint64_t arc_recent_target_size = 0;
    uint64_t arc_recent_ghost_size = 0;
    uint64_t arc_frequent_ghost_size = 0;
    uint64_t arc_recent_ghost_hits = 0;
    uint64_t arc_frequent_ghost_hits = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t bytes_read = 0;
    uint64_t queued_reads = 0;
    uint64_t speculative_reads = 0;
    uint64_t cancelled_speculative_reads = 0;
    AtomicUint64 dropped_speculative_admissions;
    uint64_t unused_speculative_reads = 0;
    uint64_t short_term_reloads = 0;
    uint64_t coalesced_read_batches = 0;
    uint64_t coalesced_experts = 0;
    uint64_t coalesced_read_ranges_saved = 0;
    uint64_t mapped_ranges = 0;
    uint64_t mapped_bytes = 0;
    bool stopping = false;
    mutable Mutex mutex;
    ConditionVariable ready;
    ConditionVariable work_available;
    ConditionVariable idle;
    uint32_t active_jobs = 0;
    ArcList arc_recent;
    ArcList arc_frequent;
    ArcList arc_recent_ghost;
    ArcList arc_frequent_ghost;
    // Keep at most one unindexed node for the next admission.
    ArcList arc_spare;
    // Moving a node between ARC lists leaves its bucket link intact.
    std::vector<ArcNode*> buckets;
    std::vector<uint64_t> residency_group_sizes;
    std::deque<std::shared_ptr<Entry>> high_priority;
    std::deque<std::shared_ptr<Entry>> low_priority;
    std::vector<std::thread> workers;
    std::unique_ptr<FileRangeReader> reader;
    std::shared_ptr<ExpertVictimCache> victim_cache;
    std::shared_ptr<ExpertResidencyCoordinator> residency_coordinator;
    ExpertIoMode io_mode = ExpertIoMode::Auto;
    uint32_t flags = 0;
    bool reserve_cpu_packed_weights = false;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_EXPERTCACHE_H
