#ifndef NCNN_MOE_MEMORYSNAPSHOT_H
#define NCNN_MOE_MEMORYSNAPSHOT_H

#include "backends/vulkan/vulkan.h"
#include "graph/executionbackend.h"
#include "graph/memoryplan.h"

#if NCNN_MOE_WITH_VULKAN
#include "backends/vulkan/layer/qsalayout.h"
#endif

namespace ncnn {
namespace moe {

struct CompiledModel;
class Session;
class SessionState;

enum class MemoryRole : uint8_t
{
    Kv,
    SlidingKv,
    Qsa,
    Recurrent,
    DenseFfn
};

// Stable within a compiled model, independent of the shape, device and
// allocation order. A role denotes one layer's group of related buffers.
struct MemoryId
{
    uint32_t layer_index;
    MemoryRole role;
    bool draft;
};

#if NCNN_MOE_WITH_VULKAN
struct LayerCache;
struct SnapshotBudget;

// In-memory description only. Payload offsets are relative to the aligned
// immutable copy. Persist metadata by value, never the native struct.
struct QsaCacheSnapshot
{
    MemoryId id{};
    DType dtype = DType::Float32;
    uint64_t tokens = 0;
    uint64_t start_position = 0;
    uint32_t pooled_blocks = 0;
    QsaCacheLayout cache_layout{};
    QsaSnapshotLayout layout{};
    std::shared_ptr<const uint8_t> data;

    // The caller holds exclusive access to the cache during readback.
    NCNN_MOE_NODISCARD static Result<QsaCacheSnapshot> capture(const LayerCache& cache, const AttentionBlockPlan& plan,
                                                               MemoryId id, const std::shared_ptr<SnapshotBudget>& budget,
                                                               uint64_t alignment, uint64_t limit);

    // Keep the snapshot alive until the queued write completes.
    // Validate the actual host view, file position and padded transfer
    // independently. Never widen a write into the next snapshot.
    NCNN_MOE_NODISCARD bool is_io_aligned(uint64_t file_offset, uint64_t address_alignment,
                                          uint64_t offset_alignment, uint64_t length_alignment) const noexcept;
};

#endif

struct LayerMemoryUsage
{
    MemoryId id{};
    ExecutionBackend backend = ExecutionBackend::Cpu;
    uint32_t device_index = 0;
    uint64_t planned_bytes = 0;
    uint64_t logical_bytes = 0;
    uint64_t host_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t graph_bytes = 0;
    uint64_t staging_bytes = 0;
    uint64_t snapshot_payload_bytes = 0; // Committed QSA rows, before file padding.
};

struct DeviceMemoryUsage
{
    uint32_t device_index = 0;
    GpuResourceRequest per_session{};
    uint64_t planned_graph_bytes = 0;
    uint64_t persistent_bytes = 0;
    uint64_t cache_reserve_bytes = 0;
    uint64_t cache_physical_bytes = 0;
    // Estimated KV bytes per session. The pool grows on demand.
    uint64_t planned_kv_bytes = 0;
    VkPoolUsage graph;
    VkPoolUsage kv;
};

// Objects belong to the selected session. Pool counters cover all sessions
// sharing the model's Vulkan context. Never sum the two views.
struct MemorySnapshot
{
    uint64_t generation = 0;
    uint64_t rejections = 0;
    uint64_t snapshot_bytes = 0;
    uint64_t peak_snapshot_bytes = 0;
    std::string last_rejection;
    uint32_t prefill_rows = 0;
    uint32_t context_tokens = 0;
    uint32_t sessions = 0;
    uint64_t host_hidden_bytes = 0;
    uint64_t host_logits_bytes = 0;
    uint64_t host_ffn_bytes = 0;
    uint64_t planned_host_output_bytes = 0;
    uint64_t host_output_bytes = 0;
    uint32_t borrowed_output_slots = 0;
    WorkspaceBudget packed;
    VkWorkspaceUsage submission;
    std::vector<LayerMemoryUsage> objects;
    std::vector<DeviceMemoryUsage> devices;

    NCNN_MOE_NODISCARD static Result<MemorySnapshot> capture(Session& session);
#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD static Result<QsaCacheSnapshot> capture_qsa(Session& session, MemoryId id,
                                                                   uint64_t alignment, uint64_t limit);
#endif
    NCNN_MOE_NODISCARD static Result<MemorySnapshot> capture(const CompiledModel& model, const SessionState& state);

private:
    void read_plan(const CompiledModel& model, uint64_t tokens);
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MEMORYSNAPSHOT_H
