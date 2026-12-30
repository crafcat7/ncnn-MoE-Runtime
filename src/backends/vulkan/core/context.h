#ifndef NCNN_MOE_BACKENDS_VULKAN_CORE_CONTEXT_H
#define NCNN_MOE_BACKENDS_VULKAN_CORE_CONTEXT_H

#include "backends/vulkan/core/memory.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#if NCNN_MOE_WITH_VULKAN
#include <allocator.h>
#include <command.h>
#include <gpu.h>
#include <mat.h>
#include <option.h>
#include <pipeline.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#endif

namespace ncnn {
class Layer;
namespace moe {

static const uint64_t vulkan_weight_block_size = 64 * 1024;

NCNN_MOE_NODISCARD inline uint64_t align_up(uint64_t value, uint64_t align) noexcept
{
    return (value + align - 1) / align * align;
}

NCNN_MOE_NODISCARD inline uint64_t vulkan_kv_size(DType dtype, uint32_t device_index) noexcept
{
#if NCNN_MOE_WITH_VULKAN
    if (dtype == DType::BFloat16 || dtype == DType::Float16)
    {
        const int count = ncnn::get_gpu_count();
        if (count <= 0 || device_index >= static_cast<uint32_t>(count))
            return UINT64_MAX;
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(static_cast<int>(device_index));
        if (dtype == DType::BFloat16 ? info.support_bf16_storage() : info.support_fp16_storage())
            return sizeof(uint16_t);
    }
#else
    (void)dtype;
    (void)device_index;
#endif
    return sizeof(float);
}

// Devices without BF16 storage use FP16 instead of widening KV cache to FP32.
NCNN_MOE_NODISCARD inline DType kv_device_dtype(DType dtype, uint32_t device_index) noexcept
{
    if (dtype == DType::BFloat16 && vulkan_kv_size(dtype, device_index) != sizeof(uint16_t))
        return vulkan_kv_size(DType::Float16, device_index) == sizeof(uint16_t) ? DType::Float16 : DType::Float32;
    return dtype;
}

#if NCNN_MOE_WITH_VULKAN

NCNN_MOE_NODISCARD inline bool supports_workgroup(const ncnn::GpuInfo& info, uint32_t threads,
                                                  uint32_t shared_bytes = 0) noexcept
{
    return threads <= info.max_workgroup_invocations() && threads <= info.max_workgroup_size_x()
           && shared_bytes <= info.max_shared_memory_size();
}

// ncnn rounds the workgroup up to a subgroup multiple. Pass 32 explicitly
// when creating a pipeline that depends on this width.
NCNN_MOE_NODISCARD inline bool supports_subgroup_32(const ncnn::GpuInfo& info, uint32_t threads) noexcept
{
    if (!supports_workgroup(info, threads))
        return false;
    if (info.subgroup_size() == 32)
        return true;
    return info.support_subgroup_size_control()
           && (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)
           && info.min_subgroup_size() <= 32 && info.max_subgroup_size() >= 32
           && threads / 32 <= info.max_compute_workgroup_subgroups();
}

NCNN_MOE_NODISCARD bool supports_cm16(const ncnn::GpuInfo& info, VkComponentTypeKHR type, uint32_t shared_bytes) noexcept;

class ActivationBuffer;
class VkKvAllocator;
class VkTransferPool;
class VkComputeBatch;
class VulkanContext;
struct TensorData;

struct VulkanContextKey
{
    uint32_t device_index;
    uint64_t opt_flags;

    NCNN_MOE_NODISCARD bool operator==(const VulkanContextKey& other) const noexcept
    {
        return device_index == other.device_index && opt_flags == other.opt_flags;
    }
};

struct VulkanContextKeyHash
{
    NCNN_MOE_NODISCARD size_t operator()(const VulkanContextKey& key) const noexcept
    {
        const size_t h1 = std::hash<uint32_t>{}(key.device_index);
        const size_t h2 = std::hash<uint64_t>{}(key.opt_flags);
        return h1 ^ (h2 + static_cast<size_t>(0x9e3779b9u) + (h1 * 64u) + (h1 >> 2));
    }
};

class AtomicCounter
{
public:
    AtomicCounter() noexcept
    {
        value.init(0);
    }

    AtomicCounter& operator++() noexcept
    {
        value.fetch_add(1);
        return *this;
    }

    AtomicCounter& operator+=(uint64_t amount) noexcept
    {
        if (amount) value.fetch_add(amount);
        return *this;
    }

    NCNN_MOE_NODISCARD uint64_t load() const noexcept
    {
        return value.load();
    }

private:
    AtomicCounter(const AtomicCounter&);
    AtomicCounter& operator=(const AtomicCounter&);

    AtomicUint64 value;
};

struct VulkanRuntimeState
{
    // Publish layer totals once per completed command group.
    void record_layers(const VulkanStatistics& stats) noexcept;

    AtomicCounter compute_submissions;
    AtomicCounter batch_uploads;
    AtomicCounter batch_downloads;
    AtomicCounter weight_upload_bytes;
    AtomicCounter weight_transfer_submissions;
    AtomicCounter resident_graph_submissions;
    AtomicCounter attention_qkv_rope_fusions;
    AtomicCounter attention_device_rope_fusions;
    AtomicCounter attention_qkv_ring_fusions;
    AtomicCounter attention_decode_sdpa_fusions;
    AtomicCounter attention_cpu_fallbacks;
    AtomicCounter shared_expert_swiglu_fusions;
    AtomicCounter recurrent_fusions;
    AtomicCounter recurrent_submissions;
    AtomicCounter kv_ring_appends;
    AtomicCounter kv_ring_resizes;
    AtomicCounter kv_ring_wrapped_views;
    AtomicCounter dispatches;
    AtomicCounter int4_dispatches;
    AtomicCounter attention_blocks;
};

class VulkanRuntime
{
public:
    VulkanRuntime() noexcept
    {
        init_state.init(0);
    }

private:
    friend class VulkanContext;
    friend uint64_t get_vulkan_dispatches(const VulkanRuntimePtr& runtime) noexcept;
    friend VulkanStatistics get_vulkan_statistics(const VulkanRuntimePtr& runtime) noexcept;

    mutable Mutex init_mutex;
    AtomicInt32 init_state;
    VulkanRuntimeState state;
    mutable Mutex ctx_mutex;
    std::unordered_map<VulkanContextKey, std::weak_ptr<VulkanContext>, VulkanContextKeyHash> contexts;
};

struct VkTransferSlot
{
    VkTransferSlot()
        : staging_allocator(0), command(0), command_used(false)
    {
        in_use.init(0);
    }

    AtomicInt32 in_use;
    ncnn::VkAllocator* staging_allocator;
    ncnn::VkCompute* command;
    bool command_used;

    ncnn::VkMat upload;
    ncnn::VkMat download;
    ncnn::VkMat expert_slots;
    ncnn::VkMat expert_row_offsets;
    ncnn::VkMat route_offsets;
    ncnn::VkMat route_rows;
    ncnn::VkMat route_weights;
    ncnn::VkMat attention_cache_key;
    ncnn::VkMat attention_cache_value;
};

class VkTransferLease
{
public:
    VkTransferLease() noexcept
        : transfer_slot(nullptr)
    {
    }
    explicit VkTransferLease(VkTransferSlot& slot);
    ~VkTransferLease();

    VkTransferLease(VkTransferLease&& other) noexcept;
    VkTransferLease& operator=(VkTransferLease&& other) noexcept;

    void release() noexcept;

    NCNN_MOE_NODISCARD bool valid() const noexcept
    {
        return transfer_slot != nullptr;
    }

    NCNN_MOE_NODISCARD VkTransferSlot& slot() const noexcept
    {
        return *transfer_slot;
    }

private:
    VkTransferLease(const VkTransferLease&);
    VkTransferLease& operator=(const VkTransferLease&);

    VkTransferSlot* transfer_slot;
};

class VulkanContext
{
public:
    ~VulkanContext();

    NCNN_MOE_NODISCARD static std::shared_ptr<VulkanContext> acquire(uint32_t device_index,
                                                                     const VulkanRuntimePtr& runtime,
                                                                     uint64_t opt_flags);
    NCNN_MOE_NODISCARD static std::shared_ptr<VulkanContext> find(uint32_t device_index,
                                                                  const VulkanRuntimePtr& runtime,
                                                                  uint64_t opt_flags);

    NCNN_MOE_NODISCARD ncnn::VulkanDevice* device() const noexcept
    { return vkdev; }

    NCNN_MOE_NODISCARD uint32_t device_parallelism() const noexcept
    { return parallelism; }
    NCNN_MOE_NODISCARD VkGraphAllocator* blob_allocator() const noexcept
    { return graph_allocator.get(); }
    NCNN_MOE_NODISCARD ncnn::VkAllocator* state_allocator() const noexcept;
    NCNN_MOE_NODISCARD ncnn::VkAllocator* staging_allocator() const noexcept
    { return staging_alloc; }
    NCNN_MOE_NODISCARD VkKvAllocator* kv_allocator() const noexcept
    { return kv_alloc.get(); }
    NCNN_MOE_NODISCARD uint64_t optimization_flags() const noexcept
    { return flags; }
    NCNN_MOE_NODISCARD const VulkanRuntimePtr& runtime() const noexcept
    { return vulkan_runtime; }
    NCNN_MOE_NODISCARD VulkanRuntimeState& runtime_state() noexcept
    { return vulkan_runtime->state; }
    NCNN_MOE_NODISCARD Mutex& command_mutex() noexcept
    { return command_lock; }
    NCNN_MOE_NODISCARD VkTransferPool& transfer_pool() noexcept
    { return *weight_transfer_pool; }

    NCNN_MOE_NODISCARD bool support_direct_host_buffer(size_t size) const noexcept
    {
        return size <= 64 * 1024 && vkdev && vkdev->info.type() > 0;
    }

    NCNN_MOE_NODISCARD bool support_direct_host_buffer(size_t size, DType dtype) const noexcept
    {
        return dtype == DType::Float32 && support_direct_host_buffer(size);
    }

    // Cache both arithmetic checks under command_mutex().
    NCNN_MOE_NODISCARD bool support_pack_half_rne()
    { return (arithmetic() & 1u) != 0; }
    NCNN_MOE_NODISCARD uint32_t sum_order()
    { return arithmetic() >> 1; }
    // Returns a 1D (h == 0) or 2D view under command_mutex(). With grow
    // disabled, a request that exceeds the current capacity returns empty.
    NCNN_MOE_NODISCARD ncnn::VkMat cm2_scratch(ncnn::VkCompute& command, int w, int h, size_t elemsize, bool grow = true);
    // persistent 12 MiB weight scratch for prefill decode to avoid mid-session reallocation
    NCNN_MOE_NODISCARD ncnn::VkMat bf16_weight_scratch(uint64_t bytes);
    // fixed capacity shared with projection chunking
    static uint64_t bf16_weight_scratch_capacity() noexcept
    {
        return uint64_t(12) * 1024u * 1024u;
    }

    NCNN_MOE_NODISCARD std::shared_ptr<const std::vector<uint32_t>> shader_binary(const char* src,
                                                                                  int len,
                                                                                  const ncnn::Option& opt,
                                                                                  uint64_t variant);
    NCNN_MOE_NODISCARD std::shared_ptr<ncnn::Pipeline> find_pipeline(const char* src, uint64_t variant) const;
    NCNN_MOE_NODISCARD std::shared_ptr<ncnn::Pipeline> cache_pipeline(const char* src, uint64_t variant,
                                                                      std::shared_ptr<ncnn::Pipeline> pipe);

    NCNN_MOE_NODISCARD VkTransferLease acquire_transfer_slot();

    // Shared only while recording under command_mutex().
    NCNN_MOE_NODISCARD ncnn::VkMat& zero_mask() noexcept
    { return mask_staging; }

    // IQ1/IQ2/IQ3 grid codebooks shared by IQ quantized decoders. Uploaded eagerly at context init.
    NCNN_MOE_NODISCARD const ncnn::VkMat& iq_grids() const noexcept
    {
        return iq_grid_buffer;
    }
    NCNN_MOE_NODISCARD bool has_iq_grids() const noexcept
    {
        return !iq_grid_buffer.empty();
    }

    // Lazily owned grouped host-expert offload state; caller holds command_mutex().
    NCNN_MOE_NODISCARD const std::shared_ptr<void>& host_offload_state() const noexcept
    {
        return host_offload_pool;
    }
    void set_host_offload_state(std::shared_ptr<void> state) noexcept
    {
        host_offload_pool = std::move(state);
    }

private:
    struct ShaderKey
    {
        const char* src;
        uint64_t variant;

        NCNN_MOE_NODISCARD bool operator==(const ShaderKey& other) const noexcept
        {
            return src == other.src && variant == other.variant;
        }
    };

    struct ShaderKeyHash
    {
        NCNN_MOE_NODISCARD size_t operator()(const ShaderKey& key) const noexcept
        {
            const size_t h1 = std::hash<const void*>{}(static_cast<const void*>(key.src));
            const size_t h2 = std::hash<uint64_t>{}(key.variant);
            return h1 ^ (h2 + static_cast<size_t>(0x9e3779b9u) + (h1 * 64u) + (h1 >> 2));
        }
    };

    struct RetiredCallbackNode;
    typedef void (*RetireFunc)(void* userdata);

    friend class VkComputeBatch;
    friend std::shared_ptr<ncnn::Layer> own_vk_layer(const std::shared_ptr<VulkanContext>& ctx,
                                                     ncnn::Layer* layer,
                                                     const ncnn::Option& opt);

    VulkanContext(const VulkanContext&);
    VulkanContext& operator=(const VulkanContext&);
    VulkanContext(ncnn::VulkanDevice* device, VulkanRuntimePtr runtime, uint64_t opt_flags);
    void release_resources() noexcept;
    void load_iq_grids() noexcept;
    void retire(RetireFunc fn, void* userdata) noexcept;
    void drain_retired() noexcept;

    // Reused under command_mutex(); each batch drains before releasing the lock.
    std::vector<std::unique_ptr<ncnn::VkCompute>> ordered_commands;

    ncnn::VulkanDevice* vkdev = nullptr;
    uint32_t parallelism;
    VulkanRuntimePtr vulkan_runtime;
    uint64_t flags = OptimizationDefaultFlags;
    std::unique_ptr<VkGraphAllocator> graph_allocator;
    ncnn::VkAllocator* staging_alloc = nullptr;
    ncnn::VkMat mask_staging;
    // Growable device-local pool for long-lived KV rings and CM2 scratch.
    std::unique_ptr<VkKvAllocator> kv_alloc;
    ncnn::VkMat cm2_scratch_buffer;
    uint32_t arithmetic();
    int arithmetic_flags = -1;
    ncnn::VkMat bf16_weight_scratch_buffer;
    // Dedicated device allocator for the decoded-weight scratch: sharing the KV
    // pool with it changed KV ring placement and slowed subsequent decode.
    std::unique_ptr<VkWeightAllocator> bf16_weight_alloc;
    // Immutable IQ grid codebooks for native quantized decoders.
    ncnn::VkMat iq_grid_buffer;

    Mutex command_lock;
    std::shared_ptr<void> host_offload_pool;
    std::array<VkTransferSlot, 2> transfer_slots;
    AtomicUint64 next_transfer_slot;
    std::unique_ptr<VkTransferPool> weight_transfer_pool;

    mutable Mutex pipeline_cache_mutex;
    std::unordered_map<ShaderKey, std::shared_ptr<const std::vector<uint32_t>>, ShaderKeyHash> shader_binaries;
    std::unordered_map<ShaderKey, std::shared_ptr<ncnn::Pipeline>, ShaderKeyHash> pipelines;

    AtomicPtr retired_head;
};

// --- Common inline primitives ------------------------------------------------

NCNN_MOE_NODISCARD inline size_t activation_variant(const ncnn::Option& opt) noexcept
{
    if (opt.use_fp16_storage)
        return 1;
    if (opt.use_bf16_storage)
        return 2;
    return 0;
}

NCNN_MOE_NODISCARD inline size_t act_element_size(const ncnn::Option& opt) noexcept
{
    return activation_variant(opt) == 0 ? sizeof(float) : sizeof(uint16_t);
}

NCNN_MOE_NODISCARD inline ncnn::Option make_vk_opt(const VulkanContext& ctx)
{
    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.vulkan_device_index = ctx.device()->info.device_index();
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.use_int8_storage = false;
    opt.use_int8_packed = false;
    opt.use_int8_arithmetic = false;
    opt.use_subgroup_ops = ctx.device()->info.support_subgroup_ops() != 0;
    opt.blob_vkallocator = ctx.blob_allocator();
    opt.workspace_vkallocator = ctx.blob_allocator();
    opt.staging_vkallocator = ctx.staging_allocator();
    return opt;
}

inline void rearm_read(const ncnn::VkMat& mat) noexcept
{
    if (!mat.empty() && mat.data)
    {
        mat.data->access_flags = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        mat.data->stage_flags = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }
}

NCNN_MOE_NODISCARD inline bool fp32_matrix(const ncnn::VkMat& input, uint32_t columns, bool allow_vector = false)
{
    return !input.empty() && (input.dims == 2 || (allow_vector && input.dims == 1))
           && input.w == static_cast<int>(columns)
           && input.h > 0 && input.elempack == 1 && input.elemsize == sizeof(float)
#if NCNN_BATCH
           && input.n == 1
#endif
        ;
}

NCNN_MOE_NODISCARD inline ncnn::VkMat row_view(const ncnn::VkMat& src, size_t first_row, size_t rows)
{
    if (src.empty() || src.dims != 2 || rows == 0
#if NCNN_BATCH
        || src.n != 1
#endif
        || first_row > static_cast<size_t>(src.h)
        || rows > static_cast<size_t>(src.h) - first_row)
    {
        return {};
    }

    ncnn::VkMat view = src;
    view.h = static_cast<int>(rows);
    view.offset += first_row * static_cast<size_t>(src.w) * src.elemsize;
    view.cstep = static_cast<size_t>(src.w) * rows;
#if NCNN_BATCH
    view.nstep = view.cstep;
#endif
    return view;
}

NCNN_MOE_NODISCARD ncnn::VkMat aligned_row_view(const ncnn::VkMat& source,
                                                size_t first_row, size_t rows,
                                                ncnn::VkCompute& command,
                                                const ncnn::Option& option,
                                                const std::shared_ptr<VulkanContext>& context);

NCNN_MOE_NODISCARD bool record_row_copy(const ncnn::VkMat& source, ncnn::VkMat& destination,
                                        ncnn::VkCompute& command, const ncnn::Option& option);

inline const ncnn::VkMat& bind_host_in(ncnn::VkMat& staging)
{
    staging.allocator->flush(staging.data);
    // Submission makes the flushed writes visible. Track device dependencies
    // starting with the first consumer of this upload.
    staging.data->access_flags = 0;
    staging.data->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    return staging;
}

inline ncnn::VkMat bind_host_out(ncnn::VkMat& staging)
{
    staging.data->access_flags = VK_ACCESS_HOST_READ_BIT;
    staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    return staging;
}

// Records one dispatch; groups is in workgroup units, with the row count in y.
inline void record_dispatch(ncnn::VkCompute& cmd,
                            const std::shared_ptr<ncnn::Pipeline>& pipeline,
                            Span<const ncnn::VkMat> bindings,
                            Span<const unsigned char> readonly,
                            Span<const ncnn::vk_constant_type> constants,
                            uint32_t groups,
                            uint32_t rows = 1, uint32_t depth = 1)
{
    ncnn::VkMat dispatcher;
    dispatcher.w = static_cast<int>(static_cast<uint32_t>(pipeline->local_size_x()) * groups);
    dispatcher.h = static_cast<int>(rows);
    dispatcher.c = static_cast<int>(depth);
    cmd.record_pipeline_readonly(pipeline.get(), bindings.data(), static_cast<int>(bindings.size()),
                                 readonly.data(), static_cast<int>(readonly.size()),
                                 constants.data(), static_cast<int>(constants.size()), dispatcher);
}

// The dispatcher takes invocation counts. Callers with workgroup counts
// use record_dispatch so the pipeline supplies the local width.
void record_pipeline(ncnn::VkCompute& cmd,
                     const ncnn::Pipeline* pipeline,
                     std::initializer_list<ncnn::VkMat> values,
                     std::initializer_list<unsigned char> flags,
                     Span<const ncnn::vk_constant_type> constants,
                     int w, int h = 1, int c = 1);

inline void record_dispatch(ncnn::VkCompute& cmd,
                            const std::shared_ptr<ncnn::Pipeline>& pipeline,
                            std::initializer_list<ncnn::VkMat> values,
                            std::initializer_list<unsigned char> flags,
                            Span<const ncnn::vk_constant_type> constants,
                            uint32_t groups, uint32_t rows = 1, uint32_t depth = 1)
{
    record_pipeline(cmd, pipeline.get(), values, flags, constants,
                    static_cast<int>(pipeline->local_size_x() * groups), static_cast<int>(rows), static_cast<int>(depth));
}

// --- Command wait, staging, and pipeline utilities ---------------------------

// Retries VkCompute::wait() until completion or confirmed VK_ERROR_DEVICE_LOST.
int wait_cmd(ncnn::VkCompute& cmd, const ncnn::VulkanDevice* probe_device,
             VkQueue borrowed_queue = VK_NULL_HANDLE);

int submit_wait(ncnn::VkCompute& cmd, const ncnn::VulkanDevice* probe_device);

// Drains every queue in a family during legacy VkTransfer error recovery.
void drain_queue_family(const ncnn::VulkanDevice* device, uint32_t family,
                        Span<VkQueue> queues) noexcept;

bool prepare_staging_batch(ncnn::VkMat& buf, size_t rows, uint32_t cols,
                           ncnn::VkAllocator* alloc, size_t elem_size = sizeof(float));

bool record_mapped_upload(ncnn::VkMat& staging, ncnn::VkMat& dst,
                          ncnn::VkCompute& cmd, const ncnn::Option& opt);

// Small read-only tables can stay in staging on unified memory.
NCNN_MOE_NODISCARD inline bool record_table(ncnn::VkMat& staging, ncnn::VkMat& dst, ncnn::VkCompute& cmd,
                                            const ncnn::Option& opt, const VulkanContext& context)
{
    if (!context.support_direct_host_buffer(staging.buffer_capacity()))
        return record_mapped_upload(staging, dst, cmd, opt);

    dst = bind_host_in(staging);
    return true;
}

// The caller has flushed the staging buffer. Activation kernels consume pack1.
bool record_mapped_act_upload(const ncnn::VkMat& staging, ncnn::VkMat& dst,
                              ncnn::VkCompute& cmd, ncnn::VulkanDevice* device,
                              const ncnn::Option& opt, DType src_dtype = DType::Float32);

bool fill_staging_upload(const ActivationBuffer& input, ncnn::VkMat& staging,
                         ncnn::VkAllocator* alloc);

bool fill_staging_values(const void* src, size_t count, size_t elem_size,
                         ncnn::VkMat& staging, ncnn::VkAllocator* alloc);

bool record_prepared_staging_upload(const ncnn::VkMat& staging, size_t rows,
                                    ncnn::VkMat& dst, ncnn::VkCompute& cmd,
                                    ncnn::VulkanDevice* device, const ncnn::Option& opt,
                                    DType src_dtype = DType::Float32);

bool record_staging_download(const ncnn::VkMat& src, size_t rows, uint32_t cols,
                             ncnn::VkMat& staging, ncnn::VkCompute& cmd,
                             ncnn::VulkanDevice* device, const ncnn::Option& opt,
                             DType dst_dtype = DType::Float32);

bool copy_staging_to_cpu_batch(ncnn::VkMat& staging, ActivationBuffer& output);

// Distinct outputs required; only same-index input/output alias is permitted.
bool copy_staging_to_cpu_batches(ncnn::VkMat& staging,
                                 Span<const ActivationBuffer*> inputs,
                                 Span<ActivationBuffer*> outputs,
                                 uint32_t cols);

bool prepare_float_upload(const TensorData& src, ncnn::Mat& dst);

NCNN_MOE_NODISCARD std::string prefix_shader(const char* src, int len, const char* defines);

// Compiles and caches a compute pipeline owned by VulkanContext.
NCNN_MOE_NODISCARD bool create_pipeline(const std::shared_ptr<VulkanContext>& ctx,
                                        const char* src,
                                        int len,
                                        const ncnn::Option& opt,
                                        uint64_t shader_variant,
                                        uint64_t pipe_variant,
                                        int lx,
                                        std::shared_ptr<ncnn::Pipeline>& dst,
                                        Span<const ncnn::vk_specialization_type> params = {},
                                        int subgroup_size = 0,
                                        int ly = 1,
                                        int lz = 1,
                                        bool lock_create = false);

// Variant that compiles from prefixed GLSL source while keying cache on base_src.
NCNN_MOE_NODISCARD bool create_pipeline_prefixed(const std::shared_ptr<VulkanContext>& ctx,
                                                 const char* base_src,
                                                 int base_len,
                                                 const char* defines,
                                                 const ncnn::Option& opt,
                                                 uint64_t pipe_variant,
                                                 int lx,
                                                 std::shared_ptr<ncnn::Pipeline>& dst,
                                                 Span<const ncnn::vk_specialization_type> params = {},
                                                 int subgroup_size = 0,
                                                 int ly = 1,
                                                 int lz = 1);

// Wraps a Vulkan ncnn::Layer so destruction defers to VulkanContext teardown
// or idle batch reset instead of locking command_mutex() in a deleter.
NCNN_MOE_NODISCARD std::shared_ptr<ncnn::Layer> own_vk_layer(const std::shared_ptr<VulkanContext>& ctx,
                                                             ncnn::Layer* layer,
                                                             const ncnn::Option& opt);

void compute_yarn_inv_freq(uint32_t rope_dim, uint32_t active_dim, float theta,
                           float scale, float ntk_alpha, float ntk_beta,
                           uint32_t orig_ctx, float* out) noexcept;

#else

class VulkanRuntime
{
public:
    VulkanRuntime() noexcept
    {
    }
};

#endif // NCNN_MOE_WITH_VULKAN

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_BACKENDS_VULKAN_CORE_CONTEXT_H
