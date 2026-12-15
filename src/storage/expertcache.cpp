#include "expertcache.h"
#include "expertresidency.h"
#include "graph/compiledoperator.h"
#include "kernels/bfloat16.h"
#include "kernels/int4.h"
#include "kernels/mxfp4.h"
#include "kernels/qnk.h"
#include "mappedfile.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#if defined(__APPLE__)
#include <Availability.h>
#endif

#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#define NCNN_MOE_CACHE_ENTRY_SPECULATIVE_BIT 0
#define NCNN_MOE_CACHE_ENTRY_EXACT_MISS_BIT  1
#define NCNN_MOE_CACHE_ENTRY_DISCARD_BIT     2

namespace ncnn {
namespace moe {

// Holds a loaded file range payload and whether it came from memory mapping.
struct ExpertLoadedRange
{
    MxFp4ByteBuffer data;
    bool mapped = false;
};

#if defined(_WIN32)
// Identifies one target TensorData destination for pipelined Direct row loading.
struct ExpertRowTarget
{
    const TensorData* source = nullptr;
    TensorData* destination = nullptr;
    size_t range = 0;
};

typedef Result<void> (*ExpertRowConverter)(const TensorData&, TensorData&, size_t, Span<const uint8_t>);

// Carries per-slot row conversion state for overlapped Windows Direct I/O.
struct ExpertConversionContext
{
    const ExpertRowTarget* targets;
    ExpertRowConverter convert;
};
#endif

// Describes one slice of an interleaved file-backed MXFP4 expert tensor pair.
struct InterleavedRange
{
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t destination = 0;
    uint32_t cluster = 0;
};

// Describes one merged contiguous read covering adjacent InterleavedRange items.
struct InterleavedCluster
{
    uint64_t offset = 0;
    uint64_t size = 0;
    ExpertLoadedRange loaded;
};

// Describes one slice of a contiguous gate/projection expert tensor pair.
struct ContiguousPairRange
{
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t destination = 0;
};

// Describes one file range belonging to a coalesced multi-expert batch read.
struct CoalescedRange
{
    const std::string* path = nullptr;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t entry = 0;
    uint32_t destination = 0;
    uint32_t cluster = 0;
};

// Describes one merged multi-expert read cluster in a coalesced batch.
struct CoalescedCluster
{
    const std::string* path = nullptr;
    uint64_t offset = 0;
    uint64_t size = 0;
    ExpertLoadedRange loaded;
};

// Describes one physical file extent inspected for adjacency coalescing.
struct ExpertPhysicalRange
{
    const std::string* path = nullptr;
    uint64_t offset = 0;
    uint64_t size = 0;
};

#if defined(_WIN32)
struct ThreadReadEvent
{
    ThreadReadEvent()
        : handle(CreateEventW(nullptr, TRUE, FALSE, nullptr))
    {
    }

    ~ThreadReadEvent()
    {
        if (handle != nullptr)
            CloseHandle(handle);
    }

    HANDLE handle = nullptr;
};

// Every Expert I/O worker issues reads serially.  Keep one overlapped event
// per worker instead of creating and closing a kernel object for every range;
// a cold routed wave can otherwise create tens of thousands of events.
static ThreadReadEvent& thread_read_event() noexcept
{
    static thread_local ThreadReadEvent event;
    return event;
}

static std::array<ThreadReadEvent, 3>& thread_direct_batch_events() noexcept
{
    static thread_local std::array<ThreadReadEvent, 3> events;
    return events;
}

#endif

struct ExpertCache::Entry
{
    enum class State
    {
        Queued,
        Loading,
        Ready,
        Failed
    };

    enum class ArcList
    {
        None,
        Recent,
        Frequent
    };

    enum Flag : uint32_t
    {
        Speculative = UINT32_C(1) << NCNN_MOE_CACHE_ENTRY_SPECULATIVE_BIT,
        FirstExactMiss = UINT32_C(1) << NCNN_MOE_CACHE_ENTRY_EXACT_MISS_BIT,
        DiscardWhenReady = UINT32_C(1) << NCNN_MOE_CACHE_ENTRY_DISCARD_BIT
    };

    State state = State::Queued;
    std::string key;
    uint64_t resident_size = 0;
    uint64_t stored_size = 0;
    bool has_exact_access = false;
    uint32_t residency_group = ExpertCache::invalid_residency_group;
    ArcList arc_list = ArcList::None;
    std::list<Entry*>::iterator arc_position;
    uint32_t flags = 0;
    Error error;
    TensorData gate_up_source;
    TensorData down_source;
    ExpertVictimExecutionMetadata victim_execution;
    std::shared_ptr<TensorData> gate_up;
    std::shared_ptr<TensorData> down;
    std::shared_ptr<const void> host_residency;
    CompiledOperator gate_up_operator;
    CompiledOperator down_operator;
};

struct ExpertCache::FileRangeReader
{
    typedef ExpertLoadedRange LoadedRange;
    friend class ExpertCache;

    static const uint32_t ReadPolicySampling = 0;
    static const uint32_t ReadPolicyBuffered = 1;
    static const uint32_t ReadPolicyDirect = 2;

#if defined(_WIN32)
    typedef HANDLE Handle;
    static Handle invalid_handle() noexcept
    {
        return INVALID_HANDLE_VALUE;
    }
#else
    typedef int Handle;
    static Handle invalid_handle() noexcept
    {
        return -1;
    }
#endif

    FileRangeReader()
    {
#if defined(_WIN32)
        adaptive_read_policy.init(static_cast<int32_t>(ReadPolicyDirect));
#else
        adaptive_read_policy.init(static_cast<int32_t>(ReadPolicyBuffered));
#endif
        adaptive_sample_ticket.init(0);
        adaptive_direct_samples.init(0);
        adaptive_buffered_samples.init(0);
        adaptive_direct_bytes.init(0);
        adaptive_buffered_bytes.init(0);
        adaptive_direct_nanoseconds.init(0);
        adaptive_buffered_nanoseconds.init(0);
        direct_read_ranges.init(0);
        direct_read_bytes.init(0);
        direct_read_fallbacks.init(0);
        buffered_read_ranges.init(0);
        buffered_read_bytes.init(0);
    }

    ~FileRangeReader()
    {
        handle_mutex.lock();
        for (const auto& item : handles)
            close_handle(item.second);
#if defined(_WIN32)
        for (const auto& item : direct_handles)
            close_handle(item.second);
#endif
        handle_mutex.unlock();
    }

    Result<LoadedRange> load(const std::string& path, uint64_t offset, uint64_t size, ExpertIoMode io_mode)
    {
        return load(path, offset, size, io_mode, nullptr, 0);
    }

    // A scratch-backed result is consumed before this worker's next read.
    // Only normalized Expert payloads are published to ARC or caller leases.
    Result<LoadedRange> load(const std::string& path, uint64_t offset, uint64_t size, ExpertIoMode io_mode,
                             MxFp4ByteBuffer* scratch, uint64_t scratch_limit)
    {
        if (size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        {
            return Error{
                ErrorCode::InvalidModel,
                "expert shard range is too large: " + path};
        }
        if (io_mode == ExpertIoMode::Mmap)
        {
            auto mapping = MappedFileRange::open(path, offset, size);
            if (mapping)
            {
                mapping.value()->prefault();
                LoadedRange loaded;
                loaded.data = mapping.value()->share_bytes();
                loaded.mapped = true;
                return loaded;
            }
        }
#if defined(_WIN32)
        const bool adaptive = io_mode == ExpertIoMode::Auto || io_mode == ExpertIoMode::Mmap;
        const uint32_t policy = static_cast<uint32_t>(adaptive_read_policy.load());
        const bool sample = adaptive && policy == ReadPolicySampling && size >= 1024 * 1024;
        const bool try_direct = io_mode == ExpertIoMode::Direct
                                || (adaptive
                                    && (policy == ReadPolicyDirect
                                        || (sample && adaptive_sample_ticket.fetch_add(1) % 2 == 1)));
        if (try_direct)
        {
            const uint64_t started_us = sample ? monotonic_time_us() : 0;
            auto direct = read_direct(path, offset, size, scratch, scratch_limit);
            if (direct)
            {
                direct_read_ranges.fetch_add(1);
                direct_read_bytes.fetch_add(size);
                if (sample)
                {
                    const uint64_t ended_us = monotonic_time_us();
                    const uint64_t elapsed_us = ended_us > started_us ? ended_us - started_us : 0;
                    const uint64_t elapsed = std::max<uint64_t>(1, elapsed_us * 1000u);
                    record_adaptive_sample(true, size, elapsed);
                }
                LoadedRange loaded;
                loaded.data = std::move(direct).value();
                return loaded;
            }
            direct_read_fallbacks.fetch_add(1);
            if (adaptive)
            {
                adaptive_read_policy.store(static_cast<int32_t>(ReadPolicyBuffered));
            }
        }
#endif

#if defined(_WIN32)
        const uint64_t buffered_started_us = sample ? monotonic_time_us() : 0;
#endif
        LoadedRange loaded;
        if (scratch && size <= scratch_limit)
        {
            if (scratch->size() < size)
                scratch->resize(static_cast<size_t>(size));
            loaded.data = MxFp4ByteBuffer(scratch->storage, static_cast<size_t>(size));
        }
        else
        {
            loaded.data.resize(static_cast<size_t>(size));
        }
        auto status = read(path, offset, loaded.data);
        if (!status)
            return status.error();
#if defined(_WIN32)
        if (sample)
        {
            const uint64_t buffered_ended_us = monotonic_time_us();
            const uint64_t buffered_us = buffered_ended_us > buffered_started_us ? buffered_ended_us - buffered_started_us : 0;
            const uint64_t buffered_elapsed = std::max<uint64_t>(1, buffered_us * 1000u);
            record_adaptive_sample(false, size, buffered_elapsed);
        }
#endif
        return loaded;
    }

    void record_adaptive_sample(bool use_direct, uint64_t size, uint64_t nanoseconds)
    {
        if (use_direct)
        {
            adaptive_direct_bytes.fetch_add(size);
            adaptive_direct_nanoseconds.fetch_add(nanoseconds);
            adaptive_direct_samples.fetch_add(1);
        }
        else
        {
            adaptive_buffered_bytes.fetch_add(size);
            adaptive_buffered_nanoseconds.fetch_add(nanoseconds);
            adaptive_buffered_samples.fetch_add(1);
        }
        if (adaptive_direct_samples.load() < 16 || adaptive_buffered_samples.load() < 16)
        {
            return;
        }

        const long double direct_rate = static_cast<long double>(adaptive_direct_bytes.load())
                                        / static_cast<long double>(adaptive_direct_nanoseconds.load());
        const long double buffered_rate = static_cast<long double>(adaptive_buffered_bytes.load())
                                          / static_cast<long double>(adaptive_buffered_nanoseconds.load());
        adaptive_read_policy.store(static_cast<int32_t>(direct_rate > buffered_rate * 1.05L ? ReadPolicyDirect : ReadPolicyBuffered));
    }

    NCNN_MOE_NODISCARD uint32_t selected_read_policy() const noexcept
    {
        return static_cast<uint32_t>(adaptive_read_policy.load());
    }

    void populate_statistics(ExpertCacheStatistics& result) const noexcept
    {
        result.direct_read_ranges = direct_read_ranges.load();
        result.direct_read_bytes = direct_read_bytes.load();
        result.direct_read_fallbacks = direct_read_fallbacks.load();
        result.buffered_read_ranges = buffered_read_ranges.load();
        result.buffered_read_bytes = buffered_read_bytes.load();
        result.adaptive_read_policy = selected_read_policy();
    }

#if defined(_WIN32)
    static const uint64_t direct_alignment = 64 * 1024;
    struct DirectPlan
    {
        uint64_t aligned_offset = 0;
        uint64_t prefix = 0;
        uint64_t logical_size = 0;
        uint64_t request_size = 0;
    };

    static Result<DirectPlan> plan_direct_read(const std::string& path, uint64_t offset, uint64_t size)
    {
        const uint64_t aligned_offset = offset - offset % direct_alignment;
        const uint64_t prefix = offset - aligned_offset;
        if (size > std::numeric_limits<uint64_t>::max() - prefix)
        {
            return Error{
                ErrorCode::InvalidModel,
                "direct Expert range overflows: " + path};
        }
        const uint64_t logical_size = prefix + size;
        if (logical_size > std::numeric_limits<uint64_t>::max() - (direct_alignment - 1))
        {
            return Error{
                ErrorCode::InvalidModel,
                "aligned direct Expert range overflows: " + path};
        }
        const uint64_t request_size = (logical_size + direct_alignment - 1) / direct_alignment * direct_alignment;
        if (request_size == 0 || request_size > std::numeric_limits<DWORD>::max())
        {
            return Error{
                ErrorCode::InvalidArgument,
                "direct Expert range is outside the supported size"};
        }
        return DirectPlan{aligned_offset, prefix, logical_size, request_size};
    }

    Result<MxFp4ByteBuffer> direct_buffer(uint64_t request_size, MxFp4ByteBuffer* scratch, uint64_t scratch_limit)
    {
        const bool retain = scratch && request_size <= scratch_limit;
        const bool reuse = retain && scratch->size() >= request_size
                           && reinterpret_cast<uintptr_t>(scratch->data()) % direct_alignment == 0;
        uint8_t* allocation = reuse ? scratch->data() : nullptr;
        std::shared_ptr<uint8_t> owner;
        if (reuse)
        {
            owner = scratch->storage;
        }
        else
        {
            allocation = static_cast<uint8_t*>(VirtualAlloc(nullptr, static_cast<SIZE_T>(request_size), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            if (!allocation)
            {
                return Error{
                    ErrorCode::IoError,
                    "cannot allocate aligned direct Expert buffer"};
            }
            owner = std::shared_ptr<uint8_t>(allocation,
                                             [](uint8_t* pointer) {
                                                 if (pointer)
                                                     VirtualFree(pointer, 0, MEM_RELEASE);
                                             });
            if (retain)
            {
                *scratch = MxFp4ByteBuffer(owner, static_cast<size_t>(request_size));
            }
        }
        return MxFp4ByteBuffer(std::move(owner), static_cast<size_t>(request_size));
    }

    Result<MxFp4ByteBuffer> read_direct(const std::string& path, uint64_t offset, uint64_t size,
                                        MxFp4ByteBuffer* scratch, uint64_t scratch_limit)
    {
        const HANDLE read_event = thread_read_event().handle;
        if (read_event == nullptr)
            return Error{ErrorCode::IoError, "cannot create direct Expert read event: " + path};
        auto planned = plan_direct_read(path, offset, size);
        if (!planned)
            return planned.error();
        const DirectPlan plan = planned.value();
        auto handle_result = direct_handle_for(path);
        if (!handle_result)
            return handle_result.error();
        const Handle handle = handle_result.value();
        auto buffer = direct_buffer(plan.request_size, scratch, scratch_limit);
        if (!buffer)
            return buffer.error();
        uint8_t* allocation = buffer.value().data();

        OVERLAPPED operation{};
        operation.Offset = static_cast<DWORD>(plan.aligned_offset);
        operation.OffsetHigh = static_cast<DWORD>(plan.aligned_offset >> 32);
        operation.hEvent = read_event;
        if (operation.hEvent == nullptr || !ResetEvent(operation.hEvent))
        {
            return Error{
                ErrorCode::IoError,
                "cannot prepare direct Expert read event: " + path};
        }
        DWORD read_bytes = 0;
        const BOOL started = ReadFile(handle, allocation, static_cast<DWORD>(plan.request_size), nullptr, &operation);
        const DWORD start_error = started ? ERROR_SUCCESS : GetLastError();
        if (!started && start_error != ERROR_IO_PENDING)
        {
            return Error{
                ErrorCode::IoError,
                "cannot start direct Expert read: " + path};
        }
        const BOOL completed = GetOverlappedResult(handle, &operation, &read_bytes, TRUE);
        if (!completed || static_cast<uint64_t>(read_bytes) < plan.logical_size)
        {
            return Error{
                ErrorCode::IoError,
                "cannot complete direct Expert read: " + path};
        }

        std::shared_ptr<uint8_t> view(buffer.value().storage, allocation + static_cast<size_t>(plan.prefix));
        return MxFp4ByteBuffer(std::move(view), static_cast<size_t>(size));
    }

    struct DirectRange
    {
        const std::string* path = nullptr;
        uint64_t offset = 0;
        uint64_t size = 0;
    };

    struct DirectSlot
    {
        DirectPlan plan;
        const DirectRange* range = nullptr;
        HANDLE handle = INVALID_HANDLE_VALUE;
        OVERLAPPED operation{};
        uint8_t* base = nullptr;
        bool active = false;
        bool fallback = false;
        bool processed = false;
    };

    void completed_direct_slot(const DirectSlot& slot) noexcept
    {
        direct_read_ranges.fetch_add(1);
        direct_read_bytes.fetch_add(slot.range->size);
    }

    // Cancels and drains all submitted OVERLAPPED reads before slot storage ends.
    void drain_direct_slots(DirectSlot* slots, size_t count) noexcept
    {
        for (size_t index = 0; index < count; ++index)
        {
            if (slots[index].active)
                CancelIoEx(slots[index].handle, &slots[index].operation);
        }
        for (size_t index = 0; index < count; ++index)
        {
            DirectSlot& slot = slots[index];
            if (!slot.active)
                continue;
            DWORD bytes = 0;
            const BOOL completed = GetOverlappedResult(slot.handle, &slot.operation, &bytes, TRUE);
            slot.active = false;
            if (completed && static_cast<uint64_t>(bytes) >= slot.plan.logical_size)
                completed_direct_slot(slot);
            // An intentional cancellation is not a failed Direct-policy
            // probe and must not force Auto to Buffered or request retry.
        }
    }

    typedef Result<void> (*DirectConverter)(const void*, size_t, Span<const uint8_t>);

    Result<void> load_direct_batch_impl(Span<const DirectRange> ranges,
                                        size_t cursor,
                                        size_t count,
                                        const std::array<DirectPlan, 3>& plans,
                                        MxFp4ByteBuffer& arena,
                                        std::array<ThreadReadEvent, 3>& events,
                                        ExpertIoMode io_mode,
                                        const void* conversion_context,
                                        DirectConverter convert,
                                        std::array<DirectSlot, 3>& slots)
    {
        const auto fail_direct = [&](DirectSlot& slot) {
            slot.fallback = true;
            direct_read_fallbacks.fetch_add(1);
            if (io_mode == ExpertIoMode::Auto)
                adaptive_read_policy.store(static_cast<int32_t>(ReadPolicyBuffered));
        };
        uint64_t arena_offset = 0;
        for (size_t index = 0; index < count; ++index)
        {
            DirectSlot& slot = slots[index];
            slot.range = &ranges[cursor + index];
            slot.plan = plans[index];
            slot.base = arena.data() + static_cast<size_t>(arena_offset);
            arena_offset += slot.plan.request_size;
            // A failure in an earlier submission only changes work which
            // has not yet been submitted; already active slots complete.
            if (io_mode == ExpertIoMode::Auto && selected_read_policy() != ReadPolicyDirect)
            {
                slot.fallback = true;
                continue;
            }
            auto handle = direct_handle_for(*slot.range->path);
            slot.operation.Offset = static_cast<DWORD>(slot.plan.aligned_offset);
            slot.operation.OffsetHigh = static_cast<DWORD>(slot.plan.aligned_offset >> 32);
            slot.operation.hEvent = events[index].handle;
            if (!handle || !slot.operation.hEvent || !ResetEvent(slot.operation.hEvent))
            {
                fail_direct(slot);
                continue;
            }
            slot.handle = handle.value();
            const BOOL started = ReadFile(slot.handle, slot.base, static_cast<DWORD>(slot.plan.request_size), nullptr, &slot.operation);
            const DWORD error = started ? ERROR_SUCCESS : GetLastError();
            if (!started && error != ERROR_IO_PENDING)
            {
                fail_direct(slot);
                continue;
            }
            slot.active = true;
        }

        size_t remaining = count;
        while (remaining != 0)
        {
            size_t selected = count;
            std::array<HANDLE, 3> waiting{};
            std::array<size_t, 3> waiting_slots{};
            DWORD waiting_count = 0;
            for (size_t index = 0; index < count; ++index)
            {
                if (slots[index].processed)
                    continue;
                if (slots[index].fallback)
                {
                    selected = index;
                    break;
                }
                waiting[waiting_count] = slots[index].operation.hEvent;
                waiting_slots[waiting_count++] = index;
            }
            if (selected == count)
            {
                const DWORD completed = WaitForMultipleObjects(waiting_count, waiting.data(), FALSE, INFINITE);
                if (completed - WAIT_OBJECT_0 >= waiting_count)
                    return Error{ErrorCode::IoError, "cannot wait for pipelined Direct Expert reads"};
                selected = waiting_slots[completed - WAIT_OBJECT_0];
            }
            DirectSlot& slot = slots[selected];
            bool direct_complete = false;
            if (slot.active)
            {
                DWORD bytes = 0;
                const BOOL completed = GetOverlappedResult(slot.handle, &slot.operation, &bytes, FALSE);
                if (!completed && GetLastError() == ERROR_IO_INCOMPLETE)
                    continue;
                slot.active = false;
                if (completed && static_cast<uint64_t>(bytes) >= slot.plan.logical_size)
                {
                    completed_direct_slot(slot);
                    direct_complete = true;
                }
                else
                {
                    fail_direct(slot);
                }
            }
            if (slot.fallback)
            {
                // This slot is disjoint from every still-pending Direct
                // destination. Never retry through the arena base owner.
                auto read_status = read(*slot.range->path, slot.range->offset,
                                        Span<uint8_t>(slot.base, static_cast<size_t>(slot.range->size)));
                if (!read_status)
                    return read_status.error();
            }
            const uint8_t* payload = slot.base + (direct_complete ? static_cast<size_t>(slot.plan.prefix) : 0);
            auto converted = convert(conversion_context, cursor + selected, Span<const uint8_t>(payload, static_cast<size_t>(slot.range->size)));
            if (!converted)
                return converted.error();
            slot.processed = true;
            --remaining;
        }
        return {};
    }

    Result<void> load_direct_ranges(Span<const DirectRange> ranges, ExpertIoMode io_mode,
                                    MxFp4ByteBuffer& scratch, uint64_t scratch_limit,
                                    const void* conversion_context, DirectConverter convert)
    {
        auto& events = thread_direct_batch_events();
        size_t cursor = 0;
        while (cursor < ranges.size())
        {
            std::array<DirectPlan, 3> plans{};
            size_t count = 0;
            uint64_t arena_size = 0;
            const bool direct = io_mode == ExpertIoMode::Direct
                                || (io_mode == ExpertIoMode::Auto && selected_read_policy() == ReadPolicyDirect);
            if (direct)
            {
                while (count < plans.size() && cursor + count < ranges.size())
                {
                    const DirectRange& range = ranges[cursor + count];
                    auto plan = plan_direct_read(*range.path, range.offset, range.size);
                    if (!plan || plan.value().request_size > scratch_limit - arena_size)
                        break;
                    plans[count] = plan.value();
                    arena_size += plan.value().request_size;
                    ++count;
                }
            }
            // Preserve the complete scalar policy (including over-cap Direct
            // allocation, adaptive sampling, and fallback) for one large bank.
            if (count < 2)
            {
                const DirectRange& range = ranges[cursor];
                auto raw = load(*range.path, range.offset, range.size, io_mode, &scratch, scratch_limit);
                if (!raw)
                    return raw.error();
                auto converted = convert(conversion_context, cursor, Span<const uint8_t>(raw.value().data.data(), raw.value().data.size()));
                if (!converted)
                    return converted.error();
                ++cursor;
                continue;
            }

            // All slots are planned and the arena is grown before the first
            // submission. No pending operation can observe resize or reuse.
            auto arena = direct_buffer(arena_size, &scratch, scratch_limit);
            if (!arena)
            {
                // Allocation pressure preserves the existing scalar fallback
                // instead of making pipelining a new model-admission limit.
                const DirectRange& range = ranges[cursor];
                auto raw = load(*range.path, range.offset, range.size, io_mode, &scratch, scratch_limit);
                if (!raw)
                    return raw.error();
                auto converted = convert(conversion_context, cursor, Span<const uint8_t>(raw.value().data.data(), raw.value().data.size()));
                if (!converted)
                    return converted.error();
                ++cursor;
                continue;
            }
            std::array<DirectSlot, 3> slots{};
            Result<void> batch_status;
            try
            {
                batch_status = load_direct_batch_impl(ranges, cursor, count, plans, arena.value(), events, io_mode, conversion_context, convert, slots);
            }
            catch (...)
            {
                drain_direct_slots(slots.data(), count);
                throw;
            }
            drain_direct_slots(slots.data(), count);
            if (!batch_status)
                return batch_status.error();
            cursor += count;
        }
        return {};
    }
#endif

    Result<void> read(const std::string& path, uint64_t offset, MxFp4ByteBuffer& destination)
    {
        return read(path, offset, Span<uint8_t>(destination.data(), destination.size()));
    }

    Result<void> read(const std::string& path, uint64_t offset, Span<uint8_t> destination)
    {
#if defined(_WIN32)
        const HANDLE read_event = thread_read_event().handle;
        if (read_event == nullptr)
        {
            return Error{
                ErrorCode::IoError,
                "cannot create expert shard read event: " + path};
        }
#endif
        auto handle_result = handle_for(path);
        if (!handle_result)
            return handle_result.error();
        const Handle handle = handle_result.value();

        size_t completed = 0;
        while (completed < destination.size())
        {
#if defined(_WIN32)
            const size_t remaining = destination.size() - completed;
            const DWORD request = static_cast<DWORD>(std::min<size_t>(remaining, static_cast<size_t>(std::numeric_limits<DWORD>::max())));
            const uint64_t current_offset = offset + completed;
            OVERLAPPED operation{};
            operation.Offset = static_cast<DWORD>(current_offset);
            operation.OffsetHigh = static_cast<DWORD>(current_offset >> 32);
            operation.hEvent = read_event;
            if (!ResetEvent(operation.hEvent))
                return Error{ErrorCode::IoError, "cannot reset expert shard read event: " + path};

            DWORD read_bytes = 0;
            const BOOL started = ReadFile(handle, destination.data() + completed, request, nullptr, &operation);
            const DWORD start_error = started ? ERROR_SUCCESS : GetLastError();
            if (!started && start_error != ERROR_IO_PENDING)
            {
                return Error{
                    ErrorCode::IoError,
                    "cannot read expert shard range: " + path};
            }
            if (!GetOverlappedResult(handle, &operation, &read_bytes, TRUE))
            {
                return Error{
                    ErrorCode::IoError,
                    "cannot complete expert shard range: " + path};
            }
            if (read_bytes == 0)
                return Error{ErrorCode::IoError, "expert shard range is truncated: " + path};
            completed += read_bytes;
#else
            const size_t remaining = destination.size() - completed;
            const size_t request = std::min<size_t>(remaining, static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
            const uint64_t current_offset = offset + completed;
            if (current_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()))
            {
                return Error{ErrorCode::InvalidModel, "expert file offset is too large: " + path};
            }
            const ssize_t read_bytes = pread(handle, destination.data() + completed, request, static_cast<off_t>(current_offset));
            if (read_bytes < 0)
            {
                if (errno == EINTR)
                    continue;
                return Error{
                    ErrorCode::IoError,
                    "cannot read expert shard range: " + path + ": " + std::strerror(errno)};
            }
            if (read_bytes == 0)
                return Error{ErrorCode::IoError, "expert shard range is truncated: " + path};
            completed += static_cast<size_t>(read_bytes);
#endif
        }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        if (!destination.empty())
        {
            posix_fadvise(handle, static_cast<off_t>(offset), static_cast<off_t>(destination.size()), POSIX_FADV_DONTNEED);
        }
#endif
        buffered_read_ranges.fetch_add(1);
        buffered_read_bytes.fetch_add(destination.size());
        return {};
    }

#if !defined(_WIN32) && (!defined(__APPLE__) || __MAC_OS_X_VERSION_MIN_REQUIRED >= 110000)
    Result<void> read_scatter(const std::string& path,
                              uint64_t offset,
                              uint64_t size,
                              Span<iovec> destinations)
    {
        const uint64_t maximum_offset = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
        if (size == 0
            || size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
            || size > static_cast<uint64_t>(std::numeric_limits<ssize_t>::max())
            || size > maximum_offset
            || offset > maximum_offset
            || size - 1 > maximum_offset - offset)
        {
            return Error{ErrorCode::InvalidModel, "invalid coalesced Expert file range: " + path};
        }

        uint64_t destination_size = 0;
        for (const iovec& destination : destinations)
        {
            if (!destination.iov_base
                || destination.iov_len == 0
                || destination.iov_len > std::numeric_limits<uint64_t>::max() - destination_size)
            {
                return Error{ErrorCode::InvalidModel, "invalid coalesced Expert destination: " + path};
            }
            destination_size += destination.iov_len;
        }
        if (destination_size != size)
            return Error{ErrorCode::InvalidModel, "coalesced Expert destination size does not match file range: " + path};

        static const size_t maximum_iov_count = [] {
            size_t maximum = 16;
#if defined(IOV_MAX)
            maximum = static_cast<size_t>(IOV_MAX);
#endif
#if defined(_SC_IOV_MAX)
            const long runtime_maximum = sysconf(_SC_IOV_MAX);
            if (runtime_maximum > 0)
                maximum = static_cast<size_t>(runtime_maximum);
#endif
            return std::min(maximum, static_cast<size_t>(std::numeric_limits<int>::max()));
        }();

        auto handle_result = handle_for(path);
        if (!handle_result)
            return handle_result.error();
        const Handle handle = handle_result.value();
        size_t first_destination = 0;
        size_t completed = 0;
        while (completed < static_cast<size_t>(size))
        {
            if (first_destination == destinations.size())
                return Error{ErrorCode::InvalidModel, "coalesced Expert destinations ended early: " + path};
            const size_t vector_count = std::min(maximum_iov_count, destinations.size() - first_destination);
            ssize_t read_bytes = 0;
            do
            {
                read_bytes = preadv(handle,
                                    destinations.data() + first_destination,
                                    static_cast<int>(vector_count),
                                    static_cast<off_t>(offset + completed));
            } while (read_bytes < 0 && errno == EINTR);
            if (read_bytes < 0)
            {
                return Error{
                    ErrorCode::IoError,
                    "cannot read coalesced Expert shard range: " + path + ": " + std::strerror(errno)};
            }
            if (read_bytes == 0)
                return Error{ErrorCode::IoError, "coalesced Expert shard range is truncated: " + path};

            size_t remaining = static_cast<size_t>(read_bytes);
            if (remaining > static_cast<size_t>(size) - completed)
                return Error{ErrorCode::IoError, "coalesced Expert read exceeded its file range: " + path};
            completed += remaining;
            while (remaining != 0)
            {
                iovec& destination = destinations[first_destination];
                if (remaining >= destination.iov_len)
                {
                    remaining -= destination.iov_len;
                    ++first_destination;
                }
                else
                {
                    destination.iov_base = static_cast<uint8_t*>(destination.iov_base) + remaining;
                    destination.iov_len -= remaining;
                    remaining = 0;
                }
            }
        }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        posix_fadvise(handle, static_cast<off_t>(offset), static_cast<off_t>(size), POSIX_FADV_DONTNEED);
#endif
        buffered_read_ranges.fetch_add(1);
        buffered_read_bytes.fetch_add(size);
        return {};
    }
#endif

private:
    static void close_handle(Handle handle) noexcept
    {
#if defined(_WIN32)
        CloseHandle(handle);
#else
        close(handle);
#endif
    }

#if defined(_WIN32)
    Result<Handle> direct_handle_for(const std::string& path)
    {
        {
            handle_mutex.lock();
            const auto existing = direct_handles.find(path);
            if (existing != direct_handles.end())
            {
                const Handle found = existing->second;
                handle_mutex.unlock();
                return found;
            }
            handle_mutex.unlock();
        }

        const std::wstring native_path = FilePath(path).wstring();
        const Handle handle = CreateFileW(native_path.c_str(),
                                          GENERIC_READ,
                                          FILE_SHARE_READ,
                                          nullptr,
                                          OPEN_EXISTING,
                                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
                                          nullptr);
        if (handle == invalid_handle())
        {
            return Error{
                ErrorCode::IoError,
                "cannot open direct Expert shard: " + path};
        }
        handle_mutex.lock();
        Handle result_handle = handle;
        try
        {
            const auto inserted = direct_handles.emplace(path, handle);
            if (!inserted.second)
            {
                close_handle(handle);
                result_handle = inserted.first->second;
            }
        }
        catch (...)
        {
            handle_mutex.unlock();
            close_handle(handle);
            throw;
        }
        handle_mutex.unlock();
        return result_handle;
    }
#endif

    Result<Handle> handle_for(const std::string& path)
    {
        {
            handle_mutex.lock();
            const auto existing = handles.find(path);
            if (existing != handles.end())
            {
                const Handle found = existing->second;
                handle_mutex.unlock();
                return found;
            }
            handle_mutex.unlock();
        }

#if defined(_WIN32)
        const std::wstring native_path = FilePath(path).wstring();
        const Handle handle = CreateFileW(native_path.c_str(),
                                          GENERIC_READ,
                                          FILE_SHARE_READ,
                                          nullptr,
                                          OPEN_EXISTING,
                                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                                          nullptr);
#else
        const Handle handle = open(path.c_str(), O_RDONLY);
#endif
        if (handle == invalid_handle())
            return Error{ErrorCode::IoError, "cannot open expert shard: " + path};

#if defined(__APPLE__) && defined(F_NOCACHE)
        (void)fcntl(handle, F_NOCACHE, 1);
#endif
        handle_mutex.lock();
        Handle result_handle = handle;
        try
        {
            const auto inserted = handles.emplace(path, handle);
            if (!inserted.second)
            {
                close_handle(handle);
                result_handle = inserted.first->second;
            }
        }
        catch (...)
        {
            handle_mutex.unlock();
            close_handle(handle);
            throw;
        }
        handle_mutex.unlock();
        return result_handle;
    }

    static void run_load_task(FileRangeReader* reader,
                              const std::string* path,
                              uint64_t offset,
                              uint64_t size,
                              ExpertIoMode io_mode,
                              Result<LoadedRange>* out)
    {
        try
        {
            *out = reader->load(*path, offset, size, io_mode);
        }
        catch (...)
        {
            *out = Error{ErrorCode::IoError, "parallel shard range read failed: " + *path};
        }
    }

    Mutex handle_mutex;
    std::unordered_map<std::string, Handle> handles;
#if defined(_WIN32)
    std::unordered_map<std::string, Handle> direct_handles;
#endif
    AtomicInt32 adaptive_read_policy;
    AtomicUint64 adaptive_sample_ticket;
    AtomicUint64 adaptive_direct_samples;
    AtomicUint64 adaptive_buffered_samples;
    AtomicUint64 adaptive_direct_bytes;
    AtomicUint64 adaptive_buffered_bytes;
    AtomicUint64 adaptive_direct_nanoseconds;
    AtomicUint64 adaptive_buffered_nanoseconds;
    AtomicUint64 direct_read_ranges;
    AtomicUint64 direct_read_bytes;
    AtomicUint64 direct_read_fallbacks;
    AtomicUint64 buffered_read_ranges;
    AtomicUint64 buffered_read_bytes;
};

ExpertCache::ExpertCache(uint64_t _cache_size,
                         uint32_t num_io_threads,
                         std::shared_ptr<ExpertVictimCache> _victim_cache,
                         ExpertIoMode _io_mode,
                         uint32_t _flags,
                         uint32_t num_residency_groups,
                         bool _reserve_cpu_packed_weights)
    : cache_size(_cache_size),
      residency_group_sizes(num_residency_groups, 0),
      reader(std::unique_ptr<FileRangeReader>(new FileRangeReader())),
      victim_cache(std::move(_victim_cache)),
      io_mode(_io_mode),
      flags(_flags),
      reserve_cpu_packed_weights(_reserve_cpu_packed_weights)
{
    dropped_speculative_admissions.init(0);
    if (num_io_threads == 0)
    {
        const uint32_t hardware = std::max(1u, std::thread::hardware_concurrency());
        num_io_threads = std::min(4u, hardware);
    }
    num_io_threads = std::max(1u, num_io_threads);
    try
    {
        workers.reserve(num_io_threads);
        for (uint32_t worker = 0; worker < num_io_threads; ++worker)
            workers.emplace_back(&ExpertCache::worker_loop, this);
    }
    catch (...)
    {
        stop_workers();
        throw;
    }
}

ExpertCache::~ExpertCache()
{
    stop_workers();
    // Leases may outlive the cache, but those payloads are no longer reachable
    // by a cache lookup and must not advertise a host fallback copy.
    set_residency_coordinator({});
}

void ExpertCache::set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator)
{
    // Victim caches own a different scheduler mutex. Propagate outside the
    // host lock; the coordinator itself never calls back into either cache.
    if (victim_cache)
        victim_cache->set_residency_coordinator(coordinator);
    mutex.lock();
    try
    {
        residency_coordinator = std::move(coordinator);
        for (const auto& item : entries)
        {
            Entry& entry = *item.second;
            entry.host_residency.reset();
            if (residency_coordinator && entry.state == Entry::State::Ready)
                entry.host_residency = residency_coordinator->register_host(entry.key);
        }
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
}

void ExpertCache::stop_workers()
{
    mutex.lock();
    stopping = true;
    low_priority.clear();
    mutex.unlock();
    work_available.broadcast();
    for (std::thread& worker : workers)
    {
        if (worker.joinable())
            worker.join();
    }
}

void ExpertCache::resolve_predictions(uint32_t residency_group, Span<const StringView> demanded_keys)
{
    mutex.lock();
    try
    {
        for (auto iterator = entries.begin(); iterator != entries.end();)
        {
            const std::shared_ptr<Entry>& entry = iterator->second;
            if (!entry || entry->residency_group != residency_group || !has_flag(entry->flags, Entry::Speculative))
            {
                ++iterator;
                continue;
            }
            const bool demanded = std::find(demanded_keys.begin(), demanded_keys.end(), StringView(entry->key)) != demanded_keys.end();
            if (demanded)
            {
                ++iterator;
                continue;
            }
            if (entry->state == Entry::State::Loading)
            {
                entry->flags |= Entry::DiscardWhenReady;
                ++iterator;
                continue;
            }
            if (entry->state == Entry::State::Queued)
            {
                entry->state = Entry::State::Failed;
                entry->error = Error{ErrorCode::InternalError, "speculative Expert read was cancelled"};
                ++cancelled_speculative_reads;
            }
            else if (entry->state == Entry::State::Ready)
            {
                ++unused_speculative_reads;
            }
            remove_resident_locked(*entry, false);
            iterator = entries.erase(iterator);
        }
        if (high_priority.empty() && active_jobs == 0)
            idle.broadcast();
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
}

void ExpertCache::wait_for_background_work()
{
    mutex.lock();
    while (!high_priority.empty() || !low_priority.empty() || active_jobs != 0)
        idle.wait(mutex);
    mutex.unlock();

    if (victim_cache)
        victim_cache->wait_for_background_work();
}

static bool is_file_bf16(const TensorData& tensor) noexcept
{
    if (tensor.dtype != DType::BFloat16
        || tensor.shape.size() != 2
        || !tensor.mapped_data)
    {
        return false;
    }
    const uint64_t elements = static_cast<uint64_t>(tensor.shape[0])
                              * tensor.shape[1];
    if (elements == 0
        || elements > std::numeric_limits<uint64_t>::max() / sizeof(uint16_t)
        || elements > std::numeric_limits<size_t>::max())
    {
        return false;
    }
    return tensor.mapped_size == elements * sizeof(uint16_t)
           && tensor.bfloat16_values().size() == static_cast<size_t>(elements);
}

bool is_deferred_f32_bf16(const TensorData& tensor) noexcept
{
    if (tensor.dtype != DType::BFloat16 || tensor.shape.size() != 2
        || !tensor.mxfp4_file_storage || tensor.mapped_data || tensor.mapped_size != 0
        || !tensor.float32_data.empty() || !tensor.bfloat16_data.empty()
        || !tensor.quantized_data.empty() || !tensor.mxfp4_blocks.empty()
        || is_qnk_dtype(tensor.qnk_dtype))
        return false;
    const uint64_t elems = tensor.element_count();
    if (elems == 0 || elems > std::numeric_limits<uint64_t>::max() / sizeof(float)
        || elems > std::numeric_limits<size_t>::max())
        return false;
    const MxFp4FileStorage& file = *tensor.mxfp4_file_storage;
    return file.layout == MxFp4FileLayout::Separate
           && !file.interleave_rows
           && !file.blocks_path.empty()
           && file.blocks_size == elems * sizeof(float)
           && file.blocks_offset <= std::numeric_limits<uint64_t>::max() - file.blocks_size
           && file.scales_path.empty()
           && file.secondary_blocks_path.empty();
}

bool has_bf16_payload(const TensorData& tensor) noexcept
{
    return tensor.bfloat16_values().size() == tensor.element_count()
           || is_deferred_f32_bf16(tensor);
}

static bool is_bf16_file_source(const TensorData& tensor) noexcept
{
    return is_file_bf16(tensor) || is_deferred_f32_bf16(tensor);
}

static bool is_supported_file_backed_pair(const TensorData& gate_up,
                                          const TensorData& down) noexcept
{
    const bool mxfp4_pair = gate_up.dtype == DType::MxFp4
                            && down.dtype == DType::MxFp4
                            && gate_up.mxfp4_file_storage
                            && down.mxfp4_file_storage;
    const bool qnk_pair = is_qnk_dtype(gate_up.dtype)
                          && is_qnk_dtype(down.dtype)
                          && gate_up.mxfp4_file_storage
                          && down.mxfp4_file_storage;
    const bool bf16_pair = is_bf16_file_source(gate_up) && is_bf16_file_source(down);
    return mxfp4_pair || qnk_pair || bf16_pair;
}

bool ExpertCache::is_file_backed_pair(const TensorData& gate_up, const TensorData& down) noexcept
{
    return is_supported_file_backed_pair(gate_up, down);
}

static Result<uint64_t> gguf_mxfp4_stored_size(const TensorData& tensor)
{
    const MxFp4FileStorage& file = *tensor.mxfp4_file_storage;
    if (tensor.shape.size() != 2 || tensor.shape[0] == 0 || tensor.shape[1] == 0
        || tensor.shape[1] % 32 != 0 || (file.interleave_rows && tensor.shape[0] % 2 != 0))
        return Error{ErrorCode::InvalidModel, "invalid file-backed GGUF MXFP4 matrix shape"};
    const uint64_t rows = tensor.shape[0] / (file.interleave_rows ? 2 : 1);
    const uint64_t blocks = rows * (tensor.shape[1] / 32);
    if (blocks > std::numeric_limits<uint64_t>::max() / 17)
        return Error{ErrorCode::InvalidModel, "GGUF MXFP4 range byte count overflows"};
    const uint64_t size = blocks * 17;
    if (file.blocks_path.empty() || file.blocks_size != size
        || file.blocks_offset > std::numeric_limits<uint64_t>::max() - size
        || !file.scales_path.empty() || file.scales_size != 0 || file.scales_offset != 0
        || !file.secondary_scales_path.empty() || file.secondary_scales_size != 0 || file.secondary_scales_offset != 0)
        return Error{ErrorCode::InvalidModel, "invalid file-backed GGUF MXFP4 range"};
    if (file.interleave_rows)
    {
        if (file.secondary_blocks_path.empty() || file.secondary_blocks_size != size
            || file.secondary_blocks_offset > std::numeric_limits<uint64_t>::max() - size
            || size > std::numeric_limits<uint64_t>::max() / 2)
            return Error{ErrorCode::InvalidModel, "invalid GGUF MXFP4 Gate/Up range"};
    }
    else if (!file.secondary_blocks_path.empty() || file.secondary_blocks_size != 0 || file.secondary_blocks_offset != 0)
        return Error{ErrorCode::InvalidModel, "non-interleaved GGUF MXFP4 matrix has secondary ranges"};
    const uint64_t total = size * (file.interleave_rows ? 2 : 1);
    if (total > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        return Error{ErrorCode::InvalidModel, "file-backed GGUF MXFP4 matrix is too large"};
    return total;
}

Result<uint64_t> ExpertCache::stored_size(const TensorData& tensor)
{
    if (is_file_bf16(tensor))
        return tensor.mapped_size;
    if (is_deferred_f32_bf16(tensor))
        return tensor.element_count() * sizeof(uint16_t);
    if (is_qnk_dtype(tensor.dtype))
    {
        if (!tensor.mxfp4_file_storage)
            return Error{ErrorCode::InvalidArgument, "expert cache requires a file-backed Qn_K tensor"};
        const MxFp4FileStorage& source = *tensor.mxfp4_file_storage;
        if (source.layout != MxFp4FileLayout::Separate || source.interleave_rows
            || tensor.shape.size() != 2
            || !qnk_shape_supported(tensor.dtype, tensor.shape[0], tensor.shape[1])
            || !tensor.float32_data.empty() || !tensor.bfloat16_data.empty()
            || !tensor.int64_data.empty() || !tensor.int8_data.empty()
            || !tensor.quantized_data.empty() || !tensor.mxfp4_blocks.empty()
            || !tensor.quantization_scales.empty() || tensor.quantization_group_size != 0
            || !tensor.quantization_zero_points.empty() || !tensor.quantization_group_indices.empty()
            || !tensor.mxfp4_scales.empty() || tensor.mapped_data || tensor.mapped_size != 0
            || !source.scales_path.empty() || source.scales_offset != 0 || source.scales_size != 0
            || !source.secondary_scales_path.empty() || source.secondary_scales_offset != 0 || source.secondary_scales_size != 0)
        {
            return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K tensor metadata"};
        }
        const uint64_t expected_size = qnk_storage_bytes(tensor.dtype, tensor.shape[0], tensor.shape[1]);
        if (expected_size == 0 || expected_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
            || source.blocks_path.empty() || source.blocks_size == 0
            || source.blocks_offset > std::numeric_limits<uint64_t>::max() - source.blocks_size)
        {
            return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K primary range"};
        }
        auto columns = check_input_columns(tensor);
        if (!columns)
            return columns.error();
        uint64_t size = source.blocks_size;
        if (source.secondary_blocks_path.empty())
        {
            if (source.secondary_blocks_offset != 0 || source.secondary_blocks_size != 0
                || source.blocks_size != expected_size)
            {
                return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K range size"};
            }
        }
        else
        {
            if (tensor.shape[0] % 2 != 0
                || source.secondary_blocks_size == 0
                || source.secondary_blocks_offset > std::numeric_limits<uint64_t>::max() - source.secondary_blocks_size
                || source.blocks_size != qnk_storage_bytes(tensor.dtype, tensor.shape[0] / 2, tensor.shape[1])
                || source.secondary_blocks_size != source.blocks_size
                || source.blocks_size > std::numeric_limits<uint64_t>::max() - source.secondary_blocks_size)
            {
                return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K secondary range"};
            }
            size += source.secondary_blocks_size;
            if (size != expected_size)
                return Error{ErrorCode::InvalidModel, "file-backed Qn_K ranges do not match the tensor shape"};
        }
        return size;
    }
    if (tensor.dtype != DType::MxFp4 || !tensor.mxfp4_file_storage)
        return Error{ErrorCode::InvalidArgument, "expert cache requires file-backed MXFP4, Qn_K, or BF16 tensors"};
    const MxFp4FileStorage& source = *tensor.mxfp4_file_storage;
    if (source.layout == MxFp4FileLayout::GgufBlockInterleaved)
        return gguf_mxfp4_stored_size(tensor);
    if (source.layout != MxFp4FileLayout::Separate)
        return Error{ErrorCode::InvalidModel, "unknown file-backed MXFP4 layout"};
    if (source.scales_size > std::numeric_limits<uint64_t>::max() - source.blocks_size)
        return Error{ErrorCode::InvalidModel, "file-backed MXFP4 tensor byte count overflows"};
    uint64_t size = source.blocks_size + source.scales_size;
    if (!source.interleave_rows)
    {
        if (source.secondary_blocks_size != 0
            || source.secondary_scales_size != 0
            || !source.secondary_blocks_path.empty()
            || !source.secondary_scales_path.empty())
        {
            return Error{ErrorCode::InvalidModel, "non-interleaved file-backed MXFP4 tensor has secondary ranges"};
        }
        return size;
    }
    if (source.secondary_blocks_size == 0
        || source.secondary_scales_size == 0
        || source.secondary_blocks_path.empty()
        || source.secondary_scales_path.empty())
    {
        return Error{ErrorCode::InvalidModel, "interleaved file-backed MXFP4 tensor is missing secondary ranges"};
    }
    if (source.secondary_blocks_size > std::numeric_limits<uint64_t>::max() - size)
        return Error{ErrorCode::InvalidModel, "file-backed MXFP4 tensor byte count overflows"};
    size += source.secondary_blocks_size;
    if (source.secondary_scales_size > std::numeric_limits<uint64_t>::max() - size)
        return Error{ErrorCode::InvalidModel, "file-backed MXFP4 tensor byte count overflows"};
    return size + source.secondary_scales_size;
}

Result<uint64_t> ExpertCache::packed_weight_size(const TensorData& tensor)
{
    if (tensor.dtype == DType::BFloat16 && tensor.shape.size() == 2)
        return uint64_t{0};
    if (is_qnk_dtype(tensor.dtype))
    {
        if (tensor.shape.size() != 2 || !qnk_shape_supported(tensor.dtype, tensor.shape[0], tensor.shape[1]))
            return Error{ErrorCode::InvalidModel, "packed Expert reservation requires a valid Qn_K matrix"};
        const uint64_t size = qnk_packed_storage_bytes(tensor.dtype, tensor.shape[0], tensor.shape[1]);
        if (size == 0)
            return Error{ErrorCode::InvalidModel, "packed Qn_K byte count overflows"};
        return size;
    }
    if (tensor.dtype != DType::MxFp4 || tensor.shape.size() != 2)
        return Error{ErrorCode::InvalidArgument, "packed Expert reservation requires an MXFP4 matrix"};
    const uint64_t rows = tensor.shape[0];
    const uint64_t columns = tensor.shape[1];
    if (rows < 4)
        return uint64_t{0};
    if (rows > std::numeric_limits<size_t>::max()
        || columns == 0
        || columns > std::numeric_limits<uint32_t>::max()
        || columns % 32 != 0)
    {
        return Error{ErrorCode::InvalidModel, "packed Expert reservation requires MXFP4 columns divisible by 32"};
    }
    const uint64_t size = mxfp4_q8_packed_storage_bytes(static_cast<size_t>(rows),
                                                        static_cast<uint32_t>(columns / 32));
    if (size == 0)
        return Error{ErrorCode::InvalidModel, "packed Expert byte count overflows"};
    return size;
}

std::string ExpertCache::make_pair_key(const TensorData& gate_up, const TensorData& down)
{
    if (is_file_bf16(gate_up)
        && is_file_bf16(down))
    {
        return "bf16:"
               + std::to_string(reinterpret_cast<uintptr_t>(gate_up.mapped_data.get()))
               + ":" + std::to_string(gate_up.mapped_size)
               + "|"
               + std::to_string(reinterpret_cast<uintptr_t>(down.mapped_data.get()))
               + ":" + std::to_string(down.mapped_size);
    }
    if (is_deferred_f32_bf16(gate_up) || is_deferred_f32_bf16(down))
    {
        std::string key = "bf16f32:";
        const auto append = [&key](const TensorData& tensor) {
            if (is_deferred_f32_bf16(tensor))
            {
                const MxFp4FileStorage& file = *tensor.mxfp4_file_storage;
                key += std::to_string(file.blocks_path.size()) + ":" + file.blocks_path + ":"
                       + std::to_string(file.blocks_offset) + ":" + std::to_string(file.blocks_size) + "|";
            }
            else if (is_file_bf16(tensor))
            {
                key += std::to_string(reinterpret_cast<uintptr_t>(tensor.mapped_data.get()))
                       + ":" + std::to_string(tensor.mapped_size) + "|";
            }
            else
            {
                key += "no-file|";
            }
        };
        append(gate_up);
        append(down);
        return key;
    }
    if (is_qnk_dtype(gate_up.dtype) || is_qnk_dtype(down.dtype))
    {
        std::string key = "qnk:";
        const auto append = [&key](const TensorData& tensor) {
            key += std::to_string(static_cast<uint32_t>(tensor.dtype)) + ":";
            for (uint32_t dimension : tensor.shape)
                key += std::to_string(dimension) + ",";
            key += tensor.qnk_interleave_rows ? ":interleaved:" : ":packed:";
            key += std::to_string(tensor.input_column_indices.size()) + ":";
            if (!tensor.input_column_indices.empty())
            {
                key.append(reinterpret_cast<const char*>(tensor.input_column_indices.data()),
                           tensor.input_column_indices.size() * sizeof(uint32_t));
                key.push_back(':');
            }
            if (!tensor.mxfp4_file_storage)
            {
                key += "no-file|";
                return;
            }
            const MxFp4FileStorage& file = *tensor.mxfp4_file_storage;
            key += std::to_string(static_cast<uint32_t>(file.layout)) + ":";
            const auto range = [&key](const std::string& path, uint64_t offset, uint64_t size) {
                key += std::to_string(path.size()) + ":" + path + ":"
                       + std::to_string(offset) + ":" + std::to_string(size) + "|";
            };
            range(file.blocks_path, file.blocks_offset, file.blocks_size);
            range(file.secondary_blocks_path, file.secondary_blocks_offset, file.secondary_blocks_size);
        };
        append(gate_up);
        append(down);
        return key;
    }
    const MxFp4FileStorage& gate = *gate_up.mxfp4_file_storage;
    const MxFp4FileStorage& projection = *down.mxfp4_file_storage;
    std::string key = gate.blocks_path + ":" + std::to_string(gate.blocks_offset)
                      + ":" + std::to_string(gate.blocks_size)
                      + ":" + gate.scales_path + ":" + std::to_string(gate.scales_offset)
                      + ":" + std::to_string(gate.scales_size)
                      + ":" + gate.secondary_blocks_path + ":" + std::to_string(gate.secondary_blocks_offset)
                      + ":" + std::to_string(gate.secondary_blocks_size)
                      + ":" + gate.secondary_scales_path + ":" + std::to_string(gate.secondary_scales_offset)
                      + ":" + std::to_string(gate.secondary_scales_size)
                      + "|" + projection.blocks_path + ":" + std::to_string(projection.blocks_offset)
                      + ":" + std::to_string(projection.blocks_size)
                      + ":" + projection.scales_path + ":" + std::to_string(projection.scales_offset)
                      + ":" + std::to_string(projection.scales_size);
    if (gate.layout != MxFp4FileLayout::Separate || projection.layout != MxFp4FileLayout::Separate)
        key += "|layout:" + std::to_string(static_cast<uint32_t>(gate.layout))
               + ":" + std::to_string(static_cast<uint32_t>(projection.layout));
    return key;
}

static Result<void> copy_interleaved_mxfp4_rows(const TensorData& source,
                                                const MxFp4ByteBuffer& first_blocks,
                                                const MxFp4ByteBuffer& first_scales,
                                                const MxFp4ByteBuffer& second_blocks,
                                                const MxFp4ByteBuffer& second_scales,
                                                MxFp4ByteBuffer& destination_blocks,
                                                MxFp4ByteBuffer& destination_scales)
{
    if (first_blocks.size() != second_blocks.size()
        || first_scales.size() != second_scales.size()
        || source.shape.size() != 2
        || source.shape[0] == 0
        || source.shape[0] % 2 != 0
        || source.shape[1] == 0
        || source.shape[1] % 32 != 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid interleaved file-backed MXFP4 tensor"};
    }
    const size_t source_rows = source.shape[0] / 2;
    const uint64_t expected_block_size = static_cast<uint64_t>(source_rows) * source.shape[1] / 2;
    const uint64_t expected_scale_size = static_cast<uint64_t>(source_rows) * source.shape[1] / 32;
    if (first_blocks.size() % source_rows != 0
        || first_scales.size() % source_rows != 0
        || first_blocks.size() != expected_block_size
        || first_scales.size() != expected_scale_size
        || first_blocks.size() > std::numeric_limits<size_t>::max() - second_blocks.size()
        || first_scales.size() > std::numeric_limits<size_t>::max() - second_scales.size())
    {
        return Error{ErrorCode::InvalidModel, "invalid interleaved file-backed MXFP4 tensor"};
    }
    const size_t block_row_size = first_blocks.size() / source_rows;
    const size_t scale_row_size = first_scales.size() / source_rows;
    destination_blocks.resize(first_blocks.size() + second_blocks.size());
    destination_scales.resize(first_scales.size() + second_scales.size());
    for (size_t row = 0; row < source_rows; ++row)
    {
        std::memcpy(destination_blocks.data() + row * block_row_size * 2, first_blocks.data() + row * block_row_size, block_row_size);
        std::memcpy(destination_blocks.data() + (row * 2 + 1) * block_row_size, second_blocks.data() + row * block_row_size, block_row_size);
        std::memcpy(destination_scales.data() + row * scale_row_size * 2, first_scales.data() + row * scale_row_size, scale_row_size);
        std::memcpy(destination_scales.data() + (row * 2 + 1) * scale_row_size, second_scales.data() + row * scale_row_size, scale_row_size);
    }
    return {};
}

static bool copy_gguf_mxfp4_rows(const TensorData& source,
                                 const MxFp4ByteBuffer& first,
                                 const MxFp4ByteBuffer& second,
                                 TensorData& loaded)
{
    const MxFp4FileStorage& file = *source.mxfp4_file_storage;
    const size_t scale_count = static_cast<size_t>(source.element_count() / 32);
    const auto convert = [&](const MxFp4ByteBuffer& raw, size_t raw_offset, size_t scale_offset, size_t count) {
        return unpack_gguf_mxfp4({raw.data() + raw_offset, count * 17},
                                 {loaded.mxfp4_blocks.data() + scale_offset * 16, count * 16},
                                 {loaded.mxfp4_scales.data() + scale_offset, count});
    };
    if (!file.interleave_rows)
        return convert(first, 0, 0, scale_count);
    const size_t row_scales = source.shape[1] / 32;
    return unpack_gguf_mxfp4_rows({first.data(), first.size()}, row_scales,
                                  row_scales * 32, row_scales * 2,
                                  {loaded.mxfp4_blocks.data(), loaded.mxfp4_blocks.size()},
                                  {loaded.mxfp4_scales.data(), loaded.mxfp4_scales.size()})
           && unpack_gguf_mxfp4_rows({second.data(), second.size()}, row_scales,
                                     row_scales * 32, row_scales * 2,
                                     {loaded.mxfp4_blocks.data() + row_scales * 16, loaded.mxfp4_blocks.size() - row_scales * 16},
                                     {loaded.mxfp4_scales.data() + row_scales, loaded.mxfp4_scales.size() - row_scales});
}

Result<ExpertVictimPair> ExpertCache::load_gguf_pair(const TensorData& gate_up, const TensorData& down,
                                                     uint64_t& mapped_range_count, uint64_t& mapped_size)
{
    auto gate_size = gguf_mxfp4_stored_size(gate_up);
    auto down_size = gguf_mxfp4_stored_size(down);
    if (!gate_size)
        return gate_size.error();
    if (!down_size)
        return down_size.error();
    if (gate_size.value() > std::numeric_limits<size_t>::max() - down_size.value())
        return Error{ErrorCode::InvalidModel, "GGUF Expert resident pair size overflows"};

    MxFp4ByteBuffer resident;
    resident.resize(static_cast<size_t>(gate_size.value() + down_size.value()));
    const auto make_tensor = [&](const TensorData& source, size_t offset) {
        auto tensor = std::make_shared<TensorData>();
        tensor->dtype = DType::MxFp4;
        tensor->shape = source.shape;
        const size_t scale_count = static_cast<size_t>(source.element_count() / 32);
        tensor->mxfp4_blocks = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(resident.storage, resident.data() + offset), scale_count * 16);
        tensor->mxfp4_scales = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(resident.storage, resident.data() + offset + scale_count * 16), scale_count);
        return tensor;
    };
    ExpertVictimPair pair{make_tensor(gate_up, 0), make_tensor(down, static_cast<size_t>(gate_size.value()))};

    // A cache worker owns this raw scratch for its lifetime. Never retain a
    // normalized Expert outside ARC, or lend the scratch to a published lease.
    // Large ranges fall back to transient buffers; retained raw capacity is
    // bounded independently of checkpoint dimensions and worker count.
    static thread_local MxFp4ByteBuffer scratch;
    const uint64_t scratch_limit = std::min<uint64_t>(16 * 1024 * 1024,
                                                      cache_size / std::max<size_t>(1, workers.size()));
    const auto convert_rows = [](const TensorData& source, TensorData& destination, size_t range,
                                 Span<const uint8_t> raw) -> Result<void> {
        const size_t row_scales = source.shape[1] / 32;
        const size_t row_step = source.mxfp4_file_storage->interleave_rows ? 2 : 1;
        const size_t block_offset = range * row_scales * 16;
        const size_t scale_offset = range * row_scales;
        if (!unpack_gguf_mxfp4_rows(raw, row_scales,
                                    row_step * row_scales * 16, row_step * row_scales,
                                    {destination.mxfp4_blocks.data() + block_offset, destination.mxfp4_blocks.size() - block_offset},
                                    {destination.mxfp4_scales.data() + scale_offset, destination.mxfp4_scales.size() - scale_offset}))
            return Error{ErrorCode::InvalidModel, "cannot unpack GGUF Expert rows"};
        return {};
    };
#if defined(_WIN32)
    if (io_mode == ExpertIoMode::Direct
        || (io_mode == ExpertIoMode::Auto && reader->selected_read_policy() == FileRangeReader::ReadPolicyDirect))
    {
        std::array<FileRangeReader::DirectRange, 4> ranges{};
        std::array<ExpertRowTarget, 4> targets{};
        size_t count = 0;
        const auto append = [&](const TensorData& source, TensorData& destination) {
            const auto& file = *source.mxfp4_file_storage;
            ranges[count] = {&file.blocks_path, file.blocks_offset, file.blocks_size};
            targets[count++] = {&source, &destination, 0};
            if (file.interleave_rows)
            {
                ranges[count] = {&file.secondary_blocks_path, file.secondary_blocks_offset, file.secondary_blocks_size};
                targets[count++] = {&source, &destination, 1};
            }
        };
        append(gate_up, *pair.gate_up);
        append(down, *pair.down);
        const ExpertConversionContext conversion{targets.data(), convert_rows};
        auto read = reader->load_direct_ranges({ranges.data(), count}, io_mode, scratch, scratch_limit,
                                               &conversion,
                                               [](const void* context, size_t index, Span<const uint8_t> raw) {
                                                   const auto& conversion = *static_cast<const ExpertConversionContext*>(context);
                                                   const ExpertRowTarget& target = conversion.targets[index];
                                                   return conversion.convert(*target.source, *target.destination, target.range, raw);
                                               });
        if (!read)
            return read.error();
        return pair;
    }
#endif
    const auto load_tensor_rows = [&](const TensorData& source, TensorData& destination) -> Result<void> {
        const auto& file = *source.mxfp4_file_storage;
        const size_t range_count = file.interleave_rows ? 2 : 1;
        for (size_t range = 0; range < range_count; ++range)
        {
            const std::string& path = range == 0 ? file.blocks_path : file.secondary_blocks_path;
            const uint64_t offset = range == 0 ? file.blocks_offset : file.secondary_blocks_offset;
            const uint64_t size = range == 0 ? file.blocks_size : file.secondary_blocks_size;
            auto raw = reader->load(path, offset, size, io_mode, &scratch, scratch_limit);
            if (!raw)
                return raw.error();
            if (raw.value().mapped)
            {
                ++mapped_range_count;
                mapped_size += size;
            }
            auto converted = convert_rows(source, destination, range, {raw.value().data.data(), raw.value().data.size()});
            if (!converted)
                return converted.error();
        }
        return {};
    };
    auto gate = load_tensor_rows(gate_up, *pair.gate_up);
    if (!gate)
        return gate.error();
    auto projection = load_tensor_rows(down, *pair.down);
    if (!projection)
        return projection.error();
    return pair;
}

Result<std::shared_ptr<TensorData>> ExpertCache::load_gguf_tensor(const TensorData& source,
                                                                  uint64_t& mapped_range_count, uint64_t& mapped_size)
{
    auto size = gguf_mxfp4_stored_size(source);
    if (!size)
        return size.error();
    const MxFp4FileStorage& file = *source.mxfp4_file_storage;
    auto first = reader->load(file.blocks_path, file.blocks_offset, file.blocks_size, io_mode);
    if (!first)
        return first.error();
    if (first.value().mapped)
    {
        ++mapped_range_count;
        mapped_size += file.blocks_size;
    }
    auto loaded = std::make_shared<TensorData>();
    loaded->dtype = DType::MxFp4;
    loaded->shape = source.shape;
    const size_t scale_count = static_cast<size_t>(source.element_count() / 32);
    MxFp4ByteBuffer resident;
    resident.resize(static_cast<size_t>(size.value()));
    const std::shared_ptr<uint8_t> owner = resident.storage;
    loaded->mxfp4_blocks = MxFp4ByteBuffer(owner, scale_count * 16);
    loaded->mxfp4_scales = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(owner, owner.get() + scale_count * 16), scale_count);
    if (!file.interleave_rows)
    {
        if (!copy_gguf_mxfp4_rows(source, first.value().data, {}, *loaded))
            return Error{ErrorCode::InvalidModel, "cannot unpack file-backed GGUF MXFP4 matrix"};
        return loaded;
    }
    auto second = reader->load(file.secondary_blocks_path, file.secondary_blocks_offset, file.secondary_blocks_size, io_mode);
    if (!second)
        return second.error();
    if (second.value().mapped)
    {
        ++mapped_range_count;
        mapped_size += file.secondary_blocks_size;
    }
    if (!copy_gguf_mxfp4_rows(source, first.value().data, second.value().data, *loaded))
        return Error{ErrorCode::InvalidModel, "cannot unpack file-backed GGUF MXFP4 Gate/Up matrix"};
    return loaded;
}

Result<std::shared_ptr<TensorData>> ExpertCache::load_tensor(const TensorData& source, uint64_t& mapped_range_count, uint64_t& mapped_size)
{
    if (is_deferred_f32_bf16(source))
    {
        const MxFp4FileStorage& file = *source.mxfp4_file_storage;
        auto range = reader->load(file.blocks_path, file.blocks_offset, file.blocks_size, io_mode);
        if (!range)
            return range.error();
        if (range.value().mapped)
        {
            ++mapped_range_count;
            mapped_size += file.blocks_size;
        }
        if (range.value().data.size() != file.blocks_size)
            return Error{ErrorCode::InvalidModel, "unexpected deferred F32 byte count"};
        const uint8_t* raw_ptr = range.value().data.data();
        const size_t count = static_cast<size_t>(source.element_count());
        auto loaded = std::make_shared<TensorData>();
        loaded->dtype = DType::BFloat16;
        loaded->shape = source.shape;
        loaded->bfloat16_data.resize(count);
        // Runs inside ExpertCache worker threads; avoid nested OpenMP contention.
        const Bf16Status st = f32_bytes_to_bf16_checked(loaded->bfloat16_data.data(),
                                                        raw_ptr, count, false);
        if (st == Bf16Status::NonFinite)
            return Error{ErrorCode::InvalidModel, "non-finite floating-point expert tensor"};
        if (st == Bf16Status::Overflow)
            return Error{ErrorCode::InvalidModel, "floating-point expert tensor overflows BF16"};
        return loaded;
    }
    if (is_file_bf16(source))
    {
        auto loaded = std::make_shared<TensorData>();
        loaded->dtype = DType::BFloat16;
        loaded->shape = source.shape;
        if (io_mode == ExpertIoMode::Mmap)
        {
            loaded->mapped_data = source.mapped_data;
            loaded->mapped_size = source.mapped_size;
            // The source is a slice of a mapped Expert bank.  Give the OS the
            // exact slice range while this cache worker is waiting for it so
            // CPU execution can overlap page staging with other admissions.
            prefetch_mapped_memory(loaded->mapped_data.get(),
                                   loaded->mapped_size);
            ++mapped_range_count;
            mapped_size += source.mapped_size;
        }
        else
        {
            const Span<const uint16_t> values = source.bfloat16_values();
            loaded->bfloat16_data.assign(values.begin(), values.end());
        }
        return loaded;
    }
    if (is_qnk_dtype(source.dtype))
    {
        if (!source.mxfp4_file_storage)
            return Error{ErrorCode::InvalidArgument, "Expert tensor is not file-backed"};
        const MxFp4FileStorage& file = *source.mxfp4_file_storage;
        const uint64_t size = qnk_storage_bytes(source.dtype, source.shape[0], source.shape[1]);
        if (size == 0 || size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
            return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K matrix shape"};
        auto loaded = std::make_shared<TensorData>();
        loaded->dtype = source.dtype;
        loaded->shape = source.shape;
        loaded->qnk_interleave_rows = source.qnk_interleave_rows;
        loaded->input_column_indices = source.input_column_indices;
        if (file.secondary_blocks_path.empty())
        {
            auto range = reader->load(file.blocks_path, file.blocks_offset, file.blocks_size, io_mode);
            if (!range)
                return range.error();
            if (range.value().mapped)
            {
                ++mapped_range_count;
                mapped_size += file.blocks_size;
            }
            loaded->mapped_data = range.value().data.storage;
            loaded->mapped_size = range.value().data.size();
            return loaded;
        }

        MxFp4ByteBuffer resident;
        resident.resize(static_cast<size_t>(size));
        const std::shared_ptr<uint8_t> owner = resident.storage;
        MxFp4ByteBuffer primary(std::shared_ptr<uint8_t>(owner, owner.get()), static_cast<size_t>(file.blocks_size));
        MxFp4ByteBuffer secondary(std::shared_ptr<uint8_t>(owner, owner.get() + static_cast<size_t>(file.blocks_size)),
                                  static_cast<size_t>(file.secondary_blocks_size));
        auto status = reader->read(file.blocks_path, file.blocks_offset, primary);
        if (!status)
            return status.error();
        status = reader->read(file.secondary_blocks_path, file.secondary_blocks_offset, secondary);
        if (!status)
            return status.error();
        loaded->mapped_data = std::move(resident.storage);
        loaded->mapped_size = size;
        return loaded;
    }
    if (!source.mxfp4_file_storage)
        return Error{ErrorCode::InvalidArgument, "Expert tensor is not file-backed"};
    const MxFp4FileStorage& file = *source.mxfp4_file_storage;
    if (file.layout == MxFp4FileLayout::GgufBlockInterleaved)
        return load_gguf_tensor(source, mapped_range_count, mapped_size);
    if (file.blocks_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
        || file.scales_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
        || file.secondary_blocks_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
        || file.secondary_scales_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
    {
        return Error{ErrorCode::InvalidModel, "file-backed MXFP4 tensor is too large"};
    }

    auto loaded = std::make_shared<TensorData>();
    loaded->dtype = DType::MxFp4;
    loaded->shape = source.shape;
    // A pair loader may overlap Gate/Up with Down, while each tensor overlaps
    // its independent blocks and scales.  That keeps the physical read fanout
    // fixed at four per cache worker instead of tying storage latency to four
    // serial ranges.
    Result<FileRangeReader::LoadedRange> blocks = Error{ErrorCode::IoError, "parallel block read failed"};
    Result<FileRangeReader::LoadedRange> scales = Error{ErrorCode::IoError, "scales read failed"};
    std::thread blocks_thread(&FileRangeReader::run_load_task,
                              reader.get(),
                              &file.blocks_path,
                              file.blocks_offset,
                              file.blocks_size,
                              io_mode,
                              &blocks);
    try
    {
        scales = reader->load(file.scales_path, file.scales_offset, file.scales_size, io_mode);
    }
    catch (...)
    {
        if (blocks_thread.joinable())
            blocks_thread.join();
        throw;
    }
    if (blocks_thread.joinable())
        blocks_thread.join();
    if (!blocks)
        return blocks.error();
    if (!scales)
        return scales.error();
    if (blocks.value().mapped)
    {
        ++mapped_range_count;
        mapped_size += file.blocks_size;
    }
    if (scales.value().mapped)
    {
        ++mapped_range_count;
        mapped_size += file.scales_size;
    }
    if (!file.interleave_rows)
    {
        loaded->mxfp4_blocks = std::move(blocks).value().data;
        loaded->mxfp4_scales = std::move(scales).value().data;
        return loaded;
    }

    auto secondary_blocks = reader->load(file.secondary_blocks_path, file.secondary_blocks_offset, file.secondary_blocks_size, io_mode);
    if (!secondary_blocks)
        return secondary_blocks.error();
    auto secondary_scales = reader->load(file.secondary_scales_path, file.secondary_scales_offset, file.secondary_scales_size, io_mode);
    if (!secondary_scales)
        return secondary_scales.error();
    if (secondary_blocks.value().mapped)
    {
        ++mapped_range_count;
        mapped_size += file.secondary_blocks_size;
    }
    if (secondary_scales.value().mapped)
    {
        ++mapped_range_count;
        mapped_size += file.secondary_scales_size;
    }
    const MxFp4ByteBuffer& first_blocks = blocks.value().data;
    const MxFp4ByteBuffer& first_scales = scales.value().data;
    const MxFp4ByteBuffer& second_blocks = secondary_blocks.value().data;
    const MxFp4ByteBuffer& second_scales = secondary_scales.value().data;
    auto copied = copy_interleaved_mxfp4_rows(source, first_blocks, first_scales, second_blocks, second_scales, loaded->mxfp4_blocks, loaded->mxfp4_scales);
    if (!copied)
        return copied.error();
    return loaded;
}

void ExpertCache::load_tensor_task(const TensorData* source,
                                   uint64_t* mapped_range_count,
                                   uint64_t* mapped_size,
                                   Result<std::shared_ptr<TensorData>>* out)
{
    try
    {
        *out = load_tensor(*source, *mapped_range_count, *mapped_size);
    }
    catch (...)
    {
        *out = Error{ErrorCode::IoError, "parallel tensor read failed"};
    }
}

Result<ExpertVictimPair> ExpertCache::load_independent_pair(const TensorData& gate_up, const TensorData& down, uint64_t& mapped_range_count, uint64_t& mapped_size)
{
    uint64_t down_mapped_range_count = 0;
    uint64_t down_mapped_size = 0;
    Result<std::shared_ptr<TensorData>> loaded_gate = Error{ErrorCode::IoError, "parallel gate tensor read failed"};
    Result<std::shared_ptr<TensorData>> loaded_down = Error{ErrorCode::IoError, "down tensor read failed"};
    std::thread gate_thread(&ExpertCache::load_tensor_task,
                            this,
                            &gate_up,
                            &mapped_range_count,
                            &mapped_size,
                            &loaded_gate);
    try
    {
        loaded_down = load_tensor(down, down_mapped_range_count, down_mapped_size);
    }
    catch (...)
    {
        if (gate_thread.joinable())
            gate_thread.join();
        throw;
    }
    if (gate_thread.joinable())
        gate_thread.join();
    if (!loaded_gate)
        return loaded_gate.error();
    if (!loaded_down)
        return loaded_down.error();
    mapped_range_count += down_mapped_range_count;
    mapped_size += down_mapped_size;
    return ExpertVictimPair{std::move(loaded_gate).value(), std::move(loaded_down).value()};
}

Result<ExpertVictimPair> ExpertCache::load_interleaved_pair(const TensorData& gate_up, const TensorData& down, uint64_t& mapped_range_count, uint64_t& mapped_size)
{
    const MxFp4FileStorage& gate = *gate_up.mxfp4_file_storage;
    const MxFp4FileStorage& projection = *down.mxfp4_file_storage;
    const bool one_file = !projection.interleave_rows
                          && gate.blocks_path == gate.scales_path
                          && gate.blocks_path == gate.secondary_blocks_path
                          && gate.blocks_path == gate.secondary_scales_path
                          && gate.blocks_path == projection.blocks_path
                          && gate.blocks_path == projection.scales_path;
    if (!one_file)
        return load_independent_pair(gate_up, down, mapped_range_count, mapped_size);

    std::array<InterleavedRange, 6> ranges{{
        {gate.blocks_offset, gate.blocks_size, 0, 0},
        {gate.scales_offset, gate.scales_size, 1, 0},
        {gate.secondary_blocks_offset, gate.secondary_blocks_size, 2, 0},
        {gate.secondary_scales_offset, gate.secondary_scales_size, 3, 0},
        {projection.blocks_offset, projection.blocks_size, 4, 0},
        {projection.scales_offset, projection.scales_size, 5, 0},
    }};
    std::sort(ranges.begin(), ranges.end(), [](const InterleavedRange& first, const InterleavedRange& second) {
        return first.offset < second.offset;
    });

    std::array<InterleavedCluster, 6> clusters;
    size_t cluster_count = 0;
    for (InterleavedRange& range : ranges)
    {
        if (range.size == 0
            || range.size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
            || range.offset > std::numeric_limits<uint64_t>::max() - range.size)
        {
            return Error{ErrorCode::InvalidModel, "invalid interleaved file-backed MXFP4 tensor range"};
        }
        if (cluster_count == 0
            || clusters[cluster_count - 1].offset + clusters[cluster_count - 1].size != range.offset)
        {
            if (cluster_count != 0
                && range.offset < clusters[cluster_count - 1].offset + clusters[cluster_count - 1].size)
            {
                return Error{ErrorCode::InvalidModel, "overlapping interleaved file-backed MXFP4 tensor ranges"};
            }
            clusters[cluster_count].offset = range.offset;
            clusters[cluster_count].size = range.size;
            ++cluster_count;
        }
        else
        {
            clusters[cluster_count - 1].size += range.size;
        }
        range.cluster = static_cast<uint32_t>(cluster_count - 1);
    }
    if (cluster_count == ranges.size())
    {
        auto loaded_gate = load_tensor(gate_up, mapped_range_count, mapped_size);
        if (!loaded_gate)
            return loaded_gate.error();
        auto loaded_down = load_tensor(down, mapped_range_count, mapped_size);
        if (!loaded_down)
            return loaded_down.error();
        return ExpertVictimPair{std::move(loaded_gate).value(), std::move(loaded_down).value()};
    }

    for (size_t cluster_index = 0; cluster_index < cluster_count; ++cluster_index)
    {
        InterleavedCluster& cluster = clusters[cluster_index];
        auto loaded = reader->load(gate.blocks_path, cluster.offset, cluster.size, io_mode);
        if (!loaded)
            return loaded.error();
        cluster.loaded = std::move(loaded).value();
        if (cluster.loaded.mapped)
        {
            ++mapped_range_count;
            mapped_size += cluster.size;
        }
    }

    std::array<MxFp4ByteBuffer, 6> sources;
    for (const InterleavedRange& range : ranges)
    {
        const InterleavedCluster& cluster = clusters[range.cluster];
        const std::shared_ptr<uint8_t> owner = cluster.loaded.data.storage;
        std::shared_ptr<uint8_t> view(owner, owner.get() + static_cast<size_t>(range.offset - cluster.offset));
        sources[range.destination] = MxFp4ByteBuffer(std::move(view), static_cast<size_t>(range.size));
    }

    auto gate_size = stored_size(gate_up);
    if (!gate_size)
        return gate_size.error();
    auto down_size = stored_size(down);
    if (!down_size)
        return down_size.error();
    if (gate_size.value() > std::numeric_limits<uint64_t>::max() - down_size.value())
        return Error{ErrorCode::InvalidModel, "interleaved file-backed MXFP4 Expert pair byte count overflows"};
    const uint64_t total_size = gate_size.value() + down_size.value();
    if (total_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        return Error{ErrorCode::InvalidModel, "interleaved file-backed MXFP4 Expert pair is too large"};
    MxFp4ByteBuffer resident;
    resident.resize(static_cast<size_t>(total_size));
    const std::shared_ptr<uint8_t> resident_owner = resident.storage;
    size_t resident_offset = 0;
    const auto make_resident_view = [&](size_t size) {
        std::shared_ptr<uint8_t> view(resident_owner, resident_owner.get() + resident_offset);
        resident_offset += size;
        return MxFp4ByteBuffer(std::move(view), size);
    };

    auto loaded_gate = std::make_shared<TensorData>();
    loaded_gate->dtype = DType::MxFp4;
    loaded_gate->shape = gate_up.shape;
    loaded_gate->mxfp4_blocks = make_resident_view(static_cast<size_t>(gate.blocks_size + gate.secondary_blocks_size));
    loaded_gate->mxfp4_scales = make_resident_view(static_cast<size_t>(gate.scales_size + gate.secondary_scales_size));
    auto copied = copy_interleaved_mxfp4_rows(gate_up, sources[0], sources[1], sources[2], sources[3], loaded_gate->mxfp4_blocks, loaded_gate->mxfp4_scales);
    if (!copied)
        return copied.error();

    auto loaded_down = std::make_shared<TensorData>();
    loaded_down->dtype = DType::MxFp4;
    loaded_down->shape = down.shape;
    loaded_down->mxfp4_blocks = make_resident_view(static_cast<size_t>(projection.blocks_size));
    loaded_down->mxfp4_scales = make_resident_view(static_cast<size_t>(projection.scales_size));
    std::memcpy(loaded_down->mxfp4_blocks.data(), sources[4].data(), sources[4].size());
    std::memcpy(loaded_down->mxfp4_scales.data(), sources[5].data(), sources[5].size());
    return ExpertVictimPair{std::move(loaded_gate), std::move(loaded_down)};
}

Result<ExpertVictimPair> ExpertCache::load_pair(const TensorData& gate_up, const TensorData& down, uint64_t& mapped_range_count, uint64_t& mapped_size)
{
    if (is_bf16_file_source(gate_up) && is_bf16_file_source(down))
    {
        auto loaded_gate = load_tensor(gate_up, mapped_range_count, mapped_size);
        if (!loaded_gate)
            return loaded_gate.error();
        auto loaded_down = load_tensor(down, mapped_range_count, mapped_size);
        if (!loaded_down)
            return loaded_down.error();
        return ExpertVictimPair{
            std::move(loaded_gate).value(),
            std::move(loaded_down).value()};
    }
    if (is_qnk_dtype(gate_up.dtype) && is_qnk_dtype(down.dtype))
        return load_independent_pair(gate_up, down, mapped_range_count, mapped_size);
    if (!gate_up.mxfp4_file_storage || !down.mxfp4_file_storage)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "Expert pair does not use a supported file-backed encoding"};
    }
    const MxFp4FileStorage& gate = *gate_up.mxfp4_file_storage;
    const MxFp4FileStorage& projection = *down.mxfp4_file_storage;
    if (gate.layout == MxFp4FileLayout::GgufBlockInterleaved
        && projection.layout == MxFp4FileLayout::GgufBlockInterleaved)
        return load_gguf_pair(gate_up, down, mapped_range_count, mapped_size);
    if (gate.layout == MxFp4FileLayout::GgufBlockInterleaved
        || projection.layout == MxFp4FileLayout::GgufBlockInterleaved)
        return load_independent_pair(gate_up, down, mapped_range_count, mapped_size);
    if (gate.interleave_rows)
        return load_interleaved_pair(gate_up, down, mapped_range_count, mapped_size);
    std::array<ContiguousPairRange, 4> ranges{{
        {gate.blocks_offset, gate.blocks_size, 0},
        {gate.scales_offset, gate.scales_size, 1},
        {projection.blocks_offset, projection.blocks_size, 2},
        {projection.scales_offset, projection.scales_size, 3},
    }};
    bool contiguous = gate.blocks_path == gate.scales_path
                      && gate.blocks_path == projection.blocks_path
                      && gate.blocks_path == projection.scales_path;
    if (contiguous)
    {
        std::sort(ranges.begin(), ranges.end(), [](const ContiguousPairRange& first, const ContiguousPairRange& second) {
            return first.offset < second.offset;
        });
        for (size_t index = 0; index < ranges.size(); ++index)
        {
            const ContiguousPairRange& range = ranges[index];
            if (range.size == 0 || range.offset > std::numeric_limits<uint64_t>::max() - range.size)
            {
                contiguous = false;
                break;
            }
            if (index != 0)
            {
                const ContiguousPairRange& previous = ranges[index - 1];
                if (previous.offset + previous.size != range.offset)
                {
                    contiguous = false;
                    break;
                }
            }
        }
    }

    if (!contiguous)
        return load_independent_pair(gate_up, down, mapped_range_count, mapped_size);

    const uint64_t first_offset = ranges.front().offset;
    const ContiguousPairRange& last = ranges.back();
    const uint64_t span_size = last.offset + last.size - first_offset;
    auto combined = reader->load(gate.blocks_path, first_offset, span_size, io_mode);
    if (!combined)
        return combined.error();
    if (combined.value().mapped)
    {
        ++mapped_range_count;
        mapped_size += span_size;
    }

    auto loaded_gate = std::make_shared<TensorData>();
    loaded_gate->dtype = DType::MxFp4;
    loaded_gate->shape = gate_up.shape;
    auto loaded_down = std::make_shared<TensorData>();
    loaded_down->dtype = DType::MxFp4;
    loaded_down->shape = down.shape;
    const std::shared_ptr<uint8_t> owner = combined.value().data.storage;
    for (const ContiguousPairRange& range : ranges)
    {
        std::shared_ptr<uint8_t> view(owner, owner.get() + static_cast<size_t>(range.offset - first_offset));
        MxFp4ByteBuffer data(std::move(view), static_cast<size_t>(range.size));
        switch (range.destination)
        {
        case 0:
            loaded_gate->mxfp4_blocks = std::move(data);
            break;
        case 1:
            loaded_gate->mxfp4_scales = std::move(data);
            break;
        case 2:
            loaded_down->mxfp4_blocks = std::move(data);
            break;
        case 3:
            loaded_down->mxfp4_scales = std::move(data);
            break;
        }
    }
    return ExpertVictimPair{std::move(loaded_gate), std::move(loaded_down)};
}

Result<std::vector<ExpertVictimPair>> ExpertCache::load_coalesced_pairs(Span<const std::shared_ptr<Entry>> batch,
                                                                        uint64_t& mapped_range_count,
                                                                        uint64_t& mapped_size,
                                                                        uint64_t& saved_range_count,
                                                                        bool& coalesced)
{
    static const uint64_t maximum_cluster_size = UINT64_C(64) * 1024 * 1024;

    coalesced = false;
    saved_range_count = 0;
    mapped_range_count = 0;
    mapped_size = 0;
    if (batch.size() < 2 || io_mode == ExpertIoMode::Mmap)
        return std::vector<ExpertVictimPair>();
    for (const std::shared_ptr<Entry>& entry : batch)
    {
        if (is_bf16_file_source(entry->gate_up_source)
            || is_bf16_file_source(entry->down_source)
            || is_qnk_dtype(entry->gate_up_source.dtype)
            || is_qnk_dtype(entry->down_source.dtype))
        {
            return std::vector<ExpertVictimPair>();
        }
    }

    std::vector<CoalescedRange> ranges;
    ranges.reserve(batch.size() * 6);
#if !defined(_WIN32) && (!defined(__APPLE__) || __MAC_OS_X_VERSION_MIN_REQUIRED >= 110000)
    bool scatter_to_resident = true;
#endif
    for (size_t entry_index = 0; entry_index < batch.size(); ++entry_index)
    {
        const Entry& entry = *batch[entry_index];
        if (!entry.gate_up_source.mxfp4_file_storage
            || !entry.down_source.mxfp4_file_storage)
        {
            return Error{ErrorCode::InvalidArgument, "coalesced Expert read requires file-backed MXFP4 pairs"};
        }
        const MxFp4FileStorage& gate = *entry.gate_up_source.mxfp4_file_storage;
        const MxFp4FileStorage& down = *entry.down_source.mxfp4_file_storage;
        const bool gguf_gate = gate.layout == MxFp4FileLayout::GgufBlockInterleaved;
        const bool gguf_down = down.layout == MxFp4FileLayout::GgufBlockInterleaved;
        if (down.interleave_rows)
            return Error{ErrorCode::InvalidModel, "coalesced Expert read does not support an interleaved Down tensor"};
#if !defined(_WIN32) && (!defined(__APPLE__) || __MAC_OS_X_VERSION_MIN_REQUIRED >= 110000)
        scatter_to_resident = scatter_to_resident && !gate.interleave_rows && !gguf_gate && !gguf_down;
#endif
        ranges.push_back({&gate.blocks_path, gate.blocks_offset, gate.blocks_size, static_cast<uint32_t>(entry_index), 0, 0});
        if (!gguf_gate)
            ranges.push_back({&gate.scales_path, gate.scales_offset, gate.scales_size, static_cast<uint32_t>(entry_index), 1, 0});
        if (gate.interleave_rows)
        {
            ranges.push_back({&gate.secondary_blocks_path, gate.secondary_blocks_offset, gate.secondary_blocks_size, static_cast<uint32_t>(entry_index), 2, 0});
            if (!gguf_gate)
                ranges.push_back({&gate.secondary_scales_path, gate.secondary_scales_offset, gate.secondary_scales_size, static_cast<uint32_t>(entry_index), 3, 0});
        }
        ranges.push_back({&down.blocks_path, down.blocks_offset, down.blocks_size, static_cast<uint32_t>(entry_index), 4, 0});
        if (!gguf_down)
            ranges.push_back({&down.scales_path, down.scales_offset, down.scales_size, static_cast<uint32_t>(entry_index), 5, 0});
    }
    for (const CoalescedRange& range : ranges)
    {
        if (!range.path
            || range.path->empty()
            || range.size == 0
            || range.size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
            || range.offset > std::numeric_limits<uint64_t>::max() - range.size)
        {
            return Error{ErrorCode::InvalidModel, "invalid coalesced Expert file range"};
        }
    }
    uint64_t independent_range_count = 0;
    // GGUF emits one segment per projection; separate blocks/scales emit two.
    size_t range_cursor = 0;
    for (uint32_t entry_index = 0; entry_index < batch.size(); ++entry_index)
    {
        std::array<const CoalescedRange*, 6> entry_ranges{};
        size_t entry_range_count = 0;
        while (range_cursor < ranges.size() && ranges[range_cursor].entry == entry_index)
        {
            entry_ranges[entry_range_count++] = &ranges[range_cursor++];
        }
        std::sort(entry_ranges.begin(), entry_ranges.begin() + entry_range_count, [](const CoalescedRange* first, const CoalescedRange* second) {
            if (*first->path != *second->path)
                return *first->path < *second->path;
            return first->offset < second->offset;
        });
        const CoalescedRange* previous = nullptr;
        uint64_t cluster_size = 0;
        for (size_t range_index = 0; range_index < entry_range_count; ++range_index)
        {
            const CoalescedRange* range = entry_ranges[range_index];
            const bool adjacent = previous
                                  && *previous->path == *range->path
                                  && previous->offset + previous->size == range->offset
                                  && cluster_size <= maximum_cluster_size
                                  && range->size <= maximum_cluster_size - cluster_size;
            if (!adjacent)
            {
                ++independent_range_count;
                cluster_size = range->size;
            }
            else
            {
                cluster_size += range->size;
            }
            previous = range;
        }
    }
    std::sort(ranges.begin(), ranges.end(), [](const CoalescedRange& first, const CoalescedRange& second) {
        if (*first.path != *second.path)
            return *first.path < *second.path;
        return first.offset < second.offset;
    });

    std::vector<CoalescedCluster> clusters;
    clusters.reserve(ranges.size());
    for (CoalescedRange& range : ranges)
    {
        const bool adjacent = !clusters.empty()
                              && *clusters.back().path == *range.path
                              && clusters.back().offset + clusters.back().size == range.offset
                              && clusters.back().size <= maximum_cluster_size
                              && range.size <= maximum_cluster_size - clusters.back().size;
        if (!clusters.empty()
            && *clusters.back().path == *range.path
            && range.offset < clusters.back().offset + clusters.back().size)
        {
            return Error{ErrorCode::InvalidModel, "overlapping coalesced Expert file ranges"};
        }
        if (!adjacent)
        {
            clusters.push_back({range.path, range.offset, range.size, {}});
        }
        else
        {
            clusters.back().size += range.size;
        }
        range.cluster = static_cast<uint32_t>(clusters.size() - 1);
    }
    if (clusters.size() >= independent_range_count)
        return std::vector<ExpertVictimPair>();

    coalesced = true;
    saved_range_count = independent_range_count - clusters.size();
    std::vector<ExpertVictimPair> loaded_pairs(batch.size());
    for (size_t entry_index = 0; entry_index < batch.size(); ++entry_index)
    {
        const TensorData& gate_source = batch[entry_index]->gate_up_source;
        const TensorData& down_source = batch[entry_index]->down_source;
        const MxFp4FileStorage& gate = *gate_source.mxfp4_file_storage;
        auto gate_size = stored_size(gate_source);
        if (!gate_size)
            return gate_size.error();
        auto down_size = stored_size(down_source);
        if (!down_size)
            return down_size.error();
        if (gate_size.value() > std::numeric_limits<uint64_t>::max() - down_size.value())
            return Error{ErrorCode::InvalidModel, "coalesced Expert pair byte count overflows"};
        const uint64_t total_size = gate_size.value() + down_size.value();
        if (total_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
            return Error{ErrorCode::InvalidModel, "coalesced Expert pair is too large"};
        const bool gguf_gate = gate.layout == MxFp4FileLayout::GgufBlockInterleaved;
        const size_t gate_scales_size = static_cast<size_t>(gguf_gate ? gate_source.element_count() / 32
                                                                      : gate.scales_size + gate.secondary_scales_size);
        const size_t gate_blocks_size = gguf_gate ? gate_scales_size * 16
                                                  : static_cast<size_t>(gate.blocks_size + gate.secondary_blocks_size);
        const MxFp4FileStorage& down = *down_source.mxfp4_file_storage;
        const bool gguf_down = down.layout == MxFp4FileLayout::GgufBlockInterleaved;
        const size_t down_scales_size = static_cast<size_t>(gguf_down ? down_source.element_count() / 32
                                                                      : down.scales_size);
        const size_t down_blocks_size = gguf_down ? down_scales_size * 16
                                                  : static_cast<size_t>(down.blocks_size);
        MxFp4ByteBuffer resident;
        resident.resize(static_cast<size_t>(total_size));
        const std::shared_ptr<uint8_t> resident_owner = resident.storage;
        size_t resident_offset = 0;
        const auto make_resident_view = [&](size_t size) {
            std::shared_ptr<uint8_t> view(resident_owner, resident_owner.get() + resident_offset);
            resident_offset += size;
            return MxFp4ByteBuffer(std::move(view), size);
        };

        auto loaded_gate = std::make_shared<TensorData>();
        loaded_gate->dtype = DType::MxFp4;
        loaded_gate->shape = gate_source.shape;
        loaded_gate->mxfp4_blocks = make_resident_view(gate_blocks_size);
        loaded_gate->mxfp4_scales = make_resident_view(gate_scales_size);

        auto loaded_down = std::make_shared<TensorData>();
        loaded_down->dtype = DType::MxFp4;
        loaded_down->shape = down_source.shape;
        loaded_down->mxfp4_blocks = make_resident_view(down_blocks_size);
        loaded_down->mxfp4_scales = make_resident_view(down_scales_size);
        loaded_pairs[entry_index] = {std::move(loaded_gate), std::move(loaded_down)};
    }

#if !defined(_WIN32) && (!defined(__APPLE__) || __MAC_OS_X_VERSION_MIN_REQUIRED >= 110000)
    if (scatter_to_resident)
    {
        std::vector<iovec> destinations;
        destinations.reserve(ranges.size());
        size_t range_index = 0;
        for (size_t cluster_index = 0; cluster_index < clusters.size(); ++cluster_index)
        {
            destinations.clear();
            while (range_index < ranges.size() && ranges[range_index].cluster == cluster_index)
            {
                const CoalescedRange& range = ranges[range_index++];
                ExpertVictimPair& pair = loaded_pairs[range.entry];
                MxFp4ByteBuffer* destination = nullptr;
                switch (range.destination)
                {
                case 0:
                    destination = &pair.gate_up->mxfp4_blocks;
                    break;
                case 1:
                    destination = &pair.gate_up->mxfp4_scales;
                    break;
                case 4:
                    destination = &pair.down->mxfp4_blocks;
                    break;
                case 5:
                    destination = &pair.down->mxfp4_scales;
                    break;
                default:
                    return Error{ErrorCode::InvalidModel, "invalid coalesced Expert destination"};
                }
                if (destination->size() != range.size)
                    return Error{ErrorCode::InvalidModel, "coalesced Expert destination size does not match file range"};
                destinations.push_back({destination->data(), destination->size()});
            }
            auto read = reader->read_scatter(*clusters[cluster_index].path,
                                             clusters[cluster_index].offset,
                                             clusters[cluster_index].size,
                                             destinations);
            if (!read)
                return read.error();
        }
        return loaded_pairs;
    }
#endif

    std::vector<std::array<MxFp4ByteBuffer, 6>> sources(batch.size());
    for (CoalescedCluster& cluster : clusters)
    {
        auto loaded = reader->load(*cluster.path, cluster.offset, cluster.size, io_mode);
        if (!loaded)
            return loaded.error();
        cluster.loaded = std::move(loaded).value();
        if (cluster.loaded.mapped)
        {
            ++mapped_range_count;
            mapped_size += cluster.size;
        }
    }
    for (const CoalescedRange& range : ranges)
    {
        const CoalescedCluster& cluster = clusters[range.cluster];
        const std::shared_ptr<uint8_t> owner = cluster.loaded.data.storage;
        std::shared_ptr<uint8_t> view(owner, owner.get() + static_cast<size_t>(range.offset - cluster.offset));
        sources[range.entry][range.destination] = MxFp4ByteBuffer(std::move(view), static_cast<size_t>(range.size));
    }
    for (size_t entry_index = 0; entry_index < batch.size(); ++entry_index)
    {
        const TensorData& gate_source = batch[entry_index]->gate_up_source;
        const MxFp4FileStorage& gate = *gate_source.mxfp4_file_storage;
        const std::array<MxFp4ByteBuffer, 6>& entry_sources = sources[entry_index];
        ExpertVictimPair& pair = loaded_pairs[entry_index];
        if (gate.layout == MxFp4FileLayout::GgufBlockInterleaved)
        {
            if (!copy_gguf_mxfp4_rows(gate_source, entry_sources[0], entry_sources[2], *pair.gate_up))
                return Error{ErrorCode::InvalidModel, "cannot unpack coalesced GGUF MXFP4 Gate/Up matrix"};
        }
        else if (gate.interleave_rows)
        {
            auto copied = copy_interleaved_mxfp4_rows(gate_source,
                                                      entry_sources[0],
                                                      entry_sources[1],
                                                      entry_sources[2],
                                                      entry_sources[3],
                                                      pair.gate_up->mxfp4_blocks,
                                                      pair.gate_up->mxfp4_scales);
            if (!copied)
                return copied.error();
        }
        else
        {
            std::memcpy(pair.gate_up->mxfp4_blocks.data(), entry_sources[0].data(), entry_sources[0].size());
            std::memcpy(pair.gate_up->mxfp4_scales.data(), entry_sources[1].data(), entry_sources[1].size());
        }
        const TensorData& down_source = batch[entry_index]->down_source;
        if (down_source.mxfp4_file_storage->layout == MxFp4FileLayout::GgufBlockInterleaved)
        {
            if (!copy_gguf_mxfp4_rows(down_source, entry_sources[4], {}, *pair.down))
                return Error{ErrorCode::InvalidModel, "cannot unpack coalesced GGUF MXFP4 Down matrix"};
        }
        else
        {
            std::memcpy(pair.down->mxfp4_blocks.data(), entry_sources[4].data(), entry_sources[4].size());
            std::memcpy(pair.down->mxfp4_scales.data(), entry_sources[5].data(), entry_sources[5].size());
        }
    }
    return loaded_pairs;
}

void ExpertCache::insert_resident_locked(Entry& entry, bool frequent)
{
    if (frequent)
    {
        arc_frequent.push_back(&entry);
        entry.arc_position = std::prev(arc_frequent.end());
        entry.arc_list = Entry::ArcList::Frequent;
        arc_frequent_size += entry.resident_size;
    }
    else
    {
        arc_recent.push_back(&entry);
        entry.arc_position = std::prev(arc_recent.end());
        entry.arc_list = Entry::ArcList::Recent;
        arc_recent_size += entry.resident_size;
    }
    resident_size += entry.resident_size;
    if (entry.residency_group < residency_group_sizes.size())
    {
        residency_group_sizes[entry.residency_group] += entry.resident_size;
    }
}

void ExpertCache::touch_resident_locked(Entry& entry, bool repeated)
{
    if (entry.arc_list == Entry::ArcList::Recent && repeated)
    {
        arc_frequent.splice(arc_frequent.end(), arc_recent, entry.arc_position);
        arc_recent_size -= entry.resident_size;
        entry.arc_list = Entry::ArcList::Frequent;
        arc_frequent_size += entry.resident_size;
        return;
    }
    if (entry.arc_list == Entry::ArcList::Recent)
    {
        arc_recent.splice(arc_recent.end(), arc_recent, entry.arc_position);
        entry.arc_position = std::prev(arc_recent.end());
    }
    else if (entry.arc_list == Entry::ArcList::Frequent)
    {
        arc_frequent.splice(arc_frequent.end(), arc_frequent, entry.arc_position);
        entry.arc_position = std::prev(arc_frequent.end());
    }
}

void ExpertCache::erase_ghost_locked(GhostIndex& index, GhostList& list, uint64_t& size, StringView key)
{
    const auto existing = index.find(std::string(key));
    if (existing == index.end())
        return;
    size -= existing->second->size;
    list.erase(existing->second);
    index.erase(existing);
}

void ExpertCache::add_ghost_locked(const Entry& entry)
{
    erase_ghost_locked(arc_recent_ghost_index, arc_recent_ghost, arc_recent_ghost_size, entry.key);
    erase_ghost_locked(arc_frequent_ghost_index, arc_frequent_ghost, arc_frequent_ghost_size, entry.key);

    ExpertKeySize record{entry.key, entry.resident_size};
    if (entry.arc_list == Entry::ArcList::Recent)
    {
        arc_recent_ghost.push_back(std::move(record));
        const auto position = std::prev(arc_recent_ghost.end());
        arc_recent_ghost_index[position->key] = position;
        arc_recent_ghost_size += entry.resident_size;
    }
    else if (entry.arc_list == Entry::ArcList::Frequent)
    {
        arc_frequent_ghost.push_back(std::move(record));
        const auto position = std::prev(arc_frequent_ghost.end());
        arc_frequent_ghost_index[position->key] = position;
        arc_frequent_ghost_size += entry.resident_size;
    }
    trim_ghosts_locked();
}

void ExpertCache::trim_ghost_front_locked(GhostIndex& index, GhostList& list, uint64_t& size)
{
    if (list.empty())
        return;
    size -= list.front().size;
    index.erase(list.front().key);
    list.pop_front();
}

void ExpertCache::trim_ghosts_locked()
{
    while (arc_recent_ghost_size + arc_frequent_ghost_size > cache_size)
    {
        if (arc_recent_ghost_size >= arc_frequent_ghost_size && !arc_recent_ghost.empty())
        {
            trim_ghost_front_locked(arc_recent_ghost_index, arc_recent_ghost, arc_recent_ghost_size);
        }
        else
        {
            trim_ghost_front_locked(arc_frequent_ghost_index, arc_frequent_ghost, arc_frequent_ghost_size);
        }
    }
}

void ExpertCache::remove_resident_locked(Entry& entry, bool add_ghost)
{
    if (entry.arc_list == Entry::ArcList::None)
        return;
    entry.host_residency.reset();
    if (add_ghost)
        add_ghost_locked(entry);
    if (entry.arc_list == Entry::ArcList::Recent)
    {
        arc_recent.erase(entry.arc_position);
        arc_recent_size -= entry.resident_size;
    }
    else
    {
        arc_frequent.erase(entry.arc_position);
        arc_frequent_size -= entry.resident_size;
    }
    resident_size -= entry.resident_size;
    if (entry.residency_group < residency_group_sizes.size())
    {
        residency_group_sizes[entry.residency_group] -= entry.resident_size;
    }
    entry.arc_list = Entry::ArcList::None;
}

uint64_t ExpertCache::arc_delta(uint64_t required_size, uint64_t numerator, uint64_t denominator) const
{
    if (denominator == 0 || numerator <= denominator)
        return required_size;
    const uint64_t ratio = numerator / denominator;
    if (required_size != 0 && ratio > cache_size / required_size)
        return cache_size;
    return std::min(cache_size, std::max(required_size, required_size * ratio));
}

bool ExpertCache::consume_ghost_locked(StringView key, uint64_t required_size, bool& frequent, bool& from_frequent_ghost)
{
    frequent = false;
    from_frequent_ghost = false;
    const auto recent = arc_recent_ghost_index.find(std::string(key));
    if (recent != arc_recent_ghost_index.end())
    {
        const uint64_t delta = arc_delta(required_size, arc_frequent_ghost_size, arc_recent_ghost_size);
        arc_recent_ghost_size -= recent->second->size;
        arc_recent_ghost.erase(recent->second);
        arc_recent_ghost_index.erase(recent);
        arc_recent_target_size = std::min(cache_size, arc_recent_target_size + std::min(delta, cache_size - arc_recent_target_size));
        ++arc_recent_ghost_hits;
        frequent = true;
        return true;
    }

    const auto frequent_ghost = arc_frequent_ghost_index.find(std::string(key));
    if (frequent_ghost == arc_frequent_ghost_index.end())
    {
        return false;
    }
    const uint64_t delta = arc_delta(required_size, arc_recent_ghost_size, arc_frequent_ghost_size);
    arc_frequent_ghost_size -= frequent_ghost->second->size;
    arc_frequent_ghost.erase(frequent_ghost->second);
    arc_frequent_ghost_index.erase(frequent_ghost);
    arc_recent_target_size -= std::min(delta, arc_recent_target_size);
    ++arc_frequent_ghost_hits;
    frequent = true;
    from_frequent_ghost = true;
    return true;
}

ExpertCache::Entry* ExpertCache::find_victim_locked(const std::list<Entry*>& list,
                                                    bool speculative,
                                                    uint32_t residency_group,
                                                    uint32_t forward_anchor,
                                                    bool allow_predicted_victim)
{
    Entry* selected = nullptr;
    uint32_t selected_distance = 0;
    bool selected_gpu_duplicate = false;
    for (Entry* entry : list)
    {
        const bool speculative_requires_speculative_victim = speculative
                                                             && !has_flag(flags, ExpertCacheForwardAwareEviction)
                                                             && !has_flag(flags, ExpertCacheAllowSpeculativeEviction);
        if (!entry
            || entry->state != Entry::State::Ready
            || (speculative_requires_speculative_victim
                && !has_flag(entry->flags, Entry::Speculative))
            || (has_flag(flags, ExpertCacheForwardAwareEviction)
                && !speculative
                && !allow_predicted_victim
                && has_flag(entry->flags, Entry::Speculative))
            || (residency_group != invalid_residency_group
                && entry->residency_group != residency_group))
        {
            continue;
        }
        const auto existing = entries.find(entry->key);
        if (existing != entries.end() && existing->second.get() == entry && existing->second.use_count() == 1)
        {
            const bool gpu_duplicate = residency_coordinator && residency_coordinator->device_resident(entry->key);
            if (forward_anchor == invalid_residency_group
                || forward_anchor >= residency_group_sizes.size()
                || entry->residency_group >= residency_group_sizes.size())
            {
                // Keep ARC's recent/frequent class and all pin/prediction
                // eligibility unchanged. Within that class, reclaim a device
                // duplicate before dropping the only cached copy of a key.
                if (!residency_coordinator || gpu_duplicate)
                    return entry;
                if (!selected)
                    selected = entry;
                continue;
            }
            const uint32_t group_count = static_cast<uint32_t>(residency_group_sizes.size());
            const uint32_t distance = entry->residency_group > forward_anchor
                                          ? entry->residency_group - forward_anchor
                                          : group_count - forward_anchor + entry->residency_group;
            if (!selected || distance > selected_distance
                || (distance == selected_distance && gpu_duplicate && !selected_gpu_duplicate))
            {
                selected = entry;
                selected_distance = distance;
                selected_gpu_duplicate = gpu_duplicate;
            }
        }
    }
    return selected;
}

bool ExpertCache::evict_one_locked(bool incoming_from_frequent_ghost, bool speculative_admission, uint32_t incoming_group, uint64_t required_size)
{
    const bool prefer_recent = arc_recent_size > arc_recent_target_size
                               || (incoming_from_frequent_ghost && arc_recent_size == arc_recent_target_size);
    uint32_t preferred_group = invalid_residency_group;
    if (!residency_group_sizes.empty())
    {
        const uint64_t fair_share = cache_size / residency_group_sizes.size();
        if (incoming_group < residency_group_sizes.size() && residency_group_sizes[incoming_group] + required_size > fair_share)
        {
            preferred_group = incoming_group;
        }
        else
        {
            uint64_t maximum_excess = 0;
            for (uint32_t group = 0; group < residency_group_sizes.size(); ++group)
            {
                const uint64_t size = residency_group_sizes[group];
                const uint64_t excess = size > fair_share ? size - fair_share : 0;
                if (excess > maximum_excess)
                {
                    maximum_excess = excess;
                    preferred_group = group;
                }
            }
        }
    }

    const uint32_t forward_anchor = has_flag(flags, ExpertCacheForwardAwareEviction)
                                        ? incoming_group
                                        : invalid_residency_group;
    if (forward_anchor != invalid_residency_group)
        preferred_group = invalid_residency_group;
    Entry* victim = prefer_recent
                        ? find_victim_locked(arc_recent, speculative_admission, preferred_group, forward_anchor)
                        : find_victim_locked(arc_frequent, speculative_admission, preferred_group, forward_anchor);
    // ARC reuse takes priority over the layer fair-share tie-break. Keep a
    // frequent entry when another layer still has an eligible recent entry.
    if (!victim && preferred_group != invalid_residency_group)
    {
        victim = prefer_recent
                     ? find_victim_locked(arc_recent, speculative_admission, invalid_residency_group)
                     : find_victim_locked(arc_frequent, speculative_admission, invalid_residency_group);
    }
    if (!victim)
    {
        victim = prefer_recent
                     ? find_victim_locked(arc_frequent, speculative_admission, preferred_group, forward_anchor)
                     : find_victim_locked(arc_recent, speculative_admission, preferred_group, forward_anchor);
    }
    if (!victim && preferred_group != invalid_residency_group)
    {
        victim = prefer_recent
                     ? find_victim_locked(arc_frequent, speculative_admission, invalid_residency_group)
                     : find_victim_locked(arc_recent, speculative_admission, invalid_residency_group);
    }
    if (!victim
        && !speculative_admission
        && forward_anchor != invalid_residency_group)
    {
        victim = prefer_recent
                     ? find_victim_locked(arc_recent,
                                          false,
                                          invalid_residency_group,
                                          forward_anchor,
                                          true)
                     : find_victim_locked(arc_frequent,
                                          false,
                                          invalid_residency_group,
                                          forward_anchor,
                                          true);
        if (!victim)
        {
            victim = prefer_recent
                         ? find_victim_locked(arc_frequent,
                                              false,
                                              invalid_residency_group,
                                              forward_anchor,
                                              true)
                         : find_victim_locked(arc_recent,
                                              false,
                                              invalid_residency_group,
                                              forward_anchor,
                                              true);
        }
    }
    if (!victim)
        return false;

    const auto existing = entries.find(victim->key);
    if (existing == entries.end())
        return false;
    if (victim_cache)
    {
        victim_cache->admit(victim->key, victim->gate_up, victim->down, victim->victim_execution);
    }
    if (has_flag(victim->flags, Entry::Speculative))
        ++unused_speculative_reads;
    remove_resident_locked(*victim, !has_flag(victim->flags, Entry::Speculative));
    entries.erase(existing);
    ++evictions;
    return true;
}

Result<std::shared_ptr<ExpertCache::Entry>> ExpertCache::enqueue_pair(const TensorData& gate_up,
                                                                      const TensorData& down,
                                                                      bool speculative,
                                                                      uint32_t residency_group,
                                                                      StringView prepared_key,
                                                                      ExpertVictimExecutionMetadata victim_execution,
                                                                      bool* already_ready,
                                                                      bool* temporarily_exhausted)
{
    if (already_ready)
        *already_ready = false;
    if (temporarily_exhausted)
        *temporarily_exhausted = false;
    if (!is_supported_file_backed_pair(gate_up, down))
        return Error{ErrorCode::InvalidArgument, "expert cache requires a supported file-backed pair"};
    auto gate_size = stored_size(gate_up);
    if (!gate_size)
        return gate_size.error();
    auto down_size = stored_size(down);
    if (!down_size)
        return down_size.error();
    if (down_size.value() > std::numeric_limits<uint64_t>::max() - gate_size.value())
        return Error{ErrorCode::InvalidModel, "expert pair byte count overflows"};
    const uint64_t stored_size = gate_size.value() + down_size.value();
    uint64_t required_size = stored_size;
    for (const TensorData* tensor : std::array<const TensorData*, 2>{&gate_up, &down})
    {
        if (!is_qnk_dtype(tensor->dtype))
            continue;
        if (tensor->input_column_indices.size() > std::numeric_limits<uint64_t>::max() / sizeof(uint32_t))
            return Error{ErrorCode::InvalidModel, "Qn_K column-map byte count overflows"};
        const uint64_t metadata_size = static_cast<uint64_t>(tensor->input_column_indices.size()) * sizeof(uint32_t);
        if (metadata_size > (std::numeric_limits<uint64_t>::max() - required_size) / 2)
            return Error{ErrorCode::InvalidModel, "expert pair byte count overflows"};
        required_size += metadata_size * 2;
    }
    if (reserve_cpu_packed_weights)
    {
        auto packed_gate_size = packed_weight_size(gate_up);
        if (!packed_gate_size)
            return packed_gate_size.error();
        auto packed_down_size = packed_weight_size(down);
        if (!packed_down_size)
            return packed_down_size.error();
        if (packed_gate_size.value() > std::numeric_limits<uint64_t>::max() - required_size)
            return Error{ErrorCode::InvalidModel, "packed expert pair byte count overflows"};
        required_size += packed_gate_size.value();
        if (packed_down_size.value() > std::numeric_limits<uint64_t>::max() - required_size)
            return Error{ErrorCode::InvalidModel, "packed expert pair byte count overflows"};
        required_size += packed_down_size.value();
    }
    if (required_size > cache_size)
    {
        if (speculative)
        {
            dropped_speculative_admissions.fetch_add(1);
            return std::shared_ptr<Entry>();
        }
        return Error{
            ErrorCode::InvalidArgument,
            "expert cache is smaller than one resident expert pair"};
    }

    std::string generated_key;
    if (prepared_key.empty())
        generated_key = make_pair_key(gate_up, down);
    const StringView key = prepared_key.empty() ? StringView(generated_key) : prepared_key;
    mutex.lock();
    try
    {
        const auto existing = entries.find(key);
        if (existing != entries.end())
        {
            const std::shared_ptr<Entry>& entry = existing->second;
            if (already_ready)
            {
                *already_ready = entry->state == Entry::State::Ready;
            }
            if (victim_execution.enabled)
                entry->victim_execution = victim_execution;
            bool frequent = false;
            bool from_frequent_ghost = false;
            if (!speculative
                && !entry->has_exact_access
                && consume_ghost_locked(key, required_size, frequent, from_frequent_ghost)
                && frequent
                && entry->arc_list == Entry::ArcList::Recent)
            {
                touch_resident_locked(*entry, true);
            }
            if (!speculative
                && has_flag(entry->flags, Entry::Speculative)
                && (entry->state == Entry::State::Queued || entry->state == Entry::State::Loading))
            {
                entry->flags &= ~Entry::Speculative;
                entry->flags &= ~Entry::DiscardWhenReady;
                entry->flags |= Entry::FirstExactMiss;
                ++misses;
                if (entry->state == Entry::State::Queued)
                    high_priority.push_back(entry);
                // Adaptive worker throttling is keyed by worker index.  Wake all
                // workers so an inactive worker cannot consume the only signal
                // while every eligible worker remains asleep.
                work_available.broadcast();
            }
            mutex.unlock();
            return entry;
        }

        bool insert_frequent = false;
        bool incoming_from_frequent_ghost = false;
        if (!speculative)
        {
            if (consume_ghost_locked(key, required_size, insert_frequent, incoming_from_frequent_ghost))
                ++short_term_reloads;
        }
        while (resident_size > cache_size - required_size)
        {
            if (!evict_one_locked(incoming_from_frequent_ghost, speculative, residency_group, required_size))
            {
                if (speculative)
                {
                    dropped_speculative_admissions.fetch_add(1);
                    mutex.unlock();
                    return std::shared_ptr<Entry>();
                }
                if (temporarily_exhausted)
                    *temporarily_exhausted = true;
                mutex.unlock();
                return Error{
                    ErrorCode::InvalidArgument,
                    "expert cache capacity is exhausted by active expert leases or reads"};
            }
        }

        auto entry = std::make_shared<Entry>();
        entry->key.assign(key.data(), key.size());
        entry->resident_size = required_size;
        entry->stored_size = stored_size;
        entry->residency_group = residency_group;
        if (speculative)
            entry->flags |= Entry::Speculative;
        else
            entry->flags |= Entry::FirstExactMiss;
        entry->gate_up_source = gate_up;
        entry->down_source = down;
        entry->victim_execution = victim_execution;
        insert_resident_locked(*entry, insert_frequent);
        entries.emplace(entry->key, entry);
        ++queued_reads;
        if (speculative)
        {
            ++speculative_reads;
            low_priority.push_back(entry);
        }
        else
        {
            ++misses;
            high_priority.push_back(entry);
        }
        work_available.broadcast();
        mutex.unlock();
        return entry;
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
}

Result<bool> ExpertCache::request_pair(const TensorData& gate_up,
                                       const TensorData& down,
                                       uint32_t residency_group,
                                       StringView prepared_key,
                                       ExpertVictimExecutionMetadata victim_execution)
{
    bool already_ready = false;
    auto entry = enqueue_pair(gate_up, down, false, residency_group, prepared_key, victim_execution, &already_ready);
    if (!entry)
        return entry.error();
    return already_ready;
}

Result<size_t> ExpertCache::request_pairs(Span<const ExpertCachePairRequest> requests)
{
    for (const ExpertCachePairRequest& request : requests)
    {
        if (!request.gate_up
            || !request.down
            || !is_supported_file_backed_pair(*request.gate_up, *request.down)
            || request.prepared_key.empty())
        {
            return Error{ErrorCode::InvalidArgument, "Expert cache read requests require prepared file-backed pairs"};
        }
    }

    // Keep the admitted prefix pinned until all submissions finish. Even if
    // an early read completes immediately, a later request must not evict it.
    static const size_t inline_entry_count = 16;
    std::array<std::shared_ptr<Entry>, inline_entry_count> inline_entries;
    std::vector<std::shared_ptr<Entry>> overflow_entries;
    std::shared_ptr<Entry>* admitted = inline_entries.data();
    if (requests.size() > inline_entry_count)
    {
        overflow_entries.resize(requests.size());
        admitted = overflow_entries.data();
    }
    size_t count = 0;
    for (const ExpertCachePairRequest& request : requests)
    {
        bool temporarily_exhausted = false;
        auto queued = enqueue_pair(*request.gate_up,
                                   *request.down,
                                   false,
                                   request.residency_group,
                                   request.prepared_key,
                                   request.victim_execution,
                                   nullptr,
                                   &temporarily_exhausted);
        if (!queued)
        {
            if (temporarily_exhausted)
                break;
            return queued.error();
        }
        admitted[count++] = std::move(queued).value();
    }
    return count;
}

Result<bool> ExpertCache::prefetch_pair(const TensorData& gate_up,
                                        const TensorData& down,
                                        uint32_t residency_group,
                                        StringView prepared_key)
{
    bool already_ready = false;
    auto entry = enqueue_pair(gate_up, down, true, residency_group, prepared_key, {}, &already_ready);
    if (!entry)
        return entry.error();
    return already_ready;
}

void ExpertCache::worker_loop()
{
    static const size_t maximum_batch_size = 8;
    const auto collect_ranges = [](const Entry& entry, std::array<ExpertPhysicalRange, 8>& ranges) {
        size_t count = 0;
        const auto append = [&ranges, &count](const std::string& path, uint64_t offset, uint64_t size) {
            if (!path.empty() && size != 0)
                ranges[count++] = {&path, offset, size};
        };
        const auto append_tensor = [&append](const TensorData& tensor) {
            if (!tensor.mxfp4_file_storage)
                return;
            const MxFp4FileStorage& file = *tensor.mxfp4_file_storage;
            append(file.blocks_path, file.blocks_offset, file.blocks_size);
            if (tensor.dtype == DType::MxFp4 && file.layout == MxFp4FileLayout::Separate)
                append(file.scales_path, file.scales_offset, file.scales_size);
            if (file.interleave_rows)
            {
                append(file.secondary_blocks_path, file.secondary_blocks_offset, file.secondary_blocks_size);
                if (tensor.dtype == DType::MxFp4 && file.layout == MxFp4FileLayout::Separate)
                    append(file.secondary_scales_path, file.secondary_scales_offset, file.secondary_scales_size);
            }
            else if (!file.secondary_blocks_path.empty())
                append(file.secondary_blocks_path, file.secondary_blocks_offset, file.secondary_blocks_size);
        };
        append_tensor(entry.gate_up_source);
        append_tensor(entry.down_source);
        return count;
    };
    const auto entries_are_adjacent = [&collect_ranges](const Entry& first, const Entry& second) {
        if (!first.gate_up_source.mxfp4_file_storage
            || !first.down_source.mxfp4_file_storage
            || !second.gate_up_source.mxfp4_file_storage
            || !second.down_source.mxfp4_file_storage)
        {
            return false;
        }
        std::array<ExpertPhysicalRange, 8> first_ranges;
        std::array<ExpertPhysicalRange, 8> second_ranges;
        const size_t first_count = collect_ranges(first, first_ranges);
        const size_t second_count = collect_ranges(second, second_ranges);
        for (size_t first_index = 0; first_index < first_count; ++first_index)
        {
            const ExpertPhysicalRange& left = first_ranges[first_index];
            for (size_t second_index = 0; second_index < second_count; ++second_index)
            {
                const ExpertPhysicalRange& right = second_ranges[second_index];
                if (*left.path != *right.path)
                    continue;
                if (left.offset <= std::numeric_limits<uint64_t>::max() - left.size
                    && right.offset <= std::numeric_limits<uint64_t>::max() - right.size
                    && (left.offset + left.size == right.offset
                        || right.offset + right.size == left.offset))
                {
                    return true;
                }
            }
        }
        return false;
    };

    std::vector<std::shared_ptr<Entry>> batch;
    std::vector<Optional<ExpertVictimPair>> loaded_pairs;
    std::vector<Optional<Error>> errors;
    std::vector<uint8_t> restored;
    std::vector<uint64_t> entry_mapped_range_counts;
    std::vector<uint64_t> entry_mapped_sizes;
    std::vector<std::shared_ptr<Entry>> disk_entries;
    std::vector<size_t> disk_slots;
    batch.reserve(maximum_batch_size);
    loaded_pairs.reserve(maximum_batch_size);
    errors.reserve(maximum_batch_size);
    restored.reserve(maximum_batch_size);
    entry_mapped_range_counts.reserve(maximum_batch_size);
    entry_mapped_sizes.reserve(maximum_batch_size);
    disk_entries.reserve(maximum_batch_size);
    disk_slots.reserve(maximum_batch_size);

    for (;;)
    {
        batch.clear();
        {
            mutex.lock();
            while (!stopping && high_priority.empty() && low_priority.empty())
                work_available.wait(mutex);
            if (stopping && high_priority.empty() && low_priority.empty())
            {
                mutex.unlock();
                return;
            }
            const bool high_priority_batch = !high_priority.empty();
            std::deque<std::shared_ptr<Entry>>& queue = high_priority_batch ? high_priority : low_priority;
            while (!queue.empty())
            {
                std::shared_ptr<Entry> entry = std::move(queue.front());
                queue.pop_front();
                if (entry && entry->state == Entry::State::Queued)
                {
                    entry->state = Entry::State::Loading;
                    batch.push_back(std::move(entry));
                    break;
                }
            }
            if (batch.size() == 1
                && has_flag(flags, ExpertCacheCrossExpertReadCoalescing)
                && io_mode != ExpertIoMode::Mmap)
            {
                if (queue.empty() && !stopping)
                    work_available.wait_for_us(mutex, 50);
                for (auto iterator = queue.begin(); iterator != queue.end() && batch.size() < maximum_batch_size;)
                {
                    const std::shared_ptr<Entry>& candidate = *iterator;
                    if (!candidate
                        || candidate->state != Entry::State::Queued)
                    {
                        iterator = queue.erase(iterator);
                        continue;
                    }
                    bool adjacent = false;
                    for (const std::shared_ptr<Entry>& selected : batch)
                        adjacent = adjacent || entries_are_adjacent(*selected, *candidate);
                    if (!adjacent)
                    {
                        ++iterator;
                        continue;
                    }
                    candidate->state = Entry::State::Loading;
                    batch.push_back(std::move(*iterator));
                    iterator = queue.erase(iterator);
                }
            }
            if (batch.empty())
            {
                if (high_priority.empty() && low_priority.empty() && active_jobs == 0)
                    idle.broadcast();
                mutex.unlock();
                continue;
            }
            active_jobs += static_cast<uint32_t>(batch.size());
            mutex.unlock();
        }

        loaded_pairs.clear();
        loaded_pairs.resize(batch.size());
        errors.clear();
        errors.resize(batch.size());
        restored.assign(batch.size(), 0);
        entry_mapped_range_counts.assign(batch.size(), 0);
        entry_mapped_sizes.assign(batch.size(), 0);
        disk_entries.clear();
        disk_slots.clear();
        for (size_t index = 0; index < batch.size(); ++index)
        {
            if (victim_cache)
            {
                Optional<ExpertVictimPair> victim = victim_cache->restore(batch[index]->key,
                                                                          batch[index]->gate_up_source,
                                                                          batch[index]->down_source);
                if (victim)
                {
                    loaded_pairs[index] = std::move(*victim);
                    restored[index] = 1;
                    continue;
                }
            }
            disk_entries.push_back(batch[index]);
            disk_slots.push_back(index);
        }

        bool coalesced = false;
        uint64_t coalesced_mapped_range_count = 0;
        uint64_t coalesced_mapped_size = 0;
        uint64_t coalesced_saved_range_count = 0;
        if (disk_entries.size() > 1
            && has_flag(flags, ExpertCacheCrossExpertReadCoalescing))
        {
            auto loaded = load_coalesced_pairs(disk_entries,
                                               coalesced_mapped_range_count,
                                               coalesced_mapped_size,
                                               coalesced_saved_range_count,
                                               coalesced);
            if (!loaded)
            {
                for (size_t slot : disk_slots)
                    errors[slot] = loaded.error();
            }
            else if (coalesced)
            {
                std::vector<ExpertVictimPair> pairs = std::move(loaded).value();
                for (size_t index = 0; index < disk_slots.size(); ++index)
                    loaded_pairs[disk_slots[index]] = std::move(pairs[index]);
                entry_mapped_range_counts[disk_slots.front()] = coalesced_mapped_range_count;
                entry_mapped_sizes[disk_slots.front()] = coalesced_mapped_size;
            }
        }
        if (!coalesced)
        {
            for (size_t index = 0; index < disk_entries.size(); ++index)
            {
                const size_t slot = disk_slots[index];
                if (errors[slot])
                    continue;
                auto loaded = load_pair(disk_entries[index]->gate_up_source,
                                        disk_entries[index]->down_source,
                                        entry_mapped_range_counts[slot],
                                        entry_mapped_sizes[slot]);
                if (!loaded)
                {
                    errors[slot] = loaded.error();
                    continue;
                }
                loaded_pairs[slot] = std::move(loaded).value();
            }
        }

        const uint32_t completed_jobs = static_cast<uint32_t>(batch.size());
        mutex.lock();
        try
        {
            if (coalesced)
            {
                ++coalesced_read_batches;
                coalesced_experts += disk_entries.size();
                coalesced_read_ranges_saved += coalesced_saved_range_count;
            }
            for (size_t index = 0; index < batch.size(); ++index)
            {
                const std::shared_ptr<Entry>& entry = batch[index];
                auto& error = errors[index];
                bool discarded_speculative = false;
                if (!error
                    && has_flag(entry->flags, Entry::DiscardWhenReady)
                    && has_flag(entry->flags, Entry::Speculative))
                {
                    if (!restored[index])
                    {
                        bytes_read += entry->stored_size;
                        mapped_ranges += entry_mapped_range_counts[index];
                        mapped_bytes += entry_mapped_sizes[index];
                    }
                    error = Error{ErrorCode::InternalError, "unused speculative Expert read was discarded"};
                    discarded_speculative = true;
                }
                else if (!error && !loaded_pairs[index])
                {
                    error = Error{ErrorCode::InternalError, "Expert read completed without a payload"};
                }

                if (error)
                {
                    entry->state = Entry::State::Failed;
                    entry->error = std::move(*error);
                    const auto existing = entries.find(entry->key);
                    if (existing != entries.end() && existing->second == entry)
                    {
                        remove_resident_locked(*entry, false);
                        entries.erase(existing);
                    }
                    if (discarded_speculative)
                        ++unused_speculative_reads;
                    continue;
                }
                ExpertVictimPair pair = std::move(*loaded_pairs[index]);
                entry->gate_up = std::move(pair.gate_up);
                entry->down = std::move(pair.down);
                entry->state = Entry::State::Ready;
                if (residency_coordinator)
                    entry->host_residency = residency_coordinator->register_host(entry->key);
                if (!restored[index])
                {
                    bytes_read += entry->stored_size;
                    mapped_ranges += entry_mapped_range_counts[index];
                    mapped_bytes += entry_mapped_sizes[index];
                }
            }
        }
        catch (...)
        {
            mutex.unlock();
            throw;
        }
        mutex.unlock();
        // Releasing a batch may destroy failed/discarded payloads and residency
        // tokens, so keep cleanup outside the cache lock. Its Entry pins must
        // disappear before idle observers can immediately evict a ready entry.
        batch.clear();
        loaded_pairs.clear();
        errors.clear();
        restored.clear();
        entry_mapped_range_counts.clear();
        entry_mapped_sizes.clear();
        disk_entries.clear();
        disk_slots.clear();
        mutex.lock();
        active_jobs -= completed_jobs;
        if (high_priority.empty() && low_priority.empty() && active_jobs == 0)
            idle.broadcast();
        mutex.unlock();
        ready.broadcast();
    }
}

Result<ExpertCacheLease> ExpertCache::acquire_pair(const TensorData& gate_up,
                                                   const TensorData& down,
                                                   uint32_t residency_group,
                                                   StringView prepared_key,
                                                   ExpertVictimExecutionMetadata victim_execution)
{
    auto queued = enqueue_pair(gate_up,
                               down,
                               false,
                               residency_group,
                               prepared_key,
                               victim_execution);
    if (!queued)
        return queued.error();
    std::shared_ptr<Entry> entry = std::move(queued).value();

    mutex.lock();
    while (entry->state != Entry::State::Ready && entry->state != Entry::State::Failed)
        ready.wait(mutex);
    if (entry->state == Entry::State::Failed)
    {
        Error err = entry->error;
        mutex.unlock();
        return err;
    }

    touch_resident_locked(*entry, entry->has_exact_access);
    entry->has_exact_access = true;
    entry->flags &= ~Entry::Speculative;
    const bool cache_hit = !has_flag(entry->flags, Entry::FirstExactMiss);
    if (cache_hit)
        ++hits;
    entry->flags &= ~Entry::FirstExactMiss;

    ExpertCacheLease lease;
    lease.gate_up = std::shared_ptr<const TensorData>(entry, entry->gate_up.get());
    lease.down = std::shared_ptr<const TensorData>(entry, entry->down.get());
    lease.gate_up_operator = &entry->gate_up_operator;
    lease.down_operator = &entry->down_operator;
    mutex.unlock();
    return lease;
}

Result<size_t> ExpertCache::wait_acquire_host_pairs(Span<const ExpertCachePairRequest> requests,
                                                    Span<ExpertCacheLease> leases,
                                                    size_t target_ready_count)
{
    if (requests.size() != leases.size())
    {
        return Error{
            ErrorCode::InvalidArgument,
            "host Expert payload request and lease counts differ"};
    }
    if (requests.empty())
        return Error{
            ErrorCode::InvalidArgument,
            "host Expert payload acquisition requires at least one pair"};
    if (target_ready_count == 0)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "host Expert payload ready target must be positive"};
    }
    // Short prefixes are expected while a full cache is coalescing reads; the
    // caller computes the ready prefix and retries. Capacity that never frees is
    // reported as zero progress instead of blocking a whole layer wave.
    auto acquired = wait_acquire_ready_pairs(requests, leases, true, target_ready_count, true, false);
    if (!acquired)
        return acquired;
    return acquired.value();
}

Result<bool> ExpertCache::try_acquire_ready_pairs(Span<const ExpertCachePairRequest> requests,
                                                  Span<ExpertCacheLease> leases)
{
    if (requests.size() != leases.size())
    {
        return Error{
            ErrorCode::InvalidArgument,
            "Expert cache batch request and lease counts differ"};
    }
    for (const ExpertCachePairRequest& request : requests)
    {
        if (!request.gate_up
            || !request.down
            || !is_supported_file_backed_pair(*request.gate_up, *request.down)
            || request.prepared_key.empty())
        {
            return Error{
                ErrorCode::InvalidArgument,
                "Expert cache batch acquisition requires prepared file-backed pairs"};
        }
    }

    static const size_t inline_entry_count = 16;
    std::array<const std::shared_ptr<Entry>*, inline_entry_count> inline_entries;
    std::vector<const std::shared_ptr<Entry>*> overflow_entries;
    const std::shared_ptr<Entry>** ready_entries = inline_entries.data();
    if (requests.size() > inline_entry_count)
    {
        overflow_entries.resize(requests.size());
        ready_entries = overflow_entries.data();
    }

    mutex.lock();
    try
    {
        for (size_t index = 0; index < requests.size(); ++index)
        {
            const ExpertCachePairRequest& request = requests[index];
            const auto existing = entries.find(request.prepared_key);
            if (existing == entries.end() || existing->second->state != Entry::State::Ready)
            {
                mutex.unlock();
                return false;
            }
            ready_entries[index] = &existing->second;
        }

        for (size_t index = 0; index < requests.size(); ++index)
        {
            const std::shared_ptr<Entry>& entry = *ready_entries[index];
            if (requests[index].victim_execution.enabled)
            {
                entry->victim_execution = requests[index].victim_execution;
            }
            touch_resident_locked(*entry, entry->has_exact_access);
            entry->has_exact_access = true;
            entry->flags &= ~Entry::Speculative;
            const bool cache_hit = !has_flag(entry->flags, Entry::FirstExactMiss);
            if (cache_hit)
                ++hits;
            entry->flags &= ~Entry::FirstExactMiss;

            ExpertCacheLease& lease = leases[index];
            lease.gate_up = std::shared_ptr<const TensorData>(entry, entry->gate_up.get());
            lease.down = std::shared_ptr<const TensorData>(entry, entry->down.get());
            lease.gate_up_operator = &entry->gate_up_operator;
            lease.down_operator = &entry->down_operator;
        }
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
    return true;
}

Result<size_t> ExpertCache::wait_acquire_ready_pairs(Span<const ExpertCachePairRequest> requests,
                                                     Span<ExpertCacheLease> leases,
                                                     bool wait_for_any,
                                                     size_t target_ready_count,
                                                     bool wait_for_ready,
                                                     bool wait_for_capacity)
{
    if (requests.size() != leases.size())
    {
        return Error{
            ErrorCode::InvalidArgument,
            "Expert cache batch request and lease counts differ"};
    }
    if (requests.empty())
    {
        return Error{
            ErrorCode::InvalidArgument,
            "Expert cache ready wait requires at least one pair"};
    }

    if (target_ready_count == 0)
    {
        return Error{
            ErrorCode::InvalidArgument,
            "Expert cache ready target must be positive"};
    }
    for (const ExpertCachePairRequest& request : requests)
    {
        if (!request.gate_up
            || !request.down
            || !is_supported_file_backed_pair(*request.gate_up, *request.down)
            || request.prepared_key.empty())
        {
            return Error{
                ErrorCode::InvalidArgument,
                "Expert cache ready wait requires prepared file-backed pairs"};
        }
    }

    // Release every previous output pin before trying to reserve a prefix.
    // Capacity exhaustion can leave an unadmitted tail, which must also stay
    // empty when callers reuse their lease storage.
    for (ExpertCacheLease& lease : leases)
        lease = {};

    static const size_t inline_entry_count = 16;
    std::array<std::shared_ptr<Entry>, inline_entry_count> inline_entries;
    std::vector<std::shared_ptr<Entry>> overflow_entries;
    std::shared_ptr<Entry>* ready_entries = inline_entries.data();
    if (requests.size() > inline_entry_count)
    {
        overflow_entries.resize(requests.size());
        ready_entries = overflow_entries.data();
    }
    size_t enqueued_count = 0;
    bool capacity_exhausted = false;
    for (size_t index = 0; index < requests.size(); ++index)
    {
        const ExpertCachePairRequest& request = requests[index];
        for (;;)
        {
            bool temporarily_exhausted = false;
            auto queued = enqueue_pair(*request.gate_up,
                                       *request.down,
                                       false,
                                       request.residency_group,
                                       request.prepared_key,
                                       request.victim_execution,
                                       nullptr,
                                       &temporarily_exhausted);
            if (queued)
            {
                ready_entries[index] = std::move(queued).value();
                ++enqueued_count;
                break;
            }
            if (!temporarily_exhausted)
                return queued.error();
            if (enqueued_count != 0 || !wait_for_ready || !wait_for_capacity)
            {
                capacity_exhausted = true;
                break;
            }

            // A small host cache can have every resident entry pinned by an
            // in-flight speculative read or another foreground request.  Do
            // not turn that transient state into a hard failure when the
            // first exact request arrives; wait briefly for a read or lease
            // to become reclaimable, then retry the admission.
            mutex.lock();
            if (stopping)
            {
                mutex.unlock();
                return Error{ErrorCode::InternalError, "expert cache is stopping"};
            }
            ready.wait_for_ms(mutex, 1);
            mutex.unlock();
        }
        if (capacity_exhausted)
        {
            // ready_entries is consumed as a prefix below.  Stop the batch at
            // the first capacity miss instead of leaving a null slot between
            // requests admitted by concurrent releases.
            break;
        }
    }

    if (enqueued_count == 0)
        return size_t{0};

    mutex.lock();
    if (wait_for_ready)
    {
        const size_t target_count = std::min(target_ready_count, enqueued_count);
        const bool coalesce_ready = target_ready_count > 1;
        for (;;)
        {
            bool satisfied = false;
            if (!coalesce_ready && !wait_for_any)
            {
                satisfied = ready_entries[0]->state == Entry::State::Ready
                            || ready_entries[0]->state == Entry::State::Failed;
            }
            else
            {
                size_t ready_count = 0;
                for (size_t index = 0; index < enqueued_count; ++index)
                {
                    if (ready_entries[index]->state == Entry::State::Failed)
                    {
                        satisfied = true;
                        break;
                    }
                    if (ready_entries[index]->state == Entry::State::Ready)
                        ++ready_count;
                }
                if (!satisfied)
                    satisfied = ready_count >= target_count;
            }
            if (satisfied)
                break;
            ready.wait(mutex);
        }
    }

    for (size_t index = 0; index < enqueued_count; ++index)
    {
        const std::shared_ptr<Entry>& entry = ready_entries[index];
        if (entry->state == Entry::State::Failed)
        {
            Error err = entry->error;
            mutex.unlock();
            return err;
        }
    }

    size_t acquired = 0;
    try
    {
        for (size_t index = 0; index < enqueued_count; ++index)
        {
            const std::shared_ptr<Entry>& entry = ready_entries[index];
            if (entry->state != Entry::State::Ready)
                continue;
            touch_resident_locked(*entry, entry->has_exact_access);
            entry->has_exact_access = true;
            entry->flags &= ~Entry::Speculative;
            const bool cache_hit = !has_flag(entry->flags, Entry::FirstExactMiss);
            if (cache_hit)
                ++hits;
            entry->flags &= ~Entry::FirstExactMiss;

            ExpertCacheLease& lease = leases[index];
            lease.gate_up = std::shared_ptr<const TensorData>(entry, entry->gate_up.get());
            lease.down = std::shared_ptr<const TensorData>(entry, entry->down.get());
            lease.gate_up_operator = &entry->gate_up_operator;
            lease.down_operator = &entry->down_operator;
            ++acquired;
        }
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
    return acquired;
}

bool ExpertCache::is_ready(const TensorData& gate_up, const TensorData& down, StringView prepared_key) const
{
    if (!is_supported_file_backed_pair(gate_up, down))
        return false;
    std::string generated_key;
    if (prepared_key.empty())
        generated_key = make_pair_key(gate_up, down);
    const StringView key = prepared_key.empty() ? StringView(generated_key) : prepared_key;
    mutex.lock();
    const auto existing = entries.find(key);
    const bool ready_now = existing != entries.end() && existing->second->state == Entry::State::Ready;
    mutex.unlock();
    return ready_now;
}

ExpertCacheStatistics ExpertCache::statistics() const
{
    ExpertCacheStatistics result;
    std::shared_ptr<ExpertVictimCache> victim;
    mutex.lock();
    try
    {
        result.hits = hits;
        result.misses = misses;
        result.evictions = evictions;
        result.bytes_read = bytes_read;
        result.resident_size = resident_size;
        result.queued_reads = queued_reads;
        result.speculative_reads = speculative_reads;
        result.cancelled_speculative_reads = cancelled_speculative_reads;
        result.dropped_speculative_admissions = dropped_speculative_admissions.load();
        result.unused_speculative_reads = unused_speculative_reads;
        result.short_term_reloads = short_term_reloads;
        result.coalesced_read_batches = coalesced_read_batches;
        result.coalesced_experts = coalesced_experts;
        result.coalesced_read_ranges_saved = coalesced_read_ranges_saved;
        result.arc_recent_size = arc_recent_size;
        result.arc_frequent_size = arc_frequent_size;
        result.arc_recent_target_size = arc_recent_target_size;
        result.arc_recent_ghost_size = arc_recent_ghost_size;
        result.arc_frequent_ghost_size = arc_frequent_ghost_size;
        result.arc_recent_ghost_hits = arc_recent_ghost_hits;
        result.arc_frequent_ghost_hits = arc_frequent_ghost_hits;
        result.mapped_ranges = mapped_ranges;
        result.mapped_bytes = mapped_bytes;
        result.num_io_threads = static_cast<uint32_t>(workers.size());
        victim = victim_cache;
    }
    catch (...)
    {
        mutex.unlock();
        throw;
    }
    mutex.unlock();
    reader->populate_statistics(result);
    if (io_mode == ExpertIoMode::Mmap)
        result.adaptive_read_policy = 3;
    else if (io_mode == ExpertIoMode::Direct)
    {
#if defined(_WIN32)
        result.adaptive_read_policy = FileRangeReader::ReadPolicyDirect;
#else
        result.adaptive_read_policy = FileRangeReader::ReadPolicyBuffered;
#endif
    }
    else if (io_mode == ExpertIoMode::Buffered)
        result.adaptive_read_policy = FileRangeReader::ReadPolicyBuffered;
    if (victim)
        result.victim = victim->statistics();
    return result;
}

} // namespace moe
} // namespace ncnn
