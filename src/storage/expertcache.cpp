#include "expertcache.h"
#include "expertresidency.h"
#include "graph/compiledoperator.h"
#include "kernels/bfloat16.h"
#include "kernels/int4.h"
#include "kernels/mxfp4.h"
#include "kernels/qnk.h"
#include "mappedfile.h"
#include "ncnn/moe/compat.h"

#include <cpu.h>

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

static const size_t maximum_batch_size = 8;

// Each range identifies its tensor and the destination rows within it.
struct ExpertRange
{
    WeightSlice src;
    TensorData* tensor;
    uint32_t part;
    bool scale;

    // Record exclusive ends of adjacent reads. Zero indicates an overlap.
    static size_t group(ExpertRange* ranges, size_t count, size_t* ends, uint64_t limit)
    {
        std::sort(ranges, ranges + count, [](const ExpertRange& a, const ExpertRange& b) {
            if (a.src.file->id() != b.src.file->id())
                return a.src.file->id() < b.src.file->id();
            const int order = *a.src.file == *b.src.file ? 0 : a.src.file->string().compare(b.src.file->string());
            return order == 0 ? a.src.offset < b.src.offset : order < 0;
        });
        size_t groups = 0;
        size_t i = 0;
        while (i < count)
        {
            const ExpertRange& first = ranges[i++];
            uint64_t bytes = first.src.size;
            while (i < count && *first.src.file == *ranges[i].src.file)
            {
                const ExpertRange& next = ranges[i];
                if (next.src.offset < first.src.offset + bytes)
                    return 0;
                if (next.src.offset != first.src.offset + bytes || bytes > limit || next.src.size > limit - bytes)
                    break;
                bytes += next.src.size;
                ++i;
            }
            ends[groups++] = i;
        }
        return groups;
    }

    MxFp4ByteBuffer& target() const
    {
        return scale ? tensor->mxfp4_scales : tensor->mxfp4_blocks;
    }

    Result<void> unpack(const uint8_t* data) const
    {
        const WeightStorage& file = *tensor->mxfp4_file_storage;
        const size_t bytes = static_cast<size_t>(src.size);
        if (file.layout == WeightLayout::GgufBlockInterleaved)
        {
            const size_t scales = tensor->shape[1] / 32;
            const size_t step = file.interleave_rows ? 2 : 1;
            const size_t start = part * scales;
            if (!unpack_gguf_mxfp4_rows({data, bytes}, scales, step * scales * 16, step * scales,
                                        {tensor->mxfp4_blocks.data() + start * 16, tensor->mxfp4_blocks.size() - start * 16},
                                        {tensor->mxfp4_scales.data() + start, tensor->mxfp4_scales.size() - start}))
                return Error{ErrorCode::InvalidModel, "cannot unpack GGUF Expert rows"};
            return {};
        }

        uint8_t* dst = target().data();
        if (!file.interleave_rows)
        {
            std::memcpy(dst, data, bytes);
            return {};
        }
        const size_t rows = tensor->shape[0] / 2;
        const size_t stride = bytes / rows;
        for (size_t r = 0; r < rows; ++r)
            std::memcpy(dst + (2 * r + part) * stride, data + r * stride, stride);
        return {};
    }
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

// Scalar reads reuse one event per thread. Concurrent slots need separate events.
static ThreadReadEvent& thread_read_event() noexcept
{
    static thread_local ThreadReadEvent event;
    return event;
}

static const size_t direct_slot_count = 3;

static std::array<ThreadReadEvent, direct_slot_count>& thread_direct_batch_events() noexcept
{
    static thread_local std::array<ThreadReadEvent, direct_slot_count> events;
    return events;
}

#endif

struct ExpertCache::Entry
{
    enum class State : uint8_t
    {
        Queued,
        Loading,
        Ready,
        Failed
    };

    enum Flag : uint32_t
    {
        Speculative = UINT32_C(1) << NCNN_MOE_CACHE_ENTRY_SPECULATIVE_BIT,
        FirstExactMiss = UINT32_C(1) << NCNN_MOE_CACHE_ENTRY_EXACT_MISS_BIT,
        DiscardWhenReady = UINT32_C(1) << NCNN_MOE_CACHE_ENTRY_DISCARD_BIT
    };

    uint64_t stored_size = 0;
    ArcNode* node = nullptr;
    uint32_t residency_group = ExpertCache::invalid_residency_group;
    State state = State::Queued;
    bool has_exact_access = false;
    uint8_t flags = 0;
    // Own the writable storage. Tensor slices may alias it or a read-only map.
    MxFp4ByteBuffer buffer;
    Optional<Error> error;
    ExpertVictimExecutionMetadata victim_execution;
    std::shared_ptr<TensorData> gate_up;
    std::shared_ptr<TensorData> down;
    ResidencyRegistration host_residency{false};
    CompiledOperator gate_up_operator;
    CompiledOperator down_operator;

    // Admission validated every present range and the total byte count.
    size_t collect(ExpertRange* ranges) const
    {
        size_t n = 0;
        for (TensorData* tensor : {gate_up.get(), down.get()})
        {
            const WeightStorage& file = *tensor->mxfp4_file_storage;
            ranges[n++] = {file.blocks(), tensor, 0, false};
            if (file.scales_size)
                ranges[n++] = {file.scales(), tensor, 0, true};
            if (file.secondary_blocks_size)
                ranges[n++] = {file.secondary_blocks(), tensor, 1, false};
            if (file.secondary_scales_size)
                ranges[n++] = {file.secondary_scales(), tensor, 1, true};
        }
        return n;
    }

    // A mixed pair only needs storage for the tensor that must be unpacked.
    Result<void> bind(const TensorData* only = nullptr)
    {
        const uint64_t size = only ? only->element_count() / 32 * 17 : stored_size;
        if (size > std::numeric_limits<size_t>::max())
            return Error{ErrorCode::InvalidModel, "MXFP4 Expert resident size overflows"};

        if (buffer.size() != size)
        {
            buffer.resize(0);
            buffer.resize(static_cast<size_t>(size));
        }
        const auto& owner = buffer.storage;
        uint8_t* dst = owner.get();
        for (TensorData* tensor : {gate_up.get(), down.get()})
        {
            if (only && tensor != only)
                continue;
            const size_t n = static_cast<size_t>(tensor->element_count() / 32);
            tensor->mxfp4_blocks = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(owner, dst), n * 16);
            dst += n * 16;
            tensor->mxfp4_scales = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(owner, dst), n);
            dst += n;
        }
        return {};
    }

    // Format failures on the waiting thread, after dropping the cache lock.
    Error failure() const
    {
        if (!error)
        {
            if (has_flag(flags, DiscardWhenReady))
                return Error{ErrorCode::InternalError, "unused speculative Expert read was discarded"};
            return Error{ErrorCode::InternalError, "speculative Expert read was cancelled"};
        }
        if (error->message.empty())
            return Error{error->code, "Expert worker read failed"};
        return *error;
    }
};

struct ExpertCache::FileRangeReader
{
    struct LoadedRange
    {
        MxFp4ByteBuffer data;
        bool mapped = false;
    };

    friend class ExpertCache;

    static const int32_t ReadPolicyBuffered = 1;
    static const int32_t ReadPolicyDirect = 2;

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
        read_policy.init(ReadPolicyDirect);
#else
        read_policy.init(ReadPolicyBuffered);
#endif
        direct_read_ranges.init(0);
        direct_read_bytes.init(0);
        direct_read_fallbacks.init(0);
        buffered_read_ranges.init(0);
        buffered_read_bytes.init(0);
    }

    struct OpenFile
    {
        WeightFile file;
        Handle handles[2] = {invalid_handle(), invalid_handle()};
    };

    ~FileRangeReader()
    {
        for (const OpenFile& file : files)
            for (Handle handle : file.handles)
                if (handle != invalid_handle())
                    close_handle(handle);
    }

    // A scratch-backed result is consumed before this worker's next read.
    // Only normalized Expert payloads are published to ARC or caller leases.
    Result<LoadedRange> load(WeightSlice src, ExpertIoMode io_mode,
                             MxFp4ByteBuffer* scratch = nullptr, uint64_t scratch_limit = 0, MxFp4ByteBuffer* dst = nullptr)
    {
        const WeightFile& path = *src.file;
        const uint64_t offset = src.offset;
        const uint64_t size = src.size;
        if (size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        {
            return Error{
                ErrorCode::InvalidModel,
                "expert shard range is too large: " + path.string()};
        }
        LoadedRange loaded;
        if (io_mode == ExpertIoMode::Mmap)
        {
            if (MappedFileRange::map_bytes(path.string(), offset, size, loaded.data))
            {
                if (dst) dst->resize(0);
                loaded.mapped = true;
                return loaded;
            }
            io_mode = ExpertIoMode::Auto;
        }
#if defined(_WIN32)
        if (use_direct(io_mode))
        {
            DirectSlot slot;
            if (slot.init(offset, size))
            {
                auto owner = direct_buffer(slot.plan.request_size, scratch, scratch_limit, dst);
                if (owner)
                {
                    slot.data = owner.get();
                    start_direct(slot, path, thread_read_event().handle, io_mode);
                    auto status = finish_direct(slot, path, io_mode, TRUE);
                    if (!status)
                        return status.error();
                    loaded.data = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(owner, slot.data), static_cast<size_t>(size));
                    return loaded;
                }
            }
            fallback(io_mode);
        }
#endif
        // A persistent destination must match exactly. Scratch can be larger.
        MxFp4ByteBuffer* buffer = scratch && size <= scratch_limit ? scratch : dst;
        if (buffer)
        {
            if (dst ? buffer->size() != size : buffer->size() < size)
            {
                buffer->resize(0);
                buffer->resize(static_cast<size_t>(size));
            }
            loaded.data = MxFp4ByteBuffer(buffer->storage, static_cast<size_t>(size));
        }
        else
            loaded.data.resize(static_cast<size_t>(size));
        auto status = read(path, offset, loaded.data);
        if (!status)
            return status.error();
        return loaded;
    }

    void populate_statistics(ExpertCacheStatistics& result) const noexcept
    {
        result.direct_read_ranges = direct_read_ranges.load();
        result.direct_read_bytes = direct_read_bytes.load();
        result.direct_read_fallbacks = direct_read_fallbacks.load();
        result.buffered_read_ranges = buffered_read_ranges.load();
        result.buffered_read_bytes = buffered_read_bytes.load();
        result.adaptive_read_policy = static_cast<uint32_t>(read_policy.load());
    }

    bool use_direct(ExpertIoMode mode) const noexcept
    {
#if defined(_WIN32)
        return mode == ExpertIoMode::Direct
               || (mode == ExpertIoMode::Auto && read_policy.load() == ReadPolicyDirect);
#else
        (void)mode;
        return false;
#endif
    }

#if defined(_WIN32)
    static const uint64_t direct_alignment = 64 * 1024;

    void fallback(ExpertIoMode mode) noexcept
    {
        direct_read_fallbacks.fetch_add(1);
        if (mode == ExpertIoMode::Auto)
            read_policy.store(ReadPolicyBuffered);
    }

    struct DirectSlot
    {
        FileReadRange plan;
        OVERLAPPED operation{};
        HANDLE handle = nullptr;
        uint8_t* data;

        bool init(uint64_t offset, uint64_t size) noexcept
        {
            return plan.init(offset, size, direct_alignment, direct_alignment)
                   && plan.request_size <= std::numeric_limits<DWORD>::max();
        }
    };

    std::shared_ptr<uint8_t> direct_buffer(uint64_t bytes, MxFp4ByteBuffer* scratch, uint64_t limit, MxFp4ByteBuffer* dst)
    {
        const size_t size = static_cast<size_t>(bytes);
        MxFp4ByteBuffer* buffer = scratch && bytes <= limit ? scratch : dst;
        if (buffer)
        {
            const bool fits = dst ? buffer->size() == size : buffer->size() >= size;
            if (fits && reinterpret_cast<uintptr_t>(buffer->data()) % direct_alignment == 0)
                return buffer->storage;
            buffer->resize(0);
        }

        uint8_t* data = static_cast<uint8_t*>(VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!data)
            return {};
        std::shared_ptr<uint8_t> owner(data, [](uint8_t* ptr) { VirtualFree(ptr, 0, MEM_RELEASE); });
        if (buffer)
            *buffer = MxFp4ByteBuffer(owner, size);
        return owner;
    }

    // A non-null handle identifies an outstanding request, including synchronous
    // completions whose byte count has not been checked yet.
    bool start_direct(DirectSlot& slot, const WeightFile& path, HANDLE event, ExpertIoMode mode)
    {
        const HANDLE handle = handle_for(path, true);
        slot.operation.Offset = static_cast<DWORD>(slot.plan.aligned_offset);
        slot.operation.OffsetHigh = static_cast<DWORD>(slot.plan.aligned_offset >> 32);
        slot.operation.hEvent = event;
        if (handle == INVALID_HANDLE_VALUE || !event || !ResetEvent(event)
            || (!ReadFile(handle, slot.data, static_cast<DWORD>(slot.plan.request_size), nullptr, &slot.operation)
                && GetLastError() != ERROR_IO_PENDING))
        {
            fallback(mode);
            return false;
        }
        slot.handle = handle;
        return true;
    }

    bool complete_direct(DirectSlot& slot, BOOL wait) noexcept
    {
        DWORD bytes = 0;
        const BOOL ok = GetOverlappedResult(slot.handle, &slot.operation, &bytes, wait);
        if (!ok && !wait && GetLastError() == ERROR_IO_INCOMPLETE)
            return false;

        slot.handle = nullptr;
        if (!ok || bytes < slot.plan.required_size())
            return false;
        slot.data += static_cast<size_t>(slot.plan.prefix_size);
        direct_read_ranges.fetch_add(1);
        direct_read_bytes.fetch_add(slot.plan.payload_size);
        return true;
    }

    Result<void> finish_direct(DirectSlot& slot, const WeightFile& path, ExpertIoMode mode, BOOL wait)
    {
        if (slot.handle)
        {
            if (complete_direct(slot, wait) || slot.handle)
                return {};
            fallback(mode);
        }

        // Retry inside this slot only. Other requests may still own the rest
        // of the allocation.
        const uint64_t offset = slot.plan.aligned_offset + slot.plan.prefix_size;
        return read(path, offset, Span<uint8_t>(slot.data, static_cast<size_t>(slot.plan.payload_size)));
    }

    // Cancellation must not trigger a buffered retry or change the Auto policy.
    void drain_direct_slots(DirectSlot* slots, size_t count) noexcept
    {
        for (size_t i = 0; i < count; ++i)
        {
            if (slots[i].handle)
                CancelIoEx(slots[i].handle, &slots[i].operation);
        }
        for (size_t i = 0; i < count; ++i)
        {
            if (slots[i].handle)
                complete_direct(slots[i], TRUE);
        }
    }

    Result<void> load_direct_batch(DirectSlot* slots, const ExpertRange* ranges, DWORD count,
                                   ExpertIoMode mode, const std::shared_ptr<uint8_t>* owner)
    {
        auto& events = thread_direct_batch_events();
        HANDLE waiting[direct_slot_count];
        DWORD order[direct_slot_count];
        DWORD started = 0;
        DWORD retry = count;
        for (DWORD i = 0; i < count; ++i)
        {
            // Submit all available slots before retrying failures. A change
            // in Auto policy only affects requests not yet submitted.
            if (use_direct(mode) && start_direct(slots[i], *ranges[i].src.file, events[i].handle, mode))
            {
                waiting[started] = events[i].handle;
                order[started++] = i;
            }
            else
                order[--retry] = i;
        }

        // Buffered retries occupy the tail. Keep pending events packed at
        // the front so each completion removes just one wait entry.
        DWORD remaining = count;
        while (remaining)
        {
            DWORD selected = remaining - 1;
            if (remaining <= started && count > 1)
            {
                selected = WaitForMultipleObjects(remaining, waiting, FALSE, INFINITE) - WAIT_OBJECT_0;
                if (selected >= remaining)
                    return Error{ErrorCode::IoError, "cannot wait for pipelined Direct Expert reads"};
            }

            const DWORD i = order[selected];
            DirectSlot& slot = slots[i];
            const ExpertRange& range = ranges[i];
            auto status = finish_direct(slot, *range.src.file, mode, count == 1);
            if (!status)
                return status;
            if (slot.handle)
                continue;

            if (owner)
                range.target() = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(*owner, slot.data), static_cast<size_t>(range.src.size));
            else
            {
                status = range.unpack(slot.data);
                if (!status)
                    return status;
            }
            --remaining;
            if (selected != remaining)
            {
                waiting[selected] = waiting[remaining];
                order[selected] = order[remaining];
            }
        }
        return {};
    }

    // Ordinary blocks and scales share one allocation for up to four ranges.
    // Scratch is only needed for the three requests that can run concurrently.
    Result<size_t> load_direct_ranges(Span<const ExpertRange> ranges, ExpertIoMode mode,
                                      MxFp4ByteBuffer* scratch, uint64_t limit, MxFp4ByteBuffer* dst)
    {
        static const size_t plain_ranges = 4;
        DirectSlot slots[plain_ranges];
        const size_t capacity = std::min(ranges.size(), scratch ? direct_slot_count : plain_ranges);
        size_t count = 0;
        uint64_t bytes = 0;
        for (; count < capacity; ++count)
        {
            DirectSlot& slot = slots[count];
            if (!slot.init(ranges[count].src.offset, ranges[count].src.size) || slot.plan.request_size > limit - bytes)
                break;
            bytes += slot.plan.request_size;
        }
        if (count < 2)
            return size_t{0};

        auto owner = direct_buffer(bytes, scratch, limit, dst);
        if (!owner)
            return size_t{0};
        uint8_t* data = owner.get();
        for (size_t i = 0; i < count; ++i)
        {
            slots[i].data = data;
            data += static_cast<size_t>(slots[i].plan.request_size);
        }

        try
        {
            for (size_t i = 0; i < count; i += direct_slot_count)
            {
                const DWORD n = static_cast<DWORD>(std::min(count - i, direct_slot_count));
                auto status = load_direct_batch(slots + i, ranges.data() + i, n, mode, scratch ? nullptr : &owner);
                if (!status)
                {
                    drain_direct_slots(slots, count);
                    return status.error();
                }
            }
        }
        catch (...)
        {
            drain_direct_slots(slots, count);
            throw;
        }
        return count;
    }
#endif

    Result<void> read(const WeightFile& path, uint64_t offset, MxFp4ByteBuffer& destination)
    {
        return read(path, offset, Span<uint8_t>(destination.data(), destination.size()));
    }

    Result<void> read(const WeightFile& path, uint64_t offset, Span<uint8_t> destination)
    {
#if defined(_WIN32)
        const HANDLE read_event = thread_read_event().handle;
        if (read_event == nullptr)
        {
            return Error{
                ErrorCode::IoError,
                "cannot create expert shard read event: " + path.string()};
        }
#endif
        const Handle handle = handle_for(path);
        if (handle == invalid_handle())
            return Error{ErrorCode::IoError, "cannot open expert shard: " + path.string()};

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
                return Error{ErrorCode::IoError, "cannot reset expert shard read event: " + path.string()};

            DWORD read_bytes = 0;
            const BOOL started = ReadFile(handle, destination.data() + completed, request, nullptr, &operation);
            const DWORD start_error = started ? ERROR_SUCCESS : GetLastError();
            if (!started && start_error != ERROR_IO_PENDING)
            {
                return Error{
                    ErrorCode::IoError,
                    "cannot read expert shard range: " + path.string()};
            }
            if (!GetOverlappedResult(handle, &operation, &read_bytes, TRUE))
            {
                return Error{
                    ErrorCode::IoError,
                    "cannot complete expert shard range: " + path.string()};
            }
            if (read_bytes == 0)
                return Error{ErrorCode::IoError, "expert shard range is truncated: " + path.string()};
            completed += read_bytes;
#else
            const size_t remaining = destination.size() - completed;
            const size_t request = std::min<size_t>(remaining, static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
            const uint64_t current_offset = offset + completed;
            if (current_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()))
            {
                return Error{ErrorCode::InvalidModel, "expert file offset is too large: " + path.string()};
            }
            const ssize_t read_bytes = pread(handle, destination.data() + completed, request, static_cast<off_t>(current_offset));
            if (read_bytes < 0)
            {
                if (errno == EINTR)
                    continue;
                return Error{
                    ErrorCode::IoError,
                    "cannot read expert shard range: " + path.string() + ": " + std::strerror(errno)};
            }
            if (read_bytes == 0)
                return Error{ErrorCode::IoError, "expert shard range is truncated: " + path.string()};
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
    Result<void> read_scatter(const WeightFile& path,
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
            return Error{ErrorCode::InvalidModel, "invalid coalesced Expert file range: " + path.string()};
        }

        uint64_t destination_size = 0;
        for (const iovec& destination : destinations)
        {
            if (!destination.iov_base
                || destination.iov_len == 0
                || destination.iov_len > std::numeric_limits<uint64_t>::max() - destination_size)
            {
                return Error{ErrorCode::InvalidModel, "invalid coalesced Expert destination: " + path.string()};
            }
            destination_size += destination.iov_len;
        }
        if (destination_size != size)
            return Error{ErrorCode::InvalidModel, "coalesced Expert destination size does not match file range: " + path.string()};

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

        const Handle handle = handle_for(path);
        if (handle == invalid_handle())
            return Error{ErrorCode::IoError, "cannot open expert shard: " + path.string()};
        size_t first_destination = 0;
        size_t completed = 0;
        while (completed < static_cast<size_t>(size))
        {
            if (first_destination == destinations.size())
                return Error{ErrorCode::InvalidModel, "coalesced Expert destinations ended early: " + path.string()};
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
                    "cannot read coalesced Expert shard range: " + path.string() + ": " + std::strerror(errno)};
            }
            if (read_bytes == 0)
                return Error{ErrorCode::IoError, "coalesced Expert shard range is truncated: " + path.string()};

            size_t remaining = static_cast<size_t>(read_bytes);
            if (remaining > static_cast<size_t>(size) - completed)
                return Error{ErrorCode::IoError, "coalesced Expert read exceeded its file range: " + path.string()};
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

    // Standalone adapters have no archive index. Distinct archives may also
    // supply the same ordinal to one cache.
    size_t file_slot(const WeightFile& path)
    {
        const size_t id = path.id();
        // Limit sparse ordinals from custom sources to a small initial table.
        if (id != UINT32_MAX && (id < files.size() || id - files.size() < 256))
        {
            if (id >= files.size())
                files.resize(id + 1);
            if (files[id].file.empty() || files[id].file == path)
                return id;
        }
        for (size_t i = 0; i < files.size(); ++i)
            if (files[i].file == path)
                return i;
        files.emplace_back();
        return files.size() - 1;
    }

    Handle handle_for(const WeightFile& path, bool direct = false)
    {
        handle_mutex.lock();
        size_t slot;
        try
        {
            slot = file_slot(path);
            if (files[slot].file.empty())
                files[slot].file = path;
        }
        catch (...)
        {
            handle_mutex.unlock();
            throw;
        }
        const Handle cached = files[slot].handles[direct];
        handle_mutex.unlock();
        if (cached != invalid_handle())
            return cached;

#if defined(_WIN32)
        const std::wstring native_path = static_cast<const FilePath&>(path).wstring();
        const Handle handle = CreateFileW(native_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                          nullptr, OPEN_EXISTING,
                                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED
                                              | (direct ? FILE_FLAG_NO_BUFFERING : 0),
                                          nullptr);
#else
        const Handle handle = open(path.string().c_str(), O_RDONLY);
#endif
        if (handle == invalid_handle())
            return handle;

#if defined(__APPLE__) && defined(F_NOCACHE)
        (void)fcntl(handle, F_NOCACHE, 1);
#endif
        handle_mutex.lock();
        Handle& stored = files[slot].handles[direct];
        if (stored == invalid_handle())
            stored = handle;
        else
            close_handle(handle);
        const Handle result = stored;
        handle_mutex.unlock();
        return result;
    }

    // Return the bytes mapped for this read. Plain ranges share the backing
    // storage. Unpacked weights never keep a view of temporary input.
    Result<size_t> load_group(Span<const ExpertRange> ranges, ExpertIoMode mode,
                              MxFp4ByteBuffer* scratch, uint64_t limit, MxFp4ByteBuffer* dst = nullptr)
    {
        const ExpertRange& first = ranges.front();
        const ExpertRange& last = ranges.back();
        const uint64_t size = last.src.offset + last.src.size - first.src.offset;
        const auto unpack = [&](const uint8_t* src, size_t mapped) -> Result<size_t> {
            for (const ExpertRange& range : ranges)
            {
                auto status = range.unpack(src);
                if (!status)
                    return status.error();
                src += static_cast<size_t>(range.src.size);
            }
            return mapped;
        };

        if (scratch && mode == ExpertIoMode::Mmap)
        {
            MappedFileRange::View view;
            const uint8_t* data = view.map(first.src.file->string(), first.src.offset, size);
            if (data)
                return unpack(data, static_cast<size_t>(size));
            mode = ExpertIoMode::Auto;
        }

        auto loaded = load({first.src.file, first.src.offset, size}, mode, scratch, limit, dst);
        if (!loaded)
            return loaded.error();
        MxFp4ByteBuffer& data = loaded.value().data;
        if (scratch)
            return unpack(data.data(), 0);

        if (ranges.size() == 1)
            first.target() = std::move(data);
        else
        {
            for (const ExpertRange& range : ranges)
            {
                uint8_t* ptr = data.data() + static_cast<size_t>(range.src.offset - first.src.offset);
                range.target() = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(data.storage, ptr), static_cast<size_t>(range.src.size));
            }
        }
        return loaded.value().mapped ? static_cast<size_t>(size) : 0;
    }

    Result<void> load_ranges(Span<const ExpertRange> ranges, ExpertIoMode mode,
                             MxFp4ByteBuffer* scratch, uint64_t limit,
                             uint64_t& mapped_ranges, uint64_t& mapped_bytes, MxFp4ByteBuffer* dst = nullptr)
    {
        // The first read consumes the destination. Later reads own separate slices.
        while (!ranges.empty())
        {
#if defined(_WIN32)
            if (ranges.size() > 1 && use_direct(mode))
            {
                auto consumed = load_direct_ranges(ranges, mode, scratch, limit, dst);
                if (!consumed)
                    return consumed.error();
                if (consumed.value())
                {
                    dst = nullptr;
                    ranges = ranges.subspan(consumed.value());
                    continue;
                }
            }
#endif
            auto mapped = load_group(ranges.first(1), mode, scratch, limit, dst);
            dst = nullptr;
            if (!mapped)
                return mapped.error();
            mapped_ranges += mapped.value() != 0;
            mapped_bytes += mapped.value();
            ranges = ranges.subspan(1);
        }
        return {};
    }

    Mutex handle_mutex;
    std::vector<OpenFile> files;
    AtomicInt32 read_policy;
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
      buckets(16, nullptr),
      residency_group_sizes(num_residency_groups, 0),
      reader(std::unique_ptr<FileRangeReader>(new FileRangeReader())),
      victim_cache(std::move(_victim_cache)),
      io_mode(_io_mode),
      flags(_flags),
      reserve_cpu_packed_weights(_reserve_cpu_packed_weights)
{
    dropped_speculative_admissions.init(0);
    // Initialize ncnn CPU detection before workers enter noexcept unpack kernels.
    static const int cpu_count = ncnn::get_cpu_count();
    if (num_io_threads == 0)
        num_io_threads = static_cast<uint32_t>(std::max(1, std::min(4, cpu_count)));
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
        for (ArcList* list : {&arc_recent, &arc_frequent})
        {
            for (ArcNode& node : *list)
            {
                Entry& entry = *node.entry;
                if (residency_coordinator && entry.state == Entry::State::Ready)
                    entry.host_residency.bind(*residency_coordinator, node.key);
                else
                    entry.host_residency.reset();
            }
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
        for (ArcList* list : {&arc_recent, &arc_frequent})
        {
            for (auto it = list->begin(); it != list->end();)
            {
                ArcNode& node = *it++;
                Entry& entry = *node.entry;
                if (entry.residency_group != residency_group || !has_flag(entry.flags, Entry::Speculative))
                    continue;
                if (std::find(demanded_keys.begin(), demanded_keys.end(), node.key) != demanded_keys.end())
                    continue;
                if (entry.state == Entry::State::Loading)
                {
                    entry.flags |= Entry::DiscardWhenReady;
                    continue;
                }
                if (entry.state == Entry::State::Queued)
                {
                    entry.state = Entry::State::Failed;
                    ++cancelled_speculative_reads;
                }
                else if (entry.state == Entry::State::Ready)
                {
                    ++unused_speculative_reads;
                }
                remove_resident_locked(node, false);
            }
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

static bool is_bf16_file_source(const TensorData& tensor) noexcept
{
    return is_mapped_bf16(tensor) || is_deferred_f32_bf16(tensor);
}

bool ExpertCache::is_file_backed_pair(const TensorData& gate_up, const TensorData& down) noexcept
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

std::string ExpertCache::make_pair_key(const TensorData& gate_up, const TensorData& down)
{
    if (gate_up.pair_id != invalid_tensor_handle && gate_up.pair_id == down.pair_id)
        return std::string(reinterpret_cast<const char*>(&gate_up.pair_id), sizeof(gate_up.pair_id));

    std::string key;
    const auto range = [&](WeightSlice src) {
        key.append(src.file->string()).append(":").append(std::to_string(src.offset)).append(":").append(std::to_string(src.size));
    };
    const auto block = [&](WeightSlice src) {
        key.append(std::to_string(src.file->string().size())).append(":");
        range(src);
        key += '|';
    };
    const auto mapped = [&](const TensorData& tensor) {
        key.append(std::to_string(reinterpret_cast<uintptr_t>(tensor.mapped_data.get())));
        key.append(":").append(std::to_string(tensor.mapped_size));
    };

    const bool bf16 = is_deferred_f32_bf16(gate_up) || is_deferred_f32_bf16(down);
    const bool qnk = is_qnk_dtype(gate_up.dtype) || is_qnk_dtype(down.dtype);
    const bool memory = is_mapped_bf16(gate_up) && is_mapped_bf16(down);
    {
        size_t bytes = memory || bf16 ? 64 : (qnk ? 160 : 112);
        size_t columns = 0;
        for (const TensorData* tensor : {&gate_up, &down})
        {
            if (tensor->mxfp4_file_storage)
            {
                const auto& file = *tensor->mxfp4_file_storage;
                bytes += file.blocks_path.string().size() + file.secondary_blocks_path.string().size();
                bytes += file.scales_path.string().size() + file.secondary_scales_path.string().size();
            }
            columns += tensor->input_column_indices.size() * sizeof(uint32_t);
        }
        key.reserve(bytes + columns);
    }

    if (memory)
    {
        key += "bf16:";
        mapped(gate_up);
        key += '|';
        mapped(down);
        return key;
    }

    if (bf16 || qnk)
    {
        key += bf16 ? "bf16f32:" : "qnk:";
        for (const TensorData* tensor : {&gate_up, &down})
        {
            if (bf16)
            {
                if (is_deferred_f32_bf16(*tensor))
                {
                    const auto& file = *tensor->mxfp4_file_storage;
                    block(file.blocks());
                }
                else if (is_mapped_bf16(*tensor))
                {
                    mapped(*tensor);
                    key += '|';
                }
                else
                    key += "no-file|";
                continue;
            }

            key.append(std::to_string(static_cast<uint32_t>(tensor->dtype))).append(":");
            for (uint32_t dimension : tensor->shape)
                key.append(std::to_string(dimension)).append(",");
            key += tensor->qnk_interleave_rows ? ":interleaved:" : ":packed:";
            const auto& columns = tensor->input_column_indices;
            key.append(std::to_string(columns.size())).append(":");
            if (!columns.empty())
                key.append(reinterpret_cast<const char*>(columns.data()), columns.size() * sizeof(uint32_t)).append(":");
            if (!tensor->mxfp4_file_storage)
            {
                key += "no-file|";
                continue;
            }
            const auto& file = *tensor->mxfp4_file_storage;
            key.append(std::to_string(static_cast<uint32_t>(file.layout))).append(":");
            block(file.blocks());
            block(file.secondary_blocks());
        }
        return key;
    }

    const WeightStorage& gate = *gate_up.mxfp4_file_storage;
    const WeightStorage& projection = *down.mxfp4_file_storage;
    range(gate.blocks());
    key += ':';
    range(gate.scales());
    key += ':';
    range(gate.secondary_blocks());
    key += ':';
    range(gate.secondary_scales());
    key += '|';
    range(projection.blocks());
    key += ':';
    range(projection.scales());
    if (gate.layout != WeightLayout::Separate || projection.layout != WeightLayout::Separate)
    {
        key.append("|layout:").append(std::to_string(static_cast<uint32_t>(gate.layout)));
        key.append(":").append(std::to_string(static_cast<uint32_t>(projection.layout)));
    }
    return key;
}

Result<void> ExpertCache::load_tensor(TensorData& tensor, uint64_t& mapped_range_count, uint64_t& mapped_size)
{
    if (is_deferred_f32_bf16(tensor))
    {
        const WeightStorage& file = *tensor.mxfp4_file_storage;
        auto range = reader->load(file.blocks(), io_mode);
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
        const size_t count = static_cast<size_t>(tensor.element_count());
        tensor.bfloat16_data.resize(count);
        // Runs inside ExpertCache worker threads; avoid nested OpenMP contention.
        const Bf16Status st = f32_bytes_to_bf16_checked(tensor.bfloat16_data.data(),
                                                        raw_ptr, count, false);
        if (st == Bf16Status::NonFinite)
            return Error{ErrorCode::InvalidModel, "non-finite floating-point expert tensor"};
        if (st == Bf16Status::Overflow)
            return Error{ErrorCode::InvalidModel, "floating-point expert tensor overflows BF16"};
        return {};
    }
    if (is_mapped_bf16(tensor))
    {
        if (io_mode == ExpertIoMode::Mmap)
        {
            // The tensor is a slice of a mapped Expert bank.  Give the OS the
            // exact slice range while this cache worker is waiting for it so
            // CPU execution can overlap page staging with other admissions.
            prefetch_mapped_memory(tensor.mapped_data.get(),
                                   tensor.mapped_size);
            ++mapped_range_count;
            mapped_size += tensor.mapped_size;
        }
        else
        {
            if (tensor.bfloat16_data.empty())
            {
                const Span<const uint16_t> values = tensor.bfloat16_values();
                tensor.bfloat16_data.assign(values.begin(), values.end());
            }
            tensor.mapped_data.reset();
            tensor.mapped_size = 0;
        }
        return {};
    }
    if (is_qnk_dtype(tensor.dtype))
    {
        if (!tensor.mxfp4_file_storage)
            return Error{ErrorCode::InvalidArgument, "Expert tensor is not file-backed"};
        const WeightStorage& file = *tensor.mxfp4_file_storage;
        const uint64_t size = qnk_storage_bytes(tensor.dtype, tensor.shape[0], tensor.shape[1]);
        if (!size || size > SIZE_MAX || file.blocks_size > size || file.secondary_blocks_size != size - file.blocks_size)
            return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K matrix size"};
        if (!file.secondary_blocks_size && io_mode != ExpertIoMode::Buffered)
        {
            auto range = reader->load(file.blocks(), io_mode);
            if (!range)
                return range.error();
            if (range.value().mapped)
            {
                ++mapped_range_count;
                mapped_size += file.blocks_size;
            }
            tensor.mapped_data = range.value().data.storage;
            tensor.mapped_size = range.value().data.size();
            return {};
        }

        // Read directly into the native layout. A matching retired tensor
        // already owns the full span, so resize leaves its bytes untouched.
        tensor.quantized_data.resize(static_cast<size_t>(size));
        const Span<uint8_t> dst(tensor.quantized_data);
        const size_t first = static_cast<size_t>(file.blocks_size);
        auto status = reader->read(file.blocks_path, file.blocks_offset, dst.first(first));
        if (!status || first == dst.size())
            return status;
        return reader->read(file.secondary_blocks_path, file.secondary_blocks_offset, dst.subspan(first));
    }
    return Error{ErrorCode::InvalidArgument, "unsupported file-backed Expert tensor"};
}

Result<void> ExpertCache::load_pair(Entry& entry, uint64_t& mapped_ranges, uint64_t& mapped_bytes)
{
    TensorData& gate = *entry.gate_up;
    TensorData& down = *entry.down;
    if (gate.dtype != DType::MxFp4)
    {
        auto status = load_tensor(gate, mapped_ranges, mapped_bytes);
        if (!status)
            return status;
        return load_tensor(down, mapped_ranges, mapped_bytes);
    }

    ExpertRange ranges[8];
    const size_t count = entry.collect(ranges);
    const WeightStorage& g = *gate.mxfp4_file_storage;
    const WeightStorage& d = *down.mxfp4_file_storage;
    const bool pack_gate = g.interleave_rows || g.layout == WeightLayout::GgufBlockInterleaved;
    const bool pack_down = d.interleave_rows || d.layout == WeightLayout::GgufBlockInterleaved;

    // The ordinary four slices can share a single read. Interleaved Gate/Up
    // can also use partial groups since its rows already need unpacking.
    if (!pack_down && g.layout == WeightLayout::Separate)
    {
        const bool same_file = std::all_of(ranges + 1, ranges + count, [&](const ExpertRange& range) {
            return *ranges[0].src.file == *range.src.file;
        });
        size_t ends[6];
        const size_t groups = same_file ? ExpertRange::group(ranges, count, ends, UINT64_MAX) : count;
        if (!groups && pack_gate)
            return Error{ErrorCode::InvalidModel, "overlapping interleaved file-backed MXFP4 tensor ranges"};
        if (groups == 1 || (pack_gate && groups < count))
        {
            if (pack_gate)
            {
                auto status = entry.bind();
                if (!status)
                    return status;
            }
            MxFp4ByteBuffer scratch;
            size_t begin = 0;
            for (size_t i = 0; i < groups; ++i)
            {
                auto mapped = reader->load_group({ranges + begin, ends[i] - begin}, io_mode,
                                                 pack_gate ? &scratch : nullptr, UINT64_MAX, pack_gate ? nullptr : &entry.buffer);
                if (!mapped)
                    return mapped.error();
                mapped_ranges += mapped.value() != 0;
                mapped_bytes += mapped.value();
                begin = ends[i];
            }
            return {};
        }
        if (pack_gate && same_file)
        {
            // Restore tensor order for independent reads after sorting by offset.
            entry.collect(ranges);
        }
    }

    if (!pack_gate && !pack_down)
    {
        if (io_mode == ExpertIoMode::Mmap)
        {
            std::array<MappedFileRange::Slice, 4> slices;
            for (size_t i = 0; i < slices.size(); ++i)
                slices[i] = {&ranges[i].src.file->string(), ranges[i].src.offset, ranges[i].src.size, &ranges[i].target()};
            if (MappedFileRange::map_slices(slices))
            {
                entry.buffer.resize(0);
                mapped_ranges += count;
                mapped_bytes += entry.stored_size;
                return {};
            }
        }
        else if (!reader->use_direct(io_mode))
        {
            auto status = entry.bind();
            if (!status)
                return status;
            for (size_t i = 0; i < count; ++i)
            {
                status = reader->read(*ranges[i].src.file, ranges[i].src.offset, ranges[i].target());
                if (!status)
                    return status;
            }
            return {};
        }
        return reader->load_ranges({ranges, count}, io_mode, nullptr, SIZE_MAX, mapped_ranges, mapped_bytes, &entry.buffer);
    }

    const bool both = pack_gate && pack_down;
    const TensorData* packed = pack_gate ? &gate : &down;
    auto status = entry.bind(both ? nullptr : packed);
    if (!status)
        return status;
    static thread_local MxFp4ByteBuffer scratch;
    const uint64_t limit = std::min<uint64_t>(16 * 1024 * 1024, cache_size / workers.size());
    if (both)
        return reader->load_ranges({ranges, count}, io_mode, &scratch, limit, mapped_ranges, mapped_bytes);

    // In a mixed pair the plain matrix has exactly two ranges, blocks and scales.
    const size_t split = pack_gate ? count - 2 : 2;
    status = reader->load_ranges({ranges, split}, io_mode, pack_gate ? &scratch : nullptr,
                                 limit, mapped_ranges, mapped_bytes);
    if (!status)
        return status;
    return reader->load_ranges({ranges + split, count - split}, io_mode, pack_down ? &scratch : nullptr,
                               limit, mapped_ranges, mapped_bytes);
}

// Return the number of reads saved, or zero to load each pair separately.
Result<size_t> ExpertCache::load_coalesced_pairs(Span<Entry*> batch)
{
    static const uint64_t maximum_cluster_size = UINT64_C(64) * 1024 * 1024;
    // Gate and Up can each have blocks and scales. Down has at most two ranges.
    static const size_t max_ranges = maximum_batch_size * 6;
    ExpertRange ranges[max_ranges];
    size_t ends[max_ranges];
#if !defined(_WIN32) && (!defined(__APPLE__) || __MAC_OS_X_VERSION_MIN_REQUIRED >= 110000)
    bool scatter = true;
#endif
    size_t count = 0;
    size_t independent = 0;
    for (Entry* entry : batch)
    {
        if (entry->down->mxfp4_file_storage->interleave_rows)
            return Error{ErrorCode::InvalidModel, "coalesced Expert read does not support an interleaved Down tensor"};

#if !defined(_WIN32) && (!defined(__APPLE__) || __MAC_OS_X_VERSION_MIN_REQUIRED >= 110000)
        const WeightStorage& gate = *entry->gate_up->mxfp4_file_storage;
        scatter = scatter && !gate.interleave_rows && gate.layout == WeightLayout::Separate
                  && entry->down->mxfp4_file_storage->layout == WeightLayout::Separate;
#endif
        const size_t n = entry->collect(ranges + count);
        independent += ExpertRange::group(ranges + count, n, ends, maximum_cluster_size);
        count += n;
    }
    const size_t clusters = ExpertRange::group(ranges, count, ends, maximum_cluster_size);
    if (!clusters)
        return Error{ErrorCode::InvalidModel, "overlapping coalesced Expert file ranges"};
    if (clusters >= independent)
        return size_t{0};

    for (Entry* entry : batch)
    {
        auto status = entry->bind();
        if (!status)
            return status.error();
    }

    MxFp4ByteBuffer scratch;
    size_t begin = 0;
    for (size_t i = 0; i < clusters; ++i)
    {
        const Span<const ExpertRange> group(ranges + begin, ends[i] - begin);
        begin = ends[i];
#if !defined(_WIN32) && (!defined(__APPLE__) || __MAC_OS_X_VERSION_MIN_REQUIRED >= 110000)
        if (scatter)
        {
            iovec destinations[max_ranges];
            size_t n = 0;
            uint64_t size = 0;
            for (const ExpertRange& range : group)
            {
                MxFp4ByteBuffer& dst = range.target();
                destinations[n++] = {dst.data(), dst.size()};
                size += dst.size();
            }
            auto status = reader->read_scatter(*group.front().src.file, group.front().src.offset, size, {destinations, n});
            if (!status)
                return status.error();
            continue;
        }
#endif
        auto status = reader->load_group(group, io_mode, &scratch, UINT64_MAX);
        if (!status)
            return status;
    }
    return independent - clusters;
}

ExpertCache::ArcNode* ExpertCache::find_locked(StringView key, bool ghost) const
{
    // A speculative read may coexist with the previous ghost for the same key.
    const size_t slot = StringViewHash()(key) & (buckets.size() - 1);
    for (ArcNode* node = buckets[slot]; node; node = node->next)
    {
        if ((!node->entry) == ghost && StringView(node->key) == key)
            return node;
    }
    return nullptr;
}

void ExpertCache::insert_resident_locked(const std::shared_ptr<Entry>& entry, StringView key, uint64_t size, bool frequent)
{
    const size_t count = arc_recent.size() + arc_frequent.size() + arc_recent_ghost.size() + arc_frequent_ghost.size();
    if (count == buckets.size())
    {
        std::vector<ArcNode*> larger(count * 2, nullptr);
        for (ArcList* list : {&arc_recent, &arc_frequent, &arc_recent_ghost, &arc_frequent_ghost})
        {
            for (ArcNode& node : *list)
            {
                ArcNode*& head = larger[StringViewHash()(node.key) & (larger.size() - 1)];
                node.next = head;
                head = &node;
            }
        }
        buckets.swap(larger);
    }

    ArcList& list = frequent ? arc_frequent : arc_recent;
    if (arc_spare.empty())
        arc_spare.emplace_back();

    // Publish only after the key and worker queue have both been allocated.
    ArcNode& node = arc_spare.front();
    node.key.assign(key.data(), key.size());
    const bool speculative = has_flag(entry->flags, Entry::Speculative);
    (speculative ? low_priority : high_priority).push_back(entry);
    list.splice(list.end(), arc_spare);
    node.position = std::prev(list.end());
    node.entry = entry;
    node.size = size;
    node.frequent = frequent;
    entry->node = &node;
    ArcNode*& head = buckets[StringViewHash()(key) & (buckets.size() - 1)];
    node.next = head;
    head = &node;
    ++queued_reads;
    ++(speculative ? speculative_reads : misses);
    (frequent ? arc_frequent_size : arc_recent_size) += size;
    resident_size += size;
    if (entry->residency_group < residency_group_sizes.size())
        residency_group_sizes[entry->residency_group] += size;
}

void ExpertCache::touch_resident_locked(Entry& entry, bool repeated)
{
    // A cancelled prefetch can still have a pending caller.
    if (!entry.node)
        return;
    const auto pos = entry.node->position;
    ArcList& list = pos->frequent ? arc_frequent : arc_recent;
    if (!pos->frequent && repeated)
    {
        arc_recent_size -= pos->size;
        arc_frequent_size += pos->size;
        pos->frequent = true;
    }
    ArcList& target = pos->frequent ? arc_frequent : arc_recent;
    target.splice(target.end(), list, pos);
}

void ExpertCache::erase_locked(ArcNode& node, ArcList& list)
{
    ArcNode** link = &buckets[StringViewHash()(node.key) & (buckets.size() - 1)];
    while (*link != &node)
        link = &(*link)->next;
    *link = node.next;
    if (!node.entry)
        (node.frequent ? arc_frequent_ghost_size : arc_recent_ghost_size) -= node.size;
    node.entry.reset();
    if (arc_spare.empty())
        arc_spare.splice(arc_spare.end(), list, node.position);
    else
        list.erase(node.position);
}

void ExpertCache::remove_resident_locked(ArcNode& node, bool add_ghost)
{
    Entry& entry = *node.entry;
    entry.host_residency.reset();
    entry.node = nullptr;
    (node.frequent ? arc_frequent_size : arc_recent_size) -= node.size;
    resident_size -= node.size;
    if (entry.residency_group < residency_group_sizes.size())
        residency_group_sizes[entry.residency_group] -= node.size;

    ArcList& list = node.frequent ? arc_frequent : arc_recent;
    if (!add_ghost)
    {
        erase_locked(node, list);
        return;
    }

    if (ArcNode* old = find_locked(node.key, true))
        erase_locked(*old, old->frequent ? arc_frequent_ghost : arc_recent_ghost);
    node.entry.reset();
    ArcList& history = node.frequent ? arc_frequent_ghost : arc_recent_ghost;
    history.splice(history.end(), list, node.position);
    (node.frequent ? arc_frequent_ghost_size : arc_recent_ghost_size) += node.size;
    while (arc_recent_ghost_size + arc_frequent_ghost_size > cache_size)
    {
        ArcList& trim = arc_recent_ghost_size >= arc_frequent_ghost_size ? arc_recent_ghost : arc_frequent_ghost;
        erase_locked(trim.front(), trim);
    }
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

bool ExpertCache::consume_ghost_locked(StringView key, uint64_t required_size, bool& from_frequent_ghost)
{
    ArcNode* node = find_locked(key, true);
    if (!node)
        return false;

    from_frequent_ghost = node->frequent;
    if (from_frequent_ghost)
    {
        const uint64_t delta = arc_delta(required_size, arc_recent_ghost_size, arc_frequent_ghost_size);
        arc_recent_target_size -= std::min(delta, arc_recent_target_size);
        ++arc_frequent_ghost_hits;
    }
    else
    {
        const uint64_t delta = arc_delta(required_size, arc_frequent_ghost_size, arc_recent_ghost_size);
        arc_recent_target_size += std::min(delta, cache_size - arc_recent_target_size);
        ++arc_recent_ghost_hits;
    }
    erase_locked(*node, from_frequent_ghost ? arc_frequent_ghost : arc_recent_ghost);
    return true;
}

ExpertCache::Entry* ExpertCache::find_victim_locked(const ArcList& list,
                                                    bool speculative,
                                                    uint32_t residency_group,
                                                    uint32_t forward_anchor,
                                                    bool allow_predicted_victim)
{
    const bool forward = has_flag(flags, ExpertCacheForwardAwareEviction);
    const bool only_predicted = speculative && !forward && !has_flag(flags, ExpertCacheAllowSpeculativeEviction);
    const bool skip_predicted = forward && !speculative && !allow_predicted_victim;
    const uint32_t group_count = static_cast<uint32_t>(residency_group_sizes.size());
    Entry* selected = nullptr;
    uint32_t selected_distance = 0;
    bool selected_gpu_duplicate = false;
    for (const ArcNode& node : list)
    {
        Entry* entry = node.entry.get();
        if (entry->state != Entry::State::Ready
            || (only_predicted && !has_flag(entry->flags, Entry::Speculative))
            || (skip_predicted && has_flag(entry->flags, Entry::Speculative))
            || (residency_group != invalid_residency_group && entry->residency_group != residency_group)
            || node.entry.use_count() != 1)
            continue;

        const bool gpu_duplicate = residency_coordinator && residency_coordinator->device_resident(node.key);
        if (forward_anchor >= group_count || entry->residency_group >= group_count)
        {
            // Prefer a host copy that is also resident on the GPU.
            if (!residency_coordinator || gpu_duplicate)
                return entry;
            if (!selected)
                selected = entry;
            continue;
        }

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
    return selected;
}

bool ExpertCache::evict_one_locked(bool incoming_from_frequent_ghost, bool speculative_admission, uint32_t incoming_group, uint64_t required_size,
                                   std::shared_ptr<Entry>& retired)
{
    const bool prefer_recent = arc_recent_size > arc_recent_target_size
                               || (incoming_from_frequent_ghost && arc_recent_size == arc_recent_target_size);
    const uint32_t anchor = has_flag(flags, ExpertCacheForwardAwareEviction) ? incoming_group : invalid_residency_group;
    uint32_t preferred_group = invalid_residency_group;
    if (anchor == invalid_residency_group && !residency_group_sizes.empty())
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

    // Try both group choices within the preferred ARC class before falling
    // back to the other class. Protect predictions until both searches fail.
    const ArcList& first = prefer_recent ? arc_recent : arc_frequent;
    const ArcList& second = prefer_recent ? arc_frequent : arc_recent;
    Entry* victim = find_victim_locked(first, speculative_admission, preferred_group, anchor);
    if (!victim && preferred_group != invalid_residency_group)
        victim = find_victim_locked(first, speculative_admission, invalid_residency_group);
    if (!victim)
        victim = find_victim_locked(second, speculative_admission, preferred_group, anchor);
    if (!victim && preferred_group != invalid_residency_group)
        victim = find_victim_locked(second, speculative_admission, invalid_residency_group);
    if (!victim && !speculative_admission && anchor != invalid_residency_group)
    {
        victim = find_victim_locked(first, false, invalid_residency_group, anchor, true);
        if (!victim)
            victim = find_victim_locked(second, false, invalid_residency_group, anchor, true);
    }
    if (!victim)
        return false;

    if (victim_cache)
        victim_cache->admit(victim->node->key, victim->gate_up, victim->down, victim->victim_execution);
    else
        retired = victim->node->entry;
    const bool speculative = has_flag(victim->flags, Entry::Speculative);
    if (speculative)
        ++unused_speculative_reads;
    remove_resident_locked(*victim->node, !speculative);
    ++evictions;
    return true;
}

Result<std::shared_ptr<ExpertCache::Entry>> ExpertCache::enqueue_pair(const ExpertCachePairRequest& request,
                                                                      Admission mode,
                                                                      bool* already_ready)
{
    const TensorData& gate_up = *request.gate_up;
    const TensorData& down = *request.down;
    const bool speculative = mode == Prefetch;
    if (already_ready)
        *already_ready = false;
    // Batch callers validate the entire span before admitting the first pair.
    if (mode != Batch && !request.size.resident && !is_file_backed_pair(gate_up, down))
        return Error{ErrorCode::InvalidArgument, "expert cache requires a supported file-backed pair"};

    ExpertPairSize bytes = request.size;
    if (!bytes.resident)
    {
        auto size = expert_pair_size(gate_up, down, reserve_cpu_packed_weights);
        if (!size)
            return size.error();
        bytes = size.value();
    }
    const uint64_t required_size = bytes.resident;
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
    StringView key = request.prepared_key;
    if (key.empty())
    {
        generated_key = make_pair_key(gate_up, down);
        key = generated_key;
    }
    mutex.lock();
    try
    {
        if (ArcNode* existing = find_locked(key))
        {
            // Pin the entry before unlocking so eviction cannot race the return.
            std::shared_ptr<Entry> entry = existing->entry;
            if (already_ready)
                *already_ready = entry->state == Entry::State::Ready;
            if (request.victim_execution.enabled)
                entry->victim_execution = request.victim_execution;
            if (!speculative && !entry->has_exact_access)
            {
                bool from_frequent = false;
                if (consume_ghost_locked(key, required_size, from_frequent) && !existing->frequent)
                    touch_resident_locked(*entry, true);
                if (has_flag(entry->flags, Entry::Speculative)
                    && (entry->state == Entry::State::Queued || entry->state == Entry::State::Loading))
                {
                    if (entry->state == Entry::State::Queued)
                        high_priority.push_back(entry);
                    entry->flags &= ~(Entry::Speculative | Entry::DiscardWhenReady);
                    entry->flags |= Entry::FirstExactMiss;
                    ++misses;
                    // Wake all workers so an eligible worker sees the promotion.
                    work_available.broadcast();
                }
            }
            mutex.unlock();
            return entry;
        }

        bool incoming_from_frequent_ghost = false;
        const bool insert_frequent = !speculative && consume_ghost_locked(key, required_size, incoming_from_frequent_ghost);
        if (insert_frequent)
            ++short_term_reloads;
        std::shared_ptr<Entry> retired;
        while (resident_size > cache_size - required_size)
        {
            if (evict_one_locked(incoming_from_frequent_ghost, speculative, request.residency_group, required_size, retired))
                continue;

            if (speculative)
                dropped_speculative_admissions.fetch_add(1);
            if (mode != Demand)
            {
                mutex.unlock();
                return std::shared_ptr<Entry>();
            }
            Error error{ErrorCode::InvalidArgument, "expert cache capacity is exhausted by active expert leases or reads"};
            mutex.unlock();
            return std::move(error);
        }

        auto entry = std::make_shared<Entry>();
        entry->stored_size = bytes.stored;
        entry->residency_group = request.residency_group;
        entry->flags = speculative ? Entry::Speculative : Entry::FirstExactMiss;
        if (retired)
        {
            entry->gate_up = retired->gate_up;
            entry->down = retired->down;
            if (gate_up.dtype == DType::MxFp4)
                entry->buffer = std::move(retired->buffer);
            // Drop the old lease owner first. A concurrent weak lock keeps
            // both tensors shared and prevents reuse until its lease expires.
            retired.reset();
            if (!entry->buffer.empty() && (entry->gate_up.use_count() != 1 || entry->down.use_count() != 1))
                entry->buffer.resize(0);
        }

        const auto prepare = [this](std::shared_ptr<TensorData>& tensor, const TensorData& source) {
            if (tensor.use_count() != 1)
                tensor = std::make_shared<TensorData>();

            // Copy only the file descriptor. Reuse metadata of the same size.
            TensorData data;
            data.dtype = source.dtype;
            data.shape.swap(tensor->shape);
            data.shape = source.shape;
            data.mxfp4_file_storage = source.mxfp4_file_storage;
            if (is_qnk_dtype(source.dtype))
            {
                data.qnk_interleave_rows = source.qnk_interleave_rows;
                const auto& file = source.mxfp4_file_storage;
                if (file && (file->secondary_blocks_size || io_mode == ExpertIoMode::Buffered)
                    && tensor->quantized_data.size() == file->blocks_size + file->secondary_blocks_size)
                    data.quantized_data.swap(tensor->quantized_data);
                if (tensor->input_column_indices.size() == source.input_column_indices.size())
                    data.input_column_indices.swap(tensor->input_column_indices);
                data.input_column_indices = source.input_column_indices;
            }
            else if (source.dtype == DType::BFloat16)
            {
                data.mapped_data = source.mapped_data;
                data.mapped_size = source.mapped_size;
                if (io_mode != ExpertIoMode::Mmap)
                    data.bfloat16_data = source.bfloat16_data;
            }
            *tensor = std::move(data);
        };
        prepare(entry->gate_up, gate_up);
        prepare(entry->down, down);
        entry->victim_execution = request.victim_execution;
        insert_resident_locked(entry, key, required_size, insert_frequent);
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
    auto entry = enqueue_pair({&gate_up, &down, residency_group, prepared_key, victim_execution}, Demand, &already_ready);
    if (!entry)
        return entry.error();
    return already_ready;
}

static bool valid_pairs(Span<const ExpertCachePairRequest> requests)
{
    for (const ExpertCachePairRequest& request : requests)
    {
        if (!request.gate_up || !request.down || request.prepared_key.empty()
            || (!request.size.resident && !ExpertCache::is_file_backed_pair(*request.gate_up, *request.down)))
            return false;
    }
    return true;
}

Result<size_t> ExpertCache::request_pairs(Span<const ExpertCachePairRequest> requests)
{
    if (!valid_pairs(requests))
        return Error{ErrorCode::InvalidArgument, "Expert cache read requests require prepared file-backed pairs"};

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
        auto queued = enqueue_pair(request, Batch);
        if (!queued)
            return queued.error();
        if (!queued.value())
            break;
        admitted[count++] = std::move(queued).value();
    }
    return count;
}

Result<bool> ExpertCache::prefetch_pair(const TensorData& gate_up,
                                        const TensorData& down,
                                        uint32_t residency_group,
                                        StringView prepared_key, ExpertPairSize size)
{
    bool already_ready = false;
    auto entry = enqueue_pair({&gate_up, &down, residency_group, prepared_key, {}, size}, Prefetch, &already_ready);
    if (!entry)
        return entry.error();
    return already_ready;
}

void ExpertCache::worker_loop()
{
    const auto entries_are_adjacent = [](const Entry& first, const Entry& second) {
        if (second.gate_up->dtype != DType::MxFp4)
            return false;
        ExpertRange a[8];
        ExpertRange b[8];
        const size_t na = first.collect(a);
        const size_t nb = second.collect(b);
        for (size_t i = 0; i < na; ++i)
        {
            for (size_t j = 0; j < nb; ++j)
            {
                if ((a[i].src.offset + a[i].src.size == b[j].src.offset || b[j].src.offset + b[j].src.size == a[i].src.offset)
                    && *a[i].src.file == *b[j].src.file)
                    return true;
            }
        }
        return false;
    };

    std::shared_ptr<Entry> entries[maximum_batch_size];
    for (;;)
    {
        uint32_t jobs = 0;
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
                    entries[jobs++] = std::move(entry);
                    break;
                }
            }
            if (jobs == 1 && has_flag(flags, ExpertCacheCrossExpertReadCoalescing)
                && io_mode != ExpertIoMode::Mmap && entries[0]->gate_up->dtype == DType::MxFp4)
            {
                if (queue.empty() && !stopping)
                    work_available.wait_for_us(mutex, 50);
                for (auto iterator = queue.begin(); iterator != queue.end() && jobs < maximum_batch_size;)
                {
                    const std::shared_ptr<Entry>& candidate = *iterator;
                    if (!candidate
                        || candidate->state != Entry::State::Queued)
                    {
                        iterator = queue.erase(iterator);
                        continue;
                    }
                    bool adjacent = false;
                    for (uint32_t i = 0; i < jobs && !adjacent; ++i)
                        adjacent = entries_are_adjacent(*entries[i], *candidate);
                    if (!adjacent)
                    {
                        ++iterator;
                        continue;
                    }
                    candidate->state = Entry::State::Loading;
                    entries[jobs++] = std::move(*iterator);
                    iterator = queue.erase(iterator);
                }
            }
            if (jobs == 0)
            {
                if (high_priority.empty() && low_priority.empty() && active_jobs == 0)
                    idle.broadcast();
                mutex.unlock();
                continue;
            }
            active_jobs += jobs;
            mutex.unlock();
        }

        // The batch owns the loading entries until publication under the cache lock.
        Span<std::shared_ptr<Entry>> batch(entries, jobs);
        Entry* disk[maximum_batch_size];
        size_t count = 0;
        for (const auto& entry : batch)
        {
            if (victim_cache)
            {
                try
                {
                    auto pair = victim_cache->restore(entry->node->key, *entry->gate_up, *entry->down);
                    if (pair)
                    {
                        if (!pair->gate_up || !pair->down)
                            entry->error = Error{ErrorCode::InternalError, "Expert restore returned an incomplete pair"};
                        else
                        {
                            entry->gate_up = std::move(pair->gate_up);
                            entry->down = std::move(pair->down);
                        }
                        continue;
                    }
                }
                catch (...)
                {
                    entry->error.emplace();
                    continue;
                }
            }
            disk[count++] = entry.get();
        }

        uint64_t ranges = 0;
        uint64_t mapped = 0;
        uint64_t saved = 0;
        uint64_t bytes = 0;
        if (count > 1)
        {
            try
            {
                auto status = load_coalesced_pairs({disk, count});
                if (status)
                    saved = status.value();
                else
                {
                    for (size_t i = 0; i < count; ++i)
                        disk[i]->error = status.error();
                }
            }
            catch (...)
            {
                for (size_t i = 0; i < count; ++i)
                    disk[i]->error.emplace();
            }
            if (disk[0]->error)
                count = 0;
        }
        for (size_t i = 0; i < count; ++i)
        {
            Entry& entry = *disk[i];
            if (!saved)
            {
                uint64_t pair_ranges = 0;
                uint64_t pair_bytes = 0;
                try
                {
                    auto status = load_pair(entry, pair_ranges, pair_bytes);
                    if (!status)
                    {
                        entry.error = status.error();
                        continue;
                    }
                }
                catch (...)
                {
                    entry.error.emplace();
                    continue;
                }
                ranges += pair_ranges;
                mapped += pair_bytes;
            }
            entry.gate_up->mxfp4_file_storage.reset();
            entry.down->mxfp4_file_storage.reset();
            bytes += entry.stored_size;
        }

        mutex.lock();
        bytes_read += bytes;
        mapped_ranges += ranges;
        mapped_bytes += mapped;
        if (saved)
        {
            ++coalesced_read_batches;
            coalesced_experts += count;
            coalesced_read_ranges_saved += saved;
        }
        for (const auto& entry : batch)
        {
            const bool discard = has_flag(entry->flags, Entry::DiscardWhenReady)
                                 && has_flag(entry->flags, Entry::Speculative);
            if (entry->error || discard)
            {
                if (!entry->error)
                    ++unused_speculative_reads;
                entry->state = Entry::State::Failed;
                if (entry->node)
                    remove_resident_locked(*entry->node, false);
                continue;
            }

            entry->state = Entry::State::Ready;
            if (residency_coordinator)
                entry->host_residency.bind(*residency_coordinator, entry->node->key);
        }
        mutex.unlock();
        // Releasing a batch may destroy failed/discarded payloads and residency
        // tokens, so keep cleanup outside the cache lock. Its Entry pins must
        // disappear before idle observers can immediately evict a ready entry.
        for (auto& entry : batch)
            entry.reset();
        mutex.lock();
        active_jobs -= jobs;
        if (high_priority.empty() && low_priority.empty() && active_jobs == 0)
            idle.broadcast();
        mutex.unlock();
        ready.broadcast();
    }
}

void ExpertCache::acquire_locked(const std::shared_ptr<Entry>& entry, ExpertCacheLease& lease)
{
    touch_resident_locked(*entry, entry->has_exact_access);
    entry->has_exact_access = true;
    if (!has_flag(entry->flags, Entry::FirstExactMiss))
        ++hits;
    entry->flags &= ~(Entry::Speculative | Entry::FirstExactMiss);

    // Both aliases pin the operators and their weights until the last release.
    lease.gate_up = std::shared_ptr<const TensorData>(entry, entry->gate_up.get());
    lease.down = std::shared_ptr<const TensorData>(entry, entry->down.get());
    lease.gate_up_operator = &entry->gate_up_operator;
    lease.down_operator = &entry->down_operator;
}

Result<ExpertCacheLease> ExpertCache::acquire_pair(const TensorData& gate_up,
                                                   const TensorData& down,
                                                   uint32_t residency_group,
                                                   StringView prepared_key,
                                                   ExpertVictimExecutionMetadata victim_execution)
{
    auto queued = enqueue_pair({&gate_up, &down, residency_group, prepared_key, victim_execution}, Demand);
    if (!queued)
        return queued.error();
    std::shared_ptr<Entry> entry = std::move(queued).value();

    mutex.lock();
    while (entry->state != Entry::State::Ready && entry->state != Entry::State::Failed)
        ready.wait(mutex);
    if (entry->state == Entry::State::Failed)
    {
        mutex.unlock();
        return entry->failure();
    }

    ExpertCacheLease lease;
    acquire_locked(entry, lease);
    mutex.unlock();
    return lease;
}

Result<size_t> ExpertCache::wait_acquire_host_pairs(Span<const ExpertCachePairRequest> requests,
                                                    Span<ExpertCacheLease> leases,
                                                    size_t target_ready_count)
{
    // Host waves compute the ready prefix and retry when capacity is available.
    return wait_acquire_ready_pairs(requests, leases, true, target_ready_count, true, false);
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
    if (!valid_pairs(requests))
        return Error{ErrorCode::InvalidArgument, "Expert cache batch acquisition requires prepared file-backed pairs"};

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
            const ArcNode* existing = find_locked(request.prepared_key);
            if (!existing || existing->entry->state != Entry::State::Ready)
            {
                mutex.unlock();
                return false;
            }
            ready_entries[index] = &existing->entry;
        }

        for (size_t index = 0; index < requests.size(); ++index)
        {
            const std::shared_ptr<Entry>& entry = *ready_entries[index];
            if (requests[index].victim_execution.enabled)
                entry->victim_execution = requests[index].victim_execution;
            acquire_locked(entry, leases[index]);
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
    if (!valid_pairs(requests))
        return Error{ErrorCode::InvalidArgument, "Expert cache ready wait requires prepared file-backed pairs"};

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
    while (enqueued_count < requests.size())
    {
        auto queued = enqueue_pair(requests[enqueued_count], Batch);
        if (!queued)
            return queued.error();
        if (queued.value())
        {
            ready_entries[enqueued_count++] = std::move(queued).value();
            continue;
        }
        // Retry only the first request to keep the admitted prefix contiguous.
        if (enqueued_count != 0 || !wait_for_ready || !wait_for_capacity)
            break;
        mutex.lock();
        if (stopping)
        {
            mutex.unlock();
            return Error{ErrorCode::InternalError, "expert cache is stopping"};
        }
        ready.wait_for_ms(mutex, 1);
        mutex.unlock();
    }

    if (enqueued_count == 0)
        return size_t{0};

    mutex.lock();
    if (wait_for_ready)
    {
        const size_t target_count = std::min(target_ready_count, enqueued_count);
        const size_t count = wait_for_any || target_ready_count > 1 ? enqueued_count : 1;
        for (;;)
        {
            size_t ready_count = 0;
            size_t index = 0;
            for (; index < count; ++index)
            {
                const Entry::State state = ready_entries[index]->state;
                if (state == Entry::State::Failed || (state == Entry::State::Ready && ++ready_count == target_count))
                    break;
            }
            if (index < count)
                break;
            ready.wait(mutex);
        }
    }

    for (size_t index = 0; index < enqueued_count; ++index)
    {
        const std::shared_ptr<Entry>& entry = ready_entries[index];
        if (entry->state == Entry::State::Failed)
        {
            mutex.unlock();
            return entry->failure();
        }
    }

    size_t acquired = 0;
    for (size_t index = 0; index < enqueued_count; ++index)
    {
        const std::shared_ptr<Entry>& entry = ready_entries[index];
        if (entry->state == Entry::State::Ready)
        {
            acquire_locked(entry, leases[index]);
            ++acquired;
        }
    }
    mutex.unlock();
    return acquired;
}

bool ExpertCache::is_ready(const TensorData& gate_up, const TensorData& down, StringView prepared_key) const
{
    if (!is_file_backed_pair(gate_up, down))
        return false;
    std::string generated_key;
    if (prepared_key.empty())
        generated_key = make_pair_key(gate_up, down);
    const StringView key = prepared_key.empty() ? StringView(generated_key) : prepared_key;
    mutex.lock();
    const ArcNode* existing = find_locked(key);
    const bool ready_now = existing && existing->entry->state == Entry::State::Ready;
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
    else if (io_mode == ExpertIoMode::Buffered)
        result.adaptive_read_policy = FileRangeReader::ReadPolicyBuffered;
    if (victim)
        result.victim = victim->statistics();
    return result;
}

} // namespace moe
} // namespace ncnn
