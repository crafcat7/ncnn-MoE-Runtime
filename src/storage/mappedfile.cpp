#include "mappedfile.h"

#include <cerrno>
#include <cstring>
#include <limits>
#include <string>

#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ncnn {
namespace moe {

bool FileReadRange::init(uint64_t offset, uint64_t size, uint64_t offset_alignment, uint64_t length_alignment) noexcept
{
    if (!size || !offset_alignment || !length_alignment || size > UINT64_MAX - offset)
        return false;
    const uint64_t prefix = offset % offset_alignment;
    const uint64_t required = prefix + size;
    const uint64_t remainder = required % length_alignment;
    const uint64_t padding = remainder ? length_alignment - remainder : 0;
    if (padding > UINT64_MAX - (offset + size))
        return false;
    *this = {offset - prefix, prefix, size, required + padding};
    return true;
}

#if defined(_WIN32)
// Specifies a virtual memory address range for PrefetchVirtualMemory.
struct Win32MemoryRange
{
    void* virtual_address;
    SIZE_T number_of_bytes;
};

typedef BOOL(WINAPI* PrefetchVirtualMemoryFunction)(HANDLE, ULONG_PTR, Win32MemoryRange*, ULONG);

static PrefetchVirtualMemoryFunction resolve_prefetch_virtual_memory() noexcept
{
    HMODULE kernel32 = GetModuleHandleW(L"kernel32.dll");
    if (!kernel32)
        return 0;
    return reinterpret_cast<PrefetchVirtualMemoryFunction>(GetProcAddress(kernel32, "PrefetchVirtualMemory"));
}
#endif

void prefetch_mapped_memory(const void* data, size_t byte_count) noexcept
{
    if (!data || byte_count == 0)
        return;
#if defined(_WIN32)
    // Resolve the API dynamically so the runtime still works on Windows
    // versions whose SDK does not expose PrefetchVirtualMemory.
    static const PrefetchVirtualMemoryFunction prefetch = resolve_prefetch_virtual_memory();
    if (!prefetch)
        return;
    Win32MemoryRange range;
    range.virtual_address = const_cast<void*>(data);
    range.number_of_bytes = byte_count;
    (void)prefetch(GetCurrentProcess(), 1, &range, 0);
#elif defined(MADV_WILLNEED)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
        return;
    const uintptr_t address = reinterpret_cast<uintptr_t>(data);
    const uintptr_t aligned = address & ~static_cast<uintptr_t>(page_size - 1);
    const size_t prefix = static_cast<size_t>(address - aligned);
    if (byte_count > std::numeric_limits<size_t>::max() - prefix)
        return;
    (void)madvise(reinterpret_cast<void*>(aligned), prefix + byte_count, MADV_WILLNEED);
#else
    (void)data;
    (void)byte_count;
#endif
}

// The file and section handles are needed only while creating the views.
struct FileMapping
{
#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE section = nullptr;

    ~FileMapping()
    {
        if (section)
            CloseHandle(section);
        if (file != INVALID_HANDLE_VALUE)
            CloseHandle(file);
    }
#else
    int file = -1;

    ~FileMapping()
    {
        if (file >= 0)
            close(file);
    }
#endif
};

Result<void> MappedFileRange::map_views(const Slice* slices, size_t count, View* views)
{
    FileMapping mapping;
    const std::string& path = *slices[0].path;
    uint64_t file_size = 0;
    uint64_t granularity = 0;
#if defined(_WIN32)
    // Keep long paths and legacy code pages on the normal FilePath fallback.
    wchar_t native[MAX_PATH];
    const bool converted = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, native, MAX_PATH) != 0;
    mapping.file = CreateFileW(converted ? native : FilePath(path).wstring().c_str(),
                               GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr,
                               OPEN_EXISTING,
                               // Expert routing touches slices in a demand-driven order across
                               // layers; retain the random-access hint for the bounded working
                               // set used by on-demand mappings.
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
                               nullptr);
    if (mapping.file == INVALID_HANDLE_VALUE)
    {
        return Error{
            ErrorCode::IoError,
            "cannot open memory-mapped model shard: " + path};
    }
    LARGE_INTEGER length{};
    if (!GetFileSizeEx(mapping.file, &length) || length.QuadPart < 0)
    {
        return Error{
            ErrorCode::IoError,
            "cannot query memory-mapped model shard: " + path};
    }
    file_size = static_cast<uint64_t>(length.QuadPart);
    // Model weights are immutable.  PAGE_WRITECOPY charges commit for the
    // full private view on Windows, which makes checkpoints larger than
    // physical memory impossible to map even when only a small working set
    // will be resident.
    mapping.section = CreateFileMappingW(mapping.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping.section == nullptr && file_size != 0)
    {
        return Error{
            ErrorCode::IoError,
            "cannot create model shard mapping: " + path};
    }
    SYSTEM_INFO information{};
    GetSystemInfo(&information);
    granularity = static_cast<uint64_t>(information.dwAllocationGranularity);
#else
    mapping.file = ::open(path.c_str(), O_RDONLY);
    if (mapping.file < 0)
    {
        return Error{ErrorCode::IoError, "cannot open memory-mapped model shard: " + path + ": " + std::strerror(errno)};
    }
    struct stat information{};
    if (fstat(mapping.file, &information) != 0 || information.st_size < 0)
    {
        return Error{ErrorCode::IoError, "cannot query memory-mapped model shard: " + path + ": " + std::strerror(errno)};
    }
    file_size = static_cast<uint64_t>(information.st_size);
    const long page_size = sysconf(_SC_PAGESIZE);
    granularity = page_size > 0 ? static_cast<uint64_t>(page_size) : UINT64_C(4096);
#endif

    if (granularity == 0)
        return Error{ErrorCode::IoError, "invalid model mapping granularity"};
    for (size_t i = 0; i < count; ++i)
    {
        const uint64_t offset = slices[i].offset;
        const uint64_t byte_count = slices[i].size;
        View& view = views[i];
        if (offset > file_size || byte_count > file_size - offset)
        {
            return Error{
                ErrorCode::InvalidModel,
                "memory-mapped model shard range is truncated: " + path};
        }
        FileReadRange read_range;
        if (!read_range.init(offset, byte_count, granularity, 1))
            return Error{ErrorCode::InvalidModel, "model shard mapping range overflows"};
        if (read_range.request_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        {
            return Error{ErrorCode::InvalidModel, "model shard mapping is too large"};
        }

        const uint64_t aligned_offset = read_range.aligned_offset;
        view.length = static_cast<size_t>(read_range.request_size);
#if defined(_WIN32)
        view.base = MapViewOfFile(mapping.section,
                                  FILE_MAP_READ,
                                  static_cast<DWORD>(aligned_offset >> 32),
                                  static_cast<DWORD>(aligned_offset),
                                  view.length);
        if (view.base == nullptr)
        {
            return Error{
                ErrorCode::IoError,
                "cannot map model shard range: " + path};
        }
#else
        if (aligned_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()))
        {
            return Error{ErrorCode::InvalidModel, "model shard mapping offset is too large"};
        }
        view.base = mmap(nullptr,
                         view.length,
                         PROT_READ,
                         MAP_PRIVATE,
                         mapping.file,
                         static_cast<off_t>(aligned_offset));
        if (view.base == MAP_FAILED)
        {
            view.base = nullptr;
            return Error{ErrorCode::IoError, "cannot map model shard range: " + path + ": " + std::strerror(errno)};
        }
#endif
    }
    return {};
}

Result<std::shared_ptr<MappedFileRange>> MappedFileRange::map(const std::string& path, uint64_t offset, uint64_t byte_count)
{
    if (byte_count == 0)
        return Error{ErrorCode::InvalidArgument, "cannot map an empty model shard range"};
    auto range = std::make_shared<MappedFileRange>(Init{});
    const Slice slice = {&path, offset, byte_count, nullptr};
    auto status = map_views(&slice, 1, &range->view);
    if (!status)
        return status.error();
    range->data_size = static_cast<size_t>(byte_count);
    return range;
}

uint8_t* MappedFileRange::View::map(const std::string& path, uint64_t offset, uint64_t size)
{
    const Slice slice = {&path, offset, size, nullptr};
    if (!map_views(&slice, 1, this))
        return nullptr;
    const size_t bytes = static_cast<size_t>(size);
    prefault(bytes);
    return data(bytes);
}

bool MappedFileRange::map_bytes(const std::string& path, uint64_t offset, uint64_t size, MxFp4ByteBuffer& dst)
{
    auto view = std::make_shared<View>();
    uint8_t* data = view->map(path, offset, size);
    if (!data)
        return false;
    dst = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(view, data), static_cast<size_t>(size));
    return true;
}

bool MappedFileRange::map_slices(const std::array<Slice, 4>& slices)
{
    auto views = std::make_shared<std::array<View, 4>>();
    for (size_t i = 0; i < slices.size();)
    {
        size_t end = i + 1;
        while (end < slices.size() && *slices[end].path == *slices[i].path)
            ++end;
        if (!map_views(&slices[i], end - i, views->data() + i))
            return false;
        i = end;
    }

    // A failed mapping leaves all destinations untouched for the read fallback.
    for (size_t i = 0; i < slices.size(); ++i)
    {
        const View& view = (*views)[i];
        const size_t size = static_cast<size_t>(slices[i].size);
        view.prefault(size);
        *slices[i].dst = MxFp4ByteBuffer(std::shared_ptr<uint8_t>(views, view.data(size)), size);
    }
    return true;
}

MappedFileRange::View::~View()
{
    if (!base)
        return;
#if defined(_WIN32)
    UnmapViewOfFile(base);
#else
#if defined(MADV_DONTNEED)
    (void)madvise(base, length, MADV_DONTNEED);
#endif
    munmap(base, length);
#endif
}

MxFp4ByteBuffer MappedFileRange::share_bytes()
{
    std::shared_ptr<uint8_t> shared(shared_from_this(), view.data(data_size));
    return MxFp4ByteBuffer(std::move(shared), data_size);
}

std::shared_ptr<const uint8_t> MappedFileRange::share_data()
{
    return std::shared_ptr<const uint8_t>(shared_from_this(), view.data(data_size));
}

void MappedFileRange::prefault() const noexcept
{
    view.prefault(data_size);
}

void MappedFileRange::View::prefault(size_t size) const noexcept
{
#if !defined(_WIN32) && defined(MADV_WILLNEED)
    (void)madvise(base, length, MADV_WILLNEED);
#endif
    const uint8_t* ptr = data(size);
    uint8_t checksum = 0;
    const size_t page_size = 4096;
    for (size_t offset = 0; offset < size; offset += page_size)
        checksum ^= ptr[offset];
    checksum ^= ptr[size - 1];
    volatile uint8_t sink = checksum;
    (void)sink;
}

} // namespace moe
} // namespace ncnn
