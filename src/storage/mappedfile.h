#ifndef NCNN_MOE_MAPPEDFILE_H
#define NCNN_MOE_MAPPEDFILE_H

#include "ncnn/moe/compat.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ncnn {
namespace moe {

// A view into an aligned file request. The caller owns the destination and
// checks its address alignment separately. An EOF short read is sufficient
// only if it includes the complete prefix and payload.
struct FileReadRange
{
    uint64_t aligned_offset;
    uint64_t prefix_size;
    uint64_t payload_size;
    uint64_t request_size;

    NCNN_MOE_NODISCARD bool init(uint64_t offset, uint64_t size, uint64_t offset_alignment,
                                 uint64_t length_alignment) noexcept;
    NCNN_MOE_NODISCARD uint64_t required_size() const noexcept
    { return prefix_size + payload_size; }
};

class MappedFileRange final : public std::enable_shared_from_this<MappedFileRange>
{
    // Only the factory can construct a range through make_shared.
    struct Init
    {
    };

public:
    NCNN_MOE_NODISCARD static Result<std::shared_ptr<MappedFileRange>> open(const FilePath& path, uint64_t offset, uint64_t byte_count)
    {
        return map(path.string(), offset, byte_count);
    }

    NCNN_MOE_NODISCARD static Result<std::shared_ptr<MappedFileRange>> map(const std::string& path, uint64_t offset, uint64_t byte_count);

    explicit MappedFileRange(Init);
    ~MappedFileRange();

    NCNN_MOE_NODISCARD const uint8_t* data() const noexcept
    {
        return data_ptr;
    }

    NCNN_MOE_NODISCARD size_t size() const noexcept
    {
        return data_size;
    }

    NCNN_MOE_NODISCARD MxFp4ByteBuffer share_bytes();
    NCNN_MOE_NODISCARD std::shared_ptr<const uint8_t> share_data();
    void prefault() const noexcept;

private:
    MappedFileRange(const MappedFileRange&);
    MappedFileRange& operator=(const MappedFileRange&);

    void* view = nullptr;
    size_t view_size = 0;
    uint8_t* data_ptr = nullptr;
    size_t data_size = 0;
#if defined(_WIN32)
    void* file_handle;
    void* mapping_handle = nullptr;
#else
    int file_handle = -1;
#endif
};

// Ask the platform to stage a mapped slice without synchronously touching
// every page on the caller thread.  This is intentionally a best-effort hint:
// the mapping remains valid and demand paging is still the fallback.
void prefetch_mapped_memory(const void* data, size_t byte_count) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MAPPEDFILE_H
