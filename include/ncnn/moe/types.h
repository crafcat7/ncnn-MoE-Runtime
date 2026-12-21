#ifndef NCNN_MOE_TYPES_H
#define NCNN_MOE_TYPES_H

#include "ncnn/moe/compat.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

// Vulkan device capability bit positions.
#define NCNN_MOE_VK_FP16_STORAGE_BIT            0
#define NCNN_MOE_VK_FP16_ARITHMETIC_BIT         1
#define NCNN_MOE_VK_BF16_STORAGE_BIT            2
#define NCNN_MOE_VK_BF16_ARITHMETIC_BIT         3
#define NCNN_MOE_VK_UNIFIED_QUEUE_BIT           4
#define NCNN_MOE_VK_RESIZABLE_BAR_BIT           5
#define NCNN_MOE_VK_INT8_STORAGE_BIT            6
#define NCNN_MOE_VK_INT8_ARITHMETIC_BIT         7
#define NCNN_MOE_VK_INTEGER_DOT_BIT             8
#define NCNN_MOE_VK_SUBGROUP_BIT                9
#define NCNN_MOE_VK_COOPERATIVE_MATRIX_BIT      10
#define NCNN_MOE_VK_INT8_COOPERATIVE_MATRIX_BIT 11

namespace ncnn {
namespace moe {

static const uint32_t automatic_vulkan_device_index = 0xffffffffu;

class MappedFileRange;
class ExpertCache;

class MxFp4ByteBuffer
{
public:
    MxFp4ByteBuffer()
        : length(0)
    {
    }

    MxFp4ByteBuffer(std::initializer_list<uint8_t> values)
        : length(0)
    {
        assign(values.begin(), values.size());
    }

    MxFp4ByteBuffer(const MxFp4ByteBuffer& other)
        : length(0)
    {
        assign(other.data(), other.size());
    }

    MxFp4ByteBuffer& operator=(const MxFp4ByteBuffer& other)
    {
        if (this != &other)
            assign(other.data(), other.size());
        return *this;
    }

    MxFp4ByteBuffer(MxFp4ByteBuffer&& other) noexcept
        : storage(std::move(other.storage)),
          length(other.length)
    {
        other.length = 0;
    }

    MxFp4ByteBuffer& operator=(MxFp4ByteBuffer&& other) noexcept
    {
        if (this != &other)
        {
            storage = std::move(other.storage);
            length = other.length;
            other.length = 0;
        }
        return *this;
    }

    MxFp4ByteBuffer& operator=(std::initializer_list<uint8_t> values)
    {
        assign(values.begin(), values.size());
        return *this;
    }

    void resize(size_t count)
    {
        if (count == length)
            return;
        std::shared_ptr<uint8_t> replacement;
        if (count != 0)
        {
            replacement = allocate(count);
            if (storage)
                std::memcpy(replacement.get(), storage.get(), std::min(length, count));
        }
        storage = std::move(replacement);
        length = count;
    }

    void assign(const uint8_t* source, size_t count)
    {
        std::shared_ptr<uint8_t> replacement;
        if (count != 0)
        {
            replacement = allocate(count);
            std::memcpy(replacement.get(), source, count);
        }
        storage = std::move(replacement);
        length = count;
    }

    NCNN_MOE_NODISCARD uint8_t* data() noexcept
    {
        return storage.get();
    }

    NCNN_MOE_NODISCARD const uint8_t* data() const noexcept
    {
        return storage.get();
    }

    NCNN_MOE_NODISCARD size_t size() const noexcept
    {
        return length;
    }

    NCNN_MOE_NODISCARD bool empty() const noexcept
    {
        return length == 0;
    }

    uint8_t& operator[](size_t index) noexcept
    {
        return storage.get()[index];
    }

    const uint8_t& operator[](size_t index) const noexcept
    {
        return storage.get()[index];
    }

    uint8_t& front() noexcept
    {
        return storage.get()[0];
    }

    const uint8_t& front() const noexcept
    {
        return storage.get()[0];
    }

    uint8_t& back() noexcept
    {
        return storage.get()[length - 1];
    }

    const uint8_t& back() const noexcept
    {
        return storage.get()[length - 1];
    }

private:
    friend class MappedFileRange;
    friend class ExpertCache;

    MxFp4ByteBuffer(std::shared_ptr<uint8_t> _storage, size_t _length) noexcept
        : storage(std::move(_storage)),
          length(_length)
    {
    }

    NCNN_MOE_NODISCARD static std::shared_ptr<uint8_t> allocate(size_t count)
    {
        return std::shared_ptr<uint8_t>(new uint8_t[count], std::default_delete<uint8_t[]>());
    }

    std::shared_ptr<uint8_t> storage;
    size_t length;
};

enum class DType
{
    Float32,
    Float16,
    BFloat16,
    Float8E4M3,
    Int32,
    Int64,
    Int8,
    MxFp4,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Int4,
    Q8_0,
    IQ4NL,
    Q5_1,
    Q4_0,
    Q4_1,
    Q5_0,
    IQ4XS,
    NvFp4,
    // Additional GGUF block formats.
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ3XXS,
    IQ3S,
    IQ1S,
    IQ1M,
    TQ1_0,
    TQ2_0,
    Q1_0,
    Q2_0
};

enum class NormType
{
    None,
    RmsNorm,
    LayerNorm
};

enum class RouterScoreFunction
{
    Softmax,
    Sigmoid,
    SqrtSoftplus,
    // Two sequential masked softmaxes over top-1 and top-2 logits.
    SparseMixer
};

enum class RouterNormalization
{
    None,
    SelectedExperts
};

enum class ExpertActivation
{
    Relu,
    Silu,
    Gelu,
    GeluTanh,
    ClampedSilu,
    DeepSeekSwiGlu,
    GptOssSwiGlu,
    Relu2
};

enum class ExpertLayout
{
    UpDown,
    GateUpDown,
    PackedGateUpDown,
    InterleavedGateUpDown
};

enum class HybridMode
{
    CpuOnly,
    HybridExperts,
    Auto,
    GpuOnly
};

enum class VulkanDeviceType
{
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Unknown
};

enum VulkanDeviceFlag : uint32_t
{
    VulkanDeviceFp16Storage = UINT32_C(1) << NCNN_MOE_VK_FP16_STORAGE_BIT,
    VulkanDeviceFp16Arithmetic = UINT32_C(1) << NCNN_MOE_VK_FP16_ARITHMETIC_BIT,
    VulkanDeviceBf16Storage = UINT32_C(1) << NCNN_MOE_VK_BF16_STORAGE_BIT,
    VulkanDeviceBf16Arithmetic = UINT32_C(1) << NCNN_MOE_VK_BF16_ARITHMETIC_BIT,
    VulkanDeviceUnifiedComputeTransfer = UINT32_C(1) << NCNN_MOE_VK_UNIFIED_QUEUE_BIT,
    VulkanDeviceResizableBar = UINT32_C(1) << NCNN_MOE_VK_RESIZABLE_BAR_BIT,
    VulkanDeviceInt8Storage = UINT32_C(1) << NCNN_MOE_VK_INT8_STORAGE_BIT,
    VulkanDeviceInt8Arithmetic = UINT32_C(1) << NCNN_MOE_VK_INT8_ARITHMETIC_BIT,
    VulkanDeviceIntegerDotProduct = UINT32_C(1) << NCNN_MOE_VK_INTEGER_DOT_BIT,
    VulkanDeviceSubgroupOperations = UINT32_C(1) << NCNN_MOE_VK_SUBGROUP_BIT,
    VulkanDeviceCooperativeMatrix = UINT32_C(1) << NCNN_MOE_VK_COOPERATIVE_MATRIX_BIT,
    VulkanDeviceInt8CooperativeMatrix = UINT32_C(1) << NCNN_MOE_VK_INT8_COOPERATIVE_MATRIX_BIT
};

struct GpuInfo
{
    GpuInfo()
        : device_index(0),
          vendor_id(0),
          device_id(0),
          type(VulkanDeviceType::Unknown),
          rough_score(0),
          compute_queue_count(0),
          transfer_queue_count(0),
          heap_budget(0),
          heap_usage(0),
          heap_available(0),
          flags(0)
    {
    }

    uint32_t device_index;
    uint32_t vendor_id;
    uint32_t device_id;
    VulkanDeviceType type;
    uint32_t rough_score;
    uint32_t compute_queue_count;
    uint32_t transfer_queue_count;
    uint64_t heap_budget;
    uint64_t heap_usage;
    uint64_t heap_available;
    uint32_t flags;
    std::string device_name;
};

// All slices of one shard share its path. The ordinal is local to its archive.
class WeightFile
{
public:
    WeightFile() = default;
    WeightFile(FilePath path, uint32_t id = UINT32_MAX)
        : source(path.empty() ? nullptr : std::make_shared<Source>(std::move(path), id))
    {
    }

    WeightFile(const std::string& path)
        : WeightFile(FilePath(path))
    {
    }

    WeightFile(const char* path)
        : WeightFile(FilePath(path))
    {
    }

    uint32_t id() const noexcept
    {
        return source ? source->id : UINT32_MAX;
    }

    bool empty() const noexcept
    {
        return !source || source->path.empty();
    }

    operator const FilePath&() const noexcept
    {
        static const FilePath missing;
        return source ? source->path : missing;
    }

    const std::string& string() const noexcept
    {
        return static_cast<const FilePath&>(*this).string();
    }

    bool operator==(const WeightFile& other) const noexcept
    {
        return source == other.source || string() == other.string();
    }

private:
    struct Source
    {
        Source(FilePath&& p, uint32_t i)
            : path(std::move(p)), id(i)
        {
        }

        FilePath path;
        uint32_t id;
    };

    std::shared_ptr<const Source> source;
};

enum class WeightLayout
{
    Separate,
    GgufBlockInterleaved
};

// Borrowed for the duration of a read. WeightStorage owns the shard references.
struct WeightSlice
{
    const WeightFile* file;
    uint64_t offset;
    uint64_t size;
};

struct WeightStorage
{
    WeightFile blocks_path;
    uint64_t blocks_offset = 0;
    uint64_t blocks_size = 0;
    WeightFile scales_path;
    uint64_t scales_offset = 0;
    uint64_t scales_size = 0;
    WeightFile secondary_blocks_path;
    uint64_t secondary_blocks_offset = 0;
    uint64_t secondary_blocks_size = 0;
    WeightFile secondary_scales_path;
    uint64_t secondary_scales_offset = 0;
    uint64_t secondary_scales_size = 0;
    bool interleave_rows = false;
    WeightLayout layout = WeightLayout::Separate;

    WeightSlice blocks() const noexcept
    {
        return {&blocks_path, blocks_offset, blocks_size};
    }

    WeightSlice scales() const noexcept
    {
        return {&scales_path, scales_offset, scales_size};
    }

    WeightSlice secondary_blocks() const noexcept
    {
        return {&secondary_blocks_path, secondary_blocks_offset, secondary_blocks_size};
    }

    WeightSlice secondary_scales() const noexcept
    {
        return {&secondary_scales_path, secondary_scales_offset, secondary_scales_size};
    }
};

// Keep adapter source names for existing MXFP4 checkpoints.
typedef WeightLayout MxFp4FileLayout;
typedef WeightStorage MxFp4FileStorage;

struct TensorData
{
    TensorData()
        : dtype(DType::Float32),
          qnk_interleave_rows(true),
          float8_scale_row_size(128),
          quantization_group_size(0),
          mapped_size(0),
          qnk_dtype(DType::Float32)
    {
    }

    DType dtype;

private:
    friend class WeightStore;
    friend class ExpertCache;
    // Only immutable projections in a compiled model share a pair ID.
    uint32_t pair_id = UINT32_MAX;

public:
    std::vector<uint32_t> shape;
    std::vector<float> float32_data;
    std::vector<uint16_t> bfloat16_data;
    std::vector<int64_t> int64_data;
    std::vector<int8_t> int8_data;
    // Raw FP8/Qn_K or row-packed INT4 payload: [output_rows, input_columns].
    std::vector<uint8_t> quantized_data;
    // Interleaved (gate0, up0, ...) or packed (all gate, then up) Qn_K rows.
    bool qnk_interleave_rows;
    std::vector<float> quantization_scales;
    // FP8 block height along output rows (128 input columns per block).
    uint32_t float8_scale_row_size;
    // INT4 group size and optional GPTQ g_idx / zero points.
    uint32_t quantization_group_size;
    std::vector<uint8_t> quantization_zero_points;
    std::vector<uint32_t> quantization_group_indices;
    // Optional input column permutation indices.
    std::vector<uint32_t> input_column_indices;
    MxFp4ByteBuffer mxfp4_blocks;
    MxFp4ByteBuffer mxfp4_scales;
    std::shared_ptr<const uint8_t> mapped_data;
    uint64_t mapped_size;
    std::shared_ptr<const WeightStorage> mxfp4_file_storage;
    // Retained block-quantized decode shadow for BF16-expanded dense tensors.
    DType qnk_dtype;

    NCNN_MOE_NODISCARD uint64_t element_count() const noexcept;
    NCNN_MOE_NODISCARD Span<const float> float32_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const uint16_t> bfloat16_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const uint8_t> float8_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const int64_t> int64_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const int8_t> int8_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const uint8_t> qnk_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const uint8_t> int4_values() const noexcept;
};

typedef std::unordered_map<std::string, TensorData> WeightMapping;

NCNN_MOE_NODISCARD inline bool has_flag(uint32_t flags, uint32_t flag) noexcept
{
    return (flags & flag) != 0;
}

NCNN_MOE_NODISCARD inline bool has_flag(uint64_t flags, uint64_t flag) noexcept
{
    return (flags & flag) != 0;
}

// Return true for native GGML block-quantized dtypes.
NCNN_MOE_NODISCARD inline bool is_qnk_dtype(DType dtype) noexcept
{
    return dtype == DType::Q2K || dtype == DType::Q3K || dtype == DType::Q4K
           || dtype == DType::Q5K || dtype == DType::Q6K || dtype == DType::Q8K
           || dtype == DType::Q8_0 || dtype == DType::IQ4NL || dtype == DType::Q5_1
           || dtype == DType::Q4_0 || dtype == DType::Q4_1 || dtype == DType::Q5_0
           || dtype == DType::IQ4XS || dtype == DType::NvFp4
           || dtype == DType::IQ2XXS || dtype == DType::IQ2XS || dtype == DType::IQ2S
           || dtype == DType::IQ3XXS || dtype == DType::IQ3S
           || dtype == DType::IQ1S || dtype == DType::IQ1M
           || dtype == DType::TQ1_0 || dtype == DType::TQ2_0
           || dtype == DType::Q1_0 || dtype == DType::Q2_0;
}

// Return true when Vulkan execution is enabled (Hybrid or GPU-only).
NCNN_MOE_NODISCARD inline bool uses_vulkan(HybridMode mode) noexcept
{
    return mode == HybridMode::HybridExperts || mode == HybridMode::GpuOnly;
}

inline uint64_t TensorData::element_count() const noexcept
{
    uint64_t count = 1;
    for (size_t i = 0; i < shape.size(); ++i)
        count *= shape[i];
    return shape.empty() ? 0 : count;
}

inline Span<const float> TensorData::float32_values() const noexcept
{
    if (!float32_data.empty())
        return float32_data;
    if (dtype != DType::Float32 || !mapped_data || mapped_size % sizeof(float) != 0 || reinterpret_cast<uintptr_t>(mapped_data.get()) % alignof(float) != 0)
        return Span<const float>();
    return Span<const float>(reinterpret_cast<const float*>(mapped_data.get()), static_cast<size_t>(mapped_size / sizeof(float)));
}

inline Span<const uint16_t> TensorData::bfloat16_values() const noexcept
{
    if (!bfloat16_data.empty())
        return bfloat16_data;
    assert(!is_qnk_dtype(qnk_dtype) && "retained QnK payload has no bfloat16 view");
    if (dtype != DType::BFloat16 || is_qnk_dtype(qnk_dtype) || !mapped_data || mapped_size % sizeof(uint16_t) != 0 || reinterpret_cast<uintptr_t>(mapped_data.get()) % alignof(uint16_t) != 0)
        return Span<const uint16_t>();
    return Span<const uint16_t>(reinterpret_cast<const uint16_t*>(mapped_data.get()), static_cast<size_t>(mapped_size / sizeof(uint16_t)));
}

inline Span<const uint8_t> TensorData::float8_values() const noexcept
{
    if (dtype != DType::Float8E4M3)
        return Span<const uint8_t>();
    if (!quantized_data.empty())
        return quantized_data;
    if (!mapped_data)
        return Span<const uint8_t>();
    return Span<const uint8_t>(mapped_data.get(), static_cast<size_t>(mapped_size));
}

inline Span<const int64_t> TensorData::int64_values() const noexcept
{
    if (!int64_data.empty())
        return int64_data;
    if (dtype != DType::Int64 || !mapped_data || mapped_size % sizeof(int64_t) != 0 || reinterpret_cast<uintptr_t>(mapped_data.get()) % alignof(int64_t) != 0)
        return Span<const int64_t>();
    return Span<const int64_t>(reinterpret_cast<const int64_t*>(mapped_data.get()), static_cast<size_t>(mapped_size / sizeof(int64_t)));
}

inline Span<const int8_t> TensorData::int8_values() const noexcept
{
    if (!int8_data.empty())
        return int8_data;
    if (dtype != DType::Int8 || !mapped_data)
        return Span<const int8_t>();
    return Span<const int8_t>(reinterpret_cast<const int8_t*>(mapped_data.get()), static_cast<size_t>(mapped_size));
}

inline Span<const uint8_t> TensorData::qnk_values() const noexcept
{
    if (!is_qnk_dtype(dtype))
        return Span<const uint8_t>();
    if (!quantized_data.empty())
        return quantized_data;
    if (!mapped_data)
        return Span<const uint8_t>();
    return Span<const uint8_t>(mapped_data.get(), static_cast<size_t>(mapped_size));
}

inline Span<const uint8_t> TensorData::int4_values() const noexcept
{
    if (dtype != DType::Int4)
        return Span<const uint8_t>();
    if (!quantized_data.empty())
        return quantized_data;
    if (!mapped_data)
        return Span<const uint8_t>();
    return Span<const uint8_t>(mapped_data.get(), static_cast<size_t>(mapped_size));
}

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_TYPES_H
