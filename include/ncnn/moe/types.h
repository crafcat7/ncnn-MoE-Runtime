#ifndef NCNN_MOE_TYPES_H
#define NCNN_MOE_TYPES_H

#include "ncnn/moe/compat.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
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

static constexpr uint32_t automatic_vulkan_device_index = std::numeric_limits<uint32_t>::max();

class MappedFileRange;
class ExpertCache;

NCNN_MOE_NODISCARD inline bool has_flag(uint32_t flags, uint32_t flag) noexcept
{
    return (flags & flag) != 0;
}

NCNN_MOE_NODISCARD inline bool has_flag(uint64_t flags, uint64_t flag) noexcept
{
    return (flags & flag) != 0;
}

class MxFp4ByteBuffer
{
public:
    MxFp4ByteBuffer() = default;

    MxFp4ByteBuffer(std::initializer_list<uint8_t> values)
    {
        assign(values.begin(), values.size());
    }

    MxFp4ByteBuffer(const MxFp4ByteBuffer& other)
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
    size_t length = 0;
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
    // Additional GGUF block families (IQ1/IQ2/IQ3/TQ and 128/64-value legacy types).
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

// Historical name for the native GGML block-quantized family. K formats and
// IQ4_XS use 256-value blocks; NVFP4 uses 64 and the listed legacy formats use 32.
NCNN_MOE_NODISCARD inline constexpr bool is_qnk_dtype(DType dtype) noexcept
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
    // PhiMoE sparse mixer: two sequential masked softmaxes over the
    // top-1 and top-2 logits.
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

// Returns true when Vulkan execution is enabled (Hybrid or GPU-only).
NCNN_MOE_NODISCARD inline constexpr bool uses_vulkan(HybridMode mode) noexcept
{
    return mode == HybridMode::HybridExperts || mode == HybridMode::GpuOnly;
}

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
    uint32_t device_index = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    VulkanDeviceType type = VulkanDeviceType::Unknown;
    uint32_t rough_score = 0;
    uint32_t compute_queue_count = 0;
    uint32_t transfer_queue_count = 0;
    uint64_t heap_budget = 0;
    uint64_t heap_usage = 0;
    uint64_t heap_available = 0;
    uint32_t flags = 0;
    std::string device_name;
};

enum class MxFp4FileLayout
{
    Separate,
    GgufBlockInterleaved
};

struct MxFp4FileStorage
{
    std::string blocks_path;
    uint64_t blocks_offset = 0;
    uint64_t blocks_size = 0;
    std::string scales_path;
    uint64_t scales_offset = 0;
    uint64_t scales_size = 0;
    std::string secondary_blocks_path;
    uint64_t secondary_blocks_offset = 0;
    uint64_t secondary_blocks_size = 0;
    std::string secondary_scales_path;
    uint64_t secondary_scales_offset = 0;
    uint64_t secondary_scales_size = 0;
    bool interleave_rows = false;
    // GGUF stores [E8M0, 16 code bytes] per 32 values in blocks ranges;
    // scales ranges remain empty. Separate Qn_K storage also reuses these as
    // raw blocks ranges, with an optional secondary range and no scales.
    // ExpertCache converts only admitted ranges.
    MxFp4FileLayout layout = MxFp4FileLayout::Separate;
};

struct TensorData
{
    DType dtype = DType::Float32;
    std::vector<uint32_t> shape;
    std::vector<float> float32_data;
    std::vector<uint16_t> bfloat16_data;
    std::vector<int64_t> int64_data;
    std::vector<int8_t> int8_data;
    // Raw FP8/Qn_K or row-packed unsigned INT4 data; logical shape is [output_rows, input_columns].
    std::vector<uint8_t> quantized_data;
    // Qn_K gate/up Expert matrices may store gate and up rows either
    // interleaved (gate0, up0, gate1, up1, ...) or packed (all gate rows,
    // then all up rows).  Standalone Qn_K matrices default to the historical
    // interleaved Expert convention; model compilation overrides this for
    // PackedGateUpDown descriptors.
    bool qnk_interleave_rows = true;
    std::vector<float> quantization_scales;
    // FP8 scales cover this many output rows and 128 input columns. Row
    // selection retains original bytes and expands only the scale rows.
    uint32_t float8_scale_row_size = 128;
    // INT4 affine groups use row-major scales/zeros. Optional GPTQ g_idx
    // selects the group for each input column; otherwise columns are grouped
    // consecutively. Zero points may be 16 for legacy GPTQ checkpoints.
    uint32_t quantization_group_size = 0;
    std::vector<uint8_t> quantization_zero_points;
    std::vector<uint32_t> quantization_group_indices;
    // Optional logical input column for each stored quantized weight column.
    // This is a permutation, independent of GPTQ's scale-group indices.
    std::vector<uint32_t> input_column_indices;
    MxFp4ByteBuffer mxfp4_blocks;
    MxFp4ByteBuffer mxfp4_scales;
    std::shared_ptr<const uint8_t> mapped_data;
    uint64_t mapped_size = 0;
    std::shared_ptr<const MxFp4FileStorage> mxfp4_file_storage;
    // Block-quantized payload retained when a dense tensor is expanded to BF16
    // for the Vulkan prefill path. Decode-only projections stream it through a
    // QnK operator instead, which halves the one-row weight bytes.
    DType qnk_dtype = DType::Float32;

    NCNN_MOE_NODISCARD uint64_t element_count() const noexcept;
    NCNN_MOE_NODISCARD Span<const float> float32_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const uint16_t> bfloat16_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const uint8_t> float8_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const int64_t> int64_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const int8_t> int8_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const uint8_t> qnk_values() const noexcept;
    NCNN_MOE_NODISCARD Span<const uint8_t> int4_values() const noexcept;
};

using WeightMapping = std::unordered_map<std::string, TensorData>;

inline uint64_t TensorData::element_count() const noexcept
{
    uint64_t count = 1;
    for (uint32_t dimension : shape)
        count *= dimension;
    return shape.empty() ? 0 : count;
}

inline Span<const float> TensorData::float32_values() const noexcept
{
    if (!float32_data.empty())
        return float32_data;
    if (dtype != DType::Float32 || !mapped_data || mapped_size % sizeof(float) != 0 || reinterpret_cast<uintptr_t>(mapped_data.get()) % alignof(float) != 0)
    {
        return {};
    }
    return {reinterpret_cast<const float*>(mapped_data.get()), static_cast<size_t>(mapped_size / sizeof(float))};
}

inline Span<const uint16_t> TensorData::bfloat16_values() const noexcept
{
    if (!bfloat16_data.empty())
        return bfloat16_data;
    // A retained QnK payload backs the decode shadow, not the BF16 view.
    // Callers must use qnk_view()/the QnK operators instead of treating the
    // block payload as bfloat16; the empty span below is a last-resort guard.
    assert(!is_qnk_dtype(qnk_dtype) && "retained QnK payload has no bfloat16 view");
    if (dtype != DType::BFloat16 || is_qnk_dtype(qnk_dtype) || !mapped_data || mapped_size % sizeof(uint16_t) != 0 || reinterpret_cast<uintptr_t>(mapped_data.get()) % alignof(uint16_t) != 0)
    {
        return {};
    }
    return {reinterpret_cast<const uint16_t*>(mapped_data.get()), static_cast<size_t>(mapped_size / sizeof(uint16_t))};
}

inline Span<const uint8_t> TensorData::float8_values() const noexcept
{
    if (dtype != DType::Float8E4M3)
        return {};
    if (!quantized_data.empty())
        return quantized_data;
    if (!mapped_data)
        return {};
    return {mapped_data.get(), static_cast<size_t>(mapped_size)};
}

inline Span<const int64_t> TensorData::int64_values() const noexcept
{
    if (!int64_data.empty())
        return int64_data;
    if (dtype != DType::Int64 || !mapped_data || mapped_size % sizeof(int64_t) != 0 || reinterpret_cast<uintptr_t>(mapped_data.get()) % alignof(int64_t) != 0)
    {
        return {};
    }
    return {reinterpret_cast<const int64_t*>(mapped_data.get()), static_cast<size_t>(mapped_size / sizeof(int64_t))};
}

inline Span<const int8_t> TensorData::int8_values() const noexcept
{
    if (!int8_data.empty())
        return int8_data;
    if (dtype != DType::Int8 || !mapped_data)
    {
        return {};
    }
    return {reinterpret_cast<const int8_t*>(mapped_data.get()), static_cast<size_t>(mapped_size)};
}

inline Span<const uint8_t> TensorData::qnk_values() const noexcept
{
    if (!is_qnk_dtype(dtype))
        return {};
    if (!quantized_data.empty())
        return quantized_data;
    if (!mapped_data)
        return {};
    return {mapped_data.get(), static_cast<size_t>(mapped_size)};
}

inline Span<const uint8_t> TensorData::int4_values() const noexcept
{
    if (dtype != DType::Int4)
        return {};
    if (!quantized_data.empty())
        return quantized_data;
    if (!mapped_data)
        return {};
    return {mapped_data.get(), static_cast<size_t>(mapped_size)};
}

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_TYPES_H
