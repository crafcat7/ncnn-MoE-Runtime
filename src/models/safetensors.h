#ifndef NCNN_MOE_SAFETENSORS_H
#define NCNN_MOE_SAFETENSORS_H

#include "ncnn/moe/compat.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#define NCNN_MOE_SAFETENSOR_DEFER_MXFP4_BIT      0
#define NCNN_MOE_SAFETENSOR_CONVERT_F32_BF16_BIT 1

namespace ncnn {
namespace moe {

class GgufArchive;
struct GgufTensorInfo;
struct GgufTensorTransform;

struct SafetensorInfo
{
    SafetensorInfo() = default;
    SafetensorInfo(const WeightFile& file, std::string type, std::vector<uint32_t> dims,
                   uint64_t start, uint64_t bytes)
        : path(file), dtype(std::move(type)), shape(std::move(dims)), offset(start), size(bytes)
    {
    }

    explicit SafetensorInfo(const GgufTensorInfo& info);
    SafetensorInfo(const GgufTensorInfo& info, std::vector<uint32_t> dims, uint64_t start, uint64_t bytes);

    bool is_bfloat16() const noexcept
    {
        return dtype == "BF16";
    }

    bool is_bytes() const noexcept
    {
        return dtype == "U8";
    }

    WeightFile path;
    std::string dtype;
    std::vector<uint32_t> shape;
    uint64_t offset = 0;
    uint64_t size = 0;
    // Keep the decoded type for GGUF aliases, including raw U8 block ranges.
    Optional<DType> gguf_dtype;
    std::shared_ptr<const GgufTensorTransform> transform;
};

enum class GgufValueTransform
{
    None,
    SubtractOne,
    LogNegative
};

struct GgufTensorTransform
{
    // Raw ranges, with transform unset. Multiple matrices concatenate rows.
    std::vector<SafetensorInfo> sources;
    // Destination row/column -> stored row/column for floating-point tensors.
    std::vector<uint32_t> row_indices;
    std::vector<uint32_t> column_indices;
    // Stored quantized input column -> logical input column; blocks stay raw.
    std::vector<uint32_t> input_column_indices;
    GgufValueTransform value_transform = GgufValueTransform::None;
    std::vector<int64_t> generated_i64;
};

enum SafetensorLoadFlag : uint32_t
{
    // Defers native MXFP4 and Qn_K expert ranges until cache admission.
    SafetensorLoadDeferMxfp4Data = UINT32_C(1) << NCNN_MOE_SAFETENSOR_DEFER_MXFP4_BIT,
    // Converts stored F32 floating weights to BFloat16 during loading.
    SafetensorLoadConvertFloat32ToBFloat16 = UINT32_C(1) << NCNN_MOE_SAFETENSOR_CONVERT_F32_BF16_BIT
};

class SafetensorsArchive
{
public:
    NCNN_MOE_NODISCARD static Result<SafetensorsArchive> open(const FilePath& root, StringView manifest_json = {});
    NCNN_MOE_NODISCARD static Result<SafetensorsArchive> from_gguf(const GgufArchive& source);
    NCNN_MOE_NODISCARD static Result<SafetensorsArchive> open_file(const FilePath& path);
    NCNN_MOE_NODISCARD const SafetensorInfo* find(const std::string& name) const;
    // Resolve a whole bank once. Packed overrides still use the original name.
    struct Bank
    {
        std::string name;
        const SafetensorInfo* info;
    };

    NCNN_MOE_NODISCARD Bank bank(std::string name) const
    {
        const SafetensorInfo* info = find(name);
        return {std::move(name), info};
    }

    NCNN_MOE_NODISCARD bool contains_tensor(const std::string& name, bool include_metadata = false) const;
    NCNN_MOE_NODISCARD bool has_native_quantized_tensors() const noexcept
    {
        return gguf_source || native;
    }
    NCNN_MOE_NODISCARD bool has_int4_experts() const noexcept
    {
        return int4_experts;
    }
    NCNN_MOE_NODISCARD bool has_float8_tensors() const noexcept
    {
        return float8;
    }
    // A missing weight can use the descriptor default. Invalid weights still fail.
    NCNN_MOE_NODISCARD Result<DType> tensor_dtype(const std::string& name, Optional<DType> fallback = nullopt, uint32_t flags = 0) const;
    NCNN_MOE_NODISCARD Result<DType> matrix_dtype(const std::string& name, uint32_t rows, uint32_t columns, DType fallback) const;
    NCNN_MOE_NODISCARD Result<void> check_bytes(const std::string& name, std::initializer_list<uint32_t> shape, const char* description) const;
    NCNN_MOE_NODISCARD Result<std::shared_ptr<const uint8_t>> map_bfloat16_bank(const std::string& name, uint32_t count, uint32_t rows, uint32_t columns) const;
    NCNN_MOE_NODISCARD Result<TensorData> load_tensor(const std::string& name, uint32_t flags = 0) const;
    NCNN_MOE_NODISCARD Result<TensorData> load_float32_tensor(const std::string& name, bool allow_other = false) const;
    NCNN_MOE_NODISCARD Result<TensorData> load_bfloat16_slice(const Bank& source, uint32_t index, std::vector<uint32_t> shape) const;
    NCNN_MOE_NODISCARD Result<TensorData> load_float8_tensor(const std::string& weight_name, const std::string& scale_name) const;
    // Detect native GGML Expert banks by byte count and, for GGUF, the original
    // encoding. Equal byte counts do not make IQ4_NL and Q4_K interchangeable.
    NCNN_MOE_NODISCARD Optional<DType> find_qnk_expert_dtype(const std::string& name,
                                                             uint32_t expert_count,
                                                             uint32_t rows,
                                                             uint32_t columns, const SafetensorInfo* source = nullptr) const;
    // Load a raw native GGML block-quantized matrix from the source checkpoint.
    NCNN_MOE_NODISCARD Result<TensorData> load_qnk_tensor(const std::string& name, DType dtype, uint32_t rows, uint32_t columns, uint32_t flags = 0, const SafetensorInfo* source = nullptr) const;
    // Load one Expert slice from a bank tensor.
    NCNN_MOE_NODISCARD Result<TensorData> load_qnk_expert(const Bank& source, DType dtype, uint32_t expert_id, uint32_t expert_count,
                                                          uint32_t rows, uint32_t columns, uint32_t flags = 0) const;
    NCNN_MOE_NODISCARD Result<TensorData> load_mxfp4_tensor(const std::string& blocks_name, const std::string& scales_name, uint32_t rows, uint32_t columns, uint32_t flags = 0) const;
    NCNN_MOE_NODISCARD Result<TensorData> load_mxfp4(const std::string& gate_blocks_name, const std::string& gate_scales_name,
                                                     const std::string& up_blocks_name, const std::string& up_scales_name,
                                                     uint32_t rows, uint32_t columns, uint32_t flags = 0) const;
    NCNN_MOE_NODISCARD Result<TensorData> load_mxfp4_expert(const Bank& data, const Bank& scale, std::string& key, uint32_t expert_id, uint32_t rows, uint32_t columns, uint32_t flags) const;

private:
    NCNN_MOE_NODISCARD static Result<TensorData> load_gguf_source(SafetensorInfo info,
                                                                  Optional<uint32_t> slice,
                                                                  bool preserve_float32);
    NCNN_MOE_NODISCARD Result<TensorData> load_gguf_tensor(const SafetensorInfo& info,
                                                           Optional<uint32_t> slice = nullopt,
                                                           std::vector<uint32_t> shape = {},
                                                           bool preserve_float32 = false) const;
    NCNN_MOE_NODISCARD Result<void> index(bool validate);
    NCNN_MOE_NODISCARD const SafetensorInfo* find_qweight(const std::string& name) const;
    bool find_metadata(const std::string& name, const SafetensorInfo** fields) const;
    NCNN_MOE_NODISCARD Result<TensorData> load_int4_tensor(const std::string& name, const SafetensorInfo& source) const;

    std::unordered_map<std::string, SafetensorInfo> tensors;
    std::string quant_method;
    int64_t quant_group_size = 0;
    bool quant_desc_act = false;
    bool gguf_source = false;
    uint8_t metadata = 0;
    bool qweights = false;
    bool packed = false;
    bool native = false;
    bool int4_experts = false;
    bool float8 = false;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_SAFETENSORS_H
