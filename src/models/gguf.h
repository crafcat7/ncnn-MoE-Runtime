#ifndef NCNN_MOE_GGUF_H
#define NCNN_MOE_GGUF_H

#include "ncnn/moe/compat.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ncnn {
namespace moe {

enum class GgufMetadataType : uint32_t
{
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12
};

struct GgufMetadataValue
{
    enum class ValueKind : uint8_t
    {
        Uint64,
        Int64,
        Float64,
        Bool,
        String,
        Array
    };
    typedef std::vector<GgufMetadataValue> Array;
    GgufMetadataType type = GgufMetadataType::Uint8;
    GgufMetadataType array_type = GgufMetadataType::Uint8;
    ValueKind value_kind = ValueKind::Uint64;
    uint64_t u64_val = 0;
    int64_t i64_val = 0;
    double f64_val = 0.0;
    bool bool_val = false;
    std::string str_val;
    Array arr_val;

    NCNN_MOE_NODISCARD Optional<uint64_t> unsigned_integer() const noexcept;
    NCNN_MOE_NODISCARD Optional<int64_t> integer() const noexcept;
    NCNN_MOE_NODISCARD Optional<double> number() const noexcept;
    NCNN_MOE_NODISCARD Optional<bool> boolean() const noexcept;
    NCNN_MOE_NODISCARD const std::string* string() const noexcept;
    NCNN_MOE_NODISCARD const Array* array() const noexcept;
    bool operator==(const GgufMetadataValue& other) const;
    bool operator!=(const GgufMetadataValue& other) const;
};

NCNN_MOE_NODISCARD Optional<DType> gguf_dtype(uint32_t type) noexcept;
NCNN_MOE_NODISCARD Optional<FilePath> discover_mmproj_gguf(const FilePath& path);

struct GgufTensorInfo
{
    WeightFile path;
    DType dtype = DType::Float32;
    // GGUF stores the contiguous dimension first; runtime shapes reverse it.
    std::vector<uint32_t> shape;
    uint64_t offset = 0;
    uint64_t size = 0;
};

class GgufArchive
{
public:
    // Accept one file (including any standard split shard) or a directory
    // containing one GGUF package. Subdirectories are not searched.
    NCNN_MOE_NODISCARD static Result<GgufArchive> open(const FilePath& root_or_file);
    NCNN_MOE_NODISCARD const GgufTensorInfo* find(const std::string& name) const noexcept;
    NCNN_MOE_NODISCARD const GgufMetadataValue* find_metadata(const std::string& key) const noexcept;
    NCNN_MOE_NODISCARD const std::unordered_map<std::string, GgufTensorInfo>& tensor_infos() const noexcept;
    NCNN_MOE_NODISCARD const std::unordered_map<std::string, GgufMetadataValue>& metadata_values() const noexcept;

private:
    std::unordered_map<std::string, GgufTensorInfo> tensors;
    std::unordered_map<std::string, GgufMetadataValue> metadata;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GGUF_H
