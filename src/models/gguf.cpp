#include "gguf.h"
#include "kernels/qnk.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <limits>
#include <utility>

namespace ncnn {
namespace moe {

Optional<uint64_t> GgufMetadataValue::unsigned_integer() const noexcept
{
    if (value_kind == ValueKind::Uint64)
        return u64_val;
    if (value_kind == ValueKind::Int64 && i64_val >= 0)
        return static_cast<uint64_t>(i64_val);
    return nullopt;
}

Optional<int64_t> GgufMetadataValue::integer() const noexcept
{
    if (value_kind == ValueKind::Int64)
        return i64_val;
    if (value_kind == ValueKind::Uint64 && u64_val <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        return static_cast<int64_t>(u64_val);
    return nullopt;
}

Optional<double> GgufMetadataValue::number() const noexcept
{
    if (value_kind == ValueKind::Float64)
        return f64_val;
    if (value_kind == ValueKind::Uint64)
        return static_cast<double>(u64_val);
    if (value_kind == ValueKind::Int64)
        return static_cast<double>(i64_val);
    return nullopt;
}

Optional<bool> GgufMetadataValue::boolean() const noexcept
{
    if (value_kind == ValueKind::Bool)
        return bool_val;
    return nullopt;
}

const std::string* GgufMetadataValue::string() const noexcept
{
    return value_kind == ValueKind::String ? &str_val : nullptr;
}

const GgufMetadataValue::Array* GgufMetadataValue::array() const noexcept
{
    return value_kind == ValueKind::Array ? &arr_val : nullptr;
}

bool GgufMetadataValue::operator==(const GgufMetadataValue& other) const
{
    if (type != other.type || array_type != other.array_type || value_kind != other.value_kind)
        return false;
    switch (value_kind)
    {
    case ValueKind::Uint64:
        return u64_val == other.u64_val;
    case ValueKind::Int64:
        return i64_val == other.i64_val;
    case ValueKind::Float64:
        return f64_val == other.f64_val;
    case ValueKind::Bool:
        return bool_val == other.bool_val;
    case ValueKind::String:
        return str_val == other.str_val;
    case ValueKind::Array:
        return arr_val == other.arr_val;
    }
    return false;
}

bool GgufMetadataValue::operator!=(const GgufMetadataValue& other) const
{
    return !(*this == other);
}

static const uint64_t maximum_header_size = UINT64_C(256) * 1024 * 1024;
static const uint64_t maximum_string_size = UINT64_C(16) * 1024 * 1024;
static const uint64_t maximum_metadata_values = UINT64_C(4) * 1024 * 1024;
static const uint64_t maximum_tensor_count = UINT64_C(1024) * 1024;

class GgufReader
{
public:
    GgufReader(const FilePath& path, uint64_t size)
        : stream(fs_open_ifstream(path, std::ios::binary)), file_size(size), source(path)
    {
        if (!stream)
            fail("cannot open GGUF file", ErrorCode::IoError);
    }

    bool read_unsigned(uint64_t& value, size_t bytes)
    {
        std::array<uint8_t, 8> buffer{};
        if (bytes > buffer.size() || !read_bytes(buffer.data(), bytes))
            return false;
        value = 0;
        for (size_t i = 0; i < bytes; ++i)
            value |= static_cast<uint64_t>(buffer[i]) << (i * 8);
        return true;
    }

    bool read_string(std::string& value, uint64_t maximum = maximum_string_size)
    {
        uint64_t length = 0;
        if (!read_unsigned(length, 8))
            return false;
        if (length > maximum || length > remaining())
            return fail("GGUF string exceeds its bounded header range");
        value.resize(static_cast<size_t>(length));
        return length == 0 || read_bytes(&value[0], static_cast<size_t>(length));
    }

    bool read_bytes(void* destination, size_t bytes)
    {
        if (!failure.message.empty())
            return false;
        if (bytes > remaining())
            return fail("truncated or oversized GGUF header");
        if (bytes != 0)
        {
            stream.read(static_cast<char*>(destination), static_cast<std::streamsize>(bytes));
            if (!stream)
                return fail("cannot read GGUF header", ErrorCode::IoError);
        }
        position += bytes;
        return true;
    }

    bool fail(const std::string& message, ErrorCode code = ErrorCode::InvalidModel)
    {
        if (failure.message.empty())
            failure = Error{code, message + ": " + source.string()};
        return false;
    }

    NCNN_MOE_NODISCARD uint64_t offset() const noexcept
    {
        return position;
    }

    NCNN_MOE_NODISCARD uint64_t remaining() const noexcept
    {
        return position < std::min(file_size, maximum_header_size)
                   ? std::min(file_size, maximum_header_size) - position
                   : 0;
    }

    NCNN_MOE_NODISCARD const Error& error() const noexcept
    {
        return failure;
    }

private:
    std::ifstream stream;
    uint64_t file_size;
    FilePath source;
    uint64_t position = 0;
    Error failure;
};

static bool read_metadata_value(GgufReader& reader, uint64_t type,
                                GgufMetadataValue& result, uint64_t& value_count)
{
    if (type > static_cast<uint32_t>(GgufMetadataType::Float64)
        || value_count >= maximum_metadata_values)
        return reader.fail("invalid GGUF metadata type or value count");
    ++value_count;
    result.type = static_cast<GgufMetadataType>(type);
    if (result.type == GgufMetadataType::String)
    {
        std::string text;
        if (!reader.read_string(text))
            return false;
        result.value_kind = GgufMetadataValue::ValueKind::String;
        result.str_val = std::move(text);
        return true;
    }
    if (result.type == GgufMetadataType::Array)
    {
        uint64_t element_type = 0;
        uint64_t count = 0;
        if (!reader.read_unsigned(element_type, 4) || !reader.read_unsigned(count, 8))
            return false;
        if (element_type > static_cast<uint32_t>(GgufMetadataType::Float64)
            || element_type == static_cast<uint32_t>(GgufMetadataType::Array)
            || count > maximum_metadata_values - value_count || count > reader.remaining())
            return reader.fail("invalid GGUF metadata array type or length");
        result.array_type = static_cast<GgufMetadataType>(element_type);
        GgufMetadataValue::Array values;
        values.reserve(static_cast<size_t>(count));
        for (uint64_t i = 0; i < count; ++i)
        {
            GgufMetadataValue value;
            if (!read_metadata_value(reader, element_type, value, value_count))
                return false;
            values.push_back(std::move(value));
        }
        result.value_kind = GgufMetadataValue::ValueKind::Array;
        result.arr_val = std::move(values);
        return true;
    }
    static const size_t scalar_sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    uint64_t raw = 0;
    if (!reader.read_unsigned(raw, scalar_sizes[type]))
        return false;
    switch (result.type)
    {
    case GgufMetadataType::Int8:
        result.value_kind = GgufMetadataValue::ValueKind::Int64;
        result.i64_val = static_cast<int64_t>(bit_cast_u8_to_i8(static_cast<uint8_t>(raw)));
        break;
    case GgufMetadataType::Int16:
        result.value_kind = GgufMetadataValue::ValueKind::Int64;
        result.i64_val = static_cast<int64_t>(bit_cast_u16_to_i16(static_cast<uint16_t>(raw)));
        break;
    case GgufMetadataType::Int32:
        result.value_kind = GgufMetadataValue::ValueKind::Int64;
        result.i64_val = static_cast<int64_t>(bit_cast_u32_to_i32(static_cast<uint32_t>(raw)));
        break;
    case GgufMetadataType::Int64:
        result.value_kind = GgufMetadataValue::ValueKind::Int64;
        result.i64_val = bit_cast_u64_to_i64(raw);
        break;
    case GgufMetadataType::Float32:
        result.value_kind = GgufMetadataValue::ValueKind::Float64;
        result.f64_val = static_cast<double>(bit_cast_u32_to_f32(static_cast<uint32_t>(raw)));
        break;
    case GgufMetadataType::Float64:
        result.value_kind = GgufMetadataValue::ValueKind::Float64;
        result.f64_val = bit_cast_u64_to_f64(raw);
        break;
    case GgufMetadataType::Bool:
        if (raw > 1)
            return reader.fail("invalid GGUF boolean value");
        result.value_kind = GgufMetadataValue::ValueKind::Bool;
        result.bool_val = raw != 0;
        break;
    default:
        result.value_kind = GgufMetadataValue::ValueKind::Uint64;
        result.u64_val = raw;
        break;
    }
    return true;
}

struct ParsedGguf
{
    std::unordered_map<std::string, GgufMetadataValue> metadata;
    std::vector<std::pair<std::string, GgufTensorInfo>> tensors;
};

Optional<DType> gguf_dtype(uint32_t type) noexcept
{
    switch (type)
    {
    case 0: return DType::Float32;
    case 1: return DType::Float16;
    case 2: return DType::Q4_0;
    case 3: return DType::Q4_1;
    case 6: return DType::Q5_0;
    case 7: return DType::Q5_1;
    case 8: return DType::Q8_0;
    case 10: return DType::Q2K;
    case 11: return DType::Q3K;
    case 12: return DType::Q4K;
    case 13: return DType::Q5K;
    case 14: return DType::Q6K;
    case 15: return DType::Q8K;
    case 16: return DType::IQ2XXS;
    case 17: return DType::IQ2XS;
    case 18: return DType::IQ3XXS;
    case 19: return DType::IQ1S;
    case 20: return DType::IQ4NL;
    case 21: return DType::IQ3S;
    case 22: return DType::IQ2S;
    case 23: return DType::IQ4XS;
    case 26: return DType::Int32;
    case 29: return DType::IQ1M;
    case 30: return DType::BFloat16;
    case 34: return DType::TQ1_0;
    case 35: return DType::TQ2_0;
    case 39: return DType::MxFp4;
    case 40: return DType::NvFp4;
    case 41: return DType::Q1_0;
    case 42: return DType::Q2_0;
    default: return {};
    }
}

static Result<ParsedGguf> parse_gguf(const FilePath& path, uint32_t file_id)
{
    uint64_t file_size = 0;
    if (!fs_file_size(path, &file_size))
        return Error{ErrorCode::IoError, "cannot inspect GGUF file: " + path.string()};
    const WeightFile file(path, file_id);
    GgufReader reader(path, file_size);
    std::array<char, 4> magic{};
    uint64_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_count = 0;
    if (!reader.read_bytes(magic.data(), magic.size()) || !reader.read_unsigned(version, 4)
        || !reader.read_unsigned(tensor_count, 8) || !reader.read_unsigned(metadata_count, 8))
        return reader.error();
    if (magic != std::array<char, 4>{'G', 'G', 'U', 'F'} || version != 3)
        return Error{ErrorCode::UnsupportedModel, "GGUF requires version 3 little-endian encoding: " + path.string()};
    if (tensor_count > maximum_tensor_count || tensor_count > reader.remaining() / 24
        || metadata_count > maximum_metadata_values || metadata_count > reader.remaining() / 13)
        return Error{ErrorCode::InvalidModel, "invalid GGUF tensor or metadata count: " + path.string()};
    ParsedGguf parsed;
    uint64_t value_count = 0;
    for (uint64_t i = 0; i < metadata_count; ++i)
    {
        std::string key;
        uint64_t type = 0;
        GgufMetadataValue value;
        if (!reader.read_string(key, 1024) || !reader.read_unsigned(type, 4)
            || !read_metadata_value(reader, type, value, value_count))
            return reader.error();
        if (key.empty() || key.find('\0') != std::string::npos || !parsed.metadata.emplace(std::move(key), std::move(value)).second)
            return Error{ErrorCode::InvalidModel, "empty or duplicate GGUF metadata key: " + path.string()};
    }
    uint64_t alignment = 32;
    const auto found_alignment = parsed.metadata.find("general.alignment");
    if (found_alignment != parsed.metadata.end())
    {
        const auto value = found_alignment->second.unsigned_integer();
        if (!value || *value == 0 || *value > 1024 * 1024 || (*value & (*value - 1)) != 0)
            return Error{ErrorCode::InvalidModel, "invalid GGUF tensor alignment: " + path.string()};
        alignment = *value;
    }
    parsed.tensors.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i)
    {
        GgufTensorInfo tensor;
        tensor.path = file;
        std::string name;
        uint64_t dimensions = 0;
        if (!reader.read_string(name, 1024) || !reader.read_unsigned(dimensions, 4))
            return reader.error();
        if (name.empty() || name.find('\0') != std::string::npos || dimensions == 0 || dimensions > 4)
            return Error{ErrorCode::InvalidModel, "invalid GGUF tensor name or dimension count: " + path.string()};
        uint64_t elements = 1;
        for (uint64_t dimension = 0; dimension < dimensions; ++dimension)
        {
            uint64_t extent = 0;
            if (!reader.read_unsigned(extent, 8))
                return reader.error();
            if (extent == 0 || extent > std::numeric_limits<uint32_t>::max() || elements > std::numeric_limits<uint64_t>::max() / extent)
                return Error{ErrorCode::InvalidModel, "invalid GGUF tensor shape: " + name};
            elements *= extent;
            tensor.shape.push_back(static_cast<uint32_t>(extent));
        }
        std::reverse(tensor.shape.begin(), tensor.shape.end());
        uint64_t type = 0;
        if (!reader.read_unsigned(type, 4) || !reader.read_unsigned(tensor.offset, 8))
            return reader.error();
        const auto dtype = gguf_dtype(static_cast<uint32_t>(type));
        if (!dtype)
            return Error{ErrorCode::UnsupportedModel, "unsupported GGUF tensor type: " + std::to_string(type)};
        tensor.dtype = *dtype;
        if (is_qnk_dtype(*dtype) || *dtype == DType::MxFp4)
        {
            const uint32_t columns = tensor.shape.back();
            tensor.size = block_storage_bytes(*dtype, elements / columns, columns);
        }
        else
        {
            const uint32_t bytes = *dtype == DType::Float32 || *dtype == DType::Int32 ? 4 : 2;
            if (elements <= std::numeric_limits<uint64_t>::max() / bytes)
                tensor.size = elements * bytes;
        }
        if (!tensor.size || tensor.offset % alignment != 0)
            return Error{ErrorCode::InvalidModel, "invalid GGUF quantized shape or tensor offset: " + name};
        parsed.tensors.emplace_back(std::move(name), std::move(tensor));
    }
    const uint64_t padding = reader.offset() % alignment == 0 ? 0 : alignment - reader.offset() % alignment;
    if (reader.offset() > file_size || padding > file_size - reader.offset())
        return Error{ErrorCode::InvalidModel, "truncated GGUF tensor data alignment: " + path.string()};
    const uint64_t data_offset = reader.offset() + padding;
    for (auto& entry : parsed.tensors)
    {
        const std::string& name = entry.first;
        GgufTensorInfo& tensor = entry.second;
        if (tensor.offset > file_size - data_offset || tensor.size > file_size - data_offset - tensor.offset)
            return Error{ErrorCode::InvalidModel, "truncated GGUF tensor payload: " + name};
        tensor.offset += data_offset;
    }
    std::vector<const GgufTensorInfo*> ranges;
    ranges.reserve(parsed.tensors.size());
    for (const auto& entry : parsed.tensors)
    {
        (void)entry.first;
        ranges.push_back(&entry.second);
    }
    std::sort(ranges.begin(), ranges.end(), [](const GgufTensorInfo* left, const GgufTensorInfo* right) { return left->offset < right->offset; });
    for (size_t i = 1; i < ranges.size(); ++i)
    {
        if (ranges[i - 1]->size > ranges[i]->offset - ranges[i - 1]->offset)
            return Error{ErrorCode::InvalidModel, "overlapping GGUF tensor payloads: " + path.string()};
    }
    return parsed;
}

static bool gguf_extension(const FilePath& path)
{
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return extension == ".gguf";
}

static bool is_mmproj_name(const FilePath& path)
{
    if (!gguf_extension(path))
        return false;
    std::string name = path.filename().string();
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name.find("mmproj") != std::string::npos;
}

Optional<FilePath> discover_mmproj_gguf(const FilePath& path)
{
    const FilePath dir = fs_is_directory(path) ? path : path.parent_path();
    if (dir.empty() || !fs_is_directory(dir))
        return nullopt;
    std::vector<FilePath> entries;
    if (!fs_list_directory(dir, &entries))
        return nullopt;
    std::vector<FilePath> found;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        if (fs_is_regular_file(entries[i]) && is_mmproj_name(entries[i]))
            found.push_back(entries[i]);
    }
    if (found.size() != 1)
        return nullopt;
    return found.front();
}

static bool gguf_split(StringView name, uint32_t& count,
                       StringView* prefix = nullptr, uint32_t* index = nullptr)
{
    const size_t suffix_size = 20;
    if (name.size() <= suffix_size)
        return false;
    const size_t prefix_size = name.size() - suffix_size;
    if (name[prefix_size] != '-')
        return false;
    const StringView separator = "-of-";
    for (size_t i = 0; i < separator.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(name[prefix_size + 6 + i])) != separator[i])
            return false;
    const StringView extension = ".gguf";
    for (size_t i = 0; i < extension.size(); ++i)
    {
        if (std::tolower(static_cast<unsigned char>(name[name.size() - extension.size() + i])) != extension[i])
            return false;
    }
    const StringView index_text = name.substr(prefix_size + 1, 5);
    const StringView count_text = name.substr(prefix_size + 10, 5);
    uint32_t parsed_index = 0;
    uint32_t parsed_count = 0;
    for (size_t i = 0; i < 5; ++i)
    {
        const char index_digit = index_text[i];
        const char count_digit = count_text[i];
        if (index_digit < '0' || index_digit > '9' || count_digit < '0' || count_digit > '9')
            return false;
        parsed_index = parsed_index * 10 + static_cast<uint32_t>(index_digit - '0');
        parsed_count = parsed_count * 10 + static_cast<uint32_t>(count_digit - '0');
    }
    count = parsed_count;
    if (prefix)
        *prefix = name.substr(0, prefix_size);
    if (index)
        *index = parsed_index;
    return true;
}

static Result<FilePath> discover_gguf(const FilePath& path)
{
    if (fs_is_regular_file(path))
    {
        if (!gguf_extension(path))
            return Error{ErrorCode::InvalidArgument, "GGUF source must be a .gguf file: " + path.string()};
        return path;
    }
    if (!fs_is_directory(path))
        return Error{ErrorCode::IoError, "cannot inspect GGUF source: " + path.string()};
    std::vector<FilePath> entries;
    if (!fs_list_directory(path, &entries))
        return Error{ErrorCode::IoError, "cannot enumerate GGUF source: " + path.string()};
    std::vector<FilePath> candidates;
    std::vector<FilePath> all_gguf;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        if (fs_is_regular_file(entries[i]) && gguf_extension(entries[i]))
        {
            all_gguf.push_back(entries[i]);
            if (!is_mmproj_name(entries[i]))
                candidates.push_back(entries[i]);
        }
    }
    if (candidates.empty())
        candidates = std::move(all_gguf);
    if (candidates.empty())
        return Error{ErrorCode::InvalidModel, "model directory contains no GGUF files: " + path.string()};
    std::sort(candidates.begin(), candidates.end());
    const std::string first_name = candidates.front().filename().string();
    StringView first_prefix;
    uint32_t first_count = 0;
    const bool split = gguf_split(first_name, first_count, &first_prefix);
    for (size_t i = 1; i < candidates.size(); ++i)
    {
        const std::string name = candidates[i].filename().string();
        StringView current_prefix;
        uint32_t current_count = 0;
        if (!split || !gguf_split(name, current_count, &current_prefix)
            || candidates[i].parent_path() != candidates.front().parent_path()
            || current_prefix != first_prefix || current_count != first_count)
            return Error{ErrorCode::InvalidArgument, "multiple GGUF packages found; select a .gguf file or package directory explicitly: " + path.string()};
    }
    return candidates.front();
}

static Optional<uint64_t> metadata_integer(const ParsedGguf& parsed, const std::string& key)
{
    const auto found = parsed.metadata.find(key);
    return found == parsed.metadata.end() ? nullopt : found->second.unsigned_integer();
}

Result<GgufArchive> GgufArchive::open(const FilePath& root_or_file)
{
    FilePath absolute;
    if (!fs_absolute(root_or_file, &absolute))
        return Error{ErrorCode::IoError, "cannot resolve GGUF source: " + root_or_file.string()};
    auto discovered = discover_gguf(absolute);
    if (!discovered)
        return discovered.error();
    uint32_t split_count = 0;
    uint32_t split_index = 0;
    const std::string filename = discovered.value().filename().string();
    const bool numbered = gguf_split(filename, split_count, nullptr, &split_index);
    auto initial = parse_gguf(discovered.value(), numbered && split_index ? split_index - 1 : 0);
    if (!initial)
        return initial.error();
    const auto count_value = metadata_integer(initial.value(), "split.count");
    if (initial.value().metadata.find("split.count") != initial.value().metadata.end() && !count_value)
        return Error{ErrorCode::InvalidModel, "GGUF split.count must be an unsigned integer"};
    const uint64_t count = count_value.value_or(1);
    if (count == 0 || count > 99999)
        return Error{ErrorCode::InvalidModel, "invalid GGUF split.count"};
    uint64_t selected_index = 0;
    if (numbered)
    {
        selected_index = split_index;
        if (selected_index == 0 || selected_index > count || split_count != count)
            return Error{ErrorCode::InvalidModel, "GGUF split filename disagrees with split.count"};
        --selected_index;
    }
    else if (count != 1)
        return Error{ErrorCode::InvalidModel, "split GGUF requires standard -00001-of-000NN.gguf filenames"};
    const auto total = metadata_integer(initial.value(), "split.tensors.count");
    if ((count != 1 && !total) || (initial.value().metadata.find("split.tensors.count") != initial.value().metadata.end() && !total))
        return Error{ErrorCode::InvalidModel, "invalid or missing GGUF split.tensors.count"};
    if (total && *total > maximum_tensor_count)
        return Error{ErrorCode::InvalidModel, "GGUF package exceeds the tensor count limit"};

    GgufArchive archive;
    uint64_t metadata_value_count = 0;
    for (uint64_t index = 0; index < count; ++index)
    {
        FilePath path = discovered.value();
        if (numbered)
        {
            const std::string number = std::to_string(index + 1);
            std::string shard_name = filename;
            shard_name.replace(filename.size() - 19, 5, std::string(5 - number.size(), '0') + number);
            path = path.parent_path() / shard_name;
        }
        auto shard = index == selected_index ? std::move(initial) : parse_gguf(path, static_cast<uint32_t>(index));
        if (!shard)
            return shard.error();
        const ParsedGguf& parsed = shard.value();
        if (metadata_integer(parsed, "split.count").value_or(1) != count
            || (count != 1 && metadata_integer(parsed, "split.no") != index)
            || (parsed.metadata.find("split.no") != parsed.metadata.end() && metadata_integer(parsed, "split.no") != index)
            || metadata_integer(parsed, "split.tensors.count") != total)
            return Error{ErrorCode::InvalidModel, "inconsistent GGUF shard metadata: " + path.string()};
        if (parsed.tensors.size() > maximum_tensor_count - archive.tensors.size())
            return Error{ErrorCode::InvalidModel, "GGUF package exceeds the tensor count limit"};
        for (auto& entry : shard.value().metadata)
        {
            const std::string& key = entry.first;
            GgufMetadataValue& value = entry.second;
            if (key == "split.no")
                continue;
            const auto found = archive.metadata.find(key);
            if (found != archive.metadata.end() && found->second != value)
                return Error{ErrorCode::InvalidModel, "GGUF shards disagree on metadata: " + key};
            if (found == archive.metadata.end())
            {
                // Nested arrays are rejected by the reader. Count the array
                // itself and every primitive once across distinct keys.
                const auto* values = value.array();
                const uint64_t size = values ? static_cast<uint64_t>(values->size()) + 1 : 1;
                if (size > maximum_metadata_values - metadata_value_count)
                    return Error{ErrorCode::InvalidModel, "GGUF package exceeds the metadata value limit"};
                metadata_value_count += size;
                archive.metadata.emplace(key, std::move(value));
            }
        }
        for (auto& entry : shard.value().tensors)
        {
            auto result = archive.tensors.emplace(std::move(entry.first), std::move(entry.second));
            if (!result.second)
                return Error{ErrorCode::InvalidModel, "duplicate GGUF tensor name: " + result.first->first};
        }
    }
    if (total && *total != archive.tensors.size())
        return Error{ErrorCode::InvalidModel, "GGUF split.tensors.count disagrees with tensor descriptors"};
    return archive;
}

const GgufTensorInfo* GgufArchive::find(const std::string& name) const noexcept
{
    const auto found = tensors.find(name);
    return found == tensors.end() ? nullptr : &found->second;
}

const GgufMetadataValue* GgufArchive::find_metadata(const std::string& key) const noexcept
{
    const auto found = metadata.find(key);
    return found == metadata.end() ? nullptr : &found->second;
}

const std::unordered_map<std::string, GgufTensorInfo>& GgufArchive::tensor_infos() const noexcept
{
    return tensors;
}

const std::unordered_map<std::string, GgufMetadataValue>& GgufArchive::metadata_values() const noexcept
{
    return metadata;
}

} // namespace moe
} // namespace ncnn
