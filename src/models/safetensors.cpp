#include "safetensors.h"
#include "ggufmodel.h"
#include "json.h"
#include "kernels/bfloat16.h"
#include "kernels/int4.h"
#include "kernels/qnk.h"
#include "kernels/mxfp4.h"
#include "ncnn/moe/platform.h"
#include "storage/mappedfile.h"
#include "storage/weightstore.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <cmath>
#include <limits>
#include <sstream>
#include <utility>

namespace ncnn {
namespace moe {

struct SourceQuantizationConfig
{
    std::string method;
    int64_t group_size = 0;
    bool desc_act = false;
    bool symmetric = true;
};

static std::string lower_quant(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

static Result<SourceQuantizationConfig> parse_quant_config(StringView json)
{
    if (json.empty() || json.front() != '{')
        return Error{ErrorCode::InvalidModel, "quantization_config must be an object"};
    SourceQuantizationConfig config;
    const auto method = json_string(json, "quant_method");
    if (!method)
        return config;
    config.method = lower_quant(*method);
    if (config.method != "awq" && config.method != "gptq")
    {
        config.method.clear();
        return config;
    }
    const auto bits = json_integer(json, "bits");
    const auto w_bit = json_integer(json, "w_bit");
    const auto group = json_integer(json, "group_size");
    const auto q_group = json_integer(json, "q_group_size");
    if ((find_manifest_member(json, "bits") && !bits) || (find_manifest_member(json, "w_bit") && !w_bit)
        || (bits && w_bit && *bits != *w_bit) || bits.value_or(w_bit.value_or(0)) != 4
        || (find_manifest_member(json, "group_size") && !group) || (find_manifest_member(json, "q_group_size") && !q_group)
        || (group && q_group && *group != *q_group))
    {
        return Error{ErrorCode::UnsupportedModel, "AWQ/GPTQ require consistent 4-bit and group-size metadata"};
    }
    config.group_size = group.value_or(q_group.value_or(0));
    if (config.group_size == 0 || config.group_size < -1
        || (config.group_size > 0 && static_cast<uint64_t>(config.group_size) > std::numeric_limits<uint32_t>::max()))
    {
        return Error{ErrorCode::UnsupportedModel, "AWQ/GPTQ group_size must be positive or -1"};
    }
    if (const auto backend = find_manifest_member(json, "backend"))
    {
        if (*backend != "null" && json_string(json, "backend") != "auto"
            && json_string(json, "backend") != "auto_trainable")
        {
            return Error{ErrorCode::UnsupportedModel, "repacked AWQ/GPTQ backends are unsupported"};
        }
    }
    for (const char* key : {"modules_in_block_to_quantize", "dynamic"})
    {
        const auto value = find_manifest_member(json, key);
        if (value && *value != "null" && *value != "false" && *value != "{}" && *value != "[]" && *value != "0" && *value != "\"\"")
            return Error{ErrorCode::UnsupportedModel, "AWQ/GPTQ per-module quantization overrides are unsupported"};
    }
    if (config.method == "awq")
    {
        if ((find_manifest_member(json, "version") && (!json_string(json, "version") || lower_quant(*json_string(json, "version")) != "gemm"))
            || (find_manifest_member(json, "zero_point") && json_boolean(json, "zero_point") != true))
        {
            return Error{ErrorCode::UnsupportedModel, "only asymmetric AWQ GEMM checkpoints are supported"};
        }
    }
    else
    {
        if (find_manifest_member(json, "checkpoint_format")
            && (!json_string(json, "checkpoint_format") || lower_quant(*json_string(json, "checkpoint_format")) != "gptq"))
        {
            return Error{ErrorCode::UnsupportedModel, "only legacy GPTQ checkpoints are supported; GPTQ v2/Marlin are unsupported"};
        }
        for (const char* key : {"desc_act", "sym"})
        {
            if (find_manifest_member(json, key) && !json_boolean(json, key))
                return Error{ErrorCode::InvalidModel, "GPTQ desc_act/sym must be boolean"};
        }
        config.desc_act = json_boolean(json, "desc_act").value_or(false);
        config.symmetric = json_boolean(json, "sym").value_or(true);
        for (const char* key : {"is_marlin_format", "use_marlin"})
        {
            const auto value = find_manifest_member(json, key);
            if (value && *value != "false" && *value != "null")
                return Error{ErrorCode::UnsupportedModel, "Marlin GPTQ checkpoints are unsupported"};
        }
    }
    return config;
}

static Result<SourceQuantizationConfig> read_quant_config(const FilePath& root, StringView manifest_json)
{
    const FilePath path = root / "config.json";
    std::string owned_json;
    if (manifest_json.empty())
    {
        if (!fs_exists(path))
            return SourceQuantizationConfig{};
        std::ifstream stream = fs_open_ifstream(path, std::ios::binary);
        if (!stream)
            return Error{ErrorCode::IoError, "cannot read model config: " + path.string()};
        std::ostringstream buffer;
        buffer << stream.rdbuf();
        owned_json = buffer.str();
        manifest_json = owned_json;
    }
    const StringView json = manifest_json;
    size_t position = skip_space(json, 0);
    if (position >= json.size() || json[position] != '{' || !parse_json_value(json, position) || skip_space(json, position) != json.size())
        return Error{ErrorCode::InvalidModel, "invalid model config JSON: " + path.string()};
    const StringView object(json);
    const auto outer = find_manifest_member(object, "quantization_config");
    const auto text = find_manifest_member(object, "text_config");
    if (text && (text->empty() || text->front() != '{'))
        return Error{ErrorCode::InvalidModel, "model text_config must be an object"};
    const auto inner = text ? find_manifest_member(*text, "quantization_config") : nullopt;
    const auto selected = outer && *outer != "null" ? outer : inner;
    if (!selected || *selected == "null")
        return SourceQuantizationConfig{};
    auto config = parse_quant_config(*selected);
    if (!config)
        return config.error();
    if (outer && *outer != "null" && inner && *inner != "null")
    {
        auto nested = parse_quant_config(*inner);
        if (!nested)
            return nested.error();
        if (config.value().method != nested.value().method || config.value().group_size != nested.value().group_size
            || config.value().desc_act != nested.value().desc_act || config.value().symmetric != nested.value().symmetric)
        {
            return Error{ErrorCode::InvalidModel, "conflicting nested quantization_config"};
        }
    }
    return config;
}

static Result<std::vector<uint8_t>> read_range(const FilePath& path, uint64_t offset, uint64_t size)
{
    if (offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) || size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        return Error{ErrorCode::InvalidModel, "safetensors range is too large: " + path.string()};

    std::ifstream stream = fs_open_ifstream(path, std::ios::binary);
    if (!stream)
        return Error{ErrorCode::IoError, "cannot open safetensors shard: " + path.string()};
    stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!stream)
        return Error{ErrorCode::IoError, "cannot seek safetensors shard: " + path.string()};

    std::vector<uint8_t> data(static_cast<size_t>(size));
    if (size > 0 && !stream.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size)))
        return Error{ErrorCode::InvalidModel, "safetensors shard is truncated: " + path.string()};
    return data;
}

static const char packed_prefix[] = "__ncnn_moe_packed__.";

static const SafetensorInfo* find_packed(const SafetensorsArchive& archive, const std::string& name, std::string& key)
{
    key.reserve(sizeof(packed_prefix) - 1 + name.size());
    return archive.find(key.assign(packed_prefix).append(name));
}

static const std::string& scale_key(const std::string& name, const std::string& scale, std::string& key)
{
    if (!scale.empty() || !str_ends_with(name, ".weight"))
        return scale;
    key.reserve(name.size());
    return key.assign(name, 0, name.size() - 6).append("scale");
}

static Result<std::vector<uint32_t>> parse_shape(StringView object)
{
    const auto dimensions = json_integer_array(object, "shape");
    if (!dimensions)
        return Error{ErrorCode::InvalidModel, "invalid safetensors shape array"};
    std::vector<uint32_t> shape;
    shape.reserve(dimensions->size());
    for (const int64_t dimension : *dimensions)
    {
        if (dimension < 0 || static_cast<uint64_t>(dimension) > std::numeric_limits<uint32_t>::max())
            return Error{ErrorCode::InvalidModel, "safetensors dimension is out of range"};
        shape.push_back(static_cast<uint32_t>(dimension));
    }
    return shape;
}

static Result<void> parse_header(const WeightFile& path,
                                 StringView json,
                                 uint64_t data_start,
                                 uint64_t file_size,
                                 std::unordered_map<std::string, SafetensorInfo>& tensors)
{
    size_t position = skip_space(json, 0);
    size_t end_position = position;
    if (position >= json.size() || json[position] != '{'
        || !parse_json_value(json, end_position) || skip_space(json, end_position) != json.size())
        return Error{ErrorCode::InvalidModel, "invalid safetensors header: " + path.string()};
    ++position;
    for (;;)
    {
        position = skip_space(json, position);
        if (json[position] == '}')
            break;
        std::string name;
        if (!parse_json_string(json, position, &name))
            return Error{ErrorCode::InvalidModel, "invalid safetensors header key: " + path.string()};
        position = skip_space(json, position);
        if (json[position++] != ':')
            return Error{ErrorCode::InvalidModel, "invalid safetensors tensor object: " + path.string()};
        position = skip_space(json, position);
        const size_t object_start = position;
        if (json[position] != '{' || !parse_json_value(json, position))
            return Error{ErrorCode::InvalidModel, "invalid safetensors tensor object: " + path.string()};
        const StringView object = json.substr(object_start, position - object_start);
        position = skip_space(json, position);
        if (json[position] == ',')
            ++position;
        if (name == "__metadata__")
            continue;

        auto dtype = json_string(object, "dtype");
        const auto offsets = find_manifest_member(object, "data_offsets");
        if (!dtype || dtype->empty() || !offsets || offsets->empty() || offsets->front() != '[')
            return Error{ErrorCode::InvalidModel, "incomplete safetensors tensor metadata: " + name};
        auto shape = parse_shape(object);
        if (!shape)
            return shape.error();
        uint64_t range[2] = {};
        size_t offset_position = skip_space(*offsets, 1);
        for (size_t index = 0; index < 2; ++index)
        {
            size_t number_end = offset_position;
            while (number_end < offsets->size() && (*offsets)[number_end] >= '0' && (*offsets)[number_end] <= '9')
                ++number_end;
            if (!parse_u64(offsets->data() + offset_position, offsets->data() + number_end, &range[index]))
                return Error{ErrorCode::InvalidModel, "invalid safetensors data offsets: " + name};
            offset_position = skip_space(*offsets, number_end);
            if (offset_position >= offsets->size() || (*offsets)[offset_position++] != (index == 0 ? ',' : ']'))
                return Error{ErrorCode::InvalidModel, "invalid safetensors data offsets: " + name};
            offset_position = skip_space(*offsets, offset_position);
        }
        if (offset_position != offsets->size())
            return Error{ErrorCode::InvalidModel, "invalid safetensors data offsets: " + name};
        const uint64_t begin = range[0];
        const uint64_t end = range[1];
        if (end < begin
            || data_start > std::numeric_limits<uint64_t>::max() - end
            || data_start + end > file_size)
            return Error{ErrorCode::InvalidModel, "invalid safetensors data range: " + name};
        uint64_t element_size = 0;
        if (*dtype == "F32" || *dtype == "I32")
            element_size = 4;
        else if (*dtype == "F16" || *dtype == "BF16")
            element_size = 2;
        else if (*dtype == "I64")
            element_size = 8;
        else if (*dtype == "I8" || *dtype == "U8" || *dtype == "F8_E4M3" || *dtype == "F8_E8M0")
            element_size = 1;
        if (element_size != 0)
        {
            uint64_t element_count = 1;
            if (std::find(shape.value().begin(), shape.value().end(), 0) != shape.value().end())
            {
                element_count = 0;
            }
            else
            {
                for (uint32_t dimension : shape.value())
                {
                    if (element_count > std::numeric_limits<uint64_t>::max() / dimension)
                        return Error{ErrorCode::InvalidModel, "safetensors shape element count overflows: " + name};
                    element_count *= dimension;
                }
            }
            if (element_count > std::numeric_limits<uint64_t>::max() / element_size
                || end - begin != element_count * element_size)
                return Error{ErrorCode::InvalidModel, "safetensors tensor byte count disagrees with its shape: " + name};
        }
        auto entry = tensors.emplace(std::move(name), SafetensorInfo{path, std::move(*dtype), std::move(shape).value(), data_start + begin, end - begin});
        if (!entry.second)
            return Error{ErrorCode::InvalidModel, "duplicate safetensors tensor: " + entry.first->first};
    }
    return {};
}

static Result<void> open_safetensors_file(const FilePath& path, uint32_t id,
                                          std::unordered_map<std::string, SafetensorInfo>& tensors)
{
    uint64_t file_size = 0;
    if (!fs_file_size(path, &file_size))
        return Error{ErrorCode::IoError, "cannot inspect safetensors shard: " + path.string()};

    std::ifstream stream = fs_open_ifstream(path, std::ios::binary);
    if (!stream)
        return Error{ErrorCode::IoError, "cannot open safetensors shard: " + path.string()};
    uint64_t header_length = 0;
    stream.read(reinterpret_cast<char*>(&header_length), sizeof(header_length));
    if (!stream || header_length == 0 || header_length > 128 * 1024 * 1024)
        return Error{ErrorCode::InvalidModel, "invalid safetensors header length: " + path.string()};
    if (header_length > file_size - std::min<uint64_t>(file_size, sizeof(header_length)))
        return Error{ErrorCode::InvalidModel, "truncated safetensors header: " + path.string()};
    std::string header(static_cast<size_t>(header_length), '\0');
    if (header_length > 0)
        stream.read(&header[0], static_cast<std::streamsize>(header_length));
    if (!stream)
        return Error{ErrorCode::InvalidModel, "truncated safetensors header: " + path.string()};
    return parse_header(WeightFile(path, id),
                        header,
                        sizeof(header_length) + header_length,
                        file_size,
                        tensors);
}

enum QuantField
{
    Int4Shape,
    Int4Scales,
    Int4Zeros,
    Int4Groups,
    QnkShape,
    QnkColumns,
    Mxfp4Columns,
    QuantFieldCount
};

static_assert(QuantFieldCount <= 8, "Quantized metadata must fit in the archive mask");

static const char* const suffixes[QuantFieldCount] = {
    ".__int4_shape", ".__int4_scales", ".__int4_zeros", ".__int4_g_idx",
    ".__qnk_shape", ".__qnk_columns", ".__mxfp4_columns"};

static const SafetensorInfo* find_float8_scale(const SafetensorsArchive& archive,
                                               const std::string& name, std::string& key)
{
    const bool weight = str_ends_with(name, ".weight");
    const size_t base = weight ? name.size() - 7 : name.size();
    key.reserve(base + sizeof(".weight_scale_inv"));
    const auto find = [&](size_t n, const char* suffix) {
        return archive.find(key.assign(name, 0, n).append(suffix));
    };
    for (const char* suffix : {".weight_scale_inv", ".weight_scale", ".scale", ".scale_inv"})
    {
        if (const SafetensorInfo* scale = find(base, suffix))
            return scale;
    }
    if (!weight)
    {
        for (const char* suffix : {"_scale_inv", "_scale"})
        {
            if (const SafetensorInfo* scale = find(base, suffix))
                return scale;
        }
        return nullptr;
    }

    // Sharded embedding tables can share one scale on the parent module.
    const size_t shard = name.rfind(".shard_", base);
    if (shard == std::string::npos || shard + 7 >= base)
        return nullptr;
    for (size_t i = shard + 7; i < base; ++i)
    {
        if (name[i] < '0' || name[i] > '9')
            return nullptr;
    }
    for (const char* suffix : {".weight_scale_inv", ".weight_scale", ".scale"})
    {
        if (const SafetensorInfo* scale = find(shard, suffix))
            return scale;
    }
    return nullptr;
}

struct Int4Info
{
    const SafetensorInfo* weights = nullptr;
    const SafetensorInfo* zeros = nullptr;
    const SafetensorInfo* scales = nullptr;
    const SafetensorInfo* indices = nullptr;
    uint32_t rows = 0;
    uint32_t columns = 0;
    uint32_t group_size = 0;
    uint32_t groups = 0;
};

static bool has_shape(const std::vector<uint32_t>& shape, std::initializer_list<uint32_t> dims) noexcept
{
    return shape.size() == dims.size() && std::equal(shape.begin(), shape.end(), dims.begin());
}

static Result<Int4Info> int4_info(const SafetensorsArchive& archive, const SafetensorInfo& weights,
                                  const std::string& name,
                                  const std::string& method,
                                  int64_t group_size,
                                  bool desc_act)
{
    if (method != "awq" && method != "gptq")
        return Error{ErrorCode::UnsupportedModel, "source qweight requires AWQ/GPTQ quantization_config: " + name};
    const size_t prefix = name.rfind('.') + 1;
    std::string key;
    key.reserve(name.size());
    key.assign(name, 0, prefix);
    const auto find = [&](const char* suffix) {
        key.resize(prefix);
        return archive.find(key.append(suffix));
    };
    Int4Info info;
    info.weights = &weights;
    info.zeros = find("qzeros");
    info.scales = find("scales");
    info.indices = find("g_idx");
    if (!info.zeros || !info.scales || find("weight"))
        return Error{ErrorCode::InvalidModel, "incomplete or duplicate AWQ/GPTQ projection: " + name};
    if (info.weights->dtype != "I32" || info.weights->shape.size() != 2
        || info.weights->shape[0] == 0 || info.weights->shape[1] == 0)
    {
        return Error{ErrorCode::InvalidModel, "AWQ/GPTQ qweight must be a nonempty I32 matrix: " + name};
    }
    const uint64_t rows = method == "awq" ? static_cast<uint64_t>(info.weights->shape[1]) * 8 : info.weights->shape[1];
    const uint64_t columns = method == "gptq" ? static_cast<uint64_t>(info.weights->shape[0]) * 8 : info.weights->shape[0];
    if (rows > std::numeric_limits<uint32_t>::max() || columns > std::numeric_limits<uint32_t>::max()
        || rows % 8 != 0 || info.weights->size != rows * columns / 2)
    {
        return Error{ErrorCode::InvalidModel, "AWQ/GPTQ packed weight shape or byte count is invalid: " + name};
    }
    info.rows = static_cast<uint32_t>(rows);
    info.columns = static_cast<uint32_t>(columns);
    info.group_size = group_size == -1 ? info.columns : static_cast<uint32_t>(group_size);
    if (info.group_size == 0)
        return Error{ErrorCode::InvalidModel, "AWQ/GPTQ group size is invalid: " + name};
    info.groups = info.columns / info.group_size + (info.columns % info.group_size != 0);
    const uint64_t metadata_elements = rows * info.groups;
    const uint32_t scale_bytes = info.scales->dtype == "F32" ? 4 : info.scales->dtype == "F16" || info.scales->dtype == "BF16" ? 2
                                                                                                                               : 0;
    if (info.zeros->dtype != "I32" || !has_shape(info.zeros->shape, {info.groups, info.rows / 8})
        || info.zeros->size != metadata_elements / 2 || scale_bytes == 0
        || !has_shape(info.scales->shape, {info.groups, info.rows})
        || metadata_elements > std::numeric_limits<size_t>::max() / sizeof(float)
        || info.scales->size != metadata_elements * scale_bytes
        || rows * ((columns + 1) / 2) > std::numeric_limits<size_t>::max())
    {
        return Error{ErrorCode::InvalidModel, "AWQ/GPTQ qzeros/scales shapes or byte counts disagree with groups: " + name};
    }
    if ((method == "awq" && info.indices) || (desc_act && !info.indices)
        || (info.indices && (info.indices->dtype != "I32" || !has_shape(info.indices->shape, {info.columns}) || info.indices->size != columns * sizeof(int32_t))))
    {
        return Error{ErrorCode::InvalidModel, "invalid AWQ/GPTQ g_idx metadata: " + name};
    }
    return info;
}

Result<SafetensorsArchive> SafetensorsArchive::from_gguf(const GgufArchive& source)
{
    auto tensors = gguf_model_tensors(source);
    if (!tensors)
        return tensors.error();
    SafetensorsArchive archive;
    archive.tensors = std::move(tensors).value();
    archive.gguf_source = true;
    return archive;
}

Result<SafetensorsArchive> SafetensorsArchive::open(const FilePath& root, StringView manifest_json)
{
    if (has_gguf_source(root))
    {
        auto source = GgufArchive::open(root);
        if (!source)
            return source.error();
        return from_gguf(source.value());
    }

    SafetensorsArchive archive;
    std::vector<FilePath> entries;
    if (!fs_list_directory(root, &entries))
        return Error{ErrorCode::IoError, "cannot enumerate model directory: " + root.string()};
    uint32_t id = 0;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        if (!fs_is_regular_file(entries[i]) || entries[i].extension().string() != ".safetensors")
            continue;

        auto status = open_safetensors_file(entries[i], id++, archive.tensors);
        if (!status)
            return status.error();
    }
    if (archive.tensors.empty())
        return Error{ErrorCode::InvalidModel, "model directory contains no safetensors tensors"};
    auto config = read_quant_config(root, manifest_json);
    if (!config)
        return config.error();
    archive.quant_method = config.value().method;
    archive.quant_group_size = config.value().group_size;
    archive.quant_desc_act = config.value().desc_act;
    auto status = archive.index(true);
    if (!status)
        return status.error();
    return archive;
}

Result<SafetensorsArchive> SafetensorsArchive::open_file(const FilePath& path)
{
    SafetensorsArchive archive;
    auto status = open_safetensors_file(path, 0, archive.tensors);
    if (!status)
        return status.error();
    if (archive.tensors.empty())
        return Error{ErrorCode::InvalidModel, "safetensors file contains no tensors: " + path.string()};
    status = archive.index(false);
    if (!status)
        return status.error();
    return archive;
}

Result<void> SafetensorsArchive::index(bool validate)
{
    // All shards are present. Record only the suffixes used by this archive.
    std::string key;
    for (const auto& item : tensors)
    {
        const std::string& name = item.first;
        const SafetensorInfo& info = item.second;
        if (name.find(".__") != std::string::npos)
        {
            for (unsigned i = 0; i < QuantFieldCount; ++i)
            {
                if (str_ends_with(name, suffixes[i]))
                    metadata |= 1u << i;
            }
        }
        const bool quantized = str_ends_with(name, ".qweight");
        if (quantized)
        {
            qweights = true;
            if (validate)
            {
                auto parsed = int4_info(*this, info, name, quant_method, quant_group_size, quant_desc_act);
                if (!parsed)
                    return parsed.error();
            }
        }
        else if (!quant_method.empty() && (str_ends_with(name, ".qzeros") || str_ends_with(name, ".g_idx")))
        {
            if (!find(key.assign(name, 0, name.rfind('.') + 1).append("qweight")))
                return Error{ErrorCode::InvalidModel, "orphan AWQ/GPTQ quantization metadata: " + name};
        }

        if ((quantized || str_ends_with(name, suffixes[Int4Shape])) && name.find(".experts.") != std::string::npos)
            int4_experts = true;
        if (str_starts_with(name, packed_prefix))
            packed = true;
        if (info.dtype == "F8_E4M3")
            float8 = true;
        if (!native && info.dtype == "I8" && str_ends_with(name, ".weight"))
        {
            const auto scale = tensors.find(key.assign(name, 0, name.size() - 6).append("scale"));
            native = scale != tensors.end() && scale->second.dtype == "F8_E8M0";
        }
    }
    native = native || (qweights && !quant_method.empty())
             || (metadata & ((1u << Int4Shape) | (1u << QnkShape) | (1u << Mxfp4Columns)));
    return {};
}

const SafetensorInfo* SafetensorsArchive::find(const std::string& name) const
{
    const auto it = tensors.find(name);
    if (it != tensors.end())
        return &it->second;
    if (!str_starts_with(name, "model.language_model."))
        return nullptr;
    std::string key("model.");
    key.append(name, sizeof("model.language_model.") - 1, std::string::npos);
    const auto alias = tensors.find(key);
    return alias == tensors.end() ? nullptr : &alias->second;
}

const SafetensorInfo* SafetensorsArchive::find_qweight(const std::string& name) const
{
    if (!qweights)
        return nullptr;
    if (str_ends_with(name, ".qweight"))
        return find(name);
    if (!str_ends_with(name, ".weight"))
        return nullptr;
    std::string key;
    key.reserve(name.size() + 1);
    return find(key.assign(name, 0, name.size() - 6).append("qweight"));
}

bool SafetensorsArchive::find_metadata(const std::string& name, const SafetensorInfo** fields) const
{
    if (!metadata)
        return false;
    std::string key;
    key.reserve(name.size() + sizeof(".__mxfp4_columns"));
    key.assign(name);
    bool found = false;
    for (unsigned i = 0; i < QuantFieldCount; ++i)
    {
        if (!(metadata & (1u << i)))
            continue;
        key.resize(name.size());
        const SafetensorInfo* info = find(key.append(suffixes[i]));
        if (!info)
            continue;
        if (!fields)
            return true;
        fields[i] = info;
        found = true;
    }
    return found;
}

bool SafetensorsArchive::contains_tensor(const std::string& name, bool include_metadata) const
{
    return find(name) || find_qweight(name) || (include_metadata && find_metadata(name, nullptr));
}

struct QuantizedTensorInfo
{
    DType dtype;
    uint32_t rows;
    uint32_t columns;
    uint32_t group_size;
    const SafetensorInfo* indices;
    const SafetensorInfo* scales;
    const SafetensorInfo* zeros;
};

static Result<std::array<int64_t, 3>> read_quantized_shape(const SafetensorInfo* shape, const std::string& name)
{
    if (!shape || shape->dtype != "I64" || !has_shape(shape->shape, {3})
        || shape->size != 3 * sizeof(int64_t))
    {
        return Error{ErrorCode::InvalidModel, "invalid quantized tensor shape metadata: " + name};
    }
    auto data = read_range(shape->path, shape->offset, shape->size);
    if (!data)
        return data.error();
    std::array<int64_t, 3> values;
    std::memcpy(values.data(), data.value().data(), sizeof(values));
    for (const int64_t value : values)
    {
        if (value <= 0 || static_cast<uint64_t>(value) > std::numeric_limits<uint32_t>::max())
            return Error{ErrorCode::InvalidModel, "quantized tensor dimension is out of range: " + name};
    }
    return values;
}

static Optional<DType> qnk_dtype(uint32_t tag) noexcept
{
    // K-quants use their original bit widths. Other tags store 256 + GGML id.
    if (tag >= 2 && tag <= 6)
        return gguf_dtype(tag + 8);
    if (tag == 8)
        return DType::Q8K;
    if (tag < 256)
        return {};
    const uint32_t type = tag - 256;
    if (type >= 10 && type <= 15)
        return {};
    const auto dtype = gguf_dtype(type);
    return dtype && is_qnk_dtype(*dtype) ? dtype : nullopt;
}

static Result<QuantizedTensorInfo> tensor_encoding(const SafetensorsArchive& archive, const std::string& name,
                                                   const SafetensorInfo* source, const SafetensorInfo* const* fields)
{
    if (!source)
        return Error{ErrorCode::InvalidModel, "missing safetensors tensor: " + name};
    if (source->gguf_dtype)
    {
        const DType dtype = *source->gguf_dtype;
        if (is_qnk_dtype(dtype) || dtype == DType::MxFp4)
        {
            if (source->shape.size() != 2 || !source->size
                || source->size != block_storage_bytes(dtype, source->shape[0], source->shape[1]))
                return Error{ErrorCode::InvalidModel, "invalid GGUF block-quantized matrix: " + name};
            return QuantizedTensorInfo{dtype, source->shape[0], source->shape[1], 0, nullptr};
        }
        if (dtype == DType::Float16)
            return QuantizedTensorInfo{DType::BFloat16};
        if (dtype == DType::Int32)
            return QuantizedTensorInfo{DType::Int64};
        return QuantizedTensorInfo{dtype};
    }

    const bool int4 = fields[Int4Shape] || fields[Int4Scales] || fields[Int4Zeros] || fields[Int4Groups];
    const bool qnk = fields[QnkShape] || fields[QnkColumns];
    if ((int4 && qnk) || (fields[Mxfp4Columns] && (int4 || qnk)))
        return Error{ErrorCode::InvalidModel, "conflicting quantized tensor metadata: " + name};
    const auto valid_indices = [](const SafetensorInfo* indices, uint32_t columns) {
        return !indices || (indices->dtype == "I64" && has_shape(indices->shape, {columns}) && indices->size == static_cast<uint64_t>(columns) * sizeof(int64_t));
    };
    if (source->dtype == "I8" && str_ends_with(name, ".weight"))
    {
        std::string key;
        const SafetensorInfo* scales = archive.find(scale_key(name, {}, key));
        if (scales)
        {
            if (int4 || qnk)
                return Error{ErrorCode::InvalidModel, "conflicting quantized tensor metadata: " + name};
            if (source->shape.size() != 2 || source->shape[0] == 0 || source->shape[1] == 0
                || source->shape[1] % 16 != 0 || source->shape[1] > std::numeric_limits<uint32_t>::max() / 2
                || scales->dtype != "F8_E8M0"
                || !has_shape(scales->shape, {source->shape[0], source->shape[1] / 16})
                || source->size != static_cast<uint64_t>(source->shape[0]) * source->shape[1]
                || scales->size != static_cast<uint64_t>(source->shape[0]) * (source->shape[1] / 16))
                return Error{ErrorCode::InvalidModel, "invalid native MXFP4 safetensors pair: " + name};
            const uint32_t columns = source->shape[1] * 2;
            if (!valid_indices(fields[Mxfp4Columns], columns))
                return Error{ErrorCode::InvalidModel, "invalid MXFP4 input-column metadata: " + name};
            return QuantizedTensorInfo{DType::MxFp4, source->shape[0], columns, 0, fields[Mxfp4Columns], scales};
        }
    }
    if (int4)
    {
        auto shape = read_quantized_shape(fields[Int4Shape], name);
        if (!shape)
            return shape.error();
        QuantizedTensorInfo result{DType::Int4,
                                   static_cast<uint32_t>(shape.value()[0]),
                                   static_cast<uint32_t>(shape.value()[1]),
                                   static_cast<uint32_t>(shape.value()[2])};
        const uint32_t packed_columns = result.columns / 2 + result.columns % 2;
        const uint32_t groups = result.columns / result.group_size + (result.columns % result.group_size != 0);
        const uint64_t group_count = static_cast<uint64_t>(result.rows) * groups;
        result.scales = fields[Int4Scales];
        result.zeros = fields[Int4Zeros];
        result.indices = fields[Int4Groups];
        if (!source->is_bytes() || !has_shape(source->shape, {result.rows, packed_columns})
            || source->size != static_cast<uint64_t>(result.rows) * packed_columns
            || group_count > std::numeric_limits<size_t>::max() / sizeof(float)
            || !result.scales || result.scales->dtype != "F32" || !has_shape(result.scales->shape, {result.rows, groups})
            || result.scales->size != group_count * sizeof(float)
            || !result.zeros || result.zeros->dtype != "U8" || result.zeros->shape != result.scales->shape || result.zeros->size != group_count
            || !valid_indices(result.indices, result.columns))
        {
            return Error{ErrorCode::InvalidModel, "invalid native INT4 safetensors tensor: " + name};
        }
        return result;
    }
    if (qnk)
    {
        const SafetensorInfo* column_indices = fields[QnkColumns];
        auto shape = read_quantized_shape(fields[QnkShape], name);
        if (!shape)
            return shape.error();
        const auto dtype = qnk_dtype(static_cast<uint32_t>(shape.value()[0]));
        if (!dtype)
            return Error{ErrorCode::InvalidModel, "invalid native quantization tag: " + name};
        const uint32_t rows = static_cast<uint32_t>(shape.value()[1]);
        const uint32_t columns = static_cast<uint32_t>(shape.value()[2]);
        // The archive already checked the U8 extent against the file range.
        if (!source->is_bytes() || !source->size || source->size != qnk_storage_bytes(*dtype, rows, columns)
            || !valid_indices(column_indices, columns))
        {
            return Error{ErrorCode::InvalidModel, "invalid tagged Qn_K safetensors tensor: " + name};
        }
        return QuantizedTensorInfo{*dtype, rows, columns, 0, column_indices};
    }
    if (source->dtype == "BF16" || source->dtype == "F16")
        return QuantizedTensorInfo{DType::BFloat16};
    if (source->dtype == "F32")
        return QuantizedTensorInfo{DType::Float32};
    if (source->dtype == "I64" || source->dtype == "I32")
        return QuantizedTensorInfo{DType::Int64};
    if (source->dtype == "F8_E4M3")
        return QuantizedTensorInfo{DType::Float8E4M3};
    return Error{ErrorCode::UnsupportedModel, "unsupported safetensors dtype for tensor: " + name};
}

Result<DType> SafetensorsArchive::tensor_dtype(const std::string& name, Optional<DType> fallback, uint32_t flags) const
{
    if (const SafetensorInfo* weights = find_qweight(name))
    {
        auto info = int4_info(*this, *weights, name, quant_method, quant_group_size, quant_desc_act);
        if (!info)
            return info.error();
        return DType::Int4;
    }
    const SafetensorInfo* source = find(name);
    if (!source && fallback)
        return *fallback;
    const SafetensorInfo* fields[QuantFieldCount] = {};
    find_metadata(name, fields);
    auto encoding = tensor_encoding(*this, name, source, fields);
    if (!encoding)
        return encoding.error();
    if (encoding.value().dtype == DType::Float32
        && (!quant_method.empty() || gguf_source || has_flag(flags, SafetensorLoadConvertFloat32ToBFloat16)))
        return DType::BFloat16;
    return encoding.value().dtype;
}

// Older dense checkpoints use untagged block ranges. Only the logical
// dimensions can disambiguate those ranges from other byte tensors.
Result<DType> SafetensorsArchive::matrix_dtype(const std::string& name, uint32_t rows, uint32_t columns, DType fallback) const
{
    auto dtype = tensor_dtype(name, fallback);
    if (dtype)
        return dtype;
    const SafetensorInfo* source = find(name);
    if (!source || !source->is_bytes())
        return dtype;
    auto legacy = find_qnk_expert_dtype(name, 1, rows, columns, source);
    if (!legacy)
        return Error{ErrorCode::InvalidModel, "invalid native FFN tensor: " + name};
    return *legacy;
}

Optional<DType> SafetensorsArchive::find_qnk_expert_dtype(const std::string& name,
                                                          uint32_t expert_count,
                                                          uint32_t rows,
                                                          uint32_t columns, const SafetensorInfo* source) const
{
    if (expert_count == 0 || rows == 0 || columns == 0)
        return {};

    if (!source)
        source = find(name);
    if (!source || !source->is_bytes() || !source->size || source->size % expert_count)
        return {};
    const uint64_t bytes = source->size / expert_count;
    if (source->gguf_dtype)
        return bytes == qnk_storage_bytes(*source->gguf_dtype, rows, columns) ? source->gguf_dtype : nullopt;
    const SafetensorInfo* fields[QuantFieldCount] = {};
    if ((metadata & (1u << QnkShape)) && find_metadata(name, fields) && fields[QnkShape])
    {
        const auto encoding = tensor_encoding(*this, name, source, fields);
        if (encoding && expert_count == 1 && encoding.value().rows == rows && encoding.value().columns == columns)
            return encoding.value().dtype;
        return {};
    }

    // Preserve the legacy probe order for untagged U8 banks with equal byte counts.
    static const DType legacy[] = {DType::Q2K, DType::Q3K, DType::Q4K, DType::Q5K,
                                   DType::Q6K, DType::Q8K, DType::Q8_0, DType::NvFp4};
    for (DType dtype : legacy)
    {
        if (bytes == qnk_storage_bytes(dtype, rows, columns))
            return dtype;
    }
    return {};
}

static uint32_t read_packed_u32(const uint8_t* data, size_t index) noexcept
{
    uint32_t value;
    std::memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
}

static float safetensor_half_to_float(uint16_t value) noexcept
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16;
    const uint32_t exponent = (value >> 10) & 31u;
    uint32_t mantissa = value & 1023u;
    uint32_t bits = sign;
    if (exponent == 0)
    {
        if (mantissa != 0)
        {
            int32_t shift = 0;
            while ((mantissa & 1024u) == 0)
            {
                mantissa <<= 1;
                --shift;
            }
            bits |= static_cast<uint32_t>(113 + shift) << 23;
            bits |= (mantissa & 1023u) << 13;
        }
    }
    else if (exponent == 31)
        bits |= 0x7f800000u | (mantissa << 13);
    else
        bits |= (exponent + 112) << 23 | (mantissa << 13);
    return bit_cast_u32_to_f32(bits);
}

static float read_safetensor_float(const uint8_t* data, size_t index, DType dtype) noexcept
{
    if (dtype == DType::Float32)
        return bit_cast_u32_to_f32(read_packed_u32(data, index));
    uint16_t value;
    std::memcpy(&value, data + index * sizeof(value), sizeof(value));
    if (dtype == DType::BFloat16)
        return bit_cast_u32_to_f32(static_cast<uint32_t>(value) << 16);
    return safetensor_half_to_float(value);
}

Result<TensorData> SafetensorsArchive::load_int4_tensor(const std::string& name, const SafetensorInfo& source) const
{
    auto parsed = int4_info(*this, source, name, quant_method, quant_group_size, quant_desc_act);
    if (!parsed)
        return parsed.error();
    const Int4Info& info = parsed.value();
    TensorData tensor;
    tensor.dtype = DType::Int4;
    tensor.shape = {info.rows, info.columns};
    tensor.quantization_group_size = info.group_size;
    if (info.indices)
    {
        auto bytes = read_range(info.indices->path, info.indices->offset, info.indices->size);
        if (!bytes)
            return bytes.error();
        tensor.quantization_group_indices.resize(info.columns);
        bool canonical = true;
        std::vector<uint32_t> counts(info.groups);
        for (uint32_t column = 0; column < info.columns; ++column)
        {
            const uint32_t group = read_packed_u32(bytes.value().data(), column);
            if (group >= info.groups || (!quant_desc_act && group != column / info.group_size))
                return Error{ErrorCode::InvalidModel, "invalid or noncanonical GPTQ g_idx: " + name};
            tensor.quantization_group_indices[column] = group;
            canonical = canonical && group == column / info.group_size;
            ++counts[group];
        }
        for (uint32_t group = 0; group < info.groups; ++group)
        {
            if (counts[group] != std::min(info.group_size, info.columns - group * info.group_size))
                return Error{ErrorCode::InvalidModel, "GPTQ g_idx group counts disagree with group_size: " + name};
        }
        if (canonical)
            std::vector<uint32_t>().swap(tensor.quantization_group_indices);
    }
    auto scales = read_range(info.scales->path, info.scales->offset, info.scales->size);
    if (!scales)
        return scales.error();
    auto zeros = read_range(info.zeros->path, info.zeros->offset, info.zeros->size);
    if (!zeros)
        return zeros.error();
    const bool awq = quant_method == "awq";
    static const std::array<uint32_t, 8> awq_reverse_order = {0, 4, 1, 5, 2, 6, 3, 7};
    const size_t metadata_count = static_cast<size_t>(info.rows) * info.groups;
    const DType scale_type = info.scales->is_bfloat16()    ? DType::BFloat16
                             : info.scales->dtype == "F32" ? DType::Float32
                                                           : DType::Float16;
    tensor.quantization_scales.resize(metadata_count);
    tensor.quantization_zero_points.resize(metadata_count);
    for (uint32_t row = 0; row < info.rows; ++row)
    {
        for (uint32_t group = 0; group < info.groups; ++group)
        {
            const size_t source_index = static_cast<size_t>(group) * info.rows + row;
            const float scale = read_safetensor_float(scales.value().data(), source_index, scale_type);
            if (!std::isfinite(scale) || scale <= 0.0f)
                return Error{ErrorCode::InvalidModel, "AWQ/GPTQ scales must be finite and positive: " + name};
            const uint32_t packed_zero = read_packed_u32(zeros.value().data(), source_index / 8);
            const uint32_t shift = (awq ? awq_reverse_order[row % 8] : row % 8) * 4;
            const uint8_t zero = static_cast<uint8_t>(((packed_zero >> shift) & 15u) + (awq ? 0 : 1));
            const size_t target_index = static_cast<size_t>(row) * info.groups + group;
            tensor.quantization_scales[target_index] = scale;
            tensor.quantization_zero_points[target_index] = zero;
        }
    }
    std::shared_ptr<MappedFileRange> mapping;
    std::vector<uint8_t> weight_bytes;
    const uint8_t* weights;
    auto mapped = MappedFileRange::open(info.weights->path, info.weights->offset, info.weights->size);
    if (mapped)
    {
        mapping = std::move(mapped).value();
        weights = mapping->data();
    }
    else
    {
        auto bytes = read_range(info.weights->path, info.weights->offset, info.weights->size);
        if (!bytes)
            return bytes.error();
        weight_bytes = std::move(bytes).value();
        weights = weight_bytes.data();
    }
    const size_t row_bytes = info.columns / 2 + info.columns % 2;
    tensor.quantized_data.resize(static_cast<size_t>(info.rows) * row_bytes, 0);
    for (uint32_t row = 0; row < info.rows; ++row)
    {
        uint8_t* output = tensor.quantized_data.data() + static_cast<size_t>(row) * row_bytes;
        for (uint32_t column = 0; column < info.columns; ++column)
        {
            const size_t source_index = awq ? static_cast<size_t>(column) * (info.rows / 8) + row / 8
                                            : static_cast<size_t>(column / 8) * info.rows + row;
            const uint32_t shift = (awq ? awq_reverse_order[row % 8] : column % 8) * 4;
            const uint8_t code = static_cast<uint8_t>((read_packed_u32(weights, source_index) >> shift) & 15u);
            output[column / 2] |= static_cast<uint8_t>(code << ((column & 1u) * 4));
        }
    }
    auto status = validate_int4_tensor(tensor);
    if (!status)
        return Error{ErrorCode::InvalidModel, status.error().message + ": " + name};
    return tensor;
}

Result<TensorData> SafetensorsArchive::load_float32_tensor(const std::string& name, bool allow_other) const
{
    const SafetensorInfo* info = find(name);
    if (allow_other && (!info || info->dtype != "F32"))
        return load_tensor(name);
    if (info && info->transform)
        return load_gguf_tensor(*info, nullopt, {}, true);
    // Widen half-precision parameters once, regardless of the container.
    const bool bf16 = info && info->is_bfloat16();
    const bool half = bf16 || (info && info->dtype == "F16");
    if (info && info->dtype != "F32" && (half || gguf_source || info->gguf_dtype))
    {
        TensorData tensor;
        tensor.dtype = DType::Float32;
        tensor.shape = info->shape;
        const uint64_t count = tensor.element_count();
        if (count == 0 || count > SIZE_MAX / sizeof(float))
            return Error{ErrorCode::InvalidModel, "invalid F32 element count: " + name};
        if (half)
        {
            if (info->size != count * sizeof(uint16_t))
                return Error{ErrorCode::InvalidModel, "invalid floating-point byte count: " + name};
            auto bytes = read_range(info->path, info->offset, info->size);
            if (!bytes)
                return bytes.error();
            const DType dtype = bf16 ? DType::BFloat16 : DType::Float16;
            tensor.float32_data.resize(static_cast<size_t>(count));
            for (size_t i = 0; i < tensor.float32_data.size(); ++i)
                tensor.float32_data[i] = read_safetensor_float(bytes.value().data(), i, dtype);
        }
        else
        {
            auto source = load_tensor(name);
            if (!source)
                return source.error();
            const auto& weight = source.value();
            const DType dtype = weight.dtype;
            const uint32_t block_size = qnk_block_size(dtype);
            if (!block_size || count % block_size || count != weight.element_count())
                return Error{ErrorCode::InvalidModel, "expected floating-point GGUF tensor: " + name};
            const size_t blocks = static_cast<size_t>(count / block_size);
            if (dtype == DType::MxFp4)
            {
                if (weight.mxfp4_blocks.size() != blocks * 16 || weight.mxfp4_scales.size() != blocks)
                    return Error{ErrorCode::InvalidModel, "invalid GGUF MXFP4 block count: " + name};
                tensor.float32_data.resize(static_cast<size_t>(count));
                for (size_t i = 0; i < blocks; ++i)
                    mxfp4_dequantize_block(weight.mxfp4_blocks.data() + i * 16, weight.mxfp4_scales[i],
                                           tensor.float32_data.data() + i * block_size);
            }
            else
            {
                const auto data = weight.qnk_values();
                const size_t stride = qnk_block_bytes(dtype);
                if (!stride || data.size() != blocks * stride)
                    return Error{ErrorCode::InvalidModel, "invalid GGUF block count: " + name};
                tensor.float32_data.resize(static_cast<size_t>(count));
                for (size_t i = 0; i < blocks; ++i)
                    qnk_dequantize_block(dtype, data.data() + i * stride, tensor.float32_data.data() + i * block_size);
            }
        }
        if (std::any_of(tensor.float32_data.begin(), tensor.float32_data.end(), [](float value) { return !std::isfinite(value); }))
            return Error{ErrorCode::InvalidModel, "non-finite F32 tensor: " + name};
        return tensor;
    }
    if (!info || info->dtype != "F32")
        return Error{ErrorCode::InvalidModel, "expected F32 tensor: " + name};
    TensorData tensor;
    tensor.dtype = DType::Float32;
    tensor.shape = info->shape;
    if (tensor.element_count() > std::numeric_limits<uint64_t>::max() / sizeof(float)
        || info->size != tensor.element_count() * sizeof(float))
        return Error{ErrorCode::InvalidModel, "invalid F32 byte count: " + name};
    auto mapped = MappedFileRange::open(info->path, info->offset, info->size);
    if (mapped && reinterpret_cast<uintptr_t>(mapped.value()->data()) % alignof(float) == 0)
    {
        tensor.mapped_data = mapped.value()->share_data();
        tensor.mapped_size = info->size;
        return tensor;
    }
    auto data = read_range(info->path, info->offset, info->size);
    if (!data)
        return data.error();
    tensor.float32_data.resize(static_cast<size_t>(info->size / sizeof(float)));
    std::memcpy(tensor.float32_data.data(), data.value().data(), static_cast<size_t>(info->size));
    return tensor;
}

static Result<void> set_qnk_file_range(WeightStorage& storage,
                                       const SafetensorInfo& source,
                                       uint64_t offset,
                                       uint64_t size,
                                       size_t index)
{
    if (source.path.empty() || size == 0 || offset > std::numeric_limits<uint64_t>::max() - size)
        return Error{ErrorCode::InvalidModel, "invalid file-backed Qn_K range"};
    if (index == 0)
    {
        storage.blocks_path = source.path;
        storage.blocks_offset = offset;
        storage.blocks_size = size;
    }
    else if (index == 1)
    {
        storage.secondary_blocks_path = source.path;
        storage.secondary_blocks_offset = offset;
        storage.secondary_blocks_size = size;
    }
    else
        return Error{ErrorCode::UnsupportedModel, "file-backed Qn_K transforms support at most two ranges"};
    return {};
}

static Result<void> load_input_columns(TensorData& tensor, const SafetensorInfo& indices)
{
    auto data = read_range(indices.path, indices.offset, indices.size);
    if (!data)
        return data.error();
    const uint32_t columns = tensor.shape[1];
    tensor.input_column_indices.resize(columns);
    for (uint32_t column = 0; column < columns; ++column)
    {
        int64_t index;
        std::memcpy(&index, data.value().data() + static_cast<size_t>(column) * sizeof(index), sizeof(index));
        if (index < 0 || static_cast<uint64_t>(index) >= columns)
            return Error{ErrorCode::InvalidModel, "quantized input-column index is out of range"};
        tensor.input_column_indices[column] = static_cast<uint32_t>(index);
    }
    return check_input_columns(tensor);
}

static Result<TensorData> load_qnk_range(const SafetensorInfo& source, const QuantizedTensorInfo& info,
                                         uint64_t offset, uint64_t size, uint32_t flags, bool prefault)
{
    TensorData tensor;
    tensor.dtype = info.dtype;
    tensor.shape = {info.rows, info.columns};
    if (info.indices)
    {
        auto status = load_input_columns(tensor, *info.indices);
        if (!status)
            return status.error();
    }
    if (has_flag(flags, SafetensorLoadDeferMxfp4Data))
    {
        auto storage = std::make_shared<WeightStorage>();
        auto range = set_qnk_file_range(*storage, source, offset, size, 0);
        if (!range)
            return range.error();
        tensor.mxfp4_file_storage = std::move(storage);
        return tensor;
    }
    auto mapped = MappedFileRange::open(source.path, offset, size);
    if (mapped)
    {
        if (prefault)
            mapped.value()->prefault();
        tensor.mapped_data = mapped.value()->share_data();
        tensor.mapped_size = size;
        return tensor;
    }
    auto data = read_range(source.path, offset, size);
    if (!data)
        return data.error();
    tensor.quantized_data = std::move(data).value();
    return tensor;
}

static Result<TensorData> load_float8_matrix(const SafetensorInfo* weight, const SafetensorInfo* scale,
                                             const std::string& weight_name, const std::string& scale_name)
{
    if (!weight || !scale || weight->dtype != "F8_E4M3"
        || (scale->dtype != "F8_E8M0" && scale->dtype != "F32" && scale->dtype != "F16" && scale->dtype != "BF16")
        || weight->shape.size() != 2 || weight->shape[0] == 0 || weight->shape[1] == 0)
        return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 tensor: " + weight_name};
    const uint32_t output_blocks = (weight->shape[0] - 1) / 128 + 1;
    const uint32_t input_blocks = (weight->shape[1] - 1) / 128 + 1;
    const size_t scale_bytes = scale->dtype == "F32" ? 4 : scale->dtype == "F8_E8M0" ? 1
                                                                                     : 2;
    // A one-element scale quantizes the whole matrix with one value. Expand it
    // to the blockwise layout so validation, row selection and every kernel
    // lookup share one representation.
    const bool per_tensor = scale->shape.empty()
                            || has_shape(scale->shape, {1})
                            || has_shape(scale->shape, {1, 1});
    if (weight->size != static_cast<uint64_t>(weight->shape[0]) * weight->shape[1]
        || (per_tensor ? scale->size != scale_bytes
                       : !has_shape(scale->shape, {output_blocks, input_blocks})
                             || scale->size != static_cast<uint64_t>(output_blocks) * input_blocks * scale_bytes))
    {
        return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 tensor shape: " + weight_name};
    }

    TensorData tensor;
    tensor.dtype = DType::Float8E4M3;
    tensor.shape = weight->shape;
    auto mapped = MappedFileRange::open(weight->path, weight->offset, weight->size);
    if (mapped)
    {
        tensor.mapped_data = mapped.value()->share_data();
        tensor.mapped_size = weight->size;
    }
    else
    {
        return Error{ErrorCode::IoError, "cannot map blockwise FP8 tensor: " + weight_name};
    }

    auto scale_data = read_range(scale->path, scale->offset, scale->size);
    if (!scale_data)
        return scale_data.error();
    tensor.quantization_scales.resize(static_cast<size_t>(output_blocks) * input_blocks);
    const size_t stored_scales = per_tensor ? 1 : tensor.quantization_scales.size();
    const DType scale_type = scale->is_bfloat16() ? DType::BFloat16
                             : scale_bytes == 4   ? DType::Float32
                                                  : DType::Float16;
    for (size_t index = 0; index < stored_scales; ++index)
    {
        const float value = scale_bytes == 1
                                ? std::ldexp(1.0f, static_cast<int>(scale_data.value()[index]) - 127)
                                : read_safetensor_float(scale_data.value().data(), index, scale_type);
        if (!std::isfinite(value) || value <= 0.0f)
            return Error{ErrorCode::InvalidModel, "invalid blockwise FP8 scale: " + scale_name};
        if (per_tensor)
            std::fill(tensor.quantization_scales.begin(), tensor.quantization_scales.end(), value);
        else
            tensor.quantization_scales[index] = value;
    }
    return tensor;
}

Result<TensorData> SafetensorsArchive::load_float8_tensor(const std::string& weight_name, const std::string& scale_name) const
{
    return load_float8_matrix(find(weight_name), find(scale_name), weight_name, scale_name);
}

static Result<TensorData> load_mxfp4_matrix(const SafetensorInfo& blocks, const SafetensorInfo& scales,
                                            uint64_t block_offset, uint64_t scale_offset,
                                            uint32_t rows, uint32_t columns, uint32_t flags)
{
    TensorData tensor;
    tensor.dtype = DType::MxFp4;
    tensor.shape = {rows, columns};
    WeightStorage file;
    file.blocks_path = blocks.path;
    file.blocks_offset = block_offset;
    file.blocks_size = static_cast<uint64_t>(rows) * columns / 2;
    file.scales_path = scales.path;
    file.scales_offset = scale_offset;
    file.scales_size = static_cast<uint64_t>(rows) * columns / 32;
    if (has_flag(flags, SafetensorLoadDeferMxfp4Data))
    {
        tensor.mxfp4_file_storage = std::make_shared<WeightStorage>(std::move(file));
        return tensor;
    }
    if (map_weight(tensor, file, true))
        return tensor;

    auto block_data = read_range(blocks.path, block_offset, file.blocks_size);
    if (!block_data)
        return block_data.error();
    auto scale_data = read_range(scales.path, scale_offset, file.scales_size);
    if (!scale_data)
        return scale_data.error();
    tensor.mxfp4_blocks.assign(block_data.value().data(), block_data.value().size());
    tensor.mxfp4_scales.assign(scale_data.value().data(), scale_data.value().size());
    return tensor;
}

Result<TensorData> SafetensorsArchive::load_tensor(const std::string& name, uint32_t flags) const
{
    if (const SafetensorInfo* weights = find_qweight(name))
        return load_int4_tensor(name, *weights);
    const SafetensorInfo* info = find(name);
    if (info && info->transform)
    {
        if (has_flag(flags, SafetensorLoadDeferMxfp4Data) && info->gguf_dtype && is_qnk_dtype(*info->gguf_dtype))
        {
            if (info->shape.size() != 2)
                return Error{ErrorCode::InvalidModel, "GGUF block-quantized tensor must be a matrix: " + name};
            return load_qnk_tensor(name, *info->gguf_dtype, info->shape[0], info->shape[1], flags, info);
        }
        return load_gguf_tensor(*info);
    }
    if (info && info->dtype == "F8_E4M3")
    {
        std::string scale_name;
        if (const SafetensorInfo* scale = find_float8_scale(*this, name, scale_name))
            return load_float8_matrix(info, scale, name, scale_name);
        return Error{ErrorCode::InvalidModel, "missing FP8 scale: " + name};
    }
    const SafetensorInfo* fields[QuantFieldCount] = {};
    find_metadata(name, fields);
    auto encoding = tensor_encoding(*this, name, info, fields);
    if (!encoding)
        return encoding.error();
    if (is_qnk_dtype(encoding.value().dtype))
        return load_qnk_range(*info, encoding.value(), info->offset, info->size, flags, !info->gguf_dtype);
    if (encoding.value().dtype == DType::MxFp4)
    {
        const auto& matrix = encoding.value();
        const SafetensorInfo* scales = matrix.scales;
        auto tensor = scales && !packed
                          ? load_mxfp4_matrix(*info, *scales, info->offset, scales->offset, matrix.rows, matrix.columns, flags)
                          : load_mxfp4_tensor(name, {}, matrix.rows, matrix.columns, flags);
        if (!tensor)
            return tensor.error();
        if (matrix.indices)
        {
            auto status = load_input_columns(tensor.value(), *matrix.indices);
            if (!status)
                return status.error();
        }
        return tensor;
    }
    TensorData tensor;
    tensor.shape = info->shape;
    if (info->dtype == "I32")
    {
        if (info->size != tensor.element_count() * sizeof(int32_t))
            return Error{ErrorCode::InvalidModel, "invalid GGUF I32 tensor: " + name};
        auto bytes = read_range(info->path, info->offset, info->size);
        if (!bytes)
            return bytes.error();
        tensor.dtype = DType::Int64;
        tensor.int64_data.resize(static_cast<size_t>(tensor.element_count()));
        for (size_t i = 0; i < tensor.int64_data.size(); ++i)
        {
            int32_t value;
            std::memcpy(&value, bytes.value().data() + i * sizeof(value), sizeof(value));
            tensor.int64_data[i] = value;
        }
        return tensor;
    }
    if (encoding.value().dtype == DType::Int4)
    {
        tensor.dtype = DType::Int4;
        tensor.shape = {encoding.value().rows, encoding.value().columns};
        tensor.quantization_group_size = encoding.value().group_size;
        const SafetensorInfo* scales = encoding.value().scales;
        const SafetensorInfo* zeros = encoding.value().zeros;
        auto scale_data = read_range(scales->path, scales->offset, scales->size);
        if (!scale_data)
            return scale_data.error();
        tensor.quantization_scales.resize(static_cast<size_t>(scales->size / sizeof(float)));
        std::memcpy(tensor.quantization_scales.data(), scale_data.value().data(), static_cast<size_t>(scales->size));
        auto zero_data = read_range(zeros->path, zeros->offset, zeros->size);
        if (!zero_data)
            return zero_data.error();
        tensor.quantization_zero_points = std::move(zero_data).value();
        const SafetensorInfo* indices = encoding.value().indices;
        if (indices)
        {
            auto index_data = read_range(indices->path, indices->offset, indices->size);
            if (!index_data)
                return index_data.error();
            const uint32_t groups = encoding.value().columns / encoding.value().group_size
                                    + (encoding.value().columns % encoding.value().group_size != 0);
            tensor.quantization_group_indices.resize(encoding.value().columns);
            bool canonical = true;
            for (uint32_t column = 0; column < encoding.value().columns; ++column)
            {
                int64_t index;
                std::memcpy(&index, index_data.value().data() + static_cast<size_t>(column) * sizeof(index), sizeof(index));
                if (index < 0 || static_cast<uint64_t>(index) >= groups)
                    return Error{ErrorCode::InvalidModel, "native INT4 group index is out of range: " + name};
                tensor.quantization_group_indices[column] = static_cast<uint32_t>(index);
                canonical = canonical && static_cast<uint64_t>(index) == column / encoding.value().group_size;
            }
            if (canonical)
                std::vector<uint32_t>().swap(tensor.quantization_group_indices);
        }
        auto mapped = MappedFileRange::open(info->path, info->offset, info->size);
        if (mapped)
        {
            tensor.mapped_data = mapped.value()->share_data();
            tensor.mapped_size = info->size;
        }
        else
        {
            auto data = read_range(info->path, info->offset, info->size);
            if (!data)
                return data.error();
            tensor.quantized_data = std::move(data).value();
        }
        auto status = validate_int4_tensor(tensor);
        if (!status)
            return Error{ErrorCode::InvalidModel, status.error().message + ": " + name};
    }
    else if (info->dtype == "F16"
             || (info->dtype == "F32"
                 && (!quant_method.empty() || gguf_source
                     || has_flag(flags, SafetensorLoadConvertFloat32ToBFloat16))))
    {
        const size_t element_size = info->dtype == "F16" ? sizeof(uint16_t) : sizeof(float);
        if (tensor.element_count() > std::numeric_limits<uint64_t>::max() / element_size
            || info->size != tensor.element_count() * element_size)
        {
            return Error{ErrorCode::InvalidModel, "invalid floating-point byte count: " + name};
        }
        if (info->dtype == "F32" && quant_method.empty() && !gguf_source
            && has_flag(flags, SafetensorLoadConvertFloat32ToBFloat16)
            && has_flag(flags, SafetensorLoadDeferMxfp4Data)
            && tensor.shape.size() == 2 && tensor.element_count() != 0)
        {
            auto storage = std::make_shared<WeightStorage>();
            storage->layout = WeightLayout::Separate;
            storage->blocks_path = info->path;
            storage->blocks_offset = info->offset;
            storage->blocks_size = info->size;
            tensor.dtype = DType::BFloat16;
            tensor.mxfp4_file_storage = std::move(storage);
            return tensor;
        }
        auto mapped = MappedFileRange::open(info->path, info->offset, info->size);
        std::vector<uint8_t> owned_bytes;
        const uint8_t* raw_ptr = nullptr;
        if (mapped)
        {
            raw_ptr = mapped.value()->data();
        }
        else
        {
            auto bytes = read_range(info->path, info->offset, info->size);
            if (!bytes)
                return bytes.error();
            owned_bytes = std::move(bytes).value();
            raw_ptr = owned_bytes.data();
        }
        tensor.dtype = DType::BFloat16;
        tensor.bfloat16_data.resize(static_cast<size_t>(tensor.element_count()));
        const size_t count = tensor.bfloat16_data.size();
        if (info->dtype == "F32")
        {
            const Bf16Status st = f32_bytes_to_bf16_checked(tensor.bfloat16_data.data(),
                                                            raw_ptr, count, true);
            if (st == Bf16Status::NonFinite)
                return Error{ErrorCode::InvalidModel, "non-finite floating-point tensor: " + name};
            if (st == Bf16Status::Overflow)
                return Error{ErrorCode::InvalidModel, "floating-point tensor overflows BF16: " + name};
        }
        else
        {
            for (size_t index = 0; index < count; ++index)
            {
                const float value = read_safetensor_float(raw_ptr, index, DType::Float16);
                if (!std::isfinite(value))
                    return Error{ErrorCode::InvalidModel, "non-finite floating-point tensor: " + name};
                const uint16_t rounded = float_to_bfloat16(value);
                if ((rounded & 0x7f80u) == 0x7f80u)
                    return Error{ErrorCode::InvalidModel, "floating-point tensor overflows BF16: " + name};
                tensor.bfloat16_data[index] = rounded;
            }
        }
    }
    else if (info->dtype == "BF16")
    {
        if (info->size % sizeof(uint16_t) != 0)
            return Error{ErrorCode::InvalidModel, "invalid BF16 byte count: " + name};
        tensor.dtype = DType::BFloat16;
        auto mapped = MappedFileRange::open(info->path, info->offset, info->size);
        if (mapped && reinterpret_cast<uintptr_t>(mapped.value()->data()) % alignof(uint16_t) == 0)
        {
            tensor.mapped_data = mapped.value()->share_data();
            tensor.mapped_size = info->size;
            return tensor;
        }
        auto data = read_range(info->path, info->offset, info->size);
        if (!data)
            return data.error();
        tensor.bfloat16_data.resize(static_cast<size_t>(info->size / sizeof(uint16_t)));
        std::memcpy(tensor.bfloat16_data.data(), data.value().data(), static_cast<size_t>(info->size));
    }
    else if (info->dtype == "F32")
    {
        if (info->size % sizeof(float) != 0)
            return Error{ErrorCode::InvalidModel, "invalid F32 byte count: " + name};
        tensor.dtype = DType::Float32;
        auto mapped = MappedFileRange::open(info->path, info->offset, info->size);
        if (mapped && reinterpret_cast<uintptr_t>(mapped.value()->data()) % alignof(float) == 0)
        {
            tensor.mapped_data = mapped.value()->share_data();
            tensor.mapped_size = info->size;
            return tensor;
        }
        auto data = read_range(info->path, info->offset, info->size);
        if (!data)
            return data.error();
        tensor.float32_data.resize(static_cast<size_t>(info->size / sizeof(float)));
        std::memcpy(tensor.float32_data.data(), data.value().data(), static_cast<size_t>(info->size));
    }
    else if (info->dtype == "I64")
    {
        if (info->size % sizeof(int64_t) != 0)
            return Error{ErrorCode::InvalidModel, "invalid I64 byte count: " + name};
        tensor.dtype = DType::Int64;
        auto mapped = MappedFileRange::open(info->path, info->offset, info->size);
        if (mapped && reinterpret_cast<uintptr_t>(mapped.value()->data()) % alignof(int64_t) == 0)
        {
            tensor.mapped_data = mapped.value()->share_data();
            tensor.mapped_size = info->size;
            return tensor;
        }
        auto data = read_range(info->path, info->offset, info->size);
        if (!data)
            return data.error();
        tensor.int64_data.resize(static_cast<size_t>(info->size / sizeof(int64_t)));
        std::memcpy(tensor.int64_data.data(), data.value().data(), static_cast<size_t>(info->size));
    }
    else
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported safetensors dtype for tensor: " + name};
    }
    return tensor;
}

static float gguf_float_value(const TensorData& tensor, size_t index)
{
    if (tensor.dtype == DType::Float32)
        return tensor.float32_values()[index];
    return bit_cast_u32_to_f32(static_cast<uint32_t>(tensor.bfloat16_values()[index]) << 16);
}

Result<TensorData> SafetensorsArchive::load_gguf_tensor(const SafetensorInfo& info,
                                                        Optional<uint32_t> slice,
                                                        std::vector<uint32_t> shape,
                                                        bool preserve_float32) const
{
    if (!info.transform)
        return Error{ErrorCode::InvalidArgument, "GGUF tensor has no transformation"};
    const GgufTensorTransform& transform = *info.transform;
    if (shape.empty())
    {
        shape = info.shape;
        if (slice)
        {
            if (shape.empty() || *slice >= shape.front())
                return Error{ErrorCode::InvalidModel, "GGUF tensor slice exceeds its shape"};
            shape.erase(shape.begin());
        }
    }
    TensorData result;
    result.shape = std::move(shape);
    if (!transform.generated_i64.empty())
    {
        if (slice || result.element_count() != transform.generated_i64.size())
            return Error{ErrorCode::InvalidModel, "invalid GGUF generated integer tensor shape"};
        result.dtype = DType::Int64;
        result.int64_data = transform.generated_i64;
        return result;
    }
    if (transform.sources.empty())
        return Error{ErrorCode::InvalidModel, "GGUF transformation has no source ranges"};
    std::vector<TensorData> sources;
    sources.reserve(transform.sources.size());
    uint64_t total_elements = 0;
    for (const SafetensorInfo& source : transform.sources)
    {
        auto loaded = load_gguf_source(source, slice,
                                       preserve_float32 || transform.value_transform != GgufValueTransform::None);
        if (!loaded)
            return loaded.error();
        if (total_elements > std::numeric_limits<uint64_t>::max() - loaded.value().element_count())
            return Error{ErrorCode::InvalidModel, "GGUF transformed tensor element count overflows"};
        total_elements += loaded.value().element_count();
        sources.push_back(std::move(loaded).value());
    }
    if (result.element_count() != total_elements || total_elements > std::numeric_limits<size_t>::max())
        return Error{ErrorCode::InvalidModel, "GGUF transformation disagrees with its logical shape"};
    const uint32_t columns = result.shape.size() >= 2 ? result.shape.back() : 1;
    if (columns == 0)
        return Error{ErrorCode::InvalidModel, "GGUF transformed tensor has an empty column dimension"};
    const uint64_t rows = total_elements / columns;
    if ((!transform.row_indices.empty() && transform.row_indices.size() != rows)
        || (!transform.column_indices.empty() && transform.column_indices.size() != columns))
        return Error{ErrorCode::InvalidModel, "GGUF transformation permutation shape mismatch"};
    for (uint32_t row : transform.row_indices)
    {
        if (row >= rows)
            return Error{ErrorCode::InvalidModel, "GGUF transformed row index is out of range"};
    }
    for (uint32_t column : transform.column_indices)
    {
        if (column >= columns)
            return Error{ErrorCode::InvalidModel, "GGUF transformed column index is out of range"};
    }
    const DType source_dtype = sources.front().dtype;
    if (is_qnk_dtype(source_dtype))
    {
        if (transform.value_transform != GgufValueTransform::None || !transform.column_indices.empty()
            || result.shape.size() != 2)
            return Error{ErrorCode::UnsupportedModel, "GGUF quantized transforms require row moves or input column metadata"};
        result.dtype = source_dtype;
        if (sources.size() == 1 && transform.row_indices.empty())
        {
            auto target_shape = std::move(result.shape);
            result = std::move(sources.front());
            result.shape = std::move(target_shape);
        }
        else
        {
            const uint64_t row_size = qnk_storage_bytes(source_dtype, 1, columns);
            if (row_size == 0 || rows > std::numeric_limits<size_t>::max() / row_size)
                return Error{ErrorCode::InvalidModel, "GGUF quantized transformation size overflows"};
            uint64_t source_rows = 0;
            for (const TensorData& source : sources)
            {
                if (source.dtype != source_dtype || source.shape.size() != 2 || source.shape[1] != columns)
                    return Error{ErrorCode::InvalidModel, "GGUF concatenated quantized tensors have different encodings"};
                const auto values = source.qnk_values();
                const uint64_t expected_size = qnk_storage_bytes(source_dtype, source.shape[0], columns);
                if (expected_size == 0 || values.size() != expected_size
                    || source_rows > rows || source.shape[0] > rows - source_rows)
                    return Error{ErrorCode::InvalidModel, "GGUF quantized source byte count mismatch"};
                source_rows += source.shape[0];
            }
            if (source_rows != rows)
                return Error{ErrorCode::InvalidModel, "GGUF quantized source byte count mismatch"};
            if (transform.row_indices.empty())
            {
                const size_t total_size = static_cast<size_t>(rows * row_size);
                result.quantized_data.reserve(total_size);
                for (const TensorData& source : sources)
                {
                    const auto values = source.qnk_values();
                    result.quantized_data.insert(result.quantized_data.end(), values.begin(), values.end());
                }
            }
            else
            {
                result.quantized_data.resize(static_cast<size_t>(rows * row_size));
                for (size_t row = 0; row < static_cast<size_t>(rows); ++row)
                {
                    const uint64_t source_row = transform.row_indices[row];
                    uint64_t source_row_begin = 0;
                    for (const TensorData& source : sources)
                    {
                        const uint64_t source_row_end = source_row_begin + source.shape[0];
                        if (source_row < source_row_end)
                        {
                            const uint64_t row_in_source = source_row - source_row_begin;
                            const auto values = source.qnk_values();
                            std::memcpy(result.quantized_data.data() + row * row_size,
                                        values.data() + row_in_source * row_size,
                                        static_cast<size_t>(row_size));
                            break;
                        }
                        source_row_begin = source_row_end;
                    }
                }
            }
        }
        result.input_column_indices = transform.input_column_indices;
        return result;
    }
    if (source_dtype == DType::MxFp4)
    {
        if (transform.value_transform != GgufValueTransform::None || !transform.column_indices.empty()
            || result.shape.size() != 2 || columns % 32 != 0)
            return Error{ErrorCode::UnsupportedModel, "GGUF MXFP4 transforms require row moves or input column metadata"};
        result.dtype = DType::MxFp4;
        uint64_t source_rows = 0;
        for (const TensorData& source : sources)
        {
            if (source.dtype != DType::MxFp4 || source.shape.size() != 2 || source.shape[1] != columns
                || source.mxfp4_file_storage
                || source.mxfp4_blocks.size() != static_cast<uint64_t>(source.shape[0]) * columns / 2
                || source.mxfp4_scales.size() != static_cast<uint64_t>(source.shape[0]) * columns / 32
                || source_rows > rows || source.shape[0] > rows - source_rows)
                return Error{ErrorCode::InvalidModel, "GGUF MXFP4 source byte count mismatch"};
            source_rows += source.shape[0];
        }
        if (source_rows != rows)
            return Error{ErrorCode::InvalidModel, "GGUF MXFP4 source row count mismatch"};
        result.mxfp4_blocks.resize(static_cast<size_t>(rows) * columns / 2);
        result.mxfp4_scales.resize(static_cast<size_t>(rows) * columns / 32);
        const size_t block_row_bytes = columns / 2;
        const size_t scale_row_bytes = columns / 32;
        for (size_t row = 0; row < static_cast<size_t>(rows); ++row)
        {
            const uint64_t source_row = transform.row_indices.empty() ? row : transform.row_indices[row];
            uint64_t source_row_begin = 0;
            for (const TensorData& source : sources)
            {
                const uint64_t source_row_end = source_row_begin + source.shape[0];
                if (source_row < source_row_end)
                {
                    const size_t local_row = static_cast<size_t>(source_row - source_row_begin);
                    std::memcpy(result.mxfp4_blocks.data() + row * block_row_bytes,
                                source.mxfp4_blocks.data() + local_row * block_row_bytes,
                                block_row_bytes);
                    std::memcpy(result.mxfp4_scales.data() + row * scale_row_bytes,
                                source.mxfp4_scales.data() + local_row * scale_row_bytes,
                                scale_row_bytes);
                    break;
                }
                source_row_begin = source_row_end;
            }
        }
        result.input_column_indices = transform.input_column_indices;
        auto valid_columns = check_input_columns(result);
        if (!valid_columns)
            return Error{ErrorCode::InvalidModel, valid_columns.error().message};
        return result;
    }
    for (const TensorData& source : sources)
    {
        if ((source.dtype != DType::Float32 && source.dtype != DType::BFloat16)
            || (source.dtype == DType::Float32 && source.float32_values().size() != source.element_count())
            || (source.dtype == DType::BFloat16 && source.bfloat16_values().size() != source.element_count()))
            return Error{ErrorCode::UnsupportedModel, "unsupported GGUF floating-point transformation source"};
    }
    if (!transform.input_column_indices.empty())
        return Error{ErrorCode::UnsupportedModel, "GGUF input column metadata requires a quantized matrix"};
    if (sources.size() == 1 && transform.row_indices.empty() && transform.column_indices.empty()
        && transform.value_transform == GgufValueTransform::None)
    {
        auto target_shape = std::move(result.shape);
        result = std::move(sources.front());
        result.shape = std::move(target_shape);
        return result;
    }
    std::vector<float> joined;
    if (sources.size() > 1)
    {
        joined.reserve(static_cast<size_t>(total_elements));
        for (const TensorData& source : sources)
        {
            for (size_t i = 0; i < source.element_count(); ++i)
                joined.push_back(gguf_float_value(source, i));
        }
    }
    result.dtype = preserve_float32 ? DType::Float32 : DType::BFloat16;
    if (preserve_float32)
        result.float32_data.resize(static_cast<size_t>(total_elements));
    else
        result.bfloat16_data.resize(static_cast<size_t>(total_elements));
    for (size_t row = 0; row < static_cast<size_t>(rows); ++row)
    {
        const uint64_t source_row = transform.row_indices.empty() ? row : transform.row_indices[row];
        for (uint32_t column = 0; column < columns; ++column)
        {
            const uint32_t source_column = transform.column_indices.empty() ? column : transform.column_indices[column];
            const size_t source_index = static_cast<size_t>(source_row * columns + source_column);
            float value = sources.size() == 1 ? gguf_float_value(sources.front(), source_index) : joined[source_index];
            if (transform.value_transform == GgufValueTransform::SubtractOne)
                value -= 1.0f;
            else if (transform.value_transform == GgufValueTransform::LogNegative)
            {
                if (!(value < 0.0f))
                    return Error{ErrorCode::InvalidModel, "GGUF SSM A must be negative"};
                value = std::log(-value);
            }
            if (!std::isfinite(value))
                return Error{ErrorCode::InvalidModel, "GGUF transformation produced a non-finite value"};
            const size_t destination = row * columns + column;
            if (preserve_float32)
                result.float32_data[destination] = value;
            else
            {
                result.bfloat16_data[destination] = float_to_bfloat16(value);
            }
        }
    }
    return result;
}

Result<TensorData> SafetensorsArchive::load_gguf_source(SafetensorInfo info,
                                                        Optional<uint32_t> slice,
                                                        bool preserve_float32)
{
    info.transform.reset();
    if (slice)
    {
        if (info.shape.size() < 2 || *slice >= info.shape[0] || info.size % info.shape[0] != 0)
            return Error{ErrorCode::InvalidModel, "invalid GGUF transformed tensor slice"};
        info.size /= info.shape[0];
        info.offset += static_cast<uint64_t>(*slice) * info.size;
        info.shape.erase(info.shape.begin());
    }
    SafetensorsArchive archive;
    archive.gguf_source = true;
    archive.tensors.emplace("source", std::move(info));
    return preserve_float32 ? archive.load_float32_tensor("source") : archive.load_tensor("source");
}

static Result<TensorData> defer_gguf_qnk(const SafetensorInfo& info,
                                         DType dtype,
                                         uint32_t rows,
                                         uint32_t columns,
                                         Optional<uint32_t> slice = nullopt,
                                         uint32_t expert_count = 0)
{
    if (!info.transform)
        return Error{ErrorCode::InvalidArgument, "GGUF Qn_K tensor has no transformation"};
    if ((!slice && !has_shape(info.shape, {rows, columns}))
        || (slice && (info.shape.size() != 3 || info.shape[0] != expert_count || info.shape[1] != rows || info.shape[2] != columns)))
        return Error{ErrorCode::InvalidModel, "GGUF Qn_K transform shape mismatch"};
    if (!qnk_shape_supported(dtype, rows, columns))
        return Error{ErrorCode::InvalidArgument, "invalid deferred Qn_K tensor shape"};
    const GgufTensorTransform& transform = *info.transform;
    if (!transform.row_indices.empty() || !transform.column_indices.empty()
        || transform.value_transform != GgufValueTransform::None || !transform.generated_i64.empty())
        return Error{ErrorCode::UnsupportedModel, "deferred GGUF Qn_K transform requires raw row ranges"};
    if (transform.sources.empty() || transform.sources.size() > 2)
        return Error{ErrorCode::UnsupportedModel, "deferred GGUF Qn_K transform supports one or two source ranges"};

    TensorData tensor;
    tensor.dtype = dtype;
    tensor.shape = {rows, columns};
    tensor.input_column_indices = transform.input_column_indices;
    auto valid_columns = check_input_columns(tensor);
    if (!valid_columns)
        return Error{ErrorCode::InvalidModel, valid_columns.error().message};

    auto storage = std::make_shared<WeightStorage>();
    uint64_t total_rows = 0;
    for (size_t index = 0; index < transform.sources.size(); ++index)
    {
        const SafetensorInfo& source = transform.sources[index];
        if (source.dtype != "U8" || source.gguf_dtype != dtype)
            return Error{ErrorCode::InvalidModel, "GGUF Qn_K transform source encoding mismatch"};

        uint32_t source_rows = 0;
        uint64_t offset = source.offset;
        uint64_t size = source.size;
        if (slice)
        {
            if (expert_count == 0 || source.shape.size() != 3 || source.shape[0] != expert_count
                || *slice >= expert_count || source.shape[2] != columns || source.size % expert_count != 0)
                return Error{ErrorCode::InvalidModel, "invalid GGUF Qn_K Expert bank slice"};
            source_rows = source.shape[1];
            size /= expert_count;
            const uint64_t relative = static_cast<uint64_t>(*slice) * size;
            if (*slice != 0 && relative / *slice != size)
                return Error{ErrorCode::InvalidModel, "GGUF Qn_K Expert slice offset overflows"};
            if (source.offset > std::numeric_limits<uint64_t>::max() - source.size
                || source.offset > std::numeric_limits<uint64_t>::max() - relative)
                return Error{ErrorCode::InvalidModel, "GGUF Qn_K Expert bank range overflows"};
            offset += relative;
            const uint64_t bank_end = source.offset + source.size;
            if (offset > bank_end || size > bank_end - offset)
                return Error{ErrorCode::InvalidModel, "GGUF Qn_K Expert slice exceeds its source range"};
        }
        else
        {
            if (source.shape.size() != 2 || source.shape[1] != columns)
                return Error{ErrorCode::InvalidModel, "invalid GGUF Qn_K source matrix shape"};
            source_rows = source.shape[0];
        }

        if (source_rows == 0 || size != qnk_storage_bytes(dtype, source_rows, columns)
            || total_rows > std::numeric_limits<uint64_t>::max() - source_rows)
            return Error{ErrorCode::InvalidModel, "invalid GGUF Qn_K source byte count"};
        auto range = set_qnk_file_range(*storage, source, offset, size, index);
        if (!range)
            return range.error();
        total_rows += source_rows;
    }
    if (total_rows != rows)
        return Error{ErrorCode::InvalidModel, "GGUF Qn_K ranges disagree with the requested row count"};
    tensor.mxfp4_file_storage = std::move(storage);
    return tensor;
}

Result<TensorData> SafetensorsArchive::load_qnk_tensor(const std::string& name,
                                                       DType dtype,
                                                       uint32_t rows,
                                                       uint32_t columns,
                                                       uint32_t flags, const SafetensorInfo* source) const
{
    if (!source)
        source = find(name);
    if (source && source->transform)
    {
        if (has_flag(flags, SafetensorLoadDeferMxfp4Data))
        {
            auto deferred = defer_gguf_qnk(*source, dtype, rows, columns);
            if (deferred || deferred.error().code != ErrorCode::UnsupportedModel)
                return deferred;
        }
        auto tensor = load_gguf_tensor(*source);
        if (!tensor)
            return tensor.error();
        if (tensor.value().dtype != dtype || !has_shape(tensor.value().shape, {rows, columns}))
            return Error{ErrorCode::InvalidModel, "transformed GGUF Qn_K shape mismatch: " + name};
        return tensor;
    }
    const uint64_t size = qnk_storage_bytes(dtype, rows, columns);
    if (!size)
        return Error{ErrorCode::InvalidArgument, "invalid Qn_K tensor shape: " + name};
    if (!source || !source->is_bytes() || source->size != size)
        return Error{ErrorCode::InvalidModel, "invalid Qn_K safetensors tensor: " + name};
    if (source->gguf_dtype && source->gguf_dtype != dtype)
        return Error{ErrorCode::InvalidModel, "Qn_K tensor GGUF type disagrees with its dtype: " + name};

    QuantizedTensorInfo info{dtype, rows, columns, 0, nullptr};
    const SafetensorInfo* fields[QuantFieldCount] = {};
    if ((metadata & ((1u << QnkShape) | (1u << QnkColumns))) && find_metadata(name, fields)
        && (fields[QnkShape] || fields[QnkColumns]))
    {
        auto encoding = tensor_encoding(*this, name, source, fields);
        if (!encoding)
            return encoding.error();
        info = encoding.value();
        if (info.dtype != dtype || info.rows != rows || info.columns != columns)
            return Error{ErrorCode::InvalidModel, "Qn_K tensor metadata disagrees with requested matrix shape: " + name};
    }
    return load_qnk_range(*source, info, source->offset, size, flags, !source->gguf_dtype);
}

Result<TensorData> SafetensorsArchive::load_qnk_expert(const Bank& source,
                                                       DType dtype,
                                                       uint32_t expert_id,
                                                       uint32_t expert_count,
                                                       uint32_t rows,
                                                       uint32_t columns,
                                                       uint32_t flags) const
{
    const std::string& name = source.name;
    const SafetensorInfo* info = source.info;
    if (info && info->transform)
    {
        if (has_flag(flags, SafetensorLoadDeferMxfp4Data))
        {
            if (info->shape.empty() || info->shape[0] != expert_count)
                return Error{ErrorCode::InvalidModel, "transformed GGUF Qn_K Expert mismatch: " + name};
            auto deferred = defer_gguf_qnk(*info, dtype, rows, columns, expert_id, expert_count);
            if (deferred || deferred.error().code != ErrorCode::UnsupportedModel)
                return deferred;
        }
        auto tensor = load_gguf_tensor(*info, expert_id, {rows, columns});
        if (!tensor)
            return tensor.error();
        if (tensor.value().dtype != dtype || !has_shape(tensor.value().shape, {rows, columns})
            || info->shape.empty() || info->shape[0] != expert_count)
            return Error{ErrorCode::InvalidModel, "transformed GGUF Qn_K Expert mismatch: " + name};
        return tensor;
    }
    const uint64_t size = qnk_storage_bytes(dtype, rows, columns);
    if (expert_id >= expert_count || !size)
        return Error{ErrorCode::InvalidArgument, "invalid Qn_K Expert shape: " + name};
    if (!info || info->dtype != "U8" || size > UINT64_MAX / expert_count || info->size != size * expert_count)
        return Error{ErrorCode::InvalidModel, "invalid Qn_K Expert tensor: " + name};
    if (info->gguf_dtype && info->gguf_dtype != dtype)
        return Error{ErrorCode::InvalidModel, "Qn_K Expert GGUF type disagrees with its dtype: " + name};
    if (info->offset > UINT64_MAX - info->size)
        return Error{ErrorCode::InvalidModel, "Qn_K Expert source range overflows: " + name};

    // The checked bank size and expert index bound both ends of this slice.
    const uint64_t offset = info->offset + expert_id * size;
    return load_qnk_range(*info, {dtype, rows, columns, 0, nullptr}, offset, size, flags, true);
}

Result<TensorData> SafetensorsArchive::load_mxfp4_tensor(const std::string& blocks_name, const std::string& scales_name, uint32_t rows, uint32_t columns, uint32_t flags) const
{
    const SafetensorInfo* blocks = gguf_source ? find(blocks_name) : nullptr;
    if (blocks && blocks->gguf_dtype == DType::MxFp4)
    {
        if (!has_shape(blocks->shape, {rows, columns})
            || !blocks->size || blocks->size != block_storage_bytes(DType::MxFp4, rows, columns))
            return Error{ErrorCode::InvalidModel, "invalid GGUF MXFP4 matrix: " + blocks_name};
        TensorData tensor;
        tensor.dtype = DType::MxFp4;
        tensor.shape = {rows, columns};
        if (has_flag(flags, SafetensorLoadDeferMxfp4Data))
        {
            auto storage = std::make_shared<WeightStorage>();
            storage->layout = WeightLayout::GgufBlockInterleaved;
            storage->blocks_path = blocks->path;
            storage->blocks_offset = blocks->offset;
            storage->blocks_size = blocks->size;
            tensor.mxfp4_file_storage = std::move(storage);
            return tensor;
        }
        auto raw = MappedFileRange::open(blocks->path, blocks->offset, blocks->size);
        if (!raw)
            return raw.error();
        tensor.mxfp4_blocks.resize(static_cast<size_t>(rows) * columns / 2);
        tensor.mxfp4_scales.resize(static_cast<size_t>(rows) * columns / 32);
        if (!unpack_gguf_mxfp4({raw.value()->data(), raw.value()->size()},
                               {tensor.mxfp4_blocks.data(), tensor.mxfp4_blocks.size()},
                               {tensor.mxfp4_scales.data(), tensor.mxfp4_scales.size()}))
            return Error{ErrorCode::InvalidModel, "invalid GGUF MXFP4 blocks: " + blocks_name};
        return tensor;
    }
    std::string key;
    const std::string& scale = scale_key(blocks_name, scales_name, key);
    const SafetensorInfo* scales = nullptr;
    if (packed)
    {
        std::string tmp;
        blocks = find_packed(*this, blocks_name, tmp);
        scales = find_packed(*this, scale, tmp);
        if ((blocks == nullptr) != (scales == nullptr))
            return Error{ErrorCode::InvalidModel, "incomplete packed MXFP4 tensor pair: " + blocks_name};
    }
    if (!scales)
    {
        if (!gguf_source)
            blocks = find(blocks_name);
        scales = find(scale);
    }
    if (!blocks || !scales || blocks->dtype != "I8" || scales->dtype != "F8_E8M0"
        || rows == 0 || columns == 0 || columns % 32 != 0
        || blocks->size != static_cast<uint64_t>(rows) * columns / 2
        || scales->size != static_cast<uint64_t>(rows) * columns / 32
        || !has_shape(blocks->shape, {rows, columns / 2})
        || !has_shape(scales->shape, {rows, columns / 32}))
    {
        return Error{ErrorCode::InvalidModel, "invalid packed MXFP4 tensor: " + blocks_name};
    }

    return load_mxfp4_matrix(*blocks, *scales, blocks->offset, scales->offset, rows, columns, flags);
}

Result<TensorData> SafetensorsArchive::load_mxfp4(const std::string& gate_blocks_name, const std::string& gate_scales_name,
                                                  const std::string& up_blocks_name, const std::string& up_scales_name,
                                                  uint32_t rows, uint32_t columns, uint32_t flags) const
{
    if (rows == 0 || columns == 0 || rows > std::numeric_limits<uint32_t>::max() / 2
        || columns % 32 != 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid interleaved MXFP4 tensor: " + gate_blocks_name};
    }
    const uint64_t block_size = static_cast<uint64_t>(rows) * columns / 2;
    const uint64_t scale_size = static_cast<uint64_t>(rows) * columns / 32;
    const SafetensorInfo* gguf_gate = gguf_source ? find(gate_blocks_name) : nullptr;
    if (gguf_gate && gguf_gate->gguf_dtype == DType::MxFp4 && has_flag(flags, SafetensorLoadDeferMxfp4Data))
    {
        const SafetensorInfo* gguf_up = find(up_blocks_name);
        if (!gguf_up || gguf_up->gguf_dtype != DType::MxFp4 || !has_shape(gguf_gate->shape, {rows, columns})
            || gguf_up->shape != gguf_gate->shape
            || gguf_gate->size != block_storage_bytes(DType::MxFp4, rows, columns) || gguf_up->size != gguf_gate->size)
            return Error{ErrorCode::InvalidModel, "invalid GGUF interleaved MXFP4 projections: " + gate_blocks_name};
        TensorData tensor;
        tensor.dtype = DType::MxFp4;
        tensor.shape = {rows * 2, columns};
        auto storage = std::make_shared<WeightStorage>();
        storage->layout = WeightLayout::GgufBlockInterleaved;
        storage->blocks_path = gguf_gate->path;
        storage->blocks_offset = gguf_gate->offset;
        storage->blocks_size = gguf_gate->size;
        storage->secondary_blocks_path = gguf_up->path;
        storage->secondary_blocks_offset = gguf_up->offset;
        storage->secondary_blocks_size = gguf_up->size;
        storage->interleave_rows = true;
        tensor.mxfp4_file_storage = std::move(storage);
        return tensor;
    }
    if (has_flag(flags, SafetensorLoadDeferMxfp4Data))
    {
        std::string gate_key;
        std::string up_key;
        const std::string& gate_scale = scale_key(gate_blocks_name, gate_scales_name, gate_key);
        const std::string& up_scale = scale_key(up_blocks_name, up_scales_name, up_key);
        const SafetensorInfo* gate_blocks = nullptr;
        const SafetensorInfo* gate_scales = nullptr;
        const SafetensorInfo* up_blocks = nullptr;
        const SafetensorInfo* up_scales = nullptr;
        if (packed)
        {
            std::string key;
            gate_blocks = find_packed(*this, gate_blocks_name, key);
            gate_scales = find_packed(*this, gate_scale, key);
            up_blocks = find_packed(*this, up_blocks_name, key);
            up_scales = find_packed(*this, up_scale, key);
            if ((gate_blocks || gate_scales || up_blocks || up_scales) && !(gate_blocks && gate_scales && up_blocks && up_scales))
                return Error{ErrorCode::InvalidModel, "incomplete packed interleaved MXFP4 tensor: " + gate_blocks_name};
        }
        if (!gate_blocks)
        {
            gate_blocks = find(gate_blocks_name);
            gate_scales = find(gate_scale);
            up_blocks = find(up_blocks_name);
            up_scales = find(up_scale);
        }
        if (!gate_blocks || !gate_scales || !up_blocks || !up_scales
            || gate_blocks->dtype != "I8" || up_blocks->dtype != "I8"
            || gate_scales->dtype != "F8_E8M0" || up_scales->dtype != "F8_E8M0"
            || gate_blocks->size != block_size || up_blocks->size != block_size
            || gate_scales->size != scale_size || up_scales->size != scale_size
            || !has_shape(gate_blocks->shape, {rows, columns / 2})
            || up_blocks->shape != gate_blocks->shape
            || !has_shape(gate_scales->shape, {rows, columns / 32})
            || up_scales->shape != gate_scales->shape)
        {
            return Error{ErrorCode::InvalidModel, "invalid interleaved MXFP4 tensor: " + gate_blocks_name};
        }
        TensorData tensor;
        tensor.dtype = DType::MxFp4;
        tensor.shape = {rows * 2, columns};
        auto storage = std::make_shared<WeightStorage>();
        storage->blocks_path = gate_blocks->path;
        storage->blocks_offset = gate_blocks->offset;
        storage->blocks_size = gate_blocks->size;
        storage->scales_path = gate_scales->path;
        storage->scales_offset = gate_scales->offset;
        storage->scales_size = gate_scales->size;
        storage->secondary_blocks_path = up_blocks->path;
        storage->secondary_blocks_offset = up_blocks->offset;
        storage->secondary_blocks_size = up_blocks->size;
        storage->secondary_scales_path = up_scales->path;
        storage->secondary_scales_offset = up_scales->offset;
        storage->secondary_scales_size = up_scales->size;
        storage->interleave_rows = true;
        tensor.mxfp4_file_storage = std::move(storage);
        return tensor;
    }

    if (block_size > std::numeric_limits<size_t>::max() / 2)
        return Error{ErrorCode::InvalidModel, "invalid interleaved MXFP4 tensor: " + gate_blocks_name};

    auto gate = load_mxfp4_tensor(gate_blocks_name, gate_scales_name, rows, columns);
    auto up = load_mxfp4_tensor(up_blocks_name, up_scales_name, rows, columns);
    if (!gate)
        return gate.error();
    if (!up)
        return up.error();
    TensorData tensor;
    tensor.dtype = DType::MxFp4;
    tensor.shape = {rows * 2, columns};
    const size_t block_row_size = columns / 2;
    const size_t scale_row_size = columns / 32;
    tensor.mxfp4_blocks.resize(static_cast<size_t>(block_size * 2));
    tensor.mxfp4_scales.resize(static_cast<size_t>(scale_size * 2));
    for (uint32_t row = 0; row < rows; ++row)
    {
        std::memcpy(tensor.mxfp4_blocks.data() + static_cast<size_t>(row * 2) * block_row_size, gate.value().mxfp4_blocks.data() + static_cast<size_t>(row) * block_row_size, block_row_size);
        std::memcpy(tensor.mxfp4_blocks.data() + static_cast<size_t>(row * 2 + 1) * block_row_size, up.value().mxfp4_blocks.data() + static_cast<size_t>(row) * block_row_size, block_row_size);
        std::memcpy(tensor.mxfp4_scales.data() + static_cast<size_t>(row * 2) * scale_row_size, gate.value().mxfp4_scales.data() + static_cast<size_t>(row) * scale_row_size, scale_row_size);
        std::memcpy(tensor.mxfp4_scales.data() + static_cast<size_t>(row * 2 + 1) * scale_row_size, up.value().mxfp4_scales.data() + static_cast<size_t>(row) * scale_row_size, scale_row_size);
    }
    return tensor;
}

Result<void> SafetensorsArchive::check_bytes(const std::string& name, std::initializer_list<uint32_t> shape,
                                             const char* description) const
{
    const SafetensorInfo* info = find(name);
    if (!info)
        return Error{ErrorCode::InvalidModel, std::string(description) + " is missing tensor: " + name};

    // The file header already checked the byte count for ordinary U8 tensors.
    if (!info->is_bytes() || info->gguf_dtype || !has_shape(info->shape, shape))
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(description) + " tensor: " + name};
    return {};
}

Result<std::shared_ptr<const uint8_t>> SafetensorsArchive::map_bfloat16_bank(const std::string& name,
                                                                             uint32_t count, uint32_t rows, uint32_t columns) const
{
    const SafetensorInfo* info = find(name);
    const uint64_t elements = static_cast<uint64_t>(rows) * columns;
    if (!info || !info->is_bfloat16() || !count || !elements || !has_shape(info->shape, {count, rows, columns})
        || elements > SIZE_MAX / sizeof(uint16_t) || elements > UINT64_MAX / sizeof(uint16_t) / count
        || info->size != elements * sizeof(uint16_t) * count || info->offset > UINT64_MAX - info->size)
        return Error{ErrorCode::InvalidModel, "invalid BF16 Expert bank tensor: " + name};

    // An unaligned bank still supports individual copied slices.
    auto mapped = MappedFileRange::open(info->path, info->offset, info->size);
    if (!mapped || reinterpret_cast<uintptr_t>(mapped.value()->data()) % alignof(uint16_t) != 0)
        return std::shared_ptr<const uint8_t>();
    return mapped.value()->share_data();
}

Result<TensorData> SafetensorsArchive::load_bfloat16_slice(const Bank& source, uint32_t index, std::vector<uint32_t> shape) const
{
    const std::string& name = source.name;
    const SafetensorInfo* info = source.info;
    if (info && info->transform)
        return load_gguf_tensor(*info, index, std::move(shape));
    if (!info || !info->is_bfloat16() || info->shape.empty() || index >= info->shape[0])
        return Error{ErrorCode::InvalidModel, "invalid BF16 tensor slice: " + name};
    uint64_t element_count = 1;
    if (std::find(shape.begin(), shape.end(), 0) != shape.end())
    {
        element_count = 0;
    }
    else
    {
        for (uint32_t dimension : shape)
        {
            if (element_count > std::numeric_limits<uint64_t>::max() / dimension)
                return Error{ErrorCode::InvalidModel, "BF16 tensor slice shape overflows: " + name};
            element_count *= dimension;
        }
    }
    if (element_count > std::numeric_limits<uint64_t>::max() / sizeof(uint16_t)
        || element_count > std::numeric_limits<size_t>::max() / sizeof(uint16_t))
        return Error{ErrorCode::InvalidModel, "BF16 tensor slice size overflows: " + name};
    const uint64_t slice_size = element_count * sizeof(uint16_t);
    const uint64_t slice_count = info->shape[0];
    if (info->size % slice_count != 0 || info->size / slice_count != slice_size)
        return Error{ErrorCode::InvalidModel, "BF16 tensor slice shape mismatch: " + name};
    const uint64_t relative_offset = static_cast<uint64_t>(index) * slice_size;

    TensorData tensor;
    tensor.dtype = DType::BFloat16;
    tensor.shape = std::move(shape);
    auto mapped = MappedFileRange::open(info->path, info->offset + relative_offset, slice_size);
    if (mapped && reinterpret_cast<uintptr_t>(mapped.value()->data()) % alignof(uint16_t) == 0)
    {
        tensor.mapped_data = mapped.value()->share_data();
        tensor.mapped_size = slice_size;
        return tensor;
    }
    auto data = read_range(info->path, info->offset + relative_offset, slice_size);
    if (!data)
        return data.error();
    tensor.bfloat16_data.resize(static_cast<size_t>(element_count));
    std::memcpy(tensor.bfloat16_data.data(), data.value().data(), static_cast<size_t>(slice_size));
    return tensor;
}

Result<TensorData> SafetensorsArchive::load_mxfp4_expert(const Bank& data_bank, const Bank& scale_bank, std::string& key,
                                                         uint32_t expert_id, uint32_t rows, uint32_t columns, uint32_t flags) const
{
    const std::string& blocks_name = data_bank.name;
    const std::string& scales_name = scale_bank.name;
    const SafetensorInfo* blocks = data_bank.info;
    const SafetensorInfo* scales = scale_bank.info;
    if (!blocks || !scales || blocks->dtype != "U8" || scales->dtype != "U8"
        || rows == 0 || columns == 0 || columns % 32 != 0
        || blocks->shape.size() != 4 || scales->shape.size() != 3)
        return Error{ErrorCode::InvalidModel, "invalid MXFP4 expert tensors: " + blocks_name};
    if (!has_shape(blocks->shape, {blocks->shape[0], rows, columns / 32, 16})
        || !has_shape(scales->shape, {blocks->shape[0], rows, columns / 32}) || expert_id >= blocks->shape[0])
        return Error{ErrorCode::InvalidModel, "invalid MXFP4 expert tensors: " + blocks_name};

    const uint64_t block_size = static_cast<uint64_t>(rows) * columns / 2;
    const uint64_t scale_size = static_cast<uint64_t>(rows) * columns / 32;
    const uint64_t expert_count = blocks->shape[0];
    if (packed)
    {
        key.reserve(sizeof(packed_prefix) + 10 + std::max(blocks_name.size(), scales_name.size()));
        key.assign(packed_prefix).append(std::to_string(expert_id)).append(".");
        const size_t prefix = key.size();
        const SafetensorInfo* data = find(key.append(blocks_name));
        key.resize(prefix);
        const SafetensorInfo* scale = find(key.append(scales_name));
        if (data || scale)
        {
            if (!data || !scale)
                return Error{ErrorCode::InvalidModel, "incomplete packed MXFP4 Expert pair: " + blocks_name};
            if (data->dtype != "U8" || scale->dtype != "U8" || data->size != block_size || scale->size != scale_size
                || !has_shape(data->shape, {rows, columns / 32, 16}) || !has_shape(scale->shape, {rows, columns / 32}))
                return Error{ErrorCode::InvalidModel, "invalid packed MXFP4 Expert tensors: " + blocks_name};
            return load_mxfp4_matrix(*data, *scale, data->offset, scale->offset, rows, columns, flags);
        }
    }
    if (block_size > UINT64_MAX / expert_count || blocks->size != block_size * expert_count || scales->size != scale_size * expert_count)
        return Error{ErrorCode::InvalidModel, "invalid MXFP4 Expert tensors: " + blocks_name};
    return load_mxfp4_matrix(*blocks, *scales, blocks->offset + expert_id * block_size,
                             scales->offset + expert_id * scale_size, rows, columns, flags);
}

} // namespace moe
} // namespace ncnn
