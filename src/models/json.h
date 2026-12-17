#ifndef NCNN_MOE_MODELS_JSON_H
#define NCNN_MOE_MODELS_JSON_H

#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

// Member lookup inspects only direct members of the supplied JSON object.
NCNN_MOE_NODISCARD Optional<StringView> find_manifest_member(StringView json,
                                                             StringView key);
NCNN_MOE_NODISCARD Optional<std::string> find_manifest_member(const std::string& json,
                                                              const std::string& key);
NCNN_MOE_NODISCARD bool parse_json_string(StringView json,
                                          std::size_t& position,
                                          std::string* decoded);
NCNN_MOE_NODISCARD bool parse_json_value(StringView json, std::size_t& position);

inline bool is_space(char value) noexcept
{
    return value == ' ' || value == '\t' || value == '\r' || value == '\n';
}

inline std::size_t skip_space(StringView value, std::size_t offset)
{
    while (offset < value.size() && is_space(value[offset]))
        ++offset;
    return offset;
}

inline Optional<std::size_t> json_value_offset(StringView object, StringView key)
{
    const Optional<StringView> value = find_manifest_member(object, key);
    if (!value)
        return nullopt;
    return static_cast<std::size_t>(value->data() - object.data());
}

inline Optional<std::string> json_string(StringView object, StringView key)
{
    const Optional<StringView> value = find_manifest_member(object, key);
    if (!value || value->empty() || value->front() != '"')
        return nullopt;

    std::size_t position = 0;
    std::string decoded;
    if (!parse_json_string(*value, position, &decoded) || position != value->size())
        return nullopt;
    return decoded;
}

inline Optional<int64_t> json_integer(StringView object, StringView key)
{
    const auto offset_result = json_value_offset(object, key);
    if (!offset_result)
        return nullopt;
    std::size_t end = *offset_result;
    while (end < object.size()
           && object[end] != ','
           && object[end] != '}'
           && object[end] != ']'
           && !is_space(object[end]))
    {
        ++end;
    }
    int64_t result = 0;
    if (!parse_i64(object.data() + *offset_result, object.data() + end, &result))
        return nullopt;
    return result;
}

inline Optional<double> json_number(StringView object, StringView key)
{
    const auto offset_result = json_value_offset(object, key);
    if (!offset_result)
        return nullopt;
    std::size_t end = *offset_result;
    while (end < object.size()
           && object[end] != ','
           && object[end] != '}'
           && object[end] != ']'
           && !is_space(object[end]))
    {
        ++end;
    }
    const std::string token(object.substr(*offset_result, end - *offset_result));
    char* parsed_end = nullptr;
    const double result = std::strtod(token.c_str(), &parsed_end);
    if (parsed_end == token.c_str() || *parsed_end != '\0')
        return nullopt;
    return result;
}

inline Optional<bool> json_boolean(StringView object, StringView key)
{
    const Optional<StringView> value = find_manifest_member(object, key);
    if (!value)
        return nullopt;
    if (*value == "true")
        return true;
    if (*value == "false")
        return false;
    return nullopt;
}

inline Optional<std::vector<int64_t>> json_integer_array(StringView object, StringView key)
{
    const Optional<StringView> value = find_manifest_member(object, key);
    if (!value || value->empty() || value->front() != '[')
        return nullopt;

    const StringView array = *value;
    std::vector<int64_t> result;
    std::size_t offset = skip_space(array, 1);
    if (offset < array.size() && array[offset] == ']')
    {
        if (offset + 1 != array.size())
            return nullopt;
        return result;
    }
    while (offset < array.size())
    {
        const std::size_t value_start = offset;
        while (offset < array.size()
               && array[offset] != ','
               && array[offset] != ']'
               && !is_space(array[offset]))
        {
            ++offset;
        }
        int64_t item = 0;
        if (!parse_i64(array.data() + value_start, array.data() + offset, &item))
            return nullopt;
        result.push_back(item);
        offset = skip_space(array, offset);
        if (offset >= array.size())
            return nullopt;
        if (array[offset] == ']')
        {
            if (offset + 1 != array.size())
                return nullopt;
            return result;
        }
        if (array[offset] != ',')
            return nullopt;
        offset = skip_space(array, offset + 1);
    }
    return nullopt;
}

inline std::string json_escape(StringView value)
{
    std::string result;
    result.reserve(value.size() + 2);
    result.push_back('"');
    for (const char character : value)
    {
        switch (character)
        {
        case '"': result += "\\\""; break;
        case '\\': result += "\\\\"; break;
        case '\b': result += "\\b"; break;
        case '\f': result += "\\f"; break;
        case '\n': result += "\\n"; break;
        case '\r': result += "\\r"; break;
        case '\t': result += "\\t"; break;
        default:
            if (static_cast<unsigned char>(character) < 0x20)
            {
                static const char hex[] = "0123456789abcdef";
                const unsigned char value = static_cast<unsigned char>(character);
                result += "\\u00";
                result.push_back(hex[value >> 4]);
                result.push_back(hex[value & 0x0f]);
            }
            else
                result.push_back(character);
            break;
        }
    }
    result.push_back('"');
    return result;
}

class JsonObject
{
public:
    void add_string(StringView name, StringView value)
    {
        key(name);
        text += json_escape(value);
    }

    void add_uint(StringView name, uint64_t value)
    {
        key(name);
        text += std::to_string(value);
    }

    void add_optional_uint(StringView name, const Optional<uint64_t>& value)
    {
        if (value)
            add_uint(name, *value);
        else
            add_null(name);
    }

    void add_int(StringView name, int64_t value)
    {
        key(name);
        text += std::to_string(value);
    }

    void add_bool(StringView name, bool value)
    {
        key(name);
        text += value ? "true" : "false";
    }

    void add_double(StringView name, double value)
    {
        key(name);
        if (!std::isfinite(value))
        {
            text += "null";
            return;
        }
        std::ostringstream stream;
        stream << std::setprecision(10) << value;
        text += stream.str();
    }

    void add_optional_double(StringView name, const Optional<double>& value)
    {
        if (value)
            add_double(name, *value);
        else
            add_null(name);
    }

    void add_null(StringView name)
    {
        key(name);
        text += "null";
    }

    void add_raw(StringView name, StringView value)
    {
        key(name);
        append_string_view(text, value);
    }

    NCNN_MOE_NODISCARD std::string finish()
    {
        text.push_back('}');
        return std::move(text);
    }

private:
    void key(StringView name)
    {
        if (!first)
            text.push_back(',');
        first = false;
        text += json_escape(name);
        text.push_back(':');
    }

    std::string text = "{";
    bool first = true;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELS_JSON_H
