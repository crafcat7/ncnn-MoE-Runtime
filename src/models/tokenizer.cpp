#include "tokenizer.h"

#include "json.h"
#include "gguf.h"
#include "modeladapter.h"
#include "storage/mappedfile.h"
#include "unicodedata.h"

#include <algorithm>
#include <charconv>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ncnn {
namespace moe {

static uint32_t unicode_props(uint32_t cp) noexcept
{
    if (cp < 128)
        return unicode_ascii[cp];
    const auto found = std::lower_bound(std::begin(unicode_ranges), std::end(unicode_ranges), cp,
                                        [](const UnicodeRange& range, uint32_t value) { return range.end < value; });
    return found == std::end(unicode_ranges) ? 0 : found->properties;
}

static uint32_t read_utf8(std::string_view text, size_t& offset)
{
    const uint8_t lead = static_cast<uint8_t>(text[offset++]);
    if (lead < 0x80)
        return lead;
    const size_t length = lead >= 0xc2 && lead <= 0xdf   ? 2
                          : lead >= 0xe0 && lead <= 0xef ? 3
                          : lead >= 0xf0 && lead <= 0xf4 ? 4
                                                         : 0;
    if (length == 0 || text.size() - offset < length - 1)
        throw std::invalid_argument("invalid UTF-8 text");
    uint32_t cp = lead & (0x7f >> length);
    for (size_t i = 1; i < length; ++i)
    {
        const uint8_t next = static_cast<uint8_t>(text[offset++]);
        if ((next & 0xc0) != 0x80)
            throw std::invalid_argument("invalid UTF-8 text");
        cp = (cp << 6) | (next & 0x3f);
    }
    if ((length == 3 && cp < 0x800) || (length == 4 && cp < 0x10000)
        || (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff)
        throw std::invalid_argument("invalid UTF-8 text");
    return cp;
}

static void append_utf8(uint32_t cp, std::string& text)
{
    if (cp < 0x80)
        text.push_back(static_cast<char>(cp));
    else if (cp < 0x800)
    {
        text.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        text.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
    else if (cp < 0x10000)
    {
        text.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        text.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
    else
    {
        text.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        text.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

static bool decode_base64(std::string_view input, std::string& output)
{
    output.clear();
    if (input.size() % 4 != 0)
        return false;
    auto digit_value = [](unsigned char ch) -> int32_t {
        if (ch >= 'A' && ch <= 'Z')
            return ch - 'A';
        if (ch >= 'a' && ch <= 'z')
            return ch - 'a' + 26;
        if (ch >= '0' && ch <= '9')
            return ch - '0' + 52;
        if (ch == '+')
            return 62;
        if (ch == '/')
            return 63;
        return -1;
    };
    output.reserve((input.size() / 4) * 3);
    for (size_t offset = 0; offset < input.size(); offset += 4)
    {
        const unsigned char c0 = static_cast<unsigned char>(input[offset]);
        const unsigned char c1 = static_cast<unsigned char>(input[offset + 1]);
        const unsigned char c2 = static_cast<unsigned char>(input[offset + 2]);
        const unsigned char c3 = static_cast<unsigned char>(input[offset + 3]);
        const int32_t v0 = digit_value(c0);
        const int32_t v1 = digit_value(c1);
        if (v0 < 0 || v1 < 0)
            return false;
        if (c2 == '=')
        {
            if (c3 != '=' || offset + 4 != input.size())
                return false;
            output.push_back(static_cast<char>((v0 << 2) | (v1 >> 4)));
            break;
        }
        const int32_t v2 = digit_value(c2);
        if (v2 < 0)
            return false;
        if (c3 == '=')
        {
            if (offset + 4 != input.size())
                return false;
            const uint32_t word = (static_cast<uint32_t>(v0) << 18) | (static_cast<uint32_t>(v1) << 12)
                                  | (static_cast<uint32_t>(v2) << 6);
            output.push_back(static_cast<char>((word >> 16) & 0xff));
            output.push_back(static_cast<char>((word >> 8) & 0xff));
            break;
        }
        const int32_t v3 = digit_value(c3);
        if (v3 < 0)
            return false;
        const uint32_t word = (static_cast<uint32_t>(v0) << 18) | (static_cast<uint32_t>(v1) << 12)
                              | (static_cast<uint32_t>(v2) << 6) | static_cast<uint32_t>(v3);
        output.push_back(static_cast<char>((word >> 16) & 0xff));
        output.push_back(static_cast<char>((word >> 8) & 0xff));
        output.push_back(static_cast<char>(word & 0xff));
    }
    return true;
}

// Advances position past one JSON string, object, array or scalar token and
// returns its raw slice. Container nesting is tracked iteratively so large
// tokenizer metadata cannot overflow the stack.
static bool take_value(std::string_view text, size_t& position, std::string_view& value)
{
    position = skip_space(text, position);
    if (position >= text.size())
        return false;
    const size_t begin = position;
    if (text[position] == '"')
    {
        if (!parse_json_string(text, position, nullptr))
            return false;
    }
    else if (text[position] == '{' || text[position] == '[')
    {
        std::vector<char> delimiters{text[position++]};
        while (position < text.size() && !delimiters.empty())
        {
            if (text[position] == '"')
            {
                if (!parse_json_string(text, position, nullptr))
                    return false;
                continue;
            }
            const char current = text[position++];
            if (current == '{' || current == '[')
                delimiters.push_back(current);
            else if (current == '}' || current == ']')
            {
                if ((current == '}' && delimiters.back() != '{') || (current == ']' && delimiters.back() != '['))
                    return false;
                delimiters.pop_back();
            }
        }
        if (!delimiters.empty())
            return false;
    }
    else
    {
        while (position < text.size() && text[position] != ',' && text[position] != '}'
               && text[position] != ']' && !is_space(text[position]))
            ++position;
        if (begin == position)
            return false;
    }
    value = text.substr(begin, position - begin);
    return true;
}

static bool is_qwen4_visible_special(std::string_view token) noexcept
{
    return token == "<think>" || token == "</think>" || token == "<tool_call>" || token == "</tool_call>";
}

static bool is_qwen4_media_special(std::string_view token) noexcept
{
    return token == "<|vision_start|>" || token == "<|vision_end|>" || token == "<|vision_pad|>"
           || token == "<|image_pad|>" || token == "<|video_pad|>" || token == "<|audio_start|>"
           || token == "<|audio_end|>" || token == "<|audio_pad|>";
}

static void unicode_decompose(uint32_t cp, std::vector<uint32_t>& output)
{
    if (cp < unicode_decompositions[0].codepoint)
    {
        output.push_back(cp);
        return;
    }
    if (cp >= 0xac00 && cp < 0xac00 + 11172)
    {
        const uint32_t syllable = cp - 0xac00;
        output.push_back(0x1100 + syllable / 588);
        output.push_back(0x1161 + (syllable % 588) / 28);
        if (syllable % 28 != 0)
            output.push_back(0x11a7 + syllable % 28);
        return;
    }
    const auto found = std::lower_bound(std::begin(unicode_decompositions), std::end(unicode_decompositions), cp,
                                        [](const UnicodeDecomposition& item, uint32_t value) { return item.codepoint < value; });
    if (found == std::end(unicode_decompositions) || found->codepoint != cp)
        output.push_back(cp);
    else
    {
        unicode_decompose(found->first, output);
        if (found->second != 0)
            unicode_decompose(found->second, output);
    }
}

static uint32_t unicode_compose(uint32_t left, uint32_t right) noexcept
{
    // Unicode 9 canonical composition pairs start at U+0300 on the right.
    if (right < 0x300)
        return 0;
    if (left >= 0x1100 && left < 0x1100 + 19 && right >= 0x1161 && right < 0x1161 + 21)
        return 0xac00 + ((left - 0x1100) * 21 + right - 0x1161) * 28;
    if (left >= 0xac00 && left < 0xac00 + 11172 && (left - 0xac00) % 28 == 0
        && right > 0x11a7 && right < 0x11a7 + 28)
        return left + right - 0x11a7;
    const uint64_t pair = (static_cast<uint64_t>(left) << 21) | right;
    const auto found = std::lower_bound(std::begin(unicode_compositions), std::end(unicode_compositions), pair,
                                        [](const UnicodeComposition& item, uint64_t value) { return item.pair < value; });
    return found == std::end(unicode_compositions) || found->pair != pair ? 0 : found->codepoint;
}

static void normalize_nfc(std::vector<uint32_t>& points, std::vector<uint32_t>& buffer)
{
    buffer.clear();
    for (const uint32_t cp : points)
        unicode_decompose(cp, buffer);
    size_t begin = 0;
    for (size_t end = 0; end <= buffer.size(); ++end)
    {
        if (end != buffer.size() && ((unicode_props(buffer[end]) >> 16) & 255) != 0)
            continue;
        auto less = [](uint32_t left, uint32_t right) { return ((unicode_props(left) >> 16) & 255) < ((unicode_props(right) >> 16) & 255); };
        if (!std::is_sorted(buffer.begin() + begin, buffer.begin() + end, less))
        {
            if (end - begin <= 32)
            {
                for (size_t i = begin + 1; i < end; ++i)
                    for (size_t j = i; j > begin && less(buffer[j], buffer[j - 1]); --j)
                        std::swap(buffer[j], buffer[j - 1]);
            }
            else
                std::stable_sort(buffer.begin() + begin, buffer.begin() + end, less);
        }
        begin = end + 1;
    }
    points.clear();
    size_t starter = std::numeric_limits<size_t>::max();
    uint32_t previous_ccc = 0;
    for (const uint32_t cp : buffer)
    {
        const uint32_t ccc = (unicode_props(cp) >> 16) & 255;
        const uint32_t composed = starter < points.size() && (previous_ccc == 0 || previous_ccc < ccc)
                                      ? unicode_compose(points[starter], cp)
                                      : 0;
        if (composed != 0)
            points[starter] = composed;
        else
        {
            if (ccc == 0)
                starter = points.size();
            points.push_back(cp);
            previous_ccc = ccc;
        }
    }
}

// Mix both token IDs before using them as an unordered_map key. The default
// integer hash leaves low bits unchanged, which clusters packed IDs when the
// implementation uses power-of-two bucket counts.
static uint64_t merge_key(uint32_t left, uint32_t right) noexcept
{
    uint64_t key = (static_cast<uint64_t>(left) << 32) | right;
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
}

static const char qwen3_template[] = R"QWEN3({%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\n\n' }}
    {%- endif %}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.content is string %}
        {%- set content = message.content %}
    {%- else %}
        {%- set content = '' %}
    {%- endif %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- if loop.index0 > ns.last_query_index %}
            {%- if loop.last or (not loop.last and reasoning_content) %}
                {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
            {%- else %}
                {{- '<|im_start|>' + message.role + '\n' + content }}
            {%- endif %}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>\n{"name": "' }}
                {{- tool_call.name }}
                {{- '", "arguments": ' }}
                {%- if tool_call.arguments is string %}
                    {{- tool_call.arguments }}
                {%- else %}
                    {{- tool_call.arguments | tojson }}
                {%- endif %}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %})QWEN3";

static bool qwen3_chat(std::string_view chat, bool& plain)
{
    if (chat == std::string_view(qwen3_template, sizeof(qwen3_template) - 1))
    {
        plain = false;
        return true;
    }
    if (chat.find("thinking") == std::string_view::npos
        && chat.find("reasoning_content") == std::string_view::npos)
    {
        plain = true;
        return true;
    }
    return false;
}

static const char qwen36_template[] = R"QWEN({%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain images.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif 'video' in item or item.type == 'video' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain videos.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n' }}
    {{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {%- if content %}
            {{- '\n\n' + content }}
        {%- endif %}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {{- '<|im_start|>system\n' + content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content, false)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if ns.multi_step_tool %}
    {{- raise_exception('No user query found in messages.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = render_content(message.content, true)|trim %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if (preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index) %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- else %}
                        {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                {%- endif %}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\n' }}
                        {%- set args_value = args_value | string if args_value is string else args_value | tojson | safe %}
                        {{- args_value }}
                        {{- '\n</parameter>\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %})QWEN";

static const char qwen36_generation_template[] = R"QWEN36GEN({%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain images.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif 'video' in item or item.type == 'video' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain videos.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n' }}
    {{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {%- if content %}
            {{- '\n\n' + content }}
        {%- endif %}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {{- '<|im_start|>system\n' + content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content, false)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if ns.multi_step_tool %}
    {{- raise_exception('No user query found in messages.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = render_content(message.content, true)|trim %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {{- '<|im_start|>' + message.role + '\n' }}
        {%- generation %}
        {%- if (preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index) %}
            {{- '<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- else %}
                        {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                {%- endif %}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\n' }}
                        {%- set args_value = args_value | string if args_value is string else args_value | tojson | safe %}
                        {{- args_value }}
                        {{- '\n</parameter>\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>' }}
        {%- endgeneration %}
        {{- '\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %})QWEN36GEN";

static const char qwen38_template[] = R"QWEN38({%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain images.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif 'video' in item or item.type == 'video' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain videos.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- set reasoning_instructions = '' %}
{%- if enable_thinking is undefined or enable_thinking is true %}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}
    {%- endif %}
    {%- if resolved_reasoning_effort == 'xhigh' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' %}
    {%- elif resolved_reasoning_effort == 'low' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' %}
    {%- endif %}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n' }}
    {%- if reasoning_instructions %}
        {{- reasoning_instructions + '\n\n' }}
    {%- endif %}
    {{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {%- if content %}
            {{- '\n\n' + content }}
        {%- endif %}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, false, true)|trim %}
        {%- if content %}
            {{- '<|im_start|>system\n' + (reasoning_instructions + '\n\n' if reasoning_instructions else '')  + content + '<|im_end|>\n' }}
        {%- elif reasoning_instructions %}
            {{- '<|im_start|>system\n' + reasoning_instructions + '<|im_end|>\n' }}
        {%- endif %}
    {%- elif reasoning_instructions %}
        {{- '<|im_start|>system\n' + reasoning_instructions + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content, false)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if ns.multi_step_tool %}
    {{- raise_exception('No user query found in messages.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = render_content(message.content, true)|trim %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- else %}
                        {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                {%- endif %}
                {%- if tool_call.arguments is defined and tool_call.arguments != '' %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\n' }}
                        {%- set args_value = args_value | string if args_value is string else args_value | tojson | safe %}
                        {{- args_value }}
                        {{- '\n</parameter>\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %})QWEN38";

// Pinned Unsloth revision: merge leading system/developer messages.
static const char qwen38_unsloth_template[] = R"QWEN38U({%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain images.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif 'video' in item or item.type == 'video' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain videos.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- set sysns = namespace(count=0, text='') %}
{%- for message in messages %}
    {%- if sysns.count == loop.index0 and (message.role == 'system' or message.role == 'developer') %}
        {%- set sys_content = render_content(message.content, false, true)|trim %}
        {%- if sys_content %}
            {%- set sysns.text = sysns.text + ('\n' if sysns.text else '') + sys_content %}
        {%- endif %}
        {%- set sysns.count = sysns.count + 1 %}
    {%- endif %}
{%- endfor %}
{%- set num_sys = sysns.count %}
{%- set merged_system = sysns.text %}
{%- set reasoning_instructions = '' %}
{%- if enable_thinking is undefined or enable_thinking is true %}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
    {%- if resolved_reasoning_effort == 'high' %}
        {%- set resolved_reasoning_effort = 'xhigh' %}
    {%- endif %}
    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}
    {%- endif %}
    {%- if resolved_reasoning_effort == 'xhigh' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' %}
    {%- elif resolved_reasoning_effort == 'low' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' %}
    {%- endif %}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n' }}
    {%- if reasoning_instructions %}
        {{- reasoning_instructions + '\n\n' }}
    {%- endif %}
    {{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
    {%- if merged_system %}
        {{- '\n\n' + merged_system }}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if merged_system %}
        {{- '<|im_start|>system\n' + (reasoning_instructions + '\n\n' if reasoning_instructions else '')  + merged_system + '<|im_end|>\n' }}
    {%- elif reasoning_instructions %}
        {{- '<|im_start|>system\n' + reasoning_instructions + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content, false)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if loop.index0 >= num_sys %}
    {%- set content = render_content(message.content, true)|trim %}
    {%- if message.role == "system" or message.role == "developer" %}
        {{- raise_exception('System message must be at the beginning.') }}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if tool_call.name is not defined or tool_call.name is none %}
                    {{- raise_exception('Tool call is missing a function name.') }}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- else %}
                        {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                {%- endif %}
                {%- if tool_call.arguments is mapping %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\n' }}
                        {%- set args_value = args_value | string if args_value is string else args_value | tojson | safe %}
                        {{- args_value }}
                        {{- '\n</parameter>\n' }}
                    {%- endfor %}
                {%- elif tool_call.arguments is string %}
                    {%- if tool_call.arguments|trim %}
                        {{- raise_exception('Tool call arguments for function "' + (tool_call.name | string) + '" were passed as a JSON string. Parse them into an object before calling apply_chat_template.') }}
                    {%- endif %}
                {%- elif tool_call.arguments is defined and tool_call.arguments is not none %}
                    {{- raise_exception('Tool call arguments for function "' + (tool_call.name | string) + '" must be an object/mapping or a JSON string.') }}
                {%- endif %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}
{#- Unsloth fixes - developer role, merged system messages, tool calling #})QWEN38U";

// Qwen3.5 dense keeps the Qwen3.6 message framing but changes the thinking
// history rule, tool-argument serialization, and generation prompt. The native
// encoder supports only string messages, so identify this revision by its
// distinguishing fragments instead of embedding another template copy.
static bool is_qwen35_chat(std::string_view chat)
{
    return chat.find("(preserve_thinking is defined and preserve_thinking is true)") == std::string_view::npos
           && chat.find("loop.index0 > ns.last_query_index") != std::string_view::npos
           && chat.find("args_value | tojson | safe if args_value is mapping") != std::string_view::npos
           && chat.find("enable_thinking is defined and enable_thinking is true") != std::string_view::npos;
}

struct Tokenizer::EncodeScratch
{
    struct Choice
    {
        uint32_t rank;
        size_t position;
    };

    struct Node
    {
        int32_t id;
        size_t prev;
        size_t next;
        size_t start;
        size_t end;
    };

    std::vector<Node> nodes;
    std::vector<Choice> tree;
    std::string chunk;
    std::string piece;
    std::unordered_map<std::string, std::vector<int32_t>> cache;
    size_t cache_size = 0;
    std::vector<uint32_t> points;
    std::vector<uint32_t> decomp;
    std::vector<uint8_t> props;
    std::vector<size_t> offsets;
    std::vector<std::pair<size_t, size_t>> ranges;
    std::vector<std::pair<size_t, size_t>> split;
    std::string normalized;
};

Tokenizer::Tokenizer() = default;

Tokenizer::~Tokenizer() = default;

Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;

Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

bool Tokenizer::load(const std::string& model_directory, size_t vocabulary_size)
{
    Tokenizer loaded;
    try
    {
        const std::filesystem::path path(model_directory);
        bool ok = false;
        if (std::filesystem::is_regular_file(path))
            ok = loaded.load_gguf_impl(model_directory, vocabulary_size);
        else if (std::filesystem::is_regular_file(path / "tokenizer.json"))
            ok = loaded.load_impl(model_directory, model_directory, vocabulary_size);
        else if (std::filesystem::is_regular_file(path / "tiktoken.model")
                 && std::filesystem::is_regular_file(path / "tokenizer_config.json"))
            ok = loaded.load_qwen4(model_directory, vocabulary_size);
        else if (std::filesystem::is_regular_file(path / "tokenizer-compat" / "tokenizer.json"))
            ok = loaded.load_impl(model_directory, (path / "tokenizer-compat").string(), vocabulary_size);
        if (!ok)
            return false;
    }
    catch (...)
    {
        return false;
    }
    *this = std::move(loaded);
    return true;
}

bool Tokenizer::load_gguf_impl(const std::string& model_path, size_t vocabulary_size)
{
    auto opened = GgufArchive::open(model_path);
    if (!opened)
        return false;
    const GgufArchive& archive = opened.value();
    const auto string_value = [&](const char* key) -> const std::string* {
        const auto* item = archive.find_metadata(key);
        return item ? item->string() : nullptr;
    };
    const auto array_value = [&](const char* key) -> const GgufMetadataValue::Array* {
        const auto* item = archive.find_metadata(key);
        return item ? item->array() : nullptr;
    };
    const auto integer_value = [&](const char* key) -> std::optional<uint64_t> {
        const auto* item = archive.find_metadata(key);
        return item ? item->unsigned_integer() : std::nullopt;
    };
    const auto optional_id = [&](const char* key, uint64_t expected) {
        return !archive.find_metadata(key) || integer_value(key) == expected;
    };
    const auto* architecture = string_value("general.architecture");
    const auto* model = string_value("tokenizer.ggml.model");
    const auto* pre = string_value("tokenizer.ggml.pre");
    const auto* tokens = array_value("tokenizer.ggml.tokens");
    const auto* types = array_value("tokenizer.ggml.token_type");
    const auto* merge_list = array_value("tokenizer.ggml.merges");
    if (!architecture || !model || *model != "gpt2" || !pre || !tokens || !types
        || types->size() != tokens->size() || !merge_list || merge_list->empty())
        return false;

    Family new_family = Family::None;
    bool new_merge_leading_system_messages = false;
    bool new_plain_chat = false;
    size_t base_vocabulary = 0;
    size_t total_vocabulary = 0;
    if (*architecture == "deepseek4" && *pre == "joyai-llm")
    {
        new_family = Family::DeepSeekV4;
        base_vocabulary = 128000;
        total_vocabulary = 129280;
        if (integer_value("tokenizer.ggml.bos_token_id") != 0
            || integer_value("tokenizer.ggml.eos_token_id") != 1)
            return false;
    }
    else if (*architecture == "gpt-oss" && *pre == "gpt-4o")
    {
        new_family = Family::GptOss;
        base_vocabulary = 199998;
        total_vocabulary = 201088;
        if (integer_value("tokenizer.ggml.bos_token_id") != 199998
            || integer_value("tokenizer.ggml.eos_token_id") != 200002
            || (!optional_id("tokenizer.ggml.padding_token_id", 199999)
                && !optional_id("tokenizer.ggml.padding_token_id", 200017)))
            return false;
    }
    else if ((*architecture == "qwen35" || *architecture == "qwen35moe"
              || *architecture == "qwen4exp" || *architecture == "qwen4moe")
             && *pre == "qwen35")
    {
        base_vocabulary = 248044;
        total_vocabulary = 248320;
        if (integer_value("tokenizer.ggml.eos_token_id") != 248046
            || !optional_id("tokenizer.ggml.bos_token_id", 248044)
            || !optional_id("tokenizer.ggml.padding_token_id", 248044))
            return false;
        const auto* chat = string_value("tokenizer.chat_template");
        if (!chat)
            return false;
        if (*architecture == "qwen4moe"
            && chat->find("Reasoning effort is set to ") != std::string::npos
            && chat->find("<|im_start|>assistant\\n<think>") != std::string::npos)
            new_family = Family::Qwen4;
        else if (*chat == std::string_view(qwen38_template, sizeof(qwen38_template) - 1))
            new_family = Family::Qwen38;
        else if (*chat == std::string_view(qwen38_unsloth_template, sizeof(qwen38_unsloth_template) - 1))
        {
            new_family = Family::Qwen38;
            new_merge_leading_system_messages = true;
        }
        else if (*architecture != "qwen4exp" && *architecture != "qwen4moe")
        {
            if (*chat == std::string_view(qwen36_template, sizeof(qwen36_template) - 1)
                || (*architecture == "qwen35" && is_qwen35_chat(*chat)))
                new_family = Family::Qwen36;
        }
        // Architecture and the BPE profile do not identify a chat revision.
        // Accept only templates whose string-message behavior is implemented.
        if (new_family == Family::None)
            return false;
    }
    else if (*architecture == "qwen3" && *pre == "qwen2")
    {
        new_family = Family::Qwen3;
        total_vocabulary = tokens->size();
        base_vocabulary = total_vocabulary;
        for (uint32_t id = 0; id < tokens->size(); ++id)
        {
            const auto type = (*types)[id].integer();
            if (!type)
                return false;
            if (*type != 1)
            {
                base_vocabulary = id;
                break;
            }
        }
        if (base_vocabulary == total_vocabulary || base_vocabulary < 2
            || integer_value("tokenizer.ggml.eos_token_id") != base_vocabulary + 2
            || integer_value("tokenizer.ggml.padding_token_id") != base_vocabulary
            || !optional_id("tokenizer.ggml.bos_token_id", base_vocabulary))
            return false;
        const auto* chat = string_value("tokenizer.chat_template");
        if (!chat || !qwen3_chat(*chat, new_plain_chat))
            return false;
    }
    else
        return false;
    if (tokens->size() != total_vocabulary || (vocabulary_size != 0 && vocabulary_size != total_vocabulary))
        return false;
    for (const char* key : {"tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token", "tokenizer.ggml.add_space_prefix"})
    {
        const auto* item = archive.find_metadata(key);
        if (item && item->boolean() != std::optional<bool>(false))
            return false;
    }
    const bool qwen = new_family == Family::Qwen36 || new_family == Family::Qwen38 || new_family == Family::Qwen4;
    const bool qwen3 = new_family == Family::Qwen3;
    const bool gpt = new_family == Family::GptOss;
    const bool deepseek = new_family == Family::DeepSeekV4;
    static const std::array<std::string_view, 21> gpt_tokens = {
        "<|startoftext|>", "<|endoftext|>", "<|reserved_200000|>", "<|reserved_200001|>", "<|return|>",
        "<|constrain|>", "<|reserved_200004|>", "<|channel|>", "<|start|>", "<|end|>", "<|message|>",
        "<|reserved_200009|>", "<|reserved_200010|>", "<|reserved_200011|>", "<|call|>",
        "<|reserved_200013|>", "<|reserved_200014|>", "<|reserved_200015|>", "<|reserved_200016|>",
        "<|reserved_200017|>", "<|endofprompt|>"};
    static const std::array<std::string_view, 33> qwen_tokens = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
        "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>",
        "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>",
        "</tool_response>", "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>",
        "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"};
    if (gpt || qwen || qwen3)
    {
        const std::span<const std::string_view> expected = gpt ? std::span<const std::string_view>(gpt_tokens)
                                                               : std::span<const std::string_view>(qwen_tokens);
        const size_t expected_count = qwen3 ? 26 : expected.size();
        for (size_t i = 0; i < expected_count; ++i)
        {
            const auto* token = (*tokens)[base_vocabulary + i].string();
            if (!token || (*token != expected[i] && !(gpt && i == 20 && *token == "<|reserved_200018|>")))
                return false;
        }
    }
    else
    {
        static const std::array<std::pair<uint32_t, std::string_view>, 10> required = {{{0, "<｜begin▁of▁sentence｜>"}, {1, "<｜end▁of▁sentence｜>"}, {2, "<｜▁pad▁｜>"}, {128803, "<｜User｜>"}, {128804, "<｜Assistant｜>"}, {128821, "<think>"}, {128822, "</think>"}, {128825, "｜DSML｜"}, {128828, "<｜latest_reminder｜>"}, {129279, "<｜image｜>"}}};
        for (const auto& item : required)
        {
            const auto* token = (*tokens)[item.first].string();
            if (!token || *token != item.second)
                return false;
        }
    }

    constexpr size_t max_bytes = 64 * 1024 * 1024;
    std::array<int16_t, 512> byte_for_symbol;
    byte_for_symbol.fill(-1);
    std::array<uint32_t, 256> symbol_for_byte{};
    uint32_t next_symbol = 256;
    for (uint32_t byte = 0; byte < 256; ++byte)
    {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172)
                             || (byte >= 174 && byte <= 255);
        const uint32_t symbol = visible ? byte : next_symbol++;
        symbol_for_byte[byte] = symbol;
        byte_for_symbol[symbol] = static_cast<int16_t>(byte);
    }
    index.resize(total_vocabulary);
    std::unordered_map<std::string, uint32_t> vocab;
    vocab.reserve(total_vocabulary);
    added_token_trie.emplace_back();
    const auto add_token = [&](uint32_t id, std::string_view token) {
        uint32_t node = 0;
        for (const unsigned char byte : token)
        {
            const auto& edges = added_token_trie[node].edges;
            const auto edge = std::lower_bound(edges.begin(), edges.end(), byte,
                                               [](const auto& item, uint8_t value) { return item.first < value; });
            if (edge == edges.end() || edge->first != byte)
            {
                const uint32_t child = static_cast<uint32_t>(added_token_trie.size());
                added_token_trie.emplace_back();
                auto& parent = added_token_trie[node].edges;
                const auto at = std::lower_bound(parent.begin(), parent.end(), byte,
                                                 [](const auto& item, uint8_t value) { return item.first < value; });
                parent.insert(at, {byte, child});
                node = child;
            }
            else
                node = edge->second;
        }
        added_token_trie[node].token_id = id;
        added_token_trie[node].terminal = true;
    };
    const auto store = [&](uint32_t id, std::string_view token, bool added, bool special) {
        Entry& entry = index[id];
        entry.offset = static_cast<uint32_t>(bytes.size());
        for (size_t offset = 0; offset < token.size();)
        {
            if (bytes.size() >= max_bytes)
                return false;
            if (added)
                bytes.push_back(static_cast<uint8_t>(token[offset++]));
            else
            {
                const uint32_t cp = read_utf8(token, offset);
                if (cp >= byte_for_symbol.size() || byte_for_symbol[cp] < 0)
                    return false;
                bytes.push_back(static_cast<uint8_t>(byte_for_symbol[cp]));
            }
        }
        entry.length = static_cast<uint32_t>(bytes.size() - entry.offset);
        entry.flags = static_cast<uint8_t>(Present | (special ? Special : 0));
        return true;
    };
    for (uint32_t id = 0; id < tokens->size(); ++id)
    {
        const auto* token = (*tokens)[id].string();
        const auto type = (*types)[id].integer();
        const bool added = (deepseek && id < 3) || id >= base_vocabulary;
        const size_t added_count = qwen3  ? 26
                                   : gpt  ? gpt_tokens.size()
                                   : qwen ? qwen_tokens.size()
                                          : total_vocabulary - base_vocabulary;
        const bool unused = !deepseek && id >= base_vocabulary + added_count;
        if (!token || token->empty() || !type || !vocab.emplace(*token, id).second)
            return false;
        if (unused)
        {
            // Standard GGUF exporters pad the logits vocabulary with UNUSED
            // pieces. GPT-OSS replaces these with Harmony reserved spellings.
            if (*type != 5 && !(gpt && (*type == 3 || *type == 4) && *token == "<|reserved_" + std::to_string(id) + "|>"))
                return false;
            continue;
        }
        if (added ? *type != 3 && *type != 4 : *type != 1)
            return false;
        // GGUF exporters may promote user-defined <|fim_*|> pieces to CONTROL.
        // The supported Qwen profile still exposes them, as its HF tokenizer does.
        const size_t relative = added && id >= base_vocabulary ? id - base_vocabulary : 0;
        const bool special = new_family == Family::Qwen4 ? added
                             : qwen || qwen3             ? added && (relative < 14 || relative >= 26)
                             : gpt                       ? added
                                                         : id < 3 || *type == 3;
        if (!store(id, *token, added, special))
            return false;
        if (new_family == Family::Qwen4 && is_qwen4_visible_special(*token))
            index[id].flags |= Visible;
        if (added && !(gpt && id == 200018))
            add_token(id, *token);
        else if ((gpt || new_family == Family::Qwen4) && !added)
        {
            const Entry& entry = index[id];
            if (!raw_piece_ids.emplace(std::string(reinterpret_cast<const char*>(bytes.data() + entry.offset), entry.length), id).second)
                return false;
        }
    }
    for (uint32_t byte = 0; byte < 256; ++byte)
    {
        std::string symbol;
        append_utf8(symbol_for_byte[byte], symbol);
        const auto found = vocab.find(symbol);
        if (found == vocab.end() || found->second >= base_vocabulary || (deepseek && found->second < 3))
            return false;
        byte_ids[byte] = static_cast<int32_t>(found->second);
    }
    merges.reserve(merge_list->size());
    for (size_t rank = 0; rank < merge_list->size(); ++rank)
    {
        const auto* text = (*merge_list)[rank].string();
        if (!text || rank >= std::numeric_limits<uint32_t>::max())
            return false;
        const size_t separator = text->find(' ');
        if (separator == std::string::npos || separator == 0 || separator + 1 == text->size())
            return false;
        const auto left = vocab.find(text->substr(0, separator));
        const auto right = vocab.find(text->substr(separator + 1));
        const auto merged = vocab.find(text->substr(0, separator) + text->substr(separator + 1));
        if (left == vocab.end() || right == vocab.end() || merged == vocab.end()
            || left->second >= base_vocabulary || right->second >= base_vocabulary || merged->second >= base_vocabulary
            || (deepseek && (left->second < 3 || right->second < 3 || merged->second < 3))
            || !merges.emplace(merge_key(left->second, right->second), Merge{static_cast<uint32_t>(rank), merged->second}).second)
            return false;
    }
    if (gpt)
    {
        // Match Harmony's reserved overlay, including one non-logits sentinel.
        index.resize(total_vocabulary + 1);
        for (uint32_t id = 200018; id <= total_vocabulary; ++id)
        {
            const std::string token = "<|reserved_" + std::to_string(id) + "|>";
            if (!store(id, token, true, true))
                return false;
            add_token(id, token);
        }
        stops = {200002, 200012};
    }
    else if (qwen3)
        stops = {static_cast<int32_t>(base_vocabulary + 2), static_cast<int32_t>(base_vocabulary)};
    else
        stops = qwen ? std::vector<int32_t>{248046, 248044} : std::vector<int32_t>{1};
    family = new_family;
    ignore_merges = gpt || new_family == Family::Qwen4;
    tiktoken_bpe = false;
    vision_prefix.clear();
    vision_suffix.clear();
    vision_start_id = 0;
    vision_count = 0;
    merge_leading_system_messages = new_merge_leading_system_messages;
    plain = new_plain_chat;
    return true;
}

bool Tokenizer::load_impl(const std::string& model_directory, const std::string& asset_directory, size_t vocabulary_size)
{
    static const std::string qwen3_regex = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    static const std::string qwen_regex = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    static const std::string ling_regex = R"LING('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+)LING";
    static const std::string gpt_regex = R"GPT([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)GPT";
    static const std::string nemotronh_regex = R"NH([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)NH";
    static const std::array<std::string, 3> deepseek_regexes = {
        R"(\p{N}{1,3})",
        R"([一-龥぀-ゟ゠-ヿ]+)",
        [] {
            std::string value = R"DS([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)DS";
            for (size_t pos = 0; (pos = value.find("\\r", pos)) != std::string::npos;)
            {
                value.replace(pos, 2, "\r");
                ++pos;
            }
            for (size_t pos = 0; (pos = value.find("\\n", pos)) != std::string::npos;)
            {
                value.replace(pos, 2, "\n");
                ++pos;
            }
            return value;
        }()};
    static constexpr uint32_t max_id = 1000000;
    static constexpr size_t max_bytes = 64 * 1024 * 1024;

    auto tokenizer_path = std::filesystem::path(asset_directory) / "tokenizer.json";
    const uint64_t tokenizer_size = std::filesystem::file_size(tokenizer_path);
    auto mapping_result = MappedFileRange::open(tokenizer_path, 0, tokenizer_size);
    if (!mapping_result)
        return false;
    const std::shared_ptr<MappedFileRange> mapping = std::move(mapping_result).value();
    const std::string_view tokenizer(reinterpret_cast<const char*>(mapping->data()), mapping->size());

    const std::filesystem::path config_path = std::filesystem::path(asset_directory) / "tokenizer_config.json";
    std::ifstream config_input(config_path, std::ios::binary);
    if (!config_input)
        return false;
    const std::string config_text((std::istreambuf_iterator<char>(config_input)), std::istreambuf_iterator<char>());
    if (config_input.bad())
        return false;
    const std::string_view config(config_text);

    std::ifstream model_input(std::filesystem::path(model_directory) / "config.json", std::ios::binary);
    if (!model_input)
        return false;
    const std::string model_config((std::istreambuf_iterator<char>(model_input)), std::istreambuf_iterator<char>());
    if (model_input.bad())
        return false;
    const std::optional<std::string> model_type = json_string(model_config, "model_type");
    const std::optional<int64_t> manifest_vocab = json_integer(model_config, "vocab_size");
    if (model_type == std::optional<std::string>("phimoe"))
        return load_phi(tokenizer, config_text, model_config, vocabulary_size);
    if (model_type == std::optional<std::string>("gemma4")
        || model_type == std::optional<std::string>("gemma4_text"))
        return load_gemma4(tokenizer, config_text, model_config, vocabulary_size);
    Family new_family = Family::None;
    bool new_merge_leading_system_messages = false;
    size_t base_vocab_size = 0;
    size_t total_vocab_size = 0;
    bool has_nfc = false;
    std::vector<std::string> split_regexes;
    if (model_type == "gpt_oss")
    {
        new_family = Family::GptOss;
        base_vocab_size = 199998;
        total_vocab_size = 201088;
        split_regexes.push_back(gpt_regex);
    }
    else if (model_type == "deepseek_v4")
    {
        new_family = Family::DeepSeekV4;
        base_vocab_size = 128000;
        total_vocab_size = 129280;
        split_regexes.assign(deepseek_regexes.begin(), deepseek_regexes.end());
    }
    else if (model_type == "qwen3")
    {
        // Qwen3 checkpoints share the tokenizer layout but not a fixed
        // vocabulary; derive it from the package instead of a family constant.
        if (!manifest_vocab || *manifest_vocab <= 0 || *manifest_vocab > static_cast<int64_t>(max_id))
            return false;
        new_family = Family::Qwen3;
        total_vocab_size = static_cast<size_t>(*manifest_vocab);
        has_nfc = true;
        split_regexes.push_back(qwen3_regex);
    }
    else if (model_type == "qwen3_5_moe" || model_type == "qwen3_5")
    {
        new_family = Family::Qwen36;
        base_vocab_size = 248044;
        total_vocab_size = 248320;
        has_nfc = true;
        split_regexes.push_back(qwen_regex);
    }
    else if (model_type == "qwen4_exp")
    {
        new_family = Family::Qwen38;
        base_vocab_size = 248044;
        total_vocab_size = 248320;
        has_nfc = true;
        split_regexes.push_back(qwen_regex);
    }
    else if (model_type == "qwen4_moe")
    {
        new_family = Family::Qwen4;
        base_vocab_size = 248044;
        total_vocab_size = 248320;
        has_nfc = false;
        split_regexes.push_back(qwen_regex);
    }
    else if (model_type == "bailing_hybrid")
    {
        new_family = Family::Ling;
        base_vocab_size = 156891;
        total_vocab_size = 157184;
        has_nfc = true;
        split_regexes.push_back(ling_regex);
    }
    else if (model_type == "nemotron_h")
    {
        if (!manifest_vocab || *manifest_vocab <= 0 || *manifest_vocab > static_cast<int64_t>(max_id))
            return false;
        new_family = Family::NemotronH;
        total_vocab_size = static_cast<size_t>(*manifest_vocab);
        base_vocab_size = total_vocab_size;
        split_regexes.push_back(nemotronh_regex);
    }
    else
        return false;
    // Family predicates used by the profile checks below.
    const bool qwen36_family = new_family == Family::Qwen36 || new_family == Family::Qwen38;
    const bool qwen4_family = new_family == Family::Qwen4;
    const bool qwen3_family = new_family == Family::Qwen3;
    const bool gpt_oss_family = new_family == Family::GptOss;
    const bool deepseek_family = new_family == Family::DeepSeekV4;
    const bool ling_family = new_family == Family::Ling;
    const bool nemotron_family = new_family == Family::NemotronH;
    std::optional<std::string_view> text_config;
    if (qwen36_family || qwen4_family)
    {
        text_config = find_manifest_member(std::string_view(model_config), "text_config");
        const std::string expected_text_type = model_type == "qwen3_5"       ? "qwen3_5_text"
                                               : model_type == "qwen3_5_moe" ? "qwen3_5_moe_text"
                                               : qwen4_family                ? "qwen4_moe_text"
                                                                             : "qwen4_exp_text";
        if (!text_config || json_integer(*text_config, "vocab_size") != std::optional<int64_t>(248320) || json_string(*text_config, "model_type") != std::optional<std::string>(expected_text_type))
            return false;
    }
    else if (manifest_vocab != std::optional<int64_t>(static_cast<int64_t>(total_vocab_size)))
        return false;

    bool new_plain_chat = false;
    if (new_family == Family::Qwen3)
    {
        std::optional<std::string> chat_template = json_string(config, "chat_template");
        if (!chat_template)
        {
            std::ifstream template_input(std::filesystem::path(model_directory) / "chat_template.jinja", std::ios::binary);
            if (!template_input)
                return false;
            chat_template = std::string((std::istreambuf_iterator<char>(template_input)), std::istreambuf_iterator<char>());
            if (template_input.bad())
                return false;
        }
        if (!qwen3_chat(*chat_template, new_plain_chat))
            return false;
    }
    else if (qwen36_family || qwen4_family)
    {
        std::ifstream template_input(std::filesystem::path(asset_directory) / "chat_template.jinja", std::ios::binary);
        if (!template_input)
            return false;
        const std::string template_file((std::istreambuf_iterator<char>(template_input)), std::istreambuf_iterator<char>());
        if (template_input.bad())
            return false;
        const std::optional<std::string> config_template = json_string(config, "chat_template");
        if (qwen4_family)
        {
            const bool supported_qwen4 = template_file.find("Reasoning effort is set to ") != std::string::npos
                                         && template_file.find("<|im_start|>assistant\\n<think>") != std::string::npos;
            if (!supported_qwen4 || (config_template && *config_template != template_file))
                return false;
        }
        else
        {
            // Qwen3.8-27B retains the Qwen3.5 architecture and tokenizer assets,
            // but uses the Qwen3.8 chat template and its thinking-history defaults.
            new_merge_leading_system_messages = template_file == std::string_view(qwen38_unsloth_template, sizeof(qwen38_unsloth_template) - 1);
            const bool qwen38_chat = new_merge_leading_system_messages || template_file == std::string_view(qwen38_template, sizeof(qwen38_template) - 1);
            bool supported_template = qwen38_chat
                                      || (new_family == Family::Qwen36
                                          && (template_file == std::string_view(qwen36_template, sizeof(qwen36_template) - 1)
                                              || template_file == std::string_view(qwen36_generation_template, sizeof(qwen36_generation_template) - 1)
                                              || (model_type == "qwen3_5" && is_qwen35_chat(template_file))));
            // Recent transformers releases only keep the template in chat_template.jinja
            // and drop it from tokenizer_config.json, so an absent copy is expected.
            if (!supported_template || (config_template && *config_template != template_file))
                return false;
            if (qwen38_chat)
                new_family = Family::Qwen38;
        }
    }

    auto object_size = [&](std::string_view object, size_t& count) {
        count = 0;
        std::unordered_set<std::string> keys;
        size_t position = skip_space(object, 0);
        if (position >= object.size() || object[position++] != '{')
            return false;
        position = skip_space(object, position);
        if (position < object.size() && object[position] == '}')
            return skip_space(object, position + 1) == object.size();
        for (;;)
        {
            std::string key;
            if (!parse_json_string(object, position, &key) || !keys.emplace(std::move(key)).second)
                return false;
            position = skip_space(object, position);
            if (position >= object.size() || object[position++] != ':')
                return false;
            std::string_view value;
            if (!take_value(object, position, value))
                return false;
            ++count;
            position = skip_space(object, position);
            if (position >= object.size())
                return false;
            if (object[position] == '}')
                return skip_space(object, position + 1) == object.size();
            if (object[position++] != ',')
                return false;
            position = skip_space(object, position);
        }
    };
    auto member = [](std::string_view object, std::string_view key) {
        const std::optional<std::string_view> value = find_manifest_member(object, key);
        if (!value)
            throw std::runtime_error("missing tokenizer metadata member");
        return *value;
    };
    auto require_size = [&](std::string_view object, size_t expected) {
        size_t count = 0;
        if (!object_size(object, count) || count != expected)
            throw std::runtime_error("unsupported tokenizer metadata object");
    };
    auto is_byte_level = [&](std::string_view value, bool add_prefix_space, bool trim_offsets, bool use_regex) {
        size_t count = 0;
        return object_size(value, count) && count == 4 && json_string(value, "type") == std::optional<std::string>("ByteLevel") && json_boolean(value, "add_prefix_space") == std::optional<bool>(add_prefix_space) && json_boolean(value, "trim_offsets") == std::optional<bool>(trim_offsets) && json_boolean(value, "use_regex") == std::optional<bool>(use_regex);
    };

    require_size(tokenizer, 9);
    if (json_string(tokenizer, "version") != std::optional<std::string>("1.0") || member(tokenizer, "truncation") != "null" || member(tokenizer, "padding") != "null")
        return false;
    const std::string_view normalizer = member(tokenizer, "normalizer");
    if (has_nfc)
    {
        require_size(normalizer, 1);
        if (json_string(normalizer, "type") != std::optional<std::string>("NFC"))
            return false;
    }
    else if (gpt_oss_family || nemotron_family || qwen4_family)
    {
        if (normalizer != "null")
            return false;
    }
    else
    {
        require_size(normalizer, 2);
        if (json_string(normalizer, "type") != std::optional<std::string>("Sequence") || member(normalizer, "normalizers") != "[]")
            return false;
    }
    const std::string_view pre = member(tokenizer, "pre_tokenizer");
    require_size(pre, 2);
    if (json_string(pre, "type") != std::optional<std::string>("Sequence"))
        return false;
    const std::string_view pretokenizers = member(pre, "pretokenizers");
    std::vector<std::string_view> stages;
    size_t position = skip_space(pretokenizers, 0);
    if (position >= pretokenizers.size() || pretokenizers[position++] != '[')
        return false;
    for (;;)
    {
        position = skip_space(pretokenizers, position);
        if (position < pretokenizers.size() && pretokenizers[position] == ']')
        {
            ++position;
            if (skip_space(pretokenizers, position) != pretokenizers.size())
                return false;
            break;
        }
        std::string_view stage;
        if (!take_value(pretokenizers, position, stage))
            return false;
        stages.push_back(stage);
        position = skip_space(pretokenizers, position);
        if (position >= pretokenizers.size())
            return false;
        if (pretokenizers[position] == ']')
        {
            ++position;
            if (skip_space(pretokenizers, position) != pretokenizers.size())
                return false;
            break;
        }
        if (pretokenizers[position++] != ',')
            return false;
    }
    if (stages.size() != split_regexes.size() + 1)
        return false;
    for (size_t i = 0; i < split_regexes.size(); ++i)
    {
        require_size(stages[i], 4);
        const std::string_view pattern = member(stages[i], "pattern");
        require_size(pattern, 1);
        if (json_string(stages[i], "type") != std::optional<std::string>("Split") || json_string(stages[i], "behavior") != std::optional<std::string>("Isolated") || json_boolean(stages[i], "invert") != std::optional<bool>(false) || json_string(pattern, "Regex") != std::optional<std::string>(split_regexes[i]))
            return false;
    }
    const bool qwen_bytelevel = qwen3_family || qwen36_family || qwen4_family;
    const bool bytelevel_prefixed = !qwen_bytelevel || ling_family;
    if (!is_byte_level(stages.back(), false, bytelevel_prefixed, false)
        || !is_byte_level(member(tokenizer, "post_processor"), bytelevel_prefixed, false, bytelevel_prefixed)
        || !is_byte_level(member(tokenizer, "decoder"), bytelevel_prefixed, bytelevel_prefixed, bytelevel_prefixed))
        return false;

    if (qwen4_family)
    {
        const std::optional<std::string> tok_class = json_string(config, "tokenizer_class");
        if ((tok_class != std::optional<std::string>("Qwen2Tokenizer")
             && tok_class != std::optional<std::string>("Qwen4Tokenizer"))
            || json_string(config, "eos_token") != std::optional<std::string>("<|im_end|>")
            || json_string(config, "pad_token") != std::optional<std::string>("<|endoftext|>")
            || json_integer(config, "model_max_length") != std::optional<int64_t>(1048576))
            return false;
    }
    else if (qwen_bytelevel)
    {
        if (new_family != Family::Qwen3)
            require_size(config, 16);
        if (json_string(config, "tokenizer_class") != std::optional<std::string>("Qwen2Tokenizer") || json_boolean(config, "clean_up_tokenization_spaces") != std::optional<bool>(false) || json_boolean(config, "add_prefix_space") != std::optional<bool>(false) || json_boolean(config, "split_special_tokens") != std::optional<bool>(false) || json_boolean(config, "add_bos_token") != std::optional<bool>(false) || json_string(config, "errors") != std::optional<std::string>("replace") || member(config, "bos_token") != "null" || member(config, "unk_token") != "null" || json_string(config, "eos_token") != std::optional<std::string>("<|im_end|>") || json_string(config, "pad_token") != std::optional<std::string>("<|endoftext|>") || (new_family != Family::Qwen3 && json_integer(config, "model_max_length") != std::optional<int64_t>(262144)))
            return false;
        if (new_family != Family::Qwen3 && json_string(config, "pretokenize_regex") != std::optional<std::string>(qwen_regex))
            return false;
    }
    else if (new_family == Family::GptOss)
    {
        require_size(config, 9);
        if (json_string(config, "tokenizer_class") != std::optional<std::string>("PreTrainedTokenizerFast") || json_boolean(config, "clean_up_tokenization_spaces") != std::optional<bool>(false) || json_string(config, "bos_token") != std::optional<std::string>("<|startoftext|>") || json_string(config, "eos_token") != std::optional<std::string>("<|return|>") || json_string(config, "pad_token") != std::optional<std::string>("<|endoftext|>") || member(config, "extra_special_tokens") != "{}")
            return false;
    }
    else if (new_family == Family::Ling)
    {
        require_size(config, 14);
        if (json_string(config, "tokenizer_class") != std::optional<std::string>("PreTrainedTokenizerFast")
            || json_boolean(config, "clean_up_tokenization_spaces") != std::optional<bool>(false)
            || json_boolean(config, "add_bos_token") != std::optional<bool>(false)
            || json_boolean(config, "add_eos_token") != std::optional<bool>(false)
            || json_string(config, "bos_token") != std::optional<std::string>("<|startoftext|>")
            || json_string(config, "eos_token") != std::optional<std::string>("<|role_end|>")
            || json_string(config, "pad_token") != std::optional<std::string>("<|endoftext|>")
            || json_string(config, "cls_token") != std::optional<std::string>("[CLS]")
            || json_string(config, "gmask_token") != std::optional<std::string>("[gMASK]")
            || json_boolean(config, "trust_remote_code") != std::optional<bool>(true)
            || json_boolean(config, "fast_tokenizer") != std::optional<bool>(true)
            || member(config, "merges_file") != "null")
            return false;
    }
    else if (new_family == Family::NemotronH)
    {
        const std::optional<std::string> tok_class = json_string(config, "tokenizer_class");
        if ((tok_class != std::optional<std::string>("TokenizersBackend")
             && tok_class != std::optional<std::string>("PreTrainedTokenizerFast"))
            || json_boolean(config, "clean_up_tokenization_spaces") != std::optional<bool>(false)
            || json_boolean(config, "add_prefix_space") == std::optional<bool>(true)
            || json_string(config, "bos_token") != std::optional<std::string>("<s>")
            || json_string(config, "eos_token") != std::optional<std::string>("<|im_end|>"))
            return false;
    }
    else
    {
        const std::string_view bos = member(config, "bos_token");
        const std::string_view eos = member(config, "eos_token");
        const std::string_view pad = member(config, "pad_token");
        const auto valid_deepseek_token = [&](std::string_view item, std::string_view content) {
            size_t count = 0;
            return object_size(item, count) && count == 6
                   && json_string(item, "__type") == std::optional<std::string>("AddedToken")
                   && json_string(item, "content") == std::optional<std::string>(content)
                   && json_boolean(item, "lstrip") == std::optional<bool>(false)
                   && json_boolean(item, "normalized") == std::optional<bool>(true)
                   && json_boolean(item, "rstrip") == std::optional<bool>(false)
                   && json_boolean(item, "single_word") == std::optional<bool>(false);
        };
        require_size(config, 11);
        if (json_string(config, "tokenizer_class") != std::optional<std::string>("PreTrainedTokenizerFast") || json_boolean(config, "clean_up_tokenization_spaces") != std::optional<bool>(false) || json_boolean(config, "add_bos_token") != std::optional<bool>(false) || json_boolean(config, "add_eos_token") != std::optional<bool>(false) || json_boolean(config, "legacy") != std::optional<bool>(true) || json_integer(config, "model_max_length") != std::optional<int64_t>(1048576) || !valid_deepseek_token(bos, "<｜begin▁of▁sentence｜>") || !valid_deepseek_token(eos, "<｜end▁of▁sentence｜>") || !valid_deepseek_token(pad, "<｜end▁of▁sentence｜>") || member(config, "sp_model_kwargs") != "{}" || member(config, "unk_token") != "null")
            return false;
    }
    const std::array<std::string_view, 13> additional_special_tokens = {
        "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>"};
    const std::array<std::pair<std::string_view, std::string_view>, 7> extra_expected = {{{"audio_bos_token", "<|audio_start|>"}, {"audio_eos_token", "<|audio_end|>"}, {"audio_token", "<|audio_pad|>"}, {"image_token", "<|image_pad|>"}, {"video_token", "<|video_pad|>"}, {"vision_bos_token", "<|vision_start|>"}, {"vision_eos_token", "<|vision_end|>"}}};
    if (qwen_bytelevel)
    {
        const std::string_view extra_special_tokens = member(config, "additional_special_tokens");
        position = skip_space(extra_special_tokens, 0);
        if (position >= extra_special_tokens.size() || extra_special_tokens[position++] != '[')
            return false;
        for (const std::string_view expected : additional_special_tokens)
        {
            position = skip_space(extra_special_tokens, position);
            std::string value;
            if (!parse_json_string(extra_special_tokens, position, &value) || value != expected)
                return false;
            position = skip_space(extra_special_tokens, position);
            if (expected != additional_special_tokens.back())
            {
                if (position >= extra_special_tokens.size() || extra_special_tokens[position++] != ',')
                    return false;
            }
        }
        position = skip_space(extra_special_tokens, position);
        if (position >= extra_special_tokens.size() || extra_special_tokens[position++] != ']' || skip_space(extra_special_tokens, position) != extra_special_tokens.size())
            return false;
        if (new_family != Family::Qwen3)
        {
            const std::string_view extra_map = member(config, "extra_special_tokens");
            require_size(extra_map, 7);
            for (const auto& expected : extra_expected)
            {
                if (json_string(extra_map, expected.first) != std::optional<std::string>(expected.second))
                    return false;
            }
        }
    }

    const std::string_view model = member(tokenizer, "model");
    require_size(model, new_family == Family::DeepSeekV4 ? 9 : 10);
    const bool profile_ignore_merges = gpt_oss_family || nemotron_family || qwen4_family;
    const bool null_affixes = gpt_oss_family || deepseek_family || ling_family || nemotron_family;
    const bool bad_ignore_merges = new_family == Family::DeepSeekV4
                                       ? find_manifest_member(model, "ignore_merges").has_value()
                                       : json_boolean(model, "ignore_merges") != std::optional<bool>(profile_ignore_merges);
    if (json_string(model, "type") != std::optional<std::string>("BPE") || member(model, "dropout") != "null" || member(model, "unk_token") != "null" || (null_affixes ? member(model, "continuing_subword_prefix") != "null" || member(model, "end_of_word_suffix") != "null" : json_string(model, "continuing_subword_prefix") != std::optional<std::string>("") || json_string(model, "end_of_word_suffix") != std::optional<std::string>("")) || json_boolean(model, "fuse_unk") != std::optional<bool>(false) || json_boolean(model, "byte_fallback") != std::optional<bool>(false) || bad_ignore_merges)
        return false;
    const std::string_view vocab_json = member(model, "vocab");
    const std::string_view merges_json = member(model, "merges");

    std::array<int16_t, 512> byte_for_symbol;
    byte_for_symbol.fill(-1);
    std::array<uint32_t, 256> symbol_for_byte{};
    uint32_t next_symbol = 256;
    for (uint32_t byte = 0; byte < 256; ++byte)
    {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172)
                             || (byte >= 174 && byte <= 255);
        const uint32_t symbol = visible ? byte : next_symbol++;
        symbol_for_byte[byte] = symbol;
        byte_for_symbol[symbol] = static_cast<int16_t>(byte);
    }
    std::vector<Entry> new_index;
    std::vector<uint8_t> new_bytes;
    std::unordered_map<uint64_t, Merge> new_merges;
    std::unordered_map<std::string, uint32_t> new_raw_piece_ids;
    std::unordered_map<std::string, uint32_t> vocab;
    struct AddedToken
    {
        std::string content;
        uint32_t id;
    };
    std::vector<AddedToken> new_added_tokens;
    std::unordered_map<uint32_t, std::string> added_by_id;
    std::unordered_map<std::string, uint32_t> added_by_content;
    std::unordered_map<uint32_t, std::pair<bool, bool>> added_flags_by_id;
    auto store = [&](uint32_t id, std::string_view token, bool is_special, bool raw_utf8 = false) {
        if (id > max_id)
            throw std::runtime_error("token ID exceeds supported direct index");
        if (token.size() > max_bytes || new_bytes.size() > max_bytes - token.size())
            throw std::runtime_error("tokenizer byte blob exceeds supported size");
        size_t needed = static_cast<size_t>(id) + 1;
        if (needed > new_index.size())
            new_index.resize(needed);
        Entry& entry = new_index[id];
        const uint32_t start = static_cast<uint32_t>(new_bytes.size());
        if (raw_utf8)
        {
            for (const char byte : token)
                new_bytes.push_back(static_cast<uint8_t>(static_cast<unsigned char>(byte)));
        }
        else
        {
            size_t offset = 0;
            while (offset < token.size())
            {
                const size_t begin = offset;
                const uint8_t first = static_cast<uint8_t>(static_cast<unsigned char>(token[offset++]));
                uint32_t cp = 0;
                size_t length = 1;
                if (first <= 0x7f)
                    cp = first;
                else if (first >= 0xc2 && first <= 0xdf)
                {
                    cp = first & 0x1f;
                    length = 2;
                }
                else if (first >= 0xe0 && first <= 0xef)
                {
                    cp = first & 0x0f;
                    length = 3;
                }
                else if (first >= 0xf0 && first <= 0xf4)
                {
                    cp = first & 7;
                    length = 4;
                }
                else
                    throw std::runtime_error("invalid UTF-8 token piece");
                if (length > 1)
                {
                    if (token.size() - begin < length)
                        throw std::runtime_error("truncated UTF-8 token piece");
                    for (size_t i = 1; i < length; ++i)
                    {
                        const uint8_t next = static_cast<uint8_t>(static_cast<unsigned char>(token[begin + i]));
                        if ((next & 0xc0) != 0x80 || (i == 1 && ((first == 0xe0 && next < 0xa0) || (first == 0xed && next >= 0xa0) || (first == 0xf0 && next < 0x90) || (first == 0xf4 && next > 0x8f))))
                            throw std::runtime_error("invalid UTF-8 token piece");
                        cp = (cp << 6) | (next & 0x3f);
                    }
                    offset = begin + length;
                }
                if (cp < byte_for_symbol.size() && byte_for_symbol[cp] >= 0)
                    new_bytes.push_back(static_cast<uint8_t>(byte_for_symbol[cp]));
                else
                {
                    for (size_t i = begin; i < offset; ++i)
                        new_bytes.push_back(static_cast<uint8_t>(static_cast<unsigned char>(token[i])));
                }
            }
        }
        entry.offset = start;
        entry.length = static_cast<uint32_t>(new_bytes.size() - start);
        entry.flags = static_cast<uint8_t>(Present | (is_special ? Special : 0));
    };

    if (vocab_json.empty() || vocab_json.front() != '{')
        return false;
    vocab.reserve(total_vocab_size);
    std::vector<bool> base_ids(total_vocab_size, false);
    position = skip_space(vocab_json, 0);
    if (position >= vocab_json.size() || vocab_json[position++] != '{')
        return false;
    std::string piece;
    for (;;)
    {
        position = skip_space(vocab_json, position);
        if (position >= vocab_json.size())
            return false;
        if (vocab_json[position] == '}')
        {
            ++position;
            if (skip_space(vocab_json, position) != vocab_json.size())
                return false;
            break;
        }
        if (!parse_json_string(vocab_json, position, &piece))
            return false;
        position = skip_space(vocab_json, position);
        if (position >= vocab_json.size() || vocab_json[position++] != ':')
            return false;
        position = skip_space(vocab_json, position);
        const size_t begin = position;
        while (position < vocab_json.size() && vocab_json[position] != ',' && vocab_json[position] != '}' && !is_space(vocab_json[position]))
            ++position;
        uint32_t id = 0;
        const auto parsed = std::from_chars(vocab_json.data() + begin, vocab_json.data() + position, id);
        if (parsed.ec != std::errc() || parsed.ptr != vocab_json.data() + position || id >= base_ids.size() || base_ids[id] || !vocab.emplace(piece, id).second)
            return false;
        base_ids[id] = true;
        store(id, piece, false);
        if (new_family == Family::GptOss || qwen4_family)
        {
            const Entry& entry = new_index[id];
            const char* raw_data = entry.length == 0 ? "" : reinterpret_cast<const char*>(new_bytes.data() + entry.offset);
            if (!new_raw_piece_ids.emplace(std::string(raw_data, entry.length), id).second)
                return false;
        }
        position = skip_space(vocab_json, position);
        if (position >= vocab_json.size())
            return false;
        if (vocab_json[position] == '}')
        {
            ++position;
            if (skip_space(vocab_json, position) != vocab_json.size())
                return false;
            break;
        }
        if (vocab_json[position++] != ',')
            return false;
        position = skip_space(vocab_json, position);
        if (position >= vocab_json.size() || vocab_json[position] == '}')
            return false;
    }
    if (vocab.empty())
        return false;
    if (qwen3_family || nemotron_family)
    {
        base_vocab_size = vocab.size();
        for (size_t id = 0; id < base_vocab_size; ++id)
            if (!base_ids[id])
                return false;
        if (new_index.size() < total_vocab_size)
            new_index.resize(total_vocab_size);
    }

    const bool bytelevel_added = qwen_bytelevel || ling_family;
    const size_t bytelevel_added_count = qwen3_family ? 26 : ling_family ? 262
                                                                         : 33;
    auto read_added = [&](uint32_t id, std::string_view item, bool id_in_object) {
        if (id >= total_vocab_size
            || (nemotron_family && id >= base_vocab_size)
            || (bytelevel_added && (id < base_vocab_size || id >= base_vocab_size + bytelevel_added_count))
            || (gpt_oss_family && (id < 199998 || id > 200018)))
            throw std::runtime_error("AddedToken ID outside the supported range");
        size_t count = 0;
        if (!object_size(item, count) || count != (id_in_object ? 7u : 6u))
            throw std::runtime_error("unsupported AddedToken metadata");
        const std::optional<std::string> content = json_string(item, "content");
        const std::optional<bool> single_word = json_boolean(item, "single_word");
        const std::optional<bool> lstrip = json_boolean(item, "lstrip");
        const std::optional<bool> rstrip = json_boolean(item, "rstrip");
        const std::optional<bool> normalized = json_boolean(item, "normalized");
        const std::optional<bool> is_special = json_boolean(item, "special");
        if (id_in_object && json_integer(item, "id") != std::optional<int64_t>(id))
            throw std::runtime_error("AddedToken ID mismatch");
        if (!content || content->empty() || !single_word || *single_word || !lstrip || *lstrip || !rstrip || *rstrip || !normalized || !is_special)
            throw std::runtime_error("unsupported AddedToken matching metadata");
        const auto base = vocab.find(*content);
        if (base != vocab.end() && base->second != id)
            throw std::runtime_error("AddedToken conflicts with base vocabulary");
        const auto old_id = added_by_content.find(*content);
        const auto old_content = added_by_id.find(id);
        if ((old_id != added_by_content.end() && old_id->second != id) || (old_content != added_by_id.end() && old_content->second != *content))
            throw std::runtime_error("conflicting AddedToken overlay");
        const auto old_flags = added_flags_by_id.find(id);
        if (old_flags != added_flags_by_id.end() && (old_flags->second.first != *is_special || old_flags->second.second != *normalized))
            throw std::runtime_error("conflicting AddedToken flags");
        const bool is_new_added_token = old_content == added_by_id.end();
        added_by_content[*content] = id;
        added_by_id[id] = *content;
        added_flags_by_id[id] = {*is_special, *normalized};
        store(id, *content, *is_special, true);
        if (qwen4_family && is_qwen4_visible_special(*content))
            new_index[id].flags |= Visible;
        if (is_new_added_token)
            new_added_tokens.push_back({*content, id});
    };

    const std::string_view added_json = member(tokenizer, "added_tokens");
    position = skip_space(added_json, 0);
    if (position >= added_json.size() || added_json[position++] != '[')
        return false;
    size_t added_count = 0;
    for (;;)
    {
        position = skip_space(added_json, position);
        if (position >= added_json.size())
            return false;
        if (added_json[position] == ']')
        {
            ++position;
            if (skip_space(added_json, position) != added_json.size())
                return false;
            break;
        }
        std::string_view item;
        if (!take_value(added_json, position, item) || item.empty() || item.front() != '{')
            return false;
        const std::optional<int64_t> id_value = json_integer(item, "id");
        if (!id_value || *id_value < 0 || static_cast<uint64_t>(*id_value) > max_id)
            return false;
        read_added(static_cast<uint32_t>(*id_value), item, true);
        ++added_count;
        position = skip_space(added_json, position);
        if (position >= added_json.size())
            return false;
        if (added_json[position] == ']')
        {
            ++position;
            if (skip_space(added_json, position) != added_json.size())
                return false;
            break;
        }
        if (added_json[position++] != ',')
            return false;
        position = skip_space(added_json, position);
        if (position >= added_json.size() || added_json[position] == ']')
            return false;
    }
    size_t expected_tokenizer_added_count = 1283;
    if (qwen3_family || new_family == Family::Qwen36)
        expected_tokenizer_added_count = 26;
    else if (new_family == Family::Qwen38 || qwen4_family)
        expected_tokenizer_added_count = 33;
    else if (gpt_oss_family)
        expected_tokenizer_added_count = 21;
    else if (ling_family)
        expected_tokenizer_added_count = 262;
    if (nemotron_family)
    {
        if (added_count == 0)
            return false;
        for (uint32_t id = 0; id < base_vocab_size; ++id)
        {
            if (added_by_id.find(id) != added_by_id.end())
                continue;
            const Entry& entry = new_index[id];
            if ((entry.flags & Present) == 0)
                continue;
            const char* raw_data = entry.length == 0 ? "" : reinterpret_cast<const char*>(new_bytes.data() + entry.offset);
            new_raw_piece_ids.emplace(std::string(raw_data, entry.length), id);
        }
    }
    else if (added_count != expected_tokenizer_added_count)
        return false;

    size_t config_added_count = 0;
    if (new_family != Family::DeepSeekV4 && new_family != Family::NemotronH)
    {
        const std::string_view config_added = member(config, "added_tokens_decoder");
        size_t expected_config_added_count = 21;
        if (new_family == Family::Qwen3)
            expected_config_added_count = 26;
        else if (new_family == Family::Qwen36 || new_family == Family::Qwen38 || qwen4_family)
            expected_config_added_count = 33;
        else if (new_family == Family::Ling)
            expected_config_added_count = 262;
        require_size(config_added, expected_config_added_count);
        position = skip_space(config_added, 0);
        if (position >= config_added.size() || config_added[position++] != '{')
            return false;
        for (;;)
        {
            position = skip_space(config_added, position);
            if (position >= config_added.size())
                return false;
            if (config_added[position] == '}')
            {
                ++position;
                if (skip_space(config_added, position) != config_added.size())
                    return false;
                break;
            }
            std::string key;
            if (!parse_json_string(config_added, position, &key))
                return false;
            position = skip_space(config_added, position);
            if (position >= config_added.size() || config_added[position++] != ':')
                return false;
            uint32_t id = 0;
            const auto parsed = std::from_chars(key.data(), key.data() + key.size(), id);
            if (parsed.ec != std::errc() || parsed.ptr != key.data() + key.size() || id > max_id)
                return false;
            std::string_view item;
            if (!take_value(config_added, position, item) || item.empty() || item.front() != '{')
                return false;
            const bool has_id = find_manifest_member(item, "id").has_value();
            read_added(id, item, has_id);
            ++config_added_count;
            position = skip_space(config_added, position);
            if (position >= config_added.size())
                return false;
            if (config_added[position] == '}')
            {
                ++position;
                if (skip_space(config_added, position) != config_added.size())
                    return false;
                break;
            }
            if (config_added[position++] != ',')
                return false;
            position = skip_space(config_added, position);
            if (position >= config_added.size() || config_added[position] == '}')
                return false;
        }
    }
    const size_t expected_union_added_count = qwen36_family || qwen4_family ? 33 : expected_tokenizer_added_count;
    if (!nemotron_family
        && ((!deepseek_family && config_added_count != (gpt_oss_family ? 21u : qwen3_family ? 26u
                                                                           : ling_family    ? 262u
                                                                                            : 33u))
            || added_by_id.size() != expected_union_added_count))
        return false;
    if (vocabulary_size != 0 && vocabulary_size != total_vocab_size)
        return false;

    for (size_t byte = 0; byte < byte_ids.size(); ++byte)
    {
        std::string symbol;
        append_utf8(symbol_for_byte[byte], symbol);
        const auto found = vocab.find(symbol);
        if (found == vocab.end())
            return false;
        byte_ids[byte] = static_cast<int32_t>(found->second);
    }

    position = skip_space(merges_json, 0);
    if (position >= merges_json.size() || merges_json[position++] != '[')
        return false;
    new_merges.reserve(base_vocab_size);
    size_t merge_rank = 0;
    for (;;)
    {
        position = skip_space(merges_json, position);
        if (position >= merges_json.size())
            return false;
        if (merges_json[position] == ']')
        {
            ++position;
            if (skip_space(merges_json, position) != merges_json.size())
                return false;
            break;
        }
        position = skip_space(merges_json, position);
        std::string left_piece;
        std::string right_piece;
        if (gpt_oss_family || qwen3_family || ling_family || nemotron_family)
        {
            if (position >= merges_json.size() || merges_json[position++] != '[')
                return false;
            position = skip_space(merges_json, position);
            if (!parse_json_string(merges_json, position, &left_piece))
                return false;
            position = skip_space(merges_json, position);
            if (position >= merges_json.size() || merges_json[position++] != ',')
                return false;
            position = skip_space(merges_json, position);
            if (!parse_json_string(merges_json, position, &right_piece))
                return false;
            position = skip_space(merges_json, position);
            if (position >= merges_json.size() || merges_json[position++] != ']')
                return false;
        }
        else
        {
            std::string merge_text;
            if (!parse_json_string(merges_json, position, &merge_text))
                return false;
            const size_t separator = merge_text.find(' ');
            if (separator == std::string::npos || separator == 0 || separator + 1 == merge_text.size())
                return false;
            left_piece = merge_text.substr(0, separator);
            right_piece = merge_text.substr(separator + 1);
        }
        if (left_piece.empty() || right_piece.empty())
            return false;
        const auto left = vocab.find(left_piece);
        const auto right = vocab.find(right_piece);
        const auto merged = vocab.find(left_piece + right_piece);
        if (left == vocab.end() || right == vocab.end() || merged == vocab.end() || left->second >= base_vocab_size || right->second >= base_vocab_size || merged->second >= base_vocab_size || merge_rank >= std::numeric_limits<uint32_t>::max())
            return false;
        const uint64_t key = merge_key(left->second, right->second);
        if (!new_merges.emplace(key, Merge{static_cast<uint32_t>(merge_rank), merged->second}).second)
            return false;
        ++merge_rank;
        position = skip_space(merges_json, position);
        if (position >= merges_json.size())
            return false;
        if (merges_json[position] == ']')
        {
            ++position;
            if (skip_space(merges_json, position) != merges_json.size())
                return false;
            break;
        }
        if (merges_json[position++] != ',')
            return false;
        position = skip_space(merges_json, position);
        if (position >= merges_json.size() || merges_json[position] == ']')
            return false;
    }
    if (new_merges.size() != merge_rank)
        return false;

    if (new_family == Family::Qwen36 || new_family == Family::Qwen38)
    {
        const std::string_view extra = member(config, "extra_special_tokens");
        for (const auto& expected : extra_expected)
        {
            const std::optional<std::string> content = json_string(extra, expected.first);
            if (!content)
                return false;
            const auto found = added_by_content.find(*content);
            if (*content != expected.second || found == added_by_content.end() || (new_index[found->second].flags & Special) == 0)
                return false;
        }
        for (const std::string_view content : additional_special_tokens)
        {
            const auto found = added_by_content.find(std::string(content));
            if (found == added_by_content.end() || (new_index[found->second].flags & Special) == 0)
                return false;
        }
    }
    if (new_family == Family::GptOss)
    {
        static const std::array<std::string_view, 21> expected_contents = {
            "<|startoftext|>", "<|endoftext|>", "<|reserved_200000|>", "<|reserved_200001|>", "<|return|>",
            "<|constrain|>", "<|reserved_200004|>", "<|channel|>", "<|start|>", "<|end|>", "<|message|>",
            "<|reserved_200009|>", "<|reserved_200010|>", "<|reserved_200011|>", "<|call|>",
            "<|reserved_200013|>", "<|reserved_200014|>", "<|reserved_200015|>", "<|reserved_200016|>",
            "<|reserved_200017|>", "<|endofprompt|>"};
        for (size_t i = 0; i < expected_contents.size(); ++i)
        {
            const uint32_t id = static_cast<uint32_t>(199998 + i);
            const auto found = added_by_id.find(id);
            if (found == added_by_id.end() || found->second != expected_contents[i] || (new_index[id].flags & Special) == 0)
                return false;
        }
    }
    else if (new_family == Family::DeepSeekV4)
    {
        static const std::array<std::pair<uint32_t, std::string_view>, 10> expected_deepseek_tokens = {{{0, "<｜begin▁of▁sentence｜>"}, {1, "<｜end▁of▁sentence｜>"}, {2, "<｜▁pad▁｜>"}, {128803, "<｜User｜>"}, {128804, "<｜Assistant｜>"}, {128821, "<think>"}, {128822, "</think>"}, {128825, "｜DSML｜"}, {128828, "<｜latest_reminder｜>"}, {129279, "<｜image｜>"}}};
        for (const auto& expected : expected_deepseek_tokens)
        {
            const auto found = added_by_id.find(expected.first);
            if (found == added_by_id.end() || found->second != expected.second)
                return false;
            const bool expected_special = expected.first <= 2 || expected.first == 129279;
            if (((new_index[expected.first].flags & Special) != 0) != expected_special)
                return false;
        }
    }
    else if (new_family == Family::Ling)
    {
        static const std::array<std::pair<uint32_t, std::string_view>, 5> expected_ling_tokens = {{{156891, "<|startoftext|>"}, {156892, "<|endoftext|>"}, {156893, "[CLS]"}, {156894, "[gMASK]"}, {156895, "<|role_end|>"}}};
        for (const auto& expected : expected_ling_tokens)
        {
            const auto found = added_by_id.find(expected.first);
            if (found == added_by_id.end() || found->second != expected.second
                || (new_index[expected.first].flags & Special) == 0)
                return false;
        }
    }
    else if (new_family == Family::NemotronH)
    {
        for (const std::string_view req : {"<|im_start|>", "<|im_end|>", "<s>"})
        {
            if (added_by_content.find(std::string(req)) == added_by_content.end())
                return false;
        }
    }
    else
    {
        static const std::array<std::string_view, 33> expected_qwen_tokens = {
            "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
            "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
            "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>",
            "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>",
            "</tool_response>", "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>",
            "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"};
        for (size_t i = 0; i < (new_family == Family::Qwen3 ? 26u : expected_qwen_tokens.size()); ++i)
        {
            const uint32_t id = static_cast<uint32_t>(base_vocab_size + i);
            const auto found = added_by_id.find(id);
            const bool expected_special = qwen4_family || i < 14 || i >= 26;
            if (found == added_by_id.end() || found->second != expected_qwen_tokens[i] || (((new_index[id].flags & Special) != 0) != expected_special))
                return false;
        }
    }

    std::string new_vision_prefix;
    std::string new_vision_suffix;
    uint32_t new_vision_start_id = 0;
    uint32_t new_vision_count = 0;

    std::vector<int32_t> new_stops;
    if (new_family == Family::GptOss)
    {
        for (const std::string_view spelling : {"<|return|>", "<|call|>"})
        {
            const auto found = added_by_content.find(std::string(spelling));
            if (found == added_by_content.end() || (new_index[found->second].flags & Special) == 0)
                return false;
            new_stops.push_back(static_cast<int32_t>(found->second));
        }
        // Harmony reserves ID 201088, outside the model's 0..201087 logits vocabulary.
        for (uint32_t id = 200018; id <= total_vocab_size; ++id)
        {
            const std::string spelling = "<|reserved_" + std::to_string(id) + "|>";
            store(id, spelling, true, true);
            new_added_tokens.push_back({spelling, id});
        }
        new_added_tokens.erase(std::remove_if(new_added_tokens.begin(), new_added_tokens.end(), [](const AddedToken& token) {
                                   return token.content == "<|endofprompt|>";
                               }),
                               new_added_tokens.end());
    }
    else if (new_family == Family::DeepSeekV4)
    {
        const auto eos = added_by_content.find("<｜end▁of▁sentence｜>");
        if (eos == added_by_content.end() || eos->second != 1 || (new_index[1].flags & Special) == 0)
            return false;
        new_stops.push_back(1);
    }
    else if (new_family == Family::Ling)
    {
        const auto eos = added_by_content.find("<|role_end|>");
        if (eos == added_by_content.end() || eos->second != 156895 || (new_index[156895].flags & Special) == 0)
            return false;
        new_stops.push_back(156895);
    }
    else if (new_family == Family::NemotronH)
    {
        const uint32_t eos_id = added_by_content.at("<|im_end|>");
        if ((new_index[eos_id].flags & Special) == 0)
            return false;
        new_stops.push_back(static_cast<int32_t>(eos_id));

        const std::filesystem::path ext_path = std::filesystem::path(model_directory) / "unitron_extension_manifest.json";
        std::error_code ext_error;
        if (std::filesystem::exists(ext_path, ext_error) && !ext_error)
        {
            std::ifstream ext_input(ext_path, std::ios::binary);
            if (!ext_input)
                return false;
            const std::string ext_text((std::istreambuf_iterator<char>(ext_input)), std::istreambuf_iterator<char>());
            if (ext_input.bad())
                return false;
            // Pass a view so the result cannot outlive an owning overload's
            // temporary string.
            const std::optional<std::string_view> ranges = find_manifest_member(std::string_view(ext_text),
                                                                                "unitron_token_ranges");
            const std::string_view range_root = ranges ? *ranges : std::string_view(ext_text);
            const std::optional<std::string_view> framing = find_manifest_member(range_root, "framing");
            if (framing)
            {
                size_t fpos = skip_space(*framing, 0);
                if (fpos >= framing->size() || (*framing)[fpos++] != '{')
                    return false;
                for (;;)
                {
                    fpos = skip_space(*framing, fpos);
                    if (fpos >= framing->size())
                        return false;
                    if ((*framing)[fpos] == '}')
                        break;
                    std::string tok;
                    if (!parse_json_string(*framing, fpos, &tok))
                        return false;
                    fpos = skip_space(*framing, fpos);
                    if (fpos >= framing->size() || (*framing)[fpos++] != ':')
                        return false;
                    fpos = skip_space(*framing, fpos);
                    const size_t nstart = fpos;
                    while (fpos < framing->size() && (*framing)[fpos] >= '0' && (*framing)[fpos] <= '9')
                        ++fpos;
                    uint32_t id = 0;
                    const auto parsed = std::from_chars(framing->data() + nstart, framing->data() + fpos, id);
                    if (parsed.ec != std::errc() || parsed.ptr != framing->data() + fpos || id >= total_vocab_size)
                        return false;
                    store(id, tok, true, true);
                    new_added_tokens.push_back({tok, id});
                    fpos = skip_space(*framing, fpos);
                    if (fpos < framing->size() && (*framing)[fpos] == ',')
                        ++fpos;
                }
            }
            const std::optional<std::string_view> vision = find_manifest_member(range_root, "vision");
            if (vision)
            {
                std::optional<std::string> prefix = json_string(*vision, "prefix");
                std::optional<std::string> suffix = json_string(*vision, "suffix");
                if (!prefix || !suffix)
                {
                    const std::optional<std::string> token_format = json_string(*vision, "token_format");
                    if (token_format)
                    {
                        const size_t placeholder = token_format->find("{i}");
                        if (placeholder != std::string::npos)
                        {
                            prefix = token_format->substr(0, placeholder);
                            suffix = token_format->substr(placeholder + 3);
                        }
                    }
                }
                const auto start_id = json_integer(*vision, "start_id");
                const auto count = json_integer(*vision, "count");
                if (!prefix || prefix->empty() || !suffix || !start_id || *start_id < 0
                    || !count || *count <= 0
                    || static_cast<uint64_t>(*start_id) + static_cast<uint64_t>(*count) > total_vocab_size)
                    return false;
                new_vision_prefix = *prefix;
                new_vision_suffix = *suffix;
                new_vision_start_id = static_cast<uint32_t>(*start_id);
                new_vision_count = static_cast<uint32_t>(*count);
            }
        }
        else if (ext_error)
        {
            return false;
        }
    }
    else
    {
        const auto eos = added_by_content.find("<|im_end|>");
        if (eos == added_by_content.end() || eos->second != base_vocab_size + 2 || (new_index[eos->second].flags & Special) == 0)
            return false;
        new_stops.push_back(static_cast<int32_t>(eos->second));
    }
    const std::filesystem::path generation_path = std::filesystem::path(model_directory) / "generation_config.json";
    std::error_code generation_error;
    const bool has_generation_config = std::filesystem::exists(generation_path, generation_error);
    if (generation_error)
        return false;
    if (qwen_bytelevel)
    {
        if (has_generation_config)
        {
            std::ifstream generation_input(generation_path, std::ios::binary);
            if (!generation_input)
                return false;
            const std::string generation_config((std::istreambuf_iterator<char>(generation_input)),
                                                std::istreambuf_iterator<char>());
            if (generation_input.bad())
                return false;
            size_t generation_member_count = 0;
            if (!object_size(generation_config, generation_member_count))
                return false;
            (void)generation_member_count;
            const std::optional<std::string_view> eos_config = find_manifest_member(std::string_view(generation_config), "eos_token_id");
            if (!eos_config)
                return false;
            std::vector<uint32_t> ids;
            position = skip_space(*eos_config, 0);
            if (position < eos_config->size() && (*eos_config)[position] == '[')
            {
                ++position;
                for (;;)
                {
                    position = skip_space(*eos_config, position);
                    if (position >= eos_config->size() || (*eos_config)[position] == ']')
                        return false;
                    const size_t begin = position;
                    while (position < eos_config->size() && (*eos_config)[position] != ',' && (*eos_config)[position] != ']' && !is_space((*eos_config)[position]))
                        ++position;
                    uint32_t token_id = 0;
                    const auto parsed = std::from_chars(eos_config->data() + begin,
                                                        eos_config->data() + position, token_id);
                    if (parsed.ec != std::errc() || parsed.ptr != eos_config->data() + position)
                        return false;
                    ids.push_back(token_id);
                    position = skip_space(*eos_config, position);
                    if (position >= eos_config->size())
                        return false;
                    if ((*eos_config)[position] == ']')
                    {
                        ++position;
                        if (skip_space(*eos_config, position) != eos_config->size())
                            return false;
                        break;
                    }
                    if ((*eos_config)[position++] != ',')
                        return false;
                    position = skip_space(*eos_config, position);
                    if (position >= eos_config->size() || (*eos_config)[position] == ']')
                        return false;
                }
            }
            else
            {
                const size_t begin = position;
                while (position < eos_config->size() && !is_space((*eos_config)[position]))
                    ++position;
                uint32_t token_id = 0;
                const auto parsed = std::from_chars(eos_config->data() + begin,
                                                    eos_config->data() + position, token_id);
                if (parsed.ec != std::errc() || parsed.ptr != eos_config->data() + position || skip_space(*eos_config, position) != eos_config->size())
                    return false;
                ids.push_back(token_id);
            }
            if (ids.empty())
                return false;
            if (ids != std::vector<uint32_t>{static_cast<uint32_t>(base_vocab_size + 2), static_cast<uint32_t>(base_vocab_size)})
                return false;
            for (const uint32_t token_id : ids)
            {
                if (token_id >= total_vocab_size || static_cast<size_t>(token_id) >= new_index.size() || (new_index[static_cast<size_t>(token_id)].flags & Present) == 0)
                    return false;
                const int32_t id = static_cast<int32_t>(token_id);
                if (std::find(new_stops.begin(), new_stops.end(), id) == new_stops.end())
                    new_stops.push_back(id);
            }
        }
    }

    std::vector<AddedTokenNode> new_added_token_trie(1);
    for (const AddedToken& token : new_added_tokens)
    {
        uint32_t node_index = 0;
        for (const char character : token.content)
        {
            const uint8_t byte = static_cast<uint8_t>(static_cast<unsigned char>(character));
            const auto& edges = new_added_token_trie[node_index].edges;
            auto edge = std::lower_bound(edges.begin(), edges.end(), byte,
                                         [](const auto& item, uint8_t value) { return item.first < value; });
            if (edge == edges.end() || edge->first != byte)
            {
                if (new_added_token_trie.size() >= std::numeric_limits<uint32_t>::max())
                    throw std::runtime_error("added-token matcher exceeds supported size");
                const uint32_t child = static_cast<uint32_t>(new_added_token_trie.size());
                new_added_token_trie.emplace_back();
                auto& parent_edges = new_added_token_trie[node_index].edges;
                const auto insert_at = std::lower_bound(parent_edges.begin(), parent_edges.end(), byte,
                                                        [](const auto& item, uint8_t value) { return item.first < value; });
                parent_edges.insert(insert_at, {byte, child});
                node_index = child;
            }
            else
                node_index = edge->second;
        }
        AddedTokenNode& terminal = new_added_token_trie[node_index];
        if (terminal.terminal && terminal.token_id != token.id)
            return false;
        terminal.token_id = token.id;
        terminal.terminal = true;
    }

    index.swap(new_index);
    bytes.swap(new_bytes);
    merges.swap(new_merges);
    raw_piece_ids.swap(new_raw_piece_ids);
    added_token_trie.swap(new_added_token_trie);
    stops.swap(new_stops);
    family = new_family;
    ignore_merges = profile_ignore_merges;
    tiktoken_bpe = false;
    merge_leading_system_messages = new_merge_leading_system_messages;
    plain = new_plain_chat;
    vision_prefix.swap(new_vision_prefix);
    vision_suffix.swap(new_vision_suffix);
    vision_start_id = new_vision_start_id;
    vision_count = new_vision_count;
    return true;
}

bool Tokenizer::load_qwen4(const std::string& model_directory, size_t vocabulary_size)
{
    static constexpr uint32_t max_id = 1000000;
    static constexpr size_t max_bytes = 64 * 1024 * 1024;
    static constexpr size_t base_vocab_size = 248044;
    static constexpr size_t total_vocab_size = 248320;
    if (vocabulary_size != 0 && vocabulary_size != total_vocab_size)
        return false;

    const std::filesystem::path dir(model_directory);
    std::ifstream model_input(dir / "config.json", std::ios::binary);
    if (!model_input)
        return false;
    const std::string model_config((std::istreambuf_iterator<char>(model_input)), std::istreambuf_iterator<char>());
    if (model_input.bad())
        return false;
    if (json_string(model_config, "model_type") != std::optional<std::string>("qwen4_moe"))
        return false;
    // Keep the view overload: passing std::string would select the owning
    // overload and leave the optional<std::string_view> dangling.
    const std::optional<std::string_view> text_config = find_manifest_member(std::string_view(model_config), "text_config");
    if (!text_config
        || json_string(*text_config, "model_type") != std::optional<std::string>("qwen4_moe_text")
        || json_integer(*text_config, "vocab_size") != std::optional<int64_t>(static_cast<int64_t>(total_vocab_size)))
        return false;

    std::ifstream config_input(dir / "tokenizer_config.json", std::ios::binary);
    if (!config_input)
        return false;
    const std::string config_text((std::istreambuf_iterator<char>(config_input)), std::istreambuf_iterator<char>());
    if (config_input.bad())
        return false;
    const std::string_view config(config_text);
    if (find_manifest_member(config, "tokenizer_class"))
    {
        const std::optional<std::string> tok_class = json_string(config, "tokenizer_class");
        if (tok_class != std::optional<std::string>("Qwen4Tokenizer")
            && tok_class != std::optional<std::string>("Qwen2Tokenizer"))
            return false;
    }

    const std::filesystem::path tiktoken_path = dir / "tiktoken.model";
    const uint64_t tiktoken_size = std::filesystem::file_size(tiktoken_path);
    auto mapping_result = MappedFileRange::open(tiktoken_path, 0, tiktoken_size);
    if (!mapping_result)
        return false;
    const std::shared_ptr<MappedFileRange> mapping = std::move(mapping_result).value();
    const std::string_view tiktoken_data(reinterpret_cast<const char*>(mapping->data()), mapping->size());

    std::vector<Entry> new_index(total_vocab_size);
    std::vector<uint8_t> new_bytes;
    new_bytes.reserve(4 * 1024 * 1024);
    std::unordered_map<std::string, uint32_t> new_raw_piece_ids;
    new_raw_piece_ids.reserve(base_vocab_size);
    std::array<int32_t, 256> new_byte_ids;
    new_byte_ids.fill(-1);

    std::string piece;
    size_t line_pos = 0;
    uint32_t expected_rank = 0;
    while (line_pos < tiktoken_data.size())
    {
        size_t line_end = tiktoken_data.find('\n', line_pos);
        if (line_end == std::string_view::npos)
            line_end = tiktoken_data.size();
        std::string_view line = tiktoken_data.substr(line_pos, line_end - line_pos);
        line_pos = line_end < tiktoken_data.size() ? line_end + 1 : tiktoken_data.size();
        if (!line.empty() && line.back() == '\r')
            line.remove_suffix(1);
        if (line.empty())
            continue;
        const size_t sep = line.find(' ');
        if (sep == std::string_view::npos || sep == 0 || sep + 1 >= line.size())
            return false;
        const std::string_view b64 = line.substr(0, sep);
        const std::string_view rank_text = line.substr(sep + 1);
        uint32_t rank = 0;
        const auto parsed = std::from_chars(rank_text.data(), rank_text.data() + rank_text.size(), rank);
        if (parsed.ec != std::errc() || parsed.ptr != rank_text.data() + rank_text.size()
            || rank != expected_rank || rank >= base_vocab_size)
            return false;
        if (!decode_base64(b64, piece))
            return false;
        if (piece.size() > max_bytes || new_bytes.size() > max_bytes - piece.size())
            return false;
        Entry& entry = new_index[rank];
        entry.offset = static_cast<uint32_t>(new_bytes.size());
        entry.length = static_cast<uint32_t>(piece.size());
        entry.flags = Present;
        new_bytes.insert(new_bytes.end(),
                         reinterpret_cast<const uint8_t*>(piece.data()),
                         reinterpret_cast<const uint8_t*>(piece.data() + piece.size()));
        if (!new_raw_piece_ids.emplace(piece, rank).second)
            return false;
        if (piece.size() == 1)
            new_byte_ids[static_cast<uint8_t>(piece[0])] = static_cast<int32_t>(rank);
        ++expected_rank;
    }
    if (expected_rank != base_vocab_size)
        return false;
    for (const int32_t id : new_byte_ids)
    {
        if (id < 0)
            return false;
    }

    const std::optional<std::string_view> added_decoder = find_manifest_member(config, "added_tokens_decoder");
    if (!added_decoder)
        return false;
    struct Qwen4AddedToken
    {
        std::string content;
        uint32_t id;
    };
    std::vector<Qwen4AddedToken> new_added_tokens;
    std::unordered_map<std::string, uint32_t> added_by_content;
    size_t pos = skip_space(*added_decoder, 0);
    if (pos >= added_decoder->size() || (*added_decoder)[pos++] != '{')
        return false;
    for (;;)
    {
        pos = skip_space(*added_decoder, pos);
        if (pos >= added_decoder->size())
            return false;
        if ((*added_decoder)[pos] == '}')
        {
            ++pos;
            if (skip_space(*added_decoder, pos) != added_decoder->size())
                return false;
            break;
        }
        std::string key;
        if (!parse_json_string(*added_decoder, pos, &key))
            return false;
        pos = skip_space(*added_decoder, pos);
        if (pos >= added_decoder->size() || (*added_decoder)[pos++] != ':')
            return false;
        uint32_t id = 0;
        const auto parsed = std::from_chars(key.data(), key.data() + key.size(), id);
        if (parsed.ec != std::errc() || parsed.ptr != key.data() + key.size()
            || id < base_vocab_size || id >= total_vocab_size || id > max_id)
            return false;
        std::string_view item;
        if (!take_value(*added_decoder, pos, item) || item.empty() || item.front() != '{')
            return false;
        const std::optional<std::string> content = json_string(item, "content");
        const std::optional<bool> is_special = json_boolean(item, "special");
        if (!content || content->empty() || !is_special)
            return false;
        if ((new_index[id].flags & Present) != 0 || !added_by_content.emplace(*content, id).second)
            return false;
        if (content->size() > max_bytes || new_bytes.size() > max_bytes - content->size())
            return false;
        Entry& entry = new_index[id];
        entry.offset = static_cast<uint32_t>(new_bytes.size());
        entry.length = static_cast<uint32_t>(content->size());
        entry.flags = static_cast<uint8_t>(Present | (*is_special ? Special : 0)
                                           | (is_qwen4_visible_special(*content) ? Visible : 0));
        new_bytes.insert(new_bytes.end(),
                         reinterpret_cast<const uint8_t*>(content->data()),
                         reinterpret_cast<const uint8_t*>(content->data() + content->size()));
        new_added_tokens.push_back({*content, id});
        pos = skip_space(*added_decoder, pos);
        if (pos >= added_decoder->size())
            return false;
        if ((*added_decoder)[pos] == '}')
        {
            ++pos;
            if (skip_space(*added_decoder, pos) != added_decoder->size())
                return false;
            break;
        }
        if ((*added_decoder)[pos++] != ',')
            return false;
    }

    if (new_added_tokens.size() != 33)
        return false;
    for (const std::string_view required_special : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"})
    {
        if (added_by_content.find(std::string(required_special)) == added_by_content.end())
            return false;
    }

    std::vector<AddedTokenNode> new_added_token_trie(1);
    for (const Qwen4AddedToken& token : new_added_tokens)
    {
        uint32_t node_index = 0;
        for (const char character : token.content)
        {
            const uint8_t byte = static_cast<uint8_t>(static_cast<unsigned char>(character));
            auto& edges = new_added_token_trie[node_index].edges;
            auto edge = std::lower_bound(edges.begin(), edges.end(), byte,
                                         [](const auto& item, uint8_t value) { return item.first < value; });
            if (edge == edges.end() || edge->first != byte)
            {
                if (new_added_token_trie.size() >= std::numeric_limits<uint32_t>::max())
                    return false;
                const uint32_t child = static_cast<uint32_t>(new_added_token_trie.size());
                new_added_token_trie.emplace_back();
                auto& parent_edges = new_added_token_trie[node_index].edges;
                const auto insert_at = std::lower_bound(parent_edges.begin(), parent_edges.end(), byte,
                                                        [](const auto& item, uint8_t value) { return item.first < value; });
                parent_edges.insert(insert_at, {byte, child});
                node_index = child;
            }
            else
                node_index = edge->second;
        }
        AddedTokenNode& terminal = new_added_token_trie[node_index];
        if (terminal.terminal && terminal.token_id != token.id)
            return false;
        terminal.token_id = token.id;
        terminal.terminal = true;
    }

    std::vector<int32_t> new_stops;
    const auto im_end_it = added_by_content.find("<|im_end|>");
    new_stops.push_back(static_cast<int32_t>(im_end_it->second));
    const std::filesystem::path generation_path = dir / "generation_config.json";
    std::error_code generation_error;
    const bool has_generation_config = std::filesystem::exists(generation_path, generation_error);
    if (generation_error)
        return false;
    if (has_generation_config)
    {
        std::ifstream generation_input(generation_path, std::ios::binary);
        if (!generation_input)
            return false;
        const std::string generation_text((std::istreambuf_iterator<char>(generation_input)), std::istreambuf_iterator<char>());
        if (generation_input.bad())
            return false;
        const std::optional<std::string_view> eos = find_manifest_member(std::string_view(generation_text), "eos_token_id");
        if (eos)
        {
            std::vector<uint32_t> ids;
            const std::optional<int64_t> scalar = json_integer(generation_text, "eos_token_id");
            if (scalar)
            {
                if (*scalar < 0 || static_cast<uint64_t>(*scalar) >= total_vocab_size)
                    return false;
                ids.push_back(static_cast<uint32_t>(*scalar));
            }
            else if (!eos->empty() && eos->front() == '[')
            {
                size_t p = skip_space(*eos, 1);
                while (p < eos->size() && (*eos)[p] != ']')
                {
                    const size_t begin = p;
                    while (p < eos->size() && (*eos)[p] >= '0' && (*eos)[p] <= '9')
                        ++p;
                    if (begin == p)
                        return false;
                    uint64_t value = 0;
                    const auto parsed_id = std::from_chars(eos->data() + begin, eos->data() + p, value);
                    if (parsed_id.ec != std::errc() || parsed_id.ptr != eos->data() + p || value >= total_vocab_size)
                        return false;
                    ids.push_back(static_cast<uint32_t>(value));
                    p = skip_space(*eos, p);
                    if (p < eos->size() && (*eos)[p] == ',')
                    {
                        ++p;
                        p = skip_space(*eos, p);
                    }
                    else if (p >= eos->size() || (*eos)[p] != ']')
                        return false;
                }
            }
            for (const uint32_t id : ids)
            {
                const int32_t sid = static_cast<int32_t>(id);
                if (std::find(new_stops.begin(), new_stops.end(), sid) == new_stops.end())
                    new_stops.push_back(sid);
            }
        }
    }
    const auto eot_it = added_by_content.find("<|endoftext|>");
    if (eot_it != added_by_content.end())
    {
        const int32_t eot_id = static_cast<int32_t>(eot_it->second);
        if (std::find(new_stops.begin(), new_stops.end(), eot_id) == new_stops.end())
            new_stops.push_back(eot_id);
    }

    index.swap(new_index);
    bytes.swap(new_bytes);
    merges.clear();
    raw_piece_ids.swap(new_raw_piece_ids);
    added_token_trie.swap(new_added_token_trie);
    stops.swap(new_stops);
    byte_ids = new_byte_ids;
    rstrip.clear();
    char_ids.clear();
    family = Family::Qwen4;
    ignore_merges = true;
    tiktoken_bpe = true;
    merge_leading_system_messages = false;
    plain = false;
    gemma4_empty_thought_channel = false;
    vision_prefix.clear();
    vision_suffix.clear();
    vision_start_id = 0;
    vision_count = 0;
    // Continuous-vision Qwen uses a single marker token; expose its ID for the
    // public vision-token API without claiming a discrete <|vis_i|> range.
    const auto vision_start_it = added_by_content.find("<|vision_start|>");
    if (vision_start_it != added_by_content.end())
        vision_start_id = vision_start_it->second;
    return true;
}

bool Tokenizer::load_phi(std::string_view tokenizer, std::string_view config, std::string_view model_config,
                         size_t vocabulary_size)
{
    return load_sentencepiece(tokenizer, config, model_config, vocabulary_size, Family::Phi);
}

bool Tokenizer::load_gemma4(std::string_view tokenizer, std::string_view config, std::string_view model_config,
                            size_t vocabulary_size)
{
    return load_sentencepiece(tokenizer, config, model_config, vocabulary_size, Family::Gemma4);
}

bool Tokenizer::load_sentencepiece(std::string_view tokenizer, std::string_view config, std::string_view model_config,
                                   size_t vocabulary_size, Family target_family)
{
    try
    {
        if (tokenizer.empty() || config.empty() || model_config.empty())
            return false;
        const bool gemma4 = target_family == Family::Gemma4;
        std::string text_config_storage;
        std::string_view config_scope = model_config;
        if (gemma4)
        {
            const auto text_config = find_manifest_member(model_config, "text_config");
            if (text_config)
            {
                text_config_storage = std::string(*text_config);
                config_scope = text_config_storage;
            }
            const auto type = json_string(config_scope, "model_type");
            const auto root_type = json_string(model_config, "model_type");
            if ((!type || (*type != "gemma4_text" && *type != "gemma4"))
                && (!root_type || *root_type != "gemma4"))
                return false;
            // Gemma4 12B/26B/31B open the model turn with an empty thought
            // channel when thinking is disabled; E2B/E4B (per-layer inputs) do
            // not.
            const auto per_layer_input = json_integer(config_scope, "hidden_size_per_layer_input");
            gemma4_empty_thought_channel = !per_layer_input || *per_layer_input == 0;
        }
        else
        {
            if (json_string(model_config, "model_type") != std::optional<std::string>("phimoe"))
                return false;
            if (json_string(config, "tokenizer_class") != std::optional<std::string>("LlamaTokenizer")
                || json_integer(config, "model_max_length") != std::optional<int64_t>(4096)
                || json_boolean(config, "add_bos_token") != std::optional<bool>(false)
                || json_boolean(config, "add_eos_token") != std::optional<bool>(false)
                || json_string(config, "bos_token") != std::optional<std::string>("<s>")
                || json_string(config, "eos_token") != std::optional<std::string>("<|endoftext|>"))
                return false;
        }
        uint32_t total_vocabulary = 0;
        if (gemma4)
        {
            const auto config_vocab_size = json_integer(config_scope, "vocab_size");
            if (!config_vocab_size || *config_vocab_size <= 0)
                return false;
            total_vocabulary = static_cast<uint32_t>(*config_vocab_size);
        }
        else
        {
            const auto config_vocab_size = json_integer(model_config, "vocab_size");
            total_vocabulary = config_vocab_size ? static_cast<uint32_t>(*config_vocab_size) : 32064;
        }
        if (total_vocabulary == 0 || (vocabulary_size != 0 && vocabulary_size != total_vocabulary))
            return false;

        auto raw_member = [](std::string_view json, std::string_view key) -> std::string_view {
            const auto value = find_manifest_member(json, key);
            if (!value)
                throw std::runtime_error("missing Phi tokenizer member: " + std::string(key));
            return *value;
        };
        auto require_array = [&](std::string_view json, std::string_view key) {
            const auto value = find_manifest_member(json, key);
            if (!value)
                throw std::runtime_error("missing Phi tokenizer array: " + std::string(key));
            const std::string_view array = *value;
            if (array.empty() || array.front() != '[')
                throw std::runtime_error("invalid Phi tokenizer array: " + std::string(key));
            return array;
        };

        const std::string_view model = raw_member(tokenizer, "model");
        if (json_string(model, "type") != std::optional<std::string>("BPE"))
            return false;
        if (json_boolean(model, "byte_fallback") != std::optional<bool>(true))
            return false;
        if (json_boolean(model, "fuse_unk") != std::optional<bool>(true))
            return false;
        if (json_string(model, "unk_token") != std::optional<std::string>("<unk>"))
            return false;
        const auto continuing_prefix = find_manifest_member(model, "continuing_subword_prefix");
        const auto word_suffix = find_manifest_member(model, "end_of_word_suffix");
        if (!continuing_prefix || *continuing_prefix != "null" || !word_suffix || *word_suffix != "null")
            return false;

        std::unordered_map<std::string, uint32_t> vocab;
        vocab.reserve(total_vocabulary);
        index.assign(total_vocabulary, Entry{});
        rstrip.assign(total_vocabulary, 0);
        bytes.clear();
        merges.clear();
        raw_piece_ids.clear();
        vision_prefix.clear();
        vision_suffix.clear();
        vision_start_id = 0;
        vision_count = 0;
        added_token_trie.assign(1, AddedTokenNode{});
        std::array<int32_t, 256> phi_byte_ids{};
        phi_byte_ids.fill(-1);

        auto set_entry = [&](uint32_t id, std::string_view token, bool special) {
            if (id >= total_vocabulary)
                return false;
            Entry& entry = index[id];
            entry.offset = static_cast<uint32_t>(bytes.size());
            for (const unsigned char byte : token)
                bytes.push_back(byte);
            entry.length = static_cast<uint32_t>(bytes.size() - entry.offset);
            entry.flags = static_cast<uint8_t>(Present | (special ? Special : 0));
            return true;
        };
        auto byte_of = [](std::string_view token) -> int {
            if (token.size() != 6 || token[0] != '<' || token[1] != '0' || token[2] != 'x' || token[5] != '>')
                return -1;
            auto hex = [](char value) -> int {
                if (value >= '0' && value <= '9')
                    return value - '0';
                if (value >= 'a' && value <= 'f')
                    return value - 'a' + 10;
                if (value >= 'A' && value <= 'F')
                    return value - 'A' + 10;
                return -1;
            };
            const int high = hex(token[3]);
            const int low = hex(token[4]);
            return high < 0 || low < 0 ? -1 : high * 16 + low;
        };

        const std::string_view vocab_json = raw_member(model, "vocab");
        size_t position = skip_space(vocab_json, 0);
        if (position >= vocab_json.size() || vocab_json[position++] != '{')
            return false;
        std::string piece;
        for (;;)
        {
            position = skip_space(vocab_json, position);
            if (position >= vocab_json.size())
                return false;
            if (vocab_json[position] == '}')
            {
                ++position;
                break;
            }
            if (!parse_json_string(vocab_json, position, &piece))
                return false;
            position = skip_space(vocab_json, position);
            if (position >= vocab_json.size() || vocab_json[position++] != ':')
                return false;
            position = skip_space(vocab_json, position);
            const size_t begin = position;
            while (position < vocab_json.size() && vocab_json[position] != ',' && vocab_json[position] != '}' && !is_space(vocab_json[position]))
                ++position;
            uint32_t id = 0;
            const auto parsed = std::from_chars(vocab_json.data() + begin, vocab_json.data() + position, id);
            if (parsed.ec != std::errc() || parsed.ptr != vocab_json.data() + position || id >= total_vocabulary)
                return false;
            if (!vocab.emplace(piece, id).second)
                return false;
            const int byte = byte_of(piece);
            if (byte >= 0)
            {
                Entry& entry = index[id];
                entry.offset = static_cast<uint32_t>(bytes.size());
                bytes.push_back(static_cast<uint8_t>(byte));
                entry.length = 1;
                entry.flags = Present;
                phi_byte_ids[static_cast<size_t>(byte)] = static_cast<int32_t>(id);
            }
            else
            {
                if (!set_entry(id, piece, false))
                    return false;
                size_t character_offset = 0;
                const uint32_t codepoint = read_utf8(piece, character_offset);
                if (character_offset == piece.size())
                    char_ids.emplace(codepoint, id);
            }
            position = skip_space(vocab_json, position);
            if (position >= vocab_json.size())
                return false;
            if (vocab_json[position] == '}')
            {
                ++position;
                break;
            }
            if (vocab_json[position++] != ',')
                return false;
            position = skip_space(vocab_json, position);
            if (position >= vocab_json.size() || vocab_json[position] == '}')
                return false;
        }
        if (vocab.empty())
            return false;

        const std::string_view merges_json = raw_member(model, "merges");
        position = skip_space(merges_json, 0);
        if (position >= merges_json.size() || merges_json[position++] != '[')
            return false;
        for (uint32_t rank = 0;; ++rank)
        {
            position = skip_space(merges_json, position);
            if (position >= merges_json.size())
                return false;
            if (merges_json[position] == ']')
            {
                ++position;
                break;
            }
            std::string left;
            std::string right;
            if (merges_json[position] == '[')
            {
                ++position;
                position = skip_space(merges_json, position);
                if (!parse_json_string(merges_json, position, &left))
                    return false;
                position = skip_space(merges_json, position);
                if (position >= merges_json.size() || merges_json[position++] != ',')
                    return false;
                position = skip_space(merges_json, position);
                if (!parse_json_string(merges_json, position, &right))
                    return false;
                position = skip_space(merges_json, position);
                if (position >= merges_json.size() || merges_json[position++] != ']')
                    return false;
            }
            else
            {
                std::string merge_text;
                if (!parse_json_string(merges_json, position, &merge_text))
                    return false;
                const size_t separator = merge_text.find(' ');
                if (separator == std::string::npos || separator == 0 || separator + 1 >= merge_text.size())
                    return false;
                left = merge_text.substr(0, separator);
                right = merge_text.substr(separator + 1);
            }
            const auto left_id = vocab.find(left);
            const auto right_id = vocab.find(right);
            const auto merged_id = vocab.find(left + right);
            if (left_id == vocab.end() || right_id == vocab.end() || merged_id == vocab.end())
                return false;
            if (!merges.emplace(merge_key(left_id->second, right_id->second), Merge{rank, merged_id->second}).second)
                return false;
            position = skip_space(merges_json, position);
            if (position >= merges_json.size())
                return false;
            if (merges_json[position] == ']')
            {
                ++position;
                break;
            }
            if (merges_json[position++] != ',')
                return false;
            position = skip_space(merges_json, position);
            if (position >= merges_json.size() || merges_json[position] == ']')
                return false;
        }

        auto add_token = [&](uint32_t id, const std::string& content, bool special, bool strip) {
            if (id >= total_vocabulary || content.empty())
                return false;
            if (!set_entry(id, content, special))
                return false;
            rstrip[id] = strip ? 1 : 0;
            uint32_t node_index = 0;
            for (const char character : content)
            {
                const uint8_t byte = static_cast<uint8_t>(static_cast<unsigned char>(character));
                auto& edges = added_token_trie[node_index].edges;
                auto edge = std::lower_bound(edges.begin(), edges.end(), byte,
                                             [](const auto& item, uint8_t value) { return item.first < value; });
                if (edge == edges.end() || edge->first != byte)
                {
                    if (added_token_trie.size() >= std::numeric_limits<uint32_t>::max())
                        return false;
                    const uint32_t child = static_cast<uint32_t>(added_token_trie.size());
                    added_token_trie.emplace_back();
                    auto& parent_edges = added_token_trie[node_index].edges;
                    const auto insert_at = std::lower_bound(parent_edges.begin(), parent_edges.end(), byte,
                                                            [](const auto& item, uint8_t value) { return item.first < value; });
                    parent_edges.insert(insert_at, {byte, child});
                    node_index = child;
                }
                else
                    node_index = edge->second;
            }
            AddedTokenNode& terminal = added_token_trie[node_index];
            if (terminal.terminal && terminal.token_id != id)
                return false;
            terminal.token_id = id;
            terminal.terminal = true;
            return true;
        };

        const std::string_view added_array = require_array(tokenizer, "added_tokens");
        position = skip_space(added_array, 1);
        if (position < added_array.size() && added_array[position] == ']')
            return false;
        // Gemma stop tokens are derived from the tokenizer's own added tokens
        // instead of hardcoded ids, so vocabulary variants keep working.
        int32_t eos_token_id = -1;
        int32_t turn_end_token_id = -1;
        int32_t turn_start_token_id = -1;
        for (;;)
        {
            position = skip_space(added_array, position);
            if (position >= added_array.size())
                return false;
            if (added_array[position] == ']')
            {
                ++position;
                break;
            }
            std::string_view item;
            if (!take_value(added_array, position, item))
                return false;
            const auto id = json_integer(item, "id");
            const auto content = json_string(item, "content");
            const auto special = json_boolean(item, "special");
            const auto rstrip = json_boolean(item, "rstrip");
            if (!id || !content || !special || !rstrip || *id < 0 || static_cast<uint64_t>(*id) >= total_vocabulary)
                return false;
            if (!add_token(static_cast<uint32_t>(*id), *content, *special, *rstrip))
                return false;
            if (gemma4)
            {
                if (*content == "<eos>")
                    eos_token_id = static_cast<int32_t>(*id);
                else if (*content == "<turn|>" || *content == "<end_of_turn>")
                    turn_end_token_id = static_cast<int32_t>(*id);
                else if (*content == "<|turn>" || *content == "<start_of_turn>")
                    turn_start_token_id = static_cast<int32_t>(*id);
            }
            position = skip_space(added_array, position);
            if (position >= added_array.size())
                return false;
            if (added_array[position] == ']')
            {
                ++position;
                break;
            }
            if (added_array[position++] != ',')
                return false;
            position = skip_space(added_array, position);
            if (position >= added_array.size() || added_array[position] == ']')
                return false;
        }

        for (size_t byte = 0; byte < phi_byte_ids.size(); ++byte)
        {
            if (phi_byte_ids[byte] < 0)
                return false;
            byte_ids[byte] = phi_byte_ids[byte];
        }
        stops.clear();
        if (gemma4)
        {
            if (eos_token_id >= 0)
                stops.push_back(eos_token_id);
            if (turn_end_token_id >= 0 && turn_end_token_id != eos_token_id)
                stops.push_back(turn_end_token_id);
            // A model turn that starts another turn has already answered; cut it
            // there instead of letting the model simulate the next user turn.
            if (turn_start_token_id >= 0
                && turn_start_token_id != eos_token_id
                && turn_start_token_id != turn_end_token_id)
            {
                stops.push_back(turn_start_token_id);
            }
            if (stops.empty())
            {
                // Standard Gemma-4 vocabulary: <eos> = 1, <|turn> = 105,
                // <turn|> = 106.
                stops = {1, 105, 106};
            }
        }
        else
        {
            stops = {32000, 32001, 32007};
        }
        family = target_family;
        ignore_merges = false;
        tiktoken_bpe = false;
        merge_leading_system_messages = false;
        return true;
    }
    catch (...)
    {
        return false;
    }
}

void Tokenizer::bpe(std::string_view raw,
                    std::vector<int32_t>& ids,
                    EncodeScratch& scratch) const
{
    const size_t raw_count = raw.size();
    if (raw_count == 0)
        return;

    if (ignore_merges)
    {
        const auto direct = raw_piece_ids.find(std::string(raw));
        if (direct != raw_piece_ids.end())
        {
            ids.push_back(static_cast<int32_t>(direct->second));
            return;
        }
    }

    // SentencePiece-style BPE (Phi) starts from Unicode character symbols and
    // falls back to UTF-8 byte tokens only for characters absent from the
    // vocabulary. ByteLevel families start from byte symbols directly.
    std::vector<uint32_t> phi_symbols;
    size_t count = raw_count;
    if (family == Family::Phi || family == Family::Gemma4)
    {
        phi_symbols.reserve(raw_count);
        for (size_t offset = 0; offset < raw.size();)
        {
            const size_t start = offset;
            const uint32_t codepoint = read_utf8(raw, offset);
            const auto found = char_ids.find(codepoint);
            if (found != char_ids.end())
                phi_symbols.push_back(found->second);
            else
            {
                for (size_t index = start; index < offset; ++index)
                    phi_symbols.push_back(static_cast<uint32_t>(byte_ids[static_cast<uint8_t>(raw[index])]));
            }
        }
        count = phi_symbols.size();
        if (count == 0)
            return;
    }

    std::vector<EncodeScratch::Node>& nodes = scratch.nodes;
    nodes.resize(count);
    for (size_t i = 0; i < count; ++i)
    {
        const int32_t symbol = (family == Family::Phi || family == Family::Gemma4)
                                   ? static_cast<int32_t>(phi_symbols[i])
                                   : byte_ids[static_cast<uint8_t>(raw[i])];
        nodes[i] = {symbol,
                    i == 0 ? count : i - 1,
                    i + 1 == count ? count : i + 1,
                    i,
                    i + 1};
    }

    const uint32_t no_rank = std::numeric_limits<uint32_t>::max();
    size_t leaf_count = 1;
    while (leaf_count < count)
    {
        if (leaf_count > std::numeric_limits<size_t>::max() / 2)
            throw std::length_error("BPE input exceeds supported size");
        leaf_count *= 2;
    }
    if (leaf_count > std::numeric_limits<size_t>::max() / 2)
        throw std::length_error("BPE input exceeds supported size");
    std::vector<EncodeScratch::Choice>& tree = scratch.tree;
    tree.resize(leaf_count * 2);

    const EncodeScratch::Choice absent{no_rank, count};
    auto earlier = [](const EncodeScratch::Choice& left, const EncodeScratch::Choice& right) {
        return left.rank < right.rank || (left.rank == right.rank && left.position < right.position);
    };
    auto best = [&](const EncodeScratch::Choice& left, const EncodeScratch::Choice& right) {
        return earlier(left, right) ? left : right;
    };
    auto choice_for = [&](size_t left) {
        if (nodes[left].id < 0 || nodes[left].next == count)
            return absent;
        const size_t right = nodes[left].next;
        if (tiktoken_bpe)
        {
            scratch.piece.assign(raw.data() + nodes[left].start, nodes[right].end - nodes[left].start);
            const auto merge = raw_piece_ids.find(scratch.piece);
            return merge == raw_piece_ids.end() ? absent : EncodeScratch::Choice{merge->second, left};
        }
        const uint64_t key = merge_key(static_cast<uint32_t>(nodes[left].id),
                                       static_cast<uint32_t>(nodes[right].id));
        const auto merge = merges.find(key);
        return merge == merges.end() ? absent : EncodeScratch::Choice{merge->second.rank, left};
    };
    for (size_t i = 0; i < leaf_count; ++i)
        tree[leaf_count + i] = i < count ? choice_for(i) : absent;
    for (size_t i = leaf_count; i-- > 1;)
        tree[i] = best(tree[i * 2], tree[i * 2 + 1]);

    auto refresh = [&](size_t position) {
        size_t index = leaf_count + position;
        tree[index] = choice_for(position);
        while (index > 1)
        {
            index /= 2;
            tree[index] = best(tree[index * 2], tree[index * 2 + 1]);
        }
    };

    while (tree[1].rank != no_rank)
    {
        const size_t left = tree[1].position;
        const size_t right = nodes[left].next;
        const size_t previous = nodes[left].prev;
        if (tiktoken_bpe)
        {
            nodes[left].id = static_cast<int32_t>(tree[1].rank);
            nodes[left].end = nodes[right].end;
        }
        else
        {
            const uint64_t key = merge_key(static_cast<uint32_t>(nodes[left].id),
                                           static_cast<uint32_t>(nodes[right].id));
            const auto merge = merges.find(key);
            if (merge == merges.end())
                throw std::logic_error("BPE merge index changed during encoding");
            nodes[left].id = static_cast<int32_t>(merge->second.id);
        }
        nodes[right].id = -1;
        nodes[left].next = nodes[right].next;
        if (nodes[left].next != count)
            nodes[nodes[left].next].prev = left;
        nodes[right].prev = count;
        nodes[right].next = count;
        refresh(right);
        refresh(left);
        if (previous != count)
            refresh(previous);
    }

    for (size_t i = 0; i != count; i = nodes[i].next)
        ids.push_back(nodes[i].id);
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const
{
    EncodeScratch scratch;
    std::vector<int32_t> ids;
    encode_impl(text, true, scratch, ids);
    return ids;
}

void Tokenizer::encode_impl(std::string_view text,
                            bool use_added,
                            EncodeScratch& scratch,
                            std::vector<int32_t>& ids) const
{
    if (index.empty())
        throw std::runtime_error("tokenizer is not loaded");
    if (text.empty())
        return;

    constexpr size_t cache_entries = 256;
    constexpr size_t cache_chunk_bytes = 256;
    constexpr size_t cache_limit = 64 * 1024;
    auto& cache = scratch.cache;

    const bool markless = family == Family::Qwen3 || family == Family::Ling;
    const bool qwen = family == Family::Qwen3 || family == Family::Qwen36 || family == Family::Qwen38
                      || family == Family::Qwen4 || markless;
    const bool gpt = family == Family::GptOss;
    const bool nemotron = family == Family::NemotronH;
    const bool deepseek = family == Family::DeepSeekV4;
    std::string_view input;
    auto encode_range = [&](size_t start, size_t end) {
        if (end <= start)
            return;
        const std::string_view raw = input.substr(scratch.offsets[start], scratch.offsets[end] - scratch.offsets[start]);
        if (raw.size() > cache_chunk_bytes)
        {
            bpe(raw, ids, scratch);
            return;
        }
        std::string& chunk = scratch.chunk;
        chunk.assign(raw);
        const auto found = cache.find(chunk);
        if (found != cache.end())
        {
            ids.insert(ids.end(), found->second.begin(), found->second.end());
            return;
        }
        const size_t first_id = ids.size();
        bpe(chunk, ids, scratch);
        const size_t id_count = ids.size() - first_id;
        if (cache.size() < cache_entries && id_count <= (cache_limit - chunk.size()) / sizeof(int32_t))
        {
            const size_t payload = chunk.size() + id_count * sizeof(int32_t);
            if (payload <= cache_limit - scratch.cache_size)
            {
                cache.emplace(chunk, std::vector<int32_t>(ids.begin() + first_id, ids.end()));
                scratch.cache_size += payload;
            }
        }
    };

    auto encode_segment = [&](std::string_view segment) {
        if (segment.empty())
            return;
        if (family == Family::Phi || family == Family::Gemma4)
        {
            std::string& normalized = scratch.normalized;
            normalized.clear();
            normalized.reserve(segment.size() + 1);
            if (family == Family::Phi)
            {
                normalized.push_back('\xe2');
                normalized.push_back('\x96');
                normalized.push_back('\x81');
            }
            for (const char character : segment)
            {
                if (character == ' ')
                {
                    normalized.push_back('\xe2');
                    normalized.push_back('\x96');
                    normalized.push_back('\x81');
                }
                else
                    normalized.push_back(character);
            }
            bpe(normalized, ids, scratch);
            return;
        }
        std::vector<uint32_t>& points = scratch.points;
        std::vector<uint8_t>& props = scratch.props;
        std::vector<size_t>& offsets = scratch.offsets;
        points.clear();
        props.clear();
        offsets.clear();
        bool normalize = false;
        uint32_t previous_ccc = 0;
        for (size_t offset = 0; offset < segment.size();)
        {
            offsets.push_back(offset);
            const uint32_t cp = read_utf8(segment, offset);
            points.push_back(cp);
            const uint32_t category = unicode_props(cp);
            props.push_back(static_cast<uint8_t>(category >> (qwen ? 0 : 8)));
            if (qwen && family != Family::Qwen4)
            {
                const uint32_t ccc = (category >> 16) & 255;
                normalize |= (category & UnicodeNfcCheck) != 0 || (ccc != 0 && previous_ccc > ccc);
                previous_ccc = ccc;
            }
        }
        input = segment;
        if (normalize)
        {
            normalize_nfc(points, scratch.decomp);
            scratch.normalized.clear();
            offsets.clear();
            props.clear();
            for (const uint32_t cp : points)
            {
                offsets.push_back(scratch.normalized.size());
                append_utf8(cp, scratch.normalized);
                props.push_back(static_cast<uint8_t>(unicode_props(cp)));
            }
            input = scratch.normalized;
        }
        offsets.push_back(input.size());

        auto contraction = [&](size_t start, size_t end) {
            if (start + 1 >= end || points[start] != '\'')
                return start;
            auto lower = [&](size_t pos) {
                const uint32_t cp = points[pos];
                return cp >= 'A' && cp <= 'Z' ? cp + 32 : cp == 0x17f ? static_cast<uint32_t>('s')
                                                                      : cp;
            };
            const uint32_t first = lower(start + 1);
            if (first == 's' || first == 't' || first == 'm' || first == 'd')
                return start + 2;
            if (start + 2 < end)
            {
                const uint32_t second = lower(start + 2);
                if ((first == 'r' && second == 'e') || (first == 'v' && second == 'e') || (first == 'l' && second == 'l'))
                    return start + 3;
            }
            return start;
        };
        auto match = [&](size_t stage, size_t start, size_t end) {
            size_t pos = start;
            if ((deepseek && stage == 0) || (!deepseek && (props[start] & UnicodeNumber) != 0))
            {
                const size_t limit = std::min(end, start + ((qwen || nemotron) ? 1 : 3));
                while (pos < limit && (props[pos] & UnicodeNumber) != 0)
                    ++pos;
                return pos;
            }
            if (deepseek && stage == 1)
            {
                while (pos < end && ((points[pos] >= 0x4e00 && points[pos] <= 0x9fa5) || (points[pos] >= 0x3040 && points[pos] <= 0x30ff)))
                    ++pos;
                return pos;
            }
            if (qwen)
            {
                pos = contraction(start, end);
                if (pos != start)
                    return pos;
            }
            if (deepseek && points[start] < 128 && (props[start] & (UnicodePunctuation | UnicodeSymbol)) != 0)
            {
                pos = start + 1;
                while (pos < end && ((points[pos] >= 'A' && points[pos] <= 'Z') || (points[pos] >= 'a' && points[pos] <= 'z')))
                    ++pos;
                if (pos > start + 1)
                    return pos;
            }

            const uint32_t prefix_mask = deepseek ? UnicodeLetter | UnicodePunctuation | UnicodeSymbol : UnicodeLetter | UnicodeNumber;
            const bool prefix = points[start] != '\r' && points[start] != '\n' && (props[start] & prefix_mask) == 0;
            // These scans preserve the alternative order and greedy backtracking
            // of the fixed, validated tokenizer patterns without a regex engine.
            for (size_t alternative = 0; alternative < ((gpt || nemotron) ? 2 : 1); ++alternative)
            {
                for (size_t attempt = 0; attempt < (prefix ? 2 : 1); ++attempt)
                {
                    const size_t begin = start + (prefix && attempt == 0 ? 1 : 0);
                    pos = begin;
                    if (!gpt && !nemotron)
                    {
                        while (pos < end && (props[pos] & (UnicodeLetter | (markless ? 0 : UnicodeMark))) != 0)
                            ++pos;
                    }
                    else
                    {
                        auto upper = [&](size_t i) { return (props[i] & UnicodeMark) != 0 || ((props[i] & UnicodeLetter) != 0 && (props[i] & UnicodeLower) == 0); };
                        auto lower = [&](size_t i) { return (props[i] & UnicodeMark) != 0 || ((props[i] & UnicodeLetter) != 0 && (props[i] & UnicodeUpper) == 0); };
                        while (pos < end && upper(pos))
                            ++pos;
                        if (alternative == 0)
                        {
                            if (pos == end || !lower(pos))
                            {
                                while (pos > begin && !lower(pos - 1))
                                    --pos;
                                if (pos == begin)
                                    continue;
                                --pos;
                            }
                        }
                        else if (pos == begin)
                            continue;
                        while (pos < end && lower(pos))
                            ++pos;
                    }
                    if (pos > begin)
                    {
                        if (gpt)
                            pos = contraction(pos, end);
                        return pos;
                    }
                }
            }

            for (size_t attempt = 0; attempt < (points[start] == ' ' ? 2 : 1); ++attempt)
            {
                const size_t begin = start + (points[start] == ' ' && attempt == 0 ? 1 : 0);
                pos = begin;
                while (pos < end && (deepseek ? (props[pos] & (UnicodePunctuation | UnicodeSymbol)) != 0 : (props[pos] & (UnicodeSpace | UnicodeLetter | UnicodeNumber | (qwen && !markless ? UnicodeMark : 0))) == 0))
                    ++pos;
                if (pos > begin)
                {
                    while (pos < end && (points[pos] == '\r' || points[pos] == '\n' || ((gpt || nemotron) && points[pos] == '/')))
                        ++pos;
                    return pos;
                }
            }
            pos = start;
            size_t newline_end = start;
            while (pos < end && (props[pos] & UnicodeSpace) != 0)
            {
                if (points[pos] == '\r' || points[pos] == '\n')
                    newline_end = pos + 1;
                ++pos;
            }
            if (newline_end != start)
                return newline_end;
            if (pos < end && pos - start > 1)
                return pos - 1;
            return pos;
        };

        const std::pair<size_t, size_t> root{0, points.size()};
        std::span<const std::pair<size_t, size_t>> ranges(&root, 1);
        const size_t stages = deepseek ? 3 : 1;
        for (size_t stage = 0; stage < stages; ++stage)
        {
            const bool final_stage = stage + 1 == stages;
            if (!final_stage)
                scratch.split.clear();
            for (const auto& range : ranges)
            {
                size_t cursor = range.first;
                size_t gap = cursor;
                while (cursor < range.second)
                {
                    const size_t end = match(stage, cursor, range.second);
                    if (end == cursor)
                    {
                        ++cursor;
                        continue;
                    }
                    if (gap < cursor)
                    {
                        if (final_stage)
                            encode_range(gap, cursor);
                        else
                            scratch.split.emplace_back(gap, cursor);
                    }
                    if (final_stage)
                        encode_range(cursor, end);
                    else
                        scratch.split.emplace_back(cursor, end);
                    cursor = end;
                    gap = cursor;
                }
                if (gap < range.second)
                {
                    if (final_stage)
                        encode_range(gap, range.second);
                    else
                        scratch.split.emplace_back(gap, range.second);
                }
            }
            if (!final_stage)
            {
                scratch.ranges.swap(scratch.split);
                ranges = scratch.ranges;
            }
        }
    };

    if (!use_added || (added_token_trie.size() <= 1 && vision_count == 0))
    {
        encode_segment(text);
        return;
    }

    size_t cursor = 0;
    while (cursor < text.size())
    {
        size_t match_start = std::string_view::npos;
        size_t match_end = cursor;
        uint32_t match_id = 0;
        for (size_t start = cursor; start < text.size(); ++start)
        {
            if (vision_count != 0 && !vision_prefix.empty()
                && text.size() - start >= vision_prefix.size() + 1 + vision_suffix.size()
                && text.compare(start, vision_prefix.size(), vision_prefix) == 0)
            {
                size_t p = start + vision_prefix.size();
                if (p < text.size() && text[p] >= '0' && text[p] <= '9')
                {
                    uint64_t val = 0;
                    const size_t digits_start = p;
                    bool leading_zero_invalid = false;
                    while (p < text.size() && text[p] >= '0' && text[p] <= '9')
                    {
                        if (p > digits_start && text[digits_start] == '0')
                        {
                            leading_zero_invalid = true;
                            break;
                        }
                        val = val * 10 + static_cast<uint64_t>(text[p] - '0');
                        if (val >= vision_count)
                            break;
                        ++p;
                    }
                    if (!leading_zero_invalid && val < vision_count && p > digits_start
                        && text.size() - p >= vision_suffix.size()
                        && (vision_suffix.empty() || text.compare(p, vision_suffix.size(), vision_suffix) == 0))
                    {
                        match_start = start;
                        match_end = p + vision_suffix.size();
                        match_id = vision_start_id + static_cast<uint32_t>(val);
                    }
                }
            }
            uint32_t node_index = 0;
            for (size_t position = start; position < text.size(); ++position)
            {
                const auto& edges = added_token_trie[node_index].edges;
                const uint8_t byte = static_cast<uint8_t>(static_cast<unsigned char>(text[position]));
                const auto edge = std::lower_bound(edges.begin(), edges.end(), byte,
                                                   [](const auto& item, uint8_t value) { return item.first < value; });
                if (edge == edges.end() || edge->first != byte)
                    break;
                node_index = edge->second;
                const AddedTokenNode& node = added_token_trie[node_index];
                if (node.terminal)
                {
                    const size_t cand_end = position + 1;
                    if (match_start == std::string_view::npos || start < match_start || cand_end > match_end)
                    {
                        match_start = start;
                        match_end = cand_end;
                        match_id = node.token_id;
                    }
                }
            }
            if (match_start != std::string_view::npos)
                break;
        }
        if (match_start == std::string_view::npos)
        {
            encode_segment(text.substr(cursor));
            break;
        }
        if (match_start > cursor)
            encode_segment(text.substr(cursor, match_start - cursor));
        ids.push_back(static_cast<int32_t>(match_id));
        if (family == Family::Phi && match_id < rstrip.size() && rstrip[match_id] != 0)
        {
            while (match_end < text.size())
            {
                const char next = text[match_end];
                if (next == ' ' || next == '\t' || next == '\r' || next == '\n')
                    ++match_end;
                else
                    break;
            }
        }
        cursor = match_end;
    }
}

std::vector<int32_t> Tokenizer::encode_chat(std::string_view messages_json,
                                            bool enable_thinking,
                                            std::string_view reasoning_effort,
                                            bool preserve_thinking) const
{
    if (index.empty())
        throw std::runtime_error("tokenizer is not loaded");
    EncodeScratch scratch;
    struct Message
    {
        std::string role;
        std::string content;
        std::string reasoning;
        bool reasoning_is_string = false;
        std::string_view text{};
    };
    std::vector<Message> messages;
    size_t position = skip_space(messages_json, 0);
    if (position >= messages_json.size() || messages_json[position++] != '[')
        throw std::invalid_argument("messages must be a JSON array");
    for (;;)
    {
        position = skip_space(messages_json, position);
        if (position >= messages_json.size())
            throw std::invalid_argument("invalid messages array");
        if (messages_json[position] == ']')
        {
            ++position;
            if (skip_space(messages_json, position) != messages_json.size())
                throw std::invalid_argument("trailing data after messages array");
            break;
        }
        if (messages_json[position++] != '{')
            throw std::invalid_argument("each message must be an object");
        Message message;
        bool has_role = false;
        bool has_content = false;
        bool has_reasoning = false;
        for (;;)
        {
            position = skip_space(messages_json, position);
            if (position >= messages_json.size())
                throw std::invalid_argument("invalid message object");
            if (messages_json[position] == '}')
            {
                ++position;
                break;
            }
            std::string key;
            if (!parse_json_string(messages_json, position, &key))
                throw std::invalid_argument("invalid message member name");
            position = skip_space(messages_json, position);
            if (position >= messages_json.size() || messages_json[position++] != ':')
                throw std::invalid_argument("invalid message member");
            position = skip_space(messages_json, position);
            const bool reasoning_field = (family == Family::Qwen3 || family == Family::Qwen38 || family == Family::Qwen4
                                          || family == Family::Ling)
                                         && (key == "reasoning_content" || (family == Family::Qwen4 && key == "reasoning"));
            if (key != "role" && key != "content" && !reasoning_field)
                throw std::invalid_argument("message fields are limited to role and content strings");
            if (position >= messages_json.size())
                throw std::invalid_argument("invalid message member");
            if (!reasoning_field && messages_json[position] != '"')
                throw std::invalid_argument("message role and content must be strings");
            const bool value_is_string = messages_json[position] == '"';
            std::string value;
            if (messages_json[position] == '"' ? !parse_json_string(messages_json, position, &value)
                                               : !parse_json_value(messages_json, position))
                throw std::invalid_argument("invalid message string");
            if (key == "role")
            {
                if (has_role)
                    throw std::invalid_argument("duplicate message role");
                has_role = true;
                message.role = std::move(value);
            }
            else if (key == "content")
            {
                if (has_content)
                    throw std::invalid_argument("duplicate message content");
                has_content = true;
                message.content = std::move(value);
            }
            else
            {
                if (key == "reasoning_content")
                {
                    if (has_reasoning)
                        throw std::invalid_argument("duplicate message reasoning_content");
                    has_reasoning = true;
                    message.reasoning = std::move(value);
                    message.reasoning_is_string = value_is_string;
                }
                else if (!has_reasoning)
                {
                    message.reasoning = std::move(value);
                    message.reasoning_is_string = value_is_string;
                }
            }
            position = skip_space(messages_json, position);
            if (position >= messages_json.size())
                throw std::invalid_argument("invalid message object");
            if (messages_json[position] == '}')
            {
                ++position;
                break;
            }
            if (messages_json[position++] != ',')
                throw std::invalid_argument("invalid message object delimiter");
            position = skip_space(messages_json, position);
            if (position >= messages_json.size() || messages_json[position] == '}')
                throw std::invalid_argument("invalid message object delimiter");
        }
        if (!has_role || !has_content)
            throw std::invalid_argument("each message needs role and content strings");
        messages.push_back(std::move(message));
        position = skip_space(messages_json, position);
        if (position >= messages_json.size())
            throw std::invalid_argument("invalid messages array");
        if (messages_json[position] == ']')
        {
            ++position;
            if (skip_space(messages_json, position) != messages_json.size())
                throw std::invalid_argument("trailing data after messages array");
            break;
        }
        if (messages_json[position++] != ',')
            throw std::invalid_argument("invalid messages array delimiter");
        position = skip_space(messages_json, position);
        if (position >= messages_json.size() || messages_json[position] == ']')
            throw std::invalid_argument("invalid messages array delimiter");
    }

    if (family == Family::Gemma4)
    {
        if (messages.empty())
            throw std::invalid_argument("Gemma4 chat requires at least one message");
        std::string prompt = "<bos>";
        const auto append_turn = [&](std::string_view role, std::string_view content) {
            prompt += "<|turn>";
            prompt += role;
            prompt += '\n';
            prompt += content;
            // Gemma4 templates terminate a turn with the turn-end token followed
            // by a newline before the next <|turn>.
            prompt += "<turn|>\n";
        };
        const auto role_name = [](const std::string& role) -> std::string {
            if (role == "assistant")
                return "model";
            if (role == "user" || role == "system" || role == "tool")
                return role;
            throw std::invalid_argument("unsupported Gemma4 message role: " + role);
        };
        bool has_system = false;
        std::string system_content;
        for (const Message& message : messages)
        {
            if (role_name(message.role) == "system")
            {
                if (has_system)
                    throw std::invalid_argument("Gemma4 chat supports one system message");
                has_system = true;
                system_content = message.content;
            }
        }
        // Gemma4 opens a system turn only for an explicit system message or when
        // thinking is enabled; the <|think|> token at its start selects the mode.
        if (enable_thinking || has_system)
        {
            std::string content;
            if (enable_thinking)
                content += "<|think|>\n";
            content += system_content;
            append_turn("system", content);
        }
        for (const Message& message : messages)
        {
            const std::string role = role_name(message.role);
            if (role == "system")
                continue;
            append_turn(role, message.content);
        }
        prompt += "<|turn>model\n";
        if (!enable_thinking && gemma4_empty_thought_channel)
        {
            // The larger Gemma4 variants pre-fill an empty thought channel so a
            // disabled thinking mode does not leak a ghost thought block.
            prompt += "<|channel>thought\n<channel|>";
        }
        std::vector<int32_t> ids;
        encode_impl(prompt, true, scratch, ids);
        return ids;
    }

    if (family == Family::GptOss)
    {
        if (messages.empty())
            throw std::invalid_argument("GPT-OSS chat requires at least one message");
        std::vector<int32_t> prompt;
        const auto append_raw = [&](std::string_view text) {
            encode_impl(text, false, scratch, prompt);
        };
        const auto append_message = [&](std::string_view role, std::string_view content, std::string_view channel = {}) {
            prompt.push_back(200006);
            append_raw(role);
            if (!channel.empty())
            {
                prompt.push_back(200005);
                append_raw(channel);
            }
            prompt.push_back(200008);
            append_raw(content);
            prompt.push_back(200007);
        };
        const std::time_t now = std::time(nullptr);
        std::tm local_date{};
#if defined(_WIN32)
        const bool valid_date = localtime_s(&local_date, &now) == 0;
#else
        const bool valid_date = localtime_r(&now, &local_date) != nullptr;
#endif
        char date[11];
        if (!valid_date || std::strftime(date, sizeof(date), "%Y-%m-%d", &local_date) == 0)
            throw std::runtime_error("cannot format the GPT-OSS chat date");
        // Match the model's inference template: the default system is always
        // present, and caller instructions belong to the developer message.
        append_message("system", std::string("You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: ")
                                     + date + "\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.");
        for (size_t index = 0; index < messages.size(); ++index)
        {
            const Message& message = messages[index];
            std::string role = message.role;
            for (char& character : role)
            {
                if (character >= 'A' && character <= 'Z')
                    character = static_cast<char>(character - 'A' + 'a');
            }
            if (role == "tool")
                throw std::invalid_argument("Tools should have a name!");
            if (role != "system" && role != "developer" && role != "user" && role != "assistant")
                throw std::invalid_argument("Unknown Harmony role");
            if (role == "system" || role == "developer")
            {
                if (index != 0)
                    throw std::invalid_argument("GPT-OSS instructions must precede the conversation");
                if (!message.content.empty())
                    append_message("developer", "# Instructions\n\n" + message.content + "\n\n");
                continue;
            }
            if (role == "assistant"
                && (message.content.find("<|channel|>analysis<|message|>") != std::string::npos
                    || message.content.find("<|channel|>final<|message|>") != std::string::npos))
                throw std::invalid_argument("GPT-OSS assistant content must not contain channel headers");
            append_message(role, message.content, role == "assistant" ? "final" : "");
        }
        prompt.push_back(200006);
        append_raw("assistant");
        return prompt;
    }

    if (family == Family::DeepSeekV4)
    {
        size_t count = 0;
        for (size_t i = 0; i < messages.size(); ++i)
        {
            Message& message = messages[i];
            if (message.role != "system" && message.role != "developer" && message.role != "user" && message.role != "assistant" && message.role != "tool")
                throw std::invalid_argument("Unknown DeepSeek-V4 role");
            if (message.role == "tool")
            {
                if (count != 0 && messages[count - 1].role == "user")
                {
                    std::string& content = messages[count - 1].content;
                    content.append("\n\n<tool_result>");
                    content.append(message.content);
                    content.append("</tool_result>");
                    continue;
                }
                message.role = "user";
                message.content.insert(0, "<tool_result>");
                message.content.append("</tool_result>");
            }
            else if (message.role == "user" && count != 0 && messages[count - 1].role == "user")
            {
                std::string& content = messages[count - 1].content;
                content.append("\n\n");
                content.append(message.content);
                continue;
            }
            if (count != i)
                messages[count] = std::move(message);
            ++count;
        }
        messages.resize(count);
        int32_t last_user_index = -1;
        for (size_t i = 0; i < messages.size(); ++i)
        {
            if (messages[i].role == "user")
                last_user_index = static_cast<int32_t>(i);
        }
        const bool thinking = enable_thinking;
        if (thinking && last_user_index >= 0)
        {
            count = 0;
            for (size_t i = 0; i < messages.size(); ++i)
            {
                if (messages[i].role == "developer" && static_cast<int32_t>(i) < last_user_index)
                    continue;
                if (count != i)
                    messages[count] = std::move(messages[i]);
                ++count;
            }
            messages.resize(count);
            last_user_index = -1;
            for (size_t i = 0; i < messages.size(); ++i)
            {
                if (messages[i].role == "user")
                    last_user_index = static_cast<int32_t>(i);
            }
        }

        std::string prompt = "<｜begin▁of▁sentence｜>";
        for (size_t i = 0; i < messages.size(); ++i)
        {
            const Message& message = messages[i];
            if (message.role == "system")
                prompt += message.content;
            else if (message.role == "developer")
            {
                if (message.content.empty())
                    throw std::invalid_argument("Invalid message for role developer");
                prompt += "<｜User｜>";
                prompt += message.content;
            }
            else if (message.role == "user")
            {
                prompt += "<｜User｜>";
                prompt += message.content;
            }
            else if (message.role == "assistant")
            {
                if (thinking && static_cast<int32_t>(i) > last_user_index)
                    prompt += "</think>";
                prompt += message.content;
                prompt += "<｜end▁of▁sentence｜>";
            }
            const bool next_is_assistant = i + 1 < messages.size() && messages[i + 1].role == "assistant";
            if (i + 1 < messages.size() && !next_is_assistant)
                continue;
            if (message.role == "user" || message.role == "developer")
            {
                prompt += "<｜Assistant｜>";
                if (thinking && static_cast<int32_t>(i) >= last_user_index)
                    prompt += "<think>";
                else
                    prompt += "</think>";
            }
        }
        std::vector<int32_t> ids;
        encode_impl(prompt, true, scratch, ids);
        return ids;
    }

    if (family == Family::Ling)
    {
        if (messages.empty())
            throw std::invalid_argument("No messages provided.");
        const char* thinking = enable_thinking ? "on" : "off";
        std::string prompt = "<role>SYSTEM</role>";
        const bool has_system = messages.front().role == "system" || messages.front().role == "developer";
        if (has_system)
        {
            const std::string& content = messages.front().content;
            prompt += content;
            if (content.find("detailed thinking on") == std::string::npos
                && content.find("detailed thinking off") == std::string::npos)
            {
                prompt += "\n";
                prompt += "detailed thinking ";
                prompt += thinking;
            }
            prompt += "<|role_end|>";
        }
        else
        {
            prompt += "detailed thinking ";
            prompt += thinking;
            prompt += "<|role_end|>";
        }
        const auto trim_newlines = [](std::string& text) {
            const size_t begin = text.find_first_not_of('\n');
            if (begin == std::string::npos)
                text.clear();
            else
                text.erase(0, begin);
            const size_t end = text.find_last_not_of('\n');
            if (end != std::string::npos)
                text.erase(end + 1);
        };
        for (size_t index = 0; index < messages.size(); ++index)
        {
            const Message& message = messages[index];
            if (message.role == "user")
            {
                prompt += "<role>HUMAN</role>";
                prompt += message.content;
                prompt += "<|role_end|>";
            }
            else if (message.role == "system" || message.role == "developer")
            {
                if (index == 0)
                    continue;
                prompt += "<role>SYSTEM</role>";
                prompt += message.content;
                prompt += "<|role_end|>";
            }
            else if (message.role == "tool")
            {
                prompt += "<role>OBSERVATION</role>\n<tool_response>\n";
                prompt += message.content;
                prompt += "\n</tool_response><|role_end|>";
            }
            else if (message.role == "assistant")
            {
                std::string reasoning = message.reasoning;
                std::string content = message.content;
                if (reasoning.empty() && content.find("</think>") != std::string::npos)
                {
                    const size_t close = content.find("</think>");
                    reasoning = content.substr(0, close);
                    const size_t open = reasoning.rfind("<think>");
                    if (open != std::string::npos)
                        reasoning.erase(0, open + 7);
                    content.erase(0, close + 8);
                }
                trim_newlines(reasoning);
                if (!content.empty() && content.front() == '\n')
                    content.erase(0, 1);
                prompt += "<role>ASSISTANT</role>\n<think>";
                prompt += reasoning;
                prompt += "</think>";
                prompt += content;
                prompt += "<|role_end|>";
            }
            else
                throw std::invalid_argument("Unknown Ling role");
        }
        prompt += "<role>ASSISTANT</role>";
        prompt += enable_thinking ? "\n<think>" : "\n<think></think>";
        std::vector<int32_t> ids;
        encode_impl(prompt, true, scratch, ids);
        return ids;
    }

    if (family == Family::Phi)
    {
        if (messages.empty())
            throw std::invalid_argument("No messages provided.");
        std::string prompt;
        for (const Message& message : messages)
        {
            if (message.role != "system" && message.role != "developer" && message.role != "user" && message.role != "assistant")
                throw std::invalid_argument("Unknown PhiMoE role");
            const std::string role = message.role == "developer" ? "system" : message.role;
            prompt += "<|" + role + "|>\n";
            prompt += message.content;
            prompt += "<|end|>\n";
        }
        prompt += "<|assistant|>\n";
        std::vector<int32_t> ids;
        encode_impl(prompt, true, scratch, ids);
        return ids;
    }

    if (family == Family::NemotronH)
    {
        if (messages.empty())
            throw std::invalid_argument("No messages provided.");
        std::string prompt = "<|im_start|>system\n";
        size_t start_index = 0;
        if (messages.front().role == "system" || messages.front().role == "developer")
        {
            prompt += messages.front().content;
            start_index = 1;
        }
        prompt += "<|im_end|>\n";
        for (size_t i = start_index; i < messages.size(); ++i)
        {
            const Message& message = messages[i];
            if (message.role != "user" && message.role != "assistant" && message.role != "tool")
                throw std::invalid_argument("Unexpected message role.");
            prompt += "<|im_start|>";
            prompt += message.role;
            prompt += '\n';
            prompt += message.content;
            prompt += "<|im_end|>\n";
        }
        prompt += "<|im_start|>assistant\n";
        prompt += enable_thinking ? "<think>\n" : "<think></think>";
        std::vector<int32_t> ids;
        encode_impl(prompt, true, scratch, ids);
        return ids;
    }

    auto trim = [](std::string_view text) {
        size_t begin = text.size();
        size_t end = 0;
        for (size_t offset = 0; offset < text.size();)
        {
            const size_t start = offset;
            const uint32_t cp = read_utf8(text, offset);
            if ((unicode_props(cp) & UnicodeSpace) == 0 && !(cp >= 0x1c && cp <= 0x1f))
            {
                begin = std::min(begin, start);
                end = offset;
            }
        }
        return end == 0 ? std::string_view() : text.substr(begin, end - begin);
    };

    if (family == Family::Qwen4)
    {
        if (!reasoning_effort.empty()
            && reasoning_effort != "xhigh" && reasoning_effort != "high"
            && reasoning_effort != "low" && reasoning_effort != "off")
            throw std::invalid_argument("Unexpected reasoning effort " + std::string(reasoning_effort)
                                        + ". Supported efforts are xhigh, high, low and off.");
        std::string_view effort;
        if (reasoning_effort.empty())
            effort = enable_thinking ? "high" : "off";
        else
        {
            if (enable_thinking && reasoning_effort == "off")
                throw std::invalid_argument("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
            if (!enable_thinking && reasoning_effort != "off")
                throw std::invalid_argument("Conflicting thinking settings: enable_thinking=false with reasoning_effort="
                                            + std::string(reasoning_effort) + ".");
            effort = reasoning_effort;
        }

        auto find_added = [&](std::string_view token) -> int32_t {
            if (added_token_trie.empty() || token.empty())
                throw std::runtime_error("missing Qwen4 control token");
            uint32_t node_index = 0;
            for (const char ch : token)
            {
                const uint8_t byte = static_cast<uint8_t>(static_cast<unsigned char>(ch));
                const auto& edges = added_token_trie[node_index].edges;
                const auto edge = std::lower_bound(edges.begin(), edges.end(), byte,
                                                   [](const auto& item, uint8_t value) { return item.first < value; });
                if (edge == edges.end() || edge->first != byte)
                    throw std::runtime_error("missing Qwen4 control token: " + std::string(token));
                node_index = edge->second;
            }
            if (!added_token_trie[node_index].terminal)
                throw std::runtime_error("missing Qwen4 control token: " + std::string(token));
            return static_cast<int32_t>(added_token_trie[node_index].token_id);
        };

        const int32_t im_start_id = find_added("<|im_start|>");
        const int32_t im_end_id = find_added("<|im_end|>");
        const int32_t think_start_id = find_added("<think>");
        const int32_t think_end_id = find_added("</think>");

        std::vector<int32_t> ids;
        auto append_text = [&](std::string_view chunk) {
            encode_impl(chunk, false, scratch, ids);
        };
        auto encode_qwen4_data = [&](std::string_view data) {
            if (data.empty())
                return;
            size_t cursor = 0;
            while (cursor < data.size())
            {
                size_t match_start = std::string_view::npos;
                size_t match_end = cursor;
                uint32_t match_id = 0;
                for (size_t start = cursor; start < data.size(); ++start)
                {
                    uint32_t node_index = 0;
                    for (size_t position = start; position < data.size(); ++position)
                    {
                        const auto& edges = added_token_trie[node_index].edges;
                        const uint8_t byte = static_cast<uint8_t>(static_cast<unsigned char>(data[position]));
                        const auto edge = std::lower_bound(edges.begin(), edges.end(), byte,
                                                           [](const auto& item, uint8_t value) { return item.first < value; });
                        if (edge == edges.end() || edge->first != byte)
                            break;
                        node_index = edge->second;
                        const AddedTokenNode& node = added_token_trie[node_index];
                        if (node.terminal)
                        {
                            const std::string_view candidate = data.substr(start, position + 1 - start);
                            if (!is_qwen4_media_special(candidate))
                                continue;
                            const size_t cand_end = position + 1;
                            if (match_start == std::string_view::npos || start < match_start || cand_end > match_end)
                            {
                                match_start = start;
                                match_end = cand_end;
                                match_id = node.token_id;
                            }
                        }
                    }
                    if (match_start != std::string_view::npos)
                        break;
                }
                if (match_start == std::string_view::npos)
                {
                    append_text(data.substr(cursor));
                    break;
                }
                if (match_start > cursor)
                    append_text(data.substr(cursor, match_start - cursor));
                ids.push_back(static_cast<int32_t>(match_id));
                cursor = match_end;
            }
        };

        ids.push_back(im_start_id);
        append_text("system\nReasoning effort is set to " + std::string(effort) + ".");
        ids.push_back(im_end_id);
        append_text("\n");

        int32_t last_user = -1;
        if (!preserve_thinking)
        {
            for (size_t i = 0; i < messages.size(); ++i)
            {
                if (messages[i].role == "user")
                    last_user = static_cast<int32_t>(i);
            }
        }

        for (size_t i = 0; i < messages.size(); ++i)
        {
            const Message& message = messages[i];
            const std::string_view role = message.role == "developer" ? std::string_view("system")
                                                                      : std::string_view(message.role);
            if (role == "system" || role == "user")
            {
                ids.push_back(im_start_id);
                append_text(std::string(role) + "\n");
                encode_qwen4_data(message.content);
                ids.push_back(im_end_id);
                append_text("\n");
            }
            else if (role == "assistant")
            {
                std::string_view reasoning;
                std::string_view body = message.content;
                if (preserve_thinking || static_cast<int32_t>(i) >= last_user)
                {
                    if (message.reasoning_is_string)
                        reasoning = trim(message.reasoning);
                    else if (!message.reasoning.empty())
                        reasoning = trim(message.reasoning);
                    else
                    {
                        const size_t first_close = body.find("</think>");
                        if (first_close != std::string_view::npos)
                        {
                            reasoning = body.substr(0, first_close);
                            const size_t open = reasoning.rfind("<think>");
                            if (open != std::string_view::npos)
                                reasoning.remove_prefix(open + 7);
                            reasoning = trim(reasoning);
                            body = body.substr(first_close + 8);
                        }
                    }
                }
                body = trim(body);
                ids.push_back(im_start_id);
                append_text("assistant\n");
                ids.push_back(think_start_id);
                encode_qwen4_data(reasoning);
                ids.push_back(think_end_id);
                encode_qwen4_data(body);
                ids.push_back(im_end_id);
                append_text("\n");
            }
            else if (role == "tool")
            {
                ids.push_back(im_start_id);
                append_text("tool\n");
                encode_qwen4_data(message.content);
                append_text("\n");
                ids.push_back(im_end_id);
                append_text("\n");
            }
            else
                throw std::invalid_argument("Unexpected message role " + message.role
                                            + ". Supported roles are system, developer, user, assistant and tool.");
        }

        ids.push_back(im_start_id);
        append_text("assistant\n");
        ids.push_back(think_start_id);
        if (effort == "off")
            ids.push_back(think_end_id);
        return ids;
    }

    if (messages.empty())
        throw std::invalid_argument("No messages provided.");
    // Qwen templates share the message framing, but Qwen3 preserves content
    // whitespace and lets the model generate the opening thinking tag.
    const bool qwen3 = family == Family::Qwen3;
    for (Message& message : messages)
        message.text = qwen3 ? std::string_view(message.content) : trim(message.content);

    static constexpr std::string_view reasoning_instruction = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    std::string prompt;
    size_t leading_system_count = 0;
    if (family == Family::Qwen38)
    {
        const std::string_view instruction = enable_thinking ? reasoning_instruction : std::string_view();
        std::string merged_system;
        std::string_view content;
        if (merge_leading_system_messages)
        {
            for (const Message& message : messages)
            {
                if (message.role != "system" && message.role != "developer")
                    break;
                ++leading_system_count;
                if (!message.text.empty())
                {
                    if (!merged_system.empty())
                        merged_system += '\n';
                    merged_system += message.text;
                }
            }
            content = merged_system;
        }
        else if (messages.front().role == "system")
            content = messages.front().text;
        if (!content.empty())
        {
            prompt += "<|im_start|>system\n";
            if (!instruction.empty())
            {
                prompt += instruction;
                prompt += "\n\n";
            }
            prompt += content;
            prompt += "<|im_end|>\n";
        }
        else if (!instruction.empty())
        {
            prompt += "<|im_start|>system\n";
            prompt += instruction;
            prompt += "<|im_end|>\n";
        }
    }
    else if (!qwen3 && messages.front().role == "system")
    {
        prompt += "<|im_start|>system\n";
        prompt += messages.front().text;
        prompt += "<|im_end|>\n";
    }

    int32_t last_user_index = qwen3 ? static_cast<int32_t>(messages.size() - 1) : -1;
    for (size_t i = 0; i < messages.size(); ++i)
    {
        if (messages[i].role != "user")
            continue;
        const std::string_view content = messages[i].text;
        if (!(content.starts_with("<tool_response>") && content.ends_with("</tool_response>")))
            last_user_index = static_cast<int32_t>(i);
    }
    if (last_user_index < 0 && !merge_leading_system_messages)
        throw std::invalid_argument("No user query found in messages.");

    for (size_t i = leading_system_count; i < messages.size(); ++i)
    {
        const Message& message = messages[i];
        const std::string_view content = message.text;
        if (!qwen3 && (message.role == "system" || (merge_leading_system_messages && message.role == "developer")))
        {
            if (merge_leading_system_messages || i != 0)
                throw std::invalid_argument("System message must be at the beginning.");
        }
        else if (message.role == "user" || (qwen3 && message.role == "system"))
        {
            prompt += "<|im_start|>" + message.role + "\n";
            prompt += content;
            prompt += "<|im_end|>\n";
        }
        else if (message.role == "assistant")
        {
            std::string_view reasoning = qwen3 ? std::string_view(message.reasoning) : trim(message.reasoning);
            std::string_view body = content;
            if (family == Family::Qwen36 || (qwen3 && !message.reasoning_is_string))
            {
                const size_t first_close = body.find("</think>");
                if (first_close != std::string_view::npos)
                {
                    reasoning = body.substr(0, first_close);
                    while (!reasoning.empty() && reasoning.back() == '\n')
                        reasoning.remove_suffix(1);
                    const size_t open = reasoning.rfind("<think>");
                    if (open != std::string_view::npos)
                        reasoning.remove_prefix(open + 7);
                    while (!reasoning.empty() && reasoning.front() == '\n')
                        reasoning.remove_prefix(1);
                    const size_t last_close = body.rfind("</think>");
                    body.remove_prefix(last_close + 8);
                    while (!body.empty() && body.front() == '\n')
                        body.remove_prefix(1);
                    if (!qwen3) reasoning = trim(reasoning);
                }
            }
            prompt += "<|im_start|>assistant\n";
            if (!plain && (family == Family::Qwen38 || (static_cast<int32_t>(i) > last_user_index && (!qwen3 || i + 1 == messages.size() || !reasoning.empty()))))
            {
                if (qwen3)
                {
                    while (!reasoning.empty() && reasoning.front() == '\n')
                        reasoning.remove_prefix(1);
                    while (!reasoning.empty() && reasoning.back() == '\n')
                        reasoning.remove_suffix(1);
                    while (!body.empty() && body.front() == '\n')
                        body.remove_prefix(1);
                }
                prompt += "<think>\n";
                prompt += reasoning;
                prompt += "\n</think>\n\n";
            }
            prompt += body;
            prompt += "<|im_end|>\n";
        }
        else if (message.role == "tool")
        {
            if ((qwen3 && i == 0) || (i > 0 && messages[i - 1].role != "tool"))
                prompt += "<|im_start|>user";
            prompt += "\n<tool_response>\n";
            prompt += content;
            prompt += "\n</tool_response>";
            if ((i + 1 < messages.size() && messages[i + 1].role != "tool") || i + 1 == messages.size())
                prompt += "<|im_end|>\n";
        }
        else if (!qwen3)
            throw std::invalid_argument("Unexpected message role.");
    }

    prompt += "<|im_start|>assistant\n";
    if (!enable_thinking && !plain)
        prompt += "<think>\n\n</think>\n\n";
    else if (!qwen3 && !plain)
        prompt += "<think>\n";
    std::vector<int32_t> ids;
    encode_impl(prompt, true, scratch, ids);
    return ids;
}

std::string Tokenizer::decode(int32_t id, std::string& pending, bool final) const
{
    if (index.empty())
        throw std::runtime_error("tokenizer is not loaded");
    if (vision_count != 0 && id >= static_cast<int32_t>(vision_start_id)
        && static_cast<uint64_t>(id) - vision_start_id < vision_count)
    {
        pending += vision_prefix;
        pending += std::to_string(static_cast<uint32_t>(id) - vision_start_id);
        pending += vision_suffix;
    }
    else if (id >= 0 && static_cast<size_t>(id) < index.size())
    {
        const Entry& entry = index[static_cast<size_t>(id)];
        const bool skip_special = family == Family::Qwen3 || family == Family::Qwen36 || family == Family::Qwen38
                                  || family == Family::Qwen4 || family == Family::Phi || family == Family::Ling;
        if ((entry.flags & Present) != 0
            && (!skip_special || (entry.flags & Special) == 0 || (entry.flags & Visible) != 0)
            && entry.length != 0)
        {
            const char* entry_bytes = reinterpret_cast<const char*>(bytes.data() + entry.offset);
            if (family == Family::Phi || family == Family::Gemma4)
            {
                for (size_t index = 0; index < entry.length;)
                {
                    if (entry.length - index >= 3 && entry_bytes[index] == '\xe2' && entry_bytes[index + 1] == '\x96' && entry_bytes[index + 2] == '\x81')
                    {
                        pending.push_back(' ');
                        index += 3;
                    }
                    else
                        pending.push_back(entry_bytes[index++]);
                }
            }
            else
                pending.append(entry_bytes, entry.length);
        }
    }

    std::string output;
    size_t offset = 0;
    const auto sequence_length = [](uint8_t lead) {
        if (lead >= 0xc2 && lead <= 0xdf)
            return size_t{2};
        if (lead >= 0xe0 && lead <= 0xef)
            return size_t{3};
        if (lead >= 0xf0 && lead <= 0xf4)
            return size_t{4};
        return size_t{0};
    };
    const auto valid_continuation = [](uint8_t lead, size_t index_value, uint8_t value) {
        if ((value & 0xc0) != 0x80)
            return false;
        if (index_value != 1)
            return true;
        return !(lead == 0xe0 && value < 0xa0) && !(lead == 0xed && value >= 0xa0)
               && !(lead == 0xf0 && value < 0x90) && !(lead == 0xf4 && value > 0x8f);
    };
    const auto replacement = [&] { output.append("\xef\xbf\xbd", 3); };
    while (offset < pending.size())
    {
        const uint8_t lead = static_cast<uint8_t>(static_cast<unsigned char>(pending[offset]));
        if (lead <= 0x7f)
        {
            output.push_back(static_cast<char>(lead));
            ++offset;
            continue;
        }
        if ((family == Family::Phi || family == Family::Gemma4) && lead == 0xe2)
        {
            const size_t available = pending.size() - offset;
            if (available < 3)
            {
                if (!final)
                    break;
                replacement();
                offset += available;
                continue;
            }
            const uint8_t second = static_cast<uint8_t>(static_cast<unsigned char>(pending[offset + 1]));
            const uint8_t third = static_cast<uint8_t>(static_cast<unsigned char>(pending[offset + 2]));
            if (second == 0x96 && third == 0x81)
            {
                output.push_back(' ');
                offset += 3;
                continue;
            }
        }
        const size_t need = sequence_length(lead);
        if (need == 0)
        {
            replacement();
            ++offset;
            continue;
        }
        const size_t available = pending.size() - offset;
        const uint8_t second = available > 1
                                   ? static_cast<uint8_t>(static_cast<unsigned char>(pending[offset + 1]))
                                   : 0;
        if (!final && lead == 0xed && available == 2 && second >= 0xa0 && second <= 0xbf)
            break;
        const size_t checked = std::min(need, available);
        size_t valid_prefix = 1;
        while (valid_prefix < checked)
        {
            const uint8_t value = static_cast<uint8_t>(static_cast<unsigned char>(pending[offset + valid_prefix]));
            if (!valid_continuation(lead, valid_prefix, value))
                break;
            ++valid_prefix;
        }
        if (valid_prefix < checked)
        {
            replacement();
            offset += valid_prefix;
            continue;
        }
        if (available < need)
        {
            if (!final)
                break;
            replacement();
            offset += available;
            continue;
        }
        output.append(pending, offset, need);
        offset += need;
    }
    if (offset != 0)
        pending.erase(0, offset);
    return output;
}

} // namespace moe
} // namespace ncnn
