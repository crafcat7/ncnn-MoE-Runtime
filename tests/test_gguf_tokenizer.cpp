#include "models/tokenizer.h"

#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

static void check(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

// Pinned canonical templates keep these metadata-only fixtures independent of
// source-tree assets, external model packages, and Python tokenizer libraries.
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

// Exact Unsloth Qwen3.8 revision exported by the supported GGUF package.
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

static void append_unsigned(std::vector<uint8_t>& bytes, uint64_t value, size_t width)
{
    for (size_t index = 0; index < width; ++index)
        bytes.push_back(static_cast<uint8_t>(value >> (index * 8)));
}

static void append_string(std::vector<uint8_t>& bytes, StringView value)
{
    append_unsigned(bytes, value.size(), 8);
    bytes.insert(bytes.end(), value.begin(), value.end());
}

static std::string utf8(uint32_t point)
{
    if (point < 128)
        return std::string(1, static_cast<char>(point));
    return {static_cast<char>(0xc0 | (point >> 6)), static_cast<char>(0x80 | (point & 63))};
}

struct Fixture
{
    std::string architecture;
    std::string pre;
    std::string chat;
    std::vector<std::string> tokens;
    std::vector<uint32_t> types;
    std::vector<std::string> merges = {"f o", "fo o", "1 2", "12 3"};
    uint32_t base = 0;
    uint32_t first_byte = 0;
    uint32_t bos = 0;
    uint32_t eos = 0;
    uint32_t padding = 0;
    bool has_bos = true;
    bool has_padding = false;
    bool add_bos = false;

    uint32_t byte_id(uint8_t byte) const
    {
        return first_byte + byte;
    }

    uint32_t word_id() const
    {
        return first_byte + 256;
    }
};

static Fixture fixture(const std::string& architecture, bool qwen38 = false, bool dense_template = false)
{
    Fixture result;
    result.architecture = architecture;
    const bool deepseek = architecture == "deepseek4";
    const bool gpt = architecture == "gpt-oss";
    result.pre = deepseek ? "joyai-llm" : gpt ? "gpt-4o"
                                              : "qwen35";
    result.base = deepseek ? 128000 : gpt ? 199998
                                          : 248044;
    result.tokens.resize(deepseek ? 129280 : gpt ? 201088
                                                 : 248320);
    result.types.resize(result.tokens.size(), 1);
    result.first_byte = deepseek ? 3 : 0;
    result.bos = deepseek ? 0 : gpt ? 199998
                                    : 248044;
    result.eos = deepseek ? 1 : gpt ? 200002
                                    : 248046;
    result.has_bos = deepseek || gpt;
    result.chat = "This arbitrary Jinja is not evaluated by the fixed native formatter.";
    for (uint32_t id = 0; id < result.tokens.size(); ++id)
        result.tokens[id] = "fixture" + std::to_string(id);
    uint32_t next_symbol = 256;
    for (uint32_t byte = 0; byte < 256; ++byte)
    {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172)
                             || (byte >= 174 && byte <= 255);
        result.tokens[result.first_byte + byte] = utf8(visible ? byte : next_symbol++);
    }
    size_t offset = 0;
    static const char* const words[] = {"fo", "foo", "12", "123", "zz"};
    for (const char* token : words)
        result.tokens[result.word_id() + offset++] = token;
    if (deepseek)
    {
        for (uint32_t id = result.base; id < result.tokens.size(); ++id)
        {
            result.tokens[id] = "<|fixture_" + std::to_string(id) + "|>";
            result.types[id] = 3;
        }
        for (const auto& item : std::vector<std::pair<uint32_t, std::string>>{
                 {0, "<｜begin▁of▁sentence｜>"},
                 {1, "<｜end▁of▁sentence｜>"},
                 {2, "<｜▁pad▁｜>"},
                 {128803, "<｜User｜>"},
                 {128804, "<｜Assistant｜>"},
                 {128821, "<think>"},
                 {128822, "</think>"},
                 {128825, "｜DSML｜"},
                 {128828, "<｜latest_reminder｜>"},
                 {129279, "<｜image｜>"}})
        {
            result.tokens[item.first] = item.second;
            // Also cover exporters that describe BOS/EOS/PAD as USER_DEFINED.
            result.types[item.first] = item.first < 3 || item.first == 128821 || item.first == 128822 ? 4 : 3;
        }
    }
    else
    {
        const std::vector<std::string> added = gpt ? std::vector<std::string>{
                                                         "<|startoftext|>", "<|endoftext|>", "<|reserved_200000|>", "<|reserved_200001|>", "<|return|>",
                                                         "<|constrain|>", "<|reserved_200004|>", "<|channel|>", "<|start|>", "<|end|>", "<|message|>",
                                                         "<|reserved_200009|>", "<|reserved_200010|>", "<|reserved_200011|>", "<|call|>",
                                                         "<|reserved_200013|>", "<|reserved_200014|>", "<|reserved_200015|>", "<|reserved_200016|>",
                                                         "<|reserved_200017|>", "<|endofprompt|>"}
                                                   : std::vector<std::string>{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>", "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"};
        for (uint32_t id = result.base; id < result.tokens.size(); ++id)
        {
            result.tokens[id] = "[PAD" + std::to_string(id) + "]";
            result.types[id] = 5;
        }
        for (uint32_t offset = 0; offset < added.size(); ++offset)
        {
            result.tokens[result.base + offset] = added[offset];
            // The GGUF exporter can promote <|fim_*|> from USER_DEFINED to
            // CONTROL. This must not change native HF-compatible visibility.
            result.types[result.base + offset] = 3;
        }
        if (!gpt)
        {
            result.chat = qwen38 ? qwen38_template : qwen36_template;
            if (dense_template)
            {
                for (const auto& change : std::vector<std::pair<std::string, std::string>>{
                         {"(preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index)", "loop.index0 > ns.last_query_index"},
                         {"args_value | string if args_value is string else args_value | tojson | safe", "args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string"},
                         {"enable_thinking is defined and enable_thinking is false", "enable_thinking is defined and enable_thinking is true"}})
                {
                    const size_t position = result.chat.find(change.first);
                    check(position != std::string::npos, "pinned dense Qwen template change is absent");
                    result.chat.replace(position, change.first.size(), change.second);
                }
                // Qwen3.5 opens the thinking block by default, so the two
                // generation-prompt bodies are swapped as well.
                const size_t condition = result.chat.rfind("{%- if enable_thinking is defined and enable_thinking is true %}");
                const size_t first = condition == std::string::npos ? std::string::npos : result.chat.find("{{- '", condition);
                const size_t second = first == std::string::npos ? std::string::npos : result.chat.find("{{- '", first + 1);
                check(first != std::string::npos && second != std::string::npos, "pinned dense Qwen template bodies are absent");
                const size_t first_end = result.chat.find("' }}", first) + sizeof("' }}") - 1;
                const size_t second_end = result.chat.find("' }}", second) + sizeof("' }}") - 1;
                const std::string first_body = result.chat.substr(first, first_end - first);
                const std::string second_body = result.chat.substr(second, second_end - second);
                result.chat.replace(second, second_body.size(), first_body);
                result.chat.replace(first, first_body.size(), second_body);
            }
        }
    }
    return result;
}

static void write_fixture(const FilePath& path, const Fixture& value)
{
    std::vector<uint8_t> bytes{'G', 'G', 'U', 'F'};
    append_unsigned(bytes, 3, 4);
    append_unsigned(bytes, 0, 8);
    append_unsigned(bytes, 9 + (value.has_bos ? 1 : 0) + (value.has_padding ? 1 : 0), 8);
    const auto string_metadata = [&](StringView key, StringView text) {
        append_string(bytes, key);
        append_unsigned(bytes, 8, 4);
        append_string(bytes, text);
    };
    const auto integer_metadata = [&](StringView key, uint32_t number) {
        append_string(bytes, key);
        append_unsigned(bytes, 4, 4);
        append_unsigned(bytes, number, 4);
    };
    string_metadata("general.architecture", value.architecture);
    string_metadata("tokenizer.ggml.model", "gpt2");
    string_metadata("tokenizer.ggml.pre", value.pre);
    string_metadata("tokenizer.chat_template", value.chat);
    integer_metadata("tokenizer.ggml.eos_token_id", value.eos);
    if (value.has_bos)
        integer_metadata("tokenizer.ggml.bos_token_id", value.bos);
    if (value.has_padding)
        integer_metadata("tokenizer.ggml.padding_token_id", value.padding);
    append_string(bytes, "tokenizer.ggml.add_bos_token");
    append_unsigned(bytes, 7, 4);
    bytes.push_back(static_cast<uint8_t>(value.add_bos));
    const auto string_array = [&](StringView key, const std::vector<std::string>& entries) {
        append_string(bytes, key);
        append_unsigned(bytes, 9, 4);
        append_unsigned(bytes, 8, 4);
        append_unsigned(bytes, entries.size(), 8);
        for (const auto& entry : entries)
            append_string(bytes, entry);
    };
    string_array("tokenizer.ggml.tokens", value.tokens);
    string_array("tokenizer.ggml.merges", value.merges);
    append_string(bytes, "tokenizer.ggml.token_type");
    append_unsigned(bytes, 9, 4);
    append_unsigned(bytes, 4, 4);
    append_unsigned(bytes, value.types.size(), 8);
    for (uint32_t type : value.types)
        append_unsigned(bytes, type, 4);
    bytes.resize(bytes.size() + (32 - bytes.size() % 32) % 32);
    std::ofstream stream = fs_open_ofstream(path, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    check(static_cast<bool>(stream), "failed to write tokenizer GGUF fixture");
}

static std::string decode(const Tokenizer& tokenizer, const std::vector<int32_t>& ids)
{
    std::string pending;
    std::string output;
    for (size_t index = 0; index < ids.size(); ++index)
        output += tokenizer.decode(ids[index], pending, index + 1 == ids.size());
    output += tokenizer.decode(-1, pending, true);
    check(pending.empty(), "decoded UTF-8 remained buffered");
    return output;
}

static void check_profile(const FilePath& root, Fixture value, bool qwen38 = false)
{
    const auto path = root / (value.architecture + (qwen38 ? "38" : "") + ".gguf");
    write_fixture(path, value);
    Tokenizer tokenizer;
    check(tokenizer.load(path.string(), value.tokens.size()), value.architecture + ": GGUF tokenizer load failed");
    const bool deepseek = value.architecture == "deepseek4";
    const bool gpt = value.architecture == "gpt-oss";
    const bool qwen = !deepseek && !gpt;
    check(tokenizer.encode("foo") == std::vector<int32_t>{static_cast<int32_t>(value.word_id() + 1)}, "BPE merge order changed");
    const std::string text = "CPU 中文 café 😀 1234\n";
    check(decode(tokenizer, tokenizer.encode(text)) == text, "ByteLevel UTF-8 round trip changed");
    const std::string decomposed = "cafe\xcc\x81";
    check(decode(tokenizer, tokenizer.encode(decomposed)) == (qwen ? "café" : decomposed), "family NFC behavior changed");
    const auto zz = tokenizer.encode("zz");
    check(zz == (gpt ? std::vector<int32_t>{static_cast<int32_t>(value.word_id() + 4)} : std::vector<int32_t>{static_cast<int32_t>(value.byte_id('z')), static_cast<int32_t>(value.byte_id('z'))}),
          "family ignore_merges behavior changed");
    const auto digits = tokenizer.encode("123");
    check(digits == (qwen ? std::vector<int32_t>{static_cast<int32_t>(value.byte_id('1')), static_cast<int32_t>(value.byte_id('2')), static_cast<int32_t>(value.byte_id('3'))} : std::vector<int32_t>{static_cast<int32_t>(value.word_id() + 3)}),
          "family numeric pre-tokenization changed");
    std::string pending;
    check(tokenizer.decode(static_cast<int32_t>(value.byte_id(0xf0)), pending).empty() && pending.size() == 1,
          "UTF-8 prefix was emitted prematurely");
    check(tokenizer.decode(static_cast<int32_t>(value.byte_id(0x9f)), pending).empty() && pending.size() == 2,
          "UTF-8 partial sequence was emitted prematurely");
    check(tokenizer.decode(static_cast<int32_t>(value.byte_id(0x98)), pending).empty() && pending.size() == 3,
          "UTF-8 partial sequence was emitted prematurely");
    check(tokenizer.decode(static_cast<int32_t>(value.byte_id(0x80)), pending, true) == "😀" && pending.empty(),
          "incremental UTF-8 decoding changed");
    if (gpt)
    {
        check(tokenizer.stop_tokens() == std::vector<int32_t>({200002, 200012}), "Harmony stop tokens changed");
        check(tokenizer.encode("<|reserved_200018|><|reserved_201088|>") == std::vector<int32_t>({200018, 201088}),
              "Harmony reserved overlay is absent");
        check(decode(tokenizer, {200018, 201088}) == "<|reserved_200018|><|reserved_201088|>", "Harmony reserved decode changed");
        check(tokenizer.encode("<|endofprompt|>") != std::vector<int32_t>{200018}, "replaced Harmony alias remains active");
        std::vector<int32_t> expected{200006};
        const auto append = [&](StringView raw) {
            const auto ids = tokenizer.encode(raw);
            expected.insert(expected.end(), ids.begin(), ids.end());
        };
        append("user");
        expected.push_back(200008);
        append("hi");
        expected.insert(expected.end(), {200007, 200006});
        append("assistant");
        const auto chat = tokenizer.encode_chat(R"([{"role":"user","content":"hi"}])", false);
        const std::string rendered = decode(tokenizer, chat);
        check(chat.size() > expected.size()
                  && std::equal(expected.rbegin(), expected.rend(), chat.rbegin())
                  && rendered.compare(0, sizeof("<|start|>system<|message|>You are ChatGPT,") - 1,
                                      "<|start|>system<|message|>You are ChatGPT,")
                         == 0
                  && rendered.find("\nCurrent date: ") != std::string::npos
                  && rendered.find("\n\nReasoning: medium\n\n# Valid channels:") != std::string::npos,
              "Harmony chat omitted its default system or changed user boundaries");
        const std::string history = decode(tokenizer, tokenizer.encode_chat(R"([{"role":"system","content":"Be concise."},{"role":"assistant","content":"Hello"},{"role":"user","content":"hi"}])", true));
        check(history.find("<|start|>developer<|message|># Instructions\n\nBe concise.\n\n<|end|>") != std::string::npos
                  && history.find("<|start|>assistant<|channel|>final<|message|>Hello<|end|>") != std::string::npos,
              "Harmony chat lost developer instructions or the final answer channel");
        const auto text_ids = tokenizer.encode(text);
        for (uint32_t padding : {200000u, 199999u, 200017u})
        {
            value.has_padding = true;
            value.padding = padding;
            write_fixture(path, value);
            check(tokenizer.load(path.string(), value.tokens.size()) == (padding != 200000),
                  "GPT-OSS padding admission changed: " + std::to_string(padding));
            check(tokenizer.encode(text) == text_ids, "GPT-OSS padding changed text encoding");
            check(tokenizer.encode_chat(R"([{"role":"user","content":"hi"}])", false) == chat,
                  "GPT-OSS padding changed chat encoding");
            check(tokenizer.stop_tokens() == std::vector<int32_t>({200002, 200012}),
                  "GPT-OSS padding changed Harmony stop tokens");
        }
    }
    else if (deepseek)
    {
        check(tokenizer.stop_tokens() == std::vector<int32_t>{1}, "DeepSeek stop tokens changed");
        check(decode(tokenizer, {1}) == "<｜end▁of▁sentence｜>", "DeepSeek raw EOS visibility differs from HF");
        check(tokenizer.encode("<think></think>") == std::vector<int32_t>({128821, 128822}), "DeepSeek think tokens changed");
        check(tokenizer.encode_chat(R"([{"role":"user","content":"hi"}])", true)
                  == tokenizer.encode("<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜><think>"),
              "DeepSeek chat formatter changed");
        check(tokenizer.encode_chat(R"([{"role":"tool","content":"result"}])", true)
                  == tokenizer.encode("<｜begin▁of▁sentence｜><｜User｜><tool_result>result</tool_result><｜Assistant｜><think>"),
              "DeepSeek standalone tool formatting changed");
        check(tokenizer.encode_chat(R"([{"role":"user","content":"first"},{"role":"tool","content":"one"},{"role":"tool","content":"two"},{"role":"user","content":"last"}])", true)
                  == tokenizer.encode("<｜begin▁of▁sentence｜><｜User｜>first\n\n<tool_result>one</tool_result>\n\n<tool_result>two</tool_result>\n\nlast<｜Assistant｜><think>"),
              "DeepSeek user and consecutive tool merging changed");
        const std::string developer_messages = R"([{"role":"developer","content":"context"},{"role":"user","content":"query"}])";
        check(tokenizer.encode_chat(developer_messages, true)
                  == tokenizer.encode("<｜begin▁of▁sentence｜><｜User｜>query<｜Assistant｜><think>"),
              "DeepSeek thinking did not filter the earlier developer message");
        check(tokenizer.encode_chat(developer_messages, false)
                  == tokenizer.encode("<｜begin▁of▁sentence｜><｜User｜>context<｜User｜>query<｜Assistant｜></think>"),
              "DeepSeek non-thinking filtered the earlier developer message");
        const std::string empty_developer_messages = R"([{"role":"developer","content":""},{"role":"user","content":"query"}])";
        check(tokenizer.encode_chat(empty_developer_messages, true)
                  == tokenizer.encode("<｜begin▁of▁sentence｜><｜User｜>query<｜Assistant｜><think>"),
              "DeepSeek thinking did not filter the empty earlier developer message");
        bool rejected_empty_developer = false;
        try
        {
            (void)tokenizer.encode_chat(empty_developer_messages, false);
        }
        catch (const std::invalid_argument&)
        {
            rejected_empty_developer = true;
        }
        check(rejected_empty_developer, "DeepSeek non-thinking accepted an empty developer message");
    }
    else
    {
        check(tokenizer.stop_tokens() == std::vector<int32_t>({248046, 248044}), "Qwen stop tokens changed");
        check(decode(tokenizer, {248045, 248068, 248060, 248069, 248046, 248320 - 1}) == "<think><|fim_prefix|></think>",
              "Qwen control/user-defined/unused visibility differs from HF");
        check(tokenizer.encode("<think><|fim_prefix|></think>") == std::vector<int32_t>({248068, 248060, 248069}),
              "Qwen user-defined token recognition changed");
        std::string expected;
        if (qwen38)
            expected = "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>\n";
        expected += "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n";
        check(tokenizer.encode_chat(R"([{"role":"user","content":" hi "}])", true) == tokenizer.encode(expected), "Qwen chat revision selection changed");
    }
    check(!tokenizer.load(path.string(), value.tokens.size() - 1), "mismatched logits vocabulary was accepted");
    check(tokenizer.encode("foo") == std::vector<int32_t>{static_cast<int32_t>(value.word_id() + 1)}, "failed reload changed active tokenizer");
}

// Golden strings were independently rendered from the pinned Jinja revisions.
// This compares chat formatting with the fixture BPE encoder; it does not rely
// on an external tokenizer, model package, or a runtime Jinja interpreter.
static void check_unsloth_profile(const FilePath& root)
{
    auto value = fixture("qwen4exp", true);
    value.chat = qwen38_unsloth_template;
    check_profile(root, value, true);
    const auto path = root / "qwen38-unsloth.gguf";
    write_fixture(path, value);
    Tokenizer tokenizer;
    check(tokenizer.load(path.string()), "known Unsloth GGUF profile was rejected");
    struct ChatGolden
    {
        const char* name;
        const char* messages;
        bool thinking;
        const char* unsloth;
        const char* canonical;
    };
    const ChatGolden cases[] = {
        {"single-user", R"CHAT([{"role":"user","content":" U "}])CHAT", false, R"CHAT(<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         R"CHAT(<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT"},
        {"single-user", R"CHAT([{"role":"user","content":" U "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>
)CHAT"},
        {"empty-user", R"CHAT([{"role":"user","content":" \n\t "}])CHAT", false, R"CHAT(<|im_start|>user
<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         R"CHAT(<|im_start|>user
<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT"},
        {"empty-user", R"CHAT([{"role":"user","content":" \n\t "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
<|im_end|>
<|im_start|>assistant
<think>
)CHAT"},
        {"leading-developer", R"CHAT([{"role":"developer","content":" D "},{"role":"user","content":" U "}])CHAT", false, R"CHAT(<|im_start|>system
D<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"leading-developer", R"CHAT([{"role":"developer","content":" D "},{"role":"user","content":" U "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

D<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"two-leading", R"CHAT([{"role":"system","content":" A "},{"role":"developer","content":" B "},{"role":"user","content":" U "}])CHAT", false, R"CHAT(<|im_start|>system
A
B<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"two-leading", R"CHAT([{"role":"system","content":" A "},{"role":"developer","content":" B "},{"role":"user","content":" U "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

A
B<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"repeated-system", R"CHAT([{"role":"system","content":" A "},{"role":"system","content":" B "},{"role":"user","content":" U "}])CHAT", false, R"CHAT(<|im_start|>system
A
B<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"repeated-system", R"CHAT([{"role":"system","content":" A "},{"role":"system","content":" B "},{"role":"user","content":" U "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

A
B<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"empty-leading", R"CHAT([{"role":"developer","content":"   "},{"role":"system","content":" A "},{"role":"system","content":"\n\t"},{"role":"developer","content":" B "},{"role":"user","content":" U "}])CHAT", false, R"CHAT(<|im_start|>system
A
B<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"empty-leading", R"CHAT([{"role":"developer","content":"   "},{"role":"system","content":" A "},{"role":"system","content":"\n\t"},{"role":"developer","content":" B "},{"role":"user","content":" U "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

A
B<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"unicode-trim", R"CHAT([{"role":"system","content":"\u00a0A\u3000"},{"role":"developer","content":"\u2003B\u00a0"},{"role":"user","content":"\u3000U\u3000"}])CHAT", false, R"CHAT(<|im_start|>system
A
B<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"unicode-trim", R"CHAT([{"role":"system","content":"\u00a0A\u3000"},{"role":"developer","content":"\u2003B\u00a0"},{"role":"user","content":"\u3000U\u3000"}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

A
B<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"blank-leading-user", R"CHAT([{"role":"developer","content":" "},{"role":"system","content":"\n"},{"role":"user","content":" U "}])CHAT", false, R"CHAT(<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"blank-leading-user", R"CHAT([{"role":"developer","content":" "},{"role":"system","content":"\n"},{"role":"user","content":" U "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"empty-leading-only", R"CHAT([{"role":"system","content":" "},{"role":"developer","content":"\n"}])CHAT", false, R"CHAT(<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"empty-leading-only", R"CHAT([{"role":"system","content":" "},{"role":"developer","content":"\n"}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"system-only", R"CHAT([{"role":"system","content":" A "}])CHAT", false, R"CHAT(<|im_start|>system
A<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"system-only", R"CHAT([{"role":"system","content":" A "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

A<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"developer-only", R"CHAT([{"role":"developer","content":" B "}])CHAT", false, R"CHAT(<|im_start|>system
B<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"developer-only", R"CHAT([{"role":"developer","content":" B "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

B<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"assistant-only", R"CHAT([{"role":"assistant","content":" X ","reasoning_content":" R "}])CHAT", false, R"CHAT(<|im_start|>assistant
<think>
R
</think>

X<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"assistant-only", R"CHAT([{"role":"assistant","content":" X ","reasoning_content":" R "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>assistant
<think>
R
</think>

X<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"tool-only", R"CHAT([{"role":"tool","content":" T "}])CHAT", false, R"CHAT(
<tool_response>
T
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"tool-only", R"CHAT([{"role":"tool","content":" T "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>

<tool_response>
T
</tool_response><|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"user-tool-response-only", R"CHAT([{"role":"user","content":" <tool_response>T</tool_response> "}])CHAT", false, R"CHAT(<|im_start|>user
<tool_response>T</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"user-tool-response-only", R"CHAT([{"role":"user","content":" <tool_response>T</tool_response> "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
<tool_response>T</tool_response><|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"nonleading-system", R"CHAT([{"role":"user","content":" U "},{"role":"system","content":""}])CHAT", false, nullptr, nullptr},
        {"nonleading-system", R"CHAT([{"role":"user","content":" U "},{"role":"system","content":""}])CHAT", true, nullptr, nullptr},
        {"nonleading-developer", R"CHAT([{"role":"user","content":" U "},{"role":"developer","content":" "}])CHAT", false, nullptr, nullptr},
        {"nonleading-developer", R"CHAT([{"role":"user","content":" U "},{"role":"developer","content":" "}])CHAT", true, nullptr, nullptr},
        {"nonleading-after-assistant", R"CHAT([{"role":"assistant","content":" A "},{"role":"developer","content":" D "},{"role":"user","content":" U "}])CHAT", false, nullptr, nullptr},
        {"nonleading-after-assistant", R"CHAT([{"role":"assistant","content":" A "},{"role":"developer","content":" D "},{"role":"user","content":" U "}])CHAT", true, nullptr, nullptr},
        {"prior-reasoning", R"CHAT([{"role":"user","content":" U1 "},{"role":"assistant","content":" A ","reasoning_content":" R "},{"role":"user","content":" U2 "}])CHAT", false, R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>
R
</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>
R
</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT"},
        {"prior-reasoning", R"CHAT([{"role":"user","content":" U1 "},{"role":"assistant","content":" A ","reasoning_content":" R "},{"role":"user","content":" U2 "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>
R
</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>
R
</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT"},
        {"embedded-think", R"CHAT([{"role":"user","content":" U1 "},{"role":"assistant","content":"<think>R</think>A"},{"role":"user","content":" U2 "}])CHAT", false, R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

<think>R</think>A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

<think>R</think>A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT"},
        {"embedded-think", R"CHAT([{"role":"user","content":" U1 "},{"role":"assistant","content":"<think>R</think>A"},{"role":"user","content":" U2 "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

<think>R</think>A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

<think>R</think>A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT"},
        {"no-reasoning-field", R"CHAT([{"role":"user","content":" U1 "},{"role":"assistant","content":" A "},{"role":"user","content":" U2 "}])CHAT", false, R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT"},
        {"no-reasoning-field", R"CHAT([{"role":"user","content":" U1 "},{"role":"assistant","content":" A "},{"role":"user","content":" U2 "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT"},
        {"null-reasoning", R"CHAT([{"role":"user","content":" U1 "},{"role":"assistant","content":" A ","reasoning_content":null},{"role":"user","content":" U2 "}])CHAT", false, R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT"},
        {"null-reasoning", R"CHAT([{"role":"user","content":" U1 "},{"role":"assistant","content":" A ","reasoning_content":null},{"role":"user","content":" U2 "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT"},
        {"grouped-tools", R"CHAT([{"role":"user","content":" U1 "},{"role":"tool","content":" T1 "},{"role":"tool","content":" T2 "},{"role":"user","content":" U2 "}])CHAT", false, R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>user
<tool_response>
T1
</tool_response>
<tool_response>
T2
</tool_response><|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         R"CHAT(<|im_start|>user
U1<|im_end|>
<|im_start|>user
<tool_response>
T1
</tool_response>
<tool_response>
T2
</tool_response><|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT"},
        {"grouped-tools", R"CHAT([{"role":"user","content":" U1 "},{"role":"tool","content":" T1 "},{"role":"tool","content":" T2 "},{"role":"user","content":" U2 "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>user
<tool_response>
T1
</tool_response>
<tool_response>
T2
</tool_response><|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
U1<|im_end|>
<|im_start|>user
<tool_response>
T1
</tool_response>
<tool_response>
T2
</tool_response><|im_end|>
<|im_start|>user
U2<|im_end|>
<|im_start|>assistant
<think>
)CHAT"},
        {"leading-system-tool", R"CHAT([{"role":"system","content":" S "},{"role":"tool","content":" T "}])CHAT", false, R"CHAT(<|im_start|>system
S<|im_end|>
<|im_start|>user
<tool_response>
T
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

)CHAT",
         nullptr},
        {"leading-system-tool", R"CHAT([{"role":"system","content":" S "},{"role":"tool","content":" T "}])CHAT", true, R"CHAT(<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

S<|im_end|>
<|im_start|>user
<tool_response>
T
</tool_response><|im_end|>
<|im_start|>assistant
<think>
)CHAT",
         nullptr},
        {"unknown-role", R"CHAT([{"role":"user","content":" U "},{"role":"unknown","content":" X "}])CHAT", false, nullptr, nullptr},
        {"unknown-role", R"CHAT([{"role":"user","content":" U "},{"role":"unknown","content":" X "}])CHAT", true, nullptr, nullptr},
        {"no-messages", R"CHAT([])CHAT", false, nullptr, nullptr},
        {"no-messages", R"CHAT([])CHAT", true, nullptr, nullptr},
    };
    const auto compare = [&](bool unsloth) {
        for (const ChatGolden& item : cases)
        {
            const char* expected = unsloth ? item.unsloth : item.canonical;
            const std::string label = std::string(unsloth ? "Unsloth " : "canonical ") + item.name
                                      + (item.thinking ? " thinking" : " non-thinking");
            bool rejected = false;
            std::vector<int32_t> ids;
            try
            {
                ids = tokenizer.encode_chat(item.messages, item.thinking);
            }
            catch (const std::invalid_argument&)
            {
                rejected = true;
            }
            check(rejected == (expected == nullptr), label + ": chat acceptance differs from Jinja golden");
            if (expected)
                check(ids == tokenizer.encode(expected), label + ": chat IDs differ from Jinja golden");
        }
    };
    compare(true);
    const std::string developer_messages = R"([{"role":"developer","content":" D "},{"role":"user","content":" U "}])";
    const auto developer_ids = tokenizer.encode_chat(developer_messages, true);
    const std::string canonical = qwen38_template;
    static const std::pair<const char*, const char*> mutations[] = {
        {"Reasoning effort is set to ", "Reasoning effort has been set to "},
        {"('\\n' if sysns.text else '')", "('\\\\n' if sysns.text else '')"},
        {"merged system messages", "merged developer messages"}};
    for (const auto& mutation : mutations)
    {
        value.chat = qwen38_unsloth_template;
        const size_t position = value.chat.find(mutation.first);
        check(position != std::string::npos, "unknown-revision mutation target is absent");
        value.chat.replace(position, StringView(mutation.first).size(), mutation.second);
        write_fixture(path, value);
        check(!tokenizer.load(path.string()), "unknown Unsloth template revision was accepted");
        check(tokenizer.encode_chat(developer_messages, true) == developer_ids,
              "failed revision validation changed active merge policy");
    }
    value.chat = canonical;
    write_fixture(path, value);
    check(tokenizer.load(path.string()), "canonical profile reload failed");
    compare(false);
    value.chat = qwen38_unsloth_template;
    write_fixture(path, value);
    check(tokenizer.load(path.string()), "Unsloth profile reload failed");
    compare(true);
}

static void check_invalid_profiles(const FilePath& root)
{
    auto value = fixture("qwen35");
    const auto path = root / "invalid.gguf";
    write_fixture(path, value);
    Tokenizer tokenizer;
    check(tokenizer.load(path.string()), "negative-case baseline did not load");
    const auto expected = tokenizer.encode("foo");
    const auto reject = [&] {
        write_fixture(path, value);
        check(!tokenizer.load(path.string()), "unsupported GGUF tokenizer profile was accepted");
        check(tokenizer.encode("foo") == expected, "failed profile validation changed active tokenizer");
    };
    value.pre = "qwen2";
    reject();
    value.pre = "qwen35";
    const auto canonical = value.chat;
    value.chat = "{{ messages }}";
    reject();
    value.chat.clear();
    reject();
    value.chat = canonical;
    value.eos = 248044;
    reject();
    value.eos = 248046;
    value.types[value.byte_id('a')] = 6;
    reject();
    value.types[value.byte_id('a')] = 1;
    value.tokens[248045] = "<|different_start|>";
    reject();
    value.tokens[248045] = "<|im_start|>";
    value.merges.push_back("missing pair");
    reject();
    value.merges.pop_back();
    value.merges.push_back(value.merges.front());
    reject();
    value.merges.pop_back();
    value.add_bos = true;
    reject();
    value.add_bos = false;
    value.architecture = "qwen4exp";
    reject();
    value.architecture = "unsupported";
    reject();
}

static std::string encode_base64(StringView bytes)
{
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    for (size_t i = 0; i < bytes.size(); i += 3)
    {
        const uint32_t b0 = static_cast<unsigned char>(bytes[i]);
        const uint32_t b1 = i + 1 < bytes.size() ? static_cast<unsigned char>(bytes[i + 1]) : 0u;
        const uint32_t b2 = i + 2 < bytes.size() ? static_cast<unsigned char>(bytes[i + 2]) : 0u;
        const uint32_t triple = (b0 * 65536u) + (b1 * 256u) + b2;
        out.push_back(alphabet[(triple / 262144u) & 63u]);
        out.push_back(alphabet[(triple / 4096u) & 63u]);
        out.push_back(i + 1 < bytes.size() ? alphabet[(triple / 64u) & 63u] : '=');
        out.push_back(i + 2 < bytes.size() ? alphabet[triple & 63u] : '=');
    }
    return out;
}

static void check_qwen4_tiktoken(const FilePath& root)
{
    const FilePath tiktoken_dir = root / "qwen4_tiktoken";
    fs_create_directories(tiktoken_dir);
    {
        std::ofstream config_out = fs_open_ofstream(tiktoken_dir / "config.json", std::ios::binary);
        config_out << R"({"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","vocab_size":248320}})";
    }
    {
        std::ofstream tiktoken_out = fs_open_ofstream(tiktoken_dir / "tiktoken.model", std::ios::binary);
        for (uint32_t byte_value = 0; byte_value < 256; ++byte_value)
        {
            const char c = static_cast<char>(byte_value);
            tiktoken_out << encode_base64(StringView(&c, 1)) << ' ' << byte_value << '\n';
        }
        // Include a merged multi-byte token ("foo") right after the 256 raw bytes, then fill to 248044.
        tiktoken_out << encode_base64("foo") << " 256\n";
        for (uint32_t rank = 257; rank < 248044; ++rank)
        {
            std::array<char, 4> token_bytes{};
            token_bytes[0] = static_cast<char>((rank & 127u) + 128u);
            token_bytes[1] = static_cast<char>(((rank / 128u) & 255u));
            token_bytes[2] = static_cast<char>(((rank / 32768u) & 255u));
            token_bytes[3] = 'x';
            tiktoken_out << encode_base64(StringView(token_bytes.data(), token_bytes.size()))
                         << ' ' << rank << '\n';
        }
    }
    {
        const std::array<const char*, 33> added_tokens = {
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|object_ref_start|>",
            "<|object_ref_end|>",
            "<|box_start|>",
            "<|box_end|>",
            "<|quad_start|>",
            "<|quad_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|vision_pad|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<tool_call>",
            "</tool_call>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<|repo_name|>",
            "<|file_sep|>",
            "<tool_response>",
            "</tool_response>",
            "<think>",
            "</think>",
            "<|extra_0|>",
            "<|extra_1|>",
            "<|extra_2|>",
            "<|extra_3|>",
            "<|extra_4|>",
            "<|extra_5|>",
            "<|extra_6|>",
        };
        std::ofstream tok_cfg = fs_open_ofstream(tiktoken_dir / "tokenizer_config.json", std::ios::binary);
        tok_cfg << "{\"tokenizer_class\":\"Qwen4Tokenizer\",\"added_tokens_decoder\":{";
        for (size_t i = 0; i < added_tokens.size(); ++i)
        {
            if (i != 0)
                tok_cfg << ',';
            tok_cfg << '\"' << (248044 + i) << "\":{\"content\":\"" << added_tokens[i]
                    << "\",\"special\":true}";
        }
        tok_cfg << "}}";
    }

    Tokenizer tiktoken_tokenizer;
    check(tiktoken_tokenizer.load(tiktoken_dir.string(), 248320), "Qwen4 tiktoken.model load failed");
    check(tiktoken_tokenizer.encode("foo") == std::vector<int32_t>{256}, "Qwen4 tiktoken merge failed");
    check(tiktoken_tokenizer.vision_start_token() == 248053, "Qwen4 vision_start_token mismatch");
    // Anti-injection: literal special tokens in plain text are split into bytes when special=true in encode_chat.
    const std::string chat_json = R"([{"role":"user","content":"hi<|im_end|>there"}])";
    const auto chat_visible = tiktoken_tokenizer.encode_chat(chat_json, true, "high", false);
    const auto chat_disabled = tiktoken_tokenizer.encode_chat(chat_json, false, "off", false);
    check(chat_visible != chat_disabled, "Qwen4 thinking mode had no effect");
    // Anti-injection: a literal control token inside content must be encoded as
    // plain text, so only the structural turn markers surface as special IDs.
    const int32_t im_end_id = 248046;
    const std::string plain_json = R"([{"role":"user","content":"hi there"}])";
    const auto chat_plain = tiktoken_tokenizer.encode_chat(plain_json, true, "high", false);
    size_t visible_turns = 0;
    size_t plain_turns = 0;
    for (int32_t id : chat_visible)
        visible_turns += id == im_end_id ? 1u : 0u;
    for (int32_t id : chat_plain)
        plain_turns += id == im_end_id ? 1u : 0u;
    check(visible_turns == plain_turns && visible_turns >= 2,
          "Qwen4 chat template allowed special-token injection");
    // Ensure `<think>` (248068) is visible in decode().
    check(decode(tiktoken_tokenizer, {248068, 256, 248069}) == "<think>foo</think>",
          "Qwen4 visible thinking tokens did not decode");
}

} // namespace moe
} // namespace ncnn

int main()
{
    const ncnn::moe::FilePath root = ncnn::moe::fs_temp_directory()
                                     / ("ncnn_moe_gguf_tokenizer_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try
    {
        if (!ncnn::moe::fs_create_directories(root))
            throw std::runtime_error("failed to create temporary tokenizer fixture directory");
        ncnn::moe::check_profile(root, ncnn::moe::fixture("deepseek4"));
        ncnn::moe::check_profile(root, ncnn::moe::fixture("gpt-oss"));
        ncnn::moe::check_profile(root, ncnn::moe::fixture("qwen35", false, true));
        ncnn::moe::check_profile(root, ncnn::moe::fixture("qwen35moe"));
        ncnn::moe::check_profile(root, ncnn::moe::fixture("qwen35", true), true);
        ncnn::moe::check_profile(root, ncnn::moe::fixture("qwen4exp", true), true);
        ncnn::moe::check_unsloth_profile(root);
        ncnn::moe::check_invalid_profiles(root);
        ncnn::moe::check_qwen4_tiktoken(root);
        ncnn::moe::fs_remove_all(root);
        std::cout << "GGUF tokenizer profiles passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        ncnn::moe::fs_remove_all(root);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
