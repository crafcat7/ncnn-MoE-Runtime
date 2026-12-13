#include "engine/cpu.h"
#include "engine/graphresources.h"
#include "graph/compiledmodel.h"
#include "internal/gputelemetry.h"
#include "kernels/bfloat16.h"
#include "models/json.h"
#include "multimodal/mm.h"
#include "ncnn/moe/runtime.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <fstream>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace ncnn {
namespace moe {

static std::string json_ints(const std::vector<int32_t>& values)
{
    std::string result = "[";
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        if (index != 0)
            result.push_back(',');
        result += std::to_string(values[index]);
    }
    result.push_back(']');
    return result;
}

static std::string json_uints(const std::vector<uint32_t>& values)
{
    std::string result = "[";
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        if (index != 0)
            result.push_back(',');
        result += std::to_string(values[index]);
    }
    result.push_back(']');
    return result;
}

static std::string json_strings(const std::vector<std::string_view>& values)
{
    std::string result = "[";
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        if (index != 0)
            result.push_back(',');
        result.push_back('"');
        result.append(values[index]);
        result.push_back('"');
    }
    result.push_back(']');
    return result;
}

static const char* vis_mode_name(VisMode mode) noexcept
{
    switch (mode)
    {
    case VisMode::None: return "none";
    case VisMode::Discrete: return "discrete";
    case VisMode::Continuous: return "continuous";
    }
    return "none";
}

static const char* error_code_name(ErrorCode code) noexcept
{
    switch (code)
    {
    case ErrorCode::InvalidArgument: return "invalid_argument";
    case ErrorCode::IoError: return "io_error";
    case ErrorCode::InvalidModel: return "invalid_model";
    case ErrorCode::UnsupportedModel: return "unsupported_model";
    case ErrorCode::InternalError: return "internal_error";
    }
    return "unknown";
}

static const char* hybrid_mode_name(HybridMode mode) noexcept
{
    switch (mode)
    {
    case HybridMode::CpuOnly: return "cpu";
    case HybridMode::HybridExperts: return "hybrid";
    case HybridMode::GpuOnly: return "gpu";
    case HybridMode::Auto: return "auto";
    }
    return "unknown";
}

static const char* expert_memory_mode_name(ExpertMemoryMode mode) noexcept
{
    switch (mode)
    {
    case ExpertMemoryMode::Auto: return "auto";
    case ExpertMemoryMode::Eager: return "eager";
    case ExpertMemoryMode::OnDemand: return "on-demand";
    }
    return "unknown";
}

static const char* expert_io_mode_name(ExpertIoMode mode) noexcept
{
    switch (mode)
    {
    case ExpertIoMode::Auto: return "auto";
    case ExpertIoMode::Mmap: return "mmap";
    case ExpertIoMode::Direct: return "direct";
    case ExpertIoMode::Buffered: return "buffered";
    }
    return "unknown";
}

static const char* vulkan_type_name(VulkanDeviceType type) noexcept
{
    switch (type)
    {
    case VulkanDeviceType::Discrete: return "discrete";
    case VulkanDeviceType::Integrated: return "integrated";
    case VulkanDeviceType::Virtual: return "virtual";
    case VulkanDeviceType::Cpu: return "cpu";
    case VulkanDeviceType::Unknown: return "unknown";
    }
    return "unknown";
}

static std::string gpu_infos_json(const std::vector<GpuInfo>& gpu_infos)
{
    std::string result = "[";
    for (std::size_t i = 0; i < gpu_infos.size(); ++i)
    {
        if (i != 0)
            result.push_back(',');
        const GpuInfo& gpu_info = gpu_infos[i];
        JsonObject item;
        item.add_uint("index", gpu_info.device_index);
        item.add_string("name", gpu_info.device_name);
        item.add_string("type", vulkan_type_name(gpu_info.type));
        item.add_uint("heap_budget_bytes", gpu_info.heap_budget);
        item.add_uint("heap_available_bytes", gpu_info.heap_available);
        result += item.finish();
    }
    result.push_back(']');
    return result;
}

static std::string compact_cache_json(const RuntimeMetricCounters& counters)
{
    JsonObject result;
    result.add_uint("hit", counters.expert_cache_hits);
    result.add_uint("miss", counters.expert_cache_misses);
    const uint64_t requests = counters.expert_cache_hits + counters.expert_cache_misses;
    if (requests == 0)
        result.add_null("hit_rate");
    else
        result.add_double("hit_rate", static_cast<double>(counters.expert_cache_hits) / static_cast<double>(requests));
    result.add_uint("io_bytes", counters.expert_io_bytes);
    result.add_uint("gpu_hit", counters.expert_gpu_cache_hits);
    result.add_uint("gpu_miss", counters.expert_gpu_cache_misses);
    result.add_uint("gpu_resident_bytes", counters.expert_gpu_cache_resident_size);
    result.add_uint("gpu_routes", counters.expert_gpu_routes);
    result.add_uint("cpu_routes", counters.expert_cpu_routes);
    return result.finish();
}

static std::string compact_timing_json(const GenerationTimingMetrics& timing)
{
    JsonObject result;
    result.add_uint("input_tokens", timing.input_tokens);
    result.add_uint("output_tokens", timing.output_tokens);
    result.add_double("elapsed_ms", static_cast<double>(timing.elapsed_microseconds) / 1000.0);
    if (timing.has_prompt_tokens_per_second)
        result.add_double("prompt_tps", timing.prompt_tokens_per_second);
    else
        result.add_null("prompt_tps");
    if (timing.has_generation_tokens_per_second)
        result.add_double("gen_tps", timing.generation_tokens_per_second);
    else
        result.add_null("gen_tps");
    if (timing.has_ttft)
        result.add_double("ttft_ms", static_cast<double>(timing.ttft_microseconds) / 1000.0);
    else
        result.add_null("ttft_ms");
    if (timing.has_tpot)
        result.add_double("tpot_ms", timing.tpot_microseconds / 1000.0);
    else
        result.add_null("tpot_ms");
    return result.finish();
}

static std::string detailed_expert_metrics_json(const RuntimeMetricCounters& counters)
{
    JsonObject result;
    result.add_uint("assignments", counters.expert_assignments);
    result.add_uint("batches", counters.expert_batches);
    result.add_uint("cpu_batches", counters.expert_cpu_batches);
    result.add_uint("cpu_routes", counters.expert_cpu_routes);
    result.add_uint("gpu_routes", counters.expert_gpu_routes);
    result.add_uint("cpu_fallbacks", counters.expert_cpu_fallbacks);
    result.add_uint("cache_hit", counters.expert_cache_hits);
    result.add_uint("cache_miss", counters.expert_cache_misses);
    result.add_uint("io_bytes", counters.expert_io_bytes);
    result.add_uint("cache_resident_bytes", counters.expert_cache_resident_size);
    result.add_uint("gpu_cache_hit", counters.expert_gpu_cache_hits);
    result.add_uint("gpu_cache_miss", counters.expert_gpu_cache_misses);
    result.add_uint("gpu_cache_evictions", counters.expert_gpu_cache_evictions);
    result.add_uint("gpu_cache_resident_bytes", counters.expert_gpu_cache_resident_size);
    result.add_uint("gpu_executions", counters.expert_gpu_executions);
    return result.finish();
}

struct ProcessTelemetry
{
    std::optional<double> cpu_percent;
    std::optional<uint64_t> rss_bytes;
    std::optional<uint64_t> read_bytes;
    std::optional<uint64_t> write_bytes;
};

class ProcessTelemetrySampler
{
private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point previous_wall = Clock::now();
    uint64_t previous_cpu_microseconds = 0;
    bool has_previous_cpu = false;

#if defined(_WIN32)
    static uint64_t filetime_microseconds(const FILETIME& value)
    {
        ULARGE_INTEGER integer;
        integer.LowPart = value.dwLowDateTime;
        integer.HighPart = value.dwHighDateTime;
        return static_cast<uint64_t>(integer.QuadPart / 10);
    }
#endif

public:
    ProcessTelemetry sample()
    {
        ProcessTelemetry result;
#if defined(_WIN32)
        FILETIME creation_time{};
        FILETIME exit_time{};
        FILETIME kernel_time{};
        FILETIME user_time{};
        if (GetProcessTimes(GetCurrentProcess(), &creation_time, &exit_time, &kernel_time, &user_time))
        {
            const uint64_t cpu_microseconds = filetime_microseconds(kernel_time) + filetime_microseconds(user_time);
            const auto now = Clock::now();
            const uint64_t wall_microseconds = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now - previous_wall).count());
            if (has_previous_cpu && wall_microseconds != 0)
                result.cpu_percent = 100.0 * static_cast<double>(cpu_microseconds - previous_cpu_microseconds) / static_cast<double>(wall_microseconds);
            previous_cpu_microseconds = cpu_microseconds;
            previous_wall = now;
            has_previous_cpu = true;
        }
        PROCESS_MEMORY_COUNTERS memory{};
        memory.cb = sizeof(memory);
        if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)))
            result.rss_bytes = static_cast<uint64_t>(memory.WorkingSetSize);
        IO_COUNTERS io{};
        if (GetProcessIoCounters(GetCurrentProcess(), &io))
        {
            result.read_bytes = static_cast<uint64_t>(io.ReadTransferCount);
            result.write_bytes = static_cast<uint64_t>(io.WriteTransferCount);
        }
#elif defined(__linux__)
        struct rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0)
        {
            const uint64_t cpu_microseconds = static_cast<uint64_t>(usage.ru_utime.tv_sec) * 1000000
                                              + static_cast<uint64_t>(usage.ru_utime.tv_usec)
                                              + static_cast<uint64_t>(usage.ru_stime.tv_sec) * 1000000
                                              + static_cast<uint64_t>(usage.ru_stime.tv_usec);
            const auto now = Clock::now();
            const uint64_t wall_microseconds = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now - previous_wall).count());
            if (has_previous_cpu && wall_microseconds != 0)
                result.cpu_percent = 100.0 * static_cast<double>(cpu_microseconds - previous_cpu_microseconds) / static_cast<double>(wall_microseconds);
            previous_cpu_microseconds = cpu_microseconds;
            previous_wall = now;
            has_previous_cpu = true;
            result.rss_bytes = static_cast<uint64_t>(usage.ru_maxrss) * 1024;
        }
        std::ifstream io_stream("/proc/self/io");
        std::string line;
        while (std::getline(io_stream, line))
        {
            const auto separator = line.find(':');
            if (separator == std::string::npos)
                continue;
            uint64_t value = 0;
            try
            {
                value = std::stoull(line.substr(separator + 1));
            }
            catch (const std::exception&)
            {
                continue;
            }
            if (line.starts_with("read_bytes"))
                result.read_bytes = value;
            else if (line.starts_with("write_bytes"))
                result.write_bytes = value;
        }
#endif
        return result;
    }
};

static std::string process_telemetry_json(ProcessTelemetrySampler& sampler)
{
    const ProcessTelemetry process = sampler.sample();
    JsonObject result;
    result.add_optional_double("cpu_percent", process.cpu_percent);
    result.add_optional_uint("rss_bytes", process.rss_bytes);
    result.add_optional_uint("read_bytes", process.read_bytes);
    result.add_optional_uint("write_bytes", process.write_bytes);
    return result.finish();
}

static std::string gpu_telemetry_json(const GpuTelemetrySampler& sampler)
{
    const GpuTelemetrySample telemetry = sampler.sample();
    JsonObject result;
    result.add_bool("active", telemetry.active);
    result.add_optional_uint("device_index", telemetry.device_index);
    result.add_string("device_name", telemetry.device_name);
    result.add_string("provider", telemetry.provider);
    result.add_optional_double("utilization_percent", telemetry.utilization_percent);
    result.add_optional_uint("used_bytes", telemetry.used_bytes);
    result.add_optional_uint("total_bytes", telemetry.total_bytes);
    return result.finish();
}

// Builds a protocol event with its kind and optional request correlation ID.
static JsonObject event_json(std::string_view kind, std::string_view request_id)
{
    JsonObject event;
    event.add_string("e", kind);
    if (!request_id.empty())
        event.add_string("request_id", request_id);
    return event;
}

static JsonObject error_json(std::string_view request_id, std::string_view code, std::string_view message)
{
    JsonObject result = event_json("error", request_id);
    result.add_string("code", code);
    result.add_string("message", message);
    return result;
}

static uint64_t require_uint64(std::string_view value, std::string_view option)
{
    uint64_t result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (value.empty() || parsed.ec != std::errc() || parsed.ptr != value.data() + value.size())
        throw std::invalid_argument(std::string(option) + " must be an unsigned integer");
    return result;
}

static uint32_t require_uint32(std::string_view value, std::string_view option)
{
    const uint64_t result = require_uint64(value, option);
    if (result > std::numeric_limits<uint32_t>::max())
        throw std::out_of_range(std::string(option) + " is outside the uint32 range");
    return static_cast<uint32_t>(result);
}

static uint64_t require_mebibytes(std::string_view value, std::string_view option)
{
    const uint64_t count = require_uint64(value, option);
    if (count > std::numeric_limits<uint64_t>::max() / (1024 * 1024))
        throw std::out_of_range(std::string(option) + " is too large");
    return count * 1024 * 1024;
}

static std::string_view require_value(int argc, char** argv, int& index, std::string_view option)
{
    if (++index >= argc)
        throw std::invalid_argument(std::string(option) + " requires a value");
    return argv[index];
}

static std::vector<uint32_t> parse_device_indices(std::string_view value)
{
    std::vector<uint32_t> result;
    std::size_t start = 0;
    while (start <= value.size())
    {
        const std::size_t comma = value.find(',', start);
        const std::string_view item = value.substr(start, comma == std::string_view::npos ? value.size() - start : comma - start);
        if (item.empty())
            throw std::invalid_argument("--device contains an empty device index");
        result.push_back(require_uint32(item, "--device"));
        if (comma == std::string_view::npos)
            break;
        start = comma + 1;
    }
    if (result.empty())
        throw std::invalid_argument("--device requires at least one device index");
    return result;
}

static HybridMode parse_hybrid_mode(std::string_view value)
{
    if (value == "auto")
        return HybridMode::Auto;
    if (value == "cpu")
        return HybridMode::CpuOnly;
    if (value == "hybrid")
        return HybridMode::HybridExperts;
    throw std::invalid_argument("unknown backend: " + std::string(value));
}

static ExpertMemoryMode parse_expert_memory_mode(std::string_view value)
{
    if (value == "auto")
        return ExpertMemoryMode::Auto;
    if (value == "eager")
        return ExpertMemoryMode::Eager;
    if (value == "on-demand")
        return ExpertMemoryMode::OnDemand;
    throw std::invalid_argument("unknown expert memory mode: " + std::string(value));
}

static ExpertIoMode parse_expert_io_mode(std::string_view value)
{
    if (value == "auto")
        return ExpertIoMode::Auto;
    if (value == "mmap")
        return ExpertIoMode::Mmap;
    if (value == "direct")
        return ExpertIoMode::Direct;
    if (value == "buffered")
        return ExpertIoMode::Buffered;
    throw std::invalid_argument("unknown expert io mode: " + std::string(value));
}

static Option parse_options(int argc, char** argv, int first_argument)
{
    Option result;
    for (int index = first_argument; index < argc; ++index)
    {
        const std::string argument = argv[index];
        if (argument == "--backend")
            result.hybrid_mode = parse_hybrid_mode(require_value(argc, argv, index, "--backend"));
        else if (argument == "--device")
        {
            std::vector<uint32_t> devices = parse_device_indices(require_value(argc, argv, index, "--device"));
            if (devices.size() == 1)
                result.vulkan_device_index = devices.front();
            else
                result.vulkan_device_indices = std::move(devices);
        }
        else if (argument == "--memory-mb")
            result.host_memory_budget = require_mebibytes(require_value(argc, argv, index, "--memory-mb"), "--memory-mb");
        else if (argument == "--expert-cache-mb")
            result.expert_cache_size = require_mebibytes(require_value(argc, argv, index, "--expert-cache-mb"), "--expert-cache-mb");
        else if (argument == "--gpu-cache-mb")
            result.expert_gpu_cache_size = require_mebibytes(require_value(argc, argv, index, "--gpu-cache-mb"), "--gpu-cache-mb");
        else if (argument == "--expert-memory")
            result.expert_memory_mode = parse_expert_memory_mode(require_value(argc, argv, index, "--expert-memory"));
        else if (argument == "--io-threads")
            result.num_expert_io_threads = require_uint32(require_value(argc, argv, index, "--io-threads"), "--io-threads");
        else if (argument == "--expert-host-layers")
            result.expert_host_layers = require_uint32(require_value(argc, argv, index, "--expert-host-layers"),
                                                       "--expert-host-layers");
        else if (argument == "--expert-io-mode")
            result.expert_io_mode = parse_expert_io_mode(require_value(argc, argv, index, "--expert-io-mode"));
        else
            throw std::invalid_argument("unknown worker option: " + argument);
    }
    return result;
}

static bool extract_json_element(std::string_view array_json, std::size_t& position, std::string_view& element)
{
    position = skip_space(array_json, position);
    if (position >= array_json.size())
        return false;
    const std::size_t start = position;
    if (!parse_json_value(array_json, position))
        return false;
    element = array_json.substr(start, position - start);
    return true;
}

static std::vector<std::string_view> parse_json_array_elements(std::string_view array_json, std::string_view field_name)
{
    std::size_t position = skip_space(array_json, 0);
    if (position >= array_json.size() || array_json[position] != '[')
        throw std::invalid_argument(std::string(field_name) + " must be a JSON array");
    ++position;
    std::vector<std::string_view> items;
    for (;;)
    {
        position = skip_space(array_json, position);
        if (position >= array_json.size())
            throw std::invalid_argument("unterminated JSON array in " + std::string(field_name));
        if (array_json[position] == ']')
        {
            if (skip_space(array_json, position + 1) != array_json.size())
                throw std::invalid_argument("trailing characters after JSON array in " + std::string(field_name));
            return items;
        }
        std::string_view element;
        if (!extract_json_element(array_json, position, element))
            throw std::invalid_argument("invalid JSON value in " + std::string(field_name));
        items.push_back(element);
        position = skip_space(array_json, position);
        if (position >= array_json.size())
            throw std::invalid_argument("unterminated JSON array in " + std::string(field_name));
        if (array_json[position] == ']')
            continue;
        if (array_json[position] != ',')
            throw std::invalid_argument("expected ',' in " + std::string(field_name));
        ++position;
    }
}

static uint32_t request_uint(std::string_view request, std::string_view key, uint32_t default_value)
{
    if (!find_manifest_member(request, key))
        return default_value;
    const auto value = json_integer(request, key);
    if (!value)
        throw std::invalid_argument(std::string(key) + " must be an integer");
    if (*value < 0 || static_cast<uint64_t>(*value) > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument(std::string(key) + " is outside the uint32 range");
    return static_cast<uint32_t>(*value);
}

static bool request_bool(std::string_view request, std::string_view key, bool default_value)
{
    if (!find_manifest_member(request, key))
        return default_value;
    const auto value = json_boolean(request, key);
    if (!value)
        throw std::invalid_argument(std::string(key) + " must be a boolean");
    return *value;
}

static float request_float(std::string_view request, std::string_view key, float default_value)
{
    if (!find_manifest_member(request, key))
        return default_value;
    const auto value = json_number(request, key);
    if (!value)
        throw std::invalid_argument(std::string(key) + " must be a number");
    return static_cast<float>(*value);
}

static std::vector<int32_t> request_tokens(std::string_view request, std::string_view key, bool required)
{
    const auto values = json_integer_array(request, key);
    if (!values)
    {
        if (required || find_manifest_member(request, key))
            throw std::invalid_argument(std::string(key) + " must be an integer array");
        return {};
    }
    std::vector<int32_t> result;
    result.reserve(values->size());
    for (const int64_t value : *values)
    {
        if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument(std::string(key) + " contains an out-of-range token ID");
        result.push_back(static_cast<int32_t>(value));
    }
    if (required && result.empty())
        throw std::invalid_argument(std::string(key) + " must not be empty");
    return result;
}

static std::vector<std::string> json_string_array(std::string_view obj, std::string_view key)
{
    const auto member = find_manifest_member(obj, key);
    if (!member)
        return {};
    std::vector<std::string> out;
    for (const std::string_view item : parse_json_array_elements(*member, key))
    {
        std::size_t pos = 0;
        std::string text;
        if (item.empty() || item.front() != '"' || !parse_json_string(item, pos, &text) || pos != item.size() || text.empty())
            throw std::invalid_argument(std::string(key) + " must contain non-empty strings");
        out.push_back(std::move(text));
    }
    return out;
}

struct WorkerVisionInfo
{
    uint32_t start_id = 0;
    uint32_t count = 0;
    int32_t img_start_id = -1;
    int32_t img_end_id = -1;
    int32_t vis_row_id = -1;

    [[nodiscard]] bool enabled() const noexcept
    {
        return count != 0 && img_start_id >= 0 && img_end_id >= 0 && vis_row_id >= 0;
    }

    [[nodiscard]] bool is_stream_visual_token(int32_t token_id) const noexcept
    {
        if (!enabled() || token_id < 0)
            return false;
        const uint32_t uid = static_cast<uint32_t>(token_id);
        return (uid >= start_id && uid < start_id + count) || token_id == vis_row_id;
    }
};

struct WorkerImageSlot
{
    uint32_t height = 0;
    uint32_t width = 0;
    std::vector<int32_t> codes;
};

struct WorkerEmbeddingSpan
{
    uint32_t row_begin = 0;
    std::vector<float> values;
    uint32_t modality = 0;
};

// Content identity of one encoded media slot and the prompt row where it ends.
// Prefix reuse is only safe while the reused prefix still carries the same
// tensors, so historical entries are compared before reusing the KV state.
struct WorkerMediaIdentity
{
    std::string key;
    uint32_t row_end = 0;

    [[nodiscard]] bool operator==(const WorkerMediaIdentity& other) const noexcept
    {
        return key == other.key && row_end == other.row_end;
    }
};

struct WorkerMultimodalPrompt
{
    bool active = false;
    uint32_t hidden_size = 0;
    std::vector<WorkerEmbeddingSpan> spans;
    std::vector<int64_t> mrope_positions;
    std::vector<WorkerMediaIdentity> media;
};

// Converts a UTF-8 protocol path to a filesystem path. Protocol strings are
// UTF-8 while native file APIs use the active Windows code page.
static std::filesystem::path native_path(std::string_view utf8)
{
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()));
}

// Stable per-file identity used by the encode cache and the prefix guard.
static std::string file_media_key(const std::string& path)
{
    std::error_code error;
    const std::filesystem::path native = native_path(path);
    const auto size = std::filesystem::file_size(native, error);
    if (error)
        return {};
    const auto time = std::filesystem::last_write_time(native, error);
    if (error)
        return {};
    return path + "|" + std::to_string(static_cast<uint64_t>(size))
           + "|" + std::to_string(static_cast<int64_t>(time.time_since_epoch().count()));
}

static std::vector<uint8_t> read_bytes_file(const std::string& path, const char* kind)
{
    std::ifstream stream(native_path(path), std::ios::binary | std::ios::ate);
    if (!stream)
        throw std::invalid_argument(std::string("cannot open the ") + kind + " file");
    const std::streamoff size = stream.tellg();
    if (size <= 0)
        throw std::invalid_argument(std::string(kind) + " file is empty");
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(bytes.data()), size);
    if (!stream)
        throw std::invalid_argument(std::string("cannot read the ") + kind + " file");
    return bytes;
}

struct GenerateRequest
{
    std::string request_id;
    std::string session_id;
    std::vector<int32_t> prompt_tokens;
    std::shared_ptr<WorkerMultimodalPrompt> multimodal;
    GenerationOptions options;
    uint64_t prompt_count = 0;
    bool track_prefix = false;
    bool prefix_reused = false;
    uint32_t metrics_interval_ms = 0;
};

struct WorkerSession
{
    SessionPtr session;
    std::vector<int32_t> committed_tokens;
    std::vector<WorkerMediaIdentity> committed_media;
};

class Worker
{
private:
    Runtime& runtime;
    ModelPtr model;
    bool native_text_supported = false;
    uint32_t model_context_limit = 0;
    WorkerVisionInfo vision;
    std::unordered_map<std::string, WorkerSession> sessions;
    std::mutex output_mutex;
    std::thread generation_thread;
    std::atomic<bool> generation_running{false};
    std::atomic<bool> cancel_requested{false};
    std::string active_request_id;
    ProcessTelemetrySampler telemetry_sampler;
    GpuTelemetrySampler gpu_telemetry_sampler;

    // Vision encodings are deterministic per source file and chat turns resend
    // the same history images, so a small FIFO cache avoids rerunning the ViT.
    struct CachedVision
    {
        std::string key;
        std::shared_ptr<const VisOut> value;
    };

    static constexpr size_t vision_cache_limit = 8;
    mutable std::vector<CachedVision> vision_cache;

    [[nodiscard]] std::shared_ptr<const VisOut> cached_vision(const std::string& key) const
    {
        if (key.empty())
            return nullptr;
        for (const CachedVision& entry : vision_cache)
        {
            if (entry.key == key)
                return entry.value;
        }
        return nullptr;
    }

    void store_vision(const std::string& key, std::shared_ptr<const VisOut> value) const
    {
        if (key.empty())
            return;
        if (vision_cache.size() >= vision_cache_limit)
            vision_cache.erase(vision_cache.begin());
        vision_cache.push_back({key, std::move(value)});
    }

    [[nodiscard]] static uint32_t descriptor_context_limit(const MoeModelDescriptor& descriptor) noexcept
    {
        uint32_t maximum = 0;
        for (const LayerDescriptor& layer : descriptor.layers)
        {
            if (layer.attention.kind != AttentionKind::None)
                maximum = std::max(maximum, layer.attention.max_context_length);
        }
        return maximum;
    }

    [[nodiscard]] std::vector<int32_t> encode_text_ids(std::string_view text) const
    {
        auto encoded = model->encode_text(text);
        if (!encoded)
        {
            if (encoded.error().code == ErrorCode::InvalidArgument)
                throw std::invalid_argument(encoded.error().message);
            throw std::runtime_error(encoded.error().message);
        }
        return std::move(encoded).value();
    }

    void init_vision_metadata()
    {
        const VisionTokens range = model->vision_tokens();
        if (!range.enabled())
            return;
        const auto resolve_single = [this](std::string_view token) -> int32_t {
            auto encoded = model->encode_text(token);
            return encoded && encoded.value().size() == 1 ? encoded.value().front() : -1;
        };
        const int32_t img_start = resolve_single("<|img_start|>");
        const int32_t img_end = resolve_single("<|img_end|>");
        const int32_t vis_row = resolve_single("<|vis_row|>");
        if (img_start < 0 || img_end < 0 || vis_row < 0)
            return;
        vision.start_id = range.start;
        vision.count = range.count;
        vision.img_start_id = img_start;
        vision.img_end_id = img_end;
        vision.vis_row_id = vis_row;
    }

    void emit(std::string value)
    {
        const std::lock_guard<std::mutex> lock(output_mutex);
        std::cout << value << '\n'
                  << std::flush;
    }

    void emit_error(std::string_view request_id, std::string_view message, std::string_view code = "invalid_request") noexcept
    {
        try
        {
            emit(error_json(request_id, code, message).finish());
        }
        catch (...)
        {
            // Reporting failure must not prevent generation cleanup.
        }
    }

    void emit_context_overflow(std::string_view request_id, uint64_t prompt_count, uint32_t context_limit)
    {
        JsonObject result = error_json(request_id, "context_overflow", "prompt and generation budget exceed the context limit");
        result.add_uint("prompt_count", prompt_count);
        result.add_uint("context_limit", context_limit);
        emit(result.finish());
    }

    [[nodiscard]] std::string pick_special_token(int32_t expected_id, std::initializer_list<const char*> candidates) const
    {
        if (expected_id < 0)
            return {};
        for (const char* candidate : candidates)
        {
            auto encoded = model->encode_text(candidate);
            if (encoded && encoded.value().size() == 1 && encoded.value().front() == expected_id)
                return candidate;
        }
        return {};
    }

    void emit_ready()
    {
        const RuntimeInfo& info = runtime.info();
        const MoeModelDescriptor& descriptor = model->descriptor();
        const CompiledModel& compiled = model_compiled(*model);
        const EffectiveOption& effective = compiled.opt;
        const ModelMemoryPlan& memory_plan = compiled.memory_plan;
        const MmInfo& mm = model->mm_info();

        JsonObject model_json;
        model_json.add_string("model_type", descriptor.model_type);
        model_json.add_uint("vocabulary_size", descriptor.vocabulary_size);
        model_json.add_uint("hidden_size", descriptor.hidden_size);
        model_json.add_uint("layer_count", descriptor.layers.size());
        model_json.add_uint("expert_count", descriptor.expert_count);
        model_json.add_uint("experts_per_token", descriptor.experts_per_token);
        model_json.add_uint("max_context_tokens", model_context_limit);
        model_json.add_bool("native_text", native_text_supported);
        if (native_text_supported)
        {
            model_json.add_bool("plain_chat", model->plain_chat());
            model_json.add_raw("stop_tokens", json_ints(model->stop_tokens()));
        }
        if (vision.enabled())
        {
            JsonObject vision_json;
            vision_json.add_uint("start_id", vision.start_id);
            vision_json.add_uint("count", vision.count);
            vision_json.add_int("img_start_id", vision.img_start_id);
            vision_json.add_int("img_end_id", vision.img_end_id);
            vision_json.add_int("vis_row_id", vision.vis_row_id);
            model_json.add_raw("vision", vision_json.finish());
        }
        if (mm.enabled())
        {
            std::vector<std::string_view> inputs;
            if ((mm.in_mods & MmModImage) != 0)
                inputs.push_back("image");
            if ((mm.in_mods & MmModVideo) != 0)
                inputs.push_back("video");
            if ((mm.in_mods & MmModAudio) != 0)
                inputs.push_back("audio");
            std::vector<std::string_view> outputs;
            if ((mm.out_mods & MmModImage) != 0)
                outputs.push_back("image");

            JsonObject mm_json;
            mm_json.add_raw("inputs", json_strings(inputs));
            mm_json.add_raw("outputs", json_strings(outputs));
            mm_json.add_string("vision_mode", vis_mode_name(mm.vis_mode));
            mm_json.add_uint("patch", mm.patch);
            mm_json.add_uint("mel_bins", mm.mel_bins);
            mm_json.add_bool("uses_mrope", mm.uses_mrope);
            mm_json.add_bool("text_first", mm.text_first);
            model_json.add_raw("multimodal", mm_json.finish());
        }

        JsonObject resources;
        resources.add_string("backend", hybrid_mode_name(effective.hybrid_mode));
        resources.add_string("expert_memory", expert_memory_mode_name(memory_plan.selected_mode));
        resources.add_uint("host_memory_bytes", memory_plan.host_memory_budget);
        resources.add_uint("expert_cache_bytes", memory_plan.expert_cache_size);
        resources.add_uint("expert_host_layers", memory_plan.expert_host_layers);
        resources.add_uint("expert_host_bytes", memory_plan.estimated_host_expert_size);
        resources.add_uint("gpu_cache_bytes", effective.expert_gpu_cache_size);
        resources.add_uint("gpu_bank_bytes", compiled.gpu_expert_bank_size);
        resources.add_uint("io_threads", effective.num_expert_io_threads);
        resources.add_string("expert_io_mode", expert_io_mode_name(effective.expert_io_mode));
        resources.add_raw("vulkan_devices", json_uints(effective.vulkan_device_indices));

        JsonObject hardware;
        hardware.add_uint("memory_bytes", info.physical_memory_size);
        hardware.add_uint("cpu_cores", info.physical_cpu_count);
        hardware.add_uint("cpu_threads", info.num_threads);
        hardware.add_string("cpu_isa", cpu_isa_names(info.cpu_isa_flags));
        hardware.add_raw("gpus", gpu_infos_json(info.gpu_infos));

        JsonObject result = event_json("ready", {});
        result.add_string("protocol", "ncnn-moe-v3");
        result.add_raw("model", model_json.finish());
        result.add_raw("resources", resources.finish());
        result.add_raw("hardware", hardware.finish());
        emit(result.finish());
    }

    // Encodes one chat request; reasoning controls apply to Qwen4 tokenizers and
    // are ignored by other families.
    [[nodiscard]] std::vector<int32_t> encode_messages(std::string_view request,
                                                       std::string_view messages_json,
                                                       WorkerMultimodalPrompt* multimodal) const
    {
        const std::string reasoning_effort = json_string(request, "reasoning_effort").value_or("");
        const bool enable_thinking = request_bool(request, "enable_thinking", reasoning_effort != "off");
        return encode_worker_messages(messages_json, enable_thinking, multimodal, reasoning_effort,
                                      request_bool(request, "preserve_thinking", true));
    }

    [[nodiscard]] std::vector<int32_t> encode_worker_messages(std::string_view messages_json,
                                                              bool enable_thinking,
                                                              WorkerMultimodalPrompt* multimodal,
                                                              std::string_view reasoning_effort = {},
                                                              bool preserve_thinking = true) const
    {
        if (!native_text_supported)
            throw std::invalid_argument("native message input is not supported for this model");
        const std::vector<std::string_view> message_views = parse_json_array_elements(messages_json, "messages");
        if (message_views.empty())
            throw std::invalid_argument("messages must not be empty");

        const MmCfg mm = model->descriptor().mm_cfg ? *model->descriptor().mm_cfg : MmCfg{};
        std::vector<WorkerImageSlot> slots;
        struct WorkerMediaSlot
        {
            uint32_t modality = 0;
            std::string tag;
            std::string key;
            int32_t left_anchor_id = -1;
            int32_t right_anchor_id = -1;
            int32_t pad_id = -1;
            int32_t vis_row_id = -1;
            bool emit_outer_anchors = false;
            uint32_t token_count = 0;
            uint32_t grid_t = 1;
            uint32_t grid_h = 0;
            uint32_t grid_w = 0;
            std::vector<float> embeddings;
        };
        std::vector<WorkerMediaSlot> media_slots;
        std::string normalized = "[";
        bool any_structured = false;

        for (std::size_t msg_index = 0; msg_index < message_views.size(); ++msg_index)
        {
            const std::string_view item = message_views[msg_index];
            if (msg_index != 0)
                normalized.push_back(',');
            const auto role = json_string(item, "role");
            const auto content_view = find_manifest_member(item, "content");
            if (!role || !content_view)
                throw std::invalid_argument("each message requires role and content");

            if (!content_view->empty() && content_view->front() == '"')
            {
                normalized += item;
                continue;
            }
            if (content_view->empty() || content_view->front() != '[')
                throw std::invalid_argument("message content must be a string or an array of content parts");

            any_structured = true;
            std::string flattened;
            const std::vector<std::string_view> parts = parse_json_array_elements(*content_view, "content");
            for (const std::string_view part : parts)
            {
                const auto kind = json_string(part, "type");
                if (!kind)
                    throw std::invalid_argument("content part requires a type field");
                if (*kind == "text")
                {
                    const auto text = json_string(part, "text");
                    if (!text)
                        throw std::invalid_argument("text part requires a text string");
                    flattened += *text;
                }
                else if ((*kind == "image" || *kind == "video")
                         && *kind == "image"
                         && mm.vis_mode == VisMode::Discrete)
                {
                    if (!vision.enabled())
                        throw std::invalid_argument("model does not support multimodal discrete image tokens");
                    const uint32_t patch = mm.vit.patch != 0 ? mm.vit.patch : 16;
                    WorkerImageSlot slot;
                    if (find_manifest_member(part, "codes"))
                    {
                        const auto h = json_integer(part, "height");
                        const auto w = json_integer(part, "width");
                        const auto codes_i64 = json_integer_array(part, "codes");
                        if (!h || !w || !codes_i64)
                            throw std::invalid_argument("image part requires integer height, width, and codes array");
                        if (*h <= 0 || *w <= 0 || *h % patch != 0 || *w % patch != 0
                            || *h > std::numeric_limits<uint32_t>::max()
                            || *w > std::numeric_limits<uint32_t>::max())
                        {
                            throw std::invalid_argument("image height and width must be positive multiples of patch size");
                        }
                        const uint32_t grid_h = static_cast<uint32_t>(*h) / patch;
                        const uint32_t grid_w = static_cast<uint32_t>(*w) / patch;
                        if (static_cast<uint64_t>(grid_h) * grid_w != codes_i64->size())
                            throw std::invalid_argument("image codes length does not match (height/patch)*(width/patch)");
                        slot.height = static_cast<uint32_t>(*h);
                        slot.width = static_cast<uint32_t>(*w);
                        slot.codes.reserve(codes_i64->size());
                        for (const int64_t code : *codes_i64)
                        {
                            if (code < 0 || static_cast<uint64_t>(code) >= vision.count)
                                throw std::invalid_argument("image codebook index is outside model vision vocabulary");
                            slot.codes.push_back(static_cast<int32_t>(code));
                        }
                    }
                    else
                    {
                        const auto path_value = json_string(part, "path");
                        if (!path_value)
                            throw std::invalid_argument("discrete image part requires codes or path");
                        const std::vector<uint8_t> bmp = read_bytes_file(*path_value, "image");
                        auto encoded_vis = model->encode_bmp(bmp);
                        if (!encoded_vis)
                            throw std::runtime_error("discrete vision encoder failed: " + encoded_vis.error().message);
                        slot.height = encoded_vis.value().h * patch;
                        slot.width = encoded_vis.value().w * patch;
                        slot.codes = std::move(encoded_vis).value().codes;
                    }
                    const std::string tag = "__NCNN_IMG_" + std::to_string(slots.size()) + "__";
                    slots.push_back(std::move(slot));
                    flattened += "<|img_start|>";
                    flattened += tag;
                    flattened += "<|img_end|>";
                }
                else if (*kind == "image" || *kind == "video")
                {
                    const bool is_video = (*kind == "video");
                    const uint32_t req_modality = is_video ? MmModVideo : MmModImage;
                    if (mm.vis_mode != VisMode::Continuous
                        || (mm.in_mods & req_modality) == 0
                        || !mm.vit.enabled())
                    {
                        throw std::invalid_argument(is_video
                                                        ? "model does not support continuous video embeddings"
                                                        : "model does not support continuous image embeddings");
                    }
                    std::vector<std::string> paths = json_string_array(part, "paths");
                    if (paths.empty())
                    {
                        if (const auto path_value = json_string(part, "path"))
                            paths.push_back(*path_value);
                    }
                    if (paths.empty() || (!is_video && paths.size() != 1))
                        throw std::invalid_argument(*kind + " part requires BMP path or paths");

                    const int32_t pad_id = (is_video && !mm.vid_frames && mm.vid_tok >= 0) ? mm.vid_tok : mm.img_tok;
                    if (pad_id < 0)
                        throw std::invalid_argument("model vision placeholder token ID is not configured");
                    const std::string start_text = pick_special_token(mm.vis_start,
                                                                      {"<|vision_start|>", "<|image>", "<|vis_start|>"});
                    const std::string end_text = pick_special_token(mm.vis_end,
                                                                    {"<|vision_end|>", "<image|>", "<|vis_end|>"});
                    const std::string pad_text = (start_text.empty() || end_text.empty())
                                                     ? pick_special_token(pad_id, {"<image>", "<|image_pad|>", "<|image|>"})
                                                     : std::string();
                    if ((start_text.empty() || end_text.empty()) && pad_text.empty())
                        throw std::invalid_argument("cannot resolve vision delimiter token text");

                    auto append_vis_slot = [&](const VisOut& ve, const std::string& key) {
                        if (ve.emb.size() != static_cast<size_t>(ve.n_tok) * mm.vit.out_dim)
                            throw std::runtime_error("vision feature count does not match token_count * out_hidden_size");
                        WorkerMediaSlot slot;
                        slot.modality = req_modality;
                        slot.tag = "__NCNN_MM_" + std::to_string(media_slots.size()) + "__";
                        slot.key = key;
                        slot.pad_id = pad_id;
                        slot.vis_row_id = mm.vis_row;
                        slot.token_count = ve.n_tok;
                        slot.grid_t = ve.t;
                        slot.grid_h = ve.h;
                        slot.grid_w = ve.w;
                        slot.embeddings = ve.emb;
                        if (!start_text.empty() && !end_text.empty())
                        {
                            slot.left_anchor_id = mm.vis_start;
                            slot.right_anchor_id = mm.vis_end;
                            slot.emit_outer_anchors = true;
                            flattened += start_text + slot.tag + end_text;
                        }
                        else
                        {
                            slot.left_anchor_id = pad_id;
                            slot.right_anchor_id = pad_id;
                            slot.emit_outer_anchors = false;
                            flattened += pad_text + slot.tag + pad_text;
                        }
                        media_slots.push_back(std::move(slot));
                    };

                    if (!is_video || mm.vid_frames)
                    {
                        for (const std::string& p : paths)
                        {
                            const std::string key = file_media_key(p);
                            std::shared_ptr<const VisOut> encoded = cached_vision(key);
                            if (encoded == nullptr)
                            {
                                const std::vector<uint8_t> bmp = read_bytes_file(p, "image");
                                auto vis_out = model->encode_bmp(bmp);
                                if (!vis_out)
                                    throw std::runtime_error("vision encoder failed: " + vis_out.error().message);
                                encoded = std::make_shared<const VisOut>(std::move(vis_out).value());
                                store_vision(key, encoded);
                            }
                            append_vis_slot(*encoded, key);
                        }
                    }
                    else
                    {
                        std::string key;
                        for (const std::string& p : paths)
                        {
                            const std::string part_key = file_media_key(p);
                            if (part_key.empty())
                            {
                                key.clear();
                                break;
                            }
                            key += part_key;
                            key.push_back(';');
                        }
                        std::shared_ptr<const VisOut> encoded = cached_vision(key);
                        if (encoded == nullptr)
                        {
                            std::vector<std::vector<uint8_t>> bufs;
                            std::vector<std::span<const uint8_t>> spans;
                            bufs.reserve(paths.size());
                            spans.reserve(paths.size());
                            for (const std::string& p : paths)
                            {
                                bufs.push_back(read_bytes_file(p, "video frame"));
                                spans.push_back(bufs.back());
                            }
                            auto vis_out = model->encode_bmp_frames(spans);
                            if (!vis_out)
                                throw std::runtime_error("vision encoder failed: " + vis_out.error().message);
                            encoded = std::make_shared<const VisOut>(std::move(vis_out).value());
                            store_vision(key, encoded);
                        }
                        append_vis_slot(*encoded, key);
                    }
                }
                else if (*kind == "audio")
                {
                    if ((mm.in_mods & MmModAudio) == 0 || !mm.aud.enabled())
                        throw std::invalid_argument("model does not support audio input");
                    const auto path_value = json_string(part, "path");
                    if (!path_value)
                        throw std::invalid_argument("audio part requires a WAV path");
                    const std::vector<uint8_t> wav = read_bytes_file(*path_value, "audio");
                    auto aud_out = model->encode_wav(wav);
                    if (!aud_out)
                        throw std::runtime_error("audio encoder failed: " + aud_out.error().message);
                    AudOut& ae = aud_out.value();
                    if (ae.emb.size() != static_cast<size_t>(ae.n_tok) * mm.aud.out_dim)
                        throw std::runtime_error("audio feature count does not match token_count * out_hidden_size");
                    if (mm.aud_tok < 0)
                        throw std::invalid_argument("model audio token ID is not configured");

                    const std::string start_text = pick_special_token(mm.aud_start, {"<|audio_start|>", "<|audio>"});
                    const std::string end_text = pick_special_token(mm.aud_end, {"<|audio_end|>", "<audio|>"});
                    const std::string pad_text = (start_text.empty() || end_text.empty())
                                                     ? pick_special_token(mm.aud_tok, {"<|audio_pad|>", "<|audio|>"})
                                                     : std::string();
                    if ((start_text.empty() || end_text.empty()) && pad_text.empty())
                        throw std::invalid_argument("cannot resolve audio delimiter token text");

                    WorkerMediaSlot slot;
                    slot.modality = MmModAudio;
                    slot.tag = "__NCNN_MM_" + std::to_string(media_slots.size()) + "__";
                    slot.key = file_media_key(*path_value);
                    slot.pad_id = mm.aud_tok;
                    slot.token_count = ae.n_tok;
                    slot.embeddings = std::move(ae.emb);
                    if (!start_text.empty() && !end_text.empty())
                    {
                        slot.left_anchor_id = mm.aud_start;
                        slot.right_anchor_id = mm.aud_end;
                        slot.emit_outer_anchors = true;
                        flattened += start_text + slot.tag + end_text;
                    }
                    else
                    {
                        slot.left_anchor_id = mm.aud_tok;
                        slot.right_anchor_id = mm.aud_tok;
                        slot.emit_outer_anchors = false;
                        flattened += pad_text + slot.tag + pad_text;
                    }
                    media_slots.push_back(std::move(slot));
                }
                else
                {
                    throw std::invalid_argument("unsupported content part type: " + *kind);
                }
            }
            JsonObject msg_obj;
            msg_obj.add_string("role", *role);
            msg_obj.add_string("content", flattened);
            normalized += msg_obj.finish();
        }
        normalized.push_back(']');

        auto encoded = model->encode(any_structured ? std::string_view(normalized) : messages_json,
                                     enable_thinking,
                                     reasoning_effort,
                                     preserve_thinking);
        if (!encoded)
        {
            if (encoded.error().code == ErrorCode::InvalidArgument)
                throw std::invalid_argument(encoded.error().message);
            throw std::runtime_error(encoded.error().message);
        }
        std::vector<int32_t> tokens = std::move(encoded).value();
        if (slots.empty() && media_slots.empty())
            return tokens;

        const uint32_t discrete_patch = mm.vit.patch != 0 ? mm.vit.patch : 16;
        for (std::size_t slot_index = 0; slot_index < slots.size(); ++slot_index)
        {
            const WorkerImageSlot& slot = slots[slot_index];
            const std::string tag = "__NCNN_IMG_" + std::to_string(slot_index) + "__";
            const std::vector<int32_t> tag_ids = encode_text_ids(tag);
            if (tag_ids.empty())
                throw std::runtime_error("failed to encode internal image marker");

            std::vector<int32_t> pattern;
            pattern.reserve(tag_ids.size() + 2);
            pattern.push_back(vision.img_start_id);
            pattern.insert(pattern.end(), tag_ids.begin(), tag_ids.end());
            pattern.push_back(vision.img_end_id);

            auto found = std::search(tokens.begin(), tokens.end(), pattern.begin(), pattern.end());
            if (found == tokens.end())
                throw std::runtime_error("failed to splice multimodal image slot into prompt tokens");

            const std::string size_header = "height=" + std::to_string(slot.height) + " width=" + std::to_string(slot.width);
            const std::vector<int32_t> header_ids = encode_text_ids(size_header);
            if (header_ids.empty())
                throw std::runtime_error("failed to encode image size header");

            const uint32_t grid_h = slot.height / discrete_patch;
            const uint32_t grid_w = slot.width / discrete_patch;
            std::vector<int32_t> replacement;
            replacement.reserve(2 + header_ids.size() + grid_h + slot.codes.size());
            replacement.push_back(vision.img_start_id);
            replacement.insert(replacement.end(), header_ids.begin(), header_ids.end());
            for (uint32_t row = 0; row < grid_h; ++row)
            {
                replacement.push_back(vision.vis_row_id);
                const std::size_t row_base = static_cast<std::size_t>(row) * grid_w;
                for (uint32_t col = 0; col < grid_w; ++col)
                    replacement.push_back(static_cast<int32_t>(vision.start_id) + slot.codes[row_base + col]);
            }
            replacement.push_back(vision.img_end_id);

            const std::ptrdiff_t pos = std::distance(tokens.begin(), found);
            tokens.erase(tokens.begin() + pos, tokens.begin() + pos + static_cast<std::ptrdiff_t>(pattern.size()));
            tokens.insert(tokens.begin() + pos, replacement.begin(), replacement.end());
        }

        if (media_slots.empty())
            return tokens;

        struct MropeRegion
        {
            uint32_t row_begin = 0;
            uint32_t token_count = 0;
            uint32_t grid_t = 1;
            uint32_t grid_h = 0;
            uint32_t grid_w = 0;
        };
        std::vector<MropeRegion> mrope_regions;

        if (multimodal != nullptr)
        {
            multimodal->active = true;
            multimodal->hidden_size = model->descriptor().hidden_size;
        }

        for (WorkerMediaSlot& slot : media_slots)
        {
            const std::vector<int32_t> tag_ids = encode_text_ids(slot.tag);
            if (tag_ids.empty())
                throw std::runtime_error("failed to encode internal multimodal marker");
            std::vector<int32_t> pattern;
            pattern.reserve(tag_ids.size() + 2);
            pattern.push_back(slot.left_anchor_id);
            pattern.insert(pattern.end(), tag_ids.begin(), tag_ids.end());
            pattern.push_back(slot.right_anchor_id);
            auto found = std::search(tokens.begin(), tokens.end(), pattern.begin(), pattern.end());
            if (found == tokens.end())
                throw std::runtime_error("failed to splice multimodal media into prompt tokens");

            const bool use_vis_rows = slot.vis_row_id >= 0
                                      && slot.modality != MmModAudio
                                      && slot.grid_h > 0
                                      && slot.grid_w > 0
                                      && slot.token_count == slot.grid_h * slot.grid_w;
            std::vector<int32_t> replacement;
            replacement.reserve(slot.token_count + (use_vis_rows ? slot.grid_h : 0) + 2);
            if (slot.emit_outer_anchors)
                replacement.push_back(slot.left_anchor_id);
            if (use_vis_rows)
            {
                for (uint32_t r = 0; r < slot.grid_h; ++r)
                {
                    replacement.insert(replacement.end(), slot.grid_w, slot.pad_id);
                    replacement.push_back(slot.vis_row_id);
                }
            }
            else
            {
                replacement.insert(replacement.end(), slot.token_count, slot.pad_id);
            }
            if (slot.emit_outer_anchors)
                replacement.push_back(slot.right_anchor_id);

            const std::ptrdiff_t position = std::distance(tokens.begin(), found);
            tokens.erase(tokens.begin() + position,
                         tokens.begin() + position + static_cast<std::ptrdiff_t>(pattern.size()));
            tokens.insert(tokens.begin() + position, replacement.begin(), replacement.end());

            const std::ptrdiff_t delta = static_cast<std::ptrdiff_t>(replacement.size())
                                         - static_cast<std::ptrdiff_t>(pattern.size());
            const uint32_t splice_pos = static_cast<uint32_t>(position);
            if (multimodal != nullptr)
            {
                for (WorkerEmbeddingSpan& existing : multimodal->spans)
                {
                    if (existing.row_begin > splice_pos)
                        existing.row_begin = static_cast<uint32_t>(static_cast<std::ptrdiff_t>(existing.row_begin) + delta);
                }
            }
            for (MropeRegion& existing : mrope_regions)
            {
                if (existing.row_begin > splice_pos)
                    existing.row_begin = static_cast<uint32_t>(static_cast<std::ptrdiff_t>(existing.row_begin) + delta);
            }

            const uint32_t embed_start = splice_pos + (slot.emit_outer_anchors ? 1u : 0u);
            if (multimodal != nullptr)
            {
                if (use_vis_rows)
                {
                    const size_t row_elems = static_cast<size_t>(slot.grid_w) * multimodal->hidden_size;
                    for (uint32_t r = 0; r < slot.grid_h; ++r)
                    {
                        std::vector<float> slice(slot.embeddings.begin() + static_cast<std::ptrdiff_t>(r * row_elems),
                                                 slot.embeddings.begin() + static_cast<std::ptrdiff_t>((r + 1) * row_elems));
                        multimodal->spans.push_back({embed_start + r * (slot.grid_w + 1), std::move(slice), slot.modality});
                    }
                }
                else
                {
                    multimodal->spans.push_back({embed_start, std::move(slot.embeddings), slot.modality});
                }
                if (!slot.key.empty())
                    multimodal->media.push_back({slot.key, embed_start + slot.token_count});
            }
            if (!use_vis_rows && mm.uses_mrope && slot.modality != MmModAudio)
                mrope_regions.push_back({embed_start, slot.token_count, slot.grid_t, slot.grid_h, slot.grid_w});
        }

        if (multimodal != nullptr && mm.uses_mrope && !mrope_regions.empty())
        {
            std::sort(mrope_regions.begin(), mrope_regions.end(),
                      [](const MropeRegion& a, const MropeRegion& b) { return a.row_begin < b.row_begin; });
            multimodal->mrope_positions.assign(tokens.size() * 3, 0);
            int64_t current = 0;
            size_t index = 0;
            size_t region_idx = 0;
            while (index < tokens.size())
            {
                if (region_idx < mrope_regions.size() && index == mrope_regions[region_idx].row_begin)
                {
                    const MropeRegion& reg = mrope_regions[region_idx++];
                    const uint32_t llm_t = std::max<uint32_t>(1, reg.grid_t);
                    const uint32_t llm_h = std::max<uint32_t>(1, reg.grid_h);
                    const uint32_t llm_w = std::max<uint32_t>(1, reg.grid_w);
                    const uint32_t spatial_count = llm_h * llm_w;
                    const uint32_t frame_advance = std::max(llm_h, llm_w);
                    for (uint32_t token_index = 0; token_index < reg.token_count && index + token_index < tokens.size(); ++token_index)
                    {
                        const uint32_t frame = token_index / spatial_count;
                        const uint32_t spatial = token_index % spatial_count;
                        const int64_t base = current + static_cast<int64_t>(frame) * frame_advance;
                        multimodal->mrope_positions[(index + token_index) * 3] = base;
                        multimodal->mrope_positions[(index + token_index) * 3 + 1] = base + spatial / llm_w;
                        multimodal->mrope_positions[(index + token_index) * 3 + 2] = base + spatial % llm_w;
                    }
                    current += static_cast<int64_t>(llm_t) * frame_advance;
                    index += reg.token_count;
                }
                else
                {
                    multimodal->mrope_positions[index * 3] = current;
                    multimodal->mrope_positions[index * 3 + 1] = current;
                    multimodal->mrope_positions[index * 3 + 2] = current;
                    ++current;
                    ++index;
                }
            }
        }
        return tokens;
    }

    void append_extra_stop_tokens(std::string_view request, std::vector<int32_t>& stop_tokens) const
    {
        const auto extra = find_manifest_member(request, "extra_stop_tokens");
        if (!extra)
            return;
        const uint32_t vocab_size = model->descriptor().vocabulary_size;
        for (const std::string_view item : parse_json_array_elements(*extra, "extra_stop_tokens"))
        {
            int32_t resolved_id = -1;
            if (!item.empty() && item.front() == '"')
            {
                if (!native_text_supported)
                    throw std::invalid_argument("string stop tokens require native tokenizer support");
                std::size_t pos = 0;
                std::string text;
                if (!parse_json_string(item, pos, &text) || pos != item.size() || text.empty())
                    throw std::invalid_argument("extra_stop_tokens contains an invalid string");
                auto encoded = model->encode_text(text);
                if (!encoded || encoded.value().size() != 1)
                    throw std::invalid_argument("stop token string did not map to a single token ID: " + text);
                resolved_id = encoded.value().front();
            }
            else
            {
                int64_t parsed_id = -1;
                const auto res = std::from_chars(item.data(), item.data() + item.size(), parsed_id);
                if (res.ec != std::errc() || res.ptr != item.data() + item.size()
                    || parsed_id < 0 || static_cast<uint64_t>(parsed_id) >= vocab_size)
                {
                    throw std::invalid_argument("extra_stop_tokens contains an invalid token ID");
                }
                resolved_id = static_cast<int32_t>(parsed_id);
            }
            if (std::find(stop_tokens.begin(), stop_tokens.end(), resolved_id) == stop_tokens.end())
                stop_tokens.push_back(resolved_id);
        }
    }

    [[nodiscard]] static std::string reset_session_error(const SessionPtr& session) noexcept
    {
        try
        {
            auto reset = session->reset();
            return reset ? std::string() : reset.error().message;
        }
        catch (const std::exception& exception)
        {
            return exception.what();
        }
        catch (...)
        {
            return "unknown reset exception";
        }
    }

    void execute_generate(GenerateRequest request, WorkerSession& worker_session)
    {
        const SessionPtr session = worker_session.session;
        std::string pending_utf8;
        std::vector<StreamToken> pending_tokens;
        std::vector<int32_t> vis_batch;

        const auto emit_text_token = [this, &request](const StreamToken& token, std::string_view text) {
            JsonObject event = event_json("t", request.request_id);
            event.add_int("id", token.token_id);
            if (native_text_supported)
                event.add_string("s", text);
            if (token.is_stop_token)
                event.add_bool("stop", true);
            emit(event.finish());
        };
        const auto flush_pending_text = [&]() {
            for (const StreamToken& pending : pending_tokens)
                emit_text_token(pending, pending.text);
            pending_tokens.clear();
        };
        const auto flush_vis_batch = [&]() {
            if (vis_batch.empty())
                return;
            JsonObject event = event_json("v", request.request_id);
            event.add_raw("ids", json_ints(vis_batch));
            emit(event.finish());
            vis_batch.clear();
        };
        const auto fail = [&](std::string message, std::string_view code) {
            pending_utf8.clear();
            flush_pending_text();
            flush_vis_batch();
            worker_session.committed_tokens.clear();
            worker_session.committed_media.clear();
            const std::string reset_error = reset_session_error(session);
            generation_running.store(false);
            if (!reset_error.empty())
            {
                message += "; session reset failed: " + reset_error;
                code = "worker_exception";
            }
            emit_error(request.request_id, message, code);
        };

        std::mutex metrics_mutex;
        std::condition_variable metrics_condition;
        bool metrics_stop = false;
        std::exception_ptr metrics_error;
        std::thread metrics_thread;
        const auto stop_metrics = [&]() {
            if (!metrics_thread.joinable())
                return;
            {
                const std::lock_guard<std::mutex> lock(metrics_mutex);
                metrics_stop = true;
            }
            metrics_condition.notify_all();
            metrics_thread.join();
        };

        try
        {
            if (request.metrics_interval_ms != 0)
            {
                metrics_thread = std::thread([&] {
                    try
                    {
                        std::unique_lock<std::mutex> lock(metrics_mutex);
                        while (!metrics_stop)
                        {
                            metrics_condition.wait_for(lock, std::chrono::milliseconds(request.metrics_interval_ms), [&] { return metrics_stop; });
                            if (metrics_stop)
                                break;
                            lock.unlock();
                            const SessionMetrics snapshot = session->metrics();
                            JsonObject event = event_json("metrics", request.request_id);
                            event.add_raw("timing", compact_timing_json(snapshot.timing));
                            event.add_raw("cache", compact_cache_json(snapshot.generation));
                            emit(event.finish());
                            lock.lock();
                        }
                    }
                    catch (...)
                    {
                        metrics_error = std::current_exception();
                    }
                });
            }

            const TokenStreamCallback stream_callback = [this, &emit_text_token, &pending_utf8, &pending_tokens,
                                                         &flush_pending_text, &vis_batch, &flush_vis_batch](const StreamToken& token) {
                if (native_text_supported && !token.is_stop_token && vision.is_stream_visual_token(token.token_id))
                {
                    flush_pending_text();
                    pending_utf8.clear();
                    vis_batch.push_back(token.token_id);
                    if (vis_batch.size() >= 16 || token.token_id == vision.vis_row_id)
                        flush_vis_batch();
                    return !cancel_requested.load();
                }
                flush_vis_batch();
                if (!native_text_supported)
                {
                    emit_text_token(token, {});
                }
                else
                {
                    auto decoded = model->decode(token.token_id, pending_utf8);
                    if (!decoded)
                        throw std::runtime_error(decoded.error().message);
                    std::string text = std::move(decoded).value();
                    if (!pending_tokens.empty() || !pending_utf8.empty())
                    {
                        StreamToken buffered = token;
                        buffered.text = std::move(text);
                        pending_tokens.push_back(std::move(buffered));
                        if (pending_utf8.empty())
                            flush_pending_text();
                    }
                    else
                        emit_text_token(token, text);
                }
                return !cancel_requested.load();
            };
            const bool multimodal_request = request.multimodal && request.multimodal->active;
            MultimodalPrefill multimodal;
            std::vector<MultimodalEmbeddingSpan> spans;
            if (multimodal_request)
            {
                spans.reserve(request.multimodal->spans.size());
                for (const WorkerEmbeddingSpan& span : request.multimodal->spans)
                    spans.push_back({span.row_begin, span.values, span.modality});
                multimodal.embedding_spans = spans;
                multimodal.mrope_positions = request.multimodal->mrope_positions;
            }
            const SessionStatistics statistics_before = session->statistics();
            Result<GenerationResult> generated = multimodal_request
                                                     ? session->generate(request.prompt_tokens, request.options, stream_callback, {}, &multimodal)
                                                     : session->generate(request.prompt_tokens, request.options, stream_callback);
            stop_metrics();
            if (metrics_error)
                std::rethrow_exception(metrics_error);

            if (!generated)
            {
                fail(generated.error().message, error_code_name(generated.error().code));
                return;
            }

            const GenerationResult& generation = generated.value();
            flush_vis_batch();
            if (native_text_supported)
            {
                if (generation.stopped_by_callback || cancel_requested.load() || generation.stopped_by_stop_token)
                    pending_utf8.clear();
                else if (!pending_utf8.empty())
                {
                    if (!pending_tokens.empty())
                    {
                        auto decoded = model->decode(-1, pending_utf8, true);
                        if (!decoded)
                            throw std::runtime_error(decoded.error().message);
                        pending_tokens.back().text += std::move(decoded).value();
                    }
                    else
                        pending_utf8.clear();
                }
                flush_pending_text();
            }

            const uint64_t sequence_length = session->sequence_length();
            if (request.track_prefix
                && request.prompt_count <= sequence_length
                && sequence_length - request.prompt_count <= generation.tokens.size())
            {
                for (uint64_t index = 0; index < sequence_length - request.prompt_count; ++index)
                    worker_session.committed_tokens.push_back(generation.tokens[static_cast<size_t>(index)].token_id);
                if (request.multimodal && request.multimodal->active)
                    worker_session.committed_media = request.multimodal->media;
                else
                    worker_session.committed_media.clear();
            }
            else
            {
                worker_session.committed_tokens.clear();
                worker_session.committed_media.clear();
            }

            const char* stop_reason = (generation.stopped_by_callback && cancel_requested.load()) ? "cancelled"
                                      : generation.stopped_by_stop_token                          ? "stop_token"
                                      : generation.stopped_by_callback                            ? "callback"
                                                                                                  : "max_tokens";
            const SessionMetrics metrics = session->metrics();
            JsonObject done = event_json("done", request.request_id);
            done.add_string("session_id", request.session_id);
            done.add_bool("ok", true);
            done.add_uint("tokens", generation.tokens.size());
            done.add_uint("seq", sequence_length);
            done.add_bool("reused", request.prefix_reused);
            done.add_string("stop", stop_reason);
            done.add_raw("timing", compact_timing_json(metrics.timing));
            done.add_raw("cache", compact_cache_json(metrics.generation));
            JsonObject speculative;
            const SessionStatistics statistics_after = session->statistics();
            speculative.add_uint("proposals", statistics_after.speculative_proposals - statistics_before.speculative_proposals);
            speculative.add_uint("draft_tokens", statistics_after.speculative_draft_tokens - statistics_before.speculative_draft_tokens);
            speculative.add_uint("accepted_tokens", statistics_after.speculative_accepted_tokens - statistics_before.speculative_accepted_tokens);
            done.add_raw("speculative", speculative.finish());
            generation_running.store(false);
            emit(done.finish());
        }
        catch (const std::exception& exception)
        {
            stop_metrics();
            fail(exception.what(), "worker_exception");
        }
        catch (...)
        {
            stop_metrics();
            fail("unknown exception in generation", "worker_exception");
        }
    }

    [[nodiscard]] uint32_t effective_context_limit(uint32_t requested) const noexcept
    {
        if (model_context_limit == 0)
            return requested;
        return requested == 0 ? model_context_limit : std::min(model_context_limit, requested);
    }

    [[nodiscard]] WorkerSession& find_session(std::string_view session_id)
    {
        const auto iterator = sessions.find(std::string(session_id));
        if (iterator == sessions.end())
            throw std::invalid_argument("unknown session: " + std::string(session_id));
        return iterator->second;
    }

    void handle_create_session(std::string_view request)
    {
        const auto session_id = json_string(request, "session_id");
        if (!session_id || session_id->empty())
            throw std::invalid_argument("create_session requires a non-empty session_id");
        if (sessions.contains(*session_id))
            throw std::invalid_argument("session already exists: " + *session_id);
        SessionOptions options;
        options.sampling_seed = json_integer(request, "seed").value_or(0);
        options.prefill_chunk_size = request_uint(request, "prefill_chunk_size", options.prefill_chunk_size);
        options.use_speculative_context = request_bool(request, "enable_speculative_context", true);
        auto session = runtime.create_session(model, options);
        if (!session)
            throw std::runtime_error(session.error().message);
        WorkerSession entry;
        entry.session = std::move(session).value();
        sessions.emplace(*session_id, std::move(entry));
        JsonObject result = event_json("session_created", {});
        result.add_string("session_id", *session_id);
        result.add_uint("seq", 0);
        emit(result.finish());
    }

    void handle_reset(std::string_view request)
    {
        const auto session_id = json_string(request, "session_id");
        if (!session_id)
            throw std::invalid_argument("reset requires session_id");
        if (generation_running.load())
            throw std::invalid_argument("cannot reset while a generation is active; cancel it first");
        WorkerSession& worker_session = find_session(*session_id);
        worker_session.committed_tokens.clear();
        worker_session.committed_media.clear();
        auto reset = worker_session.session->reset();
        if (!reset)
        {
            emit_error("", reset.error().message, error_code_name(reset.error().code));
            return;
        }
        JsonObject result = event_json("reset", {});
        result.add_string("session_id", *session_id);
        emit(result.finish());
    }

    void handle_compact(std::string_view request)
    {
        const auto session_id = json_string(request, "session_id");
        if (!session_id)
            throw std::invalid_argument("compact requires session_id");
        if (generation_running.load())
            throw std::invalid_argument("cannot compact while a generation is active; cancel it first");
        WorkerSession& worker_session = find_session(*session_id);
        const auto messages = find_manifest_member(request, "messages");
        const auto replay = find_manifest_member(request, "replay_tokens");
        if (messages.has_value() == replay.has_value())
            throw std::invalid_argument("compact requires exactly one of messages or replay_tokens");
        std::vector<int32_t> replay_tokens;
        if (messages)
        {
            WorkerMultimodalPrompt compact_mm;
            replay_tokens = encode_messages(request, *messages, &compact_mm);
            if (compact_mm.active)
                throw std::invalid_argument("compact supports text-only message replay");
            if (replay_tokens.empty())
                throw std::invalid_argument("chat template did not produce prompt tokens");
        }
        else
            replay_tokens = request_tokens(request, "replay_tokens", false);

        const uint32_t vocabulary_size = model->descriptor().vocabulary_size;
        for (const int32_t token_id : replay_tokens)
        {
            if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocabulary_size)
                throw std::invalid_argument("replay_tokens contains an ID outside the model vocabulary");
        }
        const uint32_t context_limit = effective_context_limit(request_uint(request, "context_tokens", 0));
        if (context_limit != 0 && replay_tokens.size() > context_limit)
        {
            emit_context_overflow("", replay_tokens.size(), context_limit);
            return;
        }
        worker_session.committed_tokens.clear();
        worker_session.committed_media.clear();
        auto reset = worker_session.session->reset();
        if (!reset)
        {
            emit_error("", reset.error().message, error_code_name(reset.error().code));
            return;
        }
        if (!replay_tokens.empty())
        {
            auto replay_result = worker_session.session->prefill(replay_tokens);
            if (!replay_result)
            {
                const std::string reset_error = reset_session_error(worker_session.session);
                const std::string message = reset_error.empty()
                                                ? replay_result.error().message
                                                : replay_result.error().message + "; session reset failed: " + reset_error;
                const char* code = reset_error.empty() ? error_code_name(replay_result.error().code) : "worker_exception";
                emit_error("", message, code);
                return;
            }
        }
        if (messages)
            worker_session.committed_tokens = std::move(replay_tokens);
        JsonObject result = event_json("compacted", {});
        result.add_string("session_id", *session_id);
        result.add_uint("seq", worker_session.session->sequence_length());
        emit(result.finish());
    }

    void handle_stats(std::string_view request)
    {
        const auto session_id = json_string(request, "session_id");
        if (!session_id)
            throw std::invalid_argument("stats requires session_id");
        WorkerSession& worker_session = find_session(*session_id);
        const auto messages = find_manifest_member(request, "messages");
        std::vector<int32_t> prompt_tokens;
        if (messages)
            prompt_tokens = encode_messages(request, *messages, nullptr);
        const SessionMetrics metrics = worker_session.session->metrics();
        JsonObject result = event_json("stats", {});
        result.add_string("session_id", *session_id);
        result.add_uint("seq", worker_session.session->sequence_length());
        if (messages)
            result.add_uint("prompt_count", prompt_tokens.size());
        result.add_raw("timing", compact_timing_json(metrics.timing));
        result.add_raw("generation", detailed_expert_metrics_json(metrics.generation));
        result.add_raw("cumulative", detailed_expert_metrics_json(metrics.cumulative));
        result.add_uint("kv_cache_logical_bytes", metrics.cumulative.kv_cache_logical_size);
        result.add_uint("kv_cache_allocated_bytes", metrics.cumulative.kv_cache_allocated_size);
        result.add_raw("process", process_telemetry_json(telemetry_sampler));
        result.add_raw("gpu", gpu_telemetry_json(gpu_telemetry_sampler));
        emit(result.finish());
    }

    void parse_generation_options(std::string_view request, bool messages, GenerateRequest& parsed) const
    {
        SamplingOptions& sampling = parsed.options.sampling;
        parsed.options.max_new_tokens = request_uint(request, "max_new_tokens", parsed.options.max_new_tokens);
        parsed.options.use_speculative = request_bool(request, "enable_speculative", false);
        if (find_manifest_member(request, "stop_tokens"))
            parsed.options.stop_tokens = request_tokens(request, "stop_tokens", false);
        else if (messages)
            parsed.options.stop_tokens = model->stop_tokens();
        append_extra_stop_tokens(request, parsed.options.stop_tokens);

        sampling.temperature = request_float(request, "temperature", 0.0f);
        sampling.top_k = request_uint(request, "top_k", sampling.top_k);
        sampling.top_p = request_float(request, "top_p", sampling.top_p);
        sampling.min_p = request_float(request, "min_p", sampling.min_p);
        if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.0f)
            throw std::invalid_argument("temperature must be finite and non-negative");
        if (!std::isfinite(sampling.top_p) || sampling.top_p <= 0.0f || sampling.top_p > 1.0f)
            throw std::invalid_argument("top_p must be in the range (0, 1]");
        if (!std::isfinite(sampling.min_p) || sampling.min_p < 0.0f || sampling.min_p > 1.0f)
            throw std::invalid_argument("min_p must be in the range [0, 1]");
        parsed.metrics_interval_ms = request_uint(request, "metrics_interval_ms", 0);
    }

    [[nodiscard]] bool prepare_generation(GenerateRequest& parsed, WorkerSession& worker_session,
                                          std::vector<int32_t>& full_prompt, bool messages,
                                          uint32_t requested_limit)
    {
        const uint32_t context_limit = effective_context_limit(requested_limit);
        if (messages)
            parsed.prompt_count = full_prompt.size();
        else
        {
            const uint64_t sequence_length = worker_session.session->sequence_length();
            if (parsed.prompt_tokens.size() > std::numeric_limits<uint64_t>::max() - sequence_length)
                throw std::invalid_argument("prompt token count exceeds the uint64 range");
            parsed.prompt_count = sequence_length + parsed.prompt_tokens.size();
        }
        if (parsed.options.max_new_tokens == 0)
        {
            if (context_limit == 0 || parsed.prompt_count >= context_limit)
            {
                if (context_limit != 0)
                {
                    emit_context_overflow(parsed.request_id, parsed.prompt_count, context_limit);
                    return false;
                }
                throw std::invalid_argument("unlimited generation requires a known remaining context");
            }
            parsed.options.max_new_tokens = static_cast<uint32_t>(context_limit - parsed.prompt_count);
        }
        if (context_limit != 0
            && (parsed.prompt_count > context_limit
                || parsed.options.max_new_tokens > context_limit - parsed.prompt_count))
        {
            emit_context_overflow(parsed.request_id, parsed.prompt_count, context_limit);
            return false;
        }
        if (!messages)
        {
            worker_session.committed_tokens.clear();
            worker_session.committed_media.clear();
            return true;
        }

        const std::vector<int32_t>& committed = worker_session.committed_tokens;
        const uint64_t sequence_length = worker_session.session->sequence_length();
        bool reusable = !committed.empty()
                        && committed.size() == sequence_length
                        && full_prompt.size() > committed.size()
                        && std::equal(committed.begin(), committed.end(), full_prompt.begin());
        if (reusable && parsed.multimodal && parsed.multimodal->active)
        {
            const size_t prefix = committed.size();
            const uint32_t hidden_size = parsed.multimodal->hidden_size;
            for (const WorkerEmbeddingSpan& span : parsed.multimodal->spans)
            {
                const size_t rows = hidden_size == 0 ? 0 : span.values.size() / hidden_size;
                if (rows == 0)
                    continue;
                const size_t span_end = static_cast<size_t>(span.row_begin) + rows;
                if (span.row_begin < prefix && span_end > prefix)
                {
                    reusable = false;
                    break;
                }
            }
            if (reusable)
            {
                // Reused KV rows still carry the historical embeddings, so their
                // source tensors must match what was committed with the prefix.
                const auto historical = [prefix](const std::vector<WorkerMediaIdentity>& media) {
                    std::vector<WorkerMediaIdentity> subset;
                    for (const WorkerMediaIdentity& identity : media)
                    {
                        if (identity.row_end <= prefix)
                            subset.push_back(identity);
                    }
                    return subset;
                };
                reusable = historical(worker_session.committed_media) == historical(parsed.multimodal->media);
            }
            if (reusable)
            {
                // Only media in the delta needs embeddings; historical spans are
                // already represented in the committed KV state.
                std::vector<WorkerEmbeddingSpan> delta_spans;
                delta_spans.reserve(parsed.multimodal->spans.size());
                for (WorkerEmbeddingSpan& span : parsed.multimodal->spans)
                {
                    const size_t rows = hidden_size == 0 ? 0 : span.values.size() / hidden_size;
                    if (rows == 0 || static_cast<size_t>(span.row_begin) + rows <= prefix)
                        continue;
                    span.row_begin = static_cast<uint32_t>(static_cast<size_t>(span.row_begin) - prefix);
                    delta_spans.push_back(std::move(span));
                }
                parsed.multimodal->spans = std::move(delta_spans);
                if (!parsed.multimodal->mrope_positions.empty())
                {
                    if (parsed.multimodal->mrope_positions.size() == full_prompt.size() * 3)
                    {
                        const int64_t* begin = parsed.multimodal->mrope_positions.data() + prefix * 3;
                        parsed.multimodal->mrope_positions.assign(begin, begin + (full_prompt.size() - prefix) * 3);
                    }
                    else
                    {
                        parsed.multimodal->mrope_positions.clear();
                    }
                }
                // Keep the non-speculative multimodal prefill path even for a
                // text-only delta: the committed KV holds embedding rows.
                parsed.multimodal->active = true;
            }
        }
        parsed.prefix_reused = reusable;
        if (parsed.prefix_reused)
        {
            parsed.prompt_tokens.assign(full_prompt.begin() + static_cast<std::ptrdiff_t>(committed.size()),
                                        full_prompt.end());
        }
        else
        {
            auto reset = worker_session.session->reset();
            if (!reset)
            {
                worker_session.committed_tokens.clear();
                worker_session.committed_media.clear();
                emit_error(parsed.request_id, reset.error().message, error_code_name(reset.error().code));
                return false;
            }
            worker_session.committed_tokens.clear();
            worker_session.committed_media.clear();
            parsed.prompt_tokens = std::move(full_prompt);
        }
        worker_session.committed_tokens.insert(worker_session.committed_tokens.end(),
                                               parsed.prompt_tokens.begin(), parsed.prompt_tokens.end());
        parsed.track_prefix = true;
        return true;
    }

    void handle_generate(std::string_view request)
    {
        if (generation_running.load())
            throw std::invalid_argument("only one generation can run at a time; cancel it first");
        if (generation_thread.joinable())
            generation_thread.join();
        GenerateRequest parsed;
        parsed.request_id = json_string(request, "request_id").value_or("generate");
        parsed.session_id = json_string(request, "session_id").value_or("main");
        const auto messages = find_manifest_member(request, "messages");
        const auto prompt = find_manifest_member(request, "prompt_tokens");
        if (messages.has_value() == prompt.has_value())
            throw std::invalid_argument("generate requires exactly one of messages or prompt_tokens");
        std::vector<int32_t> full_prompt;
        WorkerMultimodalPrompt multimodal;
        if (messages)
        {
            full_prompt = encode_messages(request, *messages, &multimodal);
            if (full_prompt.empty())
                throw std::invalid_argument("chat template did not produce prompt tokens");
            if (multimodal.active)
                parsed.multimodal = std::make_shared<WorkerMultimodalPrompt>(std::move(multimodal));
            if (find_manifest_member(request, "assistant_prefix"))
            {
                const auto prefix = json_string(request, "assistant_prefix");
                if (!prefix)
                    throw std::invalid_argument("assistant_prefix must be a string");
                const std::vector<int32_t> prefix_ids = prefix->empty() ? std::vector<int32_t>() : encode_text_ids(*prefix);
                full_prompt.insert(full_prompt.end(), prefix_ids.begin(), prefix_ids.end());
            }
        }
        else
        {
            parsed.prompt_tokens = request_tokens(request, "prompt_tokens", true);
            const uint32_t vocabulary_size = model->descriptor().vocabulary_size;
            for (const int32_t token_id : parsed.prompt_tokens)
            {
                if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocabulary_size)
                    throw std::invalid_argument("prompt_tokens contains an ID outside the model vocabulary");
            }
        }
        parse_generation_options(request, messages.has_value(), parsed);
        WorkerSession& worker_session = find_session(parsed.session_id);
        const uint32_t requested_limit = request_uint(request, "context_tokens", 0);
        if (!prepare_generation(parsed, worker_session, full_prompt, messages.has_value(), requested_limit))
            return;
        active_request_id = parsed.request_id;
        const std::string request_id = parsed.request_id;
        cancel_requested.store(false);
        generation_running.store(true);
        try
        {
            generation_thread = std::thread(&Worker::execute_generate, this, std::move(parsed), std::ref(worker_session));
        }
        catch (...)
        {
            worker_session.committed_tokens.clear();
            worker_session.committed_media.clear();
            generation_running.store(false);
            active_request_id.clear();
            emit_error(request_id, "could not start generation thread", "worker_exception");
        }
    }

    void handle_decode_image(std::string_view request)
    {
        const std::string request_id = json_string(request, "request_id").value_or("decode_image");
        const auto h = json_integer(request, "height");
        const auto w = json_integer(request, "width");
        const auto codes_i64 = json_integer_array(request, "codes");
        const auto out_path = json_string(request, "path");
        if (!h || !w || !codes_i64 || !out_path || out_path->empty() || *h <= 0 || *w <= 0
            || *h > std::numeric_limits<uint32_t>::max()
            || *w > std::numeric_limits<uint32_t>::max())
        {
            throw std::invalid_argument("decode_image requires positive height, width, codes array, and output BMP path");
        }
        std::vector<int32_t> codes;
        codes.reserve(codes_i64->size());
        for (const int64_t code : *codes_i64)
        {
            if (code < std::numeric_limits<int32_t>::min() || code > std::numeric_limits<int32_t>::max())
                throw std::invalid_argument("decode_image codes contains an out-of-range integer");
            codes.push_back(static_cast<int32_t>(code));
        }
        auto decoded = model->decode_bmp(codes, static_cast<uint32_t>(*h), static_cast<uint32_t>(*w));
        if (!decoded)
        {
            emit_error(request_id, decoded.error().message, error_code_name(decoded.error().code));
            return;
        }
        const std::vector<uint8_t>& bmp = decoded.value();
        std::ofstream out(native_path(*out_path), std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("cannot open decode_image output file: " + *out_path);
        out.write(reinterpret_cast<const char*>(bmp.data()), static_cast<std::streamsize>(bmp.size()));
        if (!out)
            throw std::runtime_error("cannot write decode_image output file: " + *out_path);

        JsonObject result = event_json("decoded_image", request_id);
        result.add_bool("ok", true);
        result.add_uint("height", static_cast<uint64_t>(*h));
        result.add_uint("width", static_cast<uint64_t>(*w));
        result.add_uint("bytes", bmp.size());
        result.add_string("path", *out_path);
        emit(result.finish());
    }

    void handle_cancel(std::string_view request)
    {
        const std::string request_id = json_string(request, "request_id").value_or("");
        if (!generation_running.load())
            throw std::invalid_argument("no generation is active");
        if (!request_id.empty() && request_id != active_request_id)
            throw std::invalid_argument("request_id does not match the active generation");
        cancel_requested.store(true);
        emit(event_json("cancel_requested", request_id).finish());
    }

public:
    Worker(Runtime& _runtime, ModelPtr _model)
        : runtime(_runtime), model(std::move(_model)), gpu_telemetry_sampler(runtime.info(), model_compiled(*model).opt)
    {
        model_context_limit = descriptor_context_limit(model->descriptor());
        native_text_supported = !model->stop_tokens().empty();
        if (native_text_supported)
            init_vision_metadata();
        (void)telemetry_sampler.sample();
        emit_ready();
    }

    ~Worker()
    {
        cancel_requested.store(true);
        if (generation_thread.joinable())
            generation_thread.join();
    }

    int run()
    {
        std::string line;
        while (std::getline(std::cin, line))
        {
            if (generation_thread.joinable() && !generation_running.load())
                generation_thread.join();
            if (line.empty())
                continue;
            try
            {
                std::size_t position = skip_space(line, 0);
                if (position == line.size() || line[position] != '{'
                    || !parse_json_value(line, position) || skip_space(line, position) != line.size())
                    throw std::invalid_argument("request must be a UTF-8 JSON object");
                const auto operation = json_string(line, "op");
                if (!operation)
                    throw std::invalid_argument("request requires an op string");
                if (*operation == "create_session")
                    handle_create_session(line);
                else if (*operation == "generate")
                    handle_generate(line);
                else if (*operation == "reset")
                    handle_reset(line);
                else if (*operation == "compact")
                    handle_compact(line);
                else if (*operation == "stats")
                    handle_stats(line);
                else if (*operation == "cancel")
                    handle_cancel(line);
                else if (*operation == "decode_image")
                    handle_decode_image(line);
                else if (*operation == "shutdown")
                {
                    cancel_requested.store(true);
                    if (generation_thread.joinable())
                        generation_thread.join();
                    emit(event_json("shutdown", {}).finish());
                    return 0;
                }
                else
                    throw std::invalid_argument("unknown op: " + *operation);
            }
            catch (const std::exception& exception)
            {
                const auto request_id = json_string(line, "request_id").value_or("");
                const auto* invalid_argument = dynamic_cast<const std::invalid_argument*>(&exception);
                emit_error(request_id,
                           exception.what(),
                           invalid_argument ? "invalid_request" : "worker_exception");
            }
        }
        cancel_requested.store(true);
        if (generation_thread.joinable())
            generation_thread.join();
        return 0;
    }
};

static void print_usage(const char* executable)
{
    std::cerr << "usage: " << executable << " <model-directory> [options]\n"
              << "  --backend auto|cpu|hybrid\n"
              << "  --device N[,N...]\n"
              << "  --memory-mb N\n"
              << "  --expert-cache-mb N\n"
              << "  --gpu-cache-mb N\n"
              << "  --expert-host-layers N\n"
              << "  --expert-memory auto|eager|on-demand\n"
              << "  --expert-io-mode auto|mmap|direct|buffered\n"
              << "  --io-threads N\n";
}

static void print_json_error(std::string_view code, std::string_view message)
{
    std::cout << error_json({}, code, message).finish() << '\n'
              << std::flush;
}

} // namespace moe
} // namespace ncnn

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        ncnn::moe::print_usage(argv[0]);
        return 2;
    }
    try
    {
        const ncnn::moe::Option opt = ncnn::moe::parse_options(argc, argv, 2);
        ncnn::moe::Runtime runtime;
        auto model = runtime.load_model(std::filesystem::path(argv[1]), opt);
        if (!model)
        {
            ncnn::moe::print_json_error(ncnn::moe::error_code_name(model.error().code), model.error().message);
            return 1;
        }
        ncnn::moe::Worker worker(runtime, std::move(model).value());
        return worker.run();
    }
    catch (const std::exception& exception)
    {
        ncnn::moe::print_json_error("invalid_arguments", exception.what());
        return 2;
    }
}
