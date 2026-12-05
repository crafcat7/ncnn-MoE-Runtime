#include "engine/cpu.h"
#include "engine/graphresources.h"
#include "graph/compiledmodel.h"
#include "internal/gputelemetry.h"
#include "kernels/bfloat16.h"
#include "models/json.h"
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
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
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
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace ncnn {
namespace moe {

static std::string uint_array_json(const std::vector<uint32_t>& values)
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

static std::string int_array_json(const std::vector<int32_t>& values)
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
    result.add_optional_double("prompt_tps", timing.prompt_tokens_per_second);
    result.add_optional_double("gen_tps", timing.generation_tokens_per_second);
    if (timing.ttft_microseconds)
        result.add_double("ttft_ms", static_cast<double>(*timing.ttft_microseconds) / 1000.0);
    else
        result.add_null("ttft_ms");
    if (timing.tpot_microseconds)
        result.add_double("tpot_ms", *timing.tpot_microseconds / 1000.0);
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

struct GenerateRequest
{
    std::string request_id;
    std::string session_id;
    std::vector<int32_t> prompt_tokens;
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
};

class Worker
{
private:
    Runtime& runtime;
    ModelPtr model;
    bool native_text_supported = false;
    WorkerVisionInfo vision;
    std::unordered_map<std::string, WorkerSession> sessions;
    std::mutex output_mutex;
    std::thread generation_thread;
    std::atomic<bool> generation_running{false};
    std::atomic<bool> cancel_requested{false};
    std::string active_request_id;
    ProcessTelemetrySampler telemetry_sampler;
    GpuTelemetrySampler gpu_telemetry_sampler;

    void init_vision_metadata()
    {
        const VisionTokenRange range = model->vision_token_range();
        if (!range.enabled())
            return;
        auto resolve_single = [this](std::string_view tok) -> int32_t {
            auto encoded = model->encode_text(tok);
            if (!encoded || encoded.value().size() != 1)
                return -1;
            return encoded.value().front();
        };
        const int32_t img_start = resolve_single("<|img_start|>");
        const int32_t img_end = resolve_single("<|img_end|>");
        const int32_t vis_row = resolve_single("<|vis_row|>");
        if (img_start >= 0 && img_end >= 0 && vis_row >= 0)
        {
            vision.start_id = range.start;
            vision.count = range.count;
            vision.img_start_id = img_start;
            vision.img_end_id = img_end;
            vision.vis_row_id = vis_row;
        }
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
            JsonObject result;
            result.add_string("e", "error");
            if (!request_id.empty())
                result.add_string("request_id", request_id);
            result.add_string("code", code);
            result.add_string("message", message);
            emit(result.finish());
        }
        catch (...)
        {
            // Reporting failure must not prevent generation cleanup.
        }
    }

    void emit_context_overflow(std::string_view request_id, uint64_t prompt_count, uint32_t context_limit)
    {
        JsonObject result;
        result.add_string("e", "error");
        if (!request_id.empty())
            result.add_string("request_id", request_id);
        result.add_string("code", "context_overflow");
        result.add_string("message", "prompt and generation budget exceed the context limit");
        result.add_uint("prompt_count", prompt_count);
        result.add_uint("context_limit", context_limit);
        emit(result.finish());
    }

    [[nodiscard]] uint32_t maximum_context_tokens() const
    {
        uint32_t maximum = 0;
        for (const LayerDescriptor& layer : model->descriptor().layers)
        {
            if (layer.attention.kind != AttentionKind::None)
                maximum = std::max(maximum, layer.attention.max_context_length);
        }
        return maximum;
    }

    void emit_ready()
    {
        const RuntimeInfo& info = runtime.info();
        const EffectiveOption& effective = model_compiled(*model).opt;
        const ModelMemoryPlan& memory_plan = model_compiled(*model).memory_plan;

        JsonObject model_json;
        model_json.add_string("model_type", model->descriptor().model_type);
        model_json.add_uint("vocabulary_size", model->descriptor().vocabulary_size);
        model_json.add_uint("hidden_size", model->descriptor().hidden_size);
        model_json.add_uint("layer_count", model->descriptor().layers.size());
        model_json.add_uint("expert_count", model->descriptor().expert_count);
        model_json.add_uint("experts_per_token", model->descriptor().experts_per_token);
        model_json.add_uint("max_context_tokens", maximum_context_tokens());
        model_json.add_bool("native_text", native_text_supported);
        if (native_text_supported)
        {
            model_json.add_bool("plain_chat", model->plain_chat());
            model_json.add_raw("stop_tokens", int_array_json(model->stop_tokens()));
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

        JsonObject resources;
        resources.add_string("backend", hybrid_mode_name(effective.hybrid_mode));
        resources.add_string("expert_memory", expert_memory_mode_name(memory_plan.selected_mode));
        resources.add_uint("host_memory_bytes", memory_plan.host_memory_budget);
        resources.add_uint("expert_cache_bytes", memory_plan.expert_cache_size);
        resources.add_uint("gpu_cache_bytes", effective.expert_gpu_cache_size);
        resources.add_uint("gpu_bank_bytes", model_compiled(*model).gpu_expert_bank_size);
        resources.add_uint("io_threads", effective.num_expert_io_threads);
        resources.add_string("expert_io_mode", expert_io_mode_name(effective.expert_io_mode));
        resources.add_raw("vulkan_devices", uint_array_json(effective.vulkan_device_indices));

        JsonObject hardware;
        hardware.add_uint("memory_bytes", info.physical_memory_size);
        hardware.add_uint("cpu_cores", info.physical_cpu_count);
        hardware.add_uint("cpu_threads", info.num_threads);
        hardware.add_string("cpu_isa", cpu_isa_names(info.cpu_isa_flags));
        hardware.add_raw("gpus", gpu_infos_json(info.gpu_infos));

        JsonObject result;
        result.add_string("e", "ready");
        result.add_string("protocol", "ncnn-moe-v3");
        result.add_raw("model", model_json.finish());
        result.add_raw("resources", resources.finish());
        result.add_raw("hardware", hardware.finish());
        emit(result.finish());
    }

    [[nodiscard]] std::vector<int32_t> encode_worker_messages(std::string_view messages_json,
                                                              bool enable_thinking) const
    {
        if (!native_text_supported)
            throw std::invalid_argument("native message input is not supported for this model");
        const std::vector<std::string_view> message_views = parse_json_array_elements(messages_json, "messages");
        if (message_views.empty())
            throw std::invalid_argument("messages must not be empty");

        std::vector<WorkerImageSlot> slots;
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
                else if (*kind == "image")
                {
                    if (!vision.enabled())
                        throw std::invalid_argument("model does not support multimodal image input tokens");
                    const auto h = json_integer(part, "height");
                    const auto w = json_integer(part, "width");
                    const auto codes_i64 = json_integer_array(part, "codes");
                    if (!h || !w || !codes_i64)
                        throw std::invalid_argument("image part requires integer height, width, and codes array");
                    if (*h <= 0 || *w <= 0 || *h % 16 != 0 || *w % 16 != 0
                        || *h > std::numeric_limits<uint32_t>::max()
                        || *w > std::numeric_limits<uint32_t>::max())
                    {
                        throw std::invalid_argument("image height and width must be positive multiples of 16");
                    }
                    const uint32_t grid_h = static_cast<uint32_t>(*h) / 16;
                    const uint32_t grid_w = static_cast<uint32_t>(*w) / 16;
                    if (static_cast<uint64_t>(grid_h) * grid_w != codes_i64->size())
                        throw std::invalid_argument("image codes length does not match (height/16)*(width/16)");
                    WorkerImageSlot slot;
                    slot.height = static_cast<uint32_t>(*h);
                    slot.width = static_cast<uint32_t>(*w);
                    slot.codes.reserve(codes_i64->size());
                    for (const int64_t code : *codes_i64)
                    {
                        if (code < 0 || static_cast<uint64_t>(code) >= vision.count)
                            throw std::invalid_argument("image codebook index is outside model vision vocabulary");
                        slot.codes.push_back(static_cast<int32_t>(code));
                    }
                    const std::string tag = "__NCNN_IMG_" + std::to_string(slots.size()) + "__";
                    slots.push_back(std::move(slot));
                    flattened += "<|img_start|>";
                    flattened += tag;
                    flattened += "<|img_end|>";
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

        auto encoded = model->encode(any_structured ? std::string_view(normalized) : messages_json, enable_thinking);
        if (!encoded)
        {
            if (encoded.error().code == ErrorCode::InvalidArgument)
                throw std::invalid_argument(encoded.error().message);
            throw std::runtime_error(encoded.error().message);
        }
        std::vector<int32_t> tokens = std::move(encoded).value();
        if (slots.empty())
            return tokens;

        for (std::size_t slot_index = 0; slot_index < slots.size(); ++slot_index)
        {
            const WorkerImageSlot& slot = slots[slot_index];
            const std::string tag = "__NCNN_IMG_" + std::to_string(slot_index) + "__";
            auto tag_ids_res = model->encode_text(tag);
            if (!tag_ids_res || tag_ids_res.value().empty())
                throw std::runtime_error("failed to encode internal image marker");
            const std::vector<int32_t>& tag_ids = tag_ids_res.value();

            std::vector<int32_t> pattern;
            pattern.reserve(tag_ids.size() + 2);
            pattern.push_back(vision.img_start_id);
            pattern.insert(pattern.end(), tag_ids.begin(), tag_ids.end());
            pattern.push_back(vision.img_end_id);

            auto found = std::search(tokens.begin(), tokens.end(), pattern.begin(), pattern.end());
            if (found == tokens.end())
                throw std::runtime_error("failed to splice multimodal image slot into prompt tokens");

            const std::string size_header = "height=" + std::to_string(slot.height) + " width=" + std::to_string(slot.width);
            auto header_ids_res = model->encode_text(size_header);
            if (!header_ids_res || header_ids_res.value().empty())
                throw std::runtime_error("failed to encode image size header");
            const std::vector<int32_t>& header_ids = header_ids_res.value();

            const uint32_t grid_h = slot.height / 16;
            const uint32_t grid_w = slot.width / 16;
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
        return tokens;
    }

    void append_extra_stop_tokens(std::string_view request, std::vector<int32_t>& stop_tokens) const
    {
        const auto extra = find_manifest_member(request, "extra_stop_tokens");
        if (!extra)
            return;
        const uint32_t vocab_size = model->descriptor().vocabulary_size;
        const std::vector<std::string_view> items = parse_json_array_elements(*extra, "extra_stop_tokens");
        for (const std::string_view item : items)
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

    void execute_generate(GenerateRequest request, WorkerSession& worker_session)
    {
        const SessionPtr session = worker_session.session;
        std::string pending_utf8;
        std::vector<StreamToken> pending_tokens;
        std::vector<int32_t> vis_batch;

        const auto emit_text_token = [this, &request](const StreamToken& token, std::string_view text) {
            JsonObject event;
            event.add_string("e", "t");
            event.add_string("request_id", request.request_id);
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
            JsonObject event;
            event.add_string("e", "v");
            event.add_string("request_id", request.request_id);
            event.add_raw("ids", int_array_json(vis_batch));
            emit(event.finish());
            vis_batch.clear();
        };
        const auto reset_session = [&]() -> std::string {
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
        };

        try
        {
            std::mutex metrics_mutex;
            std::condition_variable metrics_condition;
            bool metrics_stop = false;
            std::exception_ptr metrics_error;
            struct MetricsThread
            {
                std::mutex& mutex;
                std::condition_variable& condition;
                bool& stop;
                std::thread thread;

                void finish()
                {
                    if (!thread.joinable())
                        return;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        stop = true;
                    }
                    condition.notify_all();
                    thread.join();
                }

                ~MetricsThread()
                {
                    finish();
                }
            } metrics_thread{metrics_mutex, metrics_condition, metrics_stop, {}};

            if (request.metrics_interval_ms != 0)
            {
                metrics_thread.thread = std::thread([&] {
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
                            JsonObject ev;
                            ev.add_string("e", "metrics");
                            ev.add_string("request_id", request.request_id);
                            ev.add_raw("timing", compact_timing_json(snapshot.timing));
                            ev.add_raw("cache", compact_cache_json(snapshot.generation));
                            emit(ev.finish());
                            lock.lock();
                        }
                    }
                    catch (...)
                    {
                        metrics_error = std::current_exception();
                    }
                });
            }

            auto generated = session->generate(request.prompt_tokens,
                                               request.options,
                                               [this, &emit_text_token, &pending_utf8, &pending_tokens,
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
                                               });
            metrics_thread.finish();
            if (metrics_error)
                std::rethrow_exception(metrics_error);

            if (!generated)
            {
                pending_utf8.clear();
                flush_pending_text();
                flush_vis_batch();
                worker_session.committed_tokens.clear();
                const std::string reset_error = reset_session();
                generation_running.store(false);
                if (reset_error.empty())
                    emit_error(request.request_id, generated.error().message, error_code_name(generated.error().code));
                else
                    emit_error(request.request_id,
                               generated.error().message + "; session reset failed: " + reset_error,
                               "worker_exception");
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
            }
            else
                worker_session.committed_tokens.clear();

            const char* stop_reason = (generation.stopped_by_callback && cancel_requested.load()) ? "cancelled"
                                      : generation.stopped_by_stop_token                          ? "stop_token"
                                      : generation.stopped_by_callback                            ? "callback"
                                                                                                  : "max_tokens";
            const SessionMetrics metrics = session->metrics();
            JsonObject done;
            done.add_string("e", "done");
            done.add_string("request_id", request.request_id);
            done.add_string("session_id", request.session_id);
            done.add_bool("ok", true);
            done.add_uint("tokens", generation.tokens.size());
            done.add_uint("seq", sequence_length);
            done.add_bool("reused", request.prefix_reused);
            done.add_string("stop", stop_reason);
            done.add_raw("timing", compact_timing_json(metrics.timing));
            done.add_raw("cache", compact_cache_json(metrics.generation));
            std::string response = done.finish();
            generation_running.store(false);
            emit(std::move(response));
        }
        catch (const std::exception& exception)
        {
            pending_utf8.clear();
            flush_pending_text();
            flush_vis_batch();
            worker_session.committed_tokens.clear();
            const std::string reset_error = reset_session();
            generation_running.store(false);
            if (reset_error.empty())
                emit_error(request.request_id, exception.what(), "worker_exception");
            else
                emit_error(request.request_id,
                           std::string(exception.what()) + "; session reset failed: " + reset_error,
                           "worker_exception");
        }
        catch (...)
        {
            pending_utf8.clear();
            flush_pending_text();
            flush_vis_batch();
            worker_session.committed_tokens.clear();
            const std::string reset_error = reset_session();
            generation_running.store(false);
            if (reset_error.empty())
                emit_error(request.request_id, "unknown exception in generation", "worker_exception");
            else
                emit_error(request.request_id,
                           "unknown exception in generation; session reset failed: " + reset_error,
                           "worker_exception");
        }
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
        JsonObject result;
        result.add_string("e", "session_created");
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
        const auto iterator = sessions.find(*session_id);
        if (iterator == sessions.end())
            throw std::invalid_argument("unknown session: " + *session_id);
        iterator->second.committed_tokens.clear();
        auto reset = iterator->second.session->reset();
        if (!reset)
        {
            emit_error("", reset.error().message, error_code_name(reset.error().code));
            return;
        }
        JsonObject result;
        result.add_string("e", "reset");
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
        const auto iterator = sessions.find(*session_id);
        if (iterator == sessions.end())
            throw std::invalid_argument("unknown session: " + *session_id);
        WorkerSession& worker_session = iterator->second;
        const auto messages = find_manifest_member(request, "messages");
        const auto replay = find_manifest_member(request, "replay_tokens");
        if (messages.has_value() == replay.has_value())
            throw std::invalid_argument("compact requires exactly one of messages or replay_tokens");
        bool native_messages = false;
        std::vector<int32_t> replay_tokens;
        if (messages)
        {
            const bool thinking = request_bool(request, "enable_thinking", true);
            replay_tokens = encode_worker_messages(*messages, thinking);
            if (replay_tokens.empty())
                throw std::invalid_argument("chat template did not produce prompt tokens");
            native_messages = true;
        }
        else
            replay_tokens = request_tokens(request, "replay_tokens", false);

        const uint32_t vocabulary_size = model->descriptor().vocabulary_size;
        for (const int32_t token_id : replay_tokens)
        {
            if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocabulary_size)
                throw std::invalid_argument("replay_tokens contains an ID outside the model vocabulary");
        }
        const uint32_t model_limit = maximum_context_tokens();
        const uint32_t requested_limit = request_uint(request, "context_tokens", 0);
        const uint32_t context_limit = model_limit == 0       ? requested_limit
                                       : requested_limit == 0 ? model_limit
                                                              : std::min(model_limit, requested_limit);
        if (context_limit != 0 && replay_tokens.size() > context_limit)
        {
            emit_context_overflow("", replay_tokens.size(), context_limit);
            return;
        }
        worker_session.committed_tokens.clear();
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
                const std::string reset_error = [&]() {
                    try
                    {
                        auto cleanup = worker_session.session->reset();
                        return cleanup ? std::string() : cleanup.error().message;
                    }
                    catch (const std::exception& exception)
                    {
                        return std::string(exception.what());
                    }
                    catch (...)
                    {
                        return std::string("unknown reset exception");
                    }
                }();
                const std::string message = reset_error.empty()
                                                ? replay_result.error().message
                                                : replay_result.error().message + "; session reset failed: " + reset_error;
                const char* code = reset_error.empty() ? error_code_name(replay_result.error().code) : "worker_exception";
                emit_error("", message, code);
                return;
            }
        }
        if (native_messages)
            worker_session.committed_tokens = std::move(replay_tokens);
        JsonObject result;
        result.add_string("e", "compacted");
        result.add_string("session_id", *session_id);
        result.add_uint("seq", worker_session.session->sequence_length());
        emit(result.finish());
    }

    void handle_stats(std::string_view request)
    {
        const auto session_id = json_string(request, "session_id");
        if (!session_id)
            throw std::invalid_argument("stats requires session_id");
        const auto iterator = sessions.find(*session_id);
        if (iterator == sessions.end())
            throw std::invalid_argument("unknown session: " + *session_id);
        const auto messages = find_manifest_member(request, "messages");
        std::vector<int32_t> prompt_tokens;
        if (messages)
        {
            const bool thinking = request_bool(request, "enable_thinking", true);
            prompt_tokens = encode_worker_messages(*messages, thinking);
        }
        const SessionMetrics metrics = iterator->second.session->metrics();
        JsonObject result;
        result.add_string("e", "stats");
        result.add_string("session_id", *session_id);
        result.add_uint("seq", iterator->second.session->sequence_length());
        if (messages)
            result.add_uint("prompt_count", prompt_tokens.size());
        result.add_raw("timing", compact_timing_json(metrics.timing));
        result.add_raw("generation", detailed_expert_metrics_json(metrics.generation));
        result.add_raw("cumulative", detailed_expert_metrics_json(metrics.cumulative));
        result.add_raw("process", process_telemetry_json(telemetry_sampler));
        result.add_raw("gpu", gpu_telemetry_json(gpu_telemetry_sampler));
        result.add_uint("kv_cache_logical_bytes", metrics.cumulative.kv_cache_logical_size);
        result.add_uint("kv_cache_allocated_bytes", metrics.cumulative.kv_cache_allocated_size);
        emit(result.finish());
    }

    void parse_generation_options(std::string_view request, bool messages, GenerateRequest& parsed) const
    {
        parsed.options.max_new_tokens = request_uint(request, "max_new_tokens", parsed.options.max_new_tokens);
        parsed.options.use_speculative = request_bool(request, "enable_speculative", true);
        if (find_manifest_member(request, "stop_tokens"))
            parsed.options.stop_tokens = request_tokens(request, "stop_tokens", false);
        else if (messages)
            parsed.options.stop_tokens = model->stop_tokens();
        append_extra_stop_tokens(request, parsed.options.stop_tokens);

        if (find_manifest_member(request, "temperature"))
        {
            const auto value = json_number(request, "temperature");
            if (!value)
                throw std::invalid_argument("temperature must be a number");
            parsed.options.sampling.temperature = static_cast<float>(*value);
        }
        else
            parsed.options.sampling.temperature = 0.0f;
        if (find_manifest_member(request, "top_k"))
            parsed.options.sampling.top_k = request_uint(request, "top_k", 0);
        if (find_manifest_member(request, "top_p"))
        {
            const auto value = json_number(request, "top_p");
            if (!value)
                throw std::invalid_argument("top_p must be a number");
            parsed.options.sampling.top_p = static_cast<float>(*value);
        }
        if (find_manifest_member(request, "min_p"))
        {
            const auto value = json_number(request, "min_p");
            if (!value)
                throw std::invalid_argument("min_p must be a number");
            parsed.options.sampling.min_p = static_cast<float>(*value);
        }
        if (!std::isfinite(parsed.options.sampling.temperature) || parsed.options.sampling.temperature < 0.0f)
            throw std::invalid_argument("temperature must be finite and non-negative");
        if (!std::isfinite(parsed.options.sampling.top_p)
            || parsed.options.sampling.top_p <= 0.0f
            || parsed.options.sampling.top_p > 1.0f)
            throw std::invalid_argument("top_p must be in the range (0, 1]");
        if (!std::isfinite(parsed.options.sampling.min_p)
            || parsed.options.sampling.min_p < 0.0f
            || parsed.options.sampling.min_p > 1.0f)
            throw std::invalid_argument("min_p must be in the range [0, 1]");
        parsed.metrics_interval_ms = request_uint(request, "metrics_interval_ms", 0);
    }

    [[nodiscard]] bool prepare_generation(GenerateRequest& parsed, WorkerSession& worker_session,
                                          std::vector<int32_t>& full_prompt, bool messages,
                                          uint32_t requested_limit)
    {
        const uint32_t model_limit = maximum_context_tokens();
        const uint32_t context_limit = model_limit == 0       ? requested_limit
                                       : requested_limit == 0 ? model_limit
                                                              : std::min(model_limit, requested_limit);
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
            return true;
        }

        const std::vector<int32_t>& committed = worker_session.committed_tokens;
        const uint64_t sequence_length = worker_session.session->sequence_length();
        parsed.prefix_reused = !committed.empty()
                               && committed.size() == sequence_length
                               && full_prompt.size() > committed.size()
                               && std::equal(committed.begin(), committed.end(), full_prompt.begin());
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
                emit_error(parsed.request_id, reset.error().message, error_code_name(reset.error().code));
                return false;
            }
            worker_session.committed_tokens.clear();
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
        if (messages)
        {
            const bool thinking = request_bool(request, "enable_thinking", true);
            full_prompt = encode_worker_messages(*messages, thinking);
            if (full_prompt.empty())
                throw std::invalid_argument("chat template did not produce prompt tokens");
            if (find_manifest_member(request, "assistant_prefix"))
            {
                const auto prefix = json_string(request, "assistant_prefix");
                if (!prefix)
                    throw std::invalid_argument("assistant_prefix must be a string");
                if (!prefix->empty())
                {
                    auto prefix_ids = model->encode_text(*prefix);
                    if (!prefix_ids)
                    {
                        if (prefix_ids.error().code == ErrorCode::InvalidArgument)
                            throw std::invalid_argument(prefix_ids.error().message);
                        throw std::runtime_error(prefix_ids.error().message);
                    }
                    full_prompt.insert(full_prompt.end(), prefix_ids.value().begin(), prefix_ids.value().end());
                }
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
        const auto iterator = sessions.find(parsed.session_id);
        if (iterator == sessions.end())
            throw std::invalid_argument("unknown session: " + parsed.session_id);
        WorkerSession& worker_session = iterator->second;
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
            generation_running.store(false);
            active_request_id.clear();
            emit_error(request_id, "could not start generation thread", "worker_exception");
        }
    }

    void handle_cancel(std::string_view request)
    {
        const std::string request_id = json_string(request, "request_id").value_or("");
        if (!generation_running.load())
            throw std::invalid_argument("no generation is active");
        if (!request_id.empty() && request_id != active_request_id)
            throw std::invalid_argument("request_id does not match the active generation");
        cancel_requested.store(true);
        JsonObject result;
        result.add_string("e", "cancel_requested");
        if (!request_id.empty())
            result.add_string("request_id", request_id);
        emit(result.finish());
    }

public:
    Worker(Runtime& _runtime, ModelPtr _model)
        : runtime(_runtime), model(std::move(_model)), gpu_telemetry_sampler(runtime.info(), model_compiled(*model).opt)
    {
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
                else if (*operation == "shutdown")
                {
                    cancel_requested.store(true);
                    if (generation_thread.joinable())
                        generation_thread.join();
                    JsonObject result;
                    result.add_string("e", "shutdown");
                    emit(result.finish());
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
              << "  --expert-memory auto|eager|on-demand\n"
              << "  --expert-io-mode auto|mmap|direct|buffered\n"
              << "  --io-threads N\n";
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
            ncnn::moe::JsonObject error;
            error.add_string("e", "error");
            error.add_string("code", ncnn::moe::error_code_name(model.error().code));
            error.add_string("message", model.error().message);
            std::cout << error.finish() << '\n'
                      << std::flush;
            return 1;
        }
        ncnn::moe::Worker worker(runtime, std::move(model).value());
        return worker.run();
    }
    catch (const std::exception& exception)
    {
        ncnn::moe::JsonObject error;
        error.add_string("e", "error");
        error.add_string("code", "invalid_arguments");
        error.add_string("message", exception.what());
        std::cout << error.finish() << '\n'
                  << std::flush;
        return 2;
    }
}
