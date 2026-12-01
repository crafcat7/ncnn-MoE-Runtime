#include "models/json.h"
#include "internal/gputelemetry.h"
#include "ncnn/moe/runtime.h"
#include "engine/cpu.h"
#include "engine/graphresources.h"
#include "graph/compiledmodel.h"
#include "kernels/bfloat16.h"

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

static std::string uint_array(const std::vector<uint32_t>& values)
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
        item.add_uint("vendor_id", gpu_info.vendor_id);
        item.add_uint("device_id", gpu_info.device_id);
        item.add_uint("rough_score", gpu_info.rough_score);
        item.add_uint("compute_queue_count", gpu_info.compute_queue_count);
        item.add_uint("transfer_queue_count", gpu_info.transfer_queue_count);
        item.add_uint("heap_budget_bytes", gpu_info.heap_budget);
        item.add_uint("heap_usage_bytes", gpu_info.heap_usage);
        item.add_uint("heap_available_bytes", gpu_info.heap_available);
        item.add_uint("flags", gpu_info.flags);
        result += item.finish();
    }
    result.push_back(']');
    return result;
}

static std::string expert_metrics_json(const RuntimeMetricCounters& counters)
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
    result.add_uint("gpu_cache_stores", counters.expert_gpu_cache_stores);
    result.add_uint("gpu_cache_evictions", counters.expert_gpu_cache_evictions);
    result.add_uint("gpu_cache_resident_bytes", counters.expert_gpu_cache_resident_size);
    result.add_uint("gpu_cache_pending_bytes", counters.expert_gpu_cache_pending_size);
    result.add_uint("gpu_executions", counters.expert_gpu_executions);
    result.add_uint("gpu_execution_failures", counters.expert_gpu_execution_failures);
    result.add_uint("speculative_proposals", counters.speculative_proposals);
    result.add_uint("speculative_draft_tokens", counters.speculative_draft_tokens);
    result.add_uint("speculative_accepted_tokens", counters.speculative_accepted_tokens);
    const uint64_t cache_requests = counters.expert_cache_hits + counters.expert_cache_misses;
    if (cache_requests == 0)
        result.add_null("cache_hit_rate");
    else
        result.add_double("cache_hit_rate", static_cast<double>(counters.expert_cache_hits) / static_cast<double>(cache_requests));
    return result.finish();
}

static std::string gpu_metrics_json(const RuntimeMetricCounters& counters, bool available)
{
    JsonObject result;
    result.add_bool("available", available);
    if (available)
        result.add_uint("submit_count", counters.gpu_submit_count);
    else
        result.add_null("submit_count");
    result.add_uint("linear_dispatches", counters.vulkan_linear_dispatches);
    result.add_uint("int4_dispatches", counters.vulkan_int4_dispatches);
    result.add_uint("attention_blocks", counters.vulkan_attention_blocks);
    result.add_uint("gated_delta_submissions", counters.vulkan_gated_delta_submissions);
    result.add_uint("batch_uploads", counters.vulkan_batch_uploads);
    result.add_uint("batch_downloads", counters.vulkan_batch_downloads);
    result.add_uint("attention_qkv_rope_fusions", counters.vulkan_attention_qkv_rope_fusions);
    result.add_uint("attention_device_rope_fusions", counters.vulkan_attention_device_rope_fusions);
    result.add_uint("attention_qkv_ring_fusions", counters.vulkan_attention_qkv_ring_fusions);
    result.add_uint("attention_cpu_fallbacks", counters.vulkan_attention_cpu_fallbacks);
    return result.finish();
}

static std::string generation_timing_json(const GenerationTimingMetrics& timing)
{
    JsonObject result;
    result.add_bool("active", timing.active);
    result.add_uint("input_tokens", timing.input_tokens);
    result.add_uint("output_tokens", timing.output_tokens);
    result.add_uint("elapsed_microseconds", timing.elapsed_microseconds);
    result.add_optional_uint("prompt_elapsed_microseconds", timing.prompt_elapsed_microseconds);
    result.add_optional_uint("generation_elapsed_microseconds", timing.generation_elapsed_microseconds);
    result.add_optional_double("prompt_tokens_per_second", timing.prompt_tokens_per_second);
    result.add_optional_double("generation_tokens_per_second", timing.generation_tokens_per_second);
    result.add_optional_uint("ttft_microseconds", timing.ttft_microseconds);
    result.add_optional_double("tpot_microseconds", timing.tpot_microseconds);
    result.add_optional_double("decode_tokens_per_second", timing.decode_tokens_per_second);
    return result.finish();
}

static std::string stats_json(const SessionMetrics& metrics)
{
    JsonObject result;
    result.add_raw("generation", expert_metrics_json(metrics.generation));
    result.add_raw("generation_gpu", gpu_metrics_json(metrics.generation, metrics.gpu_available));
    result.add_raw("cumulative", expert_metrics_json(metrics.cumulative));
    result.add_raw("cumulative_gpu", gpu_metrics_json(metrics.cumulative, metrics.gpu_available));
    result.add_raw("timing", generation_timing_json(metrics.timing));
    result.add_bool("gpu_available", metrics.gpu_available);
    result.add_uint("kv_cache_logical_bytes", metrics.cumulative.kv_cache_logical_size);
    result.add_uint("kv_cache_allocated_bytes", metrics.cumulative.kv_cache_allocated_size);

    return result.finish();
}

static std::string gpu_resource_plan_json(const CompiledModel& model)
{
    const ModelMemoryPlan& memory_plan = model.memory_plan;
    if (memory_plan.gpu_devices.empty())
        return "[]";
    GraphResources& graph_resources = *model.graph_resources;
    const std::lock_guard<std::mutex> graph_lock(graph_resources.mutex);
    const ModelGraphMemoryPlan& graph_plan = graph_resources.plan;
    std::string result = "[";
    for (const GpuResourcePlan& plan : memory_plan.gpu_devices)
    {
        if (result.size() != 1)
            result.push_back(',');
        JsonObject device;
        device.add_uint("device_index", plan.initial.device_index);
        device.add_uint("heap_budget_bytes", plan.initial.heap_budget);
        device.add_uint("initial_heap_usage_bytes", plan.initial.heap_usage);
        device.add_uint("estimated_persistent_bytes", plan.admitted.persistent_size);
        device.add_uint("session_state_bytes", plan.admitted.session_state_size);
        device.add_uint("peak_workspace_bytes", plan.admitted.workspace_size);
        device.add_uint("expected_concurrency", plan.num_concurrent_sessions);
        device.add_uint("execution_reserve_bytes", gpu_exec_reserve(plan));
        device.add_uint("allocated_execution_bytes", plan.allocated_execution_size);
        const auto physical = query_vulkan_graph_compute(model.vulkan_runtime, plan.initial.device_index, model.opt.optimization_flags);
        device.add_uint("arena_preparation_physical_bytes", physical.preparation_physical_size);
        device.add_uint("arena_compute_physical_bytes", physical.total_physical_size - physical.preparation_physical_size);
        device.add_uint("arena_total_physical_bytes", physical.total_physical_size);
        device.add_uint("planned_prefill_rows", graph_plan.prefill_rows);
        device.add_uint("planned_context_tokens", graph_plan.context_tokens);
        for (const auto& arena : graph_plan.prefill.devices)
            if (arena.device_index == plan.initial.device_index)
                device.add_uint("prefill_graph_peak_bytes", arena.peak_size);
        for (const auto& arena : graph_plan.decode.devices)
            if (arena.device_index == plan.initial.device_index)
                device.add_uint("decode_graph_peak_bytes", arena.peak_size);
        device.add_uint("expert_cache_reserve_bytes", plan.expert_cache_reserve);
        result += device.finish();
    }
    result.push_back(']');
    return result;
}

static std::string placement_json(const CompiledModel& compiled)
{
    JsonObject result;
    uint64_t attention_gpu = 0;
    uint64_t attention_cpu = 0;
    uint64_t gated_delta_gpu = 0;
    uint64_t gated_delta_cpu = 0;
    for (const Layer& node : compiled.net.layers)
    {
        if (node.kind != LayerKind::Attention || node.plan_index >= compiled.net.layer_plans.size())
            continue;
        const bool gpu = node.backend == ExecutionBackend::Vulkan;
        (gpu ? attention_gpu : attention_cpu)++;
        if (compiled.net.layer_plans[node.plan_index].attention.kind == AttentionKind::GatedDeltaNet)
            (gpu ? gated_delta_gpu : gated_delta_cpu)++;
    }
    result.add_uint("attention_gpu_layers", attention_gpu);
    result.add_uint("attention_cpu_layers", attention_cpu);
    result.add_uint("gated_delta_gpu_layers", gated_delta_gpu);
    result.add_uint("gated_delta_cpu_layers", gated_delta_cpu);
    result.add_bool("gpu_expert_backend_available", compiled.expert_backend || !compiled.gpu_expert_banks.empty());
    result.add_bool("gpu_expert_bank_available", !compiled.gpu_expert_banks.empty());
    return result.finish();
}

struct ProcessTelemetry
{
    std::optional<double> cpu_percent;
    std::optional<uint64_t> rss_bytes;
    std::optional<uint64_t> read_bytes;
    std::optional<uint64_t> write_bytes;
    std::string cpu_reason;
    std::string rss_reason;
    std::string io_reason;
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
            else
                result.cpu_reason = "warming_up";
            previous_cpu_microseconds = cpu_microseconds;
            previous_wall = now;
            has_previous_cpu = true;
        }
        else
        {
            result.cpu_reason = "GetProcessTimes_failed";
        }
        PROCESS_MEMORY_COUNTERS memory{};
        memory.cb = sizeof(memory);
        if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)))
            result.rss_bytes = static_cast<uint64_t>(memory.WorkingSetSize);
        else
            result.rss_reason = "GetProcessMemoryInfo_failed";
        IO_COUNTERS io{};
        if (GetProcessIoCounters(GetCurrentProcess(), &io))
        {
            result.read_bytes = static_cast<uint64_t>(io.ReadTransferCount);
            result.write_bytes = static_cast<uint64_t>(io.WriteTransferCount);
        }
        else
        {
            result.io_reason = "GetProcessIoCounters_failed";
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
            else
                result.cpu_reason = "warming_up";
            previous_cpu_microseconds = cpu_microseconds;
            previous_wall = now;
            has_previous_cpu = true;
            result.rss_bytes = static_cast<uint64_t>(usage.ru_maxrss) * 1024;
            result.rss_reason = "peak_rss";
        }
        else
        {
            result.cpu_reason = "getrusage_failed";
            result.rss_reason = "getrusage_failed";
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
        if (!result.read_bytes || !result.write_bytes)
            result.io_reason = "/proc/self/io_unavailable";
#else
        result.cpu_reason = "process_cpu_provider_unavailable";
        result.rss_reason = "process_memory_provider_unavailable";
        result.io_reason = "process_io_provider_unavailable";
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
    result.add_null("io_utilization_percent");
    result.add_string("io_utilization_reason", "process_provider_exposes_counters_only");
    result.add_string("cpu_reason", process.cpu_percent ? "" : process.cpu_reason);
    result.add_string("rss_reason", process.rss_bytes ? "" : process.rss_reason);
    result.add_string("io_reason", process.read_bytes && process.write_bytes ? "" : process.io_reason);
    return result.finish();
}

static std::string gpu_telemetry_json(const GpuTelemetrySampler& sampler)
{
    const GpuTelemetrySample telemetry = sampler.sample();
    JsonObject result;
    result.add_bool("active", telemetry.active);
    result.add_optional_uint("device_index", telemetry.device_index);
    result.add_uint("vendor_id", telemetry.vendor_id);
    result.add_string("device_name", telemetry.device_name);
    result.add_string("provider", telemetry.provider);
    result.add_optional_double("utilization_percent", telemetry.utilization_percent);
    result.add_optional_double("memory_utilization_percent", telemetry.memory_utilization_percent);
    result.add_optional_uint("used_bytes", telemetry.used_bytes);
    result.add_optional_uint("total_bytes", telemetry.total_bytes);
    result.add_string("reason", telemetry.reason);
    return result.finish();
}

static std::string runtime_metrics_json(const SessionMetrics& metrics,
                                        const std::string& process_json,
                                        const std::string& gpu_device_json)
{
    JsonObject result;
    result.add_optional_double("prompt_tok_per_second", metrics.timing.prompt_tokens_per_second);
    result.add_optional_double("prompt_tokens_per_second", metrics.timing.prompt_tokens_per_second);
    result.add_optional_double("generation_tok_per_second", metrics.timing.generation_tokens_per_second);
    result.add_optional_double("generation_tokens_per_second", metrics.timing.generation_tokens_per_second);
    result.add_optional_double("decode_tok_per_second", metrics.timing.decode_tokens_per_second);
    result.add_optional_double("tokens_per_second", metrics.timing.decode_tokens_per_second);
    result.add_optional_double("token_per_second", metrics.timing.decode_tokens_per_second);
    result.add_optional_uint("prompt_elapsed_microseconds", metrics.timing.prompt_elapsed_microseconds);
    result.add_optional_uint("generation_elapsed_microseconds", metrics.timing.generation_elapsed_microseconds);
    result.add_optional_uint("ttft_microseconds", metrics.timing.ttft_microseconds);
    result.add_optional_double("tpot_microseconds", metrics.timing.tpot_microseconds);
    result.add_uint("input_tokens", metrics.timing.input_tokens);
    result.add_uint("output_tokens", metrics.timing.output_tokens);
    result.add_uint("elapsed_microseconds", metrics.timing.elapsed_microseconds);
    result.add_raw("expert", expert_metrics_json(metrics.generation));
    result.add_raw("gpu", gpu_metrics_json(metrics.generation, metrics.gpu_available));
    result.add_raw("process", process_json);
    result.add_raw("gpu_device", gpu_device_json);
    result.add_raw("cumulative", expert_metrics_json(metrics.cumulative));
    result.add_raw("cumulative_gpu", gpu_metrics_json(metrics.cumulative, metrics.gpu_available));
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
            throw std::invalid_argument("--vulkan-devices contains an empty device index");
        result.push_back(require_uint32(item, "--vulkan-devices"));
        if (comma == std::string_view::npos)
            break;
        start = comma + 1;
    }
    if (result.empty())
        throw std::invalid_argument("--vulkan-devices requires at least one device index");
    return result;
}

static HybridMode parse_hybrid_mode(std::string_view value)
{
    if (value == "auto") return HybridMode::Auto;
    if (value == "cpu") return HybridMode::CpuOnly;
    if (value == "hybrid") return HybridMode::HybridExperts;
    if (value == "gpu") return HybridMode::GpuOnly;
    throw std::invalid_argument("unknown backend: " + std::string(value));
}

static ExpertMemoryMode parse_expert_memory_mode(std::string_view value)
{
    if (value == "auto") return ExpertMemoryMode::Auto;
    if (value == "eager") return ExpertMemoryMode::Eager;
    if (value == "on-demand") return ExpertMemoryMode::OnDemand;
    throw std::invalid_argument("unknown Expert memory mode: " + std::string(value));
}

static CpuPackedWeightMode parse_cpu_packed_weight_mode(std::string_view value)
{
    if (value == "on") return CpuPackedWeightMode::Enabled;
    if (value == "off") return CpuPackedWeightMode::Disabled;
    throw std::invalid_argument("CPU packed-weight mode must be on or off");
}

static Option parse_options(int argc, char** argv, int first_argument)
{
    Option result;
    for (int index = first_argument; index < argc; ++index)
    {
        const std::string argument = argv[index];
        if (argument == "--backend")
            result.hybrid_mode = parse_hybrid_mode(require_value(argc, argv, index, "--backend"));
        else if (argument == "--cpu")
            result.hybrid_mode = HybridMode::CpuOnly;
        else if (argument == "--hybrid")
            result.hybrid_mode = HybridMode::HybridExperts;
        else if (argument == "--gpu")
            result.hybrid_mode = HybridMode::GpuOnly;
        else if (argument == "--host-memory-mb")
            result.host_memory_budget = require_mebibytes(require_value(argc, argv, index, "--host-memory-mb"), "--host-memory-mb");
        else if (argument == "--expert-cache-mb")
            result.expert_cache_size = require_mebibytes(require_value(argc, argv, index, "--expert-cache-mb"), "--expert-cache-mb");
        else if (argument == "--expert-gpu-cache-mb")
            result.expert_gpu_cache_size = require_mebibytes(require_value(argc, argv, index, "--expert-gpu-cache-mb"), "--expert-gpu-cache-mb");
        else if (argument == "--expert-gpu-victim-cache-mb")
            result.expert_gpu_victim_cache_size = require_mebibytes(require_value(argc, argv, index, "--expert-gpu-victim-cache-mb"), "--expert-gpu-victim-cache-mb");
        else if (argument == "--expert-gpu-victim-reuse-probe")
            result.expert_gpu_victim_reuse_probe_interval = require_uint32(require_value(argc, argv, index, "--expert-gpu-victim-reuse-probe"), "--expert-gpu-victim-reuse-probe");
        else if (argument == "--expert-io-workers")
            result.num_expert_io_threads = require_uint32(require_value(argc, argv, index, "--expert-io-workers"), "--expert-io-workers");
        else if (argument == "--expert-memory")
            result.expert_memory_mode = parse_expert_memory_mode(require_value(argc, argv, index, "--expert-memory"));
        else if (argument == "--cpu-packed-weights")
            result.cpu_packed_weight_mode = parse_cpu_packed_weight_mode(require_value(argc, argv, index, "--cpu-packed-weights"));
        else if (argument == "--vulkan-device")
            result.vulkan_device_index = require_uint32(require_value(argc, argv, index, "--vulkan-device"), "--vulkan-device");
        else if (argument == "--vulkan-devices")
            result.vulkan_device_indices = parse_device_indices(require_value(argc, argv, index, "--vulkan-devices"));
        else if (argument == "--expected-concurrency")
            result.num_concurrent_sessions = require_uint32(require_value(argc, argv, index, "--expected-concurrency"), "--expected-concurrency");
        else if (argument == "--mmap-experts")
        {
            if (result.expert_io_mode != ExpertIoMode::Auto && result.expert_io_mode != ExpertIoMode::Mmap)
                throw std::invalid_argument("Expert mmap and buffered I/O modes are mutually exclusive");
            result.expert_io_mode = ExpertIoMode::Mmap;
        }
        else if (argument == "--buffered-expert-io")
        {
            if (result.expert_io_mode != ExpertIoMode::Auto && result.expert_io_mode != ExpertIoMode::Buffered)
                throw std::invalid_argument("Expert mmap and buffered I/O modes are mutually exclusive");
            result.expert_io_mode = ExpertIoMode::Buffered;
        }
        else if (argument == "--disable-gpu-victim-execution")
            result.flags |= OptionDisableGpuVictimExecution;
        else if (argument == "--disable-gpu-expert-execution")
            result.flags |= OptionDisableGpuExpertExecution;
        else if (argument == "--disable-vulkan-joint-cache-eviction")
            result.optimization_flags &= ~OptimizationVulkanJointCacheEviction;
        else if (argument == "--disable-vulkan-mxfp4-row-tile")
            result.optimization_flags &= ~OptimizationVulkanMxfp4RowTile;
        else if (argument == "--disable-vulkan-expert-direct-staging")
            result.optimization_flags &= ~OptimizationVulkanExpertDirectStaging;
        else if (argument == "--disable-vulkan-shared-expert-overlap")
            result.optimization_flags &= ~OptimizationVulkanSharedExpertOverlap;
        else if (argument == "--disable-vulkan-qnk")
            result.optimization_flags &= ~OptimizationVulkanQnK;
        else if (argument == "--cpu-f16-attention")
        {
            const std::string_view mode = require_value(argc, argv, index, "--cpu-f16-attention");
            if (mode == "on")
                result.optimization_flags |= OptimizationCpuFlashAttentionF16;
            else if (mode == "off")
                result.optimization_flags &= ~OptimizationCpuFlashAttentionF16;
            else
                throw std::invalid_argument("CPU f16 attention mode must be on or off");
        }
        else
            throw std::invalid_argument("unknown worker option: " + argument);
    }
    return result;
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

struct GenerateRequest
{
    std::string request_id;
    std::string session_id;
    std::vector<int32_t> prompt_tokens;
    GenerationOptions options;
    uint64_t prompt_count = 0;
    bool track_prefix = false;
    bool prefix_reused = false;
    uint32_t metrics_interval_ms = 1000;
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
    std::unordered_map<std::string, WorkerSession> sessions;
    std::mutex output_mutex;
    std::thread generation_thread;
    std::atomic<bool> generation_running{false};
    std::atomic<bool> cancel_requested{false};
    std::string active_request_id;
    ProcessTelemetrySampler telemetry_sampler;
    GpuTelemetrySampler gpu_telemetry_sampler;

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
            result.add_string("event", "error");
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
        result.add_string("event", "error");
        if (!request_id.empty())
            result.add_string("request_id", request_id);
        result.add_string("code", "context_overflow");
        result.add_string("message", "prompt and generation budget exceed the context limit");
        result.add_uint("prompt_count", prompt_count);
        result.add_uint("context_limit", context_limit);
        emit(result.finish());
    }

    void emit_ready()
    {
        const RuntimeInfo& info = runtime.info();
        const EffectiveOption& effective = model_compiled(*model).opt;
        const ModelMemoryPlan& memory_plan = model_compiled(*model).memory_plan;
        const char* cpu_packed_weights = has_flag(effective.optimization_flags, OptimizationCpuPackedWeights) ? "on" : "off";
        const char* cpu_f16_attention = has_flag(effective.optimization_flags, OptimizationCpuFlashAttentionF16)
                                            ? "on"
                                            : "off";
        JsonObject model_json;
        model_json.add_string("model_type", model->descriptor().model_type);
        model_json.add_uint("vocabulary_size", model->descriptor().vocabulary_size);
        model_json.add_uint("hidden_size", model->descriptor().hidden_size);
        model_json.add_uint("layer_count", model->descriptor().layers.size());
        model_json.add_uint("expert_count", model->descriptor().expert_count);
        model_json.add_uint("experts_per_token", model->descriptor().experts_per_token);
        model_json.add_uint("max_context_tokens", maximum_context_tokens());
        model_json.add_bool("native_text_supported", native_text_supported);
        if (native_text_supported)
        {
            model_json.add_string("native_text_version", "ncnn-moe-text-v2");
            model_json.add_bool("native_plain_chat", model->plain_chat());
            const std::vector<int32_t>& native_stop_tokens = model->stop_tokens();
            std::string stop_tokens = "[";
            for (size_t index = 0; index < native_stop_tokens.size(); ++index)
            {
                if (index != 0)
                    stop_tokens.push_back(',');
                stop_tokens += std::to_string(native_stop_tokens[index]);
            }
            stop_tokens.push_back(']');
            model_json.add_raw("native_stop_tokens", stop_tokens);
        }

        JsonObject resources;
        resources.add_string("backend", hybrid_mode_name(effective.hybrid_mode));
        resources.add_string("requested_expert_memory", expert_memory_mode_name(memory_plan.requested_mode));
        resources.add_string("selected_expert_memory", expert_memory_mode_name(memory_plan.selected_mode));
        resources.add_string("expert_io_mode", expert_io_mode_name(effective.expert_io_mode));
        resources.add_string("requested_cpu_packed_weights", cpu_packed_weights);
        resources.add_string("selected_cpu_packed_weights", cpu_packed_weights);
        resources.add_string("cpu_f16_attention", cpu_f16_attention);
        resources.add_uint("host_memory_budget_bytes", memory_plan.host_memory_budget);
        resources.add_uint("expert_cache_bytes", memory_plan.expert_cache_size);
        resources.add_uint("expert_gpu_cache_bytes", effective.expert_gpu_cache_size);
        resources.add_uint("expert_gpu_bank_bytes", model_compiled(*model).gpu_expert_bank_size);
        resources.add_uint("expert_gpu_bank_layers", model_compiled(*model).resident_bank_layers);
        resources.add_uint("expert_gpu_bank_submission_rows", model_compiled(*model).gpu_expert_banks.empty() ? 0 : model_compiled(*model).resident_submission_rows);
        resources.add_uint("expert_gpu_victim_cache_bytes", effective.expert_gpu_victim_cache_size);
        resources.add_uint("expert_io_workers", effective.num_expert_io_threads);
        resources.add_uint("expected_concurrency", effective.num_concurrent_sessions);
        resources.add_uint("flags", effective.flags);
        resources.add_uint("optimization_flags", effective.optimization_flags);
        resources.add_bool("file_backed_experts", memory_plan.selected_mode == ExpertMemoryMode::OnDemand);
        if (effective.vulkan_device_index == automatic_vulkan_device_index)
            resources.add_null("vulkan_device_index");
        else
            resources.add_uint("vulkan_device_index", effective.vulkan_device_index);
        resources.add_raw("vulkan_device_indices", uint_array(effective.vulkan_device_indices));
        resources.add_uint("estimated_dense_bytes", memory_plan.estimated_dense_size);
        resources.add_uint("estimated_expert_bytes", memory_plan.estimated_expert_size);
        resources.add_uint("expert_pair_bytes", memory_plan.expert_pair_size);
        resources.add_uint("expert_pair_resident_bytes", memory_plan.expert_pair_resident_size);
        resources.add_uint("estimated_cpu_packed_expert_bytes", memory_plan.estimated_cpu_packed_expert_size);
        resources.add_uint("estimated_expert_resident_bytes", memory_plan.estimated_expert_resident_size);
        resources.add_uint("minimum_active_expert_bytes", memory_plan.minimum_active_expert_size);
        resources.add_raw("gpu_resource_plan", gpu_resource_plan_json(model_compiled(*model)));
        resources.add_raw("placement", placement_json(model_compiled(*model)));

        JsonObject info_json;
        info_json.add_uint("physical_memory_bytes", info.physical_memory_size);
        info_json.add_uint("logical_cpu_count", info.cpu_count);
        info_json.add_uint("physical_cpu_core_count", info.physical_cpu_count);
        info_json.add_uint("openmp_thread_count", info.num_threads);
        info_json.add_uint("flags", info.flags);
        info_json.add_string("cpu_isa", cpu_isa_names(info.cpu_isa_flags));
        info_json.add_string("bfloat16_batched_linear_kernel",
                             bfloat16_batched_linear_kernel_name(effective.optimization_flags));
        info_json.add_uint("vulkan_device_count", info.gpu_infos.size());
        info_json.add_uint("selected_vulkan_device_index", info.default_gpu_index);
        info_json.add_raw("vulkan_devices", gpu_infos_json(info.gpu_infos));

        JsonObject result;
        result.add_string("event", "ready");
        result.add_raw("model", model_json.finish());
        result.add_raw("resources", resources.finish());
        result.add_raw("capabilities", info_json.finish());
        result.add_raw("telemetry", gpu_telemetry_json(gpu_telemetry_sampler));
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

    void execute_generate(GenerateRequest request, WorkerSession& worker_session)
    {
        const SessionPtr session = worker_session.session;
        const auto started = std::chrono::steady_clock::now();
        std::string pending_utf8;
        std::vector<std::pair<StreamToken, double>> pending_tokens;
        const auto emit_token = [this, &request](const StreamToken& token,
                                                 std::string_view text,
                                                 double elapsed_seconds) {
            JsonObject event;
            event.add_string("event", "token");
            event.add_string("request_id", request.request_id);
            event.add_string("session_id", request.session_id);
            event.add_uint("index", token.index);
            event.add_int("token_id", token.token_id);
            if (native_text_supported)
                event.add_string("text", text);
            event.add_double("probability", token.probability);
            event.add_bool("is_stop_token", token.is_stop_token);
            event.add_double("elapsed_seconds", elapsed_seconds);
            emit(event.finish());
        };
        const auto emit_pending_tokens = [&]() {
            for (const auto& pending : pending_tokens)
                emit_token(pending.first, pending.first.text, pending.second);
            pending_tokens.clear();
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
            // Stops and joins the metrics thread, also while unwinding, before the
            // captured state is destroyed. Declared last for the same reason.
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
                            emit_runtime_metrics(request, session, started);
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
                                               [this, &emit_token, &pending_utf8, &pending_tokens,
                                                &emit_pending_tokens, started](const StreamToken& token) {
                                                   const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                                                   if (!native_text_supported)
                                                   {
                                                       emit_token(token, {}, elapsed);
                                                   }
                                                   else
                                                   {
                                                       auto decoded = model->decode(token.token_id, pending_utf8);
                                                       if (!decoded)
                                                           throw std::runtime_error(decoded.error().message);
                                                       std::string text = std::move(decoded).value();
                                                       if (!pending_tokens.empty() || !pending_utf8.empty())
                                                       {
                                                           StreamToken buffered_token = token;
                                                           buffered_token.text = std::move(text);
                                                           pending_tokens.emplace_back(std::move(buffered_token), elapsed);
                                                           if (pending_utf8.empty())
                                                               emit_pending_tokens();
                                                       }
                                                       else
                                                           emit_token(token, text, elapsed);
                                                   }

                                                   return !cancel_requested.load();
                                               });
            metrics_thread.finish();
            if (metrics_error)
                std::rethrow_exception(metrics_error);
            if (!generated)
            {
                pending_utf8.clear();
                emit_pending_tokens();
                worker_session.committed_tokens.clear();
                const std::string reset_error = reset_session();
                generation_running.store(false);
                if (reset_error.empty())
                    emit_error(request.request_id, generated.error().message, error_code_name(generated.error().code));
                else
                    emit_error(request.request_id,
                               generated.error().message + "; session reset failed: " + reset_error,
                               "worker_exception");
            }
            else
            {
                const GenerationResult& generation = generated.value();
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
                            pending_tokens.back().first.text += std::move(decoded).value();
                        }
                        else
                            pending_utf8.clear();
                    }
                    emit_pending_tokens();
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
                JsonObject done;
                done.add_string("event", "done");
                done.add_string("request_id", request.request_id);
                done.add_string("session_id", request.session_id);
                done.add_bool("ok", true);
                done.add_bool("metrics_enabled", request.metrics_interval_ms != 0);
                done.add_uint("generated_tokens", generation.tokens.size());
                done.add_bool("stopped_by_stop_token", generation.stopped_by_stop_token);
                done.add_bool("stopped_by_callback", generation.stopped_by_callback);
                done.add_bool("cancelled", generation.stopped_by_callback && cancel_requested.load());
                const SessionMetrics metrics = session->metrics();
                done.add_double("elapsed_seconds", static_cast<double>(metrics.timing.elapsed_microseconds) / 1000000.0);
                done.add_optional_double("prompt_tok_per_second", metrics.timing.prompt_tokens_per_second);
                done.add_optional_double("prompt_tokens_per_second", metrics.timing.prompt_tokens_per_second);
                done.add_optional_double("generation_tok_per_second", metrics.timing.generation_tokens_per_second);
                done.add_optional_double("generation_tokens_per_second", metrics.timing.generation_tokens_per_second);
                done.add_optional_double("tokens_per_second", metrics.timing.decode_tokens_per_second);
                done.add_optional_double("decode_tok_per_second", metrics.timing.decode_tokens_per_second);
                done.add_optional_uint("prompt_elapsed_microseconds", metrics.timing.prompt_elapsed_microseconds);
                done.add_optional_uint("generation_elapsed_microseconds", metrics.timing.generation_elapsed_microseconds);
                done.add_optional_uint("ttft_microseconds", metrics.timing.ttft_microseconds);
                done.add_optional_double("tpot_microseconds", metrics.timing.tpot_microseconds);
                done.add_uint("sequence_length", sequence_length);
                done.add_bool("prefix_reused", request.prefix_reused);
                const std::string process_json = process_telemetry_json(telemetry_sampler);
                const std::string gpu_device_json = gpu_telemetry_json(gpu_telemetry_sampler);
                done.add_raw("metrics", runtime_metrics_json(metrics, process_json, gpu_device_json));
                done.add_raw("stats", stats_json(metrics));
                done.add_raw("telemetry", process_json);
                done.add_raw("gpu", gpu_device_json);
                std::string response = done.finish();
                // A terminal event may immediately trigger the next request.
                generation_running.store(false);
                emit(std::move(response));
            }
        }
        catch (const std::exception& exception)
        {
            pending_utf8.clear();
            emit_pending_tokens();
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
            emit_pending_tokens();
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

    void emit_runtime_metrics(const GenerateRequest& request, const SessionPtr& session, std::chrono::steady_clock::time_point started)
    {
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const SessionMetrics metrics = session->metrics();
        JsonObject event;
        event.add_string("event", "metrics");
        event.add_string("request_id", request.request_id);
        event.add_string("session_id", request.session_id);
        event.add_double("elapsed_seconds", elapsed);
        const std::string process_json = process_telemetry_json(telemetry_sampler);
        const std::string gpu_device_json = gpu_telemetry_json(gpu_telemetry_sampler);
        event.add_raw("metrics", runtime_metrics_json(metrics, process_json, gpu_device_json));
        emit(event.finish());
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
        result.add_string("event", "session_created");
        result.add_string("session_id", *session_id);
        result.add_uint("sequence_length", 0);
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
        result.add_string("event", "reset");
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
            if (!native_text_supported)
                throw std::invalid_argument("native message input is not supported for this model");
            const bool thinking = request_bool(request, "enable_thinking", true);
            auto encoded = model->encode(*messages, thinking);
            if (!encoded)
            {
                if (encoded.error().code == ErrorCode::InvalidArgument)
                    throw std::invalid_argument(encoded.error().message);
                throw std::runtime_error(encoded.error().message);
            }
            replay_tokens = std::move(encoded).value();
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
        const uint32_t context_limit = model_limit == 0
                                           ? requested_limit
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
                const char* code = reset_error.empty()
                                       ? error_code_name(replay_result.error().code)
                                       : "worker_exception";
                emit_error("", message, code);
                return;
            }
        }
        if (native_messages)
            worker_session.committed_tokens = std::move(replay_tokens);
        JsonObject result;
        result.add_string("event", "compacted");
        result.add_string("session_id", *session_id);
        result.add_uint("replayed_tokens", worker_session.session->sequence_length());
        result.add_uint("sequence_length", worker_session.session->sequence_length());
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
            if (!native_text_supported)
                throw std::invalid_argument("native message input is not supported for this model");
            const bool thinking = request_bool(request, "enable_thinking", true);
            auto encoded = model->encode(*messages, thinking);
            if (!encoded)
            {
                if (encoded.error().code == ErrorCode::InvalidArgument)
                    throw std::invalid_argument(encoded.error().message);
                throw std::runtime_error(encoded.error().message);
            }
            prompt_tokens = std::move(encoded).value();
        }
        JsonObject result;
        result.add_string("event", "stats");
        result.add_string("session_id", *session_id);
        result.add_uint("sequence_length", iterator->second.session->sequence_length());
        if (messages)
            result.add_uint("prompt_count", prompt_tokens.size());
        result.add_raw("stats", stats_json(iterator->second.session->metrics()));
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
        if (find_manifest_member(request, "speculative_confidence"))
        {
            const auto value = json_number(request, "speculative_confidence");
            if (!value)
                throw std::invalid_argument("speculative_confidence must be a number");
            parsed.options.speculative_confidence_threshold = static_cast<float>(*value);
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
        if (!std::isfinite(parsed.options.speculative_confidence_threshold)
            || parsed.options.speculative_confidence_threshold < 0.0f
            || parsed.options.speculative_confidence_threshold > 1.0f)
            throw std::invalid_argument("speculative_confidence must be in the range [0, 1]");
        parsed.options.speculative_max_draft_tokens = request_uint(request, "speculative_max_draft", 0);
        parsed.metrics_interval_ms = request_uint(request, "metrics_interval_ms", 1000);
        if (!request_bool(request, "metrics_enabled", true))
            parsed.metrics_interval_ms = 0;
    }

    [[nodiscard]] bool prepare_generation(GenerateRequest& parsed, WorkerSession& worker_session,
                                          std::vector<int32_t>& full_prompt, bool messages,
                                          uint32_t requested_limit)
    {
        const uint32_t model_limit = maximum_context_tokens();
        const uint32_t context_limit = model_limit == 0
                                           ? requested_limit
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
            if (!native_text_supported)
                throw std::invalid_argument("native message input is not supported for this model");
            const bool thinking = request_bool(request, "enable_thinking", true);
            auto encoded = model->encode(*messages, thinking);
            if (!encoded)
            {
                if (encoded.error().code == ErrorCode::InvalidArgument)
                    throw std::invalid_argument(encoded.error().message);
                throw std::runtime_error(encoded.error().message);
            }
            full_prompt = std::move(encoded).value();
            if (full_prompt.empty())
                throw std::invalid_argument("chat template did not produce prompt tokens");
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
        // Only the request loop owns the active ID; the worker publishes completion.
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
        result.add_string("event", "cancel_requested");
        if (!request_id.empty())
            result.add_string("request_id", request_id);
        emit(result.finish());
    }

public:
    Worker(Runtime& _runtime, ModelPtr _model)
        : runtime(_runtime), model(std::move(_model)), gpu_telemetry_sampler(runtime.info(), model_compiled(*model).opt)
    {
        native_text_supported = !model->stop_tokens().empty();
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
                size_t position = skip_space(line, 0);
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
                    result.add_string("event", "shutdown");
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
    std::cerr << "usage: " << executable << " <model-directory> [runtime options]\n"
              << "  runtime: --backend auto|cpu|hybrid|gpu,\n"
              << "           --host-memory-mb N,\n"
              << "           --expert-cache-mb N, --expert-gpu-cache-mb N, --expert-io-workers N,\n"
              << "           --expert-memory auto|eager|on-demand, --cpu-packed-weights on|off,\n"
              << "           --cpu-f16-attention on|off,\n"
              << "           --disable-vulkan-qnk,\n"
              << "           --vulkan-device N, --vulkan-devices N[,N...]\n"
              << "  io/cache: --mmap-experts, --buffered-expert-io,\n"
              << "            --disable-gpu-expert-execution,\n"
              << "            --expected-concurrency N\n"
              << "  debug: --disable-vulkan-joint-cache-eviction\n"
              << "  debug: --disable-vulkan-mxfp4-row-tile\n"
              << "  debug: --disable-vulkan-expert-direct-staging\n"
              << "  debug: --disable-vulkan-shared-expert-overlap\n";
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
            error.add_string("event", "error");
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
        error.add_string("event", "error");
        error.add_string("code", "invalid_arguments");
        error.add_string("message", exception.what());
        std::cout << error.finish() << '\n'
                  << std::flush;
        return 2;
    }
}
