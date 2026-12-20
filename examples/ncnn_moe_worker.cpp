#include "engine/cpu.h"
#include "engine/memorysnapshot.h"
#include "graph/compiledmodel.h"
#include "internal/gputelemetry.h"
#include "kernels/bfloat16.h"
#include "models/json.h"
#include "models/mmconfig.h"
#include "ncnn/moe/compat.h"
#include "ncnn/moe/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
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

struct ProcessTelemetry
{
    Optional<double> cpu_percent;
    Optional<uint64_t> rss_bytes;
    Optional<uint64_t> read_bytes;
    Optional<uint64_t> write_bytes;
};

struct WorkerVisionInfo
{
    uint32_t start_id = 0;
    uint32_t count = 0;
    int32_t img_start_id = -1;
    int32_t img_end_id = -1;
    int32_t vis_row_id = -1;

    bool enabled() const noexcept
    {
        return count != 0 && img_start_id >= 0 && img_end_id >= 0 && vis_row_id >= 0;
    }

    bool is_stream_visual_token(int32_t token_id) const noexcept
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

struct WorkerMediaIdentity
{
    std::string key;
    uint32_t row_end = 0;

    bool operator==(const WorkerMediaIdentity& other) const noexcept
    {
        return key == other.key && row_end == other.row_end;
    }
};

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

struct MropeRegion
{
    uint32_t row_begin = 0;
    uint32_t token_count = 0;
    uint32_t grid_t = 1;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
};

struct WorkerMultimodalPrompt
{
    bool active = false;
    uint32_t hidden_size = 0;
    std::vector<WorkerEmbeddingSpan> spans;
    std::vector<int64_t> mrope_positions;
    std::vector<WorkerMediaIdentity> media;
};

struct GenerateRequest
{
    std::string request_id;
    std::string session_id;
    std::vector<int32_t> prompt_tokens;
    WorkerMultimodalPrompt multimodal;
    GenerationOptions options;
    uint64_t prompt_count = 0;
    bool track_prefix = false;
    bool prefix_reused = false;
    uint32_t metrics_interval_ms = 0;
};

struct WorkerSession
{
    Session* session = 0;
    std::vector<int32_t> committed_tokens;
    std::vector<WorkerMediaIdentity> committed_media;
};

struct CachedVision
{
    std::string key;
    const VisOut* value = 0;
};

class Worker;

struct WorkerGenerateArgs
{
    Worker* worker = 0;
    GenerateRequest request;
    WorkerSession* worker_session = 0;
};

struct WorkerStreamContext
{
    Worker* worker = 0;
    const std::string* request_id = 0;
    std::string pending_utf8;
    std::vector<StreamToken> pending_tokens;
    std::vector<int32_t> vis_batch;
};

struct WorkerMetricsContext
{
    Worker* worker = 0;
    Session* session = 0;
    const std::string* request_id = 0;
    uint32_t interval_ms = 0;
    Mutex mutex;
    ConditionVariable condition;
    bool stop = false;
    bool has_error = false;
    std::string error_message;
};

class ProcessTelemetrySampler
{
private:
    uint64_t previous_wall_us;
    uint64_t previous_cpu_microseconds;
    bool has_previous_cpu;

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
    ProcessTelemetrySampler()
        : previous_wall_us(monotonic_time_us()),
          previous_cpu_microseconds(0),
          has_previous_cpu(false)
    {
    }

    ProcessTelemetry sample()
    {
        ProcessTelemetry result;
#if defined(_WIN32)
        FILETIME creation_time = {};
        FILETIME exit_time = {};
        FILETIME kernel_time = {};
        FILETIME user_time = {};
        if (GetProcessTimes(GetCurrentProcess(), &creation_time, &exit_time, &kernel_time, &user_time))
        {
            const uint64_t cpu_microseconds = filetime_microseconds(kernel_time) + filetime_microseconds(user_time);
            const uint64_t now_us = monotonic_time_us();
            const uint64_t wall_microseconds = now_us >= previous_wall_us ? now_us - previous_wall_us : 0;
            if (has_previous_cpu && wall_microseconds != 0)
                result.cpu_percent = 100.0 * static_cast<double>(cpu_microseconds - previous_cpu_microseconds) / static_cast<double>(wall_microseconds);
            previous_cpu_microseconds = cpu_microseconds;
            previous_wall_us = now_us;
            has_previous_cpu = true;
        }
        PROCESS_MEMORY_COUNTERS memory = {};
        memory.cb = sizeof(memory);
        if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)))
            result.rss_bytes = static_cast<uint64_t>(memory.WorkingSetSize);
        IO_COUNTERS io = {};
        if (GetProcessIoCounters(GetCurrentProcess(), &io))
        {
            result.read_bytes = static_cast<uint64_t>(io.ReadTransferCount);
            result.write_bytes = static_cast<uint64_t>(io.WriteTransferCount);
        }
#elif defined(__linux__)
        struct rusage usage = {};
        if (getrusage(RUSAGE_SELF, &usage) == 0)
        {
            const uint64_t cpu_microseconds = static_cast<uint64_t>(usage.ru_utime.tv_sec) * 1000000
                                              + static_cast<uint64_t>(usage.ru_utime.tv_usec)
                                              + static_cast<uint64_t>(usage.ru_stime.tv_sec) * 1000000
                                              + static_cast<uint64_t>(usage.ru_stime.tv_usec);
            const uint64_t now_us = monotonic_time_us();
            const uint64_t wall_microseconds = now_us >= previous_wall_us ? now_us - previous_wall_us : 0;
            if (has_previous_cpu && wall_microseconds != 0)
                result.cpu_percent = 100.0 * static_cast<double>(cpu_microseconds - previous_cpu_microseconds) / static_cast<double>(wall_microseconds);
            previous_cpu_microseconds = cpu_microseconds;
            previous_wall_us = now_us;
            has_previous_cpu = true;
            result.rss_bytes = static_cast<uint64_t>(usage.ru_maxrss) * 1024;
        }
        std::ifstream io_stream("/proc/self/io");
        std::string line;
        while (std::getline(io_stream, line))
        {
            const std::size_t separator = line.find(':');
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
            if (line.compare(0, sizeof("read_bytes") - 1, "read_bytes") == 0)
                result.read_bytes = value;
            else if (line.compare(0, sizeof("write_bytes") - 1, "write_bytes") == 0)
                result.write_bytes = value;
        }
#endif
        return result;
    }
};

static bool compare_mrope_region(const MropeRegion& a, const MropeRegion& b)
{
    return a.row_begin < b.row_begin;
}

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

static std::string json_strings(const std::vector<StringView>& values)
{
    std::string result = "[";
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        if (index != 0)
            result.push_back(',');
        result.push_back('"');
        append_string_view(result, values[index]);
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

static const char* status_code_name(int status) noexcept
{
    switch (status)
    {
    case NCNN_MOE_ERR_INVALID_ARG: return "invalid_argument";
    case NCNN_MOE_ERR_IO: return "io_error";
    case NCNN_MOE_ERR_INVALID_MODEL: return "invalid_model";
    case NCNN_MOE_ERR_UNSUPPORTED: return "unsupported_model";
    case NCNN_MOE_ERR_INTERNAL:
    case NCNN_MOE_ERR_BUSY:
    case NCNN_MOE_ERR_OUT_OF_MEMORY:
    default:
        return "internal_error";
    }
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

static std::string pool_usage_json(const VkPoolUsage& usage)
{
    JsonObject result;
    result.add_uint("physical_bytes", usage.physical_bytes);
    result.add_uint("peak_physical_bytes", usage.peak_physical_bytes);
    result.add_uint("retired_bytes", usage.retired_bytes);
    result.add_uint("reclaimed_bytes", usage.reclaimed_bytes);
    result.add_uint("live_bytes", usage.live_bytes);
    result.add_uint("peak_live_bytes", usage.peak_live_bytes);
    result.add_uint("largest_free_bytes", usage.largest_free_bytes);
    result.add_uint("free_bytes", usage.free_bytes);
    result.add_uint("suballocations", usage.suballocations);
    if (usage.page_bytes)
    {
        result.add_uint("page_bytes", usage.page_bytes);
        result.add_uint("page_index_bytes", usage.page_index_bytes);
        result.add_uint("page_padding_bytes", usage.page_padding_bytes);
        result.add_uint("peak_page_padding_bytes", usage.peak_page_padding_bytes);
    }
    return result.finish();
}

static const char* memory_role_name(MemoryRole role)
{
    switch (role)
    {
    case MemoryRole::Kv: return "kv";
    case MemoryRole::SlidingKv: return "sliding_kv";
    case MemoryRole::Qsa: return "qsa";
    case MemoryRole::Recurrent: return "recurrent";
    case MemoryRole::DenseFfn: return "dense_ffn";
    }
    return "unknown";
}

static std::string memory_snapshot_json(Session& session)
{
    auto snapshot = MemorySnapshot::capture(session);
    if (!snapshot)
        throw std::runtime_error(snapshot.error().message);
    const auto& memory = snapshot.value();
    JsonObject result;
    result.add_uint("generation", memory.generation);
    result.add_uint("rejections", memory.rejections);
    result.add_uint("snapshot_bytes", memory.snapshot_bytes);
    result.add_uint("peak_snapshot_bytes", memory.peak_snapshot_bytes);
    if (!memory.last_rejection.empty())
        result.add_string("last_rejection", memory.last_rejection);
    result.add_uint("prefill_rows", memory.prefill_rows);
    result.add_uint("context_tokens", memory.context_tokens);
    result.add_uint("planned_sessions", memory.sessions);
    result.add_uint("hidden_bytes", memory.host_hidden_bytes);
    result.add_uint("logits_bytes", memory.host_logits_bytes);
    result.add_uint("host_ffn_workspace_bytes", memory.host_ffn_bytes);
    result.add_uint("planned_host_output_bytes", memory.planned_host_output_bytes);
    result.add_uint("host_output_bytes", memory.host_output_bytes);
    result.add_uint("borrowed_output_slots", memory.borrowed_output_slots);
    if (memory.submission.planned_bytes)
    {
        result.add_uint("submission_planned_bytes", memory.submission.planned_bytes);
        result.add_uint("submission_bound_bytes", memory.submission.bound_bytes);
        result.add_uint("submission_segments", memory.submission.segments);
        if (memory.submission.moe_layers)
        {
            result.add_uint("moe_layers", memory.submission.moe_layers);
            result.add_uint("moe_fallbacks", memory.submission.moe_fallbacks);
            result.add_uint("moe_peak_bytes", memory.submission.moe_peak_bytes);
        }
        if (memory.submission.sdpa_reused_bytes)
            result.add_uint("submission_sdpa_reused_bytes", memory.submission.sdpa_reused_bytes);
        if (memory.submission.fallback_fences)
            result.add_uint("submission_fallback_fences", memory.submission.fallback_fences);
    }
    std::string objects = "[";
    for (const auto& entry : memory.objects)
    {
        JsonObject item;
        item.add_string("id", (entry.id.draft ? "draft." : "main.") + std::to_string(entry.id.layer_index) + "." + memory_role_name(entry.id.role));
        item.add_string("scope", entry.id.role == MemoryRole::DenseFfn ? "execution" : "session");
        if (entry.backend == ExecutionBackend::Vulkan)
        {
            item.add_uint("device", entry.device_index);
            if (memory.prefill_rows != 0)
                item.add_uint("planned_bytes", entry.planned_bytes);
        }
        if (entry.id.role != MemoryRole::DenseFfn)
        {
            item.add_uint("logical_bytes", entry.logical_bytes);
            item.add_uint("host_bytes", entry.host_bytes);
            item.add_uint("kv_bytes", entry.kv_bytes);
            item.add_uint("graph_bytes", entry.graph_bytes);
            item.add_uint("staging_bytes", entry.staging_bytes);
            if (entry.id.role == MemoryRole::Qsa && entry.backend == ExecutionBackend::Vulkan)
                item.add_uint("snapshot_payload_bytes", entry.snapshot_payload_bytes);
        }
        if (objects.size() > 1) objects += ",";
        objects += item.finish();
    }
    result.add_raw("objects", objects + "]");
    std::string devices = "[";
    for (const auto& device : memory.devices)
    {
        JsonObject item;
        item.add_uint("device", device.device_index);
        item.add_uint("state_bytes_per_session", device.per_session.session_state_size);
        item.add_uint("workspace_bytes_per_session", device.per_session.workspace_size);
        if (memory.packed.fixed_bytes && memory.packed.device_index == device.device_index)
        {
            item.add_uint("packed_peak_rows", memory.packed.peak_rows);
            item.add_uint("packed_logits_rows", memory.packed.logits_rows);
            item.add_uint("packed_fixed_bytes", memory.packed.fixed_bytes);
            item.add_uint("packed_dynamic_bytes", memory.packed.dynamic_bytes);
            item.add_uint("packed_fallback_bytes", memory.packed.fallback_bytes);
        }
        item.add_uint("persistent_bytes", device.persistent_bytes);
        item.add_uint("cache_reserve_bytes", device.cache_reserve_bytes);
        item.add_uint("cache_physical_bytes", device.cache_physical_bytes);
        item.add_uint("planned_graph_bytes", device.planned_graph_bytes);
        item.add_uint("reserved_graph_bytes", device.graph.reserved_compute_bytes);
        item.add_uint("unreserved_graph_bytes", device.planned_graph_bytes - std::min(device.planned_graph_bytes, device.graph.reserved_compute_bytes));
        item.add_uint("graph_preparation_bytes", device.graph.preparation_bytes);
        item.add_uint("kv_estimate_bytes_per_session", device.planned_kv_bytes);
        item.add_raw("graph", pool_usage_json(device.graph));
        item.add_raw("kv", pool_usage_json(device.kv));
        if (devices.size() > 1) devices += ",";
        devices += item.finish();
    }
    result.add_raw("devices", devices + "]");
    return result.finish();
}

static std::string layer_profile_json(const SessionStatistics& statistics)
{
    std::string result = "[";
    for (uint32_t layer = 0; layer < NCNN_MOE_PROFILE_MAX_LAYERS; ++layer)
    {
        const LayerProfileTiming& entry = statistics.layer_profile[layer];
        if (entry.attention_microseconds == 0 && entry.gated_delta_microseconds == 0
            && entry.expert_microseconds == 0 && entry.router_microseconds == 0
            && entry.dense_ffn_microseconds == 0 && entry.combine_microseconds == 0)
        {
            continue;
        }
        if (result.size() > 1)
            result += ",";
        JsonObject item;
        item.add_uint("layer", layer);
        item.add_uint("attention_us", entry.attention_microseconds);
        item.add_uint("gated_delta_us", entry.gated_delta_microseconds);
        item.add_uint("expert_us", entry.expert_microseconds);
        item.add_uint("router_us", entry.router_microseconds);
        item.add_uint("dense_ffn_us", entry.dense_ffn_microseconds);
        item.add_uint("combine_us", entry.combine_microseconds);
        item.add_uint("attention_dispatches", entry.attention_dispatches);
        item.add_uint("gated_delta_dispatches", entry.gated_delta_dispatches);
        item.add_uint("expert_dispatches", entry.expert_dispatches);
        result += item.finish();
    }
    result += "]";
    return result;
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
    result.add_uint("host_layer_us", counters.expert_host_layer_microseconds);
    result.add_uint("device_layer_us", counters.expert_device_layer_microseconds);
    result.add_uint("attention_us", counters.attention_microseconds);
    result.add_uint("gated_delta_us", counters.gated_delta_microseconds);
    result.add_uint("router_us", counters.router_microseconds);
    result.add_uint("dense_ffn_us", counters.dense_ffn_microseconds);
    result.add_uint("combine_us", counters.combine_microseconds);
    result.add_uint("compute_submissions", counters.gpu_submit_count);
    result.add_uint("linear_dispatches", counters.vulkan_linear_dispatches);
    result.add_uint("attention_blocks", counters.vulkan_attention_blocks);
    result.add_uint("recurrent_submissions", counters.vulkan_recurrent_submissions);
    result.add_uint("attention_dispatches", counters.attention_dispatches);
    result.add_uint("gated_delta_dispatches", counters.gated_delta_dispatches);
    result.add_uint("expert_dispatches", counters.expert_dispatches);
    result.add_uint("other_dispatches", counters.other_dispatches);
    return result.finish();
}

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
    result.add_optional_uint("device_index",
                             telemetry.device_index ? Optional<uint64_t>(*telemetry.device_index) : nullopt);
    result.add_string("device_name", telemetry.device_name);
    result.add_string("provider", telemetry.provider);
    result.add_optional_double("utilization_percent", telemetry.utilization_percent);
    result.add_optional_uint("used_bytes", telemetry.used_bytes);
    result.add_optional_uint("total_bytes", telemetry.total_bytes);
    return result.finish();
}

static JsonObject event_json(StringView kind, StringView request_id)
{
    JsonObject event;
    event.add_string("e", kind);
    if (!request_id.empty())
        event.add_string("request_id", request_id);
    return event;
}

static JsonObject error_json(StringView request_id, StringView code, StringView message)
{
    JsonObject result = event_json("error", request_id);
    result.add_string("code", code);
    result.add_string("message", message);
    return result;
}

static uint64_t require_uint64(StringView value, StringView option)
{
    uint64_t result = 0;
    if (!parse_u64(value.data(), value.data() + value.size(), &result))
        throw std::invalid_argument(std::string(option) + " must be an unsigned integer");
    return result;
}

static uint32_t require_uint32(StringView value, StringView option)
{
    const uint64_t result = require_uint64(value, option);
    if (result > std::numeric_limits<uint32_t>::max())
        throw std::out_of_range(std::string(option) + " is outside the uint32 range");
    return static_cast<uint32_t>(result);
}

static uint64_t require_mebibytes(StringView value, StringView option)
{
    const uint64_t count = require_uint64(value, option);
    if (count > std::numeric_limits<uint64_t>::max() / (1024 * 1024))
        throw std::out_of_range(std::string(option) + " is too large");
    return count * 1024 * 1024;
}

static StringView require_value(int argc, char** argv, int& index, StringView option)
{
    if (++index >= argc)
        throw std::invalid_argument(std::string(option) + " requires a value");
    return argv[index];
}

static std::vector<uint32_t> parse_device_indices(StringView value)
{
    std::vector<uint32_t> result;
    std::size_t start = 0;
    while (start <= value.size())
    {
        const std::size_t comma = value.find(',', start);
        const StringView item = value.substr(start, comma == StringView::npos ? value.size() - start : comma - start);
        if (item.empty())
            throw std::invalid_argument("--device contains an empty device index");
        result.push_back(require_uint32(item, "--device"));
        if (comma == StringView::npos)
            break;
        start = comma + 1;
    }
    if (result.empty())
        throw std::invalid_argument("--device requires at least one device index");
    return result;
}

static HybridMode parse_hybrid_mode(StringView value)
{
    if (value == "auto")
        return HybridMode::Auto;
    if (value == "cpu")
        return HybridMode::CpuOnly;
    if (value == "hybrid")
        return HybridMode::HybridExperts;
    throw std::invalid_argument("unknown backend: " + std::string(value));
}

static ExpertMemoryMode parse_expert_memory_mode(StringView value)
{
    if (value == "auto")
        return ExpertMemoryMode::Auto;
    if (value == "eager")
        return ExpertMemoryMode::Eager;
    if (value == "on-demand")
        return ExpertMemoryMode::OnDemand;
    throw std::invalid_argument("unknown expert memory mode: " + std::string(value));
}

static ExpertIoMode parse_expert_io_mode(StringView value)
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
            result.expert_host_layers = require_uint32(require_value(argc, argv, index, "--expert-host-layers"), "--expert-host-layers");
        else if (argument == "--expert-io-mode")
            result.expert_io_mode = parse_expert_io_mode(require_value(argc, argv, index, "--expert-io-mode"));
        else if (argument == "--profile-expert-time")
            result.flags |= static_cast<uint32_t>(OptionProfileExpertTime);
        else if (argument == "--dense-decode-f16")
            result.optimization_flags |= OptimizationVulkanDenseDecodeF16;
        else if (argument == "--no-dense-decode-f16")
            result.optimization_flags &= ~OptimizationVulkanDenseDecodeF16;
        else if (argument == "--packed-submission")
            result.optimization_flags |= OptimizationVulkanPackedSubmission;
        else if (argument == "--packed-ffn")
            result.optimization_flags |= OptimizationVulkanPackedFfn;
        else
            throw std::invalid_argument("unknown worker option: " + argument);
    }
    return result;
}

static bool extract_json_element(StringView array_json, std::size_t& position, StringView& element)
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

static std::vector<StringView> parse_json_array_elements(StringView array_json, StringView field_name)
{
    std::size_t position = skip_space(array_json, 0);
    if (position >= array_json.size() || array_json[position] != '[')
        throw std::invalid_argument(std::string(field_name) + " must be a JSON array");
    ++position;
    std::vector<StringView> items;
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
        StringView element;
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

static uint32_t request_uint(StringView request, StringView key, uint32_t default_value)
{
    if (!find_manifest_member(request, key))
        return default_value;
    const Optional<int64_t> value = json_integer(request, key);
    if (!value)
        throw std::invalid_argument(std::string(key) + " must be an integer");
    if (*value < 0 || static_cast<uint64_t>(*value) > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument(std::string(key) + " is outside the uint32 range");
    return static_cast<uint32_t>(*value);
}

static bool request_bool(StringView request, StringView key, bool default_value)
{
    if (!find_manifest_member(request, key))
        return default_value;
    const Optional<bool> value = json_boolean(request, key);
    if (!value)
        throw std::invalid_argument(std::string(key) + " must be a boolean");
    return *value;
}

static float request_float(StringView request, StringView key, float default_value)
{
    if (!find_manifest_member(request, key))
        return default_value;
    const Optional<double> value = json_number(request, key);
    if (!value)
        throw std::invalid_argument(std::string(key) + " must be a number");
    return static_cast<float>(*value);
}

static std::vector<int32_t> request_tokens(StringView request, StringView key, bool required)
{
    const Optional<std::vector<int64_t>> values = json_integer_array(request, key);
    if (!values)
    {
        if (required || find_manifest_member(request, key))
            throw std::invalid_argument(std::string(key) + " must be an integer array");
        return std::vector<int32_t>();
    }
    std::vector<int32_t> result;
    result.reserve(values->size());
    for (size_t i = 0; i < values->size(); ++i)
    {
        const int64_t value = (*values)[i];
        if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument(std::string(key) + " contains an out-of-range token ID");
        result.push_back(static_cast<int32_t>(value));
    }
    if (required && result.empty())
        throw std::invalid_argument(std::string(key) + " must not be empty");
    return result;
}

static std::vector<std::string> json_string_array(StringView obj, StringView key)
{
    const Optional<StringView> member = find_manifest_member(obj, key);
    if (!member)
        return std::vector<std::string>();
    std::vector<std::string> out;
    const std::vector<StringView> elems = parse_json_array_elements(*member, key);
    for (size_t i = 0; i < elems.size(); ++i)
    {
        const StringView item = elems[i];
        std::size_t pos = 0;
        std::string text;
        if (item.empty() || item.front() != '"' || !parse_json_string(item, pos, &text) || pos != item.size() || text.empty())
            throw std::invalid_argument(std::string(key) + " must contain non-empty strings");
        out.push_back(std::move(text));
    }
    return out;
}

static std::string file_media_key(const std::string& path)
{
    const FilePath native(path);
    uint64_t size = 0;
    uint64_t ticks = 0;
    if (!fs_file_size(native, &size) || !fs_last_write_time(native, &ticks))
        return std::string();
    return path + "|" + std::to_string(size) + "|" + std::to_string(ticks);
}

static std::vector<uint8_t> read_bytes_file(const std::string& path, const char* kind)
{
    std::ifstream stream = fs_open_ifstream(FilePath(path), std::ios::binary | std::ios::ate);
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

static std::vector<WorkerMediaIdentity> filter_historical_media(const std::vector<WorkerMediaIdentity>& media,
                                                                size_t prefix)
{
    std::vector<WorkerMediaIdentity> subset;
    for (size_t i = 0; i < media.size(); ++i)
    {
        if (media[i].row_end <= prefix)
            subset.push_back(media[i]);
    }
    return subset;
}

static void append_vis_media_slot(const VisOut& ve,
                                  const std::string& key,
                                  uint32_t req_modality,
                                  const MmCfg& mm,
                                  int32_t pad_id,
                                  const std::string& start_text,
                                  const std::string& end_text,
                                  const std::string& pad_text,
                                  std::vector<WorkerMediaSlot>& media_slots,
                                  std::string& flattened)
{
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
}

static int worker_stream_callback(const StreamToken* token, void* userdata);
static void worker_metrics_thread_main(WorkerMetricsContext* ctx);
static void worker_generate_thread_main(WorkerGenerateArgs* args);

class Worker
{
private:
    Runtime& runtime;
    Model& model;
    bool native_text_supported;
    uint32_t model_context_limit;
    WorkerVisionInfo vision;
    MmCfg media;
    std::unordered_map<std::string, WorkerSession> sessions;
    Mutex output_mutex;
    std::thread generation_thread;
    AtomicInt32 generation_running;
    AtomicInt32 cancel_requested;
    std::string active_request_id;
    ProcessTelemetrySampler telemetry_sampler;
    GpuTelemetrySampler gpu_telemetry_sampler;
    WorkerGenerateArgs active_gen_args;

    static const size_t vision_cache_limit = 8;
    mutable std::vector<CachedVision> vision_cache;

    const VisOut* cached_vision(const std::string& key) const
    {
        if (key.empty())
            return 0;
        for (size_t i = 0; i < vision_cache.size(); ++i)
        {
            if (vision_cache[i].key == key)
                return vision_cache[i].value;
        }
        return 0;
    }

    const VisOut* store_vision(const std::string& key, VisOut* value) const
    {
        if (key.empty())
        {
            delete value;
            return 0;
        }
        if (vision_cache.size() >= vision_cache_limit)
        {
            delete vision_cache.front().value;
            vision_cache.erase(vision_cache.begin());
        }
        CachedVision entry;
        entry.key = key;
        entry.value = value;
        vision_cache.push_back(std::move(entry));
        return value;
    }

    void clear_vision_cache()
    {
        for (size_t i = 0; i < vision_cache.size(); ++i)
            delete vision_cache[i].value;
        vision_cache.clear();
    }

    std::vector<int32_t> encode_text_ids(StringView text) const
    {
        std::vector<int32_t> tokens;
        const int rc = model.encode_text(text.data(), text.size(), &tokens);
        if (rc != NCNN_MOE_OK)
        {
            if (rc == NCNN_MOE_ERR_INVALID_ARG)
                throw std::invalid_argument(model.last_error());
            throw std::runtime_error(model.last_error());
        }
        return tokens;
    }

    int32_t resolve_single_token(const char* text) const
    {
        std::vector<int32_t> tokens;
        const int rc = model.encode_text(text, std::strlen(text), &tokens);
        return (rc == NCNN_MOE_OK && tokens.size() == 1) ? tokens.front() : -1;
    }

    void init_media()
    {
        if (model.descriptor().mm_cfg)
            media = *model.descriptor().mm_cfg;
#if NCNN_MOE_WITH_AUDIO || NCNN_MOE_WITH_VISION
        const auto resolve = [&](int32_t& id, std::initializer_list<const char*> names) {
            if (id >= 0)
                return;
            for (const char* name : names)
            {
                id = resolve_single_token(name);
                if (id >= 0)
                    return;
            }
        };
#endif
#if NCNN_MOE_WITH_AUDIO
        if (media.in_mods & MmModAudio)
        {
            resolve(media.aud_start, {"<|audio>"});
            resolve(media.aud_end, {"<audio|>"});
            resolve(media.aud_tok, {"<|audio|>"});
        }
#else
        media.in_mods &= ~MmModAudio;
        media.out_mods &= ~MmModAudio;
#endif
#if NCNN_MOE_WITH_VISION
        if (media.vis_mode != VisMode::None)
        {
            resolve(media.vis_start, {"<|vision_start|>", "<|image>", "<|vis_start|>"});
            resolve(media.vis_end, {"<|vision_end|>", "<image|>", "<|vis_end|>"});
            resolve(media.img_tok, {"<|image_pad|>", "<|image|>", "<image>"});
            resolve(media.vid_tok, {"<|video_pad|>"});
            resolve(media.vis_row, {"<|vis_sep|>"});
        }
        const VisionTokens range = model.vision_tokens();
        if (!range.enabled())
            return;
        const int32_t img_start = resolve_single_token("<|img_start|>");
        const int32_t img_end = resolve_single_token("<|img_end|>");
        const int32_t vis_row = resolve_single_token("<|vis_row|>");
        if (img_start < 0 || img_end < 0 || vis_row < 0)
            return;
        vision.start_id = range.start;
        vision.count = range.count;
        vision.img_start_id = img_start;
        vision.img_end_id = img_end;
        vision.vis_row_id = vis_row;
#else
        media.in_mods &= ~(MmModImage | MmModVideo);
        media.out_mods &= ~(MmModImage | MmModVideo);
        media.vis_mode = VisMode::None;
#endif
    }

    std::string pick_special_token(int32_t expected_id, const char* const* candidates, size_t count) const
    {
        if (expected_id < 0)
            return std::string();
        for (size_t i = 0; i < count; ++i)
        {
            if (resolve_single_token(candidates[i]) == expected_id)
                return candidates[i];
        }
        return std::string();
    }

    void emit_ready()
    {
        const RuntimeInfo& info = runtime.info();
        const MoeModelDescriptor& descriptor = model.descriptor();
        const CompiledModel& compiled = model_compiled(model);
        const EffectiveOption& effective = compiled.opt;
        const ModelMemoryPlan& memory_plan = compiled.memory_plan;
        const MmInfo mm = media.to_info();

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
            model_json.add_bool("plain_chat", model.plain_chat());
            model_json.add_raw("stop_tokens", json_ints(model.stop_tokens()));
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
            std::vector<StringView> inputs;
            if ((mm.in_mods & MmModImage) != 0)
                inputs.push_back("image");
            if ((mm.in_mods & MmModVideo) != 0)
                inputs.push_back("video");
            if ((mm.in_mods & MmModAudio) != 0)
                inputs.push_back("audio");
            std::vector<StringView> outputs;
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

        JsonObject result = event_json("ready", StringView());
        result.add_string("protocol", "ncnn-moe-v3");
        result.add_raw("model", model_json.finish());
        result.add_raw("resources", resources.finish());
        result.add_raw("hardware", hardware.finish());
        emit(result.finish());
    }

    std::vector<int32_t> encode_messages(StringView request,
                                         StringView messages_json,
                                         WorkerMultimodalPrompt* multimodal) const
    {
        const std::string reasoning_effort = json_string(request, "reasoning_effort").value_or("");
        const bool enable_thinking = request_bool(request, "enable_thinking", reasoning_effort != "off");
        return encode_worker_messages(messages_json, enable_thinking, multimodal, reasoning_effort,
                                      request_bool(request, "preserve_thinking", true));
    }

    std::vector<int32_t> encode_worker_messages(StringView messages_json,
                                                bool enable_thinking,
                                                WorkerMultimodalPrompt* multimodal,
                                                StringView reasoning_effort = StringView(),
                                                bool preserve_thinking = true) const
    {
        if (!native_text_supported)
            throw std::invalid_argument("native message input is not supported for this model");
        const std::vector<StringView> message_views = parse_json_array_elements(messages_json, "messages");
        if (message_views.empty())
            throw std::invalid_argument("messages must not be empty");

        const MmCfg& mm = media;
        std::vector<WorkerImageSlot> slots;
        std::vector<WorkerMediaSlot> media_slots;
        std::string normalized = "[";
        bool any_structured = false;

        for (std::size_t msg_index = 0; msg_index < message_views.size(); ++msg_index)
        {
            const StringView item = message_views[msg_index];
            if (msg_index != 0)
                normalized.push_back(',');
            const Optional<std::string> role = json_string(item, "role");
            const Optional<StringView> content_view = find_manifest_member(item, "content");
            if (!role || !content_view)
                throw std::invalid_argument("each message requires role and content");

            const std::size_t first_char = skip_space(*content_view, 0);
            if (first_char >= content_view->size() || (*content_view)[first_char] != '[')
            {
                normalized.append(item.data(), item.size());
                continue;
            }
            any_structured = true;
            std::string flattened;
            const std::vector<StringView> parts = parse_json_array_elements(*content_view, "content");
            for (size_t pi = 0; pi < parts.size(); ++pi)
            {
                const StringView part = parts[pi];
                const Optional<std::string> kind = json_string(part, "type");
                if (!kind)
                    throw std::invalid_argument("structured content part requires type");
                if (*kind == "text")
                {
                    const Optional<std::string> text_value = json_string(part, "text");
                    if (!text_value)
                        throw std::invalid_argument("text part requires text");
                    flattened += *text_value;
                }
                else if (*kind == "image" && mm.vis_mode == VisMode::Discrete)
                {
                    if (!vision.enabled())
                        throw std::invalid_argument("model does not support multimodal discrete image tokens");
                    const uint32_t patch = mm.vit.patch != 0 ? mm.vit.patch : 16;
                    WorkerImageSlot slot;
                    const Optional<std::vector<int64_t>> codes_i64 = json_integer_array(part, "codes");
                    if (codes_i64)
                    {
                        const Optional<int64_t> h = json_integer(part, "height");
                        const Optional<int64_t> w = json_integer(part, "width");
                        if (!h || !w || *h <= 0 || *w <= 0
                            || *h > std::numeric_limits<uint32_t>::max()
                            || *w > std::numeric_limits<uint32_t>::max()
                            || (*h % patch) != 0 || (*w % patch) != 0)
                        {
                            throw std::invalid_argument("image part requires valid height and width multiples of the patch size");
                        }
                        const uint32_t grid_h = static_cast<uint32_t>(*h) / patch;
                        const uint32_t grid_w = static_cast<uint32_t>(*w) / patch;
                        if (static_cast<uint64_t>(grid_h) * grid_w != codes_i64->size())
                            throw std::invalid_argument("image codes length does not match (height/patch)*(width/patch)");
                        slot.height = static_cast<uint32_t>(*h);
                        slot.width = static_cast<uint32_t>(*w);
                        slot.codes.reserve(codes_i64->size());
                        for (size_t ci = 0; ci < codes_i64->size(); ++ci)
                        {
                            const int64_t code = (*codes_i64)[ci];
                            if (code < 0 || static_cast<uint64_t>(code) >= vision.count)
                                throw std::invalid_argument("image codebook index is outside model vision vocabulary");
                            slot.codes.push_back(static_cast<int32_t>(code));
                        }
                    }
                    else
                    {
                        const Optional<std::string> path_value = json_string(part, "path");
                        if (!path_value)
                            throw std::invalid_argument("discrete image part requires codes or path");
                        const std::vector<uint8_t> bmp = read_bytes_file(*path_value, "image");
                        VisOut encoded_vis;
                        if (model.encode_bmp(bmp.data(), bmp.size(), &encoded_vis) != NCNN_MOE_OK)
                            throw std::runtime_error(std::string("discrete vision encoder failed: ") + model.last_error());
                        slot.height = encoded_vis.h * patch;
                        slot.width = encoded_vis.w * patch;
                        slot.codes = std::move(encoded_vis.codes);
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
                        const Optional<std::string> path_value = json_string(part, "path");
                        if (path_value)
                            paths.push_back(*path_value);
                    }
                    if (paths.empty() || (!is_video && paths.size() != 1))
                        throw std::invalid_argument(*kind + " part requires BMP path or paths");

                    const int32_t pad_id = (is_video && !mm.vid_frames && mm.vid_tok >= 0) ? mm.vid_tok : mm.img_tok;
                    if (pad_id < 0)
                        throw std::invalid_argument("model vision placeholder token ID is not configured");
                    static const char* const start_candidates[3] = {"<|vision_start|>", "<|image>", "<|vis_start|>"};
                    static const char* const end_candidates[3] = {"<|vision_end|>", "<image|>", "<|vis_end|>"};
                    static const char* const pad_candidates[3] = {"<image>", "<|image_pad|>", "<|image|>"};
                    const std::string start_text = pick_special_token(mm.vis_start, start_candidates, 3);
                    const std::string end_text = pick_special_token(mm.vis_end, end_candidates, 3);
                    const std::string pad_text = (start_text.empty() || end_text.empty())
                                                     ? pick_special_token(pad_id, pad_candidates, 3)
                                                     : std::string();
                    if ((start_text.empty() || end_text.empty()) && pad_text.empty())
                        throw std::invalid_argument("cannot resolve vision delimiter token text");

                    if (!is_video || mm.vid_frames)
                    {
                        for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx)
                        {
                            const std::string& p = paths[path_idx];
                            const std::string key = file_media_key(p);
                            const VisOut* encoded = cached_vision(key);
                            VisOut uncached;
                            if (encoded == 0)
                            {
                                const std::vector<uint8_t> bmp = read_bytes_file(p, "image");
                                if (key.empty())
                                {
                                    if (model.encode_bmp(bmp.data(), bmp.size(), &uncached) != NCNN_MOE_OK)
                                        throw std::runtime_error(std::string("vision encoder failed: ") + model.last_error());
                                    encoded = &uncached;
                                }
                                else
                                {
                                    VisOut* vis_out = new VisOut();
                                    if (model.encode_bmp(bmp.data(), bmp.size(), vis_out) != NCNN_MOE_OK)
                                    {
                                        delete vis_out;
                                        throw std::runtime_error(std::string("vision encoder failed: ") + model.last_error());
                                    }
                                    encoded = store_vision(key, vis_out);
                                }
                            }
                            append_vis_media_slot(*encoded, key, req_modality, mm, pad_id,
                                                  start_text, end_text, pad_text, media_slots, flattened);
                        }
                    }
                    else
                    {
                        std::string key;
                        for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx)
                        {
                            const std::string part_key = file_media_key(paths[path_idx]);
                            if (part_key.empty())
                            {
                                key.clear();
                                break;
                            }
                            key += part_key;
                            key.push_back(';');
                        }
                        const VisOut* encoded = cached_vision(key);
                        VisOut uncached;
                        if (encoded == 0)
                        {
                            std::vector<std::vector<uint8_t>> bufs(paths.size());
                            std::vector<const uint8_t*> frame_ptrs(paths.size());
                            std::vector<size_t> frame_sizes(paths.size());
                            for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx)
                            {
                                bufs[path_idx] = read_bytes_file(paths[path_idx], "video frame");
                                frame_ptrs[path_idx] = bufs[path_idx].data();
                                frame_sizes[path_idx] = bufs[path_idx].size();
                            }
                            if (key.empty())
                            {
                                if (model.encode_bmp_frames(frame_ptrs.data(), frame_sizes.data(), paths.size(), &uncached) != NCNN_MOE_OK)
                                    throw std::runtime_error(std::string("vision encoder failed: ") + model.last_error());
                                encoded = &uncached;
                            }
                            else
                            {
                                VisOut* vis_out = new VisOut();
                                if (model.encode_bmp_frames(frame_ptrs.data(), frame_sizes.data(), paths.size(), vis_out) != NCNN_MOE_OK)
                                {
                                    delete vis_out;
                                    throw std::runtime_error(std::string("vision encoder failed: ") + model.last_error());
                                }
                                encoded = store_vision(key, vis_out);
                            }
                        }
                        append_vis_media_slot(*encoded, key, req_modality, mm, pad_id,
                                              start_text, end_text, pad_text, media_slots, flattened);
                    }
                }
                else if (*kind == "audio")
                {
                    if ((mm.in_mods & MmModAudio) == 0 || !mm.aud.enabled())
                        throw std::invalid_argument("model does not support audio input");
                    const Optional<std::string> path_value = json_string(part, "path");
                    if (!path_value)
                        throw std::invalid_argument("audio part requires a WAV path");
                    const std::vector<uint8_t> wav = read_bytes_file(*path_value, "audio");
                    AudOut ae;
                    if (model.encode_wav(wav.data(), wav.size(), &ae) != NCNN_MOE_OK)
                        throw std::runtime_error(std::string("audio encoder failed: ") + model.last_error());
                    if (ae.emb.size() != static_cast<size_t>(ae.n_tok) * mm.aud.out_dim)
                        throw std::runtime_error("audio feature count does not match token_count * out_hidden_size");
                    if (mm.aud_tok < 0)
                        throw std::invalid_argument("model audio token ID is not configured");

                    static const char* const aud_start_candidates[2] = {"<|audio_start|>", "<|audio>"};
                    static const char* const aud_end_candidates[2] = {"<|audio_end|>", "<audio|>"};
                    static const char* const aud_pad_candidates[2] = {"<|audio_pad|>", "<|audio|>"};
                    const std::string start_text = pick_special_token(mm.aud_start, aud_start_candidates, 2);
                    const std::string end_text = pick_special_token(mm.aud_end, aud_end_candidates, 2);
                    const std::string pad_text = (start_text.empty() || end_text.empty())
                                                     ? pick_special_token(mm.aud_tok, aud_pad_candidates, 2)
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

        const StringView chat_input = any_structured ? StringView(normalized) : messages_json;
        const std::string effort_str = reasoning_effort.empty() ? std::string() : std::string(reasoning_effort);
        std::vector<int32_t> tokens;
        const int encode_rc = model.encode_chat(chat_input.data(),
                                                chat_input.size(),
                                                &tokens,
                                                enable_thinking,
                                                effort_str.empty() ? 0 : effort_str.c_str(),
                                                preserve_thinking);
        if (encode_rc != NCNN_MOE_OK)
        {
            if (encode_rc == NCNN_MOE_ERR_INVALID_ARG)
                throw std::invalid_argument(model.last_error());
            throw std::runtime_error(model.last_error());
        }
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

            std::vector<int32_t>::iterator found = std::search(tokens.begin(), tokens.end(), pattern.begin(), pattern.end());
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

        std::vector<MropeRegion> mrope_regions;
        if (multimodal != 0)
        {
            multimodal->active = true;
            multimodal->hidden_size = model.descriptor().hidden_size;
        }

        for (size_t si = 0; si < media_slots.size(); ++si)
        {
            WorkerMediaSlot& slot = media_slots[si];
            const std::vector<int32_t> tag_ids = encode_text_ids(slot.tag);
            if (tag_ids.empty())
                throw std::runtime_error("failed to encode internal multimodal marker");
            std::vector<int32_t> pattern;
            pattern.reserve(tag_ids.size() + 2);
            pattern.push_back(slot.left_anchor_id);
            pattern.insert(pattern.end(), tag_ids.begin(), tag_ids.end());
            pattern.push_back(slot.right_anchor_id);
            std::vector<int32_t>::iterator found = std::search(tokens.begin(), tokens.end(), pattern.begin(), pattern.end());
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
            if (multimodal != 0)
            {
                for (size_t ei = 0; ei < multimodal->spans.size(); ++ei)
                {
                    if (multimodal->spans[ei].row_begin > splice_pos)
                        multimodal->spans[ei].row_begin = static_cast<uint32_t>(static_cast<std::ptrdiff_t>(multimodal->spans[ei].row_begin) + delta);
                }
            }
            for (size_t ri = 0; ri < mrope_regions.size(); ++ri)
            {
                if (mrope_regions[ri].row_begin > splice_pos)
                    mrope_regions[ri].row_begin = static_cast<uint32_t>(static_cast<std::ptrdiff_t>(mrope_regions[ri].row_begin) + delta);
            }

            const uint32_t embed_start = splice_pos + (slot.emit_outer_anchors ? 1u : 0u);
            if (multimodal != 0)
            {
                if (use_vis_rows)
                {
                    const size_t row_elems = static_cast<size_t>(slot.grid_w) * multimodal->hidden_size;
                    for (uint32_t r = 0; r < slot.grid_h; ++r)
                    {
                        WorkerEmbeddingSpan es;
                        es.row_begin = embed_start + r * (slot.grid_w + 1);
                        es.values.assign(slot.embeddings.begin() + static_cast<std::ptrdiff_t>(r * row_elems),
                                         slot.embeddings.begin() + static_cast<std::ptrdiff_t>((r + 1) * row_elems));
                        es.modality = slot.modality;
                        multimodal->spans.push_back(std::move(es));
                    }
                }
                else
                {
                    WorkerEmbeddingSpan es;
                    es.row_begin = embed_start;
                    es.values = std::move(slot.embeddings);
                    es.modality = slot.modality;
                    multimodal->spans.push_back(std::move(es));
                }
                if (!slot.key.empty())
                {
                    WorkerMediaIdentity id;
                    id.key = slot.key;
                    id.row_end = embed_start + slot.token_count;
                    multimodal->media.push_back(std::move(id));
                }
            }
            if (!use_vis_rows && mm.uses_mrope && slot.modality != MmModAudio)
            {
                MropeRegion reg;
                reg.row_begin = embed_start;
                reg.token_count = slot.token_count;
                reg.grid_t = slot.grid_t;
                reg.grid_h = slot.grid_h;
                reg.grid_w = slot.grid_w;
                mrope_regions.push_back(reg);
            }
        }

        if (multimodal != 0 && mm.uses_mrope && !mrope_regions.empty())
        {
            std::sort(mrope_regions.begin(), mrope_regions.end(), &compare_mrope_region);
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

    void append_extra_stop_tokens(StringView request, std::vector<int32_t>& stop_tokens) const
    {
        const Optional<StringView> extra = find_manifest_member(request, "extra_stop_tokens");
        if (!extra)
            return;
        const uint32_t vocab_size = model.descriptor().vocabulary_size;
        const std::vector<StringView> items = parse_json_array_elements(*extra, "extra_stop_tokens");
        for (size_t i = 0; i < items.size(); ++i)
        {
            const StringView item = items[i];
            int32_t resolved_id = -1;
            if (!item.empty() && item.front() == '"')
            {
                if (!native_text_supported)
                    throw std::invalid_argument("string stop tokens require native tokenizer support");
                std::size_t pos = 0;
                std::string text;
                if (!parse_json_string(item, pos, &text) || pos != item.size() || text.empty())
                    throw std::invalid_argument("extra_stop_tokens contains an invalid string");
                std::vector<int32_t> encoded;
                if (model.encode_text(text.data(), text.size(), &encoded) != NCNN_MOE_OK || encoded.size() != 1)
                    throw std::invalid_argument("stop token string did not map to a single token ID: " + text);
                resolved_id = encoded.front();
            }
            else
            {
                int64_t parsed_id = -1;
                if (!parse_i64(item.data(), item.data() + item.size(), &parsed_id)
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

    static std::string reset_session_error(Session* session) noexcept
    {
        try
        {
            const int rc = session->reset();
            return rc == NCNN_MOE_OK ? std::string() : std::string(session->last_error());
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

    uint32_t effective_context_limit(uint32_t requested) const noexcept
    {
        if (model_context_limit == 0)
            return requested;
        return requested == 0 ? model_context_limit : std::min(model_context_limit, requested);
    }

    WorkerSession& find_session(StringView session_id)
    {
        const std::unordered_map<std::string, WorkerSession>::iterator it = sessions.find(std::string(session_id));
        if (it == sessions.end())
            throw std::invalid_argument("unknown session: " + std::string(session_id));
        return it->second;
    }

    void handle_create_session(StringView request)
    {
        const Optional<std::string> session_id = json_string(request, "session_id");
        if (!session_id || session_id->empty())
            throw std::invalid_argument("create_session requires a non-empty session_id");
        if (sessions.find(*session_id) != sessions.end())
            throw std::invalid_argument("session already exists: " + *session_id);
        SessionOptions options;
        options.sampling_seed = static_cast<uint64_t>(json_integer(request, "seed").value_or(0));
        options.prefill_chunk_size = request_uint(request, "prefill_chunk_size", options.prefill_chunk_size);
        options.use_speculative_context = request_bool(request, "enable_speculative_context", true);

        Session* sess = new Session();
        if (runtime.create_session(&model, sess, options) != NCNN_MOE_OK)
        {
            delete sess;
            throw std::runtime_error(runtime.last_error());
        }
        WorkerSession entry;
        entry.session = sess;
        sessions.emplace(*session_id, std::move(entry));
        JsonObject result = event_json("session_created", StringView());
        result.add_string("session_id", *session_id);
        result.add_uint("seq", 0);
        emit(result.finish());
    }

    void handle_reset(StringView request)
    {
        const Optional<std::string> session_id = json_string(request, "session_id");
        if (!session_id)
            throw std::invalid_argument("reset requires session_id");
        if (generation_running.load() != 0)
            throw std::invalid_argument("cannot reset while a generation is active; cancel it first");
        WorkerSession& worker_session = find_session(*session_id);
        worker_session.committed_tokens.clear();
        worker_session.committed_media.clear();
        const int rc = worker_session.session->reset();
        if (rc != NCNN_MOE_OK)
        {
            emit_error(StringView(), worker_session.session->last_error(), status_code_name(rc));
            return;
        }
        JsonObject result = event_json("reset", StringView());
        result.add_string("session_id", *session_id);
        emit(result.finish());
    }

    void handle_compact(StringView request)
    {
        const Optional<std::string> session_id = json_string(request, "session_id");
        if (!session_id)
            throw std::invalid_argument("compact requires session_id");
        if (generation_running.load() != 0)
            throw std::invalid_argument("cannot compact while a generation is active; cancel it first");
        WorkerSession& worker_session = find_session(*session_id);
        const Optional<StringView> messages = find_manifest_member(request, "messages");
        const Optional<StringView> replay = find_manifest_member(request, "replay_tokens");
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
        {
            replay_tokens = request_tokens(request, "replay_tokens", false);
        }

        const uint32_t vocabulary_size = model.descriptor().vocabulary_size;
        for (size_t i = 0; i < replay_tokens.size(); ++i)
        {
            const int32_t token_id = replay_tokens[i];
            if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocabulary_size)
                throw std::invalid_argument("replay_tokens contains an ID outside the model vocabulary");
        }
        const uint32_t context_limit = effective_context_limit(request_uint(request, "context_tokens", 0));
        if (context_limit != 0 && replay_tokens.size() > context_limit)
        {
            emit_context_overflow(StringView(), replay_tokens.size(), context_limit);
            return;
        }
        worker_session.committed_tokens.clear();
        worker_session.committed_media.clear();
        const int reset_rc = worker_session.session->reset();
        if (reset_rc != NCNN_MOE_OK)
        {
            emit_error(StringView(), worker_session.session->last_error(), status_code_name(reset_rc));
            return;
        }
        if (!replay_tokens.empty())
        {
            Prefill prefill = worker_session.session->create_prefill();
            const int prefill_rc = prefill.run(replay_tokens.data(), replay_tokens.size(), 0);
            if (prefill_rc != NCNN_MOE_OK)
            {
                const std::string reset_error = reset_session_error(worker_session.session);
                const std::string err_msg = prefill.last_error();
                const std::string message = reset_error.empty()
                                                ? err_msg
                                                : err_msg + "; session reset failed: " + reset_error;
                const char* code = reset_error.empty() ? status_code_name(prefill_rc) : "worker_exception";
                emit_error(StringView(), message, code);
                return;
            }
        }
        if (messages)
            worker_session.committed_tokens = std::move(replay_tokens);
        JsonObject result = event_json("compacted", StringView());
        result.add_string("session_id", *session_id);
        result.add_uint("seq", worker_session.session->sequence_length());
        emit(result.finish());
    }

    void handle_stats(StringView request)
    {
        const Optional<std::string> session_id = json_string(request, "session_id");
        if (!session_id)
            throw std::invalid_argument("stats requires session_id");
        WorkerSession& worker_session = find_session(*session_id);
        const Optional<StringView> messages = find_manifest_member(request, "messages");
        std::vector<int32_t> prompt_tokens;
        if (messages)
            prompt_tokens = encode_messages(request, *messages, 0);
        const SessionMetrics metrics = worker_session.session->metrics();
        JsonObject result = event_json("stats", StringView());
        result.add_string("session_id", *session_id);
        result.add_uint("seq", worker_session.session->sequence_length());
        if (messages)
            result.add_uint("prompt_count", prompt_tokens.size());
        result.add_raw("timing", compact_timing_json(metrics.timing));
        result.add_raw("generation", detailed_expert_metrics_json(metrics.generation));
        result.add_raw("cumulative", detailed_expert_metrics_json(metrics.cumulative));
        const SessionStatistics cumulative_statistics = worker_session.session->statistics();
        result.add_raw("layers", layer_profile_json(cumulative_statistics));
        if (request_bool(request, "memory", false))
            result.add_raw("memory", memory_snapshot_json(*worker_session.session));
        result.add_uint("kv_cache_logical_bytes", metrics.cumulative.kv_cache_logical_size);
        result.add_uint("kv_cache_allocated_bytes", metrics.cumulative.kv_cache_allocated_size);
        result.add_raw("process", process_telemetry_json(telemetry_sampler));
        result.add_raw("gpu", gpu_telemetry_json(gpu_telemetry_sampler));
        emit(result.finish());
    }

    void parse_generation_options(StringView request, bool messages, GenerateRequest& parsed) const
    {
        SamplingOptions& sampling = parsed.options.sampling;
        parsed.options.max_new_tokens = request_uint(request, "max_new_tokens", parsed.options.max_new_tokens);
        parsed.options.use_speculative = request_bool(request, "enable_speculative", false);
        if (find_manifest_member(request, "stop_tokens"))
            parsed.options.stop_tokens = request_tokens(request, "stop_tokens", false);
        else if (messages)
            parsed.options.stop_tokens = model.stop_tokens();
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

    bool prepare_generation(GenerateRequest& parsed,
                            WorkerSession& worker_session,
                            std::vector<int32_t>& full_prompt,
                            bool messages,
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
        if (reusable && parsed.multimodal.active)
        {
            const size_t prefix = committed.size();
            const uint32_t hidden_size = parsed.multimodal.hidden_size;
            for (size_t i = 0; i < parsed.multimodal.spans.size(); ++i)
            {
                const WorkerEmbeddingSpan& span = parsed.multimodal.spans[i];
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
                reusable = filter_historical_media(worker_session.committed_media, prefix)
                           == filter_historical_media(parsed.multimodal.media, prefix);
            }
            if (reusable)
            {
                std::vector<WorkerEmbeddingSpan> delta_spans;
                delta_spans.reserve(parsed.multimodal.spans.size());
                for (size_t i = 0; i < parsed.multimodal.spans.size(); ++i)
                {
                    WorkerEmbeddingSpan& span = parsed.multimodal.spans[i];
                    const size_t rows = hidden_size == 0 ? 0 : span.values.size() / hidden_size;
                    if (rows == 0 || static_cast<size_t>(span.row_begin) + rows <= prefix)
                        continue;
                    span.row_begin = static_cast<uint32_t>(static_cast<size_t>(span.row_begin) - prefix);
                    delta_spans.push_back(std::move(span));
                }
                parsed.multimodal.spans = std::move(delta_spans);
                if (!parsed.multimodal.mrope_positions.empty())
                {
                    if (parsed.multimodal.mrope_positions.size() == full_prompt.size() * 3)
                    {
                        const int64_t* begin = parsed.multimodal.mrope_positions.data() + prefix * 3;
                        parsed.multimodal.mrope_positions.assign(begin, begin + (full_prompt.size() - prefix) * 3);
                    }
                    else
                    {
                        parsed.multimodal.mrope_positions.clear();
                    }
                }
                parsed.multimodal.active = true;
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
            const int reset_rc = worker_session.session->reset();
            if (reset_rc != NCNN_MOE_OK)
            {
                worker_session.committed_tokens.clear();
                worker_session.committed_media.clear();
                emit_error(parsed.request_id, worker_session.session->last_error(), status_code_name(reset_rc));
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

    void handle_generate(StringView request)
    {
        if (generation_running.load() != 0)
            throw std::invalid_argument("only one generation can run at a time; cancel it first");
        if (generation_thread.joinable())
            generation_thread.join();
        GenerateRequest parsed;
        parsed.request_id = json_string(request, "request_id").value_or("generate");
        parsed.session_id = json_string(request, "session_id").value_or("main");
        const Optional<StringView> messages = find_manifest_member(request, "messages");
        const Optional<StringView> prompt = find_manifest_member(request, "prompt_tokens");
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
                parsed.multimodal = std::move(multimodal);
            if (find_manifest_member(request, "assistant_prefix"))
            {
                const Optional<std::string> prefix = json_string(request, "assistant_prefix");
                if (!prefix)
                    throw std::invalid_argument("assistant_prefix must be a string");
                const std::vector<int32_t> prefix_ids = prefix->empty() ? std::vector<int32_t>() : encode_text_ids(*prefix);
                full_prompt.insert(full_prompt.end(), prefix_ids.begin(), prefix_ids.end());
            }
        }
        else
        {
            parsed.prompt_tokens = request_tokens(request, "prompt_tokens", true);
            const uint32_t vocabulary_size = model.descriptor().vocabulary_size;
            for (size_t i = 0; i < parsed.prompt_tokens.size(); ++i)
            {
                const int32_t token_id = parsed.prompt_tokens[i];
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
        active_gen_args.worker = this;
        active_gen_args.request = std::move(parsed);
        active_gen_args.worker_session = &worker_session;
        cancel_requested.store(0);
        generation_running.store(1);
        try
        {
            generation_thread = std::thread(&worker_generate_thread_main, &active_gen_args);
        }
        catch (...)
        {
            worker_session.committed_tokens.clear();
            worker_session.committed_media.clear();
            generation_running.store(0);
            active_request_id.clear();
            emit_error(request_id, "could not start generation thread", "worker_exception");
        }
    }

    void handle_decode_image(StringView request)
    {
        const std::string request_id = json_string(request, "request_id").value_or("decode_image");
        const Optional<int64_t> h = json_integer(request, "height");
        const Optional<int64_t> w = json_integer(request, "width");
        const Optional<std::vector<int64_t>> codes_i64 = json_integer_array(request, "codes");
        const Optional<std::string> out_path = json_string(request, "path");
        if (!h || !w || !codes_i64 || !out_path || out_path->empty() || *h <= 0 || *w <= 0
            || *h > std::numeric_limits<uint32_t>::max()
            || *w > std::numeric_limits<uint32_t>::max())
        {
            throw std::invalid_argument("decode_image requires positive height, width, codes array, and output BMP path");
        }
        std::vector<int32_t> codes;
        codes.reserve(codes_i64->size());
        for (size_t i = 0; i < codes_i64->size(); ++i)
        {
            const int64_t code = (*codes_i64)[i];
            if (code < std::numeric_limits<int32_t>::min() || code > std::numeric_limits<int32_t>::max())
                throw std::invalid_argument("decode_image codes contains an out-of-range integer");
            codes.push_back(static_cast<int32_t>(code));
        }
        std::vector<uint8_t> bmp;
        const int dec_rc = model.decode_bmp(codes.data(), codes.size(),
                                            static_cast<uint32_t>(*h), static_cast<uint32_t>(*w), &bmp);
        if (dec_rc != NCNN_MOE_OK)
        {
            emit_error(request_id, model.last_error(), status_code_name(dec_rc));
            return;
        }
        std::ofstream out = fs_open_ofstream(FilePath(*out_path), std::ios::binary | std::ios::trunc);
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

    void handle_cancel(StringView request)
    {
        const std::string request_id = json_string(request, "request_id").value_or("");
        if (generation_running.load() == 0)
            throw std::invalid_argument("no generation is active");
        if (!request_id.empty() && request_id != active_request_id)
            throw std::invalid_argument("request_id does not match the active generation");
        cancel_requested.store(1);
        emit(event_json("cancel_requested", request_id).finish());
    }

public:
    Worker(Runtime& _runtime, Model& _model)
        : runtime(_runtime),
          model(_model),
          native_text_supported(!_model.stop_tokens().empty()),
          model_context_limit(model_compiled(_model).max_context),
          gpu_telemetry_sampler(runtime.info(), model_compiled(_model).opt)
    {
        generation_running.init(0);
        cancel_requested.init(0);
        if (native_text_supported)
            init_media();
        (void)telemetry_sampler.sample();
        emit_ready();
    }

    ~Worker()
    {
        cancel_requested.store(1);
        if (generation_thread.joinable())
            generation_thread.join();
        for (std::unordered_map<std::string, WorkerSession>::iterator it = sessions.begin(); it != sessions.end(); ++it)
        {
            delete it->second.session;
            it->second.session = 0;
        }
        sessions.clear();
        clear_vision_cache();
    }

    void emit(const std::string& value)
    {
        output_mutex.lock();
        std::cout << value << '\n'
                  << std::flush;
        output_mutex.unlock();
    }

    void emit_error(StringView request_id, StringView message, StringView code = "invalid_request") noexcept
    {
        try
        {
            emit(error_json(request_id, code, message).finish());
        }
        catch (...)
        {
        }
    }

    void emit_context_overflow(StringView request_id, uint64_t prompt_count, uint32_t context_limit)
    {
        JsonObject result = error_json(request_id, "context_overflow", "prompt and generation budget exceed the context limit");
        result.add_uint("prompt_count", prompt_count);
        result.add_uint("context_limit", context_limit);
        emit(result.finish());
    }

    void emit_text_token(const std::string& request_id, const StreamToken& token, StringView text)
    {
        JsonObject event = event_json("t", request_id);
        event.add_int("id", token.token_id);
        if (native_text_supported)
            event.add_string("s", text);
        if (token.is_stop_token)
            event.add_bool("stop", true);
        emit(event.finish());
    }

    void flush_pending_text(WorkerStreamContext& ctx)
    {
        for (size_t i = 0; i < ctx.pending_tokens.size(); ++i)
            emit_text_token(*ctx.request_id, ctx.pending_tokens[i], ctx.pending_tokens[i].text);
        ctx.pending_tokens.clear();
    }

    void flush_vis_batch(WorkerStreamContext& ctx)
    {
        if (ctx.vis_batch.empty())
            return;
        JsonObject event = event_json("v", *ctx.request_id);
        event.add_raw("ids", json_ints(ctx.vis_batch));
        emit(event.finish());
        ctx.vis_batch.clear();
    }

    int on_stream_token(const StreamToken& token, WorkerStreamContext& ctx)
    {
        if (native_text_supported && !token.is_stop_token && vision.is_stream_visual_token(token.token_id))
        {
            flush_pending_text(ctx);
            ctx.pending_utf8.clear();
            ctx.vis_batch.push_back(token.token_id);
            if (ctx.vis_batch.size() >= 16 || token.token_id == vision.vis_row_id)
                flush_vis_batch(ctx);
            return cancel_requested.load() == 0 ? 1 : 0;
        }
        flush_vis_batch(ctx);
        if (!native_text_supported)
        {
            emit_text_token(*ctx.request_id, token, StringView());
        }
        else
        {
            std::string text;
            if (model.decode_token(token.token_id, &ctx.pending_utf8, &text) != NCNN_MOE_OK)
                throw std::runtime_error(model.last_error());
            if (!ctx.pending_tokens.empty() || !ctx.pending_utf8.empty())
            {
                StreamToken buffered = token;
                buffered.text = std::move(text);
                ctx.pending_tokens.push_back(std::move(buffered));
                if (ctx.pending_utf8.empty())
                    flush_pending_text(ctx);
            }
            else
            {
                emit_text_token(*ctx.request_id, token, text);
            }
        }
        return cancel_requested.load() == 0 ? 1 : 0;
    }

    void execute_generate(GenerateRequest request, WorkerSession& worker_session)
    {
        Session* session = worker_session.session;
        WorkerStreamContext stream_ctx;
        stream_ctx.worker = this;
        stream_ctx.request_id = &request.request_id;

        WorkerMetricsContext metrics_ctx;
        metrics_ctx.worker = this;
        metrics_ctx.session = session;
        metrics_ctx.request_id = &request.request_id;
        metrics_ctx.interval_ms = request.metrics_interval_ms;
        std::thread metrics_thread;

        try
        {
            if (request.metrics_interval_ms != 0)
                metrics_thread = std::thread(&worker_metrics_thread_main, &metrics_ctx);

            const bool multimodal_request = request.multimodal.active;
            MultimodalPrefill multimodal;
            std::vector<MultimodalEmbeddingSpan> spans;
            if (multimodal_request)
            {
                spans.reserve(request.multimodal.spans.size());
                for (size_t i = 0; i < request.multimodal.spans.size(); ++i)
                {
                    const WorkerEmbeddingSpan& src = request.multimodal.spans[i];
                    MultimodalEmbeddingSpan dst;
                    dst.row_begin = src.row_begin;
                    dst.values = src.values.data();
                    dst.value_count = src.values.size();
                    dst.modality = src.modality;
                    spans.push_back(dst);
                }
                multimodal.embedding_spans = spans.data();
                multimodal.embedding_span_count = spans.size();
                multimodal.mrope_positions = request.multimodal.mrope_positions.data();
                multimodal.mrope_position_count = request.multimodal.mrope_positions.size();
            }

            const SessionStatistics statistics_before = session->statistics();
            Generator generator = session->create_generator();
            GenerationResult generation;
            const int gen_rc = generator.run(request.prompt_tokens.data(),
                                             request.prompt_tokens.size(),
                                             request.options,
                                             &generation,
                                             &worker_stream_callback,
                                             &stream_ctx,
                                             0,
                                             0,
                                             multimodal_request ? &multimodal : 0);
            if (metrics_thread.joinable())
            {
                metrics_ctx.mutex.lock();
                metrics_ctx.stop = true;
                metrics_ctx.mutex.unlock();
                metrics_ctx.condition.broadcast();
                metrics_thread.join();
            }
            if (metrics_ctx.has_error)
                throw std::runtime_error(metrics_ctx.error_message);

            if (gen_rc != NCNN_MOE_OK)
            {
                stream_ctx.pending_utf8.clear();
                flush_pending_text(stream_ctx);
                flush_vis_batch(stream_ctx);
                worker_session.committed_tokens.clear();
                worker_session.committed_media.clear();
                std::string message = generator.last_error();
                const char* code = status_code_name(gen_rc);
                const std::string reset_error = reset_session_error(session);
                generation_running.store(0);
                if (!reset_error.empty())
                {
                    message += "; session reset failed: " + reset_error;
                    code = "worker_exception";
                }
                emit_error(request.request_id, message, code);
                return;
            }

            flush_vis_batch(stream_ctx);
            if (native_text_supported)
            {
                if (generation.stopped_by_callback || cancel_requested.load() != 0 || generation.stopped_by_stop_token)
                {
                    stream_ctx.pending_utf8.clear();
                }
                else if (!stream_ctx.pending_utf8.empty())
                {
                    if (!stream_ctx.pending_tokens.empty())
                    {
                        std::string tail_text;
                        if (model.decode_token(-1, &stream_ctx.pending_utf8, &tail_text, true) != NCNN_MOE_OK)
                            throw std::runtime_error(model.last_error());
                        stream_ctx.pending_tokens.back().text += tail_text;
                    }
                    else
                    {
                        stream_ctx.pending_utf8.clear();
                    }
                }
                flush_pending_text(stream_ctx);
            }

            const uint64_t sequence_length = session->sequence_length();
            if (request.track_prefix
                && request.prompt_count <= sequence_length
                && sequence_length - request.prompt_count <= generation.tokens.size())
            {
                for (uint64_t index = 0; index < sequence_length - request.prompt_count; ++index)
                    worker_session.committed_tokens.push_back(generation.tokens[static_cast<size_t>(index)].token_id);
                if (request.multimodal.active)
                    worker_session.committed_media = request.multimodal.media;
                else
                    worker_session.committed_media.clear();
            }
            else
            {
                worker_session.committed_tokens.clear();
                worker_session.committed_media.clear();
            }

            const char* stop_reason = (generation.stopped_by_callback && cancel_requested.load() != 0) ? "cancelled"
                                      : generation.stopped_by_stop_token                               ? "stop_token"
                                      : generation.stopped_by_callback                                 ? "callback"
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
            generation_running.store(0);
            emit(done.finish());
        }
        catch (const std::exception& exception)
        {
            if (metrics_thread.joinable())
            {
                metrics_ctx.mutex.lock();
                metrics_ctx.stop = true;
                metrics_ctx.mutex.unlock();
                metrics_ctx.condition.broadcast();
                metrics_thread.join();
            }
            stream_ctx.pending_utf8.clear();
            flush_pending_text(stream_ctx);
            flush_vis_batch(stream_ctx);
            worker_session.committed_tokens.clear();
            worker_session.committed_media.clear();
            std::string message = exception.what();
            const std::string reset_error = reset_session_error(session);
            generation_running.store(0);
            if (!reset_error.empty())
                message += "; session reset failed: " + reset_error;
            emit_error(request.request_id, message, "worker_exception");
        }
        catch (...)
        {
            if (metrics_thread.joinable())
            {
                metrics_ctx.mutex.lock();
                metrics_ctx.stop = true;
                metrics_ctx.mutex.unlock();
                metrics_ctx.condition.broadcast();
                metrics_thread.join();
            }
            stream_ctx.pending_utf8.clear();
            flush_pending_text(stream_ctx);
            flush_vis_batch(stream_ctx);
            worker_session.committed_tokens.clear();
            worker_session.committed_media.clear();
            std::string message = "unknown exception in generation";
            const std::string reset_error = reset_session_error(session);
            generation_running.store(0);
            if (!reset_error.empty())
                message += "; session reset failed: " + reset_error;
            emit_error(request.request_id, message, "worker_exception");
        }
    }

    int run()
    {
        std::string line;
        while (std::getline(std::cin, line))
        {
            if (generation_thread.joinable() && generation_running.load() == 0)
                generation_thread.join();
            if (line.empty())
                continue;
            try
            {
                std::size_t position = skip_space(line, 0);
                if (position == line.size() || line[position] != '{'
                    || !parse_json_value(line, position) || skip_space(line, position) != line.size())
                    throw std::invalid_argument("request must be a UTF-8 JSON object");
                const Optional<std::string> operation = json_string(line, "op");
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
                    cancel_requested.store(1);
                    if (generation_thread.joinable())
                        generation_thread.join();
                    emit(event_json("shutdown", StringView()).finish());
                    return 0;
                }
                else
                {
                    throw std::invalid_argument("unknown op: " + *operation);
                }
            }
            catch (const std::exception& exception)
            {
                const std::string request_id = json_string(line, "request_id").value_or("");
                const std::invalid_argument* invalid_argument = dynamic_cast<const std::invalid_argument*>(&exception);
                emit_error(request_id,
                           exception.what(),
                           invalid_argument ? "invalid_request" : "worker_exception");
            }
        }
        cancel_requested.store(1);
        if (generation_thread.joinable())
            generation_thread.join();
        return 0;
    }
};

static int worker_stream_callback(const StreamToken* token, void* userdata)
{
    WorkerStreamContext* ctx = static_cast<WorkerStreamContext*>(userdata);
    return ctx->worker->on_stream_token(*token, *ctx);
}

static void worker_metrics_thread_main(WorkerMetricsContext* ctx)
{
    try
    {
        ctx->mutex.lock();
        while (!ctx->stop)
        {
            ctx->condition.wait_for_ms(ctx->mutex, ctx->interval_ms);
            if (ctx->stop)
                break;
            ctx->mutex.unlock();
            const SessionMetrics snapshot = ctx->session->metrics();
            JsonObject event = event_json("metrics", *ctx->request_id);
            event.add_raw("timing", compact_timing_json(snapshot.timing));
            event.add_raw("cache", compact_cache_json(snapshot.generation));
            ctx->worker->emit(event.finish());
            ctx->mutex.lock();
        }
        ctx->mutex.unlock();
    }
    catch (const std::exception& error)
    {
        ctx->error_message = error.what();
        ctx->has_error = true;
    }
    catch (...)
    {
        ctx->error_message = "metrics thread failed";
        ctx->has_error = true;
    }
}

static void worker_generate_thread_main(WorkerGenerateArgs* args)
{
    args->worker->execute_generate(std::move(args->request), *args->worker_session);
}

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
              << "  --io-threads N\n"
              << "  --no-dense-decode-f16\n"
              << "  --packed-ffn\n"
              << "  --packed-submission\n";
}

static void print_json_error(StringView code, StringView message)
{
    std::cout << error_json(StringView(), code, message).finish() << '\n'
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
        ncnn::moe::Model model;
        const int load_rc = runtime.load_model(argv[1], &model, opt);
        if (load_rc != NCNN_MOE_OK)
        {
            ncnn::moe::print_json_error(ncnn::moe::status_code_name(load_rc), runtime.last_error());
            return 1;
        }
        ncnn::moe::Worker worker(runtime, model);
        return worker.run();
    }
    catch (const std::exception& exception)
    {
        ncnn::moe::print_json_error("invalid_arguments", exception.what());
        return 2;
    }
}
