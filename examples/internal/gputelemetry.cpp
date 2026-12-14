#include "gputelemetry.h"

#include "graph/compiledmodel.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace ncnn {
namespace moe {

constexpr uint32_t nvidia_vendor_id = 0x10de;
constexpr uint32_t nvml_success = 0;

using NvmlReturn = unsigned int;
using NvmlDevice = void*;

struct NvmlUtilization
{
    unsigned int gpu = 0;
    unsigned int memory = 0;
};

struct NvmlMemory
{
    unsigned long long total = 0;
    unsigned long long free = 0;
    unsigned long long used = 0;
};

using NvmlInitFn = NvmlReturn (*)();
using NvmlShutdownFn = NvmlReturn (*)();
using NvmlGetCountFn = NvmlReturn (*)(unsigned int*);
using NvmlGetHandleByIndexFn = NvmlReturn (*)(unsigned int, NvmlDevice*);
using NvmlGetUtilizationFn = NvmlReturn (*)(NvmlDevice, NvmlUtilization*);
using NvmlGetMemoryInfoFn = NvmlReturn (*)(NvmlDevice, NvmlMemory*);
using NvmlGetNameFn = NvmlReturn (*)(NvmlDevice, char*, unsigned int);
using NvmlErrorStringFn = const char* (*)(NvmlReturn);

#if defined(_WIN32)
using LibraryHandle = HMODULE;
#else
using LibraryHandle = void*;
#endif

static void* load_symbol(LibraryHandle library, const char* name)
{
#if defined(_WIN32)
    return library == nullptr ? nullptr : reinterpret_cast<void*>(GetProcAddress(library, name));
#elif defined(__linux__) || defined(__APPLE__)
    return library == nullptr ? nullptr : dlsym(library, name);
#else
    (void)library;
    (void)name;
    return nullptr;
#endif
}

static LibraryHandle load_library()
{
#if defined(_WIN32)
    return LoadLibraryA("nvml.dll");
#elif defined(__linux__)
    for (const char* name : {"libnvidia-ml.so.1", "libnvidia-ml.so"})
    {
        if (LibraryHandle library = dlopen(name, RTLD_LOCAL | RTLD_NOW))
            return library;
    }
    return nullptr;
#else
    return nullptr;
#endif
}

static void unload_library(LibraryHandle library)
{
    if (library == nullptr)
        return;
#if defined(_WIN32)
    FreeLibrary(library);
#elif defined(__linux__) || defined(__APPLE__)
    dlclose(library);
#else
    (void)library;
#endif
}

static std::string lower_copy(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

struct GpuTelemetrySampler::Impl
{
    GpuTelemetrySample base;
    LibraryHandle library = nullptr;
    NvmlInitFn init = nullptr;
    NvmlShutdownFn shutdown = nullptr;
    NvmlGetCountFn get_count = nullptr;
    NvmlGetHandleByIndexFn get_handle_by_index = nullptr;
    NvmlGetUtilizationFn get_utilization = nullptr;
    NvmlGetMemoryInfoFn get_memory_info = nullptr;
    NvmlGetNameFn get_name = nullptr;
    NvmlErrorStringFn error_string = nullptr;
    NvmlDevice device = nullptr;
    unsigned int device_count = 0;
    bool initialized = false;

    Impl(const RuntimeInfo& info, const EffectiveOption& opt)
    {
        base.active = opt.hybrid_mode != HybridMode::CpuOnly;
        if (!base.active)
        {
            base.reason = "backend_cpu";
            return;
        }

        Optional<uint32_t> device_index;
        if (!opt.vulkan_device_indices.empty())
            device_index = opt.vulkan_device_indices.front();
        else if (opt.vulkan_device_index != automatic_vulkan_device_index)
            device_index = opt.vulkan_device_index;
        else if (!info.gpu_infos.empty())
            device_index = info.default_gpu_index;

        if (!device_index || *device_index >= info.gpu_infos.size())
        {
            base.reason = "no_vulkan_device";
            return;
        }

        const GpuInfo& gpu_info = info.gpu_infos[*device_index];
        base.device_index = gpu_info.device_index;
        base.vendor_id = gpu_info.vendor_id;
        base.device_name = gpu_info.device_name;
        if (base.vendor_id != nvidia_vendor_id)
        {
            base.reason = "selected_device_not_nvidia";
            return;
        }

        library = load_library();
        if (library == nullptr)
        {
            base.reason = "nvml_library_not_found";
            return;
        }
        if (load_symbols() && initialize() && select_device(*device_index))
            base.reason.clear();
    }

    NCNN_MOE_NODISCARD bool load_symbols()
    {
        base.provider = "nvml";
        init = reinterpret_cast<NvmlInitFn>(load_symbol(library, "nvmlInit_v2"));
        if (init == nullptr)
            init = reinterpret_cast<NvmlInitFn>(load_symbol(library, "nvmlInit"));
        shutdown = reinterpret_cast<NvmlShutdownFn>(load_symbol(library, "nvmlShutdown"));
        get_count = reinterpret_cast<NvmlGetCountFn>(load_symbol(library, "nvmlDeviceGetCount_v2"));
        if (get_count == nullptr)
            get_count = reinterpret_cast<NvmlGetCountFn>(load_symbol(library, "nvmlDeviceGetCount"));
        get_handle_by_index = reinterpret_cast<NvmlGetHandleByIndexFn>(load_symbol(library, "nvmlDeviceGetHandleByIndex_v2"));
        if (get_handle_by_index == nullptr)
            get_handle_by_index = reinterpret_cast<NvmlGetHandleByIndexFn>(load_symbol(library, "nvmlDeviceGetHandleByIndex"));
        get_utilization = reinterpret_cast<NvmlGetUtilizationFn>(load_symbol(library, "nvmlDeviceGetUtilizationRates"));
        get_memory_info = reinterpret_cast<NvmlGetMemoryInfoFn>(load_symbol(library, "nvmlDeviceGetMemoryInfo"));
        get_name = reinterpret_cast<NvmlGetNameFn>(load_symbol(library, "nvmlDeviceGetName"));
        error_string = reinterpret_cast<NvmlErrorStringFn>(load_symbol(library, "nvmlErrorString"));

        if (init == nullptr || shutdown == nullptr || get_count == nullptr || get_handle_by_index == nullptr
            || get_utilization == nullptr || get_memory_info == nullptr || get_name == nullptr)
        {
            base.reason = "nvml_symbol_missing";
            return false;
        }
        return true;
    }

    NCNN_MOE_NODISCARD bool initialize()
    {
        const NvmlReturn init_result = init();
        if (init_result != nvml_success)
        {
            base.reason = error_reason("nvml_init", init_result);
            return false;
        }
        initialized = true;

        const NvmlReturn count_result = get_count(&device_count);
        if (count_result != nvml_success)
        {
            base.reason = error_reason("nvml_device_count", count_result);
            return false;
        }
        return true;
    }

    NCNN_MOE_NODISCARD bool select_device(uint32_t device_index)
    {
        const std::string target_name = lower_copy(base.device_name);
        for (unsigned int index = 0; index < device_count; ++index)
        {
            NvmlDevice candidate = nullptr;
            if (get_handle_by_index(index, &candidate) != nvml_success || candidate == nullptr)
                continue;

            char name[256] = {};
            if (get_name(candidate, name, sizeof(name)) != nvml_success)
                continue;
            const std::string candidate_name = lower_copy(name);
            const bool name_match = candidate_name == target_name
                                    || candidate_name.find(target_name) != std::string::npos
                                    || target_name.find(candidate_name) != std::string::npos;
            if (!target_name.empty() && name_match)
            {
                device = candidate;
                break;
            }
        }

        // Vulkan and NVML usually enumerate NVIDIA devices in the same order.
        // Use the index as a conservative fallback when the driver changes the
        // reported device name format.
        if (device == nullptr && device_index < device_count)
        {
            NvmlDevice candidate = nullptr;
            if (get_handle_by_index(device_index, &candidate) == nvml_success)
                device = candidate;
        }

        if (device == nullptr)
        {
            base.reason = "nvml_device_not_found";
            return false;
        }
        return true;
    }

    ~Impl()
    {
        if (initialized && shutdown != nullptr)
            (void)shutdown();
        unload_library(library);
    }

    NCNN_MOE_NODISCARD std::string error_reason(const char* operation, NvmlReturn result) const
    {
        std::string reason = operation;
        reason += "_failed";
        reason += "_";
        if (error_string != nullptr)
        {
            const char* description = error_string(result);
            if (description != nullptr && *description != '\0')
            {
                reason += lower_copy(description);
                return reason;
            }
        }
        reason += std::to_string(result);
        return reason;
    }

    NCNN_MOE_NODISCARD GpuTelemetrySample sample() const
    {
        GpuTelemetrySample result = base;
        if (!initialized || device == nullptr)
            return result;

        NvmlUtilization utilization{};
        const NvmlReturn utilization_result = get_utilization(device, &utilization);
        if (utilization_result == nvml_success)
        {
            result.utilization_percent = static_cast<double>(utilization.gpu);
            result.memory_utilization_percent = static_cast<double>(utilization.memory);
        }
        else
        {
            result.reason = error_reason("nvml_utilization", utilization_result);
        }

        NvmlMemory memory{};
        const NvmlReturn memory_result = get_memory_info(device, &memory);
        if (memory_result == nvml_success)
        {
            result.used_bytes = static_cast<uint64_t>(memory.used);
            result.total_bytes = static_cast<uint64_t>(memory.total);
        }
        else if (result.reason.empty())
        {
            result.reason = error_reason("nvml_memory", memory_result);
        }
        return result;
    }
};

GpuTelemetrySampler::GpuTelemetrySampler(const RuntimeInfo& info, const EffectiveOption& opt)
    : d(std::unique_ptr<Impl>(new Impl(info, opt)))
{
}

GpuTelemetrySampler::~GpuTelemetrySampler() = default;

GpuTelemetrySample GpuTelemetrySampler::sample() const
{
    return d->sample();
}

} // namespace moe
} // namespace ncnn
