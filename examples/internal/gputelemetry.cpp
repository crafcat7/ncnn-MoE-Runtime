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

enum
{
    NVIDIA_VENDOR_ID = 0x10de,
    NVML_SUCCESS = 0
};

typedef unsigned int NvmlReturn;
typedef void* NvmlDevice;

struct NvmlUtilization
{
    unsigned int gpu;
    unsigned int memory;
};

struct NvmlMemory
{
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

typedef NvmlReturn (*NvmlInitFn)();
typedef NvmlReturn (*NvmlShutdownFn)();
typedef NvmlReturn (*NvmlGetCountFn)(unsigned int*);
typedef NvmlReturn (*NvmlGetHandleByIndexFn)(unsigned int, NvmlDevice*);
typedef NvmlReturn (*NvmlGetUtilizationFn)(NvmlDevice, NvmlUtilization*);
typedef NvmlReturn (*NvmlGetMemoryInfoFn)(NvmlDevice, NvmlMemory*);
typedef NvmlReturn (*NvmlGetNameFn)(NvmlDevice, char*, unsigned int);
typedef const char* (*NvmlErrorStringFn)(NvmlReturn);

#if defined(_WIN32)
typedef HMODULE LibraryHandle;
#else
typedef void* LibraryHandle;
#endif

struct GpuTelemetrySampler::Impl
{
    GpuTelemetrySample base;
    LibraryHandle library;
    NvmlInitFn init;
    NvmlShutdownFn shutdown;
    NvmlGetCountFn get_count;
    NvmlGetHandleByIndexFn get_handle_by_index;
    NvmlGetUtilizationFn get_utilization;
    NvmlGetMemoryInfoFn get_memory_info;
    NvmlGetNameFn get_name;
    NvmlErrorStringFn error_string;
    NvmlDevice device;
    unsigned int device_count;
    bool initialized;

    Impl(const RuntimeInfo& info, const EffectiveOption& opt);
    ~Impl();

    NCNN_MOE_NODISCARD bool load_symbols();
    NCNN_MOE_NODISCARD bool initialize();
    NCNN_MOE_NODISCARD bool select_device(uint32_t device_index);
    NCNN_MOE_NODISCARD std::string error_reason(const char* operation, NvmlReturn result) const;
    NCNN_MOE_NODISCARD GpuTelemetrySample sample() const;
};

static void* load_symbol(LibraryHandle library, const char* name)
{
#if defined(_WIN32)
    return library == 0 ? 0 : reinterpret_cast<void*>(GetProcAddress(library, name));
#elif defined(__linux__) || defined(__APPLE__)
    return library == 0 ? 0 : dlsym(library, name);
#else
    (void)library;
    (void)name;
    return 0;
#endif
}

static LibraryHandle load_library()
{
#if defined(_WIN32)
    return LoadLibraryA("nvml.dll");
#elif defined(__linux__)
    static const char* const candidates[] = {"libnvidia-ml.so.1", "libnvidia-ml.so"};
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i)
    {
        if (LibraryHandle library = dlopen(candidates[i], RTLD_LOCAL | RTLD_NOW))
            return library;
    }
    return 0;
#else
    return 0;
#endif
}

static void unload_library(LibraryHandle library)
{
    if (library == 0)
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
    for (size_t i = 0; i < value.size(); ++i)
        value[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(value[i])));
    return value;
}

GpuTelemetrySampler::Impl::Impl(const RuntimeInfo& info, const EffectiveOption& opt)
    : library(0),
      init(0),
      shutdown(0),
      get_count(0),
      get_handle_by_index(0),
      get_utilization(0),
      get_memory_info(0),
      get_name(0),
      error_string(0),
      device(0),
      device_count(0),
      initialized(false)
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
    if (base.vendor_id != NVIDIA_VENDOR_ID)
    {
        base.reason = "selected_device_not_nvidia";
        return;
    }

    library = load_library();
    if (library == 0)
    {
        base.reason = "nvml_library_not_found";
        return;
    }
    if (load_symbols() && initialize() && select_device(*device_index))
        base.reason.clear();
}

GpuTelemetrySampler::Impl::~Impl()
{
    if (initialized && shutdown != 0)
        (void)shutdown();
    unload_library(library);
}

bool GpuTelemetrySampler::Impl::load_symbols()
{
    base.provider = "nvml";
    init = reinterpret_cast<NvmlInitFn>(load_symbol(library, "nvmlInit_v2"));
    if (init == 0)
        init = reinterpret_cast<NvmlInitFn>(load_symbol(library, "nvmlInit"));
    shutdown = reinterpret_cast<NvmlShutdownFn>(load_symbol(library, "nvmlShutdown"));
    get_count = reinterpret_cast<NvmlGetCountFn>(load_symbol(library, "nvmlDeviceGetCount_v2"));
    if (get_count == 0)
        get_count = reinterpret_cast<NvmlGetCountFn>(load_symbol(library, "nvmlDeviceGetCount"));
    get_handle_by_index = reinterpret_cast<NvmlGetHandleByIndexFn>(load_symbol(library, "nvmlDeviceGetHandleByIndex_v2"));
    if (get_handle_by_index == 0)
        get_handle_by_index = reinterpret_cast<NvmlGetHandleByIndexFn>(load_symbol(library, "nvmlDeviceGetHandleByIndex"));
    get_utilization = reinterpret_cast<NvmlGetUtilizationFn>(load_symbol(library, "nvmlDeviceGetUtilizationRates"));
    get_memory_info = reinterpret_cast<NvmlGetMemoryInfoFn>(load_symbol(library, "nvmlDeviceGetMemoryInfo"));
    get_name = reinterpret_cast<NvmlGetNameFn>(load_symbol(library, "nvmlDeviceGetName"));
    error_string = reinterpret_cast<NvmlErrorStringFn>(load_symbol(library, "nvmlErrorString"));

    if (init == 0 || shutdown == 0 || get_count == 0 || get_handle_by_index == 0
        || get_utilization == 0 || get_memory_info == 0 || get_name == 0)
    {
        base.reason = "nvml_symbol_missing";
        return false;
    }
    return true;
}

bool GpuTelemetrySampler::Impl::initialize()
{
    const NvmlReturn init_result = init();
    if (init_result != NVML_SUCCESS)
    {
        base.reason = error_reason("nvml_init", init_result);
        return false;
    }
    initialized = true;

    const NvmlReturn count_result = get_count(&device_count);
    if (count_result != NVML_SUCCESS)
    {
        base.reason = error_reason("nvml_device_count", count_result);
        return false;
    }
    return true;
}

bool GpuTelemetrySampler::Impl::select_device(uint32_t device_index)
{
    const std::string target_name = lower_copy(base.device_name);
    for (unsigned int index = 0; index < device_count; ++index)
    {
        NvmlDevice candidate = 0;
        if (get_handle_by_index(index, &candidate) != NVML_SUCCESS || candidate == 0)
            continue;

        char name[256] = {};
        if (get_name(candidate, name, sizeof(name)) != NVML_SUCCESS)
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

    // Fallback to device index when NVML device name format differs from Vulkan.
    if (device == 0 && device_index < device_count)
    {
        NvmlDevice candidate = 0;
        if (get_handle_by_index(device_index, &candidate) == NVML_SUCCESS)
            device = candidate;
    }

    if (device == 0)
    {
        base.reason = "nvml_device_not_found";
        return false;
    }
    return true;
}

std::string GpuTelemetrySampler::Impl::error_reason(const char* operation, NvmlReturn result) const
{
    std::string reason = operation;
    reason += "_failed";
    reason += "_";
    if (error_string != 0)
    {
        const char* description = error_string(result);
        if (description != 0 && *description != '\0')
        {
            reason += lower_copy(description);
            return reason;
        }
    }
    reason += std::to_string(result);
    return reason;
}

GpuTelemetrySample GpuTelemetrySampler::Impl::sample() const
{
    GpuTelemetrySample result = base;
    if (!initialized || device == 0)
        return result;

    NvmlUtilization utilization = {0, 0};
    const NvmlReturn utilization_result = get_utilization(device, &utilization);
    if (utilization_result == NVML_SUCCESS)
    {
        result.utilization_percent = static_cast<double>(utilization.gpu);
        result.memory_utilization_percent = static_cast<double>(utilization.memory);
    }
    else
    {
        result.reason = error_reason("nvml_utilization", utilization_result);
    }

    NvmlMemory memory = {0, 0, 0};
    const NvmlReturn memory_result = get_memory_info(device, &memory);
    if (memory_result == NVML_SUCCESS)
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

GpuTelemetrySampler::GpuTelemetrySampler(const RuntimeInfo& info, const EffectiveOption& opt)
    : d(new Impl(info, opt))
{
}

GpuTelemetrySampler::~GpuTelemetrySampler()
{
    delete d;
}

GpuTelemetrySample GpuTelemetrySampler::sample() const
{
    return d->sample();
}

} // namespace moe
} // namespace ncnn
