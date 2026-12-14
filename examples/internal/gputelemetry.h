#ifndef NCNN_MOE_GPUTELEMETRY_H
#define NCNN_MOE_GPUTELEMETRY_H

#include "ncnn/moe/runtime.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <memory>
#include <string>

namespace ncnn {
namespace moe {

struct EffectiveOption;

struct GpuTelemetrySample
{
    bool active = false;
    Optional<uint32_t> device_index;
    uint32_t vendor_id = 0;
    std::string device_name;
    std::string provider = "none";
    std::string reason = "unavailable";
    Optional<double> utilization_percent;
    Optional<double> memory_utilization_percent;
    Optional<uint64_t> used_bytes;
    Optional<uint64_t> total_bytes;
};

// Samples vendor GPU telemetry without making NVML a build-time dependency.
// NVIDIA's NVML library is loaded from the installed driver at runtime; other
// vendors and missing providers remain observable as an explicit reason.
class GpuTelemetrySampler
{
private:
    struct Impl;
    std::unique_ptr<Impl> d;

public:
    GpuTelemetrySampler(const RuntimeInfo& info, const EffectiveOption& opt);
    ~GpuTelemetrySampler();

    GpuTelemetrySampler(const GpuTelemetrySampler&) = delete;
    GpuTelemetrySampler& operator=(const GpuTelemetrySampler&) = delete;

    NCNN_MOE_NODISCARD GpuTelemetrySample sample() const;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GPUTELEMETRY_H
