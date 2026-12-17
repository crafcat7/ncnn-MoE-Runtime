#ifndef NCNN_MOE_GPUTELEMETRY_H
#define NCNN_MOE_GPUTELEMETRY_H

#include "ncnn/moe/runtime.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <string>

namespace ncnn {
namespace moe {

struct EffectiveOption;

struct GpuTelemetrySample
{
    GpuTelemetrySample() : active(false), vendor_id(0), provider("none"), reason("unavailable")
    {
    }

    bool active;
    Optional<uint32_t> device_index;
    uint32_t vendor_id;
    std::string device_name;
    std::string provider;
    std::string reason;
    Optional<double> utilization_percent;
    Optional<double> memory_utilization_percent;
    Optional<uint64_t> used_bytes;
    Optional<uint64_t> total_bytes;
};

// Runtime NVML GPU telemetry sampler.
class GpuTelemetrySampler
{
private:
    struct Impl;
    Impl* const d;

    GpuTelemetrySampler(const GpuTelemetrySampler&);
    GpuTelemetrySampler& operator=(const GpuTelemetrySampler&);

public:
    GpuTelemetrySampler(const RuntimeInfo& info, const EffectiveOption& opt);
    ~GpuTelemetrySampler();

    NCNN_MOE_NODISCARD GpuTelemetrySample sample() const;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GPUTELEMETRY_H
