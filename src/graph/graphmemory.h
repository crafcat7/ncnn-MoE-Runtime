#ifndef NCNN_MOE_GRAPHMEMORY_H
#define NCNN_MOE_GRAPHMEMORY_H

#include "ncnn/moe/result.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <vector>

namespace ncnn {
namespace moe {

struct GraphMemoryBuffer
{
    uint32_t id;
    uint32_t device_index;
    uint64_t size;
    uint64_t alignment;
    uint32_t first_node;
    uint32_t last_node;
};

struct GraphMemoryAllocation
{
    uint32_t id;
    uint32_t device_index;
    uint64_t offset;
    uint64_t size;
    uint32_t first_node;
    uint32_t last_node;
};

struct GraphMemoryDevice
{
    uint32_t device_index;
    uint64_t peak_size;
};

// Operations recorded into one device submission retain their operands until
// the common completion fence. Ranges on one device must be disjoint.
struct GraphMemorySubmission
{
    uint32_t device_index;
    uint32_t first_node;
    uint32_t last_node;
};

struct GraphMemoryPlan
{
    // Allocations retain input order; identity is (device_index, id).
    std::vector<GraphMemoryAllocation> allocations;
    // Devices are sorted by index, including zero-sized device arenas.
    std::vector<GraphMemoryDevice> devices;

    // Lifetimes include the last use and its submission fence. Zero-sized
    // buffers stay at offset zero. Reuse storage across candidate shapes.
    NCNN_MOE_NODISCARD Result<void> create(Span<const GraphMemoryBuffer> buffers,
                                           Span<const GraphMemorySubmission> submissions = {});
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GRAPHMEMORY_H
