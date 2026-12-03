#ifndef NCNN_MOE_GRAPH_EXECUTIONBACKEND_H
#define NCNN_MOE_GRAPH_EXECUTIONBACKEND_H

namespace ncnn {
namespace moe {

// Internal execution target chosen by the ncnn-backed planner.  Public headers
// and the CLI do not expose this choice; ncnn owns CPU/Vulkan dispatch.
enum class ExecutionBackend
{
    Cpu,
    Vulkan
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GRAPH_EXECUTIONBACKEND_H
