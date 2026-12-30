#ifndef NCNN_MOE_VULKAN_WORKSPACEPLAN_H
#define NCNN_MOE_VULKAN_WORKSPACEPLAN_H

#include "backends/vulkan/core/tensor.h"

namespace ncnn {
namespace moe {

class VkGraphAllocator;
struct CompiledModel;
struct CompiledLayerPlan;
struct GraphMemoryBuffer;

struct VkWorkspacePlan
{
    uint32_t rows = 0;
    uint32_t logits_rows = 0;
    uint64_t bytes = 0;
    size_t alignment = 0;
    std::vector<VkWorkspace::Slice> slices;

    void create(const CompiledModel& model, uint32_t input_rows, uint32_t output_rows,
                std::vector<GraphMemoryBuffer>* scratch = nullptr);
    static uint64_t create_moe(const CompiledModel& model, uint32_t rows, std::vector<VkWorkspacePlan>& plans);
    NCNN_MOE_NODISCARD bool bind(VkWorkspace& workspace, VkGraphAllocator* allocator, size_t upload_bytes = 0);

private:
    void create_moe_layer(const CompiledModel& model, const CompiledLayerPlan& layer,
                          uint32_t input_rows, std::vector<GraphMemoryBuffer>& buffers);
    void set_offsets(const std::vector<GraphMemoryBuffer>& buffers);
    void split();
    bool split_checked = false;
    std::vector<size_t> segment_sizes;
};

struct VkWorkspacePlans
{
    VkWorkspacePlan prefill;
    VkWorkspacePlan decode;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_VULKAN_WORKSPACEPLAN_H
