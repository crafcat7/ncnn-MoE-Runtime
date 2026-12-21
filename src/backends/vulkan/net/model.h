#ifndef NCNN_MOE_NET_MODEL_H
#define NCNN_MOE_NET_MODEL_H

#include "backends/vulkan/expert/shared_ffn.h"
#include "backends/vulkan/net/memory.h"
#include "backends/vulkan/net/segment.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstdint>

namespace ncnn {
namespace moe {

class CompiledOperatorTable;
struct AttentionBlockPlan;
struct CompiledModel;
struct CompilerOption;

Result<void> prepare_model_pipeline(CompiledModel& compiled,
                                    const CompilerOption& opt);

void release_host_copies(CompiledModel& compiled);

NCNN_MOE_NODISCARD bool support_vulkan_attention(const CompiledOperatorTable& operators,
                                                 const AttentionBlockPlan& attention) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_NET_MODEL_H
