#ifndef NCNN_MOE_GGUFMODEL_GPTOSS_H
#define NCNN_MOE_GGUFMODEL_GPTOSS_H

#include "ggufmodel.h"
#include "ncnn/moe/platform.h"

namespace ncnn {
namespace moe {

NCNN_MOE_NODISCARD Result<std::string> gguf_gpt_oss_manifest(const GgufArchive& archive);
NCNN_MOE_NODISCARD Result<std::unordered_map<std::string, SafetensorInfo>> gguf_gpt_oss_tensors(const GgufArchive& archive);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GGUFMODEL_GPTOSS_H
