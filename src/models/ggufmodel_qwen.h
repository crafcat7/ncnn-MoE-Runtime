#ifndef NCNN_MOE_GGUFMODEL_QWEN_H
#define NCNN_MOE_GGUFMODEL_QWEN_H

#include "gguf.h"
#include "safetensors.h"
#include "ncnn/moe/platform.h"

namespace ncnn {
namespace moe {

NCNN_MOE_NODISCARD Result<std::string> gguf_qwen_manifest(const GgufArchive& archive);
NCNN_MOE_NODISCARD Result<std::unordered_map<std::string, SafetensorInfo>> gguf_qwen_tensors(const GgufArchive& archive);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GGUFMODEL_QWEN_H
