#ifndef NCNN_MOE_GGUFMODEL_H
#define NCNN_MOE_GGUFMODEL_H

#include "gguf.h"
#include "safetensors.h"
#include "ncnn/moe/compat.h"

namespace ncnn {
namespace moe {

NCNN_MOE_NODISCARD bool has_gguf_source(const FilePath& path);
NCNN_MOE_NODISCARD Result<std::string> gguf_model_manifest(const GgufArchive& archive);
NCNN_MOE_NODISCARD Result<std::unordered_map<std::string, SafetensorInfo>> gguf_model_tensors(const GgufArchive& archive);
NCNN_MOE_NODISCARD bool gguf_layer_name(StringView name, StringView& number, StringView& suffix) noexcept;
NCNN_MOE_NODISCARD std::string gguf_storage_dtype(uint32_t type);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GGUFMODEL_H
