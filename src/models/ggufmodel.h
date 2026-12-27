#ifndef NCNN_MOE_GGUFMODEL_H
#define NCNN_MOE_GGUFMODEL_H

#include "gguf.h"
#include "mmconfig.h"
#include "safetensors.h"
#include "ncnn/moe/compat.h"

namespace ncnn {
namespace moe {

NCNN_MOE_NODISCARD bool has_gguf_source(const FilePath& path);
NCNN_MOE_NODISCARD Result<std::string> gguf_model_manifest(const GgufArchive& archive);
NCNN_MOE_NODISCARD Result<std::unordered_map<std::string, SafetensorInfo>> gguf_model_tensors(const GgufArchive& archive);
NCNN_MOE_NODISCARD Result<MmCfg> gguf_mmproj_config(const GgufArchive& archive,
                                                    VisArch expected_arch,
                                                    uint32_t text_hidden,
                                                    StringView manifest_json);
NCNN_MOE_NODISCARD bool gguf_unit_scale(const GgufArchive& archive, const std::string& name, const GgufTensorInfo& info);
NCNN_MOE_NODISCARD bool gguf_layer_name(StringView name, StringView& number, StringView& suffix) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GGUFMODEL_H
