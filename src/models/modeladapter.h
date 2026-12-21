#ifndef NCNN_MOE_MODELS_MODELADAPTER_H
#define NCNN_MOE_MODELS_MODELADAPTER_H

#include "ncnn/moe/modeladapter.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class SafetensorsArchive;
class GgufArchive;
class Tokenizer;
struct MappedExpert;

// One input per load. The tensor index is shared only until mapping finishes.
struct ModelInput
{
    ModelInput() = default;
    ModelInput(const ModelInput&) = delete;
    ModelInput& operator=(const ModelInput&) = delete;

    ModelPackage package;
    std::unique_ptr<ModelAdapter> builtin;
    const ModelAdapter* adapter = nullptr;
    FilePath mmproj_path;
    std::shared_ptr<GgufArchive> gguf;
    std::shared_ptr<const SafetensorsArchive> index;

    NCNN_MOE_NODISCARD Result<MoeModelDescriptor> open(const FilePath& path,
                                                       const std::vector<ModelAdapter*>& adapters,
                                                       bool use_builtin,
                                                       const FilePath& mmproj = {});
    NCNN_MOE_NODISCARD Result<bool> native_weights(const MoeModelDescriptor& descriptor, bool packed, bool check_experts);
    NCNN_MOE_NODISCARD Result<WeightMapping> map(MoeModelDescriptor& descriptor, std::vector<MappedExpert>* experts = nullptr);
    NCNN_MOE_NODISCARD Result<void> materialize(WeightMapping& weights, const MoeModelDescriptor& descriptor);
    NCNN_MOE_NODISCARD std::shared_ptr<Tokenizer> tokenizer(uint32_t vocabulary_size);
};

// Standalone adapters open their own archive. Runtime adapters borrow one load's index.
class BuiltinAdapter : public ModelAdapter
{
    friend struct ModelInput;
    ModelInput* input = nullptr;

protected:
    bool has_index() const noexcept
    {
        return input && input->index;
    }

    NCNN_MOE_NODISCARD Result<std::shared_ptr<const SafetensorsArchive>> open_weights(const ModelPackage& package) const;
};

NCNN_MOE_NODISCARD bool has_int4_or_qnk_experts(const WeightMapping& weights) noexcept;

// Manifest readers inspect only direct members of the supplied JSON object.
NCNN_MOE_NODISCARD Result<std::string> read_manifest_object(const std::string& json, const std::string& key, const char* prefix = "");
NCNN_MOE_NODISCARD Result<uint32_t> read_manifest_uint32(const std::string& json, const std::string& key, const char* prefix = "");
NCNN_MOE_NODISCARD Result<std::string> read_manifest_string(const std::string& json, const std::string& key, const char* prefix = "");
NCNN_MOE_NODISCARD Result<float> read_manifest_float(const std::string& json, const std::string& key, const char* prefix = "");
NCNN_MOE_NODISCARD Result<bool> read_manifest_bool(const std::string& json, const std::string& key, const char* prefix = "");
NCNN_MOE_NODISCARD Result<std::vector<uint32_t>> read_manifest_uint32_array(const std::string& json, const std::string& key, const char* prefix = "");
NCNN_MOE_NODISCARD Result<std::vector<std::string>> read_manifest_string_array(const std::string& json, const std::string& key, const char* prefix = "");
float optional_manifest_float(const std::string& json, const std::string& key, float fallback);
// Read common dimensions and return the layer count before allocating layers.
NCNN_MOE_NODISCARD Result<uint32_t> read_dimensions(const std::string& json, MoeModelDescriptor& model,
                                                    const char* prefix, const char* width,
                                                    const char* experts, const char* top_k = "num_experts_per_tok");
NCNN_MOE_NODISCARD Result<uint32_t> get_rotary_dimension(uint32_t head_dimension,
                                                         float partial_rotary_factor,
                                                         const char* description);

NCNN_MOE_NODISCARD Result<bool> optional_artifact_exists(const FilePath& path,
                                                         const char* description);

NCNN_MOE_NODISCARD Result<void> validate_artifact_id(const SafetensorsArchive& archive,
                                                     const ModelPackage& package,
                                                     const char* identity_prefix,
                                                     uint32_t layer_count,
                                                     uint32_t mtp_layer_count,
                                                     uint32_t expert_count,
                                                     uint32_t hidden_size,
                                                     uint32_t intermediate_size,
                                                     const char* identity_description,
                                                     const char* artifact_description);

NCNN_MOE_NODISCARD Result<void> validate_artifact_bank(const SafetensorsArchive& archive,
                                                       const std::string& prefix,
                                                       uint32_t expert_count,
                                                       uint32_t hidden_size,
                                                       uint32_t intermediate_size,
                                                       const char* description);

NCNN_MOE_NODISCARD Result<void> add_tensor(WeightMapping& mapping,
                                           const SafetensorsArchive& archive,
                                           std::string target,
                                           const std::string& source,
                                           uint32_t flags = 0);

// Select logical matrix rows without expanding native quantized weights.
NCNN_MOE_NODISCARD Result<TensorData> select_tensor_rows(const TensorData& source,
                                                         const std::vector<uint32_t>& rows);

// Projection order is gate, up, down. Each pair holds the runtime and checkpoint names.
extern const std::pair<const char*, const char*> mlp_projections[3];
extern const std::pair<const char*, const char*> w_projections[3];

NCNN_MOE_NODISCARD Result<void> read_experts(const SafetensorsArchive& archive, const std::string& source,
                                             MoeDescriptor& moe, const std::pair<const char*, const char*>* projections, bool mixed = false);
NCNN_MOE_NODISCARD Result<void> add_experts(WeightMapping& mapping, const SafetensorsArchive& archive,
                                            const std::string& source, const std::string& target,
                                            const MoeDescriptor& moe, uint32_t hidden, uint32_t flags,
                                            const std::pair<const char*, const char*>* projections = mlp_projections);
NCNN_MOE_NODISCARD Result<void> add_bfloat16_experts(WeightMapping& mapping, const SafetensorsArchive& archive,
                                                     const std::string& source, const std::string& target,
                                                     const MoeDescriptor& moe, uint32_t hidden);
NCNN_MOE_NODISCARD Result<void> add_mxfp4_experts(WeightMapping& mapping, const SafetensorsArchive& archive,
                                                  const std::string& source, const std::string& target,
                                                  const MoeDescriptor& moe, uint32_t hidden, uint32_t flags);

NCNN_MOE_NODISCARD Result<void> add_qwen_attention(WeightMapping& mapping, const SafetensorsArchive& archive,
                                                   const std::string& source_prefix, const std::string& target_prefix,
                                                   uint32_t head_count, uint32_t head_dimension, uint32_t hidden_size, const char* description);

NCNN_MOE_NODISCARD Result<void> add_qwen_gated_delta_net(WeightMapping& mapping, const SafetensorsArchive& archive,
                                                         const std::string& source_prefix, const std::string& target_prefix);

NCNN_MOE_NODISCARD Result<void> read_qwen_moe(const SafetensorsArchive& archive, uint32_t layer_id,
                                              uint32_t hidden, MoeDescriptor& moe);

NCNN_MOE_NODISCARD Result<void> add_qwen_moe(WeightMapping& mapping, const SafetensorsArchive& archive,
                                             const std::string& source, const std::string& target,
                                             const MoeDescriptor& moe, uint32_t hidden,
                                             const std::string& bank, uint32_t flags, bool mtp = false);

NCNN_MOE_NODISCARD Result<void> parse_mrope_config(const std::string& rope_json,
                                                   uint32_t rotary_dimension,
                                                   AttentionDescriptor& attention,
                                                   const char* prefix);

NCNN_MOE_NODISCARD Result<void> parse_qwen_vision_config(const std::string& root_json,
                                                         MoeModelDescriptor& descriptor,
                                                         const char* prefix);

NCNN_MOE_NODISCARD Result<void> parse_deepseek_vision_config(const std::string& root_json,
                                                             MoeModelDescriptor& descriptor);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELS_MODELADAPTER_H
