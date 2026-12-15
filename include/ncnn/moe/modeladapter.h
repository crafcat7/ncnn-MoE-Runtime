#ifndef NCNN_MOE_MODELADAPTER_H
#define NCNN_MOE_MODELADAPTER_H

#include "ncnn/moe/compat.h"
#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/result.h"

#include <string>

#define NCNN_MOE_MODEL_DEFER_MXFP4_BIT 0

namespace ncnn {
namespace moe {

struct ModelManifest
{
    std::string model_type;
    std::string raw_json;
};

enum ModelPackageFlag : uint32_t
{
    ModelPackageDeferMxfp4Experts = UINT32_C(1) << NCNN_MOE_MODEL_DEFER_MXFP4_BIT
};

struct ModelPackage
{
    ModelPackage()
        : flags(0)
    {
    }

    FilePath root;
    ModelManifest manifest;
    uint32_t flags;
    // Optional explicit weight source, including a selected GGUF split shard.
    FilePath weights_path;
};

class ModelAdapter
{
public:
    virtual ~ModelAdapter()
    {
    }

    NCNN_MOE_NODISCARD virtual bool can_load(const ModelManifest& manifest) const = 0;

    NCNN_MOE_NODISCARD virtual Result<MoeModelDescriptor> parse_model(const ModelPackage& package) const = 0;

    NCNN_MOE_NODISCARD virtual Result<WeightMapping> map_weights(const ModelPackage& package, const MoeModelDescriptor& descriptor) const = 0;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELADAPTER_H
