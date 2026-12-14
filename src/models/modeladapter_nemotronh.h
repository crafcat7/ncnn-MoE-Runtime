#ifndef NCNN_MOE_MODELS_MODELADAPTER_NEMOTRONH_H
#define NCNN_MOE_MODELS_MODELADAPTER_NEMOTRONH_H

#include "ncnn/moe/modeladapter.h"

namespace ncnn {
namespace moe {

class NemotronHModelAdapter final : public ModelAdapter
{
public:
    NCNN_MOE_NODISCARD bool can_load(const ModelManifest& manifest) const override;
    NCNN_MOE_NODISCARD Result<MoeModelDescriptor> parse_model(const ModelPackage& package) const override;
    NCNN_MOE_NODISCARD Result<WeightMapping> map_weights(const ModelPackage& package,
                                                         const MoeModelDescriptor& descriptor) const override;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELS_MODELADAPTER_NEMOTRONH_H
