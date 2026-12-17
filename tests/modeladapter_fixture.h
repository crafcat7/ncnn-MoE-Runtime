#ifndef NCNN_MOE_MODELADAPTER_FIXTURE_H
#define NCNN_MOE_MODELADAPTER_FIXTURE_H

#include "ncnn/moe/modeladapter.h"

#include <string>
#include <vector>

namespace ncnn {
namespace moe {

class ActivationBuffer;

NCNN_MOE_NODISCARD std::vector<std::vector<float>> batch_to_vectors(const ActivationBuffer& batch);

struct SessionTestPackage
{
    std::string dir;

    bool init(const char* prefix, bool truncated_weights = false);
    void cleanup();
};

class FixtureModelAdapter final : public ModelAdapter
{
public:
    NCNN_MOE_NODISCARD bool can_load(const ModelManifest& manifest) const override;
    NCNN_MOE_NODISCARD Result<MoeModelDescriptor> parse_model(const ModelPackage& package) const override;
    NCNN_MOE_NODISCARD Result<WeightMapping> map_weights(const ModelPackage& package, const MoeModelDescriptor& descriptor) const override;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELADAPTER_FIXTURE_H
