#ifndef NCNN_MOE_MODELLOADER_H
#define NCNN_MOE_MODELLOADER_H

#include "graph/compiledmodel.h"
#include "ncnn/moe/modeladapter.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/compat.h"

namespace ncnn {
namespace moe {

class ExpertVictimCache;

class ModelLoader
{
public:
    // The caller supplies a fresh unpublished model and discards it on failure.
    ModelLoader(const RuntimeInfo& _info,
                const std::vector<ModelAdapter*>& _adapters,
                const Option& _opt,
                CompiledModel& _model);

    NCNN_MOE_NODISCARD Result<void> load(const FilePath& model_path);

private:
    NCNN_MOE_NODISCARD Result<void> validate_option();
    NCNN_MOE_NODISCARD Result<void> resolve_gpu_devices();
    NCNN_MOE_NODISCARD Result<void> load_package(const FilePath& model_path);
    NCNN_MOE_NODISCARD Result<WeightMapping> load_weights();
    NCNN_MOE_NODISCARD Result<void> compile_model(WeightMapping&& weights);
    NCNN_MOE_NODISCARD Result<void> configure_expert_cache();
#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD Result<void> configure_gpu_cache(std::shared_ptr<ExpertVictimCache>& victim_cache);
#endif
    void finalize_auto_hybrid_mode(bool experts_ready) noexcept;

    NCNN_MOE_NODISCARD uint32_t resolve_expert_io_threads() const;

    const RuntimeInfo& info;
    const std::vector<ModelAdapter*>& adapters;
    Option opt;
    ModelPackage package;
    const ModelAdapter* adapter = nullptr;
    MoeModelDescriptor descriptor;
    CompiledModel& model;

    bool use_auto_gpu_cache = false;
    bool auto_hybrid_mode = false;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELLOADER_H
