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
                const std::vector<std::shared_ptr<ModelAdapter>>& _adapters,
                const Option& _opt,
                CompiledModel& _model);

    NCNN_MOE_NODISCARD Result<void> load(const FilePath& model_path);

private:
    NCNN_MOE_NODISCARD Result<void> validate_option();
    NCNN_MOE_NODISCARD Result<void> resolve_gpu_devices();
    NCNN_MOE_NODISCARD Result<void> load_package(const FilePath& model_path);
    NCNN_MOE_NODISCARD Result<void> plan_memory();
    NCNN_MOE_NODISCARD Result<void> compile_model();
    NCNN_MOE_NODISCARD Result<void> configure_expert_cache();
    NCNN_MOE_NODISCARD Result<void> resolve_gpu_cache_sizes(std::vector<uint64_t>& gpu_cache_sizes,
                                                            std::vector<uint64_t>& gpu_victim_cache_sizes);
    NCNN_MOE_NODISCARD Result<std::shared_ptr<ExpertVictimCache>> create_expert_victim_cache(const std::vector<uint64_t>& gpu_victim_cache_sizes,
                                                                                             std::vector<std::shared_ptr<ExpertVictimCache>>& victim_caches);
    NCNN_MOE_NODISCARD Result<void> create_expert_backend(const std::vector<uint64_t>& gpu_cache_sizes,
                                                          const std::vector<std::shared_ptr<ExpertVictimCache>>& victim_caches);
    NCNN_MOE_NODISCARD Result<void> configure_resident();
    void finalize_auto_hybrid_mode(bool partial_banks) noexcept;

    NCNN_MOE_NODISCARD uint32_t resolve_expert_io_threads() const;

    const RuntimeInfo& info;
    const std::vector<std::shared_ptr<ModelAdapter>>& adapters;
    Option opt;
    ModelPackage package;
    const ModelAdapter* adapter = nullptr;
    MoeModelDescriptor descriptor;
    Optional<WeightMapping> native_weights;
    ModelMemoryPlan plan;
    CompiledModel& model;

    uint64_t requested_gpu_cache_size = 0;
    bool use_auto_gpu_cache = false;
    bool auto_hybrid_mode = false;
    bool native_quantized_experts = false;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELLOADER_H
