#ifndef NCNN_MOE_EXPERTBANK_VULKAN_H
#define NCNN_MOE_EXPERTBANK_VULKAN_H

#include "backends/vulkan/vulkan.h"
#include "backends/vulkan/expert/plan.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <memory>
#include <vector>

#if NCNN_MOE_WITH_VULKAN
#include <mat.h>
#endif

namespace ncnn {
class VkCompute;
namespace moe {
class VulkanContext;
struct VkWorkspace;

struct ExpertBankWeights_vulkan
{
    // gate_up is the separate gate matrix when layout == GateUpDown.
    const TensorData* gate_up = nullptr;
    const TensorData* up = nullptr;
    const TensorData* down = nullptr;
    const TensorData* gate_up_bias = nullptr;
    const TensorData* up_bias = nullptr;
    const TensorData* down_bias = nullptr;
    ExpertLayout layout = ExpertLayout::InterleavedGateUpDown;
    ExpertActivation activation = ExpertActivation::Silu;
    float activation_limit = 0.0f;
};

// The returned tensors must stay valid until the next load or the end of create().
typedef Result<ExpertBankWeights_vulkan> (*ExpertBankLoaderFunc_vulkan)(uint32_t expert, void* userdata);

// Immutable full-layer expert weights. Unsupported capability is decided by
// plan before selection; failure to create or record a selected bank is an error.
class ExpertBank_vulkan
{
public:
    ~ExpertBank_vulkan();
    // Metadata only: TensorData payloads may be deferred. UnsupportedModel
    // means the existing GPU streaming plan must be selected before execution.
    NCNN_MOE_NODISCARD static Result<ExpertBankPlan_vulkan> plan(Span<const ExpertBankWeights_vulkan> experts,
                                                                 const std::shared_ptr<VulkanContext>& context);
    NCNN_MOE_NODISCARD static Result<std::shared_ptr<ExpertBank_vulkan>> create(const ExpertBankPlan_vulkan& plan,
                                                                                const std::shared_ptr<VulkanContext>& context,
                                                                                ExpertBankLoaderFunc_vulkan loader,
                                                                                void* userdata, bool shared = false);
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ExpertBankPlan_vulkan& description() const noexcept;
    NCNN_MOE_NODISCARD uint64_t physical_size() const noexcept;
#if NCNN_MOE_WITH_VULKAN
    // Caller owns the command lock and retains bank, operands, output, and
    // workspace until its fence or command reset. Never submits or locks.
    // selected is FP32 [rows, 2*K+1]: IDs, weights, router status. validation
    // is a caller-zeroed shared GPU uint32 flag, ORed on invalid routes. The
    // caller must read it after the final fence and reject a nonzero value.
    // Return the number of dispatches, or zero if no work was recorded.
    // Grouped-only calls decline unsupported layouts for the streaming path.
    NCNN_MOE_NODISCARD uint32_t record(const ncnn::VkMat& normalized, const ncnn::VkMat& selected,
                                       uint32_t top_k, ncnn::VkMat& combined, ncnn::VkMat& validation,
                                       ncnn::VkCompute& command, std::vector<ncnn::VkMat>& workspace,
                                       const ncnn::VkMat* shared = nullptr, const ncnn::VkMat* residual = nullptr,
                                       bool grouped_only = false, VkWorkspace* scratch = nullptr) const;
#endif

private:
#if NCNN_MOE_WITH_VULKAN
    friend class VulkanExpertBackend;
    void views(uint32_t id, ncnn::VkMat* weights) const;
#endif
    class Implementation;
    ExpertBank_vulkan();
    std::unique_ptr<Implementation> d;
};
} // namespace moe
} // namespace ncnn

#endif
