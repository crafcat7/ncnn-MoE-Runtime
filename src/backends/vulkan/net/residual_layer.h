#ifndef NCNN_MOE_NET_RESIDUAL_LAYER_H
#define NCNN_MOE_NET_RESIDUAL_LAYER_H

#include "backends/vulkan/vulkan.h"
#include "graph/router.h"
#include "kernels/activationbuffer.h"
#include "ncnn/moe/compat.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ncnn {
namespace moe {

struct CompiledModel;
struct CompiledLayerPlan;
struct LayerCache;
class DeviceTensor_vulkan;
struct MoeCombineInput_vulkan;

class PleState_vulkan
{
public:
    PleState_vulkan();
    ~PleState_vulkan();

    NCNN_MOE_NODISCARD uint64_t allocated_bytes() const noexcept;
    NCNN_MOE_NODISCARD bool begin_transaction(size_t expected_rows) noexcept;
    NCNN_MOE_NODISCARD bool prepare_transaction_finish(size_t committed_rows, size_t recorded_rows) noexcept;
    void complete_transaction() noexcept;

private:
    friend class GatedResidualLayer_vulkan;

    class Implementation;
    std::unique_ptr<Implementation> d;
};

class GatedResidualWorkspace_vulkan
{
public:
    static constexpr uint32_t direct_bank_rows = 64;
    // Keep the two-slot direct path free of extra PLE write dependencies.
    static bool pack_ple(uint32_t rows) noexcept
    { return rows > direct_bank_rows; }

    static bool grouped_bank_rows(uint32_t rows) noexcept
    {
        // Grouped GEMM rejects padded selections. The width (2K + 1)
        // is odd, so only multiples of four have a tight FP32 cstep.
        return rows > direct_bank_rows && rows % 4 == 0;
    }

    GatedResidualWorkspace_vulkan();
    ~GatedResidualWorkspace_vulkan();

    void reset();
#if NCNN_MOE_WITH_VULKAN
    void prepare(const CompiledModel& model, uint32_t rows, bool decode);
    NCNN_MOE_NODISCARD bool try_cached(const CompiledLayerPlan& layer, const ExpertDispatchPlan& routes);
    NCNN_MOE_NODISCARD VkWorkspaceUsage submission_usage() const noexcept;
#endif
    NCNN_MOE_NODISCARD bool active() const noexcept;
    NCNN_MOE_NODISCARD std::shared_ptr<const DeviceTensor_vulkan> device_input() const noexcept;
    NCNN_MOE_NODISCARD std::shared_ptr<const DeviceTensor_vulkan> device_shared() const noexcept;
    NCNN_MOE_NODISCARD bool combined() const noexcept;

private:
    friend class GatedResidualLayer_vulkan;

    class Implementation;
    std::unique_ptr<Implementation> d;
};

// Gated-residual layer entry point.
class GatedResidualLayer_vulkan
{
public:
    ~GatedResidualLayer_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<GatedResidualLayer_vulkan> create(const CompiledModel& model,
                                                                                const CompiledLayerPlan& layer);
    NCNN_MOE_NODISCARD static std::shared_ptr<GatedResidualLayer_vulkan> create_head(const CompiledModel& model,
                                                                                     const struct GatedResidualPlan* head = nullptr);

    // An optional host input receives the normalized rows after the fence.
    // A resident bank leaves the combined FFN output in the workspace. Otherwise
    // the caller runs the experts and supplies their outputs to defer_combine().
    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& initial_hidden,
                                    Span<const int32_t> tokens,
                                    uint64_t position,
                                    LayerCache& cache,
                                    const ExpertDispatchOptions& options,
                                    ExpertDispatchPlan& routes,
                                    GatedResidualWorkspace_vulkan& workspace,
                                    std::string& error,
                                    Span<const int64_t> mrope_positions = {},
                                    ActivationBuffer* host_input = nullptr,
                                    bool attn_only = false, bool last_only = false) const;

    NCNN_MOE_NODISCARD static bool defer_combine(Span<const MoeCombineInput_vulkan> inputs,
                                                 size_t rows,
                                                 uint32_t columns,
                                                 std::shared_ptr<const DeviceTensor_vulkan> shared,
                                                 GatedResidualWorkspace_vulkan& workspace);

    NCNN_MOE_NODISCARD static bool finish(const CompiledModel& model,
                                          bool produce_logits,
                                          bool last_only,
                                          ActivationBuffer& logits,
                                          GatedResidualWorkspace_vulkan& workspace,
                                          ActivationBuffer* pre_head_hidden = nullptr,
                                          const GatedResidualLayer_vulkan* head = nullptr);

private:
    class Implementation;

    GatedResidualLayer_vulkan();
    std::unique_ptr<Implementation> d;
};

#if NCNN_MOE_WITH_VULKAN
// Packed-row encoding id and float-aligned byte stride used by
// residual_ple.comp mode 7 for one PLE embedding shard dtype. group_size is the
// INT4 quantization group size (0 for other dtypes); INT4/INT8 rows append their
// scale metadata after the packed payload. Returns false for dtypes the device
// decoder does not implement.
NCNN_MOE_NODISCARD bool ple_row_encoding(DType dtype, uint32_t dimension, uint32_t group_size,
                                         uint32_t& encoding, uint32_t& stride);
#endif

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_NET_RESIDUAL_LAYER_H
