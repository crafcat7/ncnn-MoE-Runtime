#ifndef NCNN_MOE_GATEDDELTANET_VULKAN_H
#define NCNN_MOE_GATEDDELTANET_VULKAN_H

#include "backends/vulkan/linear/dense_projection.h"
#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/compat.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
class Option;
class VkMat;
class VkCompute;

namespace moe {

struct VkWorkspace;

class ActivationBuffer;
class Bfloat16Linear_vulkan;
class RecurrentWork_vulkan;
class Mamba2_vulkan;
class VulkanContext;
struct LayerCache;
struct TensorData;

struct GatedDeltaBatchEntry_vulkan
{
    const ActivationBuffer* normalized;
    LayerCache* cache;
    ActivationBuffer* projected;
};

enum class GatedDeltaBatchResult_vulkan
{
    NotExecuted,
    Executed,
    Failed
};

class RecurrentState_vulkan
{
public:
    NCNN_MOE_NODISCARD static std::shared_ptr<RecurrentState_vulkan> create(const std::shared_ptr<VulkanContext>& context,
                                                                            uint32_t convolution_size,
                                                                            uint32_t kernel_size,
                                                                            uint32_t head_count,
                                                                            uint32_t head_dimension,
                                                                            uint32_t value_head_dimension,
                                                                            const ncnn::Option& opt);

    ~RecurrentState_vulkan();

    NCNN_MOE_NODISCARD bool begin_transaction(size_t expected_rows) noexcept;
    NCNN_MOE_NODISCARD bool prepare_transaction_finish(size_t committed_rows,
                                                       size_t recorded_rows) noexcept;
    void complete_transaction() noexcept;
    NCNN_MOE_NODISCARD bool has_active_transaction() const noexcept;
    NCNN_MOE_NODISCARD bool prepare_cpu_state(const std::vector<float>& convolution,
                                              const std::vector<float>& recurrent);
    NCNN_MOE_NODISCARD bool download(std::vector<float>& convolution,
                                     std::vector<float>& recurrent) const;
    NCNN_MOE_NODISCARD uint64_t allocated_bytes() const noexcept;
    NCNN_MOE_NODISCARD uint64_t staging_bytes() const noexcept;

private:
    friend class GatedDeltaNet_vulkan;
    friend class RecurrentWork_vulkan;
    friend class Mamba2_vulkan;
    class Implementation;
    RecurrentState_vulkan();
    std::unique_ptr<Implementation> d;

#if NCNN_MOE_WITH_VULKAN
    NCNN_MOE_NODISCARD static bool prepare_recording(const std::shared_ptr<VulkanContext>& context,
                                                     const ncnn::Option& opt,
                                                     LayerCache& cache,
                                                     uint32_t convolution_size,
                                                     uint32_t kernel_size,
                                                     uint32_t head_count,
                                                     uint32_t head_dimension,
                                                     uint32_t value_head_dimension,
                                                     size_t token_count,
                                                     bool window_mode,
                                                     ncnn::VkCompute& cmd,
                                                     RecurrentWork_vulkan& work,
                                                     ncnn::VkMat& convolution_mat,
                                                     ncnn::VkMat& recurrent_mat);
    NCNN_MOE_NODISCARD static bool finish_recording(ncnn::VkCompute& cmd,
                                                    RecurrentWork_vulkan& work,
                                                    uint32_t dispatches);
#endif
};

class RecurrentWork_vulkan
{
public:
    RecurrentWork_vulkan();
    ~RecurrentWork_vulkan();
    // Publish recurrent state and logical token counts only after a successful wait.
    NCNN_MOE_NODISCARD bool commit() noexcept;
    // A failed submit/wait may have partially changed authoritative device state.
    void mark_submit_failed() noexcept;
    // Clean up any uncommitted state and release device buffers for reuse.
    void reset() noexcept;
#if NCNN_MOE_WITH_VULKAN
    // After the mixer fence, keep the state ticket for commit or abort.
    void release_scratch() noexcept;
#endif

private:
    RecurrentWork_vulkan(const RecurrentWork_vulkan&);
    RecurrentWork_vulkan& operator=(const RecurrentWork_vulkan&);
    friend class GatedDeltaNet_vulkan;
    friend class RecurrentState_vulkan;
    friend class Mamba2_vulkan;
    class Implementation;
    std::unique_ptr<Implementation> d;
#if NCNN_MOE_WITH_VULKAN
    std::vector<ncnn::VkMat> storage;
#endif
};

// Layer entry point shared by the recurrent mixers; it records the forward pass
// but must not submit the command buffer.
typedef bool (*RecurrentRecord_vulkan)(const void* layer,
                                       const ncnn::VkMat& input,
                                       LayerCache& cache,
                                       size_t token_count,
                                       ncnn::VkMat& projected,
                                       ncnn::VkCompute& command,
                                       RecurrentWork_vulkan& work,
                                       bool apply_input_rms_norm);

#if NCNN_MOE_WITH_VULKAN
// Uploads the layer input, records `record`, downloads the projection and
// publishes the recurrent state transaction on success.
NCNN_MOE_NODISCARD bool forward_recurrent(const std::shared_ptr<VulkanContext>& context,
                                          const ncnn::Option& opt,
                                          const ActivationBuffer& input,
                                          LayerCache& cache,
                                          ActivationBuffer& projected,
                                          uint32_t output_columns,
                                          bool apply_input_rms_norm,
                                          RecurrentRecord_vulkan record,
                                          const void* layer);
#endif

// One resolved projection per DeltaNet input matrix plus the output projection.
// Each slot independently selects the FP8 macro operator or the Qn_K projection
// operator, so a layer may mix blockwise FP8 with Qn_K/BF16/F32/INT4 weights.
struct GatedDeltaProjectionSet_vulkan
{
    // Adjacent projections can share a single output slice.
    std::vector<DenseProjection> inputs;
    DenseProjection output;
};

class GatedDeltaNet_vulkan
{
public:
    ~GatedDeltaNet_vulkan();

    NCNN_MOE_NODISCARD static std::shared_ptr<GatedDeltaNet_vulkan> create(const std::shared_ptr<Bfloat16Linear_vulkan>& fused_input,
                                                                           const TensorData& convolution_weight,
                                                                           const TensorData& time_bias,
                                                                           const TensorData& decay_log,
                                                                           const TensorData& norm_weight,
                                                                           const std::shared_ptr<Bfloat16Linear_vulkan>& output_projection,
                                                                           uint32_t head_count,
                                                                           uint32_t kv_head_count,
                                                                           uint32_t head_dimension,
                                                                           uint32_t value_head_dimension,
                                                                           uint32_t convolution_kernel_size,
                                                                           float norm_epsilon,
                                                                           bool sigmoid_gate,
                                                                           uint32_t gate_channels,
                                                                           float lower_bound,
                                                                           uint32_t vulkan_device_index,
                                                                           const VulkanRuntimePtr& vulkan_runtime,
                                                                           uint64_t optimization_flags);
    // Per-weight dtype selection. Any mix of blockwise FP8 and native dense
    // (Qn_K/BF16/F32/INT4) projections is accepted; a projection whose dtype has
    // no dense operator makes the instance invalid and the layer stays on CPU.
    NCNN_MOE_NODISCARD static std::shared_ptr<GatedDeltaNet_vulkan> create_projections(const GatedDeltaProjectionSet_vulkan& projections,
                                                                                       const TensorData& convolution_weight,
                                                                                       const TensorData& time_bias,
                                                                                       const TensorData& decay_log,
                                                                                       const TensorData& norm_weight,
                                                                                       uint32_t head_count,
                                                                                       uint32_t kv_head_count,
                                                                                       uint32_t head_dimension,
                                                                                       uint32_t value_head_dimension,
                                                                                       uint32_t convolution_kernel_size,
                                                                                       float norm_epsilon,
                                                                                       bool sigmoid_gate,
                                                                                       uint32_t gate_channels,
                                                                                       float lower_bound,
                                                                                       uint32_t vulkan_device_index,
                                                                                       const VulkanRuntimePtr& vulkan_runtime,
                                                                                       uint64_t optimization_flags);

    NCNN_MOE_NODISCARD bool forward(const ActivationBuffer& normalized,
                                    LayerCache& cache,
                                    ActivationBuffer& projected) const;
    NCNN_MOE_NODISCARD bool forward_input_rms_norm(const ActivationBuffer& input,
                                                   LayerCache& cache,
                                                   ActivationBuffer& projected) const;
    NCNN_MOE_NODISCARD bool has_input_rms_norm() const noexcept;
    // Batch verification commit: advances the live conv/recurrent state by
    // replaying the first `rows` retained window rows through the decode path.
    NCNN_MOE_NODISCARD bool replay_window(LayerCache& cache, size_t rows) const;
    NCNN_MOE_NODISCARD GatedDeltaBatchResult_vulkan forward_batch(Span<const GatedDeltaBatchEntry_vulkan> entries) const;
    NCNN_MOE_NODISCARD static std::vector<uint64_t> scratch_elements(uint32_t head_count,
                                                                     uint32_t kv_head_count,
                                                                     uint32_t head_dimension,
                                                                     uint32_t value_head_dimension,
                                                                     uint32_t gate_channels,
                                                                     uint32_t rows, bool packed = false);
#if NCNN_MOE_WITH_VULKAN
    void get_workspace_columns(size_t rows, uint32_t& fused, uint32_t& conv, uint32_t& recurrent) const noexcept;
    NCNN_MOE_NODISCARD bool needs_bf16_staging() const noexcept;
    // The caller holds the context command lock and retains work through submit/wait.
    // Discarding an unsubmitted recording leaves logical cache metadata unchanged.
    // window_mode leaves the live conv/recurrent state untouched for a batch
    // verification window, keeps the input rows for replay_window() and skips the
    // single-row transaction snapshot.
    NCNN_MOE_NODISCARD bool record_forward(const ncnn::VkMat& input, LayerCache& cache,
                                           size_t token_count, ncnn::VkMat& projected,
                                           ncnn::VkCompute& command, RecurrentWork_vulkan& work,
                                           bool apply_input_rms_norm = false,
                                           bool window_mode = false, VkWorkspace* scratch = nullptr) const;
    NCNN_MOE_NODISCARD const std::shared_ptr<VulkanContext>& context() const noexcept;
    NCNN_MOE_NODISCARD const ncnn::Option& option() const noexcept;
#endif

private:
    class Implementation;

    NCNN_MOE_NODISCARD static std::shared_ptr<GatedDeltaNet_vulkan> create_impl(const std::shared_ptr<Bfloat16Linear_vulkan>& fused_input,
                                                                                const std::shared_ptr<Bfloat16Linear_vulkan>& output_projection,
                                                                                const GatedDeltaProjectionSet_vulkan* projections,
                                                                                const TensorData& convolution_weight,
                                                                                const TensorData& time_bias,
                                                                                const TensorData& decay_log,
                                                                                const TensorData& norm_weight,
                                                                                uint32_t head_count,
                                                                                uint32_t kv_head_count,
                                                                                uint32_t head_dimension,
                                                                                uint32_t value_head_dimension,
                                                                                uint32_t convolution_kernel_size,
                                                                                float norm_epsilon,
                                                                                bool sigmoid_gate,
                                                                                uint32_t gate_channels,
                                                                                float lower_bound,
                                                                                uint32_t vulkan_device_index,
                                                                                const VulkanRuntimePtr& vulkan_runtime,
                                                                                uint64_t optimization_flags);
    NCNN_MOE_NODISCARD bool record_input_projection(const ncnn::VkMat& input, ncnn::VkMat& output,
                                                    ncnn::VkCompute& command, bool normalize,
                                                    ncnn::VkMat* row_scale_workspace,
                                                    std::vector<ncnn::VkMat>& float8_workspace) const;
    NCNN_MOE_NODISCARD bool record_output_projection(const ncnn::VkMat& input, ncnn::VkMat& output,
                                                     ncnn::VkCompute& command,
                                                     std::vector<ncnn::VkMat>& float8_workspace) const;

    NCNN_MOE_NODISCARD bool forward_impl(const ActivationBuffer& input,
                                         LayerCache& cache,
                                         ActivationBuffer& projected,
                                         bool apply_input_rms_norm) const;

    GatedDeltaNet_vulkan();
    std::unique_ptr<Implementation> d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_GATEDDELTANET_VULKAN_H
