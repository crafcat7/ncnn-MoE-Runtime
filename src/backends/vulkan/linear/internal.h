#ifndef NCNN_MOE_LINEAR_INTERNAL_H
#define NCNN_MOE_LINEAR_INTERNAL_H

#include "backends/vulkan/core/context.h"
#include "backends/vulkan/layer/rmsnorm_vulkan.h"
#include "backends/vulkan/linear/bf16.h"
#include "backends/vulkan/linear/core.h"
#include "backends/vulkan/linear/float8.h"
#include "backends/vulkan/linear/mxfp4.h"
#include "backends/vulkan/linear/qnk.h"
#include "ncnn/moe/compat.h"

#include <allocator.h>
#include <layer.h>
#include <mat.h>
#include <option.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

// Packed BF16 / Q8_0 / FP32 matrix-vector helpers.
NCNN_MOE_NODISCARD bool matvec_supported(const std::shared_ptr<VulkanContext>& context,
                                         uint32_t input_columns, uint32_t output_columns,
                                         bool bfloat16);
NCNN_MOE_NODISCARD bool create_matvec_pipeline(const std::shared_ptr<VulkanContext>& context,
                                               const ncnn::Option& option, bool bfloat16,
                                               uint32_t input_columns, uint32_t output_columns,
                                               std::shared_ptr<ncnn::Pipeline>& output);
NCNN_MOE_NODISCARD bool single_row_input(const ncnn::VkMat& input, uint32_t columns);
void record_matvec(const std::shared_ptr<ncnn::Pipeline>& pipeline, bool bfloat16,
                   uint32_t input_columns, uint32_t output_columns, bool has_bias,
                   const ncnn::VkMat& input, const ncnn::VkMat& weights,
                   const ncnn::VkMat& bias, ncnn::VkMat& output, ncnn::VkCompute& command);

NCNN_MOE_NODISCARD ncnn::VkMat aligned_row_view(const ncnn::VkMat& source,
                                                size_t first_row, size_t rows,
                                                ncnn::VkCompute& command,
                                                const ncnn::Option& option,
                                                const std::shared_ptr<VulkanContext>& context,
                                                std::vector<ncnn::VkMat>& retained,
                                                size_t reserve_size = 0);
NCNN_MOE_NODISCARD bool record_row_copy(const ncnn::VkMat& source, ncnn::VkMat& destination,
                                        ncnn::VkCompute& command, const ncnn::Option& option);

static const uint32_t indexed_max_experts = 8;

struct TileShape
{
    uint32_t rows;
    uint32_t k;
    uint32_t n;
    uint32_t stride;
    uint32_t offset;
    uint32_t groups;
};

// Tiled prefill projection with BF16 weights and FP32 activations.
struct TileGemm
{
    std::shared_ptr<ncnn::Pipeline> pipeline;
    uint32_t bm = 0;
    uint32_t bn = 0;
    uint32_t wg = 0;
};

// Native NV cooperative_matrix2 BF16 GEMM geometries.
struct Cm2Gemm
{
    std::shared_ptr<ncnn::Pipeline> pipeline;
    std::shared_ptr<ncnn::Pipeline> cast_pipeline;
    uint32_t bm = 0;
    uint32_t bn = 0;
    uint32_t bk = 0;
    uint32_t wg = 0;
};

NCNN_MOE_NODISCARD bool create_cm2_gemm(const std::shared_ptr<VulkanContext>& context,
                                        const ncnn::Option& option,
                                        Cm2Gemm (&pipes)[4],
                                        bool bf16_out = false);
NCNN_MOE_NODISCARD bool record_cm2_gemm(const Cm2Gemm (&pipes)[4],
                                        const ncnn::VkMat& in,
                                        const ncnn::VkMat& w,
                                        const ncnn::VkMat& bias,
                                        bool has_bias,
                                        ncnn::VkMat& out,
                                        const TileShape& shape,
                                        VulkanContext* context,
                                        ncnn::VkCompute& cmd,
                                        std::vector<ncnn::VkMat>& bindings,
                                        std::vector<ncnn::vk_constant_type>& constants,
                                        const ncnn::VkMat* res = nullptr,
                                        bool* res_fused = nullptr,
                                        bool out_bf16 = false);

// F16 counterpart of the cooperative-matrix GEMM: the dense weight decoder
// materialises F16 rows and the GEMM consumes native F16 operands (smaller
// rounding error than BF16, which can flip a marginal greedy token).
NCNN_MOE_NODISCARD bool create_f16_cm2_gemm(const std::shared_ptr<VulkanContext>& context,
                                            const ncnn::Option& option,
                                            Cm2Gemm (&pipes)[4]);
NCNN_MOE_NODISCARD bool record_f16_cm2_gemm(const Cm2Gemm (&pipes)[4],
                                            const ncnn::VkMat& in,
                                            const ncnn::VkMat& w,
                                            const ncnn::VkMat& bias,
                                            bool has_bias,
                                            ncnn::VkMat& out,
                                            const TileShape& shape,
                                            VulkanContext* context,
                                            ncnn::VkCompute& cmd,
                                            std::vector<ncnn::VkMat>& bindings,
                                            std::vector<ncnn::vk_constant_type>& constants,
                                            const ncnn::VkMat* res = nullptr,
                                            bool* res_fused = nullptr);

NCNN_MOE_NODISCARD bool create_qnk_swiglu_pipe(const std::shared_ptr<VulkanContext>& context,
                                               const ncnn::Option& option,
                                               std::shared_ptr<ncnn::Pipeline>& destination,
                                               bool bf16_out = false,
                                               bool bf16_in = false,
                                               uint32_t act = 1u,
                                               bool has_limit = false,
                                               uint32_t packed_mode = 0u);

NCNN_MOE_NODISCARD bool create_coop_gemm(const std::shared_ptr<VulkanContext>& context,
                                         const ncnn::Option& base,
                                         uint32_t input_columns,
                                         uint32_t output_columns,
                                         Span<const uint16_t> weights,
                                         Span<const float> bias,
                                         std::shared_ptr<ncnn::Layer>& destination,
                                         ncnn::Option& destination_option);

NCNN_MOE_NODISCARD bool create_tile_gemm(const std::shared_ptr<VulkanContext>& context,
                                         const ncnn::Option& option,
                                         TileGemm (&pipes)[2], bool fp32 = false);
NCNN_MOE_NODISCARD bool record_tile_gemm(const TileGemm (&pipes)[2],
                                         const ncnn::VkMat& in,
                                         const ncnn::VkMat& w,
                                         const ncnn::VkMat& bias,
                                         const ncnn::VkMat& row_scale,
                                         const ncnn::VkMat& col_scale,
                                         ncnn::VkMat& out,
                                         const TileShape& shape,
                                         ncnn::VkCompute& cmd);

class Bfloat16Linear_vulkan::Implementation
{
public:
    // vulkan_context precedes pipelines so pipelines release before the context lock resets.
    std::shared_ptr<VulkanContext> vulkan_context;
    std::unique_ptr<ncnn::VkWeightAllocator> weight_allocator;
    std::unique_ptr<ncnn::VkWeightStagingAllocator> weight_staging_allocator;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    std::shared_ptr<ncnn::Pipeline> single_row_pipeline;
    std::shared_ptr<ncnn::Pipeline> single_row_bf16_pipeline;
    std::shared_ptr<ncnn::Pipeline> cooperative_pipeline;
    std::shared_ptr<ncnn::Layer> coop_gemm;
    ncnn::Option coop_opt = {};
    TileGemm tile_gemm[2];
    Cm2Gemm gemm_cm2[4];
    bool cm2_ok = false;
    bool has_nonzero_bias = false;
    std::shared_ptr<ncnn::Pipeline> row_rms_scale_pipeline;
    mutable std::shared_ptr<ncnn::Pipeline> swiglu_down_pipeline;
    mutable std::shared_ptr<ncnn::Pipeline> swiglu_pipe;
    mutable uint32_t swiglu_down_key = UINT32_MAX;
    mutable uint32_t swiglu_pipe_key = UINT32_MAX;
    // Fused gated Experts may store gate/up rows interleaved (GPT-OSS/DeepSeek)
    // or in packed blocks (Gemma-4). Only the routed-Expert chain consults it.
    bool swiglu_interleaved = false;
    std::shared_ptr<ncnn::Pipeline> rms_norm_projection_pipeline;
    ncnn::VkMat packed;
    ncnn::VkMat bias;
    ncnn::VkMat rms_norm_weight;
    std::shared_ptr<RmsNorm_vulkan> input_rms_norm;
    std::shared_ptr<RmsNorm_vulkan> output_rms_norm;
    ncnn::Option option;
    float rms_norm_epsilon = 0.0f;
    uint32_t rms_norm_output_subgroups = 0;
    uint32_t cooperative_tile_m = 0;
    uint32_t cooperative_tile_n = 0;
    uint32_t cooperative_tile_k = 0;
    uint32_t cooperative_subgroup_size = 0;
    uint64_t optimization_flags = OptimizationDefaultFlags;
    uint32_t input_columns = 0;
    uint32_t output_columns = 0;
    uint32_t block_count = 0;

    NCNN_MOE_NODISCARD bool record_projection(const ncnn::VkMat& input,
                                              ncnn::VkMat& output,
                                              uint32_t token_count,
                                              ncnn::VkCompute& command,
                                              std::vector<ncnn::VkMat>& bindings,
                                              std::vector<ncnn::vk_constant_type>& constants) const;
    NCNN_MOE_NODISCARD bool record_tile(const ncnn::VkMat& input,
                                        ncnn::VkMat& output,
                                        uint32_t rows,
                                        const ncnn::VkMat& row_scale,
                                        const ncnn::VkMat& column_scale,
                                        ncnn::VkCompute& command) const;
};

class Float8Expert_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> vulkan_context;
    std::shared_ptr<Float8Linear_vulkan> gate;
    std::shared_ptr<Float8Linear_vulkan> up;
    std::shared_ptr<Float8Linear_vulkan> down;
    ncnn::Option option;
    uint32_t input_columns = 0;
    uint32_t output_columns = 0;
    float activation_limit = 0.0f;
    ExpertActivation activation = ExpertActivation::Silu;
};

class Bfloat16Expert_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> vulkan_context;
    std::shared_ptr<Bfloat16Linear_vulkan> gate_up;
    std::shared_ptr<Bfloat16Linear_vulkan> down;
    ncnn::Option option;
    uint32_t input_columns = 0;
    uint32_t intermediate_columns = 0;
    uint32_t output_columns = 0;
    float activation_limit = 0.0f;
    ExpertActivation activation = ExpertActivation::Silu;
};

class Float8Linear_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> vulkan_context;
    std::unique_ptr<ncnn::VkWeightStagingAllocator> weight_staging_allocator;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    std::shared_ptr<ncnn::Pipeline> quantize_pipeline;
    std::shared_ptr<ncnn::Pipeline> swiglu_quantize_pipeline;
    std::shared_ptr<ncnn::Pipeline> rms_norm_quantize_pipeline;
    ncnn::VkMat packed;
    ncnn::VkMat scales;
    ncnn::VkMat bias;
    ncnn::VkMat rms_norm_weight;
    ncnn::VkMat input_rms_norm_weight;
    std::shared_ptr<RmsNorm_vulkan> rms_norm;
    std::shared_ptr<RmsNorm_vulkan> input_rms_norm;
    ncnn::Option option;
    uint64_t optimization_flags = OptimizationDefaultFlags;
    uint32_t matrix_input_columns = 0;
    uint32_t logical_input_columns = 0;
    uint32_t output_columns = 0;
    uint32_t output_columns_per_group = 0;
    uint32_t block_count = 0;
    uint32_t input_group_count = 1;
    uint32_t scale_row_size = 128;
    float rms_norm_epsilon = 0.0f;
    float input_rms_norm_epsilon = 0.0f;

    void record_projection(const ncnn::VkMat& input,
                           const ncnn::VkMat& output,
                           uint32_t token_count,
                           ncnn::VkCompute& command,
                           uint32_t output_stride = 0,
                           uint32_t output_offset = 0) const;
};

class Mxfp4Linear_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> vulkan_context;
    std::unique_ptr<ncnn::VkWeightAllocator> weight_allocator;
    std::unique_ptr<ncnn::VkWeightStagingAllocator> weight_staging_allocator;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    // Packs the read-only MXFP4 projection inputs into one device buffer.
    ncnn::VkMat storage;
    ncnn::VkMat packed;
    ncnn::VkMat scales;
    ncnn::VkMat bias;
    ncnn::Option option;
    bool indexed_storage = false;
    uint32_t indexed_scales_word_offset = 0;
    uint32_t indexed_bias_word_offset = 0;
    uint32_t input_columns = 0;
    uint32_t output_columns = 0;
    uint32_t block_count = 0;
};

class Mxfp4Expert_vulkan::Implementation
{
public:
    std::shared_ptr<Mxfp4Linear_vulkan> gate_up;
    std::shared_ptr<Mxfp4Linear_vulkan> down;
    std::shared_ptr<ncnn::Pipeline> gate_up_pipeline;
    std::shared_ptr<ncnn::Pipeline> row_tile_pipeline;
    float activation_limit = 0.0f;
    ExpertActivation activation = ExpertActivation::GptOssSwiGlu;
};

class QnkLinear_vulkan::Implementation
{
public:
    std::shared_ptr<VulkanContext> vulkan_context;
    std::unique_ptr<ncnn::VkWeightAllocator> weight_allocator;
    std::unique_ptr<ncnn::VkWeightStagingAllocator> weight_staging_allocator;
    std::shared_ptr<ncnn::Pipeline> pipeline;
    std::shared_ptr<ncnn::Pipeline> prefill_pipeline;
    std::shared_ptr<ncnn::Pipeline> prefill_pipeline_8;
    std::shared_ptr<ncnn::Pipeline> decode_pipe;
    std::shared_ptr<ncnn::Pipeline> q8_split_pipe;
    // Quantized dense-weight decoder feeding the cooperative-matrix prefill GEMM.
    std::shared_ptr<ncnn::Pipeline> decode_matrix_f16_pipeline;
    // Ported ggml-vulkan subgroup Q8_0 matmul (64x64 or 32x64 tile).
    std::shared_ptr<ncnn::Pipeline> q8_gemm_pipe;
    TileGemm tile_gemm[2];
    Cm2Gemm gemm_cm2[4];
    Cm2Gemm gemm_cm2_bf16[4];
    Cm2Gemm gemm_f16[4];
    bool cm2_ok = false;
    bool cm2_bf16_ok = false;
    bool has_nonzero_bias = false;
    uint32_t q8_gemm_tile_m = 64;
    // Output columns per subgroup: 0 = one, 1 = two, 2 = four. Wider levels
    // share each activation load across the columns.
    uint32_t output_level = 0;
    std::shared_ptr<ncnn::Layer> coop_gemm;
    ncnn::Option coop_opt = {};
    ncnn::VkMat storage;
    ncnn::VkMat quantized;
    ncnn::VkMat bias;
    // uint32 input-column map for permuted QnK projections.
    ncnn::VkMat columns;
    ncnn::Option option;
    uint64_t optimization_flags = OptimizationDefaultFlags;
    DType dtype = DType::Q4K;
    uint32_t input_columns = 0;
    uint32_t input_group_count = 1;
    uint32_t output_columns = 0;
    uint32_t block_count = 0;
    uint32_t block_size = 0;
    uint32_t group_size = 0;
    uint32_t group_count = 0;
    uint32_t scales_offset = 0;
    uint32_t zeros_offset = 0;
    uint32_t groups_offset = 0;
    uint32_t columns_offset = 0;
    uint64_t device_size = 0;
};

class QnkExpert_vulkan::Implementation
{
public:
    std::unique_ptr<VkFfnPlan> ffn_plan;
    std::shared_ptr<VulkanContext> vulkan_context;
    std::shared_ptr<QnkLinear_vulkan> gate_up;
    std::shared_ptr<QnkLinear_vulkan> up;
    std::shared_ptr<QnkLinear_vulkan> down;
    std::shared_ptr<QnkLinear_vulkan> router_gate;
    std::shared_ptr<ncnn::Pipeline> swiglu_pipe[3]; // 0: f32, 1: bf16_out, 2: bf16_io
    // Fused Q8_0 gate/up decode + SwiGLU for a single row.
    std::shared_ptr<ncnn::Pipeline> q8_gate_up_pipe;
    // Q8_0 down decode with the shared-expert router gate folded in.
    std::shared_ptr<ncnn::Pipeline> q8_gated_pipe;
    std::shared_ptr<ncnn::Pipeline> router_gate_pipe;
    ncnn::Option option;
    uint32_t intermediate_columns = 0;
    uint32_t output_columns = 0;
    float activation_limit = 0.0f;
    ExpertActivation activation = ExpertActivation::GptOssSwiGlu;
    bool interleave_gate_up_rows = true;
    uint32_t device_index = 0;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_LINEAR_INTERNAL_H
