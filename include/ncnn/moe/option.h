#ifndef NCNN_MOE_OPTION_H
#define NCNN_MOE_OPTION_H

#include "ncnn/moe/types.h"

#include <cstdint>
#include <string>
#include <vector>

// Model loading option flags are kept in this public header. Retired bit 6 is
// reused as the opt-in Expert timing switch; resident Vulkan dense host storage
// is reclaimed automatically.
#define NCNN_MOE_OPTION_DISABLE_VICTIM_EXEC_BIT 0
#define NCNN_MOE_OPTION_ROUTER_PRED_BIT         1
#define NCNN_MOE_OPTION_FORWARD_ARC_BIT         2
#define NCNN_MOE_OPTION_RANK_ADAPT_BIT          3
#define NCNN_MOE_OPTION_READ_MERGE_BIT          4
#define NCNN_MOE_OPTION_ASYNC_ROUTER_PRED_BIT   5
#define NCNN_MOE_OPTION_PROFILE_EXPERT_TIME_BIT 6
#define NCNN_MOE_OPTION_DISABLE_GPU_EXPERT_BIT  7

// Algorithm and backend choices use a separate bitmap from storage policy.
// Normalization, GatedDelta and row/group scheduling are automatic. Retired
// bits 0, 2, 3, 5, 9, 11, 12, 13, 14, 15, 16, 20, 25, 26, 28-31 and 42
// stay unused so remaining flag values do not change.
#define NCNN_MOE_OPT_CPU_FAST_SILU_BIT                1
#define NCNN_MOE_OPT_CPU_FLOAT8_BF16_DOT_BIT          4
#define NCNN_MOE_OPT_CPU_FLOAT8_SIMD_QUANTIZE_BIT     6
#define NCNN_MOE_OPT_CPU_FLOAT8_FUSED_PROJECTIONS_BIT 7
#define NCNN_MOE_OPT_CPU_BFLOAT16_BATCHED_BIT         8
#define NCNN_MOE_OPT_CPU_BF16_DIRECT_ATTENTION_BIT    10
#define NCNN_MOE_OPT_VULKAN_BFLOAT16_COOP_MATRIX_BIT  17
#define NCNN_MOE_OPT_VULKAN_ATTENTION_BIT             18
#define NCNN_MOE_OPT_VULKAN_ATTENTION_BATCH_BIT       19
#define NCNN_MOE_OPT_VULKAN_DEVICE_ROPE_BIT           21
#define NCNN_MOE_OPT_VULKAN_DECODE_SDPA_BIT           22
#define NCNN_MOE_OPT_VULKAN_QKV_RING_BIT              23
#define NCNN_MOE_OPT_VULKAN_ROUTE_AGGREGATION_BIT     24
#define NCNN_MOE_OPT_VULKAN_LATENT_COMPRESSOR_BIT     27
#define NCNN_MOE_OPT_VULKAN_COMMAND_GRAPH_BIT         32
#define NCNN_MOE_OPT_CPU_LATENT_VECTOR_SOFTMAX_BIT    33
#define NCNN_MOE_OPT_VULKAN_LATENT_INPUT_RMS_NORM_BIT 34
#define NCNN_MOE_OPT_VULKAN_EXPERT_GPU_PRIORITY_BIT   35
#define NCNN_MOE_OPT_CPU_MXFP4_Q8_BIT                 36
#define NCNN_MOE_OPT_CPU_FLASH_ATTENTION_BIT          37
#define NCNN_MOE_OPT_CPU_SPLIT_KV_ATTENTION_BIT       38
#define NCNN_MOE_OPT_VULKAN_INDEXED_EXPERTS_BIT       39
#define NCNN_MOE_OPT_VULKAN_QNK_BIT                   40
#define NCNN_MOE_OPT_CPU_PACKED_WEIGHTS_BIT           41
#define NCNN_MOE_OPT_VULKAN_MXFP4_ROW_TILE_BIT        43
#define NCNN_MOE_OPT_VULKAN_DENSE_DECODE_BIT          44
#define NCNN_MOE_OPT_VULKAN_SHARED_EXPERT_OVERLAP_BIT 45
#define NCNN_MOE_OPT_CPU_FLASH_ATTENTION_F16_BIT      46
#define NCNN_MOE_OPT_CPU_INT8_ACTIVATION_BIT          47
#define NCNN_MOE_OPT_VULKAN_PACKED_FFN_BIT            48
#define NCNN_MOE_OPT_VULKAN_PACKED_SUBMISSION_BIT     49

namespace ncnn {
namespace moe {

enum OptionFlag : uint32_t
{
    OptionDisableGpuVictimExecution = UINT32_C(1) << NCNN_MOE_OPTION_DISABLE_VICTIM_EXEC_BIT,
    OptionRouterPrediction = UINT32_C(1) << NCNN_MOE_OPTION_ROUTER_PRED_BIT,
    OptionForwardAwareCache = UINT32_C(1) << NCNN_MOE_OPTION_FORWARD_ARC_BIT,
    OptionRankAdaptivePrefetch = UINT32_C(1) << NCNN_MOE_OPTION_RANK_ADAPT_BIT,
    OptionCrossExpertReadCoalescing = UINT32_C(1) << NCNN_MOE_OPTION_READ_MERGE_BIT,
    OptionAsyncRouterPrediction = UINT32_C(1) << NCNN_MOE_OPTION_ASYNC_ROUTER_PRED_BIT,
    // enable per-layer expert and node timing into SessionStatistics
    OptionProfileExpertTime = UINT32_C(1) << NCNN_MOE_OPTION_PROFILE_EXPERT_TIME_BIT,
    OptionDisableGpuExpertExecution = UINT32_C(1) << NCNN_MOE_OPTION_DISABLE_GPU_EXPERT_BIT
};

enum OptimizationFlag : uint64_t
{
    OptimizationCpuFastSilu = UINT64_C(1) << NCNN_MOE_OPT_CPU_FAST_SILU_BIT,
    OptimizationCpuFloat8Bf16Dot = UINT64_C(1) << NCNN_MOE_OPT_CPU_FLOAT8_BF16_DOT_BIT,
    OptimizationCpuFloat8SimdQuantize = UINT64_C(1) << NCNN_MOE_OPT_CPU_FLOAT8_SIMD_QUANTIZE_BIT,
    OptimizationCpuFloat8FusedProjections = UINT64_C(1) << NCNN_MOE_OPT_CPU_FLOAT8_FUSED_PROJECTIONS_BIT,
    OptimizationCpuBfloat16Batched = UINT64_C(1) << NCNN_MOE_OPT_CPU_BFLOAT16_BATCHED_BIT,
    OptimizationCpuBf16DirectAttention = UINT64_C(1) << NCNN_MOE_OPT_CPU_BF16_DIRECT_ATTENTION_BIT,
    OptimizationVulkanBfloat16CoopMatrix = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_BFLOAT16_COOP_MATRIX_BIT,
    OptimizationVulkanAttention = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_ATTENTION_BIT,
    OptimizationVulkanAttentionBatch = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_ATTENTION_BATCH_BIT,
    OptimizationVulkanDeviceRope = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_DEVICE_ROPE_BIT,
    OptimizationVulkanDecodeSdpa = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_DECODE_SDPA_BIT,
    OptimizationVulkanQkvRing = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_QKV_RING_BIT,
    OptimizationVulkanRouteAggregation = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_ROUTE_AGGREGATION_BIT,
    OptimizationVulkanLatentCompressor = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_LATENT_COMPRESSOR_BIT,
    OptimizationVulkanCommandGraph = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_COMMAND_GRAPH_BIT,
    OptimizationCpuLatentVectorSoftmax = UINT64_C(1) << NCNN_MOE_OPT_CPU_LATENT_VECTOR_SOFTMAX_BIT,
    OptimizationVulkanLatentInputRmsNorm = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_LATENT_INPUT_RMS_NORM_BIT,
    OptimizationVulkanExpertGpuPriority = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_EXPERT_GPU_PRIORITY_BIT,
    OptimizationCpuMxfp4Q8 = UINT64_C(1) << NCNN_MOE_OPT_CPU_MXFP4_Q8_BIT,
    OptimizationCpuFlashAttention = UINT64_C(1) << NCNN_MOE_OPT_CPU_FLASH_ATTENTION_BIT,
    OptimizationCpuSplitKvAttention = UINT64_C(1) << NCNN_MOE_OPT_CPU_SPLIT_KV_ATTENTION_BIT,
    OptimizationVulkanIndexedExperts = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_INDEXED_EXPERTS_BIT,
    OptimizationVulkanQnK = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_QNK_BIT,
    OptimizationVulkanMxfp4RowTile = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_MXFP4_ROW_TILE_BIT,
    // decode quantized dense projections to f16 for cm2 prefill
    OptimizationVulkanDenseDecodeF16 = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_DENSE_DECODE_BIT,
    OptimizationVulkanSharedExpertOverlap = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_SHARED_EXPERT_OVERLAP_BIT,
    // Internal execution bit; callers enable CPU packed weights by setting
    // OptimizationCpuPackedWeights in LoadOption::optimization_flags.
    OptimizationCpuPackedWeights = UINT64_C(1) << NCNN_MOE_OPT_CPU_PACKED_WEIGHTS_BIT,
    // FP16 flash QK/PV dots, on by default; clear the bit for exact FP32 dots.
    OptimizationCpuFlashAttentionF16 = UINT64_C(1) << NCNN_MOE_OPT_CPU_FLASH_ATTENTION_F16_BIT,
    // Optional: quantize float32 activations and use int8 dot products for
    // every native QnK format (Q8_0 activation for the 32-value formats and
    // NVFP4, Q8_K activation for the native 256-value K-quants). Off by
    // default because activation quantization changes results; enable with
    // NCNN_MOE_Q8_ACTIVATION=1 or by setting this bit. Under the default flags
    // every QnK projection keeps the exact FP32 activation path.
    OptimizationCpuInt8Activation = UINT64_C(1) << NCNN_MOE_OPT_CPU_INT8_ACTIVATION_BIT,
    // Bind single-row resident dense FFN intermediates in one graph allocation.
    OptimizationVulkanPackedFfn = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_PACKED_FFN_BIT,
    // Reuse fixed intermediates across a resident dense chain on one queue.
    OptimizationVulkanPackedSubmission = UINT64_C(1) << NCNN_MOE_OPT_VULKAN_PACKED_SUBMISSION_BIT,
};

static const uint64_t OptimizationDefaultFlags = OptimizationCpuFastSilu
                                                 | OptimizationCpuFloat8Bf16Dot
                                                 | OptimizationCpuFloat8SimdQuantize
                                                 | OptimizationCpuFloat8FusedProjections
                                                 | OptimizationCpuBfloat16Batched
                                                 | OptimizationCpuBf16DirectAttention
                                                 | OptimizationCpuFlashAttention
                                                 | OptimizationCpuSplitKvAttention
                                                 | OptimizationCpuFlashAttentionF16
                                                 | OptimizationCpuMxfp4Q8
                                                 | OptimizationCpuInt8Activation
                                                 | OptimizationVulkanBfloat16CoopMatrix
                                                 | OptimizationVulkanAttention
                                                 | OptimizationVulkanAttentionBatch
                                                 | OptimizationVulkanDeviceRope
                                                 | OptimizationVulkanDecodeSdpa
                                                 | OptimizationVulkanQkvRing
                                                 | OptimizationVulkanRouteAggregation
                                                 | OptimizationVulkanLatentCompressor
                                                 | OptimizationVulkanCommandGraph
                                                 | OptimizationCpuLatentVectorSoftmax
                                                 | OptimizationVulkanLatentInputRmsNorm
                                                 | OptimizationVulkanExpertGpuPriority
                                                 | OptimizationVulkanIndexedExperts
                                                 | OptimizationVulkanQnK
                                                 | OptimizationVulkanMxfp4RowTile
                                                 | OptimizationVulkanSharedExpertOverlap
                                                 | OptimizationVulkanDenseDecodeF16;

static const uint64_t OptimizationOptionalFlags = OptimizationCpuPackedWeights | OptimizationVulkanPackedFfn
                                                  | OptimizationVulkanPackedSubmission;
static const uint64_t OptimizationAllFlags = OptimizationDefaultFlags | OptimizationOptionalFlags;
static_assert((OptimizationDefaultFlags & OptimizationOptionalFlags) == 0,
              "default and optional flags must not overlap");

// Expert storage residency policy.
enum class ExpertMemoryMode
{
    Auto,
    Eager,
    OnDemand
};

// Expert file read strategy.
enum class ExpertIoMode
{
    Auto,
    Mmap,
    Direct,
    Buffered
};

// User-supplied model loading options; zero/Auto defer decisions to Runtime.
struct LoadOption
{
    LoadOption()
        : hybrid_mode(HybridMode::Auto),
          expert_memory_mode(ExpertMemoryMode::Auto),
          expert_io_mode(ExpertIoMode::Auto),
          host_memory_budget(0),
          expert_cache_size(0),
          expert_gpu_cache_size(0),
          expert_gpu_victim_cache_size(0),
          expert_host_layers(0),
          num_expert_io_threads(0),
          vulkan_device_index(automatic_vulkan_device_index),
          num_concurrent_sessions(1),
          flags(0),
          optimization_flags(OptimizationDefaultFlags)
    {
    }

    HybridMode hybrid_mode;
    ExpertMemoryMode expert_memory_mode;
    ExpertIoMode expert_io_mode;
    uint64_t host_memory_budget;
    uint64_t expert_cache_size;
    uint64_t expert_gpu_cache_size;
    uint64_t expert_gpu_victim_cache_size;
    // Number of leading main layers kept in host CPU storage (0 = automatic).
    uint32_t expert_host_layers;
    uint32_t num_expert_io_threads;
    uint32_t vulkan_device_index;
    uint32_t num_concurrent_sessions;
    std::vector<uint32_t> vulkan_device_indices;
    uint32_t flags;
    uint64_t optimization_flags;
    // Optional companion vision projector (.gguf file or safetensors directory).
    std::string mmproj_path;
};

// load-time placement and capability option
typedef LoadOption Option;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_OPTION_H
