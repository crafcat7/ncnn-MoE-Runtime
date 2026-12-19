#ifndef NCNN_MOE_COMPILEDMODEL_H
#define NCNN_MOE_COMPILEDMODEL_H

#include "layerplan.h"
#include "compiledoperator.h"
#include "graph.h"
#include "memoryplan.h"
#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/types.h"
#include "backends/vulkan/vulkan.h"
#include "backends/vulkan/expert/plan.h"
#include "storage/weightstore.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

class Model;
class ExpertCache;
class ExpertBackend;
class Tokenizer;
class MmEngine;
class GatedResidualLayer_vulkan;
class GpuSegment_vulkan;
class ExpertBank_vulkan;
class GraphResources;

// Runtime settings after hardware/resource Auto values have been resolved;
// policy modes such as ExpertIoMode::Auto retain their adaptive meaning.
struct EffectiveOption
{
    HybridMode hybrid_mode = HybridMode::CpuOnly;
    uint64_t expert_gpu_cache_size = 0;
    uint64_t expert_gpu_victim_cache_size = 0;
    // Main layers below this count execute their routed Experts from host
    // storage on the CPU, so they never enter the GPU Expert cache statistics.
    uint32_t expert_host_layers = 0;
    uint32_t num_expert_io_threads = 0;
    ExpertIoMode expert_io_mode = ExpertIoMode::Auto;
    uint32_t vulkan_device_index = automatic_vulkan_device_index;
    std::vector<uint32_t> vulkan_device_indices;
    uint32_t flags = 0;
    uint64_t optimization_flags = OptimizationDefaultFlags;
    uint32_t num_concurrent_sessions = 1;
};

struct SpeculativeModelPlan
{
    struct LayerNodes
    {
        // Populated with IDs when the speculative graph is built; backend
        // placement and prefetch flags remain owned by the graph nodes.
        LayerId attention = invalid_layer_id;
        LayerId router = invalid_layer_id;
        LayerId expert_dispatch = invalid_layer_id;
        LayerId expert_group = invalid_layer_id;
        LayerId shared_expert_group = invalid_layer_id;
        LayerId combine = invalid_layer_id;
    };

    // Speculative execution is a separate graph region because its layer
    // payloads are not part of the target model's main layer vector.  The
    // graph is still the sole owner of order, backend placement, and
    // prefetch policy for this region.
    Net net;
    std::vector<LayerNodes> layer_nodes;
    std::vector<uint32_t> target_layer_ids;
    TensorHandle mtp_embedding_norm_weight = invalid_tensor_handle;
    TensorHandle mtp_hidden_norm_weight = invalid_tensor_handle;
    TensorHandle mtp_input_projection_weight = invalid_tensor_handle;
    TensorHandle mtp_fc_embedding_weight = invalid_tensor_handle;
    TensorHandle mtp_fc_hidden_weight = invalid_tensor_handle;
    // Gated-residual MTP may bind one fused [e | h_stream] projection instead of
    // the separate embedding/hidden projections.
    TensorHandle mtp_fused_input_projection_weight = invalid_tensor_handle;
    TensorHandle main_projection_weight = invalid_tensor_handle;
    TensorHandle main_norm_weight = invalid_tensor_handle;
    TensorHandle final_norm_weight = invalid_tensor_handle;
    GatedResidualPlan gated_residual_head;
    std::shared_ptr<GatedResidualLayer_vulkan> gated_residual_device_head;
    TensorHandle hyper_head_function = invalid_tensor_handle;
    TensorHandle hyper_head_base = invalid_tensor_handle;
    TensorHandle hyper_head_scale = invalid_tensor_handle;
    TensorHandle markov_embedding_weight = invalid_tensor_handle;
    TensorHandle markov_head_weight = invalid_tensor_handle;
    TensorHandle confidence_weight = invalid_tensor_handle;
    uint32_t block_size = 0;
    uint32_t noise_token_id = 0;
    uint32_t markov_rank = 0;
    SpeculativeModelKind kind = SpeculativeModelKind::None;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return kind != SpeculativeModelKind::None
               && !net.layer_plans.empty()
               && block_size != 0;
    }
};

// Prompt rows reserved by load-time GPU planning (device arenas, resident
// command chains, Expert banks, per-session KV) before a Session exists. The
// public SessionOptions default is zero, which resolves to this value (or 128
// for CPU Gated DeltaNet prefill) inside Session.
static const uint32_t default_prefill_rows = 512;
struct CompiledModel
{
    MoeModelDescriptor descriptor;
    // Maximum attention window across layers.
    uint32_t max_context = 0;
    Net net;
    ModelMemoryPlan memory_plan;
    std::shared_ptr<GraphResources> graph_resources;
    uint64_t released_dense_host_size = 0;
    WeightStore weights;
    CompiledOperatorTable operators;
    TensorHandle token_embedding = invalid_tensor_handle;
    TensorHandle final_norm_weight = invalid_tensor_handle;
    TensorHandle final_norm_bias = invalid_tensor_handle;
    TensorHandle lm_head_weight = invalid_tensor_handle;
    TensorHandle lm_head_bias = invalid_tensor_handle;
    TensorHandle hyper_head_function = invalid_tensor_handle;
    TensorHandle hyper_head_base = invalid_tensor_handle;
    TensorHandle hyper_head_scale = invalid_tensor_handle;
    GatedResidualPlan gated_residual_head;
    std::shared_ptr<GatedResidualLayer_vulkan> gated_residual_device_head;
    bool gated_residual_chain = false;
    // Prepared from operator capabilities and the graph's device placement.
    // Entries share the main graph's layer-plan indices.
    std::vector<std::shared_ptr<GpuSegment_vulkan>> gpu_segments;
    std::shared_ptr<GpuSegment_vulkan> gpu_head;
    // Nonzero only for an admitted resident chain. Dense and routed FFNs
    // share the same recording budget and submission lifetime plan.
    uint32_t resident_submission_rows = 0;
    NCNN_MOE_NODISCARD uint32_t submission_rows() const noexcept;
    // Full-resident selection is model-wide. Metadata is published before
    // arena planning; executable banks are published only after all uploads.
    std::vector<ExpertBankPlan_vulkan> gpu_expert_bank_plans;
    std::vector<std::shared_ptr<ExpertBank_vulkan>> gpu_expert_banks;
    // Prefix of layers whose routed FFNs are banked. Zero disables the chain;
    // layers at or after this limit stream through the ExpertCache.
    uint32_t resident_bank_layers = 0;
    uint64_t gpu_expert_bank_size = 0;
    SpeculativeModelPlan speculative;
    std::shared_ptr<ExpertCache> expert_cache;
    std::shared_ptr<ExpertBackend> expert_backend;
    std::shared_ptr<const Tokenizer> tokenizer;
    std::shared_ptr<MmEngine> mm;
    VulkanRuntimePtr vulkan_runtime;
    EffectiveOption opt;
};

// Internal access to the compiled representation hidden by Model.
NCNN_MOE_NODISCARD const CompiledModel& model_compiled(const Model& model) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_COMPILEDMODEL_H
