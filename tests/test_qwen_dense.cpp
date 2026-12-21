#include "models/modeladapter_qwen3_5.h"
#include "models/modeladapter.h"
#include "kernels/ops.h"
#include "kernels/qnk.h"
#include "graph/compiledmodel.h"
#include "graph/compiler.h"
#include "engine/executor.h"
#include "engine/expert.h"
#include "engine/expertbackend.h"
#include "engine/memorysnapshot.h"
#include "engine/graphresources.h"
#include "engine/sessionstate.h"
#if NCNN_MOE_WITH_VULKAN
#include "backends/vulkan/core/context.h"
#include "backends/vulkan/layer/attention_vulkan.h"
#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/net/workspaceplan.h"
#endif
#include "backends/vulkan/expert/backend.h"
#include "backends/vulkan/net/model.h"
#include "backends/vulkan/net/memory.h"
#include "backends/vulkan/linear/qnk.h"
#include "backends/vulkan/vulkan.h"
#include "ncnn/moe/compat.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/session.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <unordered_set>
#include <vector>

namespace ncnn {
namespace moe {

static void check(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

static void check_logits(const std::vector<float>& actual, const std::vector<float>& expected,
                         const std::string& context, bool vulkan = true)
{
    check(actual.size() == expected.size(), context + " logits size mismatch");
    float maximum = 0.0f;
    for (float value : expected)
        maximum = std::max(maximum, std::abs(value));
    // CPU stores KV in BF16 while Vulkan retains FP32 values. Bound error by
    // the logit vector scale to allow rounding without magnifying cancellation.
    const float tolerance = vulkan ? 1e-3f + 5e-3f * maximum : 1e-6f + 1e-5f * maximum;
    for (size_t index = 0; index < actual.size(); ++index)
    {
        const float error = std::abs(actual[index] - expected[index]);
        if (!(error < tolerance))
        {
            std::ostringstream message;
            message << context << " index=" << index << " actual=" << actual[index]
                    << " expected=" << expected[index] << " absolute_error=" << error
                    << " tolerance=" << tolerance;
            throw std::runtime_error(message.str());
        }
    }
}

static std::string dense_config(bool tied)
{
    return std::string(R"({"model_type":"qwen3_5","text_config":{
        "model_type":"qwen3_5_text","vocab_size":8,"hidden_size":4,
        "intermediate_size":8,"num_hidden_layers":2,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":2,
        "linear_num_key_heads":1,"linear_num_value_heads":1,
        "linear_key_head_dim":2,"linear_value_head_dim":2,"linear_conv_kernel_dim":2,
        "max_position_embeddings":32,"rms_norm_eps":0.000001,
        "rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":1.0},
        "layer_types":["linear_attention","full_attention"],"hidden_act":"silu",
        "dtype":"bfloat16","mamba_ssm_dtype":"float32",
        "attention_bias":false,"attn_output_gate":true,"tie_word_embeddings":)")
           + (tied ? "true" : "false") + "}}";
}

static void check_budget_admission(const MoeModelDescriptor& descriptor, const WeightMapping& mapping,
                                   uint32_t device_index)
{
    for (uint64_t budget : {UINT64_C(0), UINT64_C(1)})
    {
        CompilerOption opt;
        opt.flags = BackendCpuExecution | BackendVulkanDense | BackendVulkanAttention;
        opt.device_index = device_index;
        opt.gpu_heap_budget = budget;
        opt.vulkan_runtime = create_vulkan_runtime();
        CompiledModel model;
        auto compiled = compile_model(descriptor, mapping, model, HybridMode::HybridExperts, opt);
        if (budget == 0)
        {
            check(static_cast<bool>(compiled), compiled ? "" : compiled.error().message);
            check(model.net.head_backend == ExecutionBackend::Vulkan
                      || std::any_of(model.net.layer_plans.begin(), model.net.layer_plans.end(), [](const CompiledLayerPlan& layer) {
                             return layer.attention_backend == ExecutionBackend::Vulkan || layer.dense_backend == ExecutionBackend::Vulkan;
                         }),
                  "automatic live-heap planning did not place supported dense work on Vulkan");
            continue;
        }
        check(!compiled, "required Vulkan attention was admitted without a GPU budget");
        check(compiled.error().code == ErrorCode::InvalidArgument,
              "insufficient Vulkan attention budget did not produce an explicit admission error");
    }
}

struct DenseTestDimensions
{
    uint32_t hidden = 4;
    uint32_t intermediate = 8;
    uint32_t experts = 0;
    uint32_t vocabulary = 8;
    uint32_t full_head_dimension = 2;
    uint32_t linear_head_dimension = 2;
    uint32_t linear_value_heads = 1;
};

static void write_weights(const FilePath& root, bool tied, bool missing_down, bool quantized = false,
                          const DenseTestDimensions* dimensions = nullptr, DType packed_dtype = DType::Q4K)
{
    DenseTestDimensions defaults;
    if (quantized)
        defaults.hidden = defaults.intermediate = 256;
    const DenseTestDimensions& dims = dimensions ? *dimensions : defaults;
    const uint32_t hidden = dims.hidden;
    const uint32_t intermediate = dims.intermediate;
    const uint32_t linear_key_size = dims.linear_head_dimension;
    const uint32_t linear_value_size = dims.linear_head_dimension * dims.linear_value_heads;
    using Tensor = std::pair<std::string, std::vector<uint32_t>>;
    std::vector<Tensor> tensors = {
        {"model.language_model.embed_tokens.weight", {dims.vocabulary, hidden}},
        {"model.language_model.norm.weight", {hidden}},
    };
    if (!tied)
        tensors.push_back({"lm_head.weight", {dims.vocabulary, hidden}});
    for (uint32_t layer_id = 0; layer_id < 2; ++layer_id)
    {
        const std::string prefix = "model.language_model.layers." + std::to_string(layer_id) + ".";
        tensors.push_back({prefix + "input_layernorm.weight", {hidden}});
        tensors.push_back({prefix + "post_attention_layernorm.weight", {hidden}});
        const std::string ffn = prefix + (dims.experts ? "mlp.shared_expert." : "mlp.");
        tensors.push_back({ffn + "gate_proj.weight", {intermediate, hidden}});
        tensors.push_back({ffn + "up_proj.weight", {intermediate, hidden}});
        if (!missing_down || layer_id != 0)
            tensors.push_back({ffn + "down_proj.weight", {hidden, intermediate}});
        if (dims.experts)
        {
            tensors.push_back({prefix + "mlp.shared_expert_gate.weight", {1, hidden}});
            tensors.push_back({prefix + "mlp.gate.weight", {dims.experts, hidden}});
            tensors.push_back({prefix + "mlp.experts.gate_up_proj", {dims.experts, 2 * intermediate, hidden}});
            tensors.push_back({prefix + "mlp.experts.down_proj", {dims.experts, hidden, intermediate}});
        }
        const std::vector<Tensor> attention = layer_id == 0
                                                  ? std::vector<Tensor>{
                                                        {"linear_attn.in_proj_qkv.weight", {linear_key_size * 2 + linear_value_size, hidden}},
                                                        {"linear_attn.in_proj_z.weight", {linear_value_size, hidden}},
                                                        {"linear_attn.in_proj_b.weight", {dims.linear_value_heads, hidden}},
                                                        {"linear_attn.in_proj_a.weight", {dims.linear_value_heads, hidden}},
                                                        {"linear_attn.conv1d.weight", {linear_key_size * 2 + linear_value_size, 1, 2}},
                                                        {"linear_attn.dt_bias", {dims.linear_value_heads}},
                                                        {"linear_attn.A_log", {dims.linear_value_heads}},
                                                        {"linear_attn.norm.weight", {dims.linear_head_dimension}},
                                                        {"linear_attn.out_proj.weight", {hidden, linear_value_size}},
                                                    }
                                                  : std::vector<Tensor>{
                                                        {"self_attn.q_proj.weight", {dims.full_head_dimension * 4, hidden}},
                                                        {"self_attn.k_proj.weight", {dims.full_head_dimension, hidden}},
                                                        {"self_attn.v_proj.weight", {dims.full_head_dimension, hidden}},
                                                        {"self_attn.o_proj.weight", {hidden, dims.full_head_dimension * 2}},
                                                        {"self_attn.q_norm.weight", {dims.full_head_dimension}},
                                                        {"self_attn.k_norm.weight", {dims.full_head_dimension}},
                                                    };
        for (const auto& item : attention)
            tensors.push_back({prefix + item.first, item.second});
    }
    std::ostringstream header;
    std::vector<uint8_t> data;
    header << '{';
    for (size_t index = 0; index < tensors.size(); ++index)
    {
        const auto& item = tensors[index];
        size_t elements = 1;
        if (index != 0)
            header << ',';
        const bool packed = quantized && item.first.find(".mlp.") != std::string::npos;
        if (packed)
        {
            const DType dtype = (packed_dtype == DType::Q4K && item.first.find("down_proj") != std::string::npos)
                                    ? DType::Q6K
                                    : packed_dtype;
            const size_t bytes = qnk_storage_bytes(dtype, item.second[0], item.second[1]);
            const size_t begin = data.size();
            data.insert(data.end(), bytes, 0);
            header << '"' << item.first << R"(":{"dtype":"U8","shape":[)" << bytes
                   << "],\"data_offsets\":[" << begin << ',' << data.size() << "]}";
            continue;
        }
        header << '"' << item.first << R"(":{"dtype":"BF16","shape":[)";
        for (size_t axis = 0; axis < item.second.size(); ++axis)
        {
            if (axis != 0)
                header << ',';
            header << item.second[axis];
            elements *= item.second[axis];
        }
        const size_t begin = data.size();
        // Distinct rows expose projection permutations and stale activations.
        // DeltaNet's gated norm uses weight directly; the other norms add one.
        const bool norm = item.first.find("norm.weight") != std::string::npos;
        const bool delta_norm = item.first.find("linear_attn.norm.weight") != std::string::npos;
        for (size_t element = 0; element < elements; ++element)
        {
            const int pattern = static_cast<int>((element * 7 + index * 3 + element / hidden) % 19) - 9;
            const float matrix_scale = dimensions ? 0.00390625f : 0.015625f;
            const float value = (delta_norm ? 1.0f : 0.0f) + static_cast<float>(pattern) * (norm ? 0.0078125f : matrix_scale);
            const uint16_t bits = float_to_bfloat16(value);
            data.push_back(static_cast<uint8_t>(bits));
            data.push_back(static_cast<uint8_t>(bits >> 8));
        }
        header << "],\"data_offsets\":[" << begin << ',' << data.size() << "]}";
    }
    header << '}';
    std::string json = header.str();
    json.append((8 - json.size() % 8) % 8, ' ');
    const uint64_t header_size = json.size();
    std::ofstream output = fs_open_ofstream(root / "model.safetensors", std::ios::binary);
    output.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
    output.write(json.data(), static_cast<std::streamsize>(json.size()));
    output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    check(static_cast<bool>(output), "cannot write dense test weights");
}

struct DenseBudgetTrace
{
    std::vector<float> prefill;
    std::vector<float> decode;
    VulkanStatistics counters;
    uint64_t gated_delta_state_bytes = 0;
};

static DenseBudgetTrace execute_budget_model(const CompiledModel& model)
{
    SessionState state;
    SessionStatistics statistics;
    const VulkanStatistics before = get_vulkan_statistics(model.vulkan_runtime);
    const std::vector<int32_t> ids = {1, 2};
    auto prefill = forward_model(model, ids, statistics, state, 0, LogitsOutput::Last);
    check(static_cast<bool>(prefill), prefill ? "" : prefill.error().message);
    DenseBudgetTrace trace;
    trace.prefill.assign(state.logits.row(0), state.logits.row(0) + state.logits.columns());
    const std::vector<int32_t> next = {3};
    auto decode = forward_model(model, next, statistics, state, ids.size(), LogitsOutput::Last);
    check(static_cast<bool>(decode), decode ? "" : decode.error().message);
    trace.decode.assign(state.logits.row(0), state.logits.row(0) + state.logits.columns());
    const VulkanStatistics after = get_vulkan_statistics(model.vulkan_runtime);
    trace.counters.dispatches = after.dispatches - before.dispatches;
    trace.counters.compute_submissions = after.compute_submissions - before.compute_submissions;
    trace.counters.attention_blocks = after.attention_blocks - before.attention_blocks;
    trace.counters.recurrent_fusions = after.recurrent_fusions - before.recurrent_fusions;
    trace.counters.attention_cpu_fallbacks = after.attention_cpu_fallbacks - before.attention_cpu_fallbacks;
    for (size_t index = 0; index < state.layers.size(); ++index)
        if (model.net.layer_plans[index].attention.kind == AttentionKind::GatedDeltaNet)
            trace.gated_delta_state_bytes += state.layers[index].device_allocated_size;
    if (model.descriptor.expert_count)
        check(statistics.expert_assignments && statistics.expert_gpu_routes == statistics.expert_assignments,
              "resident budget fixture did not execute its routes on Vulkan");
    else
        check(statistics.expert_assignments == 0 && statistics.expert_batches == 0,
              "budgeted dense execution recorded expert routes");
    return trace;
}

static void check_budget_trace(const DenseBudgetTrace& actual, const DenseBudgetTrace& expected,
                               const std::string& context)
{
    check_logits(actual.prefill, expected.prefill, context + " prefill");
    check_logits(actual.decode, expected.decode, context + " decode");
}

static size_t resident_ffn_projections(const CompiledModel& model)
{
    size_t count = 0;
    for (const CompiledLayerPlan& layer : model.net.layer_plans)
        for (TensorHandle handle : {layer.dense_ffn.gate_weight, layer.dense_ffn.up_weight, layer.dense_ffn.down_weight})
            if (model.operators.at_weight(handle).bfloat16 || model.operators.at_weight(handle).command_graph_linear)
                ++count;
    return count;
}

static ModelPackage write_dense_fixture(const FilePath& root, const DenseTestDimensions& dims)
{
    fs_create_directories(root);
    ModelPackage package;
    package.root = root;
    package.manifest.model_type = dims.experts ? "qwen3_5_moe" : "qwen3_5";
    std::ostringstream config;
    config << R"({"model_type":")" << package.manifest.model_type << R"(","text_config":{"model_type":")"
           << package.manifest.model_type << R"(_text","vocab_size":)" << dims.vocabulary << R"(,"hidden_size":)" << dims.hidden;
    if (dims.experts)
        config << R"(,"mtp_num_hidden_layers":1,"mtp_use_dedicated_embeddings":false,"num_experts":)"
               << dims.experts << R"(,"num_experts_per_tok":2,"moe_intermediate_size":)"
               << dims.intermediate << R"(,"shared_expert_intermediate_size":)" << dims.intermediate;
    else
        config << R"(,"intermediate_size":)" << dims.intermediate;
    config << R"(,"num_hidden_layers":2,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":)"
           << dims.full_head_dimension
           << R"(,"linear_num_key_heads":1,"linear_num_value_heads":)" << dims.linear_value_heads
           << R"(,"linear_key_head_dim":)" << dims.linear_head_dimension
           << R"(,"linear_value_head_dim":)" << dims.linear_head_dimension << R"(,"linear_conv_kernel_dim":2,
        "max_position_embeddings":32,"rms_norm_eps":0.000001,
        "rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":1.0},
        "layer_types":["linear_attention","full_attention"],"hidden_act":"silu",
        "dtype":"bfloat16","mamba_ssm_dtype":"float32",
        "attention_bias":false,"attn_output_gate":true,"tie_word_embeddings":false}})";
    package.manifest.raw_json = config.str();
    {
        std::ofstream cfg = fs_open_ofstream(root / "config.json");
        cfg << package.manifest.raw_json;
    }
    write_weights(root, false, false, false, &dims);
    return package;
}

#if NCNN_MOE_WITH_VULKAN
static void test_expert_bank_budget(const FilePath& root, const GpuInfo& gpu)
{
    if (!gpu.compute_queue_count || !gpu.heap_available)
        return;
    // The packed BF16 streaming kernel requires a 32-lane subgroup.
    if (!supports_subgroup_32(ncnn::get_gpu_device(gpu.device_index)->info, 32))
    {
        std::cout << "SKIP BF16 Expert bank transition on " << gpu.device_name << " (requires subgroup size 32)\n";
        return;
    }
    DenseTestDimensions dims;
    dims.hidden = dims.intermediate = 256;
    dims.experts = 4;
    dims.full_head_dimension = dims.linear_head_dimension = 4;
    dims.linear_value_heads = 3;
    write_dense_fixture(root, dims);
    Runtime runtime;
    Option opt;
    opt.hybrid_mode = HybridMode::HybridExperts;
    opt.vulkan_device_index = gpu.device_index;
    opt.vulkan_device_indices = {gpu.device_index};
    DenseBudgetTrace expected;
    uint64_t bank = 0, tail = 0;
    {
        Model loaded;
        const int status = runtime.load_model(root.c_str(), &loaded, opt);
        check(!status, status ? runtime.last_error() : "");
        const auto& model = model_compiled(loaded);
        check(model.resident_bank_layers == 2 && model.gpu_expert_bank_size && !model.expert_backend,
              "automatic Expert budget did not admit both banks");
        bank = model.gpu_expert_bank_size / 2;
        tail = gpu_expert_layer_reserve(model, model.net.layer_plans.back());
        check(tail && tail < bank, "expected a smaller active set than the full bank");
        expected = execute_budget_model(model);
    }
    for (uint64_t budget : {2 * bank, bank + tail, bank + tail - 1})
    {
        opt.expert_gpu_cache_size = budget;
        Model loaded;
        const int status = runtime.load_model(root.c_str(), &loaded, opt);
        check(!status, status ? runtime.last_error() : "");
        const auto& model = model_compiled(loaded);
        if (budget == 2 * bank)
        {
            check(model.resident_bank_layers == 2 && model.gpu_expert_bank_size == budget && !model.expert_backend,
                  "an exact explicit bank budget was clipped to the file payload");
            continue;
        }
        const bool partial = budget == bank + tail;
        check(model.resident_bank_layers == (partial ? 1u : 0u) && model.gpu_expert_bank_size == (partial ? bank : 0),
              "resident prefix did not respect the streaming working set");
        check(model.expert_backend && model.opt.expert_gpu_cache_size == budget - model.gpu_expert_bank_size,
              "resident banks and streaming cache did not share the explicit quota");
        check(model.memory_plan.gpu_devices.front().expert_cache_reserve == model.opt.expert_gpu_cache_size,
              "graph lost the streaming tail reservation");
        check_budget_trace(execute_budget_model(model), expected, "Expert bank admission");
    }
    std::cout << "Expert bank transition on " << gpu.device_name << " bank=" << bank << " tail=" << tail << '\n';
}
#endif

static bool test_partial_gpu_budget(const FilePath& root, const GpuInfo& gpu)
{
    const uint32_t device_index = gpu.device_index;
    const std::string device = "device=" + std::to_string(device_index) + " (" + gpu.device_name + ")";
    if (gpu.compute_queue_count == 0 || gpu.heap_available == 0)
    {
        std::cout << "SKIP dense GPU budget " << device << ": no compute queue or available Vulkan heap\n";
        return false;
    }
    DenseTestDimensions dims;
    dims.hidden = 256;
    dims.intermediate = 1024;
    dims.vocabulary = 65536;
    dims.full_head_dimension = 4;
    dims.linear_head_dimension = 4;
    dims.linear_value_heads = 3;
    const ModelPackage package = write_dense_fixture(root, dims);
    Qwen3_5MoeModelAdapter adapter;
    auto descriptor = adapter.parse_model(package);
    check(static_cast<bool>(descriptor), descriptor ? "" : descriptor.error().message);
    auto mapping = adapter.map_weights(package, descriptor.value());
    check(static_cast<bool>(mapping), mapping ? "" : mapping.error().message);
    CompilerOption cpu_opt;
    cpu_opt.flags = BackendCpuExecution;
    CompiledModel cpu;
    auto status = compile_model(descriptor.value(), mapping.value(), cpu, HybridMode::CpuOnly, cpu_opt);
    check(static_cast<bool>(status), status ? "" : status.error().message);
    const DenseBudgetTrace expected = execute_budget_model(cpu);
    cpu.vulkan_runtime = create_vulkan_runtime();
    constexpr uint64_t alignment = 256;
    TensorData oversized_head;
    oversized_head.dtype = DType::Float32;
    oversized_head.shape = {248320, 5120};
    check(dense_weight_size(cpu, oversized_head, alignment, device_index) == 0,
          "FP32 head exceeding Vulkan's single-buffer range was admitted");
    TensorData biased_projection;
    biased_projection.dtype = DType::BFloat16;
    biased_projection.shape = {4, 6};
    const uint64_t bias_free_storage = dense_weight_size(cpu, biased_projection, alignment, device_index);
    check(bias_free_storage > 0
              && dense_weight_size(cpu, biased_projection, alignment, device_index, true) > bias_free_storage,
          "generic FP32 projection budget omitted its bias allocation");
    const uint64_t projection_storage = dense_weight_size(cpu, cpu.weights.at(cpu.net.layer_plans.front().dense_ffn.gate_weight),
                                                          alignment, device_index);
    if (projection_storage == 0)
    {
        std::cout << "SKIP dense GPU budget " << device << ": no supported FFN projection\n";
        return false;
    }
    // A supported GPU group must report an insufficient budget. It cannot
    // conceal the failure by publishing a partial GPU group and running CPU.
    for (uint64_t budget : {UINT64_C(1), projection_storage + projection_storage / 2})
    {
        CompilerOption opt;
        opt.flags = BackendCpuExecution | BackendVulkanDense;
        opt.device_index = device_index;
        opt.gpu_heap_budget = budget;
        opt.vulkan_runtime = create_vulkan_runtime();
        CompiledModel model;
        const auto compiled = compile_model(descriptor.value(), mapping.value(), model, HybridMode::HybridExperts, opt);
        check(!compiled && compiled.error().code == ErrorCode::InvalidArgument,
              "insufficient dense GPU capacity silently selected CPU or partial projection execution");
        check(compiled.error().message.find("Vulkan resource plan cannot allocate") != std::string::npos,
              "dense GPU admission failure did not identify the failed resource plan");
    }
    check_budget_trace(execute_budget_model(cpu), expected, device + " CPU after rejected GPU admission");

    uint64_t attention_storage = 0;
    for (const CompiledLayerPlan& layer : cpu.net.layer_plans)
        attention_storage += attn_vk_size(cpu, layer, alignment, device_index);
    const uint64_t head_storage = dense_weight_size(cpu, cpu.weights.at(cpu.lm_head_weight), alignment, device_index);
    if (gpu.heap_available < attention_storage + head_storage + projection_storage * 6)
    {
        std::cout << "SKIP complete dense GPU budget " << device << ": fixture exceeds available heap\n";
        return true;
    }
    CompilerOption full;
    full.flags = BackendCpuExecution | BackendVulkanDense | BackendVulkanAttention;
    full.device_index = device_index;
    full.vulkan_runtime = create_vulkan_runtime();
    CompiledModel model;
    const auto compiled = compile_model(descriptor.value(), mapping.value(), model, HybridMode::HybridExperts, full);
    check(static_cast<bool>(compiled), compiled ? "" : compiled.error().message);
    for (const CompiledLayerPlan& layer : model.net.layer_plans)
        check(support_vulkan_ffn(model.operators, layer.dense_ffn),
              "sufficient dense GPU capacity did not prepare a complete FFN operator");
    if (head_storage != 0)
    {
        const CompiledOperator& head = model.operators.at_weight(model.lm_head_weight);
        check(head.bfloat16 || head.command_graph_linear || head.qnk || head.float8,
              "a supported LM head was left on CPU with available GPU capacity");
    }
    const DenseBudgetTrace actual = execute_budget_model(model);
    check_budget_trace(actual, expected, device + " complete GPU placement");
    check(actual.counters.dispatches > 0 && actual.counters.compute_submissions > 0,
          "admitted dense operators did not execute on GPU");
    check(actual.counters.attention_cpu_fallbacks == 0,
          "a selected GPU attention operator retried through CPU");
    check(dense_pending_size(model, device_index) >= actual.gated_delta_state_bytes,
          "published resource plan omitted allocated GatedDelta state");
    check(model.released_dense_host_size > 0,
          "resident dense GPU operators retained all host payloads");
    std::cout << "Dense GPU budget " << device << ": insufficient capacity errors; supported FFN groups=2/2"
              << " dispatches=" << actual.counters.dispatches
              << " submissions=" << actual.counters.compute_submissions << '\n';
    return true;
}

enum class DenseCacheFault
{
    Demand,
    Execution,
    Commit,
    Publication
};

class FailingDenseBackend final : public ExpertBackend
{
public:
    explicit FailingDenseBackend(DenseCacheFault fault)
        : fault(fault)
    {
    }

    void admit(const ExpertDemandRequest&) override
    {
    }

    bool prepare_demand(const ExpertDemandRequest& request, std::shared_ptr<const void>& pin) override
    {
        ++demands;
        pin.reset();
        if (fault == DenseCacheFault::Demand)
            return false;
        prepared.insert(std::string(request.key));
        pin = std::make_shared<int>(1);
        return true;
    }

    class Submission final : public ExpertSubmission
    {
    public:
        Submission(FailingDenseBackend& owner, Span<const ExpertRequest> requests)
            : owner(owner)
        {
            for (const auto& request : requests)
            {
                const bool resident = owner.prepared.find(std::string(request.key)) != owner.prepared.end();
                reserved.push_back(resident ? ExpertStatus::Executed : ExpertStatus::NotResident);
                if (resident)
                    ++owner.resident_reservations;
            }
        }

        Span<const ExpertStatus> reservations() const noexcept override
        {
            return reserved;
        }

        std::vector<ExpertStatus> wait() override
        {
            ++owner.waits;
            auto result = reserved;
            if (owner.fault == DenseCacheFault::Execution)
                for (auto& item : result)
                    if (item == ExpertStatus::Executed)
                        item = ExpertStatus::Failed;
            return result;
        }

        bool commit() override
        {
            ++owner.commits;
            // Publication deliberately violates the contract: success without
            // an output must be detected before the executor consumes it.
            return owner.fault == DenseCacheFault::Publication;
        }

        void abort() noexcept override
        {
            if (!aborted)
                ++owner.aborts;
            aborted = true;
        }

    private:
        FailingDenseBackend& owner;
        std::vector<ExpertStatus> reserved;
        bool aborted = false;
    };

    std::unique_ptr<ExpertSubmission> submit_batch(Span<const ExpertRequest> requests) override
    {
        ++submissions;
        return std::unique_ptr<Submission>(new Submission(*this, requests));
    }

    void wait_for_background_work() override
    {
    }
    ExpertBackendStatistics statistics() const override
    { return {}; }

    uint64_t demands = 0;
    uint64_t submissions = 0;
    uint64_t resident_reservations = 0;
    uint64_t waits = 0;
    uint64_t commits = 0;
    uint64_t aborts = 0;

private:
    DenseCacheFault fault;
    std::unordered_set<std::string> prepared;
};

static void check_dynamic_dense_plan(const CompiledModel& model, uint64_t entry_size, bool require_backend)
{
    check(!require_backend || model.expert_backend, "runtime did not create the dense FFN GPU cache");
    check(resident_ffn_projections(model) == 0, "dynamic FFN retained static Vulkan projections");
    std::unordered_set<std::string> keys;
    for (const CompiledLayerPlan& layer : model.net.layer_plans)
    {
        const ExpertPlan& ffn = layer.dense_ffn;
        check(ffn.use_gpu_cache && !ffn.cache_key.empty() && ffn.weight_size == entry_size,
              "dense FFN was not compiled as a budgeted cache entry");
        check(ffn.residency_group == layer.layer_id && keys.emplace(ffn.cache_key.data(), ffn.cache_key.size()).second,
              "dense cache key or residency group is not unique to its layer");
        for (TensorHandle handle : {ffn.gate_weight, ffn.up_weight, ffn.down_weight})
            check(!model.weights.at(handle).bfloat16_values().empty(),
                  "dynamic FFN lost the host weights needed after GPU eviction");
    }
    check(keys.size() == 2, "dynamic fixture does not contain two distinct dense cache entries");
}

static void check_dynamic_cache_batch(const CompiledModel& cpu, const CompiledModel& model, uint64_t capacity,
                                      const std::string& context)
{
    std::array<SessionState, 2> cpu_states;
    std::array<SessionState, 2> gpu_states;
    std::array<SessionStatistics, 2> cpu_statistics;
    std::array<SessionStatistics, 2> gpu_statistics;
    const std::array<std::array<int32_t, 2>, 2> prefixes = {{{1, 2}, {2, 1}}};
    std::array<std::vector<float>, 2> expected;
    std::array<std::vector<float>, 2> actual;
    std::array<DecodeBatchEntry, 2> entries;
    for (size_t index = 0; index < entries.size(); ++index)
    {
        auto cpu_prefill = forward_model(cpu, prefixes[index], cpu_statistics[index], cpu_states[index], 0, LogitsOutput::Last);
        auto gpu_prefill = forward_model(model, prefixes[index], gpu_statistics[index], gpu_states[index], 0, LogitsOutput::Last);
        check(cpu_prefill && gpu_prefill, "dynamic batch fixture prefill failed");
        check_logits(std::vector<float>(gpu_states[index].logits.row(0), gpu_states[index].logits.row(0) + gpu_states[index].logits.columns()),
                     std::vector<float>(cpu_states[index].logits.row(0), cpu_states[index].logits.row(0) + cpu_states[index].logits.columns()),
                     context + " batch prefill session=" + std::to_string(index));
        const std::array<int32_t, 1> next = {static_cast<int32_t>(index + 3)};
        auto cpu_decode = forward_model(cpu, next, cpu_statistics[index], cpu_states[index], 2, LogitsOutput::Last);
        check(static_cast<bool>(cpu_decode), cpu_decode ? "" : cpu_decode.error().message);
        expected[index].assign(cpu_states[index].logits.row(0), cpu_states[index].logits.row(0) + cpu_states[index].logits.columns());
        entries[index] = {next.front(), &gpu_statistics[index], &gpu_states[index], 2, &actual[index]};
    }
    const auto before = model.expert_backend->statistics();
    BatchWorkspace workspace;
    auto batch = forward_decode_batch(model, entries, workspace);
    check(static_cast<bool>(batch), batch ? "" : batch.error().message);
    const auto after = model.expert_backend->statistics();
    check(after.executions - before.executions == 2,
          "two-session dense batch did not execute one GPU cache request per layer");
    check(after.evictions >= before.evictions + 2 && after.resident_size <= capacity && after.pending_size == 0,
          "batched dense cache execution exceeded capacity or failed to rotate layers");
    for (size_t index = 0; index < entries.size(); ++index)
    {
        check_logits(actual[index], expected[index], context + " batch session=" + std::to_string(index));
        check(gpu_statistics[index].expert_assignments == 0 && gpu_statistics[index].expert_batches == 0,
              "dense batch execution recorded MoE routes");
    }
}

struct DenseDecodeSample
{
    std::vector<float> logits;
    uint64_t suballocations = 0;
    uint64_t saved = 0;
    uint64_t prefill_allocations = 0;
    uint64_t reserved = 0;
    uint64_t physical = 0;
    uint64_t peak = 0;
};

#if NCNN_MOE_WITH_VULKAN
static void check_delta_ple_layout(const CompiledModel& model)
{
    // Use the fixture's projection shapes for a single routed layer.
    CompiledModel gated = model;
    gated.descriptor.hyper_connection_multiplier = 4;
    gated.net.layer_plans.resize(1);
    auto& layer = gated.net.layer_plans.front();
    layer.moe.top_k = 8;
    layer.moe.experts.resize(8);
    layer.moe.experts.front().down_weight = layer.dense_ffn.down_weight;
    std::vector<VkWorkspacePlan> plans;
    for (uint32_t rows : {64u, 65u, 512u})
    {
        layer.ple.embedding_dimension = 0;
        const auto base = VkWorkspacePlan::create_moe(gated, rows, plans);
        layer.ple.embedding_dimension = model.descriptor.hidden_size;
        const auto peak = VkWorkspacePlan::create_moe(gated, rows, plans);
        check(peak && base, "missing gated layout");
        const auto& slices = plans.front().slices;
        const auto& key = slices[static_cast<size_t>(VkWorkspace::PleKeyNorm)];
        const auto& gate = slices[static_cast<size_t>(VkWorkspace::PleGated)];
        const auto& fused = slices[static_cast<size_t>(VkWorkspace::Fused)];
        check(bool(key.bytes) == (rows > 64) && key.bytes == gate.bytes, "unexpected PLE slots");
        if (!key.bytes) continue;
        check(key.last < fused.first && gate.last < fused.first && fused.reused, "PLE to DeltaNet barrier");
        check(key.offset + key.bytes <= gate.offset || gate.offset + gate.bytes <= key.offset, "overlapping PLE operands");
        if (rows == 512) check(peak == base, "PLE extended the expert parent");
    }
}

static void check_submission_lifetimes(const CompiledModel& model)
{
    check_delta_ple_layout(model);
    using Slot = VkWorkspace::Slot;
    const auto overlaps = [](const VkWorkspace::Slice& a, const VkWorkspace::Slice& b) {
        return a.bytes && b.bytes && a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes;
    };
    // This fixture has a DeltaNet layer followed by standard attention.
    for (uint32_t rows : {7u, 8u})
    {
        VkWorkspacePlan plan;
        plan.create(model, rows, 1);
        check(plan.bytes && plan.alignment, "missing resident layout");
        const auto slice = [&](size_t layer, Slot id) -> const VkWorkspace::Slice& {
            return plan.slices.at(layer * Slot::DenseSlotCount + id);
        };
        for (const auto& s : plan.slices)
            check(s.offset % plan.alignment == 0 && s.offset + s.bytes <= plan.bytes, "slice outside parent");

        const auto& delta = model.operators.at(model.net.layer_plans.at(0).attention.gated_delta_vulkan_operator).gated_delta;
        const auto& scale = slice(0, Slot::RowScale);
        check(delta && !!scale.bytes == (rows >= 8 && delta->has_input_rms_norm())
                  && !overlaps(scale, slice(0, Slot::Fused)),
              "invalid DeltaNet row scale lifetime");

        const auto& attention = model.net.layer_plans.at(1).attention;
        const auto& op = model.operators.at(attention.vulkan_attention_operator).attention;
        const auto& k = slice(1, Slot::Key);
        const auto& v = slice(1, Slot::Value);
        if (op && op->uses_packed_qkv(rows))
        {
            check(k.bytes && k.bytes == v.bytes && !overlaps(k, v) && !overlaps(k, slice(1, Slot::Fused))
                      && !overlaps(v, slice(1, Slot::Query)),
                  "QKV operands overlap during rotation");
            if (!op->flash_ok())
            {
                const auto& heads = slice(1, Slot::SdpaHeads);
                const auto& tokens = slice(1, Slot::TokenMajor);
                const auto& unpacked = slice(1, Slot::Unpacked);
                check(heads.bytes && tokens.bytes && tokens.elempack == (rows == 8 ? 4 : 1)
                          && tokens.c * tokens.elempack == static_cast<int>(rows) && !!unpacked.bytes == (rows == 8)
                          && !overlaps(heads, tokens) && !overlaps(tokens, unpacked),
                      "invalid SDPA layout");
            }
        }
        // The FFN can reclaim either attention scratch or the previous hidden
        // state once the residual has consumed it. Check both layouts.
        bool reused = false;
        const auto check_ffn_reuse = [&](const VkWorkspace::Slice& early) {
            for (Slot next : {Slot::FfnNorm, Slot::FfnGate, Slot::FfnUp, Slot::FfnActivation, Slot::Result, Slot::Sum})
            {
                const auto& later = slice(1, next);
                if (!overlaps(early, later)) continue;
                check(early.last < later.first, "FFN overwrote a live operand");
                check(later.reused, "missing first-use barrier for aliased FFN storage");
                reused = true;
            }
        };
        for (Slot slot : {Slot::InputNorm, Slot::Fused, Slot::Query, Slot::Key, Slot::Value, Slot::Gate, Slot::Attended,
                          Slot::SdpaHeads, Slot::TokenMajor, Slot::Unpacked, Slot::Branch})
        {
            const auto& early = slice(1, slot);
            check(!overlaps(early, slice(0, Slot::Result)) && !overlaps(early, slice(0, Slot::Sum)),
                  "prior hidden state overwritten before residual");
            check_ffn_reuse(early);
        }
        check_ffn_reuse(slice(0, Slot::Result));
        check_ffn_reuse(slice(0, Slot::Sum));
        check(reused, "FFN did not reuse any expired storage");
    }
}
#endif

static DenseDecodeSample check_memory_snapshot(Runtime& runtime, const FilePath& root, const Option& opt)
{
    DenseDecodeSample sample;
    Model loaded;
    const int status = runtime.load_model(root.c_str(), &loaded, opt);
    check(!status, status ? runtime.last_error() : "");
    const auto& model = model_compiled(loaded);
    if (!model.resident_submission_rows)
        return sample;
    Session session;
    check(!runtime.create_session(&loaded, &session), "cannot create memory test session");
    const auto cold = MemorySnapshot::capture(session);
    check(cold && cold.value().devices.size() == 1, "missing graph pool");
    const int32_t ids[] = {1, 2, 3, 0, 1, 2, 3, 0};
    auto prefill = session.create_prefill();
    auto decode = session.create_decode();
    check(!prefill.run(ids, 8, 1), "memory test prefill failed");
    const auto warm = MemorySnapshot::capture(session);
    check(warm && warm.value().devices.size() == 1, "missing prefill statistics");
    const auto& initial = cold.value().devices.front();
    const auto& pool = warm.value().devices.front();
    check(pool.planned_graph_bytes > 0 && pool.planned_graph_bytes <= pool.graph.reserved_compute_bytes,
          "graph reservation does not cover the plan");
    check(pool.graph.peak_live_bytes <= pool.graph.physical_bytes && pool.graph.live_bytes <= pool.graph.peak_live_bytes,
          "inconsistent graph counters");
    check(pool.graph.suballocations > initial.graph.suballocations, "missing graph activity");
    sample.logits.assign(prefill.logits(), prefill.logits() + prefill.logits_size());
    sample.prefill_allocations = pool.graph.suballocations - initial.graph.suballocations;
    sample.peak = pool.graph.peak_live_bytes;
    sample.reserved = pool.graph.reserved_compute_bytes;
    sample.physical = pool.graph.physical_bytes;
    const bool submission = (opt.optimization_flags & OptimizationVulkanPackedSubmission) != 0;
    const auto& pre = warm.value().submission;
    const auto& budget = warm.value().packed;
    const auto step = [&]() {
        check(!decode.step(3, 1), "memory test decode failed");
        sample.logits.insert(sample.logits.end(), decode.logits(), decode.logits() + decode.logits_size());
    };
    const int steps = 4;
#if NCNN_MOE_WITH_VULKAN
    if (opt.optimization_flags & OptimizationVulkanPackedFfn)
    {
        for (const auto& layer : model.net.layer_plans)
        {
            const auto& op = model.operators.at(layer.dense_ffn.vulkan_operator).qnk_expert;
            const auto* plan = op ? op->workspace_plan(1) : nullptr;
            if (plan) sample.saved += steps * (plan->up_columns() ? 2 : 1);
        }
    }
#endif
    for (int i = 0; i < steps; ++i) step();
    const auto hot = MemorySnapshot::capture(session);
    check(hot && hot.value().devices.size() == 1 && hot.value().objects.size() == 4, "missing decoder inventory");
    const auto& after = hot.value().devices.front();
    sample.suballocations = after.graph.suballocations - pool.graph.suballocations;
    const auto& single = hot.value().submission;
    if (!submission)
    {
        check(!pre.planned_bytes && !budget.fixed_bytes && !single.planned_bytes, "unexpected submission plan");
        // Match the growth, fragmentation and recovery tokens below.
        for (int i = 0; i < 3; ++i) step();
        return sample;
    }
    check(single.planned_bytes && single.bound_bytes >= single.planned_bytes && single.bound_bytes < pre.bound_bytes,
          "missing single-row workspace");
    {
        check(pre.bound_bytes && pre.bound_bytes >= pre.planned_bytes,
              "missing multi-row submission workspace");
        check(budget.device_index == pool.device_index && budget.peak_rows && budget.peak_rows <= warm.value().prefill_rows
                  && budget.logits_rows == 1 && budget.fixed_bytes && budget.dynamic_bytes && budget.fallback_bytes
                  && !pre.fallback_fences,
              "incomplete packed workspace budget");
        const auto workspace = std::max(budget.fixed_bytes + budget.dynamic_bytes, budget.fallback_bytes);
        check(pool.per_session.workspace_size == workspace && pre.bound_bytes <= workspace,
              "reservation must cover packed and split fallback recording");
        check(pool.planned_graph_bytes == warm.value().sessions * (workspace + pool.per_session.session_state_size),
              "state and packed workspace were not charged once per session");

        // Compare the actual 8-row binding with a plan for exactly this input.
        // Splitting its fences changes dynamic retention, never the parent.
        const auto joined = plan_model_graph_memory(model, 8, 1, warm.value().context_tokens, 16);
        const auto split = plan_model_graph_memory(model, 8, 1, warm.value().context_tokens, 1);
        check(joined && split && !joined.value().prefill.allocations.empty() && !split.value().prefill.allocations.empty(),
              "missing packed allocation schedule");
#if NCNN_MOE_WITH_VULKAN
        check_submission_lifetimes(model);
#endif
        const auto& parent = joined.value().prefill.allocations.front();
        check(parent.size == pre.bound_bytes && parent.first_node < parent.last_node
                  && split.value().prefill.allocations.front().size == parent.size
                  && split.value().packed.fallback_bytes == joined.value().packed.fallback_bytes,
              "binding, fence or fallback demand disagrees with the packed plan");
    }
    check(hot.value().borrowed_output_slots > 0 && hot.value().host_output_bytes > 0
              && hot.value().host_output_bytes <= hot.value().planned_host_output_bytes,
          "missing or oversized host output slots");
    check(after.graph.physical_bytes == pool.graph.physical_bytes && after.kv.physical_bytes == pool.kv.physical_bytes,
          "stable decode grew a device pool");
    check(after.kv.suballocations == pool.kv.suballocations, "stable decode reallocated KV");
    uint64_t allocated = 0;
    for (const auto& item : hot.value().objects)
    {
        allocated += item.host_bytes + item.graph_bytes + item.kv_bytes + item.staging_bytes;
        if (item.id.role == MemoryRole::DenseFfn)
            check(item.planned_bytes > 0, "missing FFN scratch budget");
        if (item.id.role == MemoryRole::Kv)
            check(item.kv_bytes > 0 && item.kv_bytes <= item.planned_bytes, "incorrect KV pool attribution");
        if (item.id.role == MemoryRole::Recurrent)
            check(item.graph_bytes > 0 && item.graph_bytes <= item.planned_bytes, "incorrect recurrent attribution");
    }
    check(allocated == session.statistics().kv_cache_allocated_size, "inventory disagrees with published layer state");
    const auto rows = hot.value().prefill_rows;
    check(!reserve_graph(model, UINT64_MAX, 1) && !reserve_graph(model, 1, UINT64_MAX),
          "truncated a shape before admission");
    check(hot.value().generation == 1 && !hot.value().rejections, "stable decode replanned");
    // Both requests describe exactly the same next generation.
    int successes[2]{};
    const auto grow = [&](size_t index) {
        const auto next = reserve_graph(model, rows * 2, rows * 2);
        successes[index] = next ? 1 : 0;
    };
    std::thread other(grow, 0);
    grow(1);
    other.join();
    const auto grown = MemorySnapshot::capture(session);
    check(grown && successes[0] && successes[1] && grown.value().generation == 2
              && grown.value().prefill_rows == 2 * rows,
          "concurrent graph replacement failed or published twice");
    check(grown.value().devices.front().graph.reserved_compute_bytes >= grown.value().devices.front().planned_graph_bytes,
          "new graph capacity is smaller than the shape");
    check(grown.value().packed.fixed_bytes && grown.value().packed.logits_rows == 1 && grown.value().devices.front().graph.reserved_compute_bytes >= sample.reserved,
          "growth lost the packed plan or shrank the live reservation");
    check(grown.value().borrowed_output_slots == hot.value().borrowed_output_slots,
          "replacement dropped a borrowed output");
    {
        CompiledModel limited = model;
        auto& gpu_plan = limited.memory_plan.gpu_devices.front();
        gpu_plan.initial.heap_budget = gpu_plan.reserved.persistent_size + gpu_plan.expert_cache_reserve + gpu_plan.allocated_execution_size;
        auto denied = reserve_graph(limited, rows * 4, rows * 4, 1, PrefillMode::AllLogits);
        const auto retry = MemorySnapshot::capture(session);
        check(!denied && denied.error().message.find("budget exceeded") != std::string::npos
                  && retry && retry.value().generation == 2 && retry.value().rejections == 1
                  && retry.value().packed.logits_rows == 1 && retry.value().borrowed_output_slots == hot.value().borrowed_output_slots
                  && retry.value().devices.front().graph.physical_bytes == grown.value().devices.front().graph.physical_bytes,
              "rejected growth changed the admitted plan, backing or borrowed logits");
    }
    step();
#if NCNN_MOE_WITH_VULKAN
    // Leave holes large enough for individual tensors but too small for
    // the parent. Compare this decode and its successor with the other modes.
    {
        const auto& ffn = model.net.layer_plans.front().dense_ffn;
        const auto& context = *model.operators.at(ffn.vulkan_operator).qnk_expert->context();
        const auto before = context.blob_allocator()->usage();
        ncnn::VkAllocator* allocator = context.blob_allocator();
        std::vector<ncnn::VkMat> holes, pins;
        const int width = static_cast<int>(single.bound_bytes / (2 * sizeof(float)));
        for (int i = 0; i < 12; ++i)
        {
            holes.emplace_back(width, sizeof(float), allocator);
            pins.emplace_back(width, sizeof(float), allocator);
            check(!holes.back().empty() && !pins.back().empty(), "cannot set up fragmented graph");
        }
        while (const auto bytes = context.blob_allocator()->usage().largest_free_bytes)
        {
            if (bytes < single.planned_bytes) break;
            // Round down to whole VkMat channel strides before pinning.
            pins.emplace_back(static_cast<int>(bytes / 16) * 4, sizeof(float), allocator);
            check(!pins.back().empty(), "cannot pin free graph range");
        }
        holes.clear();
        const auto fragmented = context.blob_allocator()->usage();
        check(fragmented.largest_free_bytes < single.planned_bytes && fragmented.free_bytes > single.planned_bytes,
              "graph has no fragmented workspace");
        step();
        const auto split = MemorySnapshot::capture(session);
        check(split && split.value().submission.planned_bytes == single.planned_bytes
                  && split.value().submission.bound_bytes && split.value().submission.bound_bytes <= single.bound_bytes
                  && split.value().submission.segments > 1 && !split.value().submission.fallback_fences,
              "fragmented workspace did not preserve the recording schedule");
        pins.clear();
        check(context.blob_allocator()->usage().free_bytes == before.free_bytes && context.blob_allocator()->usage().physical_bytes == before.physical_bytes,
              "segmented recording grew the pool or leaked scratch");
    }
    step();
    {
        const auto resumed = MemorySnapshot::capture(session);
        check(resumed && resumed.value().submission.bound_bytes == single.bound_bytes && resumed.value().submission.segments == 1
                  && !resumed.value().submission.fallback_fences,
              "decode did not resume packed recording after releasing the pins");
    }
#endif
    check(!session.reset(), "memory test reset failed");
    const auto reset = MemorySnapshot::capture(session);
    check(reset && reset.value().devices.size() == 1, "missing reset statistics");
    const auto& cleared = reset.value().devices.front();
    check(cleared.graph.live_bytes < after.graph.live_bytes && cleared.kv.live_bytes < after.kv.live_bytes,
          "reset retained session allocations");
    check(reset.value().borrowed_output_slots == 0, "reset retained a published output");
    check(!reset.value().submission.bound_bytes, "reset retained submission statistics");
    for (const auto& item : reset.value().objects)
        check(!item.graph_bytes && !item.kv_bytes && !item.staging_bytes,
              "reset retained per-layer state");
    return sample;
}

static bool test_dynamic_gpu_cache(const FilePath& root, const GpuInfo& gpu)
{
    const std::string context = "dynamic dense device=" + std::to_string(gpu.device_index) + " (" + gpu.device_name + ")";
    if (gpu.compute_queue_count == 0 || gpu.heap_available == 0)
    {
        std::cout << "SKIP " << context << ": no compute queue or reported available heap\n";
        return false;
    }
    DenseTestDimensions dims;
    dims.hidden = 256;
    dims.intermediate = 1024;
    dims.full_head_dimension = dims.linear_head_dimension = 4;
    dims.linear_value_heads = 3;
    const ModelPackage package = write_dense_fixture(root, dims);
    Qwen3_5MoeModelAdapter adapter;
    auto descriptor = adapter.parse_model(package);
    check(static_cast<bool>(descriptor), descriptor ? "" : descriptor.error().message);
    auto mapping = adapter.map_weights(package, descriptor.value());
    check(static_cast<bool>(mapping), mapping ? "" : mapping.error().message);
    CompilerOption cpu_opt;
    cpu_opt.flags = BackendCpuExecution;
    CompiledModel cpu;
    auto status = compile_model(descriptor.value(), mapping.value(), cpu, HybridMode::CpuOnly, cpu_opt);
    check(static_cast<bool>(status), status ? "" : status.error().message);
    const DenseBudgetTrace expected = execute_budget_model(cpu);
    const ExpertPlan& first = cpu.net.layer_plans.front().dense_ffn;
    const auto sizing_runtime = create_vulkan_runtime();
    const uint64_t entry_size = quant_expert_bytes(cpu.weights.at(first.gate_weight),
                                                   &cpu.weights.at(first.up_weight), cpu.weights.at(first.down_weight), gpu.device_index,
                                                   sizing_runtime, OptimizationDefaultFlags);
    if (entry_size == 0 || gpu.heap_available < entry_size * 4)
    {
        std::cout << "SKIP " << context << ": dense cache entry is unsupported or available heap is too small\n";
        return false;
    }
    Runtime runtime;
    Option opt;
    opt.hybrid_mode = HybridMode::HybridExperts;
    opt.vulkan_device_index = gpu.device_index;
    opt.vulkan_device_indices = {gpu.device_index};
    opt.num_concurrent_sessions = 2;
    const auto dynamic = check_memory_snapshot(runtime, root, opt);
    Option packed_opt = opt;
    packed_opt.optimization_flags |= OptimizationVulkanPackedFfn;
    const auto packed = check_memory_snapshot(runtime, root, packed_opt);
    check(packed.logits == dynamic.logits, "packed FFN changed decode logits");
    if (!dynamic.logits.empty())
        check(packed.saved && packed.suballocations + packed.saved == dynamic.suballocations, "wrong packed FFN allocation count");
    Option submission_opt = opt;
    submission_opt.optimization_flags |= OptimizationVulkanPackedSubmission;
    const auto submission = check_memory_snapshot(runtime, root, submission_opt);
    check(submission.logits == dynamic.logits, "submission workspace changed prefill or decode logits");
    if (!dynamic.logits.empty())
    {
        check(submission.suballocations < packed.suballocations && submission.prefill_allocations < packed.prefill_allocations,
              "submission workspace did not reduce graph suballocations");
        check(submission.peak <= packed.peak, "submission workspace increased peak graph usage");
        check(submission.reserved < packed.reserved && submission.physical <= packed.physical,
              "packed planning did not reduce the reserved capacity");
    }
    opt.optimization_flags &= ~OptimizationVulkanAttention;
    opt.expert_gpu_cache_size = entry_size;
    {
        Model loaded;
        const int load_status = runtime.load_model(root.c_str(), &loaded, opt);
        check(load_status == NCNN_MOE_OK, load_status == NCNN_MOE_OK ? "" : runtime.last_error());
        const CompiledModel& model = model_compiled(loaded);
        check_dynamic_dense_plan(model, entry_size, true);
        check(model.opt.expert_gpu_cache_size == entry_size, "explicit dense GPU cache budget was not preserved");
        const ExpertBackendStatistics cold = model.expert_backend->statistics();
        check(cold.resident_size == 0 && cold.bytes_uploaded == 0, "dense FFNs uploaded before their first demand");
        Session session;
        check(runtime.create_session(&loaded, &session) == NCNN_MOE_OK, "cannot create dynamically cached dense session");
        const std::array<int32_t, 2> ids = {1, 2};
        Prefill prefill = session.create_prefill();
        const int prefill_status = prefill.run(&ids[0], ids.size(), 1);
        check(prefill_status == NCNN_MOE_OK, prefill_status == NCNN_MOE_OK ? "" : prefill.last_error());
        const std::vector<float> prefill_logits(prefill.logits(), prefill.logits() + prefill.logits_size());
        check_logits(prefill_logits, expected.prefill, context + " cold prefill");
        const ExpertBackendStatistics first_pass = model.expert_backend->statistics();
        check(first_pass.executions >= 2 && first_pass.stores >= 2 && first_pass.evictions >= 1
                  && first_pass.resident_size <= entry_size && first_pass.pending_size == 0,
              "one-entry dense cache did not execute and evict both cold layers");
        Decode decode = session.create_decode();
        const int decode_status = decode.step(3, 1);
        check(decode_status == NCNN_MOE_OK, decode_status == NCNN_MOE_OK ? "" : decode.last_error());
        const std::vector<float> decode_logits(decode.logits(), decode.logits() + decode.logits_size());
        check_logits(decode_logits, expected.decode, context + " evicted decode");
        const ExpertBackendStatistics after = model.expert_backend->statistics();
        check(after.executions >= first_pass.executions + 2 && after.evictions >= first_pass.evictions + 2
                  && after.stores >= first_pass.stores + 2 && after.bytes_uploaded >= entry_size * 4
                  && after.resident_size <= entry_size && after.pending_size == 0,
              "dense decode did not reload evicted FFNs within the one-entry cache");
        const uint64_t physical = model.expert_backend->cache_physical_bytes(gpu.device_index);
        check(physical && physical <= gpu_cache_limit(entry_size), "dense FFN physical cache exceeded the allocation limit");
        const SessionStatistics statistics = session.statistics();
        check(statistics.expert_assignments == 0 && statistics.expert_batches == 0,
              "dynamically cached dense FFNs recorded expert routes");
        check_dynamic_dense_plan(model, entry_size, true);
        check_dynamic_cache_batch(cpu, model, entry_size, context);
        std::cout << context << ": one-entry executions=" << after.executions << " evictions=" << after.evictions
                  << " uploaded=" << after.bytes_uploaded << " resident=" << after.resident_size << '/' << entry_size << '\n';
    }
    {
        Option automatic = opt;
        automatic.expert_gpu_cache_size = 0;
        Model loaded;
        const int load_status = runtime.load_model(root.c_str(), &loaded, automatic);
        check(load_status == NCNN_MOE_OK, load_status == NCNN_MOE_OK ? "" : runtime.last_error());
        const CompiledModel& model = model_compiled(loaded);
        check(!model.expert_backend && model.opt.expert_gpu_cache_size == 0,
              "fully resident dense FFNs retained an unnecessary demand cache");
        for (const CompiledLayerPlan& layer : model.net.layer_plans)
        {
            check(!layer.dense_ffn.use_gpu_cache && support_vulkan_ffn(model.operators, layer.dense_ffn),
                  "automatic dense placement did not prepare a complete persistent GPU FFN");
            for (TensorHandle handle : {layer.dense_ffn.gate_weight, layer.dense_ffn.up_weight, layer.dense_ffn.down_weight})
                check(model.weights.at(handle).bfloat16_values().empty(), "resident dense FFN retained its host weights");
        }
        for (const GpuResourcePlan& plan : model.memory_plan.gpu_devices)
            check(plan.expert_cache_reserve == 0, "fully resident dense FFNs retained an automatic cache reservation");
        const VulkanStatistics before = get_vulkan_statistics(model.vulkan_runtime);
        check_budget_trace(execute_budget_model(model), expected, context + " automatic residency");
        // A second pass must reuse the resident products instead of uploading them.
        (void)execute_budget_model(model);
        const VulkanStatistics after = get_vulkan_statistics(model.vulkan_runtime);
        check(after.weight_upload_bytes == before.weight_upload_bytes
                  && after.weight_transfer_submissions == before.weight_transfer_submissions,
              "persistent dense execution uploaded model weights again");
    }
    {
        Option insufficient = opt;
        insufficient.expert_gpu_cache_size = entry_size - 1;
        Model loaded;
        const int load_status = runtime.load_model(root.c_str(), &loaded, insufficient);
        check(load_status != NCNN_MOE_OK,
              "an explicit dense GPU cache smaller than one entry silently selected CPU execution");
        check(load_status == NCNN_MOE_ERR_INVALID_ARG,
              "an insufficient dense GPU cache did not return an admission error");
    }
    {
        // Direct compilation and Runtime use the same automatic host policy,
        // including Eager models without file-backed routed Experts.
        CompilerOption release_opt;
        release_opt.flags = BackendCpuExecution | BackendVulkanDense | BackendVulkanExperts;
        release_opt.device_index = gpu.device_index;
        release_opt.gpu_heap_budget = gpu.heap_available;
        release_opt.gpu_expert_cache_reserve = entry_size;
        release_opt.vulkan_runtime = create_vulkan_runtime();
        CompiledModel model;
        auto compiled = compile_model(descriptor.value(), mapping.value(), model, HybridMode::HybridExperts, release_opt);
        check(static_cast<bool>(compiled), compiled ? "" : compiled.error().message);
        check_dynamic_dense_plan(model, entry_size, false);
        const CompiledOperator& head = model.operators.at_weight(model.lm_head_weight);
        check((head.bfloat16 || head.command_graph_linear || head.qnk || head.float8)
                  && model.weights.at(model.lm_head_weight).bfloat16_values().empty(),
              "host-release fixture did not release a persistent Vulkan projection");
        check(static_cast<bool>(prepare_graph(model, 8)), "direct compiler graph admission failed");
        auto& gpu_plan = model.memory_plan.gpu_devices.front();
        const uint64_t budget = gpu_plan.initial.heap_budget;
        const auto& resources = *model.graph_resources;
        gpu_plan.initial.heap_budget = gpu_plan.reserved.persistent_size + gpu_plan.expert_cache_reserve + gpu_plan.allocated_execution_size;
        const auto rejected = reserve_graph(model, 512, 512);
        check(!rejected && rejected.error().message.find("budget exceeded") != std::string::npos,
              "graph replacement bypassed the compiler byte allowance");
        check(resources.plan.prefill_rows == 8 && resources.generation == 1 && !resources.growing && resources.rejections == 1
                  && reserve_graph(model, 8, 8),
              "failed preflight invalidated a working plan");
        const auto chunk_size = reserve_prefill(model, 512, 8);
        check(chunk_size && chunk_size.value() <= 8, "budget rejection did not back off prefill");
        gpu_plan.initial.heap_budget = budget;
        check(reserve_graph(model, 512, 512) && resources.generation == 2,
              "failed to reserve the graph after restoring the budget");
    }
    for (DenseCacheFault fault : {DenseCacheFault::Demand, DenseCacheFault::Execution, DenseCacheFault::Commit, DenseCacheFault::Publication})
    {
        CompilerOption failing_opt;
        failing_opt.flags = BackendCpuExecution | BackendVulkanDense | BackendVulkanExperts;
        failing_opt.device_index = gpu.device_index;
        failing_opt.gpu_expert_cache_reserve = entry_size;
        failing_opt.vulkan_runtime = create_vulkan_runtime();
        CompiledModel model;
        auto compiled = compile_model(descriptor.value(), mapping.value(), model, HybridMode::HybridExperts, failing_opt);
        check(static_cast<bool>(compiled), compiled ? "" : compiled.error().message);
        auto backend = std::make_shared<FailingDenseBackend>(fault);
        model.expert_backend = backend;
        check_dynamic_dense_plan(model, entry_size, true);
        SessionState failed_state;
        SessionStatistics failed_statistics;
        const std::array<int32_t, 2> failed_ids = {1, 2};
        const auto failed = forward_model(model, failed_ids, failed_statistics, failed_state, 0, LogitsOutput::Last);
        check(!failed && failed.error().code == ErrorCode::InternalError,
              "a failed GPU dense cache stage silently completed through CPU execution");
        check(failed_statistics.expert_cpu_batches == 0 && failed_statistics.expert_cpu_routes == 0
                  && failed_statistics.expert_cpu_fallbacks == 0,
              "a failed GPU dense cache stage recorded CPU recovery work");
        ActivationBuffer input(2, dims.hidden);
        for (size_t row = 0; row < input.rows(); ++row)
            for (uint32_t column = 0; column < input.columns(); ++column)
                input.row(row)[column] = static_cast<float>(static_cast<int>((row * 7 + column * 3) % 19) - 9) * 0.03125f;
        ActivationBuffer expected_ffn;
        ActivationBuffer actual_ffn(input.rows(), dims.hidden);
        std::fill_n(actual_ffn.row(0), actual_ffn.values().size(), 123.0f);
        if (fault == DenseCacheFault::Publication)
            actual_ffn.clear();
        ExpertWorkspace cpu_workspace;
        ExpertWorkspace failing_workspace;
        auto cpu_dense = forward_dense_ffn(cpu, first, input, expected_ffn, cpu_workspace,
                                           ExecutionBackend::Cpu);
        check(static_cast<bool>(cpu_dense), "CPU dense FFN reference failed");
        auto dense_failed = forward_dense_ffn(model, model.net.layer_plans.front().dense_ffn, input, actual_ffn,
                                              failing_workspace, ExecutionBackend::Vulkan);
        check(!dense_failed, "a failed GPU dense cache operation did not propagate its error");
        check(failing_workspace.gate.rows() == 0 && failing_workspace.projection.rows() == 0,
              "a failed GPU dense cache operation computed a CPU activation");
        check(std::all_of(actual_ffn.values().begin(), actual_ffn.values().end(), [](float value) { return value == 123.0f; }),
              "a failed GPU dense cache operation published uncommitted output");
        ExpertWorkspace explicit_cpu_workspace;
        auto explicit_dense = forward_dense_ffn(model, model.net.layer_plans.front().dense_ffn, input,
                                                actual_ffn, explicit_cpu_workspace, ExecutionBackend::Cpu);
        check(static_cast<bool>(explicit_dense), "explicit CPU dense FFN execution failed");
        check(actual_ffn.rows() == expected_ffn.rows() && actual_ffn.columns() == expected_ffn.columns(),
              context + " explicit CPU dense FFN shape mismatch");
        for (size_t row = 0; row < input.rows(); ++row)
            check_logits(std::vector<float>(actual_ffn.row(row), actual_ffn.row(row) + actual_ffn.columns()),
                         std::vector<float>(expected_ffn.row(row), expected_ffn.row(row) + expected_ffn.columns()),
                         context + " explicit CPU execution row=" + std::to_string(row), false);
        check(backend->demands > 0 && backend->submissions > 0 && backend->aborts > 0,
              "dense cache fault fixture did not exercise demand and failed submission cleanup");
        if (fault != DenseCacheFault::Demand)
            check(backend->resident_reservations > 0 && backend->waits > 0,
                  "dense cache execution fault did not reach a resident submission");
        if (fault == DenseCacheFault::Commit || fault == DenseCacheFault::Publication)
            check(backend->commits > 0, "dense cache commit fault was not reached");
        for (bool priority_bit : {false, true})
        {
            auto routed_backend = std::make_shared<FailingDenseBackend>(fault);
            model.expert_backend = routed_backend;
            if (priority_bit)
                model.opt.optimization_flags |= OptimizationVulkanExpertGpuPriority;
            else
                model.opt.optimization_flags &= ~OptimizationVulkanExpertGpuPriority;
            MoeBlockPlan moe;
            moe.experts.push_back(model.net.layer_plans.front().dense_ffn);
            LayerState routed;
            routed.resize_experts(1);
            routed.normalized = input;
            ExpertState& active = routed.active_experts().front();
            active.batch.expert_id = 0;
            active.batch.routes = {{0, 0, 1.0f}, {1, 0, 1.0f}};
            active.output.reset(input.rows(), dims.hidden, false);
            std::fill_n(active.output.row(0), active.output.values().size(), 123.0f);
            if (fault == DenseCacheFault::Publication)
                active.output.clear();
            ExpertScratch routed_scratch;
            SessionStatistics routed_statistics;
            const auto routed_failure = forward_moe(model, moe, routed, &routed_statistics,
                                                    routed_scratch, 0, ExecutionBackend::Vulkan, false);
            check(!routed_failure && routed_failure.error().code == ErrorCode::InternalError,
                  "a failed routed GPU Expert stage silently completed through CPU");
            check(routed_failure.error().message.find("op ExpertGroup") != std::string::npos
                      && routed_failure.error().message.find("Vulkan device") != std::string::npos,
                  "a routed GPU Expert error omitted operation and device context");
            check(routed_statistics.expert_cpu_batches == 0 && routed_statistics.expert_cpu_routes == 0
                      && routed_statistics.expert_cpu_fallbacks == 0 && routed_scratch.decode_tasks.empty(),
                  "a failed routed GPU Expert stage scheduled CPU compute work");
            for (const ExpertWorkspace& workspace : routed_scratch.expert_workspaces)
                check(workspace.gate.rows() == 0 && workspace.projection.rows() == 0,
                      "a failed routed GPU Expert stage computed a CPU activation");
            check(std::all_of(active.output.values().begin(), active.output.values().end(), [](float value) { return value == 123.0f; }),
                  "a failed routed GPU Expert stage published uncommitted output");
            check(routed_backend->demands > 0, "a cold routed GPU cache fault bypassed demand upload");
            if (fault != DenseCacheFault::Demand)
                check(routed_backend->resident_reservations > 0 && routed_backend->waits > 0 && routed_backend->aborts > 0,
                      "a routed GPU execution fault did not reach the prepared GPU submission");
            if (fault == DenseCacheFault::Commit || fault == DenseCacheFault::Publication)
                check(routed_backend->commits > 0, "a routed GPU commit fault was not reached");
            const uint64_t demands_before_cpu = routed_backend->demands;
            routed.reset();
            ExpertScratch cpu_scratch;
            SessionStatistics cpu_statistics;
            const auto cpu_status = forward_moe(model, moe, routed, &cpu_statistics, cpu_scratch,
                                                0, ExecutionBackend::Cpu, false);
            check(static_cast<bool>(cpu_status), "an explicitly selected CPU Expert path failed");
            check(cpu_statistics.expert_cpu_batches == 1 && cpu_statistics.expert_cpu_routes == input.rows()
                      && cpu_statistics.expert_cpu_fallbacks == 0 && routed_backend->demands == demands_before_cpu,
                  "explicit CPU Expert execution contacted the GPU cache or reported GPU recovery");
            for (size_t row = 0; row < input.rows(); ++row)
                check_logits(std::vector<float>(active.output.row(row), active.output.row(row) + active.output.columns()),
                             std::vector<float>(expected_ffn.row(row), expected_ffn.row(row) + expected_ffn.columns()),
                             context + " explicitly selected routed CPU output");
        }
    }
    return true;
}

static void run_dense_package(const FilePath& root, bool tied, bool quantized = false,
                              DType packed_dtype = DType::Q4K)
{
    fs_create_directories(root);
    ModelPackage package;
    package.root = root;
    package.manifest.model_type = "qwen3_5";
    package.manifest.raw_json = dense_config(tied);
    if (quantized)
    {
        const size_t hidden = package.manifest.raw_json.find("\"hidden_size\":4");
        package.manifest.raw_json.replace(hidden, 15, "\"hidden_size\":256");
        const size_t intermediate = package.manifest.raw_json.find("\"intermediate_size\":8");
        package.manifest.raw_json.replace(intermediate, 21, "\"intermediate_size\":256");
    }
    {
        std::ofstream cfg = fs_open_ofstream(root / "config.json");
        cfg << package.manifest.raw_json;
    }
    write_weights(root, tied, false, quantized, nullptr, packed_dtype);
    Qwen3_5MoeModelAdapter adapter;
    check(adapter.can_load(package.manifest), "dense model not recognized");
    auto descriptor = adapter.parse_model(package);
    check(static_cast<bool>(descriptor), descriptor ? "" : descriptor.error().message);
    check(descriptor.value().expert_count == 0 && descriptor.value().experts_per_token == 0, "dense model has routed experts");
    check(descriptor.value().layers.front().dense.intermediate_size == (quantized ? 256 : 8), "dense FFN size lost");
    if (quantized)
    {
        const DType expected_down = packed_dtype == DType::Q4K ? DType::Q6K : packed_dtype;
        check(descriptor.value().layers.front().dense.gate_weight_dtype == packed_dtype,
              "dense packed gate dtype lost");
        check(descriptor.value().layers.front().dense.down_weight_dtype == expected_down,
              "dense packed down dtype lost");
    }
    auto mapping = adapter.map_weights(package, descriptor.value());
    check(static_cast<bool>(mapping), mapping ? "" : mapping.error().message);
    check(mapping.value().find("layers.0.ffn.gate.weight") != mapping.value().end(), "dense gate not mapped");
    check(mapping.value().find("layers.0.router.weight") == mapping.value().end(), "dense model requires router");
    if (tied)
    {
        const auto head = mapping.value().at("lm_head.weight").bfloat16_values();
        const auto embedding = mapping.value().at("token_embedding.weight").bfloat16_values();
        check(head.size() == embedding.size(), "tied LM head size differs");
        for (size_t index = 0; index < head.size(); ++index)
            check(head[index] == embedding[index], "tied LM head differs");
    }

    Runtime runtime;
    Option opt;
    opt.hybrid_mode = HybridMode::CpuOnly;
    Model model;
    const int model_status = runtime.load_model(root.c_str(), &model, opt);
    check(model_status == NCNN_MOE_OK, model_status == NCNN_MOE_OK ? "" : runtime.last_error());
    Session session;
    check(runtime.create_session(&model, &session) == NCNN_MOE_OK, "cannot create dense session");
    const std::vector<int32_t> ids = {1, 2};
    Prefill prefill = session.create_prefill();
    const int prefill_status = prefill.run(&ids[0], ids.size(), 1);
    check(prefill_status == NCNN_MOE_OK, prefill_status == NCNN_MOE_OK ? "" : prefill.last_error());
    check(prefill.logits_size() == 8, "invalid dense prefill logits");
    const std::vector<float> prefill_logits(prefill.logits(), prefill.logits() + prefill.logits_size());
    Decode decode = session.create_decode();
    const int decode_status = decode.step(3, 1);
    check(decode_status == NCNN_MOE_OK, decode_status == NCNN_MOE_OK ? "" : decode.last_error());
    const std::vector<float> decode_logits(decode.logits(), decode.logits() + decode.logits_size());
    for (size_t i = 0; i < decode_logits.size(); ++i)
        check(std::isfinite(decode_logits[i]), "dense decode returned non-finite logits");
    const SessionStatistics statistics = session.statistics();
    check(statistics.expert_assignments == 0 && statistics.expert_batches == 0, "dense FFN recorded routing work");
    const auto memory = MemorySnapshot::capture(session);
    check(memory && memory.value().objects.size() == 4 && memory.value().devices.empty(), "bad CPU memory inventory");
    uint64_t host_state = 0;
    for (const auto& object : memory.value().objects)
        host_state += object.host_bytes;
    check(host_state > 0 && host_state == statistics.kv_cache_allocated_size, "CPU layer accounting mismatch");
    const std::vector<GpuInfo>& gpu_infos = runtime.info().gpu_infos;
    const GpuInfo* gpu = 0;
    for (size_t i = 0; i < gpu_infos.size(); ++i)
    {
        if (gpu_infos[i].type != VulkanDeviceType::Cpu && gpu_infos[i].compute_queue_count > 0)
        {
            gpu = &gpu_infos[i];
            break;
        }
    }
    if (gpu != 0)
    {
        if (!quantized)
            check_budget_admission(descriptor.value(), mapping.value(), gpu->device_index);
        Option hybrid = opt;
        hybrid.hybrid_mode = HybridMode::HybridExperts;
        // Isolate FFN parity from CPU BF16 and Vulkan FP32 KV differences.
        hybrid.optimization_flags &= ~OptimizationVulkanAttention;
        hybrid.vulkan_device_index = gpu->device_index;
        hybrid.vulkan_device_indices = {gpu->device_index};
        Model hybrid_model;
        const int hybrid_status = runtime.load_model(root.c_str(), &hybrid_model, hybrid);
        check(hybrid_status == NCNN_MOE_OK, hybrid_status == NCNN_MOE_OK ? "" : runtime.last_error());
        const CompiledModel& compiled = model_compiled(hybrid_model);
        size_t vulkan_ffn_count = 0;
        size_t cached_ffn_count = 0;
        size_t static_ffn_count = 0;
        size_t dense_ffn_count = 0;
        for (const CompiledLayerPlan& layer : compiled.net.layer_plans)
        {
            if (layer.dense_ffn.down_weight == invalid_tensor_handle)
                continue;
            ++dense_ffn_count;
            if (layer.dense_backend == ExecutionBackend::Cpu)
                continue;
            check(layer.dense_backend == ExecutionBackend::Vulkan, "dense FFN selected an unsupported backend");
            if (layer.dense_ffn.use_gpu_cache)
            {
                check(static_cast<bool>(compiled.expert_backend), "cached dense Vulkan FFN lacks an Expert backend");
                ++cached_ffn_count;
            }
            else
            {
                check(support_vulkan_ffn(compiled.operators, layer.dense_ffn),
                      "dense Vulkan plan lacks an executable FFN");
                ++static_ffn_count;
            }
            check(layer.vulkan_device_index == compiled.opt.vulkan_device_index, "dense FFN has the wrong Vulkan device");
            ++vulkan_ffn_count;
        }
        check(dense_ffn_count == compiled.descriptor.layers.size(), "dense FFN missing from layer plan");
        Session hybrid_session;
        check(runtime.create_session(&hybrid_model, &hybrid_session) == NCNN_MOE_OK, "cannot create hybrid dense session");
        Prefill hybrid_prefill = hybrid_session.create_prefill();
        const int hybrid_prefill_status = hybrid_prefill.run(&ids[0], ids.size(), 1);
        check(hybrid_prefill_status == NCNN_MOE_OK,
              hybrid_prefill_status == NCNN_MOE_OK ? "" : hybrid_prefill.last_error());
        const std::vector<float> hybrid_prefill_logits(hybrid_prefill.logits(),
                                                       hybrid_prefill.logits() + hybrid_prefill.logits_size());
        const std::string context = std::string("hybrid dense tied=") + (tied ? "true" : "false")
                                    + " quantized=" + (quantized ? "true" : "false");
        check_logits(hybrid_prefill_logits, prefill_logits, context + " prefill");
        Decode hybrid_decode = hybrid_session.create_decode();
        const int hybrid_decode_status = hybrid_decode.step(3, 1);
        check(hybrid_decode_status == NCNN_MOE_OK,
              hybrid_decode_status == NCNN_MOE_OK ? "" : hybrid_decode.last_error());
        const std::vector<float> hybrid_decode_logits(hybrid_decode.logits(),
                                                      hybrid_decode.logits() + hybrid_decode.logits_size());
        // GPU/CPU numeric drift grows with the logit magnitude, so the hybrid
        // comparison keeps the relative term of the Vulkan tolerance.
        check_logits(hybrid_decode_logits, decode_logits, context + " decode");

        const SessionStatistics hybrid_statistics = hybrid_session.statistics();
        check(hybrid_statistics.expert_assignments == 0, "hybrid dense FFN recorded routes");
        if (cached_ffn_count != 0)
            check(compiled.expert_backend->statistics().executions > 0,
                  "admitted cached dense FFNs did not execute on Vulkan");
        if (static_ffn_count != 0)
            check(hybrid_statistics.vulkan_linear_dispatches > 0,
                  "admitted static dense FFNs produced no Vulkan linear dispatches");
        if (vulkan_ffn_count == 0)
            std::cout << "SKIP hybrid dense Vulkan FFN execution: the compiled plan admitted no FFNs\n";
    }
    else if (!gpu_infos.empty())
    {
        std::cout << "SKIP hybrid dense Vulkan: no non-CPU device with a compute queue is available\n";
    }
    if (quantized)
    {
        Option packed = opt;
        packed.optimization_flags |= OptimizationCpuPackedWeights;
        Model unsupported;
        const int unsupported_status = runtime.load_model(root.c_str(), &unsupported, packed);
        check(unsupported_status == NCNN_MOE_ERR_UNSUPPORTED
                  && std::string(runtime.last_error()).find("OptimizationCpuPackedWeights") != std::string::npos,
              "dense packed weights must be rejected before loading");
    }

    const FilePath missing_root = root / "missing-down";
    fs_create_directories(missing_root);
    {
        std::ofstream cfg = fs_open_ofstream(missing_root / "config.json");
        cfg << package.manifest.raw_json;
    }
    write_weights(missing_root, tied, true, quantized);
    Model missing;
    const int missing_status = runtime.load_model(missing_root.c_str(), &missing, opt);
    check(missing_status != NCNN_MOE_OK
              && std::string(runtime.last_error()).find("down_proj") != std::string::npos,
          "missing dense FFN tensor was accepted");
}

static void check_mxfp4_row_selection()
{
    TensorData source;
    source.dtype = DType::MxFp4;
    source.shape = {8, 64};
    source.mxfp4_blocks.resize(8 * 32);
    source.mxfp4_scales.resize(8 * 2);
    source.input_column_indices.resize(64);
    for (uint32_t column = 0; column < 64; ++column)
        source.input_column_indices[column] = 63 - column;
    for (uint32_t row = 0; row < 8; ++row)
    {
        for (uint32_t index = 0; index < 32; ++index)
            source.mxfp4_blocks[row * 32 + index] = static_cast<uint8_t>(row * 31 + index);
        source.mxfp4_scales[row * 2] = static_cast<uint8_t>(112 + row);
        source.mxfp4_scales[row * 2 + 1] = static_cast<uint8_t>(120 + row);
    }
    const std::vector<uint32_t> rows = {1, 4, 7};
    auto selected = select_tensor_rows(source, rows);
    check(selected && selected.value().dtype == DType::MxFp4
              && selected.value().shape == std::vector<uint32_t>{3, 64}
              && selected.value().mxfp4_blocks.size() == 3 * 32
              && selected.value().mxfp4_scales.size() == 3 * 2
              && selected.value().input_column_indices == source.input_column_indices,
          "MXFP4 query/gate row selection lost compact blocks, scales, or input columns");
    for (size_t output_row = 0; output_row < rows.size(); ++output_row)
    {
        const size_t source_row = rows[output_row];
        for (size_t index = 0; index < 32; ++index)
            check(selected.value().mxfp4_blocks[output_row * 32 + index] == source.mxfp4_blocks[source_row * 32 + index],
                  "MXFP4 query/gate row selection changed packed codes");
        for (size_t block = 0; block < 2; ++block)
            check(selected.value().mxfp4_scales[output_row * 2 + block] == source.mxfp4_scales[source_row * 2 + block],
                  "MXFP4 query/gate row selection separated block scales from their codes");
    }
    source.input_column_indices[1] = source.input_column_indices[0];
    check(!select_tensor_rows(source, rows), "MXFP4 query/gate row selection accepted a duplicate input column");
}

} // namespace moe
} // namespace ncnn

int main()
{
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const ncnn::moe::FilePath root = ncnn::moe::fs_temp_directory() / ("ncnn-moe-qwen-dense-" + std::to_string(unique));
    try
    {
        ncnn::moe::fs_create_directories(root);
        ncnn::moe::check_mxfp4_row_selection();
        ncnn::moe::run_dense_package(root / "tied", true);
        ncnn::moe::run_dense_package(root / "untied", false);
        ncnn::moe::run_dense_package(root / "quantized", false, true);
        ncnn::moe::run_dense_package(root / "q8", false, true, ncnn::moe::DType::Q8_0);
        const auto gpus = ncnn::moe::get_gpu_infos();
        size_t tested_devices = 0;
        size_t cached_devices = 0;
        for (const auto& gpu : gpus)
        {
#if NCNN_MOE_WITH_VULKAN
            ncnn::moe::test_expert_bank_budget(root / ("bank-device-" + std::to_string(gpu.device_index)), gpu);
#endif
            if (ncnn::moe::test_partial_gpu_budget(root / ("budget-device-" + std::to_string(gpu.device_index)), gpu))
                ++tested_devices;
            if (ncnn::moe::test_dynamic_gpu_cache(root / ("cache-device-" + std::to_string(gpu.device_index)), gpu))
                ++cached_devices;
        }
        std::cout << "Dense GPU budget validation: tested=" << tested_devices
                  << " skipped=" << gpus.size() - tested_devices << '\n';
        std::cout << "Dynamic dense GPU cache validation: tested=" << cached_devices
                  << " skipped=" << gpus.size() - cached_devices << '\n';
        if (gpus.empty())
            std::cout << "SKIP dense GPU budget: no Vulkan device is available\n";
        ncnn::moe::fs_remove_all(root);
        return 0;
    }
    catch (const std::exception& error)
    {
        ncnn::moe::fs_remove_all(root);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
