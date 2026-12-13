#include "test_runtime_decls.h"
#include "test_runtime_support.h"

#include "backends/vulkan/layer/gateddeltanet_vulkan.h"
#include "backends/vulkan/layer/gatedresidual_vulkan.h"
#include "backends/vulkan/layer/qsaattention_vulkan.h"
#include "backends/vulkan/net/residual_layer.h"
#include "models/tensornames.h"
#include "multimodal/mm.h"

namespace ncnn {
namespace moe {

// Qwen4-MoE keeps the Qwen4-Exp text encoder layout (hybrid linear/full
// attention with the QSA indexer and PLE) and adds native MXFP4 Expert
// artifacts with a single gated-residual MTP draft layer. The fixture below
// derives from the Qwen4-Exp package so the shared parser branches are reused,
// then rewrites the model_type and injects the Qwen4-MoE specific MTP, mRoPE
// and vision members. The dimensions are widened to the MXFP4 block size so a
// synthetic sidecar artifact can be validated.
static ModelPackage qwen4_package()
{
    ModelPackage package = qwen4_exp_package();
    package.manifest.model_type = "qwen4_moe";
    std::string& json = package.manifest.raw_json;
    json = std::regex_replace(json,
                              std::regex(R"("model_type"\s*:\s*"qwen4_exp")"),
                              R"("model_type": "qwen4_moe")");
    json = std::regex_replace(json,
                              std::regex(R"("partial_rotary_factor"\s*:\s*0\.5)"),
                              R"("partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0], "mrope_interleaved": true)");
    json = std::regex_replace(json,
                              std::regex(R"("mtp"\s*:\s*\{[^{}]*\})"),
                              R"("mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"], "rope_theta": 10000.0})");
    json = std::regex_replace(json,
                              std::regex(R"("mtp_num_hidden_layers"\s*:\s*1)"),
                              R"("mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false)");
    for (const auto& replacement : std::vector<std::pair<const char*, const char*>>{
             {R"("hidden_size"\s*:\s*16)", R"("hidden_size": 32)"},
             {R"("moe_intermediate_size"\s*:\s*4)", R"("moe_intermediate_size": 32)"},
             {R"("shared_expert_intermediate_size"\s*:\s*4)", R"("shared_expert_intermediate_size": 32)"},
             {R"("ple_embed_dim"\s*:\s*16)", R"("ple_embed_dim": 32)"},
         })
    {
        json = std::regex_replace(json, std::regex(replacement.first), replacement.second);
    }
    const size_t outer_object_end = json.rfind('}');
    check(outer_object_end != std::string::npos);
    json.insert(outer_object_end,
                R"(,"vision_config": {"depth": 2, "hidden_size": 32, "num_heads": 2, "intermediate_size": 32,)"
                R"( "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,)"
                R"( "out_hidden_size": 32, "num_position_embeddings": 4, "layer_norm_epsilon": 0.000001,)"
                R"( "rope_theta": 10000.0})");
    return package;
}

// Writes the checkpoint manifest plus a synthetic `ncnn-moe-qwen4-mxfp4`
// sidecar. Qwen4-MoE validates one MXFP4 bank per text layer and one bank per
// MTP layer, and the artifact identity binds the exact manifest and index
// bytes, so the caller must pass the already final manifest.
static void write_artifact(ModelPackage& package,
                           const std::filesystem::path& root,
                           bool include_mtp_banks = true)
{
    constexpr uint32_t layer_count = 4;
    constexpr uint32_t mtp_layer_count = 1;
    constexpr uint32_t expert_count = 4;
    constexpr uint32_t hidden_size = 32;
    constexpr uint32_t intermediate_size = 32;
    constexpr const char* artifact_namespace = "__ncnn_moe_qwen4_mxfp4__";
    package.root = root;
    const std::string index_json = "{}\n";
    {
        std::ofstream config(root / "config.json", std::ios::binary);
        config << package.manifest.raw_json;
    }
    {
        std::ofstream index(root / "model.safetensors.index.json", std::ios::binary);
        index << index_json;
    }
    write_test_safetensors(root / "model.safetensors",
                           R"({"format":"ncnn-moe-qwen4-moe-test-v1"})",
                           {{"mtp.layers.0.self_attn.q_proj.weight", {1}}});

    std::ostringstream identity;
    identity << artifact_namespace << ".identity.v1."
             << layer_count << '.' << mtp_layer_count << '.'
             << expert_count << '.' << hidden_size << '.' << intermediate_size << '.'
             << std::hex << std::setfill('0') << std::setw(16)
             << test_fnv1a64(package.manifest.raw_json) << '.'
             << std::setw(16) << test_fnv1a64(index_json);

    std::vector<std::pair<std::string, std::vector<uint32_t>>> tensors;
    tensors.emplace_back(identity.str(), std::vector<uint32_t>{0});
    const auto add_bank = [&](const std::string& prefix) {
        tensors.emplace_back(prefix + "gate_up.blocks",
                             std::vector<uint32_t>{expert_count, intermediate_size * 2, hidden_size / 32, 16});
        tensors.emplace_back(prefix + "gate_up.scales",
                             std::vector<uint32_t>{expert_count, intermediate_size * 2, hidden_size / 32});
        tensors.emplace_back(prefix + "down.blocks",
                             std::vector<uint32_t>{expert_count, hidden_size, intermediate_size / 32, 16});
        tensors.emplace_back(prefix + "down.scales",
                             std::vector<uint32_t>{expert_count, hidden_size, intermediate_size / 32});
    };
    for (uint32_t layer_id = 0; layer_id < layer_count; ++layer_id)
    {
        add_bank(std::string(artifact_namespace) + ".layers." + std::to_string(layer_id) + ".experts.");
    }
    if (include_mtp_banks)
    {
        for (uint32_t layer_id = 0; layer_id < mtp_layer_count; ++layer_id)
        {
            add_bank(std::string(artifact_namespace) + ".mtp.layers." + std::to_string(layer_id) + ".experts.");
        }
    }
    write_test_safetensors(root / "ncnn-moe-qwen4-mxfp4.safetensors",
                           R"({"format":"ncnn-moe-qwen4-moe-test-v1"})", tensors);
}

static void add_bf16(WeightMapping& mapping,
                     const std::string& name,
                     std::vector<uint32_t> shape)
{
    TensorData tensor;
    tensor.dtype = DType::BFloat16;
    tensor.shape = std::move(shape);
    tensor.bfloat16_data.assign(tensor.element_count(), float_to_bfloat16(0.0f));
    check(mapping.emplace(name, std::move(tensor)).second);
}

// Target names bound by the gated-residual MTP branch of
// src/graph/compiler_speculative.cpp. The MTP draft layer reuses the last full
// QSA attention template and keeps a single fused gate/up Expert projection.
static void add_mtp_mapping(WeightMapping& mapping,
                            const MoeModelDescriptor& descriptor)
{
    const uint32_t hidden_size = descriptor.hidden_size;
    const uint32_t expanded_size = descriptor.hyper_connection_multiplier * hidden_size;
    const uint32_t low_rank = descriptor.hyper_connection_low_rank;
    const MoeDescriptor& moe = descriptor.layers.back().moe;
    const AttentionDescriptor* attention = nullptr;
    for (const LayerDescriptor& layer : descriptor.layers)
    {
        if (layer.attention.kind == AttentionKind::Standard
            && has_flag(layer.attention.flags, AttentionDescriptorQsa))
        {
            attention = &layer.attention;
        }
    }
    check(attention != nullptr);
    const uint32_t query_size = attention->head_count * attention->head_dimension;
    const uint32_t key_value_size = attention->kv_head_count * attention->head_dimension;

    add_bf16(mapping, "speculative.mtp.embedding_norm.weight", {hidden_size});
    add_bf16(mapping, "speculative.mtp.hidden_norm.weight", {expanded_size});
    add_bf16(mapping, "speculative.mtp.fc_embedding.weight", {hidden_size, hidden_size});
    add_bf16(mapping, "speculative.mtp.fc_hidden.weight", {hidden_size, hidden_size});
    add_bf16(mapping, "speculative.gated_residual.head.norm.weight", {expanded_size});
    add_bf16(mapping, "speculative.gated_residual.head.mix_down.weight",
             {low_rank, expanded_size});
    add_bf16(mapping, "speculative.gated_residual.head.mix_up.weight",
             {expanded_size, low_rank});

    const std::string layer_prefix = speculative_layer_prefix(0);
    for (const char* block : {"attention", "ffn"})
    {
        const std::string prefix = layer_prefix + "gated_residual." + block + ".";
        add_bf16(mapping, prefix + "norm.weight", {expanded_size});
        add_bf16(mapping, prefix + "mix_down.weight", {low_rank, expanded_size});
        add_bf16(mapping, prefix + "mix_up.weight", {expanded_size, low_rank});
        add_bf16(mapping, prefix + "inject.weight",
                 {descriptor.hyper_connection_multiplier, expanded_size});
    }
    add_bf16(mapping, layer_prefix + "router.weight", {moe.expert_count, hidden_size});
    add_bf16(mapping, layer_prefix + "shared_expert.gate.weight",
             {moe.intermediate_size, hidden_size});
    add_bf16(mapping, layer_prefix + "shared_expert.up.weight",
             {moe.intermediate_size, hidden_size});
    add_bf16(mapping, layer_prefix + "shared_expert.down.weight",
             {hidden_size, moe.intermediate_size});
    add_bf16(mapping, layer_prefix + "shared_expert.router_gate.weight",
             {1, hidden_size});

    add_bf16(mapping, layer_prefix + "attention.query.weight",
             {query_size, hidden_size});
    add_bf16(mapping, layer_prefix + "attention.key.weight",
             {key_value_size, hidden_size});
    add_bf16(mapping, layer_prefix + "attention.value.weight",
             {key_value_size, hidden_size});
    add_bf16(mapping, layer_prefix + "attention.output.weight",
             {hidden_size, query_size});
    add_bf16(mapping, layer_prefix + "attention.output_gate.weight",
             {query_size, hidden_size});
    add_bf16(mapping, layer_prefix + "attention.query_norm.weight",
             {attention->head_dimension});
    add_bf16(mapping, layer_prefix + "attention.key_norm.weight",
             {attention->head_dimension});
    add_bf16(mapping,
             layer_prefix + "attention.qsa.query_key.weight",
             {(attention->index_head_count + 1) * attention->index_head_dimension,
              hidden_size});
    add_bf16(mapping, layer_prefix + "attention.qsa.query_norm.weight",
             {attention->index_head_dimension});
    add_bf16(mapping, layer_prefix + "attention.qsa.key_norm.weight",
             {attention->index_head_dimension});
    for (uint32_t expert_id = 0; expert_id < moe.expert_count; ++expert_id)
    {
        const std::string expert = speculative_expert_prefix(0, expert_id);
        add_bf16(mapping, expert + "gate_up.weight",
                 {moe.intermediate_size * 2, hidden_size});
        add_bf16(mapping, expert + "down.weight",
                 {hidden_size, moe.intermediate_size});
    }
}

void test_qwen4_moe_hybrid_mxfp4_and_mtp()
{
    Qwen4ExpModelAdapter adapter;
    ScopedTestDirectory artifact_directory("ncnn_moe_qwen4_moe_artifact_test_");
    ModelPackage package = qwen4_package();
    write_artifact(package, artifact_directory.path());

    auto parsed = adapter.parse_model(package);
    if (!parsed)
        throw std::runtime_error("Qwen4-MoE parse failed: " + parsed.error().message);
    const MoeModelDescriptor& descriptor = parsed.value();
    check(descriptor.model_type == "qwen4_moe");
    check(descriptor.activation_dtype == DType::BFloat16);
    check(descriptor.kv_cache_dtype == DType::BFloat16);
    check(descriptor.hyper_connection_kind == HyperConnectionKind::GatedResidual);
    check(descriptor.hyper_connection_multiplier == 4);
    check(descriptor.speculative_kind == SpeculativeModelKind::Mtp);
    check(descriptor.speculative_layer_count == 1);
    check(descriptor.speculative_block_size == 2);
    check(descriptor.speculative_target_layer_ids.empty());
    check(static_cast<bool>(descriptor.mm_cfg));
    check(descriptor.mm_cfg->enabled());
    check(descriptor.mm_cfg->uses_mrope);

    check(descriptor.layers[0].attention.kind == AttentionKind::GatedDeltaNet);
    check(descriptor.layers[2].attention.kind == AttentionKind::GatedDeltaNet);
    const AttentionDescriptor& full_attention = descriptor.layers[3].attention;
    check(full_attention.kind == AttentionKind::Standard);
    check(has_flag(full_attention.flags, AttentionDescriptorQsa));
    check(has_flag(full_attention.flags, AttentionDescriptorQueryKeyNorm));
    check(has_flag(full_attention.flags, AttentionDescriptorOutputGate));
    check(has_flag(full_attention.flags, AttentionDescriptorMrope));
    check(full_attention.mrope_section[0] == 1);
    check(full_attention.mrope_section[1] == 1);
    check(full_attention.mrope_section[2] == 0);
    check(full_attention.mrope_interleaved == 1);
    check(full_attention.index_head_count == 2);
    check(full_attention.index_head_dimension == 4);
    check(full_attention.index_top_k == 4);

    for (size_t layer_id = 0; layer_id < descriptor.layers.size(); ++layer_id)
    {
        const MoeDescriptor& moe = descriptor.layers[layer_id].moe;
        check(moe.expert_count == 4);
        check(moe.top_k == 2);
        check(moe.intermediate_size == 32);
        check(moe.shared_expert_count == 1);
        check(moe.expert_weight_dtype == DType::MxFp4);
        check(moe.layout == ExpertLayout::PackedGateUpDown);
        check(has_flag(moe.flags, MoeDescriptorSharedExpertGate));
        check(!has_flag(moe.flags, MoeDescriptorFileBackedExperts));
    }

    // The artifact identity binds the manifest and index bytes, so drift in
    // either source must invalidate the sidecar.
    ModelPackage changed_manifest = package;
    changed_manifest.manifest.raw_json += ' ';
    auto changed_manifest_result = adapter.parse_model(changed_manifest);
    check(!changed_manifest_result);
    check(changed_manifest_result.error().code == ErrorCode::InvalidModel);
    {
        std::ofstream changed_index(artifact_directory.path() / "model.safetensors.index.json",
                                    std::ios::binary | std::ios::app);
        changed_index << ' ';
    }
    auto stale_artifact_result = adapter.parse_model(package);
    check(!stale_artifact_result);
    check(stale_artifact_result.error().code == ErrorCode::InvalidModel);

    // Qwen4-MoE requires one MTP bank in the sidecar as well; omitting it must
    // reject the artifact rather than quietly falling back to BF16 Experts.
    ScopedTestDirectory incomplete_artifact_directory("ncnn_moe_qwen4_moe_incomplete_test_");
    ModelPackage incomplete_package = qwen4_package();
    write_artifact(incomplete_package, incomplete_artifact_directory.path(), false);
    auto incomplete_result = adapter.parse_model(incomplete_package);
    check(!incomplete_result);
    check(incomplete_result.error().code == ErrorCode::InvalidModel);
    check(incomplete_result.error().message.find("mtp.layers.0.experts.gate_up.blocks")
          != std::string::npos);

    // The compiled MTP graph must bind its projection, gated-residual and
    // fused-Expert tensors from the canonical adapter mapping. The draft layer
    // reuses the full-attention template, so compile the parsed descriptor with
    // BF16 Experts to exercise the mapping without duplicating the sidecar.
    MoeModelDescriptor compile_descriptor = descriptor;
    for (LayerDescriptor& layer : compile_descriptor.layers)
    {
        layer.moe.expert_weight_dtype = DType::BFloat16;
        layer.moe.flags &= ~MoeDescriptorFileBackedExperts;
    }
    WeightMapping mtp_mapping = qwen4_exp_test_mapping(compile_descriptor);
    add_mtp_mapping(mtp_mapping, compile_descriptor);
    CompiledModel compiled;
    auto compiled_status = compile_model(compile_descriptor, std::move(mtp_mapping), compiled, HybridMode::CpuOnly);
    if (!compiled_status)
        throw std::runtime_error("Qwen4-MoE MTP compilation failed: " + compiled_status.error().message);
    check(compiled.net.layer_plans.size() == descriptor.layers.size());
    check(compiled.descriptor.speculative_kind == SpeculativeModelKind::Mtp);
    const SpeculativeModelPlan& speculative = compiled.speculative;
    check(speculative.kind == SpeculativeModelKind::Mtp);
    check(speculative.block_size == 2);
    check(speculative.enabled());
    check(speculative.target_layer_ids.empty());
    check(speculative.net.layer_plans.size() == 1);
    check(speculative.mtp_embedding_norm_weight != invalid_tensor_handle);
    check(speculative.mtp_hidden_norm_weight != invalid_tensor_handle);
    check(speculative.mtp_fc_embedding_weight != invalid_tensor_handle);
    check(speculative.mtp_fc_hidden_weight != invalid_tensor_handle);
    check(speculative.mtp_input_projection_weight == invalid_tensor_handle);
    check(speculative.gated_residual_head.norm_weight != invalid_tensor_handle);
    check(speculative.gated_residual_head.mix_down_weight != invalid_tensor_handle);
    check(speculative.gated_residual_head.mix_up_weight != invalid_tensor_handle);
    check(speculative.gated_residual_head.inject_weight == invalid_tensor_handle);
    check(compiled.weights.at(speculative.mtp_hidden_norm_weight).shape
          == std::vector<uint32_t>({descriptor.hyper_connection_multiplier * descriptor.hidden_size}));
    check(compiled.weights.at(speculative.mtp_fc_embedding_weight).shape
          == std::vector<uint32_t>({descriptor.hidden_size, descriptor.hidden_size}));
    check(compiled.weights.at(speculative.mtp_fc_embedding_weight).dtype == DType::BFloat16);
    check(compiled.weights.at(speculative.mtp_fc_hidden_weight).dtype == DType::BFloat16);

    const CompiledLayerPlan& draft_layer = speculative.net.layer_plans.front();
    check(draft_layer.layer_id == descriptor.layers.size());
    check(draft_layer.attention.kind == AttentionKind::Standard);
    check(draft_layer.attention.query_weight != invalid_tensor_handle);
    check(draft_layer.attention.key_weight != invalid_tensor_handle);
    check(draft_layer.attention.value_weight != invalid_tensor_handle);
    check(draft_layer.attention.output_weight != invalid_tensor_handle);
    check(draft_layer.attention.output_gate_weight != invalid_tensor_handle);
    check(draft_layer.attention.qsa_query_key_weight != invalid_tensor_handle);
    check(draft_layer.attention_gated_residual.inject_weight != invalid_tensor_handle);
    check(draft_layer.ffn_gated_residual.inject_weight != invalid_tensor_handle);
    check(draft_layer.moe.router_weight != invalid_tensor_handle);
    check(draft_layer.moe.shared_expert.gate_weight != invalid_tensor_handle);
    check(draft_layer.moe.shared_expert_gate_weight != invalid_tensor_handle);
    check(draft_layer.moe.experts.size() == descriptor.layers.back().moe.expert_count);
    for (const ExpertPlan& expert : draft_layer.moe.experts)
    {
        check(expert.gate_up_weight != invalid_tensor_handle);
        check(expert.down_weight != invalid_tensor_handle);
        check(compiled.weights.at(expert.gate_up_weight).shape
              == std::vector<uint32_t>({descriptor.layers.back().moe.intermediate_size * 2,
                                        descriptor.hidden_size}));
        check(compiled.weights.at(expert.down_weight).shape
              == std::vector<uint32_t>({descriptor.hidden_size,
                                        descriptor.layers.back().moe.intermediate_size}));
        check(compiled.weights.at(expert.gate_up_weight).dtype == DType::BFloat16);
    }

    WeightMapping missing_mtp_mapping = qwen4_exp_test_mapping(compile_descriptor);
    add_mtp_mapping(missing_mtp_mapping, compile_descriptor);
    missing_mtp_mapping.erase("speculative.mtp.fc_hidden.weight");
    CompiledModel missing_mtp;
    auto missing_mtp_status = compile_model(compile_descriptor,
                                            std::move(missing_mtp_mapping),
                                            missing_mtp,
                                            HybridMode::CpuOnly);
    check(!missing_mtp_status);
    check(missing_mtp_status.error().code == ErrorCode::InvalidModel);
    check(missing_mtp_status.error().message == "missing tensor: speculative.mtp.fc_hidden.weight");

    // File-backed MXFP4 Experts, including the MTP bank, join into the on-demand
    // storage plan; hybrid execution additionally reserves the GPU staging
    // cache and must still admit the same working set.
    auto artifact_archive = SafetensorsArchive::open_file(artifact_directory.path() / "ncnn-moe-qwen4-mxfp4.safetensors");
    check(static_cast<bool>(artifact_archive));
    WeightMapping artifact_experts;
    for (size_t layer_id = 0; layer_id < descriptor.layers.size(); ++layer_id)
    {
        const MoeDescriptor& layer_moe = descriptor.layers[layer_id].moe;
        const std::string source = "__ncnn_moe_qwen4_mxfp4__.layers." + std::to_string(layer_id) + ".experts.";
        for (uint32_t expert_id = 0; expert_id < layer_moe.expert_count; ++expert_id)
        {
            const std::string target = "layers." + std::to_string(layer_id)
                                       + ".experts." + std::to_string(expert_id) + ".";
            check(static_cast<bool>(add_mxfp4_expert(artifact_experts,
                                                     artifact_archive.value(),
                                                     target + "gate_up.weight",
                                                     source + "gate_up.blocks",
                                                     source + "gate_up.scales",
                                                     expert_id,
                                                     layer_moe.intermediate_size * 2,
                                                     descriptor.hidden_size,
                                                     SafetensorLoadDeferMxfp4Data)));
            check(static_cast<bool>(add_mxfp4_expert(artifact_experts,
                                                     artifact_archive.value(),
                                                     target + "down.weight",
                                                     source + "down.blocks",
                                                     source + "down.scales",
                                                     expert_id,
                                                     descriptor.hidden_size,
                                                     layer_moe.intermediate_size,
                                                     SafetensorLoadDeferMxfp4Data)));
        }
    }
    // The MTP draft layer owns a separate Expert bank in the same sidecar.
    const MoeDescriptor& mtp_moe = descriptor.layers.back().moe;
    const std::string mtp_source = "__ncnn_moe_qwen4_mxfp4__.mtp.layers.0.experts.";
    for (uint32_t expert_id = 0; expert_id < mtp_moe.expert_count; ++expert_id)
    {
        const std::string target = speculative_expert_prefix(0, expert_id);
        check(static_cast<bool>(add_mxfp4_expert(artifact_experts,
                                                 artifact_archive.value(),
                                                 target + "gate_up.weight",
                                                 mtp_source + "gate_up.blocks",
                                                 mtp_source + "gate_up.scales",
                                                 expert_id,
                                                 mtp_moe.intermediate_size * 2,
                                                 descriptor.hidden_size,
                                                 SafetensorLoadDeferMxfp4Data)));
        check(static_cast<bool>(add_mxfp4_expert(artifact_experts,
                                                 artifact_archive.value(),
                                                 target + "down.weight",
                                                 mtp_source + "down.blocks",
                                                 mtp_source + "down.scales",
                                                 expert_id,
                                                 descriptor.hidden_size,
                                                 mtp_moe.intermediate_size,
                                                 SafetensorLoadDeferMxfp4Data)));
    }
    MoeModelDescriptor artifact_storage = descriptor;
    normalize_expert_storage(artifact_storage, artifact_experts);
    for (const LayerDescriptor& layer : artifact_storage.layers)
        check(has_flag(layer.moe.flags, MoeDescriptorFileBackedExperts));

    Option on_demand;
    on_demand.expert_memory_mode = ExpertMemoryMode::OnDemand;
    on_demand.expert_cache_size = 4096;
    auto artifact_memory = plan_model_memory(artifact_storage,
                                             on_demand,
                                             UINT64_C(8) * 1024 * 1024 * 1024,
                                             false,
                                             0,
                                             false,
                                             &artifact_experts);
    check(static_cast<bool>(artifact_memory));
    check(artifact_memory.value().selected_mode == ExpertMemoryMode::OnDemand);
    check(artifact_memory.value().expert_cache_size
          >= artifact_memory.value().minimum_active_expert_size);
    check(artifact_memory.value().estimated_expert_size > 0);

    Option hybrid_memory_options = on_demand;
    hybrid_memory_options.hybrid_mode = HybridMode::HybridExperts;
    hybrid_memory_options.expert_gpu_cache_size = 8 * 1024 * 1024;
    auto hybrid_memory = plan_model_memory(artifact_storage,
                                           hybrid_memory_options,
                                           UINT64_C(8) * 1024 * 1024 * 1024,
                                           true,
                                           0,
                                           false,
                                           &artifact_experts);
    check(static_cast<bool>(hybrid_memory));
    check(hybrid_memory.value().selected_mode == ExpertMemoryMode::OnDemand);
    check(hybrid_memory.value().expert_pair_size == artifact_memory.value().expert_pair_size);
    check(hybrid_memory.value().minimum_active_expert_size
          == artifact_memory.value().minimum_active_expert_size);

    // Without a weights mapping the planner estimates from the descriptor, and
    // the MTP draft layer contributes one more demand-paged bank per Expert.
    auto speculative_memory = plan_model_memory(artifact_storage,
                                                hybrid_memory_options,
                                                UINT64_C(8) * 1024 * 1024 * 1024,
                                                true);
    check(static_cast<bool>(speculative_memory));
    check(speculative_memory.value().estimated_expert_size
          == speculative_memory.value().expert_pair_size
                 * (descriptor.layers.size() + descriptor.speculative_layer_count)
                 * descriptor.layers.back().moe.expert_count);

    MoeModelDescriptor bfloat16_storage = artifact_storage;
    for (LayerDescriptor& layer : bfloat16_storage.layers)
    {
        layer.moe.expert_weight_dtype = DType::BFloat16;
        layer.moe.flags &= ~MoeDescriptorFileBackedExperts;
    }
    auto unsupported_on_demand = plan_model_memory(bfloat16_storage,
                                                   on_demand,
                                                   UINT64_C(8) * 1024 * 1024 * 1024);
    check(!unsupported_on_demand);
    check(unsupported_on_demand.error().code == ErrorCode::UnsupportedModel);
}

#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN

// Records one QSA attention block on a fresh cache and downloads the projected
// output. The caller must have acquired ctx; the helper owns the command lock,
// command submission, and cache commit before returning.
static void run_qsa(const std::shared_ptr<QsaAttention_vulkan>& attention,
                    const std::shared_ptr<VulkanContext>& context,
                    uint32_t hidden_size,
                    const ActivationBuffer& input,
                    std::span<const int64_t> mrope_positions,
                    ActivationBuffer& output)
{
    ncnn::Option opt = make_vk_opt(*context);
    LayerCache cache;
    QsaAttentionWork_vulkan work;
    ActivationBuffer result;
    {
        const std::lock_guard<std::mutex> lock(context->command_mutex());
        ncnn::VkCompute command(context->device());
        ncnn::VkMat upload_staging;
        ncnn::VkMat input_gpu;
        ncnn::VkMat output_gpu;
        ncnn::VkMat download_staging;
        if (!fill_staging_upload(input, upload_staging, context->staging_allocator()))
            throw std::runtime_error("Qwen4-MoE QSA Vulkan input staging failed");
        if (!record_mapped_act_upload(upload_staging, input_gpu, command, context->device(), opt, DType::Float32))
            throw std::runtime_error("Qwen4-MoE QSA Vulkan input upload failed");
        if (!attention->record_forward(input_gpu, cache, 0, output_gpu, command, work, mrope_positions))
            throw std::runtime_error("Qwen4-MoE QSA Vulkan recording failed");
        if (!prepare_staging_batch(download_staging, input.rows(), hidden_size, context->staging_allocator()))
            throw std::runtime_error("Qwen4-MoE QSA Vulkan output staging failed");
        if (!record_staging_download(output_gpu, input.rows(), hidden_size, download_staging,
                                     command, context->device(), opt))
            throw std::runtime_error("Qwen4-MoE QSA Vulkan output download recording failed");
        if (submit_wait(command, context->device()) != 0)
        {
            cache.vulkan_attention_state_unknown = true;
            throw std::runtime_error("Qwen4-MoE QSA Vulkan submission failed");
        }
        if (!work.commit())
            throw std::runtime_error("Qwen4-MoE QSA Vulkan cache commit failed");
        result.reset(input.rows(), hidden_size, false);
        if (!copy_staging_to_cpu_batch(download_staging, result))
            throw std::runtime_error("Qwen4-MoE QSA Vulkan output download failed");
    }
    check(cache.token_count == input.rows());
    output = std::move(result);
}

#endif // NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN

void test_qwen4_moe_mrope_vulkan()
{
#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
    TestRuntime runtime;
    if (!has_usable_vulkan_device(runtime.info(), RuntimeVulkan))
        return;

    Qwen4ExpModelAdapter adapter;
    auto parsed = adapter.parse_model(qwen4_package());
    check(static_cast<bool>(parsed));
    MoeModelDescriptor descriptor = parsed.value();
    descriptor.speculative_kind = SpeculativeModelKind::None;
    descriptor.speculative_layer_count = 0;
    descriptor.speculative_block_size = 0;

    WeightMapping mapping = qwen4_exp_test_mapping(descriptor);
    for (const char* name : {"query", "key", "value", "output", "output_gate", "qsa.query_key"})
    {
        TensorData& tensor = mapping.at(std::string("layers.3.attention.") + name + ".weight");
        for (size_t index = 0; index < tensor.bfloat16_data.size(); ++index)
        {
            const int value = static_cast<int>((index * 7 + 3) % 17) - 8;
            tensor.bfloat16_data[index] = float_to_bfloat16(static_cast<float>(value) / 32.0f);
        }
    }
    CompiledModel cpu_model;
    auto compiled = compile_model(descriptor, std::move(mapping), cpu_model, HybridMode::CpuOnly);
    if (!compiled)
        throw std::runtime_error("Qwen4-MoE mRoPE CPU compilation failed: " + compiled.error().message);
    const AttentionBlockPlan& plan = cpu_model.net.layer_plans[3].attention;
    check(has_flag(plan.flags, AttentionBlockMrope));
    check(has_flag(plan.flags, AttentionBlockQsa));
    check(plan.head_count == 2);
    check(plan.head_dimension == 8);
    check(plan.rope_head_dimension == 4);
    check(plan.kv_cache_dtype == DType::BFloat16);
    check(plan.index_top_k == 4);

    constexpr size_t row_count = 4;
    ActivationBuffer input(row_count, descriptor.hidden_size);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < input.columns(); ++column)
        {
            input.row(row)[column] = static_cast<float>(static_cast<int>((row * 5 + column * 3) % 19) - 9) / 8.0f;
        }
    }
    // Temporal, height and width positions are interleaved per token; the
    // configured [1, 1, 0] sections rotate the first pair temporally and the
    // second pair by the height position.
    const std::vector<int64_t> mrope_positions = {
        0,
        0,
        0,
        1,
        2,
        3,
        5,
        7,
        11,
        9,
        13,
        17,
    };
    LayerCache cpu_mrope_cache;
    AttentionScratch cpu_mrope_scratch;
    ActivationBuffer cpu_mrope_output;
    auto cpu_mrope = forward_attention(cpu_model.weights,
                                       cpu_model.operators,
                                       plan,
                                       ExecutionBackend::Cpu,
                                       0,
                                       cpu_mrope_cache,
                                       cpu_mrope_scratch,
                                       input,
                                       cpu_mrope_output,
                                       cpu_model.opt.optimization_flags,
                                       mrope_positions);
    if (!cpu_mrope)
        throw std::runtime_error("Qwen4-MoE mRoPE CPU reference failed: " + cpu_mrope.error().message);
    check(cpu_mrope_cache.token_count == row_count);
    check(cpu_mrope_output.rows() == row_count);
    check(cpu_mrope_output.columns() == descriptor.hidden_size);

    LayerCache cpu_text_cache;
    AttentionScratch cpu_text_scratch;
    ActivationBuffer cpu_text_output;
    auto cpu_text = forward_attention(cpu_model.weights,
                                      cpu_model.operators,
                                      plan,
                                      ExecutionBackend::Cpu,
                                      0,
                                      cpu_text_cache,
                                      cpu_text_scratch,
                                      input,
                                      cpu_text_output,
                                      cpu_model.opt.optimization_flags);
    if (!cpu_text)
        throw std::runtime_error("Qwen4-MoE contiguous RoPE CPU reference failed: " + cpu_text.error().message);
    size_t differing_values = 0;
    for (size_t index = 0; index < cpu_text_output.values().size(); ++index)
    {
        if (std::abs(cpu_text_output.values()[index] - cpu_mrope_output.values()[index]) > 1e-3f)
            ++differing_values;
    }
    check(differing_values > 0);

    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    const auto context = VulkanContext::acquire(get_default_gpu_index(),
                                                vulkan_runtime,
                                                g_test_optimization_flags);
    check(static_cast<bool>(context));
    const auto qsa_attention = QsaAttention_vulkan::create(cpu_model.weights,
                                                           plan,
                                                           get_default_gpu_index(),
                                                           vulkan_runtime,
                                                           g_test_optimization_flags);
    check(static_cast<bool>(qsa_attention));

    // A mRoPE span that does not cover exactly three positions per row must be
    // rejected before the command buffer or the cache is touched.
    ncnn::Option opt = make_vk_opt(*context);
    ncnn::VkMat rejected_input;
    {
        const std::lock_guard<std::mutex> lock(context->command_mutex());
        ncnn::VkCompute upload_command(context->device());
        ncnn::VkMat upload_staging;
        check(fill_staging_upload(input, upload_staging, context->staging_allocator()));
        check(record_mapped_act_upload(upload_staging, rejected_input, upload_command,
                                       context->device(), opt, DType::Float32));
        check(submit_wait(upload_command, context->device()) == 0);
    }
    {
        const std::lock_guard<std::mutex> lock(context->command_mutex());
        ncnn::VkCompute command(context->device());
        LayerCache rejected_cache;
        QsaAttentionWork_vulkan rejected_work;
        ncnn::VkMat rejected_output;
        std::vector<int64_t> short_positions(static_cast<size_t>(row_count) * 3 - 1, 0);
        check(!qsa_attention->record_forward(rejected_input, rejected_cache, 0, rejected_output,
                                             command, rejected_work, short_positions));
        std::vector<int64_t> long_positions(static_cast<size_t>(row_count) * 3 + 1, 0);
        check(!qsa_attention->record_forward(rejected_input, rejected_cache, 0, rejected_output,
                                             command, rejected_work, long_positions));
        check(rejected_cache.token_count == 0);
        check(rejected_cache.qsa_device_state == nullptr);
        check(rejected_output.empty());
        check(!rejected_work.commit());
    }

    ActivationBuffer gpu_mrope_output;
    run_qsa(qsa_attention, context, descriptor.hidden_size, input,
            mrope_positions, gpu_mrope_output);
    ActivationBuffer gpu_text_output;
    run_qsa(qsa_attention, context, descriptor.hidden_size, input,
            std::span<const int64_t>{}, gpu_text_output);

    const auto compare_with_cpu = [&](const ActivationBuffer& gpu_output, const ActivationBuffer& cpu_output) {
        check(gpu_output.rows() == row_count);
        check(gpu_output.columns() == descriptor.hidden_size);
        float largest_value = 0.0f;
        for (size_t index = 0; index < gpu_output.values().size(); ++index)
        {
            const float actual = gpu_output.values()[index];
            const float expected = cpu_output.values()[index];
            check(std::isfinite(actual));
            largest_value = std::max(largest_value, std::abs(actual));
            check_near(actual, expected, 0.05f + 0.05f * std::abs(expected));
        }
        check(largest_value > 1e-4f);
    };
    compare_with_cpu(gpu_mrope_output, cpu_mrope_output);
    compare_with_cpu(gpu_text_output, cpu_text_output);
    size_t differing_gpu_values = 0;
    for (size_t index = 0; index < gpu_text_output.values().size(); ++index)
    {
        if (std::abs(gpu_text_output.values()[index] - gpu_mrope_output.values()[index]) > 1e-3f)
            ++differing_gpu_values;
    }
    check(differing_gpu_values > 0);
#endif // NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
}

#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN

// E4M3 keeps three mantissa bits, so these values survive float->FP8 exactly and
// the operator comparison isolates the per-recording activation quantization.
static std::vector<float> exact_float8_values(size_t count, uint32_t seed)
{
    static const float pool[11] = {0.5f, -0.25f, 0.125f, -0.5f, 0.25f, -0.125f,
                                   0.0625f, -0.0625f, 0.375f, -0.375f, 0.0f};
    std::vector<float> values(count);
    for (size_t index = 0; index < count; ++index)
        values[index] = pool[(index * 7u + seed) % 11u];
    return values;
}

static TensorHandle add_float8_tensor(WeightStore& weights, const std::string& name,
                                      std::vector<uint32_t> shape, const std::vector<float>& values)
{
    TensorData tensor;
    tensor.dtype = DType::Float8E4M3;
    tensor.shape = std::move(shape);
    check(tensor.shape.size() == 2 && tensor.shape[1] % 128 == 0);
    const size_t element_count = tensor.element_count();
    check(values.size() == element_count);
    tensor.quantized_data.resize(element_count);
    for (size_t index = 0; index < element_count; ++index)
        tensor.quantized_data[index] = float_to_float8_e4m3(values[index]);
    const uint32_t input_blocks = tensor.shape[1] / 128;
    const uint32_t scale_rows = tensor.shape[0] / tensor.float8_scale_row_size
                                + (tensor.shape[0] % tensor.float8_scale_row_size != 0);
    tensor.quantization_scales.assign(static_cast<size_t>(input_blocks) * scale_rows, 1.0f);
    auto added = weights.add(name, std::move(tensor));
    check(static_cast<bool>(added));
    return added.value();
}

static TensorHandle add_q8_0_tensor(WeightStore& weights, const std::string& name,
                                    std::vector<uint32_t> shape, uint32_t seed)
{
    TensorData tensor;
    tensor.dtype = DType::Q8_0;
    tensor.shape = std::move(shape);
    const size_t element_count = tensor.element_count();
    check(element_count % 32 == 0 && !tensor.shape.empty() && tensor.shape[1] % 32 == 0);
    tensor.quantized_data.resize(element_count / 32 * 34);
    for (size_t block = 0; block < element_count / 32; ++block)
    {
        uint8_t* encoded = tensor.quantized_data.data() + block * 34;
        encoded[0] = 0x00;
        encoded[1] = 0x3c; // fp16 1.0
        for (uint32_t lane = 0; lane < 32; ++lane)
        {
            encoded[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((block * 13 + lane * 5 + seed) % 33) - 16));
        }
    }
    auto added = weights.add(name, std::move(tensor));
    check(static_cast<bool>(added));
    return added.value();
}

static std::vector<uint8_t> synthetic_kquant_rows(DType dtype, uint32_t rows, uint32_t columns)
{
    const size_t block_bytes = qnk_block_bytes(dtype);
    const uint32_t block_count = columns / qnk_block_elements;
    std::vector<uint8_t> raw(static_cast<size_t>(qnk_storage_bytes(dtype, rows, columns)));
    for (uint32_t row = 0; row < rows; ++row)
    {
        for (uint32_t block = 0; block < block_count; ++block)
        {
            uint8_t* encoded = raw.data() + (static_cast<size_t>(row) * block_count + block) * block_bytes;
            for (size_t byte = 0; byte < block_bytes; ++byte)
                encoded[byte] = static_cast<uint8_t>((byte * 37u + row * 11u + block * 5u) & 0xffu);
            // Scale metadata stays finite; the remaining random bytes exercise
            // the nibble, high-bit and sign decoder paths.
            if (dtype == DType::Q2K)
            {
                encoded[80] = 0x00;
                encoded[81] = 0x3c;
                encoded[82] = 0x00;
                encoded[83] = 0x00;
            }
            else if (dtype == DType::Q3K)
            {
                encoded[108] = 0x00;
                encoded[109] = 0x3c;
            }
            else if (dtype == DType::Q4K || dtype == DType::Q5K)
            {
                encoded[0] = 0x00;
                encoded[1] = 0x3c;
                encoded[2] = 0x00;
                encoded[3] = 0x00;
            }
            else if (dtype == DType::Q8_0)
            {
                encoded[0] = 0x00;
                encoded[1] = 0x3c;
            }
            else if (dtype == DType::Q6K)
            {
                encoded[208] = 0x00;
                encoded[209] = 0x3c;
            }
            else if (dtype == DType::Q8K)
            {
                encoded[0] = 0x00;
                encoded[1] = 0x00;
                encoded[2] = 0x80;
                encoded[3] = 0x3f;
            }
        }
    }
    return raw;
}

#endif // NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN

#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN

// One weight-set variant of the architecture projection test. The all-FP8 layer
// keeps every QSA and DeltaNet projection on the blockwise FP8 macro operator;
// the mixed layer keeps the QSA index projection and the DeltaNet z/alpha
// projections on Q8_0 so every slot resolves from its own weight dtype.
struct Fp8ArchitectureVariant
{
    const char* name;
    bool mixed;
    uint32_t qsa_seed;   // Query/key/value/output FP8 seeds are qsa_seed + 0..3.
    uint32_t index_seed; // Q8_0 block seed when mixed, FP8 weight seed otherwise.
    uint32_t delta_seed; // qkv/beta/output FP8 seeds are delta_seed + 0, 2, 4.
    uint32_t z_seed;     // Q8_0 block seed when mixed; unused for all-FP8.
    uint32_t alpha_seed; // Q8_0 block seed when mixed; unused for all-FP8.
};

static const Fp8ArchitectureVariant kFp8ArchitectureVariants[] = {
    {"all-FP8", false, 1, 5, 6, 0, 0},
    {"mixed", true, 21, 7, 31, 11, 12},
};

// Runs one weight-set variant end to end. Both variants share the QSA and Gated
// DeltaNet plans, the exact-FP8 weight helper, the input fixtures and the CPU
// reference, and both assert the same numerical contracts against the GPU.
static void run_fp8_architecture_variant(const Fp8ArchitectureVariant& variant,
                                         const VulkanRuntimePtr& vulkan_runtime,
                                         const std::shared_ptr<VulkanContext>& context)
{
    const std::string prefix = variant.mixed ? "mixed_" : "fp8_";

    // QSA: hidden = 128 keeps every FP8 projection input 128-block aligned.
    // Query/key/value/output cover [128,128] and the fused index projection
    // covers index_query_key [192,128].
    WeightStore weights;
    CompiledOperatorTable operators;
    AttentionBlockPlan plan;
    plan.norm_epsilon = 1e-6f;
    plan.kv_cache_dtype = DType::BFloat16;
    plan.kind = AttentionKind::Standard;
    plan.head_count = 2;
    plan.kv_head_count = 2;
    plan.head_dimension = 64;
    plan.value_head_dimension = 64;
    plan.rope_head_dimension = 0;
    plan.rope_theta = 10000.0f;
    plan.rope_scaling_factor = 1.0f;
    plan.norm_weight_offset = 1.0f;
    plan.index_head_count = 2;
    plan.index_head_dimension = 64;
    plan.index_top_k = 1;
    plan.compression_ratio = 2;
    plan.flags = AttentionBlockQsa | AttentionBlockExternalResidual | AttentionBlockQueryKeyNorm;
    build_rope_plan(plan);
    constexpr uint32_t hidden = 128;
    constexpr uint32_t head_dimension = 64;
    const uint32_t index_query_key_columns = plan.index_head_count * plan.index_head_dimension
                                             + plan.index_head_dimension;
    plan.query_weight = add_float8_tensor(weights, prefix + "qsa_query", {hidden, hidden},
                                          exact_float8_values(hidden * hidden, variant.qsa_seed));
    plan.key_weight = add_float8_tensor(weights, prefix + "qsa_key", {hidden, hidden},
                                        exact_float8_values(hidden * hidden, variant.qsa_seed + 1));
    plan.value_weight = add_float8_tensor(weights, prefix + "qsa_value", {hidden, hidden},
                                          exact_float8_values(hidden * hidden, variant.qsa_seed + 2));
    plan.output_weight = add_float8_tensor(weights, prefix + "qsa_output", {hidden, hidden},
                                           exact_float8_values(hidden * hidden, variant.qsa_seed + 3));
    if (variant.mixed)
    {
        plan.qsa_query_key_weight = add_q8_0_tensor(weights, prefix + "qsa_query_key",
                                                    {index_query_key_columns, hidden}, variant.index_seed);
    }
    else
    {
        plan.qsa_query_key_weight = add_float8_tensor(weights, prefix + "qsa_query_key",
                                                      {index_query_key_columns, hidden},
                                                      exact_float8_values(index_query_key_columns * hidden,
                                                                          variant.index_seed));
    }
    const std::vector<float> zero_norm(head_dimension, 0.0f);
    plan.query_norm_weight = add_float_tensor(weights, prefix + "qsa_query_norm", {head_dimension}, zero_norm);
    plan.key_norm_weight = add_float_tensor(weights, prefix + "qsa_key_norm", {head_dimension}, zero_norm);
    plan.qsa_query_norm_weight = add_float_tensor(weights, prefix + "qsa_index_query_norm", {head_dimension}, zero_norm);
    plan.qsa_key_norm_weight = add_float_tensor(weights, prefix + "qsa_index_key_norm", {head_dimension}, zero_norm);

    constexpr size_t row_count = 4;
    ActivationBuffer input(row_count, hidden);
    for (size_t row = 0; row < input.rows(); ++row)
    {
        for (uint32_t column = 0; column < input.columns(); ++column)
        {
            input.row(row)[column] = static_cast<float>(static_cast<int>((row * 7 + column * 3) % 9) - 4) / 8.0f;
        }
    }
    LayerCache cpu_cache;
    AttentionScratch cpu_scratch;
    ActivationBuffer cpu_output;
    auto cpu_status = forward_attention(weights, operators, plan, ExecutionBackend::Cpu, 0,
                                        cpu_cache, cpu_scratch, input, cpu_output,
                                        g_test_optimization_flags);
    if (!cpu_status)
    {
        throw std::runtime_error(std::string("FP8 QSA CPU reference failed (") + variant.name + "): "
                                 + cpu_status.error().message);
    }
    check(cpu_output.rows() == row_count && cpu_output.columns() == hidden);

    const auto attention = QsaAttention_vulkan::create(weights, plan, get_default_gpu_index(),
                                                       vulkan_runtime, g_test_optimization_flags);
    if (!attention)
        throw std::runtime_error(std::string("FP8 QSA Vulkan operator creation failed (") + variant.name + ")");
    ActivationBuffer gpu_output;
    run_qsa(attention, context, hidden, input, std::span<const int64_t>{}, gpu_output);
    float largest_qsa_value = 0.0f;
    for (size_t index = 0; index < gpu_output.values().size(); ++index)
    {
        check(std::isfinite(gpu_output.values()[index]));
        largest_qsa_value = std::max(largest_qsa_value, std::abs(gpu_output.values()[index]));
        check_near(gpu_output.values()[index], cpu_output.values()[index],
                   0.05f + 0.05f * std::abs(cpu_output.values()[index]));
    }
    if (!variant.mixed)
        check(largest_qsa_value > 1e-4f);

    // The all-FP8 layer still stages one operator per projection, so replacing
    // the FP8 query with a dense float weight must keep the block creatable;
    // only a dtype without any dense Vulkan operator may fall back to the CPU.
    if (!variant.mixed)
    {
        AttentionBlockPlan staging_plan = plan;
        staging_plan.query_weight = add_float_tensor(weights, prefix + "qsa_dense_query", {hidden, hidden},
                                                     std::vector<float>(hidden * hidden, 0.0f));
        check(static_cast<bool>(QsaAttention_vulkan::create(weights, staging_plan, get_default_gpu_index(),
                                                            vulkan_runtime, g_test_optimization_flags)));
    }

    // Gated DeltaNet: hidden = 128, value size = 128, key size = 16.
    WeightStore delta_weights;
    AttentionBlockPlan delta_plan;
    delta_plan.norm_epsilon = 1e-6f;
    delta_plan.kind = AttentionKind::GatedDeltaNet;
    delta_plan.head_count = 2;
    delta_plan.kv_head_count = 2;
    delta_plan.head_dimension = 8;
    delta_plan.value_head_dimension = 64;
    delta_plan.convolution_kernel_size = 2;
    delta_plan.norm_weight_offset = 1.0f;
    delta_plan.delta_gate_channels = 1;
    delta_plan.delta_lower_bound = 0.0f;
    delta_plan.flags = AttentionBlockExternalResidual;
    constexpr uint32_t delta_hidden = 128;
    const uint32_t key_size = delta_plan.kv_head_count * delta_plan.head_dimension;
    const uint32_t value_size = delta_plan.head_count * delta_plan.value_head_dimension;
    const uint32_t convolution_size = key_size * 2 + value_size;
    const TensorHandle delta_qkv = add_float8_tensor(delta_weights, prefix + "delta_qkv",
                                                     {key_size * 2 + value_size, delta_hidden},
                                                     exact_float8_values((key_size * 2 + value_size) * delta_hidden,
                                                                         variant.delta_seed));
    TensorHandle delta_z;
    TensorHandle delta_alpha;
    if (variant.mixed)
    {
        delta_z = add_q8_0_tensor(delta_weights, prefix + "delta_z", {value_size, delta_hidden}, variant.z_seed);
        delta_alpha = add_q8_0_tensor(delta_weights, prefix + "delta_alpha",
                                      {delta_plan.head_count, delta_hidden}, variant.alpha_seed);
    }
    else
    {
        delta_z = add_float8_tensor(delta_weights, prefix + "delta_z", {value_size, delta_hidden},
                                    exact_float8_values(value_size * delta_hidden, variant.delta_seed + 1));
        delta_alpha = add_float8_tensor(delta_weights, prefix + "delta_alpha",
                                        {delta_plan.head_count, delta_hidden},
                                        exact_float8_values(delta_plan.head_count * delta_hidden,
                                                            variant.delta_seed + 3));
    }
    const TensorHandle delta_beta = add_float8_tensor(delta_weights, prefix + "delta_beta",
                                                      {delta_plan.head_count, delta_hidden},
                                                      exact_float8_values(delta_plan.head_count * delta_hidden,
                                                                          variant.delta_seed + 2));
    const TensorHandle delta_output = add_float8_tensor(delta_weights, prefix + "delta_output",
                                                        {delta_hidden, value_size},
                                                        exact_float8_values(delta_hidden * value_size,
                                                                            variant.delta_seed + 4));
    delta_plan.delta_qkv_weight = delta_qkv;
    delta_plan.delta_z_weight = delta_z;
    delta_plan.delta_beta_weight = delta_beta;
    delta_plan.delta_alpha_weight = delta_alpha;
    delta_plan.output_weight = delta_output;
    std::vector<float> convolution_values(static_cast<size_t>(convolution_size) * delta_plan.convolution_kernel_size);
    for (size_t index = 0; index < convolution_values.size(); ++index)
        convolution_values[index] = static_cast<float>(static_cast<int>((index * 5) % 13) - 6) * 0.03125f;
    delta_plan.delta_convolution_weight = add_float_tensor(delta_weights, prefix + "delta_conv",
                                                           {convolution_size, 1, delta_plan.convolution_kernel_size},
                                                           std::move(convolution_values));
    delta_plan.delta_time_bias = add_float_tensor(delta_weights, prefix + "delta_time_bias",
                                                  {delta_plan.head_count},
                                                  std::vector<float>(delta_plan.head_count, 0.0f));
    delta_plan.delta_decay_log = add_float_tensor(delta_weights, prefix + "delta_decay",
                                                  {delta_plan.head_count},
                                                  std::vector<float>(delta_plan.head_count, 0.0f));
    delta_plan.delta_norm_weight = add_float_tensor(delta_weights, prefix + "delta_norm",
                                                    {delta_plan.value_head_dimension},
                                                    std::vector<float>(delta_plan.value_head_dimension, 1.0f));

    constexpr size_t delta_rows = 3;
    ActivationBuffer delta_input(delta_rows, delta_hidden);
    for (size_t row = 0; row < delta_input.rows(); ++row)
    {
        for (uint32_t column = 0; column < delta_input.columns(); ++column)
        {
            delta_input.row(row)[column] = static_cast<float>(static_cast<int>((row * 11 + column * 5) % 9) - 4) / 8.0f;
        }
    }
    LayerCache cpu_delta_cache;
    GatedDeltaScratch cpu_delta_scratch;
    ActivationBuffer cpu_delta_output;
    auto cpu_delta = forward_gated_delta(delta_weights, operators, delta_plan, ExecutionBackend::Cpu,
                                         cpu_delta_cache, cpu_delta_scratch, delta_input, cpu_delta_output,
                                         g_test_optimization_flags);
    if (!cpu_delta)
    {
        throw std::runtime_error(std::string("FP8 GatedDeltaNet CPU reference failed (") + variant.name + "): "
                                 + cpu_delta.error().message);
    }
    check(cpu_delta_output.rows() == delta_rows && cpu_delta_output.columns() == delta_hidden);

    std::shared_ptr<GatedDeltaNet_vulkan> delta_operator;
    if (variant.mixed)
    {
        // Every projection resolves independently from its own weight dtype.
        GatedDeltaProjectionSet_vulkan projections;
        const TensorHandle projection_handles[4] = {delta_qkv, delta_z, delta_beta, delta_alpha};
        for (size_t index = 0; index < 4; ++index)
        {
            projections.inputs[index] = DenseProjection::create(delta_weights.at(projection_handles[index]),
                                                                nullptr, get_default_gpu_index(),
                                                                vulkan_runtime, g_test_optimization_flags);
            check(projections.inputs[index].valid());
        }
        projections.output = DenseProjection::create(delta_weights.at(delta_output), nullptr,
                                                     get_default_gpu_index(), vulkan_runtime,
                                                     g_test_optimization_flags);
        check(projections.output.valid());
        delta_operator = GatedDeltaNet_vulkan::create_projections(projections,
                                                                  delta_weights.at(delta_plan.delta_convolution_weight),
                                                                  delta_weights.at(delta_plan.delta_time_bias),
                                                                  delta_weights.at(delta_plan.delta_decay_log),
                                                                  delta_weights.at(delta_plan.delta_norm_weight),
                                                                  delta_plan.head_count,
                                                                  delta_plan.kv_head_count,
                                                                  delta_plan.head_dimension,
                                                                  delta_plan.value_head_dimension,
                                                                  delta_plan.convolution_kernel_size,
                                                                  delta_plan.norm_epsilon,
                                                                  false,
                                                                  delta_plan.delta_gate_channels,
                                                                  delta_plan.delta_lower_bound,
                                                                  get_default_gpu_index(), vulkan_runtime,
                                                                  g_test_optimization_flags);
    }
    else
    {
        // The all-FP8 variant resolves every slot to the FP8 macro operator and
        // hands the set to the same entry point as the mixed variant.
        GatedDeltaProjectionSet_vulkan projections;
        const TensorHandle projection_handles[4] = {delta_qkv, delta_z, delta_beta, delta_alpha};
        for (size_t index = 0; index < 4; ++index)
        {
            projections.inputs[index].float8 = Float8Linear_vulkan::create(delta_weights.at(projection_handles[index]),
                                                                           nullptr, 1, get_default_gpu_index(),
                                                                           vulkan_runtime, g_test_optimization_flags);
            check(static_cast<bool>(projections.inputs[index].float8));
        }
        projections.output.float8 = Float8Linear_vulkan::create(delta_weights.at(delta_output), nullptr, 1,
                                                                get_default_gpu_index(), vulkan_runtime,
                                                                g_test_optimization_flags);
        check(static_cast<bool>(projections.output.float8));
        delta_operator = GatedDeltaNet_vulkan::create_projections(projections,
                                                                  delta_weights.at(delta_plan.delta_convolution_weight),
                                                                  delta_weights.at(delta_plan.delta_time_bias),
                                                                  delta_weights.at(delta_plan.delta_decay_log),
                                                                  delta_weights.at(delta_plan.delta_norm_weight),
                                                                  delta_plan.head_count,
                                                                  delta_plan.kv_head_count,
                                                                  delta_plan.head_dimension,
                                                                  delta_plan.value_head_dimension,
                                                                  delta_plan.convolution_kernel_size,
                                                                  delta_plan.norm_epsilon,
                                                                  false,
                                                                  delta_plan.delta_gate_channels,
                                                                  delta_plan.delta_lower_bound,
                                                                  get_default_gpu_index(), vulkan_runtime,
                                                                  g_test_optimization_flags);
    }
    if (!delta_operator)
    {
        throw std::runtime_error(std::string("FP8 GatedDeltaNet Vulkan operator creation failed (")
                                 + variant.name + ")");
    }
    LayerCache gpu_delta_cache;
    ActivationBuffer gpu_delta_output;
    check(delta_operator->forward(delta_input, gpu_delta_cache, gpu_delta_output));
    check(gpu_delta_output.rows() == cpu_delta_output.rows()
          && gpu_delta_output.columns() == cpu_delta_output.columns());
    float largest_delta_value = 0.0f;
    for (size_t index = 0; index < gpu_delta_output.values().size(); ++index)
    {
        check(std::isfinite(gpu_delta_output.values()[index]));
        largest_delta_value = std::max(largest_delta_value, std::abs(gpu_delta_output.values()[index]));
        check_near(gpu_delta_output.values()[index], cpu_delta_output.values()[index],
                   0.02f + 0.05f * std::abs(cpu_delta_output.values()[index]));
    }
    // The all-FP8 layer also pins the output magnitude and the recurrent token
    // count; the mixed variant keeps the same CPU comparison contract.
    if (!variant.mixed)
    {
        check(largest_delta_value > 1e-6f);
        check(gpu_delta_cache.recurrent_tokens == cpu_delta_cache.recurrent_tokens);
    }
}

#endif // NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN

// Both weight-set variants reuse the same QSA and Gated DeltaNet plans, the
// exact-FP8 weight helper and the CPU reference; only the projection dtypes and
// the operator family that resolves them differ.
void test_qwen4_fp8_architecture_projections()
{
#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() == 0)
        return;
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    const auto context = VulkanContext::acquire(get_default_gpu_index(), vulkan_runtime,
                                                g_test_optimization_flags);
    check(static_cast<bool>(context));
    for (const Fp8ArchitectureVariant& variant : kFp8ArchitectureVariants)
        run_fp8_architecture_variant(variant, vulkan_runtime, context);
#endif // NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
}

void test_ple_shard_row_decode()
{
#if NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
    if (get_gpu_count() == 0)
        return;
    const VulkanRuntimePtr vulkan_runtime = create_vulkan_runtime();
    const auto context = VulkanContext::acquire(get_default_gpu_index(), vulkan_runtime,
                                                g_test_optimization_flags);
    check(static_cast<bool>(context));
    ncnn::Option opt = make_vk_opt(*context);
    const auto pipeline = residual_pipeline(context, opt);
    if (!pipeline)
        throw std::runtime_error("PLE row decode pipeline creation failed");

    constexpr uint32_t dimension = 256;
    constexpr uint32_t heads = 2;
    constexpr uint32_t tokens = 2;
    constexpr uint32_t embedding_dimension = heads * dimension;
    constexpr uint32_t table_rows = 4;
    const DType dtypes[3] = {DType::BFloat16, DType::Int4, DType::Int8};
    const uint32_t encodings[3] = {30, 100, 101};
    constexpr uint32_t int4_group_size = 32;
    for (size_t case_index = 0; case_index < 3; ++case_index)
    {
        const DType dtype = dtypes[case_index];
        TensorData table;
        table.dtype = dtype;
        table.shape = {table_rows, dimension};
        if (dtype == DType::BFloat16)
        {
            table.bfloat16_data.resize(table.element_count());
            for (size_t index = 0; index < table.bfloat16_data.size(); ++index)
            {
                table.bfloat16_data[index] = float_to_bfloat16(static_cast<float>(static_cast<int>((index * 5) % 29) - 14)
                                                               * 0.0625f);
            }
        }
        else if (dtype == DType::Int4)
        {
            // PLE INT4 rows carry their affine group metadata inline.
            const size_t groups = (dimension + int4_group_size - 1) / int4_group_size;
            const size_t int4_row_bytes = (dimension + 1) / 2;
            table.quantization_group_size = int4_group_size;
            table.quantized_data.resize(static_cast<size_t>(table_rows) * int4_row_bytes);
            for (size_t index = 0; index < table.quantized_data.size(); ++index)
                table.quantized_data[index] = static_cast<uint8_t>((index * 37u + 11u) & 0xffu);
            table.quantization_scales.resize(static_cast<size_t>(table_rows) * groups);
            for (size_t index = 0; index < table.quantization_scales.size(); ++index)
                table.quantization_scales[index] = 0.0078125f * static_cast<float>(1 + index % 7);
            table.quantization_zero_points.resize(static_cast<size_t>(table_rows) * groups);
            for (size_t index = 0; index < table.quantization_zero_points.size(); ++index)
                table.quantization_zero_points[index] = static_cast<uint8_t>(index % 16);
        }
        else if (dtype == DType::Int8)
        {
            table.int8_data.resize(table.element_count());
            for (size_t index = 0; index < table.int8_data.size(); ++index)
                table.int8_data[index] = static_cast<int8_t>(static_cast<int>((index * 13) % 61) - 30);
            table.quantization_scales.resize(table_rows);
            for (size_t row = 0; row < table_rows; ++row)
                table.quantization_scales[row] = 0.0078125f * static_cast<float>(1 + row % 5);
        }
        else
        {
            table.quantized_data = synthetic_kquant_rows(dtype, table_rows, dimension);
        }

        uint32_t encoding = 0;
        uint32_t stride = 0;
        const uint32_t row_group_size = dtype == DType::Int4 ? int4_group_size : 0;
        check(ple_row_encoding(dtype, dimension, row_group_size, encoding, stride));
        check(encoding == encodings[case_index]);
        const size_t row_bytes = dtype == DType::BFloat16
                                     ? static_cast<size_t>(dimension) * sizeof(uint16_t)
                                 : dtype == DType::Int4
                                     ? (static_cast<size_t>(dimension) + 1) / 2
                                           + ((static_cast<size_t>(dimension) + int4_group_size - 1) / int4_group_size) * 8
                                 : dtype == DType::Int8
                                     ? static_cast<size_t>(dimension) + sizeof(float)
                                     : static_cast<size_t>(qnk_storage_bytes(dtype, 1, dimension));
        check(row_bytes != 0);
        check(stride == static_cast<uint32_t>((row_bytes + 3) / 4 * 4));

        // Mirror the host row packer: selected table rows are copied verbatim
        // into one strided float-blade row per (token, head).
        ActivationBuffer packed;
        packed.reset(tokens * heads, stride / sizeof(float), false);
        for (uint32_t token = 0; token < tokens; ++token)
        {
            for (uint32_t head = 0; head < heads; ++head)
            {
                const uint32_t row = token * heads + head;
                const auto destination = packed.mutable_row_bytes(row);
                if (dtype == DType::Int4)
                {
                    const size_t groups = (dimension + int4_group_size - 1) / int4_group_size;
                    const size_t payload = (dimension + 1) / 2;
                    std::byte* target = destination.data();
                    std::memcpy(target, table.quantized_data.data() + static_cast<size_t>(row) * payload, payload);
                    const float* scales = table.quantization_scales.data() + static_cast<size_t>(row) * groups;
                    const uint8_t* zeros = table.quantization_zero_points.data() + static_cast<size_t>(row) * groups;
                    for (size_t group = 0; group < groups; ++group)
                    {
                        std::memcpy(target + payload + group * sizeof(float), &scales[group], sizeof(float));
                        const float zero = static_cast<float>(zeros[group]);
                        std::memcpy(target + payload + (groups + group) * sizeof(float), &zero, sizeof(float));
                    }
                }
                else if (dtype == DType::Int8)
                {
                    std::byte* target = destination.data();
                    std::memcpy(target, table.int8_data.data() + static_cast<size_t>(row) * dimension, dimension);
                    const float scale = table.quantization_scales[row];
                    std::memcpy(target + dimension, &scale, sizeof(float));
                }
                else
                {
                    const uint8_t* source = dtype == DType::BFloat16
                                                ? reinterpret_cast<const uint8_t*>(table.bfloat16_values().data())
                                                : table.qnk_values().data();
                    check(source != nullptr);
                    std::memcpy(destination.data(), source + static_cast<size_t>(row) * row_bytes, row_bytes);
                }
            }
        }

        ActivationBuffer decoded;
        {
            const std::lock_guard<std::mutex> lock(context->command_mutex());
            ncnn::VkCompute command(context->device());
            ncnn::VkMat upload_staging;
            ncnn::VkMat packed_gpu;
            check(fill_staging_upload(packed, upload_staging, context->staging_allocator()));
            check(record_mapped_act_upload(upload_staging, packed_gpu, command, context->device(),
                                           opt, DType::Float32));
            ncnn::VkMat output_gpu;
            check(residual_allocate(output_gpu, embedding_dimension, tokens, context));
            residual_record(pipeline.get(), 7, embedding_dimension, heads, tokens, embedding_dimension,
                            0.0f, 0.0f,
                            {packed_gpu, packed_gpu, packed_gpu, packed_gpu, packed_gpu, output_gpu,
                             context->iq_grids()},
                            command, encoding, dimension, stride, row_group_size);
            ncnn::VkMat download_staging;
            check(prepare_staging_batch(download_staging, tokens, embedding_dimension,
                                        context->staging_allocator()));
            check(record_staging_download(output_gpu, tokens, embedding_dimension, download_staging,
                                          command, context->device(), opt));
            check(submit_wait(command, context->device()) == 0);
            decoded.reset(tokens, embedding_dimension, false);
            check(copy_staging_to_cpu_batch(download_staging, decoded));
        }
        for (uint32_t token = 0; token < tokens; ++token)
        {
            for (uint32_t head = 0; head < heads; ++head)
            {
                std::vector<float> expected(dimension, 0.0f);
                forward_embedding_row(table, token * heads + head, expected.data());
                for (uint32_t lane = 0; lane < dimension; ++lane)
                {
                    const float expected_value = expected[lane];
                    check_near(decoded.row(token)[head * dimension + lane], expected_value,
                               1e-3f + 1e-3f * std::abs(expected_value));
                }
            }
        }
    }

    // The host mapping rejects row shapes that are not a whole number of native
    // blocks and INT4 rows without a quantization group size.
    uint32_t encoding = 0;
    uint32_t stride = 0;
    check(!ple_row_encoding(DType::Q4K, 100, 0, encoding, stride));
    check(!ple_row_encoding(DType::Int4, dimension, 0, encoding, stride));
    check(ple_row_encoding(DType::Int8, dimension, 0, encoding, stride));
    check(encoding == 101);
#endif // NCNN_MOE_WITH_NCNN && NCNN_MOE_WITH_VULKAN
}

} // namespace moe
} // namespace ncnn
