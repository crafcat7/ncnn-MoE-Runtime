#include "test_runtime_decls.h"
#include "test_runtime_support.h"

#include "backends/vulkan/layer/qsaattention_vulkan.h"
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

static uint64_t fnv1a64(const std::string& text)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    for (unsigned char value : text)
    {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

// Writes a safetensors file whose tensors are all zero-filled U8 buffers. Only
// names, dtypes, shapes and a valid header are needed: the adapter and the
// artifact validator inspect those fields, never the payload contents.
static void write_safetensors(const std::filesystem::path& path,
                              const std::vector<std::pair<std::string, std::vector<uint32_t>>>& tensors)
{
    std::ostringstream header;
    header << R"({"__metadata__":{"format":"ncnn-moe-qwen4-moe-test-v1"})";
    uint64_t data_offset = 0;
    for (const auto& tensor : tensors)
    {
        uint64_t byte_count = 1;
        header << ",\"" << tensor.first << "\":{\"dtype\":\"U8\",\"shape\":[";
        for (size_t index = 0; index < tensor.second.size(); ++index)
        {
            if (index != 0)
                header << ',';
            header << tensor.second[index];
            byte_count *= tensor.second[index];
        }
        header << "],\"data_offsets\":[" << data_offset << ',' << data_offset + byte_count << "]}";
        data_offset += byte_count;
    }
    header << '}';
    std::string encoded_header = header.str();
    encoded_header.append((8 - encoded_header.size() % 8) % 8, ' ');
    std::ofstream artifact(path, std::ios::binary);
    const uint64_t header_bytes = encoded_header.size();
    artifact.write(reinterpret_cast<const char*>(&header_bytes), sizeof(header_bytes));
    artifact.write(encoded_header.data(), static_cast<std::streamsize>(encoded_header.size()));
    std::array<char, 4096> zeros = {};
    for (uint64_t written = 0; written < data_offset;)
    {
        const uint64_t count = std::min<uint64_t>(zeros.size(), data_offset - written);
        artifact.write(zeros.data(), static_cast<std::streamsize>(count));
        written += count;
    }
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
    write_safetensors(root / "model.safetensors",
                      {{"mtp.layers.0.self_attn.q_proj.weight", {1}}});

    std::ostringstream identity;
    identity << artifact_namespace << ".identity.v1."
             << layer_count << '.' << mtp_layer_count << '.'
             << expert_count << '.' << hidden_size << '.' << intermediate_size << '.'
             << std::hex << std::setfill('0') << std::setw(16)
             << fnv1a64(package.manifest.raw_json) << '.'
             << std::setw(16) << fnv1a64(index_json);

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
    write_safetensors(root / "ncnn-moe-qwen4-mxfp4.safetensors", tensors);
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
    const AttentionDescriptor& mrope_attention = descriptor.layers[3].attention;
    check(mrope_attention.kind == AttentionKind::Standard);
    check(has_flag(mrope_attention.flags, AttentionDescriptorMrope));
    check(has_flag(mrope_attention.flags, AttentionDescriptorQsa));
    check(mrope_attention.mrope_section[0] == 1);
    check(mrope_attention.mrope_section[1] == 1);
    check(mrope_attention.mrope_section[2] == 0);
    check(mrope_attention.mrope_interleaved == 1);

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
    check(plan.mrope_section[0] == 1);
    check(plan.mrope_section[1] == 1);
    check(plan.mrope_section[2] == 0);
    check(plan.mrope_interleaved == 1);
    check(plan.index_top_k == 4);
    check(plan.output_weight != invalid_tensor_handle);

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

} // namespace moe
} // namespace ncnn
