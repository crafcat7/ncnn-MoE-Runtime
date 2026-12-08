#include "test_runtime_decls.h"
#include "test_runtime_support.h"

#include "models/modeladapter.h"
#include "multimodal/mm.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

struct MmTensorSpec
{
    std::string name;
    std::vector<uint32_t> shape;
    std::vector<float> data;
};

static void write_f32_safetensors(const std::filesystem::path& file_path, const std::vector<MmTensorSpec>& tensors)
{
    std::filesystem::create_directories(file_path.parent_path());
    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i)
    {
        const MmTensorSpec& t = tensors[i];
        const uint64_t bytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        if (i != 0)
            hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d)
        {
            if (d != 0)
                hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
        offset += bytes;
    }
    hdr << "}";
    std::string json = hdr.str();
    while ((json.size() % 8) != 0)
        json.push_back(' ');

    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    check(static_cast<bool>(out));
    const uint64_t hdr_len = json.size();
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(json.data(), static_cast<std::streamsize>(json.size()));
    for (const MmTensorSpec& t : tensors)
        out.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    check(static_cast<bool>(out));
}

static std::vector<float> fill_pattern(size_t count, float base, float step)
{
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i)
        out[i] = base + step * static_cast<float>(static_cast<int>(i % 7) - 3);
    return out;
}

static std::vector<uint8_t> make_test_wav(uint32_t sample_rate, uint32_t sample_count)
{
    const uint32_t data_bytes = sample_count * 2;
    const uint32_t riff_size = 36 + data_bytes;
    std::vector<uint8_t> wav(44 + data_bytes);
    auto put32 = [&](size_t off, uint32_t v) {
        wav[off + 0] = static_cast<uint8_t>(v & 0xffu);
        wav[off + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
        wav[off + 2] = static_cast<uint8_t>((v >> 16) & 0xffu);
        wav[off + 3] = static_cast<uint8_t>((v >> 24) & 0xffu);
    };
    auto put16 = [&](size_t off, uint16_t v) {
        wav[off + 0] = static_cast<uint8_t>(v & 0xffu);
        wav[off + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    };
    std::memcpy(wav.data() + 0, "RIFF", 4);
    put32(4, riff_size);
    std::memcpy(wav.data() + 8, "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1);
    put16(22, 1);
    put32(24, sample_rate);
    put32(28, sample_rate * 2);
    put16(32, 2);
    put16(34, 16);
    std::memcpy(wav.data() + 36, "data", 4);
    put32(40, data_bytes);
    for (uint32_t i = 0; i < sample_count; ++i)
    {
        const float s = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / static_cast<float>(sample_rate));
        const int16_t pcm = static_cast<int16_t>(s * 32767.0f);
        put16(44 + static_cast<size_t>(i) * 2, static_cast<uint16_t>(pcm));
    }
    return wav;
}

void test_mm_bmp_and_wav()
{
    for (const auto [w, h] : {std::pair<uint32_t, uint32_t>{16, 16}, std::pair<uint32_t, uint32_t>{13, 7}})
    {
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        for (size_t i = 0; i < rgb.size(); ++i)
            rgb[i] = static_cast<uint8_t>((i * 29 + 7) & 0xffu);
        auto bmp = write_bmp(w, h, rgb);
        check(static_cast<bool>(bmp));
        check(bmp.value().size() >= 54);
        check(bmp.value()[0] == 'B' && bmp.value()[1] == 'M');
        auto decoded = read_bmp(bmp.value());
        check(static_cast<bool>(decoded));
        check(decoded.value().w == w && decoded.value().h == h);
        check(decoded.value().rgb == rgb);
    }

    const std::vector<uint8_t> bad_bmp = {'N', 'O', 0, 1};
    check(!read_bmp(bad_bmp));

    const std::vector<uint8_t> wav = make_test_wav(16000, 3200);
    uint32_t frames = 0;
    auto mel = wav_to_mel(wav, 128, frames);
    check(static_cast<bool>(mel));
    check(frames > 10);
    check(mel.value().size() == static_cast<size_t>(frames) * 128);
    for (float x : mel.value())
        check(std::isfinite(x));

    check(!wav_to_mel(bad_bmp, 128, frames));
}

void test_mm_adapters()
{
    MoeModelDescriptor qwen;
    qwen.hidden_size = 1024;
    const std::string qwen_json = "{\"image_token_id\":151655,\"video_token_id\":151656,"
                                  "\"vision_start_token_id\":151652,\"vision_end_token_id\":151653,"
                                  "\"vision_config\":{\"depth\":2,\"hidden_size\":128,\"num_heads\":4,"
                                  "\"intermediate_size\":256,\"patch_size\":14,\"temporal_patch_size\":2,"
                                  "\"spatial_merge_size\":2,\"out_hidden_size\":1024,\"num_position_embeddings\":16}}";
    check(static_cast<bool>(parse_qwen_vision_config(qwen_json, qwen, "test ")));
    check(qwen.mm_info.enabled());
    check((qwen.mm_info.in_mods & (MmModImage | MmModVideo)) == (MmModImage | MmModVideo));
    check(qwen.mm_info.vis_mode == VisMode::Continuous);
    check(qwen.mm_info.patch == 14);
    check(qwen.mm_info.uses_mrope);
    check(qwen.mm_cfg != nullptr && qwen.mm_cfg->img_tok == 151655);

    MmCfg gemma_cfg;
    gemma_cfg.in_mods = MmModImage | MmModVideo | MmModAudio;
    gemma_cfg.vis_mode = VisMode::Continuous;
    gemma_cfg.text_first = true;
    gemma_cfg.vit.arch = VisArch::Gemma4;
    gemma_cfg.vit.patch = 16;
    gemma_cfg.aud.arch = AudArch::Gemma4;
    gemma_cfg.aud.mel_bins = 128;
    const MmInfo gemma_info = gemma_cfg.to_info();
    check(gemma_info.enabled());
    check(gemma_info.text_first);

    MmCfg l24_cfg;
    l24_cfg.in_mods = MmModImage;
    l24_cfg.out_mods = MmModImage;
    l24_cfg.vis_mode = VisMode::Discrete;
    l24_cfg.vit.arch = VisArch::L24sq;
    l24_cfg.vit.patch = 16;
    const MmInfo l24_info = l24_cfg.to_info();
    check(l24_info.vis_mode == VisMode::Discrete);
}

void test_mm_bmp_discrete_roundtrip()
{
    ScopedTestDirectory tmp("ncnn_moe_l24sq_test");
    constexpr uint32_t dim = 4;
    constexpr uint32_t inter = 8;
    constexpr uint32_t patch = 4;
    constexpr uint32_t cb_sz = 4;
    constexpr uint32_t cb_dim = 4;

    std::vector<MmTensorSpec> specs = {
        {"quantize.embedding.weight", {cb_sz, cb_dim}, fill_pattern(cb_sz * cb_dim, 0.2f, 0.1f)},
        {"encoder.patch_embed.weight", {dim, 3, patch, patch}, fill_pattern(dim * 3 * patch * patch, 0.05f, 0.01f)},
        {"encoder.patch_embed.bias", {dim}, fill_pattern(dim, 0.0f, 0.01f)},
        {"encoder.norm.weight", {dim}, std::vector<float>(dim, 1.0f)},
        {"quant_embed.weight", {cb_dim, dim}, fill_pattern(cb_dim * dim, 0.1f, 0.02f)},
        {"quant_embed.bias", {cb_dim}, std::vector<float>(cb_dim, 0.0f)},
        {"post_quant_embed.weight", {dim, cb_dim}, fill_pattern(dim * cb_dim, 0.1f, 0.02f)},
        {"post_quant_embed.bias", {dim}, std::vector<float>(dim, 0.0f)},
        {"decoder.norm.weight", {dim}, std::vector<float>(dim, 1.0f)},
        {"decoder.ffn.0.weight", {dim, dim}, fill_pattern(dim * dim, 0.05f, 0.02f)},
        {"decoder.ffn.0.bias", {dim}, std::vector<float>(dim, 0.0f)},
        {"decoder.conv_out.weight", {3 * patch * patch, dim}, fill_pattern(3 * patch * patch * dim, 0.05f, 0.01f)},
        {"decoder.conv_out.bias", {3 * patch * patch}, std::vector<float>(3 * patch * patch, 0.0f)},
    };
    for (const char* prefix : {"encoder.blocks.0.", "decoder.blocks.0."})
    {
        const std::string p(prefix);
        specs.push_back({p + "norm1.weight", {dim}, std::vector<float>(dim, 1.0f)});
        specs.push_back({p + "attn.q_proj.weight", {dim, dim}, fill_pattern(dim * dim, 0.1f, 0.02f)});
        specs.push_back({p + "attn.k_proj.weight", {dim, dim}, fill_pattern(dim * dim, 0.1f, 0.02f)});
        specs.push_back({p + "attn.v_proj.weight", {dim, dim}, fill_pattern(dim * dim, 0.1f, 0.02f)});
        specs.push_back({p + "attn.out_proj.weight", {dim, dim}, fill_pattern(dim * dim, 0.1f, 0.02f)});
        specs.push_back({p + "norm2.weight", {dim}, std::vector<float>(dim, 1.0f)});
        specs.push_back({p + "mlp.gate_proj.weight", {inter, dim}, fill_pattern(inter * dim, 0.05f, 0.01f)});
        specs.push_back({p + "mlp.up_proj.weight", {inter, dim}, fill_pattern(inter * dim, 0.05f, 0.01f)});
        specs.push_back({p + "mlp.down_proj.weight", {dim, inter}, fill_pattern(dim * inter, 0.05f, 0.01f)});
    }
    write_f32_safetensors(tmp.path() / "Nemotron-Labs-Image-Tokenizer" / "model.safetensors", specs);

    MmCfg cfg;
    cfg.in_mods = MmModImage;
    cfg.out_mods = MmModImage;
    cfg.vis_mode = VisMode::Discrete;
    cfg.vit.arch = VisArch::L24sq;
    cfg.vit.depth = 1;
    cfg.vit.dim = dim;
    cfg.vit.nh = 1;
    cfg.vit.kv_nh = 1;
    cfg.vit.hd = dim;
    cfg.vit.inter = inter;
    cfg.vit.patch = patch;
    cfg.vit.cb_sz = cb_sz;
    cfg.vit.cb_dim = cb_dim;
    cfg.vit.use_ffn = true;
    cfg.vit.cb_l2 = true;

    MmEngine engine(cfg, tmp.path());
    std::vector<uint8_t> rgb(8 * 8 * 3);
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = static_cast<uint8_t>((i * 17) & 0xffu);
    auto in_bmp = write_bmp(8, 8, rgb);
    check(static_cast<bool>(in_bmp));

    auto encoded = engine.enc_bmp(in_bmp.value());
    check(static_cast<bool>(encoded));
    check(encoded.value().h == 2 && encoded.value().w == 2);
    for (int32_t c : encoded.value().codes)
        check(c >= 0 && static_cast<uint32_t>(c) < cb_sz);

    auto out_bmp = engine.dec_bmp(encoded.value().codes, 8, 8);
    check(static_cast<bool>(out_bmp));
    auto rt_img = read_bmp(out_bmp.value());
    check(static_cast<bool>(rt_img));
    check(rt_img.value().w == 8 && rt_img.value().h == 8);
}

void test_mm_audio_conformer()
{
    ScopedTestDirectory tmp("ncnn_moe_aud_test");
    constexpr uint32_t mel_bins = 16;
    constexpr uint32_t c0_out = 4;
    constexpr uint32_t c1_out = 4;
    constexpr uint32_t conv_k = 3;
    constexpr uint32_t dim = 4;
    constexpr uint32_t inter = 8;
    constexpr uint32_t out_dim = 8;
    constexpr uint32_t flat_dim = c1_out * 4;

    const std::string sub = "model.audio_tower.subsample_conv_projection.";
    const std::string blk = "model.audio_tower.conformer.0.";
    std::vector<MmTensorSpec> specs = {
        {sub + "conv_0.conv.weight", {c0_out, 1, conv_k, conv_k}, fill_pattern(c0_out * conv_k * conv_k, 0.05f, 0.01f)},
        {sub + "conv_0.conv.bias", {c0_out}, std::vector<float>(c0_out, 0.0f)},
        {sub + "conv_1.conv.weight", {c1_out, c0_out, conv_k, conv_k}, fill_pattern(c1_out * c0_out * conv_k * conv_k, 0.05f, 0.01f)},
        {sub + "conv_1.conv.bias", {c1_out}, std::vector<float>(c1_out, 0.0f)},
        {sub + "input_proj_linear.weight", {dim, flat_dim}, fill_pattern(dim * flat_dim, 0.05f, 0.01f)},
        {blk + "ffw_layer_start.ffw_layer_1.weight", {inter, dim}, fill_pattern(inter * dim, 0.05f, 0.01f)},
        {blk + "ffw_layer_start.ffw_layer_2.weight", {dim, inter}, fill_pattern(dim * inter, 0.05f, 0.01f)},
        {blk + "attention.attn.q_proj.weight", {dim, dim}, fill_pattern(dim * dim, 0.05f, 0.01f)},
        {blk + "attention.attn.k_proj.weight", {dim, dim}, fill_pattern(dim * dim, 0.05f, 0.01f)},
        {blk + "attention.attn.v_proj.weight", {dim, dim}, fill_pattern(dim * dim, 0.05f, 0.01f)},
        {blk + "attention.attn.o_proj.weight", {dim, dim}, fill_pattern(dim * dim, 0.05f, 0.01f)},
        {blk + "lconv1d.linear_start.weight", {dim * 2, dim}, fill_pattern(dim * 2 * dim, 0.05f, 0.01f)},
        {blk + "lconv1d.depthwise_conv1d.weight", {dim, 1, conv_k}, fill_pattern(dim * conv_k, 0.05f, 0.01f)},
        {blk + "lconv1d.linear_end.weight", {dim, dim}, fill_pattern(dim * dim, 0.05f, 0.01f)},
        {blk + "ffw_layer_end.ffw_layer_1.weight", {inter, dim}, fill_pattern(inter * dim, 0.05f, 0.01f)},
        {blk + "ffw_layer_end.ffw_layer_2.weight", {dim, inter}, fill_pattern(dim * inter, 0.05f, 0.01f)},
        {"model.embed_audio.embedding_projection.weight", {out_dim, dim}, fill_pattern(out_dim * dim, 0.05f, 0.01f)},
    };
    write_f32_safetensors(tmp.path() / "model.safetensors", specs);

    MmCfg cfg;
    cfg.in_mods = MmModAudio;
    cfg.aud.arch = AudArch::Gemma4;
    cfg.aud.depth = 1;
    cfg.aud.dim = dim;
    cfg.aud.nh = 1;
    cfg.aud.inter = inter;
    cfg.aud.mel_bins = mel_bins;
    cfg.aud.conv_k = conv_k;
    cfg.aud.out_dim = out_dim;

    MmEngine engine(cfg, tmp.path());
    const std::vector<uint8_t> wav = make_test_wav(16000, 4800);
    auto encoded = engine.enc_wav(wav);
    check(static_cast<bool>(encoded));
    check(encoded.value().n_tok > 0);
    check(encoded.value().emb.size() == static_cast<size_t>(encoded.value().n_tok) * out_dim);
    for (float x : encoded.value().emb)
        check(std::isfinite(x));
}

void test_mm_multispan_prefill()
{
    TemporaryModelPackage package;
    TestRuntime runtime;
    Option cpu_options;
    cpu_options.hybrid_mode = HybridMode::CpuOnly;
    auto model = runtime.load_model(package.path(), cpu_options);
    check(static_cast<bool>(model));

    const uint32_t hidden = model.value()->descriptor().hidden_size;
    SessionOptions session_options;
    session_options.prefill_chunk_size = 2;
    auto session = runtime.create_session(model.value(), session_options);
    check(static_cast<bool>(session));

    const std::vector<int32_t> tokens = {0, 1, 2, 1, 0};
    const std::vector<float> span0(hidden, 0.25f);
    const std::vector<float> span1(static_cast<size_t>(hidden) * 2, -0.15f);
    const std::array<MultimodalEmbeddingSpan, 2> spans = {{
        {1, span0, MmModImage},
        {3, span1, MmModAudio},
    }};
    const std::array<int64_t, 15> mrope = {0, 0, 0, 1, 0, 0, 2, 2, 2, 3, 3, 3, 4, 4, 4};

    MultimodalPrefill mm_prefill;
    mm_prefill.embedding_spans = spans;
    mm_prefill.mrope_positions = mrope;
    auto prefilled = session.value()->prefill(tokens, &mm_prefill);
    check(static_cast<bool>(prefilled));
    check(session.value()->sequence_length() == tokens.size());

    // The two spans cross the forced prefill chunk boundaries and must change
    // the logits relative to the token-table embeddings.
    auto plain_session = runtime.create_session(model.value(), session_options);
    check(static_cast<bool>(plain_session));
    auto plain = plain_session.value()->prefill(tokens);
    check(static_cast<bool>(plain));
    double difference = 0.0;
    for (size_t index = 0; index < prefilled.value().logits.size(); ++index)
        difference = std::max(difference, std::fabs(static_cast<double>(prefilled.value().logits[index])
                                                    - static_cast<double>(plain.value().logits[index])));
    check(difference > 1e-3);
}

// Builds a deterministic float tensor for the generic ViT block test.
static TensorData make_mm_weight(std::initializer_list<uint32_t> shape, size_t count, float base, float step)
{
    TensorData tensor;
    tensor.dtype = DType::Float32;
    tensor.shape.assign(shape.begin(), shape.end());
    tensor.float32_data.resize(count);
    for (size_t index = 0; index < count; ++index)
        tensor.float32_data[index] = base + step * static_cast<float>(static_cast<int>(index % 7) - 3);
    return tensor;
}

static void fill_mm_hidden(ActivationBuffer& hidden)
{
    float* values = hidden.row(0);
    for (size_t index = 0; index < hidden.values().size(); ++index)
        values[index] = 0.1f * static_cast<float>(static_cast<int>((index * 7) % 11) - 5);
}

// Generic ViT core: synthetic weights, finite/deterministic output, and the
// masked-segment path. No reference checkpoint is involved.
void test_mm_vit_forward()
{
    constexpr uint32_t dim = 8;
    constexpr uint32_t nh = 2;
    constexpr uint32_t hd = 4;
    constexpr uint32_t inter = 16;
    constexpr uint32_t rows = 4;

    VitSpec spec;
    spec.depth = 1;
    spec.dim = dim;
    spec.nh = nh;
    spec.kv_nh = nh;
    spec.hd = hd;
    spec.inter = inter;
    spec.eps = 1e-5f;
    spec.norm = VitNorm::Rms;
    spec.mlp = VitMlp::SwiGlu;
    spec.hnorm = VitHeadNorm::None;
    spec.qkv = VitQkv::Fused;
    spec.res = VitRes::Pre;
    spec.scale = VitScale::InvSqrt;
    spec.rope = VitRope::Qwen2D;

    std::vector<VitBlk> blocks(1);
    VitBlk& block = blocks[0];
    block.n1_w = make_mm_weight({dim}, dim, 0.8f, 0.02f);
    block.n2_w = make_mm_weight({dim}, dim, 0.9f, 0.02f);
    block.qkv_w = make_mm_weight({3 * dim, dim}, 3 * dim * dim, 0.05f, 0.01f);
    block.o_w = make_mm_weight({dim, dim}, dim * dim, 0.10f, 0.01f);
    block.gate_w = make_mm_weight({inter, dim}, inter * dim, 0.04f, 0.01f);
    block.up_w = make_mm_weight({inter, dim}, inter * dim, 0.06f, 0.01f);
    block.fc2_w = make_mm_weight({dim, inter}, dim * inter, 0.05f, 0.01f);

    std::vector<float> cos_tbl(rows * hd);
    std::vector<float> sin_tbl(rows * hd);
    build_split_rope(2, 2, hd, 10000.0f, cos_tbl, sin_tbl);

    ActivationBuffer hidden(rows, dim);
    fill_mm_hidden(hidden);
    check(static_cast<bool>(vit_fwd(spec, blocks, hidden, cos_tbl, sin_tbl, {}, rows, 0)));
    for (float value : hidden.values())
        check(std::isfinite(value));

    ActivationBuffer repeat(rows, dim);
    fill_mm_hidden(repeat);
    check(static_cast<bool>(vit_fwd(spec, blocks, repeat, cos_tbl, sin_tbl, {}, rows, 0)));
    for (size_t index = 0; index < hidden.values().size(); ++index)
        check_near(repeat.row(0)[index], hidden.row(0)[index], 1e-6f);

    const std::array<uint8_t, rows> valid_mask = {{1, 0, 1, 1}};
    ActivationBuffer masked(rows, dim);
    fill_mm_hidden(masked);
    check(static_cast<bool>(vit_fwd(spec, blocks, masked, cos_tbl, sin_tbl, valid_mask, rows, 0)));
    for (float value : masked.values())
        check(std::isfinite(value));
}

} // namespace moe
} // namespace ncnn
