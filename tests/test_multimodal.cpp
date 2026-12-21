#include "modeladapter_fixture.h"
#include "testutil.h"

#include "kernels/activationbuffer.h"
#include "models/gguf.h"
#include "models/ggufmodel.h"
#include "models/modeladapter.h"
#include "multimodal/mm.h"
#include "ncnn/moe/compat.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/session.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <string>
#include <vector>

namespace ncnn {
namespace moe {

struct MmTensorSpec
{
    std::string name;
    std::vector<uint32_t> shape;
    std::vector<float> data;
};

struct MmTempPkg
{
    std::string dir;

    bool init(const char* prefix)
    {
        dir = test_make_temp_dir(prefix);
        return !dir.empty();
    }

    void cleanup()
    {
        if (!dir.empty())
        {
            test_remove_temp_dir(dir);
            dir.clear();
        }
    }
};

static bool write_text_file(const std::string& path, const char* text)
{
    FILE* file = fopen(path.c_str(), "wb");
    if (!file)
        return false;
    const size_t len = strlen(text);
    const bool ok = len == 0 || fwrite(text, 1, len, file) == len;
    fclose(file);
    return ok;
}

static bool write_f32_safetensors_file(const std::string& path, const std::vector<MmTensorSpec>& tensors)
{
    std::string hdr = "{";
    uint64_t offset = 0;
    char buf[64];
    for (size_t i = 0; i < tensors.size(); ++i)
    {
        const MmTensorSpec& t = tensors[i];
        const uint64_t bytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        if (i != 0)
            hdr += ',';
        hdr += '"';
        hdr += t.name;
        hdr += "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d)
        {
            if (d != 0)
                hdr += ',';
            snprintf(buf, sizeof(buf), "%u", t.shape[d]);
            hdr += buf;
        }
        snprintf(buf, sizeof(buf), "],\"data_offsets\":[%llu,%llu]}",
                 static_cast<unsigned long long>(offset),
                 static_cast<unsigned long long>(offset + bytes));
        hdr += buf;
        offset += bytes;
    }
    hdr += '}';
    while ((hdr.size() % 8) != 0)
        hdr.push_back(' ');

    FILE* file = fopen(path.c_str(), "wb");
    if (!file)
        return false;
    const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
    bool ok = fwrite(&hdr_len, sizeof(hdr_len), 1, file) == 1;
    ok = ok && (hdr.empty() || fwrite(hdr.data(), 1, hdr.size(), file) == hdr.size());
    for (size_t i = 0; ok && i < tensors.size(); ++i)
    {
        const std::vector<float>& vals = tensors[i].data;
        if (!vals.empty())
            ok = fwrite(vals.data(), sizeof(float), vals.size(), file) == vals.size();
    }
    fclose(file);
    return ok;
}

static std::vector<float> fill_pattern(size_t count, float base, float step)
{
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i)
        out[i] = base + step * static_cast<float>(static_cast<int>(i % 7) - 3);
    return out;
}

static void put_le16(std::vector<uint8_t>& buf, size_t off, uint16_t v)
{
    buf[off + 0] = static_cast<uint8_t>(v & 0xffu);
    buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}

static void put_le32(std::vector<uint8_t>& buf, size_t off, uint32_t v)
{
    buf[off + 0] = static_cast<uint8_t>(v & 0xffu);
    buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

static std::vector<uint8_t> make_test_wav(uint32_t sample_rate, uint32_t sample_count)
{
    const uint32_t data_bytes = sample_count * 2;
    const uint32_t riff_size = 36 + data_bytes;
    std::vector<uint8_t> wav(44 + data_bytes);
    memcpy(wav.data() + 0, "RIFF", 4);
    put_le32(wav, 4, riff_size);
    memcpy(wav.data() + 8, "WAVEfmt ", 8);
    put_le32(wav, 16, 16);
    put_le16(wav, 20, 1);
    put_le16(wav, 22, 1);
    put_le32(wav, 24, sample_rate);
    put_le32(wav, 28, sample_rate * 2);
    put_le16(wav, 32, 2);
    put_le16(wav, 34, 16);
    memcpy(wav.data() + 36, "data", 4);
    put_le32(wav, 40, data_bytes);
    for (uint32_t i = 0; i < sample_count; ++i)
    {
        const float s = 0.5f * sinf(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / static_cast<float>(sample_rate));
        const int16_t pcm = static_cast<int16_t>(s * 32767.0f);
        put_le16(wav, 44 + static_cast<size_t>(i) * 2, static_cast<uint16_t>(pcm));
    }
    return wav;
}

static MmTensorSpec make_mm_spec(const std::string& name, std::vector<uint32_t> shape, size_t count, float base, float step)
{
    MmTensorSpec spec;
    spec.name = name;
    spec.shape = shape;
    spec.data = fill_pattern(count, base, step);
    return spec;
}

static MmTensorSpec make_mm_const_spec(const std::string& name, std::vector<uint32_t> shape, size_t count, float val)
{
    MmTensorSpec spec;
    spec.name = name;
    spec.shape = shape;
    spec.data.assign(count, val);
    return spec;
}

static TensorData make_mm_weight(std::vector<uint32_t> shape, size_t count, float base, float step)
{
    TensorData tensor;
    tensor.dtype = DType::Float32;
    tensor.shape = shape;
    tensor.float32_data = fill_pattern(count, base, step);
    return tensor;
}

static void fill_mm_hidden(ActivationBuffer& hidden)
{
    float* values = hidden.row(0);
    for (size_t index = 0; index < hidden.values().size(); ++index)
        values[index] = 0.1f * static_cast<float>(static_cast<int>((index * 7) % 11) - 5);
}

static int test_mm_bmp_and_wav()
{
    static const uint32_t widths[2] = {16, 13};
    static const uint32_t heights[2] = {16, 7};
    for (size_t k = 0; k < 2; ++k)
    {
        const uint32_t w = widths[k];
        const uint32_t h = heights[k];
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        for (size_t i = 0; i < rgb.size(); ++i)
            rgb[i] = static_cast<uint8_t>((i * 29 + 7) & 0xffu);
        Result<std::vector<uint8_t>> bmp = write_bmp(w, h, rgb);
        TEST_CHECK(static_cast<bool>(bmp));
        TEST_CHECK(bmp.value().size() >= 54);
        TEST_CHECK(bmp.value()[0] == 'B' && bmp.value()[1] == 'M');
        Result<BmpImg> decoded = read_bmp(bmp.value());
        TEST_CHECK(static_cast<bool>(decoded));
        TEST_CHECK(decoded.value().w == w && decoded.value().h == h);
        TEST_CHECK(decoded.value().rgb == rgb);
    }

    std::vector<uint8_t> bad_bmp(4);
    bad_bmp[0] = 'N';
    bad_bmp[1] = 'O';
    bad_bmp[2] = 0;
    bad_bmp[3] = 1;
    TEST_CHECK(!read_bmp(bad_bmp));

    const std::vector<uint8_t> wav = make_test_wav(16000, 3200);
    uint32_t frames = 0;
    Result<std::vector<float>> mel = wav_to_mel(wav, 128, frames);
    TEST_CHECK(static_cast<bool>(mel));
    TEST_CHECK(frames > 10);
    TEST_CHECK(mel.value().size() == static_cast<size_t>(frames) * 128);
    for (size_t i = 0; i < mel.value().size(); ++i)
        TEST_CHECK(isfinite(mel.value()[i]));

    TEST_CHECK(!wav_to_mel(bad_bmp, 128, frames));
    return 0;
}

static int test_mm_adapters()
{
    MoeModelDescriptor qwen;
    qwen.hidden_size = 1024;
    const std::string qwen_json = "{\"image_token_id\":151655,\"video_token_id\":151656,"
                                  "\"vision_start_token_id\":151652,\"vision_end_token_id\":151653,"
                                  "\"vision_config\":{\"depth\":2,\"hidden_size\":128,\"num_heads\":4,"
                                  "\"intermediate_size\":256,\"patch_size\":14,\"temporal_patch_size\":2,"
                                  "\"spatial_merge_size\":2,\"out_hidden_size\":1024,\"num_position_embeddings\":16}}";
    TEST_CHECK(static_cast<bool>(parse_qwen_vision_config(qwen_json, qwen, "test ")));
    TEST_CHECK(qwen.mm_info.enabled());
    TEST_CHECK((qwen.mm_info.in_mods & (MmModImage | MmModVideo)) == (MmModImage | MmModVideo));
    TEST_CHECK(qwen.mm_info.vis_mode == VisMode::Continuous);
    TEST_CHECK(qwen.mm_info.patch == 14);
    TEST_CHECK(qwen.mm_info.uses_mrope);
    TEST_CHECK(qwen.mm_cfg != nullptr && qwen.mm_cfg->img_tok == 151655);

    MmCfg gemma_cfg;
    gemma_cfg.in_mods = MmModImage | MmModVideo | MmModAudio;
    gemma_cfg.vis_mode = VisMode::Continuous;
    gemma_cfg.text_first = true;
    gemma_cfg.vit.arch = VisArch::Gemma4;
    gemma_cfg.vit.patch = 16;
    gemma_cfg.aud.arch = AudArch::Gemma4;
    gemma_cfg.aud.mel_bins = 128;
    const MmInfo gemma_info = gemma_cfg.to_info();
    TEST_CHECK(gemma_info.enabled());
    TEST_CHECK(gemma_info.text_first);

    MmCfg l24_cfg;
    l24_cfg.in_mods = MmModImage;
    l24_cfg.out_mods = MmModImage;
    l24_cfg.vis_mode = VisMode::Discrete;
    l24_cfg.vit.arch = VisArch::L24sq;
    l24_cfg.vit.patch = 16;
    const MmInfo l24_info = l24_cfg.to_info();
    TEST_CHECK(l24_info.vis_mode == VisMode::Discrete);
    return 0;
}

static int test_mm_bmp_discrete_roundtrip()
{
    MmTempPkg tmp;
    TEST_CHECK(tmp.init("ncnn_moe_l24sq_"));

    static const uint32_t dim = 4;
    static const uint32_t inter = 8;
    static const uint32_t patch = 4;
    static const uint32_t cb_sz = 4;
    static const uint32_t cb_dim = 4;

    std::vector<MmTensorSpec> specs;
    specs.push_back(make_mm_spec("quantize.embedding.weight", {cb_sz, cb_dim}, cb_sz * cb_dim, 0.2f, 0.1f));
    specs.push_back(make_mm_spec("encoder.patch_embed.weight", {dim, 3, patch, patch}, dim * 3 * patch * patch, 0.05f, 0.01f));
    specs.push_back(make_mm_spec("encoder.patch_embed.bias", {dim}, dim, 0.0f, 0.01f));
    specs.push_back(make_mm_const_spec("encoder.norm.weight", {dim}, dim, 1.0f));
    specs.push_back(make_mm_spec("quant_embed.weight", {cb_dim, dim}, cb_dim * dim, 0.1f, 0.02f));
    specs.push_back(make_mm_const_spec("quant_embed.bias", {cb_dim}, cb_dim, 0.0f));
    specs.push_back(make_mm_spec("post_quant_embed.weight", {dim, cb_dim}, dim * cb_dim, 0.1f, 0.02f));
    specs.push_back(make_mm_const_spec("post_quant_embed.bias", {dim}, dim, 0.0f));
    specs.push_back(make_mm_const_spec("decoder.norm.weight", {dim}, dim, 1.0f));
    specs.push_back(make_mm_spec("decoder.ffn.0.weight", {dim, dim}, dim * dim, 0.05f, 0.02f));
    specs.push_back(make_mm_const_spec("decoder.ffn.0.bias", {dim}, dim, 0.0f));
    specs.push_back(make_mm_spec("decoder.conv_out.weight", {3 * patch * patch, dim}, 3 * patch * patch * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_const_spec("decoder.conv_out.bias", {3 * patch * patch}, 3 * patch * patch, 0.0f));

    static const char* const prefixes[2] = {"encoder.blocks.0.", "decoder.blocks.0."};
    for (size_t b = 0; b < 2; ++b)
    {
        const std::string p(prefixes[b]);
        specs.push_back(make_mm_const_spec(p + "norm1.weight", {dim}, dim, 1.0f));
        specs.push_back(make_mm_spec(p + "attn.q_proj.weight", {dim, dim}, dim * dim, 0.1f, 0.02f));
        specs.push_back(make_mm_spec(p + "attn.k_proj.weight", {dim, dim}, dim * dim, 0.1f, 0.02f));
        specs.push_back(make_mm_spec(p + "attn.v_proj.weight", {dim, dim}, dim * dim, 0.1f, 0.02f));
        specs.push_back(make_mm_spec(p + "attn.out_proj.weight", {dim, dim}, dim * dim, 0.1f, 0.02f));
        specs.push_back(make_mm_const_spec(p + "norm2.weight", {dim}, dim, 1.0f));
        specs.push_back(make_mm_spec(p + "mlp.gate_proj.weight", {inter, dim}, inter * dim, 0.05f, 0.01f));
        specs.push_back(make_mm_spec(p + "mlp.up_proj.weight", {inter, dim}, inter * dim, 0.05f, 0.01f));
        specs.push_back(make_mm_spec(p + "mlp.down_proj.weight", {dim, inter}, dim * inter, 0.05f, 0.01f));
    }

    const std::string sub_dir = tmp.dir + "/Nemotron-Labs-Image-Tokenizer";
    fs_create_directories(FilePath(sub_dir));
    TEST_CHECK(write_f32_safetensors_file(sub_dir + "/model.safetensors", specs));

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

    MmEngine engine(cfg, tmp.dir);
    std::vector<uint8_t> rgb(8 * 8 * 3);
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = static_cast<uint8_t>((i * 17) & 0xffu);
    Result<std::vector<uint8_t>> in_bmp = write_bmp(8, 8, rgb);
    TEST_CHECK(static_cast<bool>(in_bmp));

    Result<VisOut> encoded = engine.enc_bmp(in_bmp.value());
    TEST_CHECK(static_cast<bool>(encoded));
    TEST_CHECK(encoded.value().h == 2 && encoded.value().w == 2);
    for (size_t i = 0; i < encoded.value().codes.size(); ++i)
    {
        const int32_t c = encoded.value().codes[i];
        TEST_CHECK(c >= 0 && static_cast<uint32_t>(c) < cb_sz);
    }

    Result<std::vector<uint8_t>> out_bmp = engine.dec_bmp(encoded.value().codes, 8, 8);
    TEST_CHECK(static_cast<bool>(out_bmp));
    Result<BmpImg> rt_img = read_bmp(out_bmp.value());
    TEST_CHECK(static_cast<bool>(rt_img));
    TEST_CHECK(rt_img.value().w == 8 && rt_img.value().h == 8);

    tmp.cleanup();
    return 0;
}

static int test_mm_audio_conformer()
{
    MmTempPkg tmp;
    TEST_CHECK(tmp.init("ncnn_moe_aud_"));

    static const uint32_t mel_bins = 16;
    static const uint32_t c0_out = 4;
    static const uint32_t c1_out = 4;
    static const uint32_t conv_k = 3;
    static const uint32_t dim = 4;
    static const uint32_t inter = 8;
    static const uint32_t out_dim = 8;
    static const uint32_t flat_dim = c1_out * 4;

    const std::string sub = "model.audio_tower.subsample_conv_projection.";
    const std::string blk = "model.audio_tower.conformer.0.";
    std::vector<MmTensorSpec> specs;
    specs.push_back(make_mm_spec(sub + "conv_0.conv.weight", {c0_out, 1, conv_k, conv_k}, c0_out * conv_k * conv_k, 0.05f, 0.01f));
    specs.push_back(make_mm_const_spec(sub + "conv_0.conv.bias", {c0_out}, c0_out, 0.0f));
    specs.push_back(make_mm_spec(sub + "conv_1.conv.weight", {c1_out, c0_out, conv_k, conv_k}, c1_out * c0_out * conv_k * conv_k, 0.05f, 0.01f));
    specs.push_back(make_mm_const_spec(sub + "conv_1.conv.bias", {c1_out}, c1_out, 0.0f));
    specs.push_back(make_mm_spec(sub + "input_proj_linear.weight", {dim, flat_dim}, dim * flat_dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "ffw_layer_start.ffw_layer_1.weight", {inter, dim}, inter * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "ffw_layer_start.ffw_layer_2.weight", {dim, inter}, dim * inter, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "attention.attn.q_proj.weight", {dim, dim}, dim * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "attention.attn.k_proj.weight", {dim, dim}, dim * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "attention.attn.v_proj.weight", {dim, dim}, dim * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "attention.attn.o_proj.weight", {dim, dim}, dim * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "lconv1d.linear_start.weight", {dim * 2, dim}, dim * 2 * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "lconv1d.depthwise_conv1d.weight", {dim, 1, conv_k}, dim * conv_k, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "lconv1d.linear_end.weight", {dim, dim}, dim * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "ffw_layer_end.ffw_layer_1.weight", {inter, dim}, inter * dim, 0.05f, 0.01f));
    specs.push_back(make_mm_spec(blk + "ffw_layer_end.ffw_layer_2.weight", {dim, inter}, dim * inter, 0.05f, 0.01f));
    specs.push_back(make_mm_spec("model.embed_audio.embedding_projection.weight", {out_dim, dim}, out_dim * dim, 0.05f, 0.01f));
    TEST_CHECK(write_f32_safetensors_file(tmp.dir + "/model.safetensors", specs));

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

    MmEngine engine(cfg, tmp.dir);
    const std::vector<uint8_t> wav = make_test_wav(16000, 4800);
    Result<AudOut> encoded = engine.enc_wav(wav);
    TEST_CHECK(static_cast<bool>(encoded));
    TEST_CHECK(encoded.value().n_tok > 0);
    TEST_CHECK(encoded.value().emb.size() == static_cast<size_t>(encoded.value().n_tok) * out_dim);
    for (size_t i = 0; i < encoded.value().emb.size(); ++i)
        TEST_CHECK(isfinite(encoded.value().emb[i]));

    tmp.cleanup();
    return 0;
}

static int test_mm_multispan_prefill()
{
    MmTempPkg package;
    TEST_CHECK(package.init("ncnn_moe_mm_prefill_"));

    const char* json = "{\n"
                       "  \"model_type\": \"test_moe\",\n"
                       "  \"vocabulary_size\": 4,\n"
                       "  \"hidden_size\": 2,\n"
                       "  \"intermediate_size\": 2,\n"
                       "  \"layer_count\": 1,\n"
                       "  \"expert_count\": 2,\n"
                       "  \"experts_per_token\": 1,\n"
                       "  \"expert_activation\": \"relu\",\n"
                       "  \"expert_layout\": \"up_down\",\n"
                       "  \"normalize_topk_weights\": true,\n"
                       "  \"use_expert_bias\": false,\n"
                       "  \"norm_epsilon\": 0.00001,\n"
                       "  \"weights_file\": \"model.test.bin\"\n"
                       "}\n";
    TEST_CHECK(write_text_file(package.dir + "/config.json", json));

    static const float values[40] = {
        1.0f,
        0.0f,
        0.0f,
        1.0f,
        1.0f,
        1.0f,
        -1.0f,
        0.0f,
        1.0f,
        1.0f,
        1.0f,
        -1.0f,
        -1.0f,
        1.0f,
        1.0f,
        0.0f,
        0.0f,
        1.0f,
        1.0f,
        0.0f,
        0.0f,
        1.0f,
        1.0f,
        0.0f,
        0.0f,
        1.0f,
        2.0f,
        0.0f,
        0.0f,
        2.0f,
        1.0f,
        1.0f,
        1.0f,
        0.0f,
        0.0f,
        1.0f,
        1.0f,
        1.0f,
        -1.0f,
        0.0f,
    };
    FILE* wf = fopen((package.dir + "/model.test.bin").c_str(), "wb");
    TEST_CHECK(wf != 0);
    TEST_CHECK(fwrite(values, sizeof(float), 40, wf) == 40);
    fclose(wf);

    Runtime runtime;
    runtime.register_adapter(new FixtureModelAdapter());
    Option cpu_options;
    cpu_options.hybrid_mode = HybridMode::CpuOnly;
    Model model;
    TEST_CHECK(runtime.load_model(package.dir.c_str(), &model, cpu_options) == NCNN_MOE_OK);

    const uint32_t hidden = model.descriptor().hidden_size;
    SessionOptions session_options;
    session_options.prefill_chunk_size = 2;
    Session session;
    Session plain_session;
    TEST_CHECK(runtime.create_session(&model, &session, session_options) == NCNN_MOE_OK);
    TEST_CHECK(runtime.create_session(&model, &plain_session, session_options) == NCNN_MOE_OK);

    std::vector<int32_t> tokens;
    tokens.push_back(0);
    tokens.push_back(1);
    tokens.push_back(2);
    tokens.push_back(1);
    tokens.push_back(0);

    const std::vector<float> span0(hidden, 0.25f);
    const std::vector<float> span1(static_cast<size_t>(hidden) * 2, -0.15f);
    std::vector<MultimodalEmbeddingSpan> spans(2);
    spans[0].row_begin = 1;
    spans[0].values = span0.data();
    spans[0].value_count = span0.size();
    spans[0].modality = MmModImage;
    spans[1].row_begin = 3;
    spans[1].values = span1.data();
    spans[1].value_count = span1.size();
    spans[1].modality = MmModAudio;

    static const int64_t mrope[15] = {0, 0, 0, 1, 0, 0, 2, 2, 2, 3, 3, 3, 4, 4, 4};
    MultimodalPrefill mm_prefill;
    mm_prefill.embedding_spans = spans.data();
    mm_prefill.embedding_span_count = spans.size();
    mm_prefill.mrope_positions = mrope;
    mm_prefill.mrope_position_count = 15;

    Prefill mm_role = session.create_prefill();
    Prefill plain_role = plain_session.create_prefill();
    TEST_CHECK(mm_role.run(tokens.data(), tokens.size(), 1, &mm_prefill) == NCNN_MOE_OK);
    TEST_CHECK(plain_role.run(tokens.data(), tokens.size(), 1) == NCNN_MOE_OK);
    TEST_CHECK(session.sequence_length() == tokens.size());

    const size_t logits_count = mm_role.logits_size();
    TEST_CHECK(logits_count == plain_role.logits_size() && logits_count > 0);
    std::vector<float> mm_logits(logits_count);
    std::vector<float> plain_logits(logits_count);
    TEST_CHECK(mm_role.extract_logits(&mm_logits[0], logits_count) == NCNN_MOE_OK);
    TEST_CHECK(plain_role.extract_logits(&plain_logits[0], logits_count) == NCNN_MOE_OK);

    double difference = 0.0;
    for (size_t index = 0; index < logits_count; ++index)
    {
        const double d = fabs(static_cast<double>(mm_logits[index]) - static_cast<double>(plain_logits[index]));
        if (d > difference)
            difference = d;
    }
    TEST_CHECK(difference > 1e-3);

    package.cleanup();
    return 0;
}

static int test_mm_vit_forward()
{
    static const uint32_t dim = 8;
    static const uint32_t nh = 2;
    static const uint32_t hd = 4;
    static const uint32_t inter = 16;
    static const uint32_t rows = 4;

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
    TEST_CHECK(static_cast<bool>(vit_fwd(spec, blocks, hidden, cos_tbl, sin_tbl, {}, rows, 0)));
    for (size_t i = 0; i < hidden.values().size(); ++i)
        TEST_CHECK(isfinite(hidden.values()[i]));

    ActivationBuffer repeat(rows, dim);
    fill_mm_hidden(repeat);
    TEST_CHECK(static_cast<bool>(vit_fwd(spec, blocks, repeat, cos_tbl, sin_tbl, {}, rows, 0)));
    TEST_CHECK(test_compare_floats(repeat.row(0), hidden.row(0), hidden.values().size(), 1e-6f, "vit_determinism") == 0);

    static const uint8_t valid_mask[4] = {1, 0, 1, 1};
    ActivationBuffer masked(rows, dim);
    fill_mm_hidden(masked);
    TEST_CHECK(static_cast<bool>(vit_fwd(spec, blocks, masked, cos_tbl, sin_tbl, valid_mask, rows, 0)));
    for (size_t i = 0; i < masked.values().size(); ++i)
        TEST_CHECK(isfinite(masked.values()[i]));

    return 0;
}

static std::vector<MmTensorSpec> make_qwen_vit_specs(uint32_t dim, uint32_t inter, uint32_t patch,
                                                     uint32_t tp, uint32_t merge, uint32_t out_dim, uint32_t pos_sz)
{
    const uint32_t mc = dim * merge * merge;
    return {
        make_mm_spec("model.visual.patch_embed.proj.weight", {dim, 3, tp, patch, patch},
                     static_cast<size_t>(dim) * 3 * tp * patch * patch, 0.01f, 0.002f),
        make_mm_const_spec("model.visual.patch_embed.proj.bias", {dim}, dim, 0.01f),
        make_mm_spec("model.visual.pos_embed.weight", {pos_sz, dim}, static_cast<size_t>(pos_sz) * dim, 0.0f, 0.001f),
        make_mm_const_spec("model.visual.blocks.0.norm1.weight", {dim}, dim, 1.0f),
        make_mm_const_spec("model.visual.blocks.0.norm1.bias", {dim}, dim, 0.0f),
        make_mm_spec("model.visual.blocks.0.attn.qkv.weight", {3 * dim, dim}, static_cast<size_t>(3 * dim) * dim, -0.02f, 0.0015f),
        make_mm_const_spec("model.visual.blocks.0.attn.qkv.bias", {3 * dim}, 3 * dim, 0.0f),
        make_mm_spec("model.visual.blocks.0.attn.proj.weight", {dim, dim}, static_cast<size_t>(dim) * dim, -0.01f, 0.0012f),
        make_mm_const_spec("model.visual.blocks.0.attn.proj.bias", {dim}, dim, 0.0f),
        make_mm_const_spec("model.visual.blocks.0.norm2.weight", {dim}, dim, 1.0f),
        make_mm_const_spec("model.visual.blocks.0.norm2.bias", {dim}, dim, 0.0f),
        make_mm_spec("model.visual.blocks.0.mlp.linear_fc1.weight", {inter, dim}, static_cast<size_t>(inter) * dim, -0.015f, 0.001f),
        make_mm_const_spec("model.visual.blocks.0.mlp.linear_fc1.bias", {inter}, inter, 0.0f),
        make_mm_spec("model.visual.blocks.0.mlp.linear_fc2.weight", {dim, inter}, static_cast<size_t>(dim) * inter, 0.01f, 0.001f),
        make_mm_const_spec("model.visual.blocks.0.mlp.linear_fc2.bias", {dim}, dim, 0.0f),
        make_mm_const_spec("model.visual.merger.norm.weight", {dim}, dim, 1.0f),
        make_mm_const_spec("model.visual.merger.norm.bias", {dim}, dim, 0.0f),
        make_mm_spec("model.visual.merger.linear_fc1.weight", {mc, mc}, static_cast<size_t>(mc) * mc, 0.005f, 0.0005f),
        make_mm_const_spec("model.visual.merger.linear_fc1.bias", {mc}, mc, 0.0f),
        make_mm_spec("model.visual.merger.linear_fc2.weight", {out_dim, mc}, static_cast<size_t>(out_dim) * mc, -0.005f, 0.0005f),
        make_mm_const_spec("model.visual.merger.linear_fc2.bias", {out_dim}, out_dim, 0.0f)};
}

struct MmGgufKv
{
    std::string key;
    uint32_t type = 0;
    std::vector<uint8_t> val;
};

struct MmGgufTen
{
    std::string name;
    std::vector<uint32_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

static void mm_put_int(std::vector<uint8_t>& out, uint64_t v, int nbytes)
{
    for (int i = 0; i < nbytes; ++i)
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
}

static void mm_put_str(std::vector<uint8_t>& out, const std::string& s)
{
    mm_put_int(out, s.size(), 8);
    out.insert(out.end(), s.begin(), s.end());
}

static MmGgufKv mm_kv_u32(const char* k, uint32_t v)
{
    MmGgufKv kv{k, 4, {}};
    mm_put_int(kv.val, v, 4);
    return kv;
}

static MmGgufKv mm_kv_f32(const char* k, float v)
{
    uint32_t b = 0;
    memcpy(&b, &v, sizeof(b));
    MmGgufKv kv{k, 6, {}};
    mm_put_int(kv.val, b, 4);
    return kv;
}

static MmGgufKv mm_kv_str(const char* k, const char* s)
{
    MmGgufKv kv{k, 8, {}};
    mm_put_str(kv.val, s);
    return kv;
}

static MmGgufKv mm_kv_bool(const char* k, bool v)
{
    return {k, 7, {v ? uint8_t(1) : uint8_t(0)}};
}

static MmGgufKv mm_kv_i32s(const char* k, const std::vector<int32_t>& vs)
{
    MmGgufKv kv{k, 9, {}};
    mm_put_int(kv.val, 5, 4);
    mm_put_int(kv.val, vs.size(), 8);
    for (size_t i = 0; i < vs.size(); ++i)
        mm_put_int(kv.val, static_cast<uint32_t>(vs[i]), 4);
    return kv;
}

static MmGgufKv mm_kv_strs(const char* k, const std::vector<std::string>& vs)
{
    MmGgufKv kv{k, 9, {}};
    mm_put_int(kv.val, 8, 4);
    mm_put_int(kv.val, vs.size(), 8);
    for (size_t i = 0; i < vs.size(); ++i)
        mm_put_str(kv.val, vs[i]);
    return kv;
}

static MmGgufTen mm_ten_f32(const char* name, std::vector<uint32_t> dims, float base, float step)
{
    size_t n = 1;
    for (size_t i = 0; i < dims.size(); ++i)
        n *= dims[i];
    const std::vector<float> vals = fill_pattern(n, base, step);
    MmGgufTen t{name, dims, 0, std::vector<uint8_t>(n * sizeof(float))};
    memcpy(t.data.data(), vals.data(), t.data.size());
    return t;
}

static MmGgufTen mm_ten_q8(const char* name, uint32_t cols, uint32_t rows, int8_t val)
{
    const size_t nblk = static_cast<size_t>(rows) * (cols / 32);
    MmGgufTen t{name, {cols, rows}, 8, std::vector<uint8_t>(nblk * 34, 0)};
    for (size_t b = 0; b < nblk; ++b)
    {
        uint8_t* p = t.data.data() + b * 34;
        p[0] = 0x1Fu;
        p[1] = 0x21u;
        for (int k = 0; k < 32; ++k)
            p[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(val + (k & 3)));
    }
    return t;
}

static bool write_mm_gguf(const std::string& path,
                          const std::vector<MmGgufKv>& kvs,
                          const std::vector<MmGgufTen>& tens)
{
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    mm_put_int(buf, 3, 4);
    mm_put_int(buf, tens.size(), 8);
    mm_put_int(buf, kvs.size(), 8);
    for (size_t i = 0; i < kvs.size(); ++i)
    {
        mm_put_str(buf, kvs[i].key);
        mm_put_int(buf, kvs[i].type, 4);
        buf.insert(buf.end(), kvs[i].val.begin(), kvs[i].val.end());
    }
    uint64_t off = 0;
    for (size_t i = 0; i < tens.size(); ++i)
    {
        off = (off + 31u) & ~uint64_t(31u);
        mm_put_str(buf, tens[i].name);
        mm_put_int(buf, tens[i].dims.size(), 4);
        for (size_t d = 0; d < tens[i].dims.size(); ++d)
            mm_put_int(buf, tens[i].dims[d], 8);
        mm_put_int(buf, tens[i].type, 4);
        mm_put_int(buf, off, 8);
        off += tens[i].data.size();
    }
    while (buf.size() % 32 != 0)
        buf.push_back(0);
    const size_t base = buf.size();
    off = 0;
    for (size_t i = 0; i < tens.size(); ++i)
    {
        off = (off + 31u) & ~uint64_t(31u);
        buf.resize(base + static_cast<size_t>(off), 0);
        buf.insert(buf.end(), tens[i].data.begin(), tens[i].data.end());
        off += tens[i].data.size();
    }
    FILE* f = fopen(path.c_str(), "wb");
    if (!f)
        return false;
    const bool ok = fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    fclose(f);
    return ok;
}

static int test_qwen4_mmproj()
{
    MmTempPkg pkg;
    TEST_CHECK(pkg.init("ncnn_moe_qwen4_mmproj"));
    const std::string text_dir = pkg.dir + "/text";
    const std::string vis_dir = pkg.dir + "/vis";
    TEST_CHECK(fs_create_directories(text_dir) && fs_create_directories(vis_dir));

    const uint32_t dim = 32, nh = 2, inter = 64, patch = 4, merge = 2, out_dim = 64, pos_sz = 16;
    const uint32_t mc = dim * merge * merge;
    const std::vector<MmGgufKv> text_kv = {
        mm_kv_str("general.architecture", "qwen4exp"),
        mm_kv_u32("split.count", 1), mm_kv_u32("split.no", 0), mm_kv_u32("split.tensors.count", 3),
        mm_kv_u32("qwen4exp.block_count", 1), mm_kv_u32("qwen4exp.context_length", 128),
        mm_kv_u32("qwen4exp.embedding_length", out_dim),
        mm_kv_u32("qwen4exp.expert_feed_forward_length", 128),
        mm_kv_u32("qwen4exp.expert_shared_feed_forward_length", 128),
        mm_kv_u32("qwen4exp.expert_count", 2), mm_kv_u32("qwen4exp.expert_used_count", 1),
        mm_kv_u32("qwen4exp.attention.head_count", 2), mm_kv_u32("qwen4exp.attention.head_count_kv", 1),
        mm_kv_u32("qwen4exp.attention.key_length", 64), mm_kv_u32("qwen4exp.rope.dimension_count", 64),
        mm_kv_i32s("qwen4exp.rope.dimension_sections", {11, 11, 10, 0}),
        mm_kv_f32("qwen4exp.rope.freq_base", 10000.0f),
        mm_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f),
        mm_kv_u32("qwen4exp.ssm.group_count", 1), mm_kv_u32("qwen4exp.ssm.time_step_rank", 1),
        mm_kv_u32("qwen4exp.ssm.state_size", 16), mm_kv_u32("qwen4exp.ssm.inner_size", 16),
        mm_kv_u32("qwen4exp.ssm.conv_kernel", 4),
        mm_kv_u32("qwen4exp.hyper_connection.count", 2), mm_kv_u32("qwen4exp.hyper_connection.low_rank", 8),
        mm_kv_u32("qwen4exp.attention.indexer.head_count", 1),
        mm_kv_u32("qwen4exp.attention.indexer.key_length", 16),
        mm_kv_u32("qwen4exp.attention.indexer.top_k", 4),
        mm_kv_i32s("qwen4exp.attention.compress_ratios", {4}),
        mm_kv_i32s("qwen4exp.ple.layers", {0}), mm_kv_u32("qwen4exp.ple.ngram_size", 2),
        mm_kv_u32("qwen4exp.ple.heads_per_ngram", 1), mm_kv_u32("qwen4exp.ple.conv_kernel", 2),
        mm_kv_i32s("qwen4exp.ple.head_vocab_sizes", {16}),
        mm_kv_u32("qwen4exp.ple.eos_token_id", 0), mm_kv_u32("qwen4exp.ple.image_token_id", 3),
        mm_kv_strs("tokenizer.ggml.tokens", {"<eos>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"})};
    const std::vector<MmGgufTen> text_tens = {
        mm_ten_f32("token_embd.weight", {out_dim, 5}, 0.0f, 0.01f),
        mm_ten_f32("blk.0.attn_q.weight", {out_dim, 128}, 0.0f, 0.01f),
        mm_ten_f32("per_layer_token_embd.weight", {16, out_dim}, 0.0f, 0.01f)};

    const std::vector<MmGgufKv> mm_kv = {
        mm_kv_str("general.architecture", "clip"), mm_kv_bool("clip.has_vision_encoder", true),
        mm_kv_u32("clip.vision.block_count", 1), mm_kv_u32("clip.vision.embedding_length", dim),
        mm_kv_u32("clip.vision.attention.head_count", nh), mm_kv_u32("clip.vision.feed_forward_length", inter),
        mm_kv_u32("clip.vision.patch_size", patch), mm_kv_u32("clip.vision.spatial_merge_size", merge),
        mm_kv_u32("clip.vision.projection_dim", out_dim),
        mm_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        mm_kv_u32("clip.vision.image_min_pixels", 64), mm_kv_u32("clip.vision.image_max_pixels", 1024)};
    const std::vector<MmGgufTen> mm_tens = {
        mm_ten_f32("v.patch_embd.weight", {patch, patch, 3, dim}, 0.01f, 0.002f),
        mm_ten_f32("v.patch_embd.weight.1", {patch, patch, 3, dim}, -0.01f, 0.003f),
        mm_ten_f32("v.patch_embd.bias", {dim}, 0.0f, 0.001f),
        mm_ten_f32("v.position_embd.weight", {dim, pos_sz}, 0.0f, 0.002f),
        mm_ten_f32("v.blk.0.ln1.weight", {dim}, 1.0f, 0.0f), mm_ten_f32("v.blk.0.ln1.bias", {dim}, 0.0f, 0.0f),
        mm_ten_q8("v.blk.0.attn_qkv.weight", dim, dim * 3, 1), mm_ten_f32("v.blk.0.attn_qkv.bias", {dim * 3}, 0.0f, 0.001f),
        mm_ten_q8("v.blk.0.attn_out.weight", dim, dim, 1), mm_ten_f32("v.blk.0.attn_out.bias", {dim}, 0.0f, 0.001f),
        mm_ten_f32("v.blk.0.ln2.weight", {dim}, 1.0f, 0.0f), mm_ten_f32("v.blk.0.ln2.bias", {dim}, 0.0f, 0.0f),
        mm_ten_q8("v.blk.0.ffn_up.weight", dim, inter, 1), mm_ten_f32("v.blk.0.ffn_up.bias", {inter}, 0.0f, 0.0f),
        mm_ten_q8("v.blk.0.ffn_down.weight", inter, dim, -1), mm_ten_f32("v.blk.0.ffn_down.bias", {dim}, 0.0f, 0.0f),
        mm_ten_f32("v.post_ln.weight", {dim}, 1.0f, 0.0f), mm_ten_f32("v.post_ln.bias", {dim}, 0.0f, 0.0f),
        mm_ten_q8("mm.0.weight", mc, mc, 1), mm_ten_f32("mm.0.bias", {mc}, 0.0f, 0.0f),
        mm_ten_q8("mm.2.weight", mc, out_dim, 1), mm_ten_f32("mm.2.bias", {out_dim}, 0.0f, 0.0f)};
    TEST_CHECK(write_mm_gguf(text_dir + "/qwen4-00001-of-00001.gguf", text_kv, text_tens));
    TEST_CHECK(write_mm_gguf(text_dir + "/mmproj-test-Q8_0.gguf", mm_kv, mm_tens));

    // Auto-discovery ignores companion mmproj*.gguf; manifest emits mRoPE and vision tokens.
    auto main_ar = GgufArchive::open(FilePath(text_dir));
    auto found_mm = discover_mmproj_gguf(FilePath(text_dir));
    TEST_CHECK(static_cast<bool>(main_ar) && static_cast<bool>(found_mm));
    auto manifest = gguf_model_manifest(main_ar.value());
    TEST_CHECK(static_cast<bool>(manifest));
    TEST_CHECK(manifest.value().find("\"mrope_section\":[11,11,10]") != std::string::npos);
    TEST_CHECK(manifest.value().find("\"mrope_interleaved\":true") != std::string::npos);
    TEST_CHECK(manifest.value().find("\"vision_start_token_id\":1") != std::string::npos);
    TEST_CHECK(manifest.value().find("\"image_token_id\":3") != std::string::npos);
    TEST_CHECK(manifest.value().find("\"video_token_id\":4") != std::string::npos);

    auto mm_ar = GgufArchive::open(*found_mm);
    TEST_CHECK(static_cast<bool>(mm_ar));
    auto mm_cfg = gguf_mmproj_config(mm_ar.value(), VisArch::Qwen, out_dim, manifest.value());
    TEST_CHECK(static_cast<bool>(mm_cfg) && mm_cfg.value().vit.tp == 2 && mm_cfg.value().img_tok == 3);
    TEST_CHECK(!gguf_mmproj_config(mm_ar.value(), VisArch::DeepSeek, out_dim, manifest.value()));
    auto bmp = write_bmp(8, 8, std::vector<uint8_t>(8 * 8 * 3, 128));
    TEST_CHECK(static_cast<bool>(bmp));
    MmEngine gguf_eng(mm_cfg.value(), *found_mm, 0);
    auto v0 = gguf_eng.enc_bmp(bmp.value());
    TEST_CHECK(static_cast<bool>(v0) && v0.value().emb.size() == static_cast<size_t>(v0.value().n_tok) * out_dim);
    for (size_t i = 0; i < v0.value().emb.size(); ++i)
        TEST_CHECK(isfinite(v0.value().emb[i]));

    // Cross-format safetensors vision_config overlay onto GGUF text hidden size.
    const char* vis_cfg = "{\"image_token_id\":3,\"video_token_id\":4,\"vision_start_token_id\":1,"
                          "\"vision_end_token_id\":2,\"vision_config\":{\"depth\":1,\"hidden_size\":32,"
                          "\"num_heads\":2,\"intermediate_size\":64,\"patch_size\":4,\"temporal_patch_size\":2,"
                          "\"spatial_merge_size\":2,\"out_hidden_size\":64,\"num_position_embeddings\":16}}";
    TEST_CHECK(write_text_file(vis_dir + "/config.json", vis_cfg));
    TEST_CHECK(write_f32_safetensors_file(vis_dir + "/model.safetensors",
                                          make_qwen_vit_specs(dim, inter, patch, 2, merge, out_dim, pos_sz)));
    MoeModelDescriptor desc;
    desc.hidden_size = out_dim;
    TEST_CHECK(static_cast<bool>(parse_qwen_vision_config(vis_cfg, desc, "mmproj ")));
    TEST_CHECK(desc.mm_cfg != nullptr && desc.mm_cfg->vit.enabled() && desc.mm_cfg->img_tok == 3);
    MmEngine st_eng(*desc.mm_cfg, FilePath(vis_dir), 0);
    auto v1 = st_eng.enc_bmp(bmp.value());
    TEST_CHECK(static_cast<bool>(v1) && v1.value().emb.size() == static_cast<size_t>(v1.value().n_tok) * out_dim);

    // DeepSeek-V4 mmproj GGUF (SwiGLU + aligner, no position_embd) and safetensors config.
    const std::vector<MmGgufKv> ds_kv = {
        mm_kv_str("general.architecture", "clip"),
        mm_kv_str("clip.projector_type", "deepseek"),
        mm_kv_bool("clip.has_vision_encoder", true),
        mm_kv_u32("clip.vision.block_count", 1), mm_kv_u32("clip.vision.embedding_length", dim),
        mm_kv_u32("clip.vision.attention.head_count", nh), mm_kv_u32("clip.vision.feed_forward_length", inter),
        mm_kv_u32("clip.vision.patch_size", patch), mm_kv_u32("clip.vision.spatial_merge_size", merge),
        mm_kv_u32("clip.vision.projection_dim", out_dim),
        mm_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f)};
    const std::vector<MmGgufTen> ds_tens = {
        mm_ten_f32("v.patch_embd.weight", {patch, patch, 3, dim}, 0.01f, 0.002f),
        mm_ten_f32("v.blk.0.ln1.weight", {dim}, 1.0f, 0.0f),
        mm_ten_q8("v.blk.0.attn_qkv.weight", dim, dim * 3, 1),
        mm_ten_q8("v.blk.0.attn_out.weight", dim, dim, 1),
        mm_ten_f32("v.blk.0.ln2.weight", {dim}, 1.0f, 0.0f),
        mm_ten_q8("v.blk.0.ffn_gate.weight", dim, inter, 1),
        mm_ten_q8("v.blk.0.ffn_up.weight", dim, inter, 1),
        mm_ten_q8("v.blk.0.ffn_down.weight", inter, dim, -1),
        mm_ten_f32("v.post_ln.weight", {dim}, 1.0f, 0.0f),
        mm_ten_q8("mm.0.weight", mc, mc, 1),
        mm_ten_q8("mm.2.weight", mc, out_dim, 1)};
    const std::string ds_mm_path = pkg.dir + "/mmproj-ds-Q8_0.gguf";
    TEST_CHECK(write_mm_gguf(ds_mm_path, ds_kv, ds_tens));
    auto ds_ar = GgufArchive::open(FilePath(ds_mm_path));
    TEST_CHECK(static_cast<bool>(ds_ar));
    auto ds_cfg = gguf_mmproj_config(ds_ar.value(), VisArch::DeepSeek, out_dim, {});
    TEST_CHECK(static_cast<bool>(ds_cfg) && ds_cfg.value().vit.arch == VisArch::DeepSeek && !ds_cfg.value().uses_mrope);
    TEST_CHECK(!gguf_mmproj_config(ds_ar.value(), VisArch::Qwen, out_dim, {}));
    MmEngine ds_eng(ds_cfg.value(), FilePath(ds_mm_path), 0);
    auto v2 = ds_eng.enc_bmp(bmp.value());
    TEST_CHECK(static_cast<bool>(v2) && v2.value().emb.size() == static_cast<size_t>(v2.value().n_tok) * out_dim);
    for (size_t i = 0; i < v2.value().emb.size(); ++i)
        TEST_CHECK(isfinite(v2.value().emb[i]));

    MoeModelDescriptor ds_desc;
    ds_desc.hidden_size = out_dim;
    const char* ds_vis_cfg = "{\"vision_config\":{\"depth\":1,\"hidden_size\":32,\"num_heads\":2,"
                             "\"intermediate_size\":64,\"patch_size\":4,\"downsample_ratio\":2}}";
    TEST_CHECK(static_cast<bool>(parse_deepseek_vision_config(ds_vis_cfg, ds_desc)));
    TEST_CHECK(ds_desc.mm_cfg != nullptr && ds_desc.mm_cfg->vit.arch == VisArch::DeepSeek);

    // Unknown projector_type and pure-text qwen3 GGUF reject mmproj cleanly.
    const std::vector<MmGgufKv> bad_kv = {
        mm_kv_str("general.architecture", "clip"),
        mm_kv_str("clip.projector_type", "llava")};
    const std::string bad_mm_path = pkg.dir + "/mmproj-llava.gguf";
    TEST_CHECK(write_mm_gguf(bad_mm_path, bad_kv, {}));
    auto bad_ar = GgufArchive::open(FilePath(bad_mm_path));
    TEST_CHECK(static_cast<bool>(bad_ar));
    TEST_CHECK(!gguf_mmproj_config(bad_ar.value(), VisArch::Qwen, out_dim, {}));

    const std::vector<MmGgufKv> q3_kv = {
        mm_kv_str("general.architecture", "qwen3"),
        mm_kv_u32("qwen3.block_count", 1), mm_kv_u32("qwen3.context_length", 128),
        mm_kv_u32("qwen3.embedding_length", out_dim), mm_kv_u32("qwen3.attention.head_count", 2),
        mm_kv_u32("qwen3.attention.head_count_kv", 1), mm_kv_u32("qwen3.feed_forward_length", 128),
        mm_kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f), mm_kv_f32("qwen3.rope.freq_base", 10000.0f),
        mm_kv_strs("tokenizer.ggml.tokens", {"<eos>", "hi"})};
    const std::vector<MmGgufTen> q3_tens = {
        mm_ten_f32("token_embd.weight", {out_dim, 2}, 0.0f, 0.01f)};
    const std::string q3_path = pkg.dir + "/qwen3.gguf";
    TEST_CHECK(write_mm_gguf(q3_path, q3_kv, q3_tens));
    ModelInput q3_in;
    TEST_CHECK(!q3_in.open(FilePath(q3_path), {}, true, *found_mm));

    pkg.cleanup();
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    ncnn::moe::test_srand(7767517);
    return 0
           || ncnn::moe::test_mm_bmp_and_wav()
           || ncnn::moe::test_mm_adapters()
           || ncnn::moe::test_mm_bmp_discrete_roundtrip()
           || ncnn::moe::test_mm_audio_conformer()
           || ncnn::moe::test_mm_multispan_prefill()
           || ncnn::moe::test_mm_vit_forward()
           || ncnn::moe::test_qwen4_mmproj();
}
