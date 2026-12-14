#include "testutil.h"

#include "engine/modelloader.h"
#include "kernels/bfloat16.h"
#include "kernels/float8.h"
#include "kernels/mxfp4.h"
#include "kernels/qnk.h"
#include "models/gguf.h"
#include "models/safetensors.h"
#include "ncnn/moe/compat.h"
#include "ncnn/moe/modeladapter.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/runtime.h"

#include <cstring>
#include <fstream>
#include <limits>
#include <math.h>
#include <sstream>
#include <string>
#include <vector>

namespace ncnn {
namespace moe {

struct GgufFixtureMeta
{
    std::string key;
    uint32_t type;
    std::vector<uint8_t> payload;
};

struct GgufFixtureTensor
{
    std::string name;
    uint32_t ggml_type;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> payload;
};

struct SafetensorFileBuilder
{
    size_t count = 0;
    std::ostringstream header;
    std::vector<uint8_t> data;

    void add(const std::string& name,
             const char* dtype,
             const std::vector<uint32_t>& shape,
             const void* values,
             size_t size)
    {
        if (count++ != 0)
            header << ',';
        header << '"' << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i)
        {
            if (i != 0)
                header << ',';
            header << shape[i];
        }
        header << "],\"data_offsets\":[" << data.size() << ',' << (data.size() + size) << "]}";
        const size_t offset = data.size();
        data.resize(offset + size);
        if (size != 0 && values)
            std::memcpy(data.data() + offset, values, size);
    }

    bool write(const FilePath& file_path) const
    {
        std::string encoded = '{' + header.str() + '}';
        encoded.append((8 - encoded.size() % 8) % 8, ' ');
        const uint64_t length = static_cast<uint64_t>(encoded.size());
        std::ofstream stream = fs_open_ofstream(file_path, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(&length), sizeof(length));
        stream.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
        if (!data.empty())
            stream.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        return static_cast<bool>(stream);
    }
};

class PreflightTestAdapter final : public ModelAdapter
{
public:
    explicit PreflightTestAdapter(uint32_t& map_calls_ref,
                                  DType expert_dtype_val = DType::BFloat16,
                                  bool dense_qnk_val = false)
        : map_calls(map_calls_ref),
          expert_dtype(expert_dtype_val),
          dense_qnk(dense_qnk_val)
    {
    }

    bool can_load(const ModelManifest& manifest) const override
    {
        return manifest.model_type == "native_awq_preflight_test";
    }

    Result<MoeModelDescriptor> parse_model(const ModelPackage& package) const override
    {
        MoeModelDescriptor descriptor;
        descriptor.model_type = package.manifest.model_type;
        descriptor.vocabulary_size = 16;
        const uint32_t dim = is_qnk_dtype(expert_dtype) ? 32u : 16u;
        descriptor.hidden_size = dim;
        descriptor.intermediate_size = dim;
        descriptor.expert_count = dense_qnk ? 0u : 1u;
        descriptor.experts_per_token = dense_qnk ? 0u : 1u;
        LayerDescriptor layer;
        if (dense_qnk)
        {
            layer.dense.intermediate_size = dim;
            layer.dense.gate_weight_dtype = expert_dtype;
        }
        else
        {
            layer.moe.expert_count = 1;
            layer.moe.top_k = 1;
            layer.moe.intermediate_size = dim;
            layer.moe.expert_weight_dtype = expert_dtype;
        }
        descriptor.layers.push_back(layer);
        return descriptor;
    }

    Result<WeightMapping> map_weights(const ModelPackage&, const MoeModelDescriptor&) const override
    {
        ++map_calls;
        return Error{ErrorCode::InternalError, "map_weights reached before loader preflight rejection"};
    }

private:
    uint32_t& map_calls;
    DType expert_dtype;
    bool dense_qnk;
};

struct PreflightOptionCase
{
    Option option;
    uint64_t physical_memory_size;
    const char* error_message;
};

static void append_le(std::vector<uint8_t>& out, uint64_t value, size_t width)
{
    for (size_t i = 0; i < width; ++i)
        out.push_back(static_cast<uint8_t>(value >> (i * 8)));
}

static void append_gguf_str(std::vector<uint8_t>& out, const std::string& s)
{
    append_le(out, s.size(), 8);
    out.insert(out.end(), s.begin(), s.end());
}

static uint32_t float_bits(float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static std::vector<uint8_t> build_gguf_bytes(const std::vector<GgufFixtureMeta>& metadata,
                                             const std::vector<GgufFixtureTensor>& tensors)
{
    std::vector<uint8_t> bytes;
    bytes.push_back('G');
    bytes.push_back('G');
    bytes.push_back('U');
    bytes.push_back('F');
    append_le(bytes, 3, 4);
    append_le(bytes, tensors.size(), 8);
    append_le(bytes, metadata.size(), 8);
    for (size_t mi = 0; mi < metadata.size(); ++mi)
    {
        append_gguf_str(bytes, metadata[mi].key);
        append_le(bytes, metadata[mi].type, 4);
        bytes.insert(bytes.end(), metadata[mi].payload.begin(), metadata[mi].payload.end());
    }
    uint64_t offset = 0;
    for (size_t ti = 0; ti < tensors.size(); ++ti)
    {
        append_gguf_str(bytes, tensors[ti].name);
        append_le(bytes, tensors[ti].shape.size(), 4);
        for (size_t si = 0; si < tensors[ti].shape.size(); ++si)
            append_le(bytes, tensors[ti].shape[si], 8);
        append_le(bytes, tensors[ti].ggml_type, 4);
        append_le(bytes, offset, 8);
        offset += tensors[ti].payload.size();
        offset += (32 - offset % 32) % 32;
    }
    bytes.resize(bytes.size() + (32 - bytes.size() % 32) % 32);
    for (size_t ti = 0; ti < tensors.size(); ++ti)
    {
        bytes.insert(bytes.end(), tensors[ti].payload.begin(), tensors[ti].payload.end());
        bytes.resize(bytes.size() + (32 - bytes.size() % 32) % 32);
    }
    return bytes;
}

static bool write_binary_file(const FilePath& path, const std::vector<uint8_t>& bytes)
{
    std::ofstream stream = fs_open_ofstream(path, std::ios::binary);
    if (!bytes.empty())
        stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(stream);
}

static int test_gguf_archive()
{
    const std::string dir_str = test_make_temp_dir("ncnn_moe_fmt_gguf");
    TEST_CHECK(!dir_str.empty());
    const FilePath dir(dir_str);

    std::vector<GgufFixtureMeta> meta;
    {
        GgufFixtureMeta m;
        m.key = "general.architecture";
        m.type = 8;
        append_gguf_str(m.payload, "testarch");
        meta.push_back(m);
    }
    {
        GgufFixtureMeta m;
        m.key = "testarch.block_count";
        m.type = 4;
        append_le(m.payload, 3, 4);
        meta.push_back(m);
    }
    {
        GgufFixtureMeta m;
        m.key = "testarch.offset";
        m.type = 5;
        append_le(m.payload, static_cast<uint64_t>(static_cast<int32_t>(-7)), 4);
        meta.push_back(m);
    }
    {
        GgufFixtureMeta m;
        m.key = "testarch.eps";
        m.type = 6;
        append_le(m.payload, float_bits(1.5e-5f), 4);
        meta.push_back(m);
    }
    {
        GgufFixtureMeta m;
        m.key = "testarch.flag";
        m.type = 7;
        m.payload.push_back(1);
        meta.push_back(m);
    }
    {
        GgufFixtureMeta m;
        m.key = "tokenizer.ggml.tokens";
        m.type = 9;
        append_le(m.payload, 8, 4);
        append_le(m.payload, 2, 8);
        append_gguf_str(m.payload, "hello");
        append_gguf_str(m.payload, "world");
        meta.push_back(m);
    }

    std::vector<GgufFixtureTensor> tensors;
    {
        GgufFixtureTensor t;
        t.name = "tok_embd.weight";
        t.ggml_type = 0; // F32
        t.shape = {4, 2};
        t.payload.resize(8 * sizeof(float), 0);
        tensors.push_back(t);
    }
    {
        GgufFixtureTensor t;
        t.name = "blk.0.attn_q.weight";
        t.ggml_type = 8; // Q8_0
        t.shape = {32, 4};
        t.payload.resize(4 * qnk_block_bytes(DType::Q8_0), 0);
        tensors.push_back(t);
    }
    {
        GgufFixtureTensor t;
        t.name = "blk.0.ffn_down.weight";
        t.ggml_type = 30; // BF16
        t.shape = {8, 4};
        t.payload.resize(32 * sizeof(uint16_t), 0);
        tensors.push_back(t);
    }

    const FilePath gguf_path = dir / "model.gguf";
    const std::vector<uint8_t> valid = build_gguf_bytes(meta, tensors);
    TEST_CHECK(write_binary_file(gguf_path, valid));

    const Result<GgufArchive> opened = GgufArchive::open(gguf_path);
    TEST_CHECK(static_cast<bool>(opened));
    const GgufArchive& archive = opened.value();

    const GgufMetadataValue* arch = archive.find_metadata("general.architecture");
    TEST_CHECK(arch && arch->string() && *arch->string() == "testarch");
    const GgufMetadataValue* blocks = archive.find_metadata("testarch.block_count");
    TEST_CHECK(blocks && blocks->unsigned_integer() && *blocks->unsigned_integer() == 3u);
    const GgufMetadataValue* offset = archive.find_metadata("testarch.offset");
    TEST_CHECK(offset && offset->integer() && *offset->integer() == -7);
    const GgufMetadataValue* eps = archive.find_metadata("testarch.eps");
    TEST_CHECK(eps && eps->number());
    TEST_CHECK_NEAR(static_cast<float>(*eps->number()), 1.5e-5f, 1e-8f);
    const GgufMetadataValue* flag = archive.find_metadata("testarch.flag");
    TEST_CHECK(flag && flag->boolean() && *flag->boolean());
    const GgufMetadataValue* tokens = archive.find_metadata("tokenizer.ggml.tokens");
    TEST_CHECK(tokens && tokens->array() && tokens->array()->size() == 2);

    const GgufTensorInfo* embd = archive.find("tok_embd.weight");
    TEST_CHECK(embd && embd->dtype == DType::Float32 && embd->shape.size() == 2
               && embd->shape[0] == 2 && embd->shape[1] == 4);
    const GgufTensorInfo* q8 = archive.find("blk.0.attn_q.weight");
    TEST_CHECK(q8 && q8->dtype == DType::Q8_0 && q8->shape[0] == 4 && q8->shape[1] == 32);
    const GgufTensorInfo* bf = archive.find("blk.0.ffn_down.weight");
    TEST_CHECK(bf && bf->dtype == DType::BFloat16 && bf->shape[0] == 4 && bf->shape[1] == 8);

    std::vector<uint8_t> bad_magic = valid;
    bad_magic[0] = 'X';
    const FilePath bad_path = dir / "bad.gguf";
    TEST_CHECK(write_binary_file(bad_path, bad_magic));
    TEST_CHECK(!GgufArchive::open(bad_path));

    test_remove_temp_dir(dir_str);
    return 0;
}

static int test_gguf_block_codecs()
{
    const uint32_t rows = 2;
    const uint32_t blocks_per_row = 2;
    const uint32_t cols = blocks_per_row * 32u;
    std::vector<uint8_t> raw_blocks(rows * blocks_per_row * 16u);
    std::vector<uint8_t> raw_scales(rows * blocks_per_row);
    for (size_t i = 0; i < raw_blocks.size(); ++i)
        raw_blocks[i] = static_cast<uint8_t>((i * 29 + 11) & 0xffu);
    for (size_t i = 0; i < raw_scales.size(); ++i)
        raw_scales[i] = static_cast<uint8_t>(125 + i);

    std::vector<uint8_t> packed(rows * blocks_per_row * 17u);
    TEST_CHECK(pack_gguf_mxfp4(raw_blocks, raw_scales, packed));

    std::vector<uint8_t> unpacked_blocks(raw_blocks.size(), 0);
    std::vector<uint8_t> unpacked_scales(raw_scales.size(), 0);
    TEST_CHECK(unpack_gguf_mxfp4(packed, unpacked_blocks, unpacked_scales));
    TEST_CHECK(unpacked_blocks == raw_blocks && unpacked_scales == raw_scales);

    const size_t block_stride = 48u;
    const size_t scale_stride = 4u;
    std::vector<uint8_t> strided_blocks(rows * block_stride, 0xaa);
    std::vector<uint8_t> strided_scales(rows * scale_stride, 0x55);
    TEST_CHECK(unpack_gguf_mxfp4_rows(packed, blocks_per_row, block_stride, scale_stride, strided_blocks, strided_scales));
    for (uint32_t r = 0; r < rows; ++r)
    {
        for (size_t b = 0; b < blocks_per_row * 16u; ++b)
            TEST_CHECK(strided_blocks[r * block_stride + b] == raw_blocks[r * blocks_per_row * 16u + b]);
        TEST_CHECK(strided_blocks[r * block_stride + blocks_per_row * 16u] == 0xaa);
        for (size_t b = 0; b < blocks_per_row; ++b)
            TEST_CHECK(strided_scales[r * scale_stride + b] == raw_scales[r * blocks_per_row + b]);
        TEST_CHECK(strided_scales[r * scale_stride + blocks_per_row] == 0x55);
    }

    float deq_mxfp4[32];
    mxfp4_dequantize_block(raw_blocks.data(), raw_scales[0], deq_mxfp4);
    for (int i = 0; i < 32; ++i)
        TEST_CHECK(isfinite(deq_mxfp4[i]));
    (void)cols;

    static const DType dtypes[] = {
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q8_0,
        DType::Q2K,
        DType::Q3K,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Q8K,
        DType::IQ4NL,
        DType::IQ4XS,
        DType::IQ2XXS,
        DType::IQ2XS,
        DType::IQ2S,
        DType::IQ3XXS,
        DType::IQ3S,
        DType::IQ1S,
        DType::IQ1M,
        DType::TQ1_0,
        DType::TQ2_0,
        DType::Q1_0,
        DType::Q2_0,
        DType::NvFp4,
    };
    const size_t dtype_count = sizeof(dtypes) / sizeof(dtypes[0]);
    for (size_t di = 0; di < dtype_count; ++di)
    {
        const DType dt = dtypes[di];
        const uint32_t bs = qnk_block_size(dt);
        const size_t bb = qnk_block_bytes(dt);
        TEST_CHECK(bs > 0 && bb > 0);
        TEST_CHECK(qnk_shape_supported(dt, 4, bs));
        TEST_CHECK(!qnk_shape_supported(dt, 4, bs - 1));
        TEST_CHECK(qnk_storage_bytes(dt, 4, bs) == static_cast<uint64_t>(4) * bb);

        const TensorData mat = test_make_qnk_tensor(dt, 1, bs);
        std::vector<float> decoded(bs, 0.0f);
        qnk_dequantize_block(dt, mat.quantized_data.data(), decoded.data());

        std::vector<float> act(bs);
        double ref_dot = 0.0;
        for (uint32_t c = 0; c < bs; ++c)
        {
            act[c] = test_rand_float(-0.5f, 0.5f);
            ref_dot += static_cast<double>(decoded[c]) * static_cast<double>(act[c]);
        }
        const float actual_dot = qnk_dot_block(dt, mat.quantized_data.data(), act.data());
        TEST_CHECK_NEAR(actual_dot, static_cast<float>(ref_dot), 1e-3f + 1e-4f * fabsf(static_cast<float>(ref_dot)));
    }
    return 0;
}

static int test_safetensors_quant_archive()
{
    const std::string dir_str = test_make_temp_dir("ncnn_moe_fmt_st");
    TEST_CHECK(!dir_str.empty());
    const FilePath dir(dir_str);

    const float f32_vals[4] = {1.25f, -2.5f, 0.5f, 3.0f};
    uint16_t bf16_vals[4];
    uint8_t fp8_vals[4];
    for (int i = 0; i < 4; ++i)
    {
        bf16_vals[i] = float_to_bfloat16(f32_vals[i]);
        fp8_vals[i] = float_to_float8_e4m3(f32_vals[i]);
    }
    const float fp8_scale = 2.0f;
    const TensorData q8_src = test_make_qnk_tensor(DType::Q8_0, 2, 32);
    const TensorData mx_src = test_make_mxfp4_tensor(2, 32);

    SafetensorFileBuilder builder;
    builder.add("norm.weight", "F32", {4}, f32_vals, sizeof(f32_vals));
    builder.add("embed.weight", "BF16", {2, 2}, bf16_vals, sizeof(bf16_vals));
    builder.add("proj.weight", "F8_E4M3", {2, 2}, fp8_vals, sizeof(fp8_vals));
    builder.add("proj.weight_scale", "F32", {1}, &fp8_scale, sizeof(fp8_scale));
    builder.add("q8.weight", "U8", {2, static_cast<uint32_t>(qnk_block_bytes(DType::Q8_0))},
                q8_src.quantized_data.data(), q8_src.quantized_data.size());
    builder.add("mx.blocks", "I8", {2, 16}, mx_src.mxfp4_blocks.data(), mx_src.mxfp4_blocks.size());
    builder.add("mx.scales", "F8_E8M0", {2, 1}, mx_src.mxfp4_scales.data(), mx_src.mxfp4_scales.size());
    const FilePath st_path = dir / "model.safetensors";
    TEST_CHECK(builder.write(st_path));

    const Result<SafetensorsArchive> opened = SafetensorsArchive::open_file(st_path);
    TEST_CHECK(static_cast<bool>(opened));
    const SafetensorsArchive& archive = opened.value();
    TEST_CHECK(archive.contains_tensor("norm.weight") && archive.has_float8_tensors());

    const Result<TensorData> norm = archive.load_tensor("norm.weight");
    TEST_CHECK(static_cast<bool>(norm) && norm.value().dtype == DType::Float32
               && norm.value().float32_values().size() == 4);
    TEST_CHECK(test_compare_floats(norm.value().float32_values().data(), f32_vals, 4, 1e-6f, "st_f32") == 0);

    const Result<TensorData> embed = archive.load_tensor("embed.weight");
    TEST_CHECK(static_cast<bool>(embed) && embed.value().dtype == DType::BFloat16
               && embed.value().bfloat16_values().size() == 4);
    for (int i = 0; i < 4; ++i)
        TEST_CHECK(embed.value().bfloat16_values()[i] == bf16_vals[i]);

    const Result<TensorData> fp8 = archive.load_float8_tensor("proj.weight", "proj.weight_scale");
    TEST_CHECK(static_cast<bool>(fp8) && fp8.value().dtype == DType::Float8E4M3
               && fp8.value().float8_values().size() == 4
               && fp8.value().quantization_scales.size() == 1);
    TEST_CHECK_NEAR(fp8.value().quantization_scales[0], 2.0f, 1e-6f);

    const Result<TensorData> q8 = archive.load_qnk_tensor("q8.weight", DType::Q8_0, 2, 32);
    TEST_CHECK(static_cast<bool>(q8) && q8.value().dtype == DType::Q8_0
               && q8.value().qnk_values().size() == q8_src.quantized_data.size());

    const Result<TensorData> mx = archive.load_mxfp4_tensor("mx.blocks", "mx.scales", 2, 32);
    TEST_CHECK(static_cast<bool>(mx) && mx.value().dtype == DType::MxFp4
               && mx.value().mxfp4_blocks.size() == mx_src.mxfp4_blocks.size()
               && mx.value().mxfp4_scales.size() == mx_src.mxfp4_scales.size());

    const FilePath bad_st = dir / "bad.safetensors";
    TEST_CHECK(write_binary_file(bad_st, {1, 2, 3, 4}));
    TEST_CHECK(!SafetensorsArchive::open_file(bad_st));

    test_remove_temp_dir(dir_str);
    return 0;
}

static int test_native_awq_preflight()
{
    Option invalid_mode;
    invalid_mode.expert_memory_mode = static_cast<ExpertMemoryMode>(3);
    Option over_budget;
    over_budget.host_memory_budget = 17;
    Option overflow_gpu;
    overflow_gpu.expert_gpu_cache_size = std::numeric_limits<uint64_t>::max();
    overflow_gpu.expert_gpu_victim_cache_size = 1;
    Option disabled_gpu_cache;
    disabled_gpu_cache.flags |= OptionDisableGpuExpertExecution;
    disabled_gpu_cache.expert_gpu_cache_size = 1;

    const PreflightOptionCase option_cases[4] = {
        {invalid_mode, 0, "expert memory mode is invalid"},
        {over_budget, 16, "host memory budget exceeds detected physical memory"},
        {overflow_gpu, 0, "the combined Expert GPU cache capacity overflows"},
        {disabled_gpu_cache, 0, "GPU Expert execution cannot be disabled while an Expert GPU cache is configured"},
    };
    for (size_t i = 0; i < 4; ++i)
    {
        RuntimeInfo info;
        info.physical_memory_size = option_cases[i].physical_memory_size;
        uint32_t map_calls = 0;
        std::vector<std::shared_ptr<ModelAdapter>> adapters;
        adapters.push_back(std::make_shared<PreflightTestAdapter>(map_calls));
        CompiledModel compiled;
        ModelLoader loader(info, adapters, option_cases[i].option, compiled);
        const Result<void> loaded = loader.load(FilePath());
        TEST_CHECK(!loaded && loaded.error().code == ErrorCode::InvalidArgument
                   && loaded.error().message == option_cases[i].error_message);
        TEST_CHECK(map_calls == 0);
    }

    const std::string dir_str = test_make_temp_dir("ncnn_moe_fmt_awq");
    TEST_CHECK(!dir_str.empty());
    const FilePath dir(dir_str);

    {
        std::ofstream cfg = fs_open_ofstream(dir / "config.json");
        cfg << "{\"model_type\":\"native_awq_preflight_test\",\"quantization_config\":"
            << "{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":8,\"version\":\"gemm\",\"zero_point\":true}}";
        TEST_CHECK(static_cast<bool>(cfg));
    }

    SafetensorFileBuilder st;
    std::vector<uint16_t> bf16_w(16 * 16, UINT16_C(0x3f80));
    std::vector<uint32_t> qw(16 * 1, 0u);
    std::vector<uint32_t> qz(2 * 1, 0u);
    std::vector<float> sc(2 * 8, 1.0f);
    st.add("model.layers.0.mlp.experts.0.gate_proj.weight", "BF16", {16, 16},
           bf16_w.data(), bf16_w.size() * sizeof(uint16_t));
    st.add("model.layers.0.mlp.experts.0.down_proj.qweight", "I32", {16, 1},
           qw.data(), qw.size() * sizeof(uint32_t));
    st.add("model.layers.0.mlp.experts.0.down_proj.qzeros", "I32", {2, 1},
           qz.data(), qz.size() * sizeof(uint32_t));
    st.add("model.layers.0.mlp.experts.0.down_proj.scales", "F32", {2, 8},
           sc.data(), sc.size() * sizeof(float));
    TEST_CHECK(st.write(dir / "model.safetensors"));

    for (int explicit_cache = 0; explicit_cache < 2; ++explicit_cache)
    {
        uint32_t map_calls = 0;
        Runtime runtime;
        runtime.register_adapter(std::make_shared<PreflightTestAdapter>(map_calls));
        Option opt;
        if (explicit_cache != 0)
            opt.expert_cache_size = 1;
        else
            opt.expert_memory_mode = ExpertMemoryMode::OnDemand;
        const Result<std::shared_ptr<Model>> model = runtime.load_model(dir, opt);
        TEST_CHECK(!model && model.error().code == ErrorCode::UnsupportedModel);
        TEST_CHECK(map_calls == 0);
    }

    {
        uint32_t map_calls = 0;
        RuntimeInfo info;
        std::vector<std::shared_ptr<ModelAdapter>> adapters;
        adapters.push_back(std::make_shared<PreflightTestAdapter>(map_calls, DType::Q4_0, true));
        Option opt;
        opt.optimization_flags |= OptimizationCpuPackedWeights;
        CompiledModel compiled;
        ModelLoader loader(info, adapters, opt, compiled);
        const Result<void> loaded = loader.load(dir);
        TEST_CHECK(!loaded && loaded.error().code == ErrorCode::UnsupportedModel);
        TEST_CHECK(map_calls == 0);
    }

    test_remove_temp_dir(dir_str);
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    ncnn::moe::test_srand(7767517);
    return 0
           || ncnn::moe::test_gguf_archive()
           || ncnn::moe::test_gguf_block_codecs()
           || ncnn::moe::test_safetensors_quant_archive()
           || ncnn::moe::test_native_awq_preflight();
}
