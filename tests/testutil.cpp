#include "testutil.h"

#include "kernels/bfloat16.h"
#include "kernels/float8.h"
#include "kernels/qnk.h"

#include "ncnn/moe/compat.h"

#include <chrono>
#include <cstring>

namespace ncnn {
namespace moe {

static uint64_t g_test_rng_state = UINT64_C(0x9e3779b97f4a7c15);

void test_srand(uint64_t seed)
{
    g_test_rng_state = seed != 0 ? seed : UINT64_C(0x9e3779b97f4a7c15);
}

uint64_t test_rand()
{
    uint64_t z = (g_test_rng_state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

float test_rand_float(float lo, float hi)
{
    const float u = static_cast<float>(test_rand() & 0xffffffu) / static_cast<float>(0x1000000u);
    float value = lo + u * (hi - lo);
    if (value < 0.0001f && value > -0.0001f)
        value = 0.0f;
    return value;
}

int test_rand_int(int lo, int hi)
{
    if (hi <= lo)
        return lo;
    const uint64_t span = static_cast<uint64_t>(hi - lo) + 1u;
    return lo + static_cast<int>(test_rand() % span);
}

ActivationBuffer test_random_buffer(size_t rows, uint32_t cols, float lo, float hi)
{
    ActivationBuffer buf(rows, cols, DType::Float32);
    for (size_t r = 0; r < rows; ++r)
    {
        float* row_ptr = buf.row(r);
        for (uint32_t c = 0; c < cols; ++c)
            row_ptr[c] = test_rand_float(lo, hi);
    }
    return buf;
}

int test_compare_floats(const float* actual, const float* expected, size_t count, float tol, const char* tag)
{
    for (size_t i = 0; i < count; ++i)
    {
        const float a = actual[i];
        const float e = expected[i];
        if (!isfinite(a) || !isfinite(e) || fabsf(a - e) > tol)
        {
            fprintf(stderr, "%s mismatch at idx=%zu actual=%.6g expected=%.6g tol=%.6g\n",
                    tag ? tag : "compare", i, static_cast<double>(a),
                    static_cast<double>(e), static_cast<double>(tol));
            return -1;
        }
    }
    return 0;
}

int test_compare_buffer(const ActivationBuffer& actual, const ActivationBuffer& expected, float tol, const char* tag)
{
    if (actual.rows() != expected.rows() || actual.columns() != expected.columns())
    {
        fprintf(stderr, "%s shape mismatch actual=(%zu,%u) expected=(%zu,%u)\n",
                tag ? tag : "compare", actual.rows(), actual.columns(),
                expected.rows(), expected.columns());
        return -1;
    }
    for (size_t r = 0; r < actual.rows(); ++r)
    {
        const float* ar = actual.row(r);
        const float* er = expected.row(r);
        for (uint32_t c = 0; c < actual.columns(); ++c)
        {
            const float a = ar[c];
            const float e = er[c];
            if (!isfinite(a) || !isfinite(e) || fabsf(a - e) > tol)
            {
                fprintf(stderr, "%s mismatch at (%zu,%u) actual=%.6g expected=%.6g tol=%.6g\n",
                        tag ? tag : "compare", r, c, static_cast<double>(a),
                        static_cast<double>(e), static_cast<double>(tol));
                return -1;
            }
        }
    }
    return 0;
}

TensorData test_make_f32_tensor(uint32_t rows, uint32_t cols, float lo, float hi)
{
    TensorData t;
    t.dtype = DType::Float32;
    t.shape.push_back(rows);
    t.shape.push_back(cols);
    t.float32_data.resize(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < t.float32_data.size(); ++i)
        t.float32_data[i] = test_rand_float(lo, hi);
    return t;
}

TensorData test_make_f32_vector(uint32_t cols, float lo, float hi)
{
    TensorData t;
    t.dtype = DType::Float32;
    t.shape.push_back(cols);
    t.float32_data.resize(cols);
    for (uint32_t i = 0; i < cols; ++i)
        t.float32_data[i] = test_rand_float(lo, hi);
    return t;
}

TensorData test_make_bf16_tensor(uint32_t rows, uint32_t cols, float lo, float hi)
{
    TensorData t;
    t.dtype = DType::BFloat16;
    t.shape.push_back(rows);
    t.shape.push_back(cols);
    t.bfloat16_data.resize(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < t.bfloat16_data.size(); ++i)
        t.bfloat16_data[i] = float_to_bfloat16(test_rand_float(lo, hi));
    return t;
}

TensorData test_make_bf16_vector(uint32_t cols, float lo, float hi)
{
    TensorData t;
    t.dtype = DType::BFloat16;
    t.shape.push_back(cols);
    t.bfloat16_data.resize(cols);
    for (uint32_t i = 0; i < cols; ++i)
        t.bfloat16_data[i] = float_to_bfloat16(test_rand_float(lo, hi));
    return t;
}

TensorData test_make_int8_tensor(uint32_t rows, uint32_t cols, float scale)
{
    TensorData t;
    t.dtype = DType::Int8;
    t.shape.push_back(rows);
    t.shape.push_back(cols);
    t.int8_data.resize(static_cast<size_t>(rows) * cols);
    t.quantization_scales.resize(rows);
    for (uint32_t r = 0; r < rows; ++r)
    {
        t.quantization_scales[r] = scale * (0.75f + 0.125f * static_cast<float>(r % 5));
        for (uint32_t c = 0; c < cols; ++c)
            t.int8_data[static_cast<size_t>(r) * cols + c] = static_cast<int8_t>(test_rand_int(-120, 120));
    }
    return t;
}

TensorData test_make_int4_tensor(uint32_t rows, uint32_t cols, uint32_t group_size)
{
    TensorData t;
    t.dtype = DType::Int4;
    t.shape.push_back(rows);
    t.shape.push_back(cols);
    const uint32_t eff_group = group_size == 0 || group_size > cols ? cols : group_size;
    t.quantization_group_size = eff_group;
    const uint32_t groups = (cols + eff_group - 1) / eff_group;
    const uint32_t packed_cols = (cols + 1) / 2;
    t.quantized_data.resize(static_cast<size_t>(rows) * packed_cols);
    t.quantization_scales.resize(static_cast<size_t>(rows) * groups);
    t.quantization_zero_points.resize(static_cast<size_t>(rows) * groups);
    for (uint32_t r = 0; r < rows; ++r)
    {
        for (uint32_t g = 0; g < groups; ++g)
        {
            const size_t idx = static_cast<size_t>(r) * groups + g;
            t.quantization_scales[idx] = 0.03125f * static_cast<float>((r + g) % 4 + 1);
            t.quantization_zero_points[idx] = static_cast<uint8_t>((r * 3 + g * 5 + 4) % 16);
        }
        for (uint32_t b = 0; b < packed_cols; ++b)
        {
            const uint8_t lo = static_cast<uint8_t>(test_rand_int(0, 15));
            const uint8_t hi = static_cast<uint8_t>(test_rand_int(0, 15));
            t.quantized_data[static_cast<size_t>(r) * packed_cols + b] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    return t;
}

TensorData test_make_float8_tensor(uint32_t rows, uint32_t cols, uint32_t block_size)
{
    TensorData t;
    t.dtype = DType::Float8E4M3;
    t.shape.push_back(rows);
    t.shape.push_back(cols);
    const uint32_t eff_block = block_size == 0 ? 128 : block_size;
    t.quantization_group_size = eff_block;
    const uint32_t scale_rows = (rows + eff_block - 1) / eff_block;
    const uint32_t scale_cols = (cols + eff_block - 1) / eff_block;
    t.quantized_data.resize(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < t.quantized_data.size(); ++i)
        t.quantized_data[i] = float_to_float8_e4m3(test_rand_float(-0.5f, 0.5f));
    t.quantization_scales.resize(static_cast<size_t>(scale_rows) * scale_cols);
    for (size_t i = 0; i < t.quantization_scales.size(); ++i)
        t.quantization_scales[i] = 0.25f * static_cast<float>(i % 4 + 1);
    return t;
}

TensorData test_make_mxfp4_tensor(uint32_t rows, uint32_t cols)
{
    TensorData t;
    t.dtype = DType::MxFp4;
    t.shape.push_back(rows);
    t.shape.push_back(cols);
    const uint32_t blocks_per_row = cols / 32;
    t.mxfp4_blocks.resize(static_cast<size_t>(rows) * blocks_per_row * 16);
    t.mxfp4_scales.resize(static_cast<size_t>(rows) * blocks_per_row);
    for (size_t i = 0; i < t.mxfp4_blocks.size(); ++i)
        t.mxfp4_blocks[i] = static_cast<uint8_t>(test_rand() & 0xffu);
    for (size_t i = 0; i < t.mxfp4_scales.size(); ++i)
        t.mxfp4_scales[i] = static_cast<uint8_t>(124u + (i % 5u));
    return t;
}

TensorData test_make_qnk_tensor(DType dtype, uint32_t rows, uint32_t cols)
{
    TensorData t;
    t.dtype = dtype;
    t.shape.push_back(rows);
    t.shape.push_back(cols);
    const uint64_t total_bytes = qnk_storage_bytes(dtype, rows, cols);
    if (total_bytes == 0)
        return t;
    t.quantized_data.assign(static_cast<size_t>(total_bytes), 0);
    const size_t block_bytes = qnk_block_bytes(dtype);
    const size_t block_count = t.quantized_data.size() / block_bytes;
    for (size_t block = 0; block < block_count; ++block)
    {
        uint8_t* encoded = t.quantized_data.data() + block * block_bytes;
        if (dtype == DType::Q8K)
        {
            const float scale = 0.0078125f * static_cast<float>(block % 4 + 1);
            memcpy(encoded, &scale, sizeof(scale));
            int8_t* codes = reinterpret_cast<int8_t*>(encoded + 4);
            for (uint32_t idx = 0; idx < qnk_block_elements; ++idx)
                codes[idx] = static_cast<int8_t>(test_rand_int(-120, 120));
            for (uint32_t g = 0; g < qnk_block_elements / 16; ++g)
            {
                int sum = 0;
                for (uint32_t l = 0; l < 16; ++l)
                    sum += codes[g * 16 + l];
                const int16_t bsum = static_cast<int16_t>(sum);
                memcpy(encoded + 260 + g * sizeof(bsum), &bsum, sizeof(bsum));
            }
            continue;
        }
        for (size_t i = 0; i < block_bytes; ++i)
            encoded[i] = static_cast<uint8_t>(test_rand() & 0xffu);
        if (dtype == DType::IQ1M)
        {
            static const uint8_t iq1m_scales[8] = {0xbc, 0x0a, 0xef, 0x0d, 0x23, 0x41, 0x56, 0x24};
            memcpy(encoded + 48, iq1m_scales, sizeof(iq1m_scales));
            continue;
        }
        if (dtype == DType::NvFp4)
        {
            static const uint8_t nvfp4_scales[4] = {0x28, 0x30, 0x34, 0x38};
            memcpy(encoded, nvfp4_scales, sizeof(nvfp4_scales));
            continue;
        }
        const uint16_t scale = 0x3000;   // fp16 0.125
        const uint16_t minimum = 0x2c00; // fp16 0.0625
        size_t scale_offset = 0;
        if (dtype == DType::Q2K)
            scale_offset = 80;
        else if (dtype == DType::Q3K)
            scale_offset = 108;
        else if (dtype == DType::Q6K)
            scale_offset = 208;
        else if (dtype == DType::TQ1_0)
            scale_offset = 52;
        else if (dtype == DType::TQ2_0)
            scale_offset = 64;
        memcpy(encoded + scale_offset, &scale, sizeof(scale));
        if (dtype == DType::Q2K)
            memcpy(encoded + 82, &minimum, sizeof(minimum));
        else if (dtype == DType::Q4K || dtype == DType::Q5K || dtype == DType::Q4_1 || dtype == DType::Q5_1)
            memcpy(encoded + 2, &minimum, sizeof(minimum));
    }
    return t;
}

std::string test_make_temp_dir(const char* prefix)
{
    static uint32_t sequence = 0;
    const FilePath base = fs_temp_directory();
    const auto now = std::chrono::steady_clock::now();
    const uint64_t stamp = static_cast<uint64_t>(now.time_since_epoch().count());
    const std::string name = std::string(prefix ? prefix : "ncnn_moe_test_")
                             + std::to_string(stamp) + "_" + std::to_string(sequence++);
    const FilePath dir = (base.empty() ? FilePath(".") : base) / name;
    if (!fs_create_directories(dir))
        return std::string();
    return dir.string();
}

void test_remove_temp_dir(const std::string& path)
{
    if (path.empty())
        return;
    fs_remove_all(FilePath(path));
}

} // namespace moe
} // namespace ncnn
