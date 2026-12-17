#include "testutil.h"

#include "backends/vulkan/linear/qnk_layout.h"
#include "kernels/int4.h"
#include "kernels/vector.h"
#include "ncnn/moe/platform.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ncnn {
namespace moe {

// Compile the scalar shader functions as C++ so these checks need no Vulkan device.
typedef uint32_t uint;
using std::exp;

static uint floatBitsToUint(float value)
{
    return bit_cast_f32_to_u32(value);
}

#include "kernels/vulkan/f32_to_f16.glsl"
#include "kernels/vulkan/qsa_softmax.glsl"

static int test_half_rounding()
{
    // Every finite half and the midpoint to its successor, including exponent carries.
    for (uint bits = 0; bits < 0x7c00u; ++bits)
    {
        const float value = f16_to_f32(static_cast<uint16_t>(bits));
        TEST_CHECK(f32_to_f16_rne(value) == bits);
        TEST_CHECK(f32_to_f16_rne(-value) == (bits | 0x8000u));
        if (bits == 0x7bffu)
            break;
        const float next = f16_to_f32(static_cast<uint16_t>(bits + 1));
        const float midpoint = (value + next) * 0.5f;
        TEST_CHECK(f32_to_f16_rne(midpoint) == float_to_f16(midpoint));
        TEST_CHECK(f32_to_f16_rne(-midpoint) == float_to_f16(-midpoint));
        TEST_CHECK(f32_to_f16_rne(std::nextafter(midpoint, value)) == bits);
        TEST_CHECK(f32_to_f16_rne(std::nextafter(midpoint, next)) == bits + 1);
    }
    TEST_CHECK(f32_to_f16_rne(1.999755859375f) == 0x4000u);
    TEST_CHECK(f32_to_f16_rne(-7.999f) == 0xc800u);
    TEST_CHECK(f32_to_f16_rne(65520.0f) == 0x7c00u);
    TEST_CHECK((f32_to_f16_rne(std::numeric_limits<float>::quiet_NaN()) & 0x7fffu) == 0x7e00u);
    return 0;
}

static int test_decode_layout()
{
    const DType packed[] = {DType::Q4_0, DType::Q5_0, DType::IQ4NL};
    for (DType dtype : packed)
    {
        const TensorData raw = test_make_qnk_tensor(dtype, 2, 256);
        TensorData storage;
        TEST_CHECK(qnk_unpack_q8(raw, storage));
        TEST_CHECK(storage.dtype == DType::Q8_0);
        TEST_CHECK(qnk_decode_type(storage) == 9);
        TEST_CHECK(qnk_decode_type(raw) == 0);
        const size_t blocks = raw.quantized_data.size() / qnk_block_bytes(raw.dtype);
        TEST_CHECK(blocks == 16 && storage.quantized_data.size() == blocks * qnk_block_bytes(storage.dtype));
        for (size_t block = 0; block < blocks; ++block)
        {
            float expected[32];
            float actual[32];
            qnk_dequantize_block(raw.dtype, raw.quantized_data.data() + block * qnk_block_bytes(raw.dtype), expected);
            qnk_dequantize_block(storage.dtype, storage.quantized_data.data() + block * qnk_block_bytes(storage.dtype), actual);
            TEST_CHECK(test_compare_floats(actual, expected, 32, 0.0f, "expanded Q8_0") == 0);
        }
    }

    TensorData weight = test_make_qnk_tensor(DType::Q4K, 1, 256);
    std::vector<uint32_t>& map = weight.input_column_indices;
    for (uint32_t i = 0; i < 256; ++i)
        map.push_back((i + 8) % 256);
    TEST_CHECK(check_input_columns(weight) && qnk_decode_type(weight) == 2);
    TEST_CHECK(qnk_decode_type(test_make_qnk_tensor(DType::Q5K, 1, 256)) == 3);
    TEST_CHECK(qnk_decode_type(test_make_qnk_tensor(DType::Q6K, 1, 256)) == 4);
    std::swap(map[1], map[2]);
    TEST_CHECK(check_input_columns(weight) && qnk_decode_type(weight) == 0);
    std::copy_n(map.begin() + 8, 8, map.begin());
    TEST_CHECK(!check_input_columns(weight));
    map.pop_back();
    TEST_CHECK(!check_input_columns(weight));
    return 0;
}

static int test_online_softmax()
{
    // The same row split across tiles must agree with a single double-precision softmax.
    const float scores[] = {60.0f, 70.0f, 68.0f, 69.0f, 71.0f, 62.0f, QSA_MASKED};
    const float values[] = {9.0f, 1.0f, -3.0f, 4.0f, -2.0f, 7.0f, 100.0f};
    const size_t count = sizeof(scores) / sizeof(scores[0]);
    double sum = 0.0;
    double weighted = 0.0;
    for (size_t i = 0; i < count - 1; ++i)
    {
        const double weight = std::exp(static_cast<double>(scores[i]) - 71.0);
        sum += weight;
        weighted += weight * values[i];
    }
    TEST_CHECK(qsa_softmax_weight(QSA_MASKED, QSA_MASKED) == 0.0f);
    const float offsets[] = {0.0f, -1024.0f, 1024.0f};
    for (float offset : offsets)
    {
        for (size_t tile = 1; tile <= count; ++tile)
        {
            float maximum = QSA_MASKED;
            float denominator = 0.0f;
            float numerator = 0.0f;
            for (size_t start = 0; start < count; start += tile)
            {
                const size_t end = std::min(start + tile, count);
                const float old_max = maximum;
                for (size_t i = start; i < end; ++i)
                    maximum = std::max(maximum, scores[i] + offset);
                const float rescale = qsa_softmax_weight(old_max, maximum);
                denominator *= rescale;
                numerator *= rescale;
                for (size_t i = start; i < end; ++i)
                {
                    const float probability = qsa_softmax_weight(scores[i] + offset, maximum);
                    denominator += probability;
                    numerator += probability * values[i];
                }
            }
            TEST_CHECK_NEAR(denominator, sum, 1e-6f);
            TEST_CHECK_NEAR(numerator / denominator, weighted / sum, 1e-6f);
        }
    }
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    ncnn::moe::test_srand(7767517);
    return ncnn::moe::test_half_rounding()
           || ncnn::moe::test_decode_layout()
           || ncnn::moe::test_online_softmax();
}
