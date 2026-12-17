#ifndef NCNN_MOE_TESTUTIL_H
#define NCNN_MOE_TESTUTIL_H

#include "kernels/activationbuffer.h"
#include "ncnn/moe/types.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string>
#include <vector>

#define TEST_CHECK(condition)                                                               \
    do                                                                                      \
    {                                                                                       \
        if (!(condition))                                                                   \
        {                                                                                   \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #condition); \
            return -1;                                                                      \
        }                                                                                   \
    } while (0)

#define TEST_CHECK_NEAR(actual, expected, tol)                                            \
    do                                                                                    \
    {                                                                                     \
        float _test_actual = (actual);                                                    \
        float _test_expected = (expected);                                                \
        float _test_tol = (tol);                                                          \
        if (!isfinite(_test_actual) || !isfinite(_test_expected)                          \
            || fabsf(_test_actual - _test_expected) > _test_tol)                          \
        {                                                                                 \
            fprintf(stderr, "NEAR failed at %s:%d: actual=%.6g expected=%.6g tol=%.6g\n", \
                    __FILE__, __LINE__, (double)_test_actual, (double)_test_expected,     \
                    (double)_test_tol);                                                   \
            return -1;                                                                    \
        }                                                                                 \
    } while (0)

namespace ncnn {
namespace moe {

void test_srand(uint64_t seed);
uint64_t test_rand();
float test_rand_float(float lo = -1.2f, float hi = 1.2f);
int test_rand_int(int lo, int hi);

ActivationBuffer test_random_buffer(size_t rows, uint32_t cols, float lo = -1.0f, float hi = 1.0f);
int test_compare_floats(const float* actual, const float* expected, size_t count, float tol, const char* tag);
int test_compare_buffer(const ActivationBuffer& actual, const ActivationBuffer& expected, float tol, const char* tag);

TensorData test_make_f32_tensor(uint32_t rows, uint32_t cols, float lo = -0.5f, float hi = 0.5f);
TensorData test_make_f32_vector(uint32_t cols, float lo = -0.5f, float hi = 0.5f);
TensorData test_make_bf16_tensor(uint32_t rows, uint32_t cols, float lo = -0.5f, float hi = 0.5f);
TensorData test_make_bf16_vector(uint32_t cols, float lo = -0.5f, float hi = 0.5f);
TensorData test_make_int8_tensor(uint32_t rows, uint32_t cols, float scale = 0.02f);
TensorData test_make_int4_tensor(uint32_t rows, uint32_t cols, uint32_t group_size = 32);
TensorData test_make_float8_tensor(uint32_t rows, uint32_t cols, uint32_t block_size = 128);
TensorData test_make_mxfp4_tensor(uint32_t rows, uint32_t cols);
TensorData test_make_qnk_tensor(DType dtype, uint32_t rows, uint32_t cols);

std::string test_make_temp_dir(const char* prefix);
void test_remove_temp_dir(const std::string& path);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_TESTUTIL_H
