#include "graph/compiledoperator.h"
#include "kernels/mxfp4.h"
#include "kernels/ops.h"
#include "kernels/iq_quants.h"
#include "kernels/qnk.h"
#include "ncnn/moe/option.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ncnn {
namespace moe {

static void block_check(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

static void block_near(float actual, double expected, double tolerance = 3e-5)
{
    block_check(std::isfinite(actual) && std::fabs(actual - expected) <= tolerance * std::max(1.0, std::fabs(expected)),
                "native GGUF block numerical mismatch");
}

static double reference_half(const uint8_t* source)
{
    const uint16_t bits = static_cast<uint16_t>(source[0] | (static_cast<uint16_t>(source[1]) << 8));
    const unsigned exponent = (bits >> 10) & 31u;
    const unsigned mantissa = bits & 1023u;
    const double magnitude = exponent == 0 ? std::ldexp(static_cast<double>(mantissa), -24)
                                           : std::ldexp(static_cast<double>(1024 + mantissa), static_cast<int>(exponent) - 25);
    return (bits & 0x8000u) ? -magnitude : magnitude;
}

static double reference_ue4m3(uint8_t value)
{
    if (value == 0 || value == 0x7fu)
        return 0.0;
    const int exponent = (value >> 3) & 15;
    const int mantissa = value & 7;
    const double raw = exponent == 0
                           ? std::ldexp(static_cast<double>(mantissa), -9)
                           : std::ldexp(1.0 + static_cast<double>(mantissa) / 8.0, exponent - 7);
    return raw * 0.5;
}

static float reference_nvfp4_value(const uint8_t* source, uint32_t lane)
{
    static constexpr std::array<double, 16> values = {
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
        -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0};
    const uint32_t subblock = lane / 16;
    const uint32_t within = lane % 16;
    const uint8_t packed = source[4 + subblock * 8 + within % 8];
    const uint32_t code = (packed >> (within < 8 ? 0 : 4)) & 15u;
    return static_cast<float>(values[code] * reference_ue4m3(source[subblock]));
}

static float reference_mxfp4_gguf_value(uint8_t scale, uint8_t code)
{
    static constexpr std::array<double, 16> values = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
    return static_cast<float>(std::ldexp(1.0, static_cast<int>(scale) - 127) * values[code]);
}

static void write_half(uint8_t* output, uint16_t bits)
{
    output[0] = static_cast<uint8_t>(bits);
    output[1] = static_cast<uint8_t>(bits >> 8);
}

static uint32_t reference_block_size(DType dtype)
{
    return dtype == DType::IQ4XS ? 256 : dtype == DType::NvFp4 ? 64
                                                               : 32;
}

static size_t reference_block_bytes(DType dtype)
{
    switch (dtype)
    {
    case DType::Q4_0: return 18;
    case DType::Q4_1: return 20;
    case DType::Q5_0: return 22;
    case DType::IQ4NL: return 18;
    case DType::Q5_1: return 24;
    case DType::IQ4XS: return 136;
    case DType::NvFp4: return 36;
    default: return 0;
    }
}

static float reference_value(DType dtype, const uint8_t* source, uint32_t lane)
{
    // The oracle uses the published GGML byte layout, independent of runtime
    // half conversion, block widths, unpack functions and packed sidecars.
    static constexpr std::array<int, 16> nonlinear = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    if (dtype == DType::NvFp4)
        return reference_nvfp4_value(source, lane);
    const double scale = reference_half(source);
    if (dtype == DType::Q4_0 || dtype == DType::Q4_1)
    {
        const bool affine = dtype == DType::Q4_1;
        const uint8_t* codes = source + (affine ? 4 : 2);
        const unsigned nibble = (codes[lane % 16] >> (4 * (lane / 16))) & 15u;
        const int value = static_cast<int>(nibble) - (affine ? 0 : 8);
        return static_cast<float>(scale * value + (affine ? reference_half(source + 2) : 0.0));
    }
    if (dtype == DType::Q5_0)
    {
        const uint32_t high_bits = static_cast<uint32_t>(source[2])
                                   | (static_cast<uint32_t>(source[3]) << 8)
                                   | (static_cast<uint32_t>(source[4]) << 16)
                                   | (static_cast<uint32_t>(source[5]) << 24);
        const unsigned nibble = (source[6 + lane % 16] >> (4 * (lane / 16))) & 15u;
        const int value = static_cast<int>(nibble | (((high_bits >> lane) & 1u) << 4)) - 16;
        return static_cast<float>(scale * value);
    }
    if (dtype == DType::IQ4XS)
    {
        const uint16_t scales_high = static_cast<uint16_t>(source[2] | (static_cast<uint16_t>(source[3]) << 8));
        const uint32_t group = lane / 32;
        const uint32_t within = lane % 32;
        const uint32_t packed_scale = ((source[4 + group / 2] >> ((group & 1u) * 4)) & 15u)
                                      | (((scales_high >> (group * 2)) & 3u) << 4);
        const unsigned nibble = (source[8 + group * 16 + within % 16] >> (4 * (within / 16))) & 15u;
        return static_cast<float>(scale * (static_cast<int>(packed_scale) - 32) * nonlinear[nibble]);
    }
    if (dtype == DType::IQ4NL)
    {
        const unsigned nibble = (source[2 + lane % 16] >> (4 * (lane / 16))) & 15u;
        return static_cast<float>(scale * nonlinear[nibble]);
    }
    const unsigned low = (source[8 + lane % 16] >> (4 * (lane / 16))) & 15u;
    const unsigned high = ((source[4 + lane / 8] >> (lane % 8)) & 1u) * 16;
    return static_cast<float>(scale * (low + high) + reference_half(source + 2));
}

static TensorData make_blocks(DType dtype, uint32_t rows, uint32_t columns, uint32_t seed)
{
    TensorData tensor;
    tensor.dtype = dtype;
    tensor.shape = {rows, columns};
    const uint32_t block_size = reference_block_size(dtype);
    const size_t block_bytes = reference_block_bytes(dtype);
    tensor.quantized_data.resize(static_cast<size_t>(rows) * (columns / block_size) * block_bytes);
    static constexpr std::array<uint16_t, 8> scales = {0x2400, 0xa800, 0x1800, 0x9400, 0x0001, 0x8001, 0, 0x8000};
    static constexpr std::array<uint16_t, 5> minima = {0x3000, 0xb000, 0, 0x0001, 0x8001};
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t block = 0; block < columns / block_size; ++block)
        {
            uint8_t* encoded = tensor.quantized_data.data() + (static_cast<size_t>(row) * (columns / block_size) + block) * block_bytes;
            if (dtype == DType::NvFp4)
            {
                static constexpr std::array<uint8_t, 12> nvfp4_scales = {
                    0x00, 0x01, 0x07, 0x08, 0x38, 0x3f,
                    0x40, 0x7e, 0x7f, 0x80, 0xff, 0x21};
                for (uint32_t subblock = 0; subblock < 4; ++subblock)
                    encoded[subblock] = nvfp4_scales[(row * 3 + block * 5 + subblock + seed) % nvfp4_scales.size()];
                for (uint32_t byte = 0; byte < 32; ++byte)
                    encoded[4 + byte] = static_cast<uint8_t>((byte % 8) | (((byte % 8 + row + block + seed) & 15u) << 4));
                continue;
            }
            write_half(encoded, scales[(row + block + seed) % scales.size()]);
            const size_t code_offset = dtype == DType::IQ4NL   ? 2
                                       : dtype == DType::Q4_0  ? 2
                                       : dtype == DType::Q4_1  ? 4
                                       : dtype == DType::Q5_0  ? 6
                                       : dtype == DType::IQ4XS ? 8
                                                               : 8;
            if (dtype == DType::Q4_1)
                write_half(encoded + 2, minima[(row * 3 + block + seed) % minima.size()]);
            if (dtype == DType::Q5_0)
                for (uint32_t byte = 0; byte < 4; ++byte)
                    encoded[2 + byte] = static_cast<uint8_t>(row * 97 + block * 43 + seed * 19 + byte * 53);
            if (dtype == DType::IQ4XS)
            {
                encoded[2] = static_cast<uint8_t>(row * 13 + block * 17 + seed * 19);
                encoded[3] = static_cast<uint8_t>(row * 37 + block * 29 + seed * 31);
                for (uint32_t byte = 0; byte < 4; ++byte)
                    encoded[4 + byte] = static_cast<uint8_t>(row * 71 + block * 29 + seed * 13 + byte * 17);
            }
            if (dtype == DType::Q5_1)
            {
                write_half(encoded + 2, minima[(row * 3 + block + seed) % minima.size()]);
                for (uint32_t byte = 0; byte < 4; ++byte)
                    encoded[4 + byte] = static_cast<uint8_t>(row * 97 + block * 43 + seed * 19 + byte * 53);
            }
            for (uint32_t byte = 0; byte < block_bytes - code_offset; ++byte)
                encoded[code_offset + byte] = static_cast<uint8_t>(row * 71 + block * 29 + seed * 13 + byte * 17);
        }
    return tensor;
}

static void test_nvfp4_block_codec()
{
    static constexpr std::array<uint8_t, 32> golden_codes = {
        0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7,
        0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7,
        0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7,
        0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7};
    std::array<uint8_t, 36> block{};
    std::copy(golden_codes.begin(), golden_codes.end(), block.begin() + 4);

    std::array<float, 65> decoded;
    std::array<float, 64> input;
    for (uint32_t lane = 0; lane < input.size(); ++lane)
        input[lane] = static_cast<float>(static_cast<int>((lane * 7) % 19) - 9) * 0.125f;

    for (uint16_t encoded_scale = 0; encoded_scale < 256; ++encoded_scale)
    {
        const uint8_t scale = static_cast<uint8_t>(encoded_scale);
        block.fill(0);
        for (uint32_t subblock = 0; subblock < 4; ++subblock)
            block[subblock] = scale;
        std::copy(golden_codes.begin(), golden_codes.end(), block.begin() + 4);
        decoded.fill(98765.0f);
        qnk_dequantize_block(DType::NvFp4, block.data(), decoded.data());
        block_check(decoded[64] == 98765.0f, "NVFP4 decoder wrote beyond its 64-value block");
        double expected_dot = 0.0;
        for (uint32_t lane = 0; lane < 64; ++lane)
        {
            const float expected = reference_nvfp4_value(block.data(), lane);
            block_near(decoded[lane], expected, 1e-6);
            expected_dot += static_cast<double>(expected) * input[lane];
        }
        if (scale != 0x00 && scale != 0x7f && scale != 0x80)
            block_check(std::signbit(decoded[8]), "NVFP4 negative zero sign bit was lost");
        block_near(qnk_dot_block(DType::NvFp4, block.data(), input.data()), expected_dot, 5e-5);
    }

    static constexpr std::array<uint8_t, 4> mixed_scales = {0x01, 0x38, 0x7e, 0xff};
    for (uint32_t subblock = 0; subblock < mixed_scales.size(); ++subblock)
        block[subblock] = mixed_scales[subblock];
    qnk_dequantize_block(DType::NvFp4, block.data(), decoded.data());
    for (uint32_t lane = 0; lane < 64; ++lane)
        block_near(decoded[lane], reference_nvfp4_value(block.data(), lane), 1e-6);

    block_check(is_qnk_dtype(DType::NvFp4) && !is_qnk_dtype(DType::MxFp4), "MXFP4/NVFP4 native QnK classification changed");
    block_check(qnk_block_size(DType::NvFp4) == 64 && qnk_block_bytes(DType::NvFp4) == 36
                    && qnk_shape_supported(DType::NvFp4, 1, 64)
                    && !qnk_shape_supported(DType::NvFp4, 1, 63)
                    && qnk_storage_bytes(DType::NvFp4, 9, 128) == 9u * 2u * 36u,
                "NVFP4 native block ABI mismatch");
    block_check(qnk_block_size(DType::MxFp4) == 32 && qnk_block_bytes(DType::MxFp4) == 17
                    && !qnk_shape_supported(DType::MxFp4, 1, 32)
                    && qnk_storage_bytes(DType::MxFp4, 1, 32) == 0,
                "MXFP4 GPU metadata changed CPU QnK admission");
    std::array<float, 32> mxfp_sentinel;
    mxfp_sentinel.fill(45678.0f);
    qnk_dequantize_block(DType::MxFp4, block.data(), mxfp_sentinel.data());
    block_check(std::all_of(mxfp_sentinel.begin(), mxfp_sentinel.end(), [](float value) { return value == 45678.0f; })
                    && qnk_dot_block(DType::MxFp4, block.data(), input.data()) == 0.0f,
                "MXFP4 metadata entered the native QnK codec");
}

static void test_mxfp4_gguf_codec_and_embedding()
{
    const std::array<uint8_t, 32> canonical = {
        0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
        0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87,
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
        0x0f, 0x1e, 0x2d, 0x3c, 0x4b, 0x5a, 0x69, 0x78};
    const std::array<uint8_t, 2> scales = {0x12, 0xfe};
    std::array<uint8_t, 34> gguf{};
    block_check(pack_gguf_mxfp4(canonical, scales, gguf), "canonical MXFP4 pack failed");
    static constexpr std::array<uint8_t, 17> expected_first_block = {
        0x12, 0x00, 0xf1, 0x12, 0xe3, 0x24, 0xd5, 0x36, 0xc7,
        0x48, 0xb9, 0x5a, 0xab, 0x6c, 0x9d, 0x7e, 0x8f};
    block_check(std::equal(expected_first_block.begin(), expected_first_block.end(), gguf.begin()),
                "canonical MXFP4 pack bytes mismatch");
    std::array<uint8_t, 32> unpacked_blocks{};
    std::array<uint8_t, 2> unpacked_scales{};
    block_check(unpack_gguf_mxfp4(gguf, unpacked_blocks, unpacked_scales)
                    && unpacked_blocks == canonical && unpacked_scales == scales,
                "canonical MXFP4 pack/unpack roundtrip mismatch");

    std::array<uint8_t, 33> truncated{};
    truncated.fill(0xa5);
    block_check(!pack_gguf_mxfp4(canonical, scales, truncated)
                    && std::all_of(truncated.begin(), truncated.end(), [](uint8_t value) { return value == 0xa5; }),
                "truncated MXFP4 destination accepted or modified");
    std::array<uint8_t, 17> aliased{};
    std::array<uint8_t, 1> separate_scale = {0x7f};
    block_check(!pack_gguf_mxfp4(std::span<const uint8_t>(aliased.data(), 16), separate_scale, aliased),
                "overlapping MXFP4 pack spans accepted");

    TensorData embedding;
    embedding.dtype = DType::MxFp4;
    embedding.shape = {2, 64};
    std::array<uint8_t, 4 * 17> embedding_gguf{};
    for (uint32_t block = 0; block < 4; ++block)
    {
        embedding_gguf[block * 17] = static_cast<uint8_t>(124 + block * 2);
        for (uint32_t byte = 0; byte < 16; ++byte)
            embedding_gguf[block * 17 + 1 + byte] = static_cast<uint8_t>((byte + block) | (((15 - byte + block) & 15u) << 4));
    }
    std::array<uint8_t, 4 * 16> embedding_blocks{};
    std::array<uint8_t, 4> embedding_scales{};
    block_check(unpack_gguf_mxfp4(embedding_gguf, embedding_blocks, embedding_scales), "MXFP4 embedding fixture unpack failed");
    embedding.mxfp4_blocks.assign(embedding_blocks.data(), embedding_blocks.size());
    embedding.mxfp4_scales.assign(embedding_scales.data(), embedding_scales.size());

    std::array<float, 65> output;
    output.fill(45678.0f);
    for (uint32_t row = 0; row < 2; ++row)
    {
        forward_embedding_row(embedding, row, output.data());
        block_check(output.back() == 45678.0f, "MXFP4 embedding decoder wrote beyond one row");
        for (uint32_t column = 0; column < 64; ++column)
        {
            const uint8_t* source = embedding_gguf.data() + (row * 2 + column / 32) * 17;
            const uint8_t packed = source[1 + column % 16];
            const uint32_t code = (packed >> ((column % 32) / 16 * 4)) & 15u;
            block_near(output[column], reference_mxfp4_gguf_value(source[0], code), 1e-6);
        }
    }
    TensorData remapped = embedding;
    remapped.input_column_indices.resize(64);
    for (uint32_t column = 0; column < 64; ++column)
        remapped.input_column_indices[column] = 63 - column;
    forward_embedding_row(remapped, 1, output.data());
    for (uint32_t column = 0; column < 64; ++column)
    {
        const uint8_t* source = embedding_gguf.data() + (2 + column / 32) * 17;
        const uint8_t packed = source[1 + column % 16];
        const uint32_t code = (packed >> ((column % 32) / 16 * 4)) & 15u;
        block_near(output[63 - column], reference_mxfp4_gguf_value(source[0], code), 1e-6);
    }

    ActivationBuffer input(1, 64);
    for (uint32_t column = 0; column < input.columns(); ++column)
        input.row(0)[column] = static_cast<float>(static_cast<int>(column % 17) - 8) * 0.125f;
    ActivationBuffer projected;
    const uint64_t scalar_flags = OptimizationDefaultFlags & ~static_cast<uint64_t>(OptimizationCpuMxfp4Q8);
    forward_linear(remapped, input, projected, scalar_flags, nullptr, ExecutionBackend::Cpu);
    for (uint32_t row = 0; row < 2; ++row)
    {
        double expected = 0.0;
        for (uint32_t column = 0; column < 64; ++column)
        {
            const uint8_t* source = embedding_gguf.data() + (row * 2 + column / 32) * 17;
            const uint8_t packed = source[1 + column % 16];
            const uint32_t code = (packed >> ((column % 32) / 16 * 4)) & 15u;
            expected += reference_mxfp4_gguf_value(source[0], code) * input.row(0)[63 - column];
        }
        block_near(projected.row(0)[row], expected, 1e-5);
    }
    TensorData invalid_mapping = remapped;
    invalid_mapping.input_column_indices[0] = 64;
    bool rejected = false;
    try
    {
        ActivationBuffer invalid_output;
        forward_linear(invalid_mapping, input, invalid_output, scalar_flags, nullptr, ExecutionBackend::Cpu);
    }
    catch (const std::runtime_error&)
    {
        rejected = true;
    }
    block_check(rejected, "MXFP4 out-of-range input column map accepted");

    invalid_mapping = remapped;
    invalid_mapping.input_column_indices[0] = invalid_mapping.input_column_indices[1];
    for (bool embedding_row : {false, true})
    {
        rejected = false;
        try
        {
            if (embedding_row)
                forward_embedding_row(invalid_mapping, 0, output.data());
            else
            {
                ActivationBuffer invalid_output;
                forward_linear(invalid_mapping, input, invalid_output, scalar_flags, nullptr, ExecutionBackend::Cpu);
            }
        }
        catch (const std::runtime_error&)
        {
            rejected = true;
        }
        block_check(rejected, "MXFP4 duplicate input column map accepted");
    }

    TensorData truncated_embedding = embedding;
    truncated_embedding.mxfp4_scales.resize(embedding.mxfp4_scales.size() - 1);
    rejected = false;
    try
    {
        forward_embedding_row(truncated_embedding, 0, output.data());
    }
    catch (const std::runtime_error&)
    {
        rejected = true;
    }
    block_check(rejected, "truncated MXFP4 embedding storage accepted");

    TensorData extreme_scale_embedding;
    extreme_scale_embedding.dtype = DType::MxFp4;
    extreme_scale_embedding.shape = {1, 32};
    std::array<uint8_t, 16> extreme_codes{};
    extreme_codes[0] = 0x01;
    extreme_scale_embedding.mxfp4_blocks.assign(extreme_codes.data(), extreme_codes.size());
    extreme_scale_embedding.mxfp4_scales.resize(1);
    for (uint8_t scale : {uint8_t{0}, uint8_t{1}, uint8_t{255}})
    {
        extreme_scale_embedding.mxfp4_scales[0] = scale;
        forward_embedding_row(extreme_scale_embedding, 0, output.data());
        const int expected_exponent = scale == 0 ? -128 : scale == 1 ? -127
                                                                     : 127;
        block_check(output[0] == std::ldexp(1.0f, expected_exponent) && output[1] == 0.0f
                        && std::all_of(output.begin(), output.begin() + 32, [](float value) { return !std::isnan(value); }),
                    "MXFP4 E8M0 embedding scale edge mismatch");
    }
}

static void test_mxfp4_scale255_cpu_paths()
{
    std::array<uint8_t, 16> zero_codes{};
    std::array<uint8_t, 16> code_one{};
    code_one[0] = 0x01;
    const std::array<uint8_t, 1> scale255 = {0xff};
    std::array<float, 32> float_input;
    float_input.fill(1.0f);
    float_input[0] = 0.25f;
    const float expected_weight = std::ldexp(1.0f, 127);
    const float expected_dot = std::ldexp(1.0f, 125);
    block_check(std::isfinite(expected_weight) && std::isfinite(expected_dot), "MXFP4 scale-255 reference is not finite");

    block_check(mxfp4_dot(zero_codes.data(), scale255.data(), 1, float_input.data()) == 0.0f,
                "MXFP4 zero code with scale 255 produced a non-finite dot");
    block_check(mxfp4_dot(code_one.data(), scale255.data(), 1, float_input.data()) == expected_dot,
                "MXFP4 scale-255 dot mismatch");

    std::array<float, 64> float_tokens{};
    float_tokens[0] = 0.25f;
    float_tokens[32] = 1.0f;
    std::array<float, 4> gemm_output = {45678.0f, 45678.0f, 45678.0f, 45678.0f};
    mxfp4_gemm_row(code_one.data(), scale255.data(), 1, float_tokens.data(), 32, 2, gemm_output.data(), 2);
    block_check(gemm_output[0] == expected_dot && gemm_output[2] == expected_weight
                    && gemm_output[1] == 45678.0f && gemm_output[3] == 45678.0f,
                "MXFP4 scale-255 GEMM mismatch");
    mxfp4_gemm_row(zero_codes.data(), scale255.data(), 1, float_tokens.data(), 32, 2, gemm_output.data(), 2);
    block_check(gemm_output[0] == 0.0f && gemm_output[2] == 0.0f,
                "MXFP4 zero code with scale 255 produced a non-finite GEMM value");

    std::array<int8_t, 32> q8_input{};
    q8_input[0] = 1;
    const std::array<float, 1> q8_input_scale = {0.25f};
    block_check(mxfp4_q8_dot(zero_codes.data(), scale255.data(), 1, q8_input.data(), q8_input_scale.data()) == 0.0f,
                "MXFP4 zero code with scale 255 produced a non-finite Q8 dot");
    block_check(mxfp4_q8_dot(code_one.data(), scale255.data(), 1, q8_input.data(), q8_input_scale.data()) == expected_dot,
                "MXFP4 scale-255 Q8 dot mismatch");

    std::array<int8_t, 64> q8_tokens{};
    q8_tokens[0] = 1;
    const std::array<float, 2> q8_token_scales = {0.25f, 0.25f};
    std::array<float, 2> q8_gemm_output = {45678.0f, 45678.0f};
    mxfp4_q8_gemm_row(code_one.data(), scale255.data(), 1, q8_tokens.data(), 32,
                      q8_token_scales.data(), 1, 2, q8_gemm_output.data(), 1);
    block_check(q8_gemm_output[0] == expected_dot && q8_gemm_output[1] == 0.0f,
                "MXFP4 scale-255 Q8 GEMM mismatch");
    mxfp4_q8_gemm_row(zero_codes.data(), scale255.data(), 1, q8_tokens.data(), 32,
                      q8_token_scales.data(), 1, 2, q8_gemm_output.data(), 1);
    block_check(q8_gemm_output[0] == 0.0f && q8_gemm_output[1] == 0.0f,
                "MXFP4 zero code with scale 255 produced a non-finite Q8 GEMM value");

    std::array<uint8_t, 32> rows_packed{};
    std::copy(code_one.begin(), code_one.end(), rows_packed.begin() + 16);
    const std::array<uint8_t, 2> row_scales = {0xff, 0xff};
    Mxfp4Q8PackedMatrix packed_weights;
    block_check(mxfp4_q8_pack_weights(rows_packed.data(), row_scales.data(), 1, 2, packed_weights, 4),
                "MXFP4 scale-255 Q8 weight pack failed");
    block_check(packed_weights.storage[0] == 0xff && packed_weights.storage[1] == 0xff,
                "MXFP4 Q8 weight pack changed the scale-255 bytes");
    std::array<float, 4> packed_gemv_output = {45678.0f, 45678.0f, 45678.0f, 45678.0f};
    mxfp4_q8_packed_gemv(packed_weights, q8_input.data(), q8_input_scale.data(), packed_gemv_output.data());
    block_check(packed_gemv_output[0] == 0.0f && packed_gemv_output[1] == expected_dot
                    && packed_gemv_output[2] == 45678.0f && packed_gemv_output[3] == 45678.0f,
                "MXFP4 scale-255 packed Q8 GEMV mismatch");
    std::array<float, 2> packed_token_scales = {0.25f, 0.25f};
    std::array<int8_t, 64> packed_tokens{};
    packed_tokens[0] = 1;
    std::array<float, 8> packed_gemm_output;
    packed_gemm_output.fill(45678.0f);
    mxfp4_q8_packed_gemm(packed_weights, packed_tokens.data(), 64, packed_token_scales.data(), 1,
                         2, packed_gemm_output.data(), 4);
    block_check(packed_gemm_output[0] == 0.0f && packed_gemm_output[1] == expected_dot
                    && packed_gemm_output[2] == 45678.0f && packed_gemm_output[3] == 45678.0f
                    && packed_gemm_output[4] == 0.0f && packed_gemm_output[5] == 0.0f
                    && packed_gemm_output[6] == 45678.0f && packed_gemm_output[7] == 45678.0f,
                "MXFP4 scale-255 packed Q8 GEMM mismatch");

    std::array<uint8_t, 16> canonical{};
    canonical[0] = 0x01;
    const std::array<uint8_t, 1> canonical_scale = {0xff};
    std::array<uint8_t, 17> gguf{};
    block_check(pack_gguf_mxfp4(canonical, canonical_scale, gguf)
                    && gguf[0] == 0xff && gguf[1] == 0x01 && gguf[2] == 0,
                "MXFP4 scale-255 canonical pack bytes mismatch");
    block_check(std::isfinite(reference_mxfp4_gguf_value(gguf[0], 1))
                    && reference_mxfp4_gguf_value(gguf[0], 1) == expected_weight
                    && reference_mxfp4_gguf_value(gguf[0], 0) == 0.0f,
                "MXFP4 scale-255 packed zero/code-one references mismatch");
    std::array<float, 32> decoded{};
    mxfp4_dequantize_block(canonical.data(), 0xff, decoded.data());
    block_check(decoded[0] == expected_weight && decoded[1] == 0.0f
                    && std::all_of(decoded.begin(), decoded.end(), [](float value) { return std::isfinite(value); }),
                "MXFP4 scale-255 canonical decoder mismatch");
}

static double reference_dot(const TensorData& matrix, uint32_t row, const float* input)
{
    const uint32_t columns = matrix.shape[1];
    const uint32_t block_size = reference_block_size(matrix.dtype);
    const size_t bytes = reference_block_bytes(matrix.dtype);
    const uint8_t* source = matrix.qnk_values().data() + static_cast<size_t>(row) * (columns / block_size) * bytes;
    double sum = 0.0;
    for (uint32_t column = 0; column < columns; ++column)
        sum += static_cast<double>(reference_value(matrix.dtype, source + (column / block_size) * bytes, column % block_size)) * input[column];
    return sum;
}

static void test_native_block_decoders()
{
    std::array<uint8_t, 137> storage{};
    uint8_t* source = storage.data() + 1;
    std::array<float, 257> output;
    std::array<float, 256> input;
    static constexpr std::array<uint16_t, 8> scales = {0x3c00, 0xbc00, 0x0001, 0x8001, 0x03ff, 0x83ff, 0, 0x8000};
    static constexpr std::array<uint16_t, 5> minima = {0, 0x3c00, 0xbc00, 0x0001, 0x8001};
    for (uint32_t lane = 0; lane < input.size(); ++lane)
        input[lane] = static_cast<float>(static_cast<int>((lane * 7) % 19) - 9) * 0.125f;
    for (DType dtype : {DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::IQ4NL, DType::Q5_1, DType::IQ4XS})
        for (uint16_t scale : scales)
            for (size_t minimum_index = 0; minimum_index < (dtype == DType::Q4_1 || dtype == DType::Q5_1 ? minima.size() : 1); ++minimum_index)
                for (uint32_t pattern = 0; pattern < 256; ++pattern)
                {
                    write_half(source, scale);
                    const uint32_t block_size = reference_block_size(dtype);
                    const size_t block_bytes = reference_block_bytes(dtype);
                    const size_t offset = dtype == DType::IQ4NL || dtype == DType::Q4_0 ? 2
                                          : dtype == DType::Q4_1                        ? 4
                                          : dtype == DType::Q5_0                        ? 6
                                          : dtype == DType::IQ4XS                       ? 8
                                                                                        : 8;
                    if (dtype == DType::Q4_1 || dtype == DType::Q5_1)
                    {
                        write_half(source + 2, minima[minimum_index]);
                    }
                    if (dtype == DType::Q5_0 || dtype == DType::Q5_1)
                    {
                        // Exercise every high-bit position, plus all-clear,
                        // all-set and alternating 32-bit patterns.
                        const uint32_t choice = pattern % 36;
                        const uint32_t high = choice < 32    ? (UINT32_C(1) << choice)
                                              : choice == 32 ? 0u
                                              : choice == 33 ? UINT32_MAX
                                              : choice == 34 ? 0x55555555u
                                                             : 0xaaaaaaaau;
                        const uint32_t high_offset = dtype == DType::Q5_0 ? 2 : 4;
                        for (uint32_t byte = 0; byte < 4; ++byte)
                            source[high_offset + byte] = static_cast<uint8_t>(high >> (byte * 8));
                    }
                    if (dtype == DType::IQ4XS)
                    {
                        source[2] = static_cast<uint8_t>(pattern * 13u);
                        source[3] = static_cast<uint8_t>(pattern * 71u);
                        for (uint32_t byte = 0; byte < 4; ++byte)
                            source[4 + byte] = static_cast<uint8_t>(pattern + byte * 53u);
                    }
                    for (uint32_t byte = 0; byte < block_bytes - offset; ++byte)
                        source[offset + byte] = static_cast<uint8_t>(pattern + byte * 13);
                    output.fill(98765.0f);
                    qnk_dequantize_block(dtype, source, output.data());
                    block_check(output[block_size] == 98765.0f, "native decoder wrote beyond its GGUF block");
                    double expected_dot = 0.0;
                    double absolute_products = 0.0;
                    for (uint32_t lane = 0; lane < block_size; ++lane)
                    {
                        const float expected = reference_value(dtype, source, lane);
                        block_check(output[lane] == expected, "native GGUF scale/minimum/code layout mismatch");
                        expected_dot += static_cast<double>(expected) * input[lane];
                        absolute_products += std::fabs(static_cast<double>(expected) * input[lane]);
                    }
                    const float actual = qnk_dot_block(dtype, source, input.data());
                    // A small residual can follow nearly complete cancellation.
                    // Bound the FP32 products and additions by gamma(2n)
                    // times their absolute sum, rather than the residual alone.
                    // Exact per-lane decoding is checked independently above.
                    constexpr double rounding_unit = std::numeric_limits<float>::epsilon() / 2.0;
                    const double rounded_operations = 2.0 * block_size;
                    const double gamma = rounded_operations * rounding_unit / (1.0 - rounded_operations * rounding_unit);
                    const double tolerance = gamma * absolute_products
                                             + rounded_operations * std::numeric_limits<float>::denorm_min();
                    if (!std::isfinite(actual) || std::fabs(actual - expected_dot) > tolerance)
                    {
                        std::ostringstream diagnostic;
                        diagnostic << std::setprecision(17) << "native dot mismatch: dtype=" << static_cast<int>(dtype)
                                   << " scale_bits=" << scale << " minimum_bits=" << minima[minimum_index]
                                   << " pattern=" << pattern << " actual=" << actual << " expected=" << expected_dot
                                   << " absolute_error=" << std::fabs(actual - expected_dot) << " tolerance=" << tolerance
                                   << " absolute_products=" << absolute_products;
                        throw std::runtime_error(diagnostic.str());
                    }
                }
}

static void test_native_linear_and_embedding()
{
    for (DType dtype : {DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::IQ4NL, DType::Q5_1, DType::IQ4XS, DType::NvFp4})
    {
        const uint32_t block_size = reference_block_size(dtype);
        const auto column_sizes = block_size == 32
                                      ? std::array<uint32_t, 5>{32u, 64u, 160u, 256u, 288u}
                                      : std::array<uint32_t, 5>{256u, 512u, 768u, 1024u, 1280u};
        for (uint32_t columns : column_sizes)
            for (uint32_t rows : {1u, 9u})
            {
                TensorData matrix = make_blocks(dtype, rows, columns, 1);
                const std::vector<uint8_t> original = matrix.quantized_data;
                const size_t bytes = reference_block_bytes(dtype);
                auto storage = std::make_shared<std::vector<uint8_t>>(original.size() + 1);
                std::memcpy(storage->data() + 1, original.data(), original.size());
                matrix.mapped_data = std::shared_ptr<const uint8_t>(storage, storage->data() + 1);
                matrix.mapped_size = original.size();
                matrix.quantized_data.clear();
                QnKPack pack;
                block_check(qnk_pack_weights(matrix.qnk_values().data(), original.size(), dtype, rows, columns, pack), "native raw-block pack failed");
                block_check(pack.block_count == columns / block_size && pack.storage.size() == qnk_packed_storage_bytes(dtype, rows, columns), "native packed shape mismatch");
                for (uint32_t row = 0; row < rows; ++row)
                    for (uint32_t block = 0; block < columns / block_size; ++block)
                        block_check(std::memcmp(qnk_packed_block(pack, row, block), original.data() + (static_cast<size_t>(row) * (columns / block_size) + block) * bytes, bytes) == 0,
                                    "packing changed the native GGUF block bytes");
                for (uint32_t row = rows; row < (rows + 7) / 8 * 8; ++row)
                    for (uint32_t block = 0; block < columns / block_size; ++block)
                    {
                        const uint8_t* padding = qnk_packed_block(pack, row, block);
                        block_check(std::all_of(padding, padding + bytes, [](uint8_t value) { return value == 0; }),
                                    "native packed row-tail padding was not zeroed");
                    }
                for (size_t tokens : {size_t{0}, size_t{1}, size_t{4}, size_t{5}})
                {
                    ActivationBuffer input(tokens, columns);
                    ActivationBuffer bf_input(tokens, columns, DType::BFloat16);
                    for (size_t token = 0; token < tokens; ++token)
                        for (uint32_t column = 0; column < columns; ++column)
                        {
                            const float value = static_cast<float>(static_cast<int>((column * 3 + token * 7) % 29) - 14) * 0.0625f;
                            input.row(token)[column] = value;
                            const uint16_t bf = float_to_bfloat16(value);
                            std::memcpy(bf_input.mutable_row_bytes(token).data() + column * sizeof(bf), &bf, sizeof(bf));
                        }
                    for (bool packed : {false, true})
                    {
                        std::shared_ptr<const QnKPack> sidecar;
                        std::array<std::shared_ptr<const QnKPack>*, 1> sidecars{&sidecar};
                        ActivationBuffer output, bf_float_output;
                        ActivationBuffer dispatched;
                        CompiledOperator owner;
                        forward_linear(matrix, input, dispatched, packed ? uint64_t{OptimizationCpuPackedWeights} : uint64_t{0}, &owner, ExecutionBackend::Cpu);
                        ActivationBuffer bf_output(0, 0, DType::BFloat16);
                        block_check(forward_linear_qnk({&matrix}, input, {&output}, packed, sidecars), "native Float32 linear failed");
                        block_check(forward_linear_qnk({&matrix}, bf_input, {&bf_float_output}, packed, sidecars), "native BF16 activation failed");
                        block_check(forward_linear_qnk({&matrix}, bf_input, {&bf_output}, packed, sidecars), "native BF16 output failed");
                        block_check(output.rows() == tokens && output.columns() == rows, "native linear output shape mismatch");
                        // The int8 activation path is opt-in through
                        // OptimizationCpuInt8Activation; with the default flags
                        // the dispatcher must match the exact float path.
                        const bool auto_int8 = false;
                        ActivationBuffer int8_reference;
                        block_check(forward_linear_qnk({&matrix}, input, {&int8_reference}, packed, sidecars, auto_int8),
                                    "native dispatched reference failed");
                        for (size_t token = 0; token < tokens; ++token)
                            for (uint32_t row = 0; row < rows; ++row)
                            {
                                const double expected = reference_dot(matrix, row, input.row(token));
                                block_near(output.row(token)[row], expected);
                                block_near(dispatched.row(token)[row], int8_reference.row(token)[row], 1e-6f);
                                block_near(bf_float_output.row(token)[row], expected);
                                uint16_t bf;
                                std::memcpy(&bf, bf_output.row_bytes(token).data() + row * sizeof(bf), sizeof(bf));
                                block_near(bfloat16_to_float(bf), expected, 0.004);
                            }
                        if (tokens != 0 && packed)
                            block_check(sidecar && sidecar->dtype == dtype, "native compact packed sidecar missing");
                    }
                }
                std::vector<float> embedding(columns + 1, 45678.0f);
                std::vector<float> remapped(columns);
                for (uint32_t row = 0; row < rows; ++row)
                {
                    forward_embedding_row(matrix, row, embedding.data());
                    block_check(embedding.back() == 45678.0f, "embedding decoder wrote beyond one row");
                    TensorData reordered = matrix;
                    reordered.input_column_indices.resize(columns);
                    for (uint32_t column = 0; column < columns; ++column)
                        reordered.input_column_indices[column] = columns - column - 1;
                    forward_embedding_row(reordered, row, remapped.data());
                    const uint8_t* encoded = original.data() + static_cast<size_t>(row) * (columns / block_size) * bytes;
                    for (uint32_t column = 0; column < columns; ++column)
                    {
                        const float expected = reference_value(dtype, encoded + (column / block_size) * bytes, column % block_size);
                        block_check(embedding[column] == expected && remapped[columns - column - 1] == expected, "native embedding or column metadata mismatch");
                    }
                }
                ActivationBuffer map_input(1, columns);
                for (uint32_t column = 0; column < columns; ++column)
                    map_input.row(0)[column] = static_cast<float>(static_cast<int>(column % 31) - 15) * 0.125f;
                TensorData mapped = matrix;
                mapped.input_column_indices.resize(columns);
                for (uint32_t column = 0; column < columns; ++column)
                    mapped.input_column_indices[column] = columns - column - 1;
                ActivationBuffer mapped_output;
                forward_linear(mapped, map_input, mapped_output, 0, nullptr, ExecutionBackend::Cpu);
                // The mapping gathers the reversed activation; compare against
                // the same projection fed the reversed row directly.
                ActivationBuffer reversed_input(1, columns);
                for (uint32_t column = 0; column < columns; ++column)
                    reversed_input.row(0)[column] = map_input.row(0)[columns - column - 1];
                ActivationBuffer reversed_output;
                forward_linear(matrix, reversed_input, reversed_output, 0, nullptr, ExecutionBackend::Cpu);
                for (uint32_t row = 0; row < rows; ++row)
                    block_near(mapped_output.row(0)[row], reversed_output.row(0)[row], 1e-6);
                block_check(matrix.float32_data.empty() && matrix.bfloat16_data.empty() && matrix.quantized_data.empty()
                                && std::memcmp(matrix.qnk_values().data(), original.data(), original.size()) == 0,
                            "execution expanded or modified immutable mapped native weights");
            }
    }
}

static void test_native_pairs_and_invalid_layouts()
{
    for (DType dtype : {DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::IQ4NL, DType::Q5_1, DType::IQ4XS, DType::NvFp4})
    {
        const uint32_t columns = reference_block_size(dtype) == 32 ? 288 : 512;
        const uint32_t block_size = reference_block_size(dtype);
        const TensorData first = make_blocks(dtype, 9, columns, 1);
        const TensorData second = make_blocks(dtype, 3, columns, 2);
        ActivationBuffer input(5, columns);
        ActivationBuffer bf_input(5, columns, DType::BFloat16);
        for (size_t token = 0; token < input.rows(); ++token)
            for (uint32_t column = 0; column < input.columns(); ++column)
            {
                const float value = static_cast<float>(static_cast<int>((column + token * 5) % 23) - 11) * 0.125f;
                input.row(token)[column] = value;
                const uint16_t bf = float_to_bfloat16(value);
                std::memcpy(bf_input.mutable_row_bytes(token).data() + column * sizeof(bf), &bf, sizeof(bf));
            }
        for (bool packed : {false, true})
        {
            ActivationBuffer left, right, bf_right;
            ActivationBuffer dispatched_left, dispatched_right;
            ActivationBuffer bf_left(0, 0, DType::BFloat16);
            block_check(forward_linear_qnk({&first, &second}, input, {&left, &right}, packed), "native paired Float32 projection failed");
            block_check(forward_linear({&first, &second}, input, {&dispatched_left, &dispatched_right}, packed ? uint64_t{OptimizationCpuPackedWeights} : uint64_t{0}),
                        "native paired CPU dispatch failed");
            // The int8 activation path is opt-in through
            // OptimizationCpuInt8Activation; with the default flags the
            // dispatcher must match the exact float path.
            const bool auto_int8 = false;
            ActivationBuffer int8_left;
            ActivationBuffer int8_right;
            block_check(forward_linear_qnk({&first, &second}, input, {&int8_left, &int8_right}, packed, {}, auto_int8),
                        "native paired dispatch reference failed");
            block_check(forward_linear_qnk({&first, &second}, bf_input, {&bf_left, &bf_right}, packed), "native paired BF16 projection failed");
            for (size_t token = 0; token < input.rows(); ++token)
            {
                for (uint32_t row = 0; row < first.shape[0]; ++row)
                {
                    const double expected = reference_dot(first, row, input.row(token));
                    block_near(left.row(token)[row], expected);
                    block_near(dispatched_left.row(token)[row], int8_left.row(token)[row], 1e-6);
                    uint16_t bf;
                    std::memcpy(&bf, bf_left.row_bytes(token).data() + row * sizeof(bf), sizeof(bf));
                    block_near(bfloat16_to_float(bf), expected, 0.004);
                }
                for (uint32_t row = 0; row < second.shape[0]; ++row)
                {
                    const double expected = reference_dot(second, row, input.row(token));
                    block_near(right.row(token)[row], expected);
                    block_near(dispatched_right.row(token)[row], int8_right.row(token)[row], 1e-6);
                    block_near(bf_right.row(token)[row], expected);
                }
            }
        }
        ActivationBuffer output;
        block_check(!forward_linear({&first, &second}, input, {&input, &output}, 0),
                    "dispatched input/output alias accepted");
        block_check(!forward_linear({&first, &second}, input, {&output, &output}, 0),
                    "dispatched paired output alias accepted");
        for (uint32_t invalid_columns : {0u, block_size - 1, block_size + 1, 2 * block_size - 1})
            block_check(!qnk_shape_supported(dtype, 1, invalid_columns) && qnk_storage_bytes(dtype, 1, invalid_columns) == 0, "partial native block row accepted");
        const uint32_t wide = std::numeric_limits<uint32_t>::max() - (block_size - 1);
        block_check(qnk_storage_bytes(dtype, std::numeric_limits<size_t>::max(), wide) == 0
                        && qnk_packed_storage_bytes(dtype, std::numeric_limits<size_t>::max(), wide) == 0,
                    "native byte-size overflow accepted");
        QnKPack invalid;
        block_check(!qnk_pack_weights(first.qnk_values().data(), first.qnk_values().size() - 1, dtype, 9, columns, invalid), "truncated native pack accepted");
    }
    block_check(qnk_block_size(DType::Q4_0) == 32 && qnk_block_bytes(DType::Q4_0) == 18
                    && qnk_block_size(DType::Q4_1) == 32 && qnk_block_bytes(DType::Q4_1) == 20
                    && qnk_block_size(DType::Q5_0) == 32 && qnk_block_bytes(DType::Q5_0) == 22
                    && qnk_block_size(DType::IQ4XS) == 256 && qnk_block_bytes(DType::IQ4XS) == 136
                    && qnk_block_size(DType::IQ4NL) == 32 && qnk_block_bytes(DType::IQ4NL) == 18
                    && qnk_block_size(DType::Q5_1) == 32 && qnk_block_bytes(DType::Q5_1) == 24,
                "native GGUF block ABI mismatch");
    // The real PLE table is huge. Validate its compact size without allocating
    // the table; the 160-column fixtures above validate actual single-row reads.
    block_check(qnk_storage_bytes(DType::IQ4NL, 320001536, 160) == UINT64_C(28800138240), "PLE compact row storage size mismatch");
    block_check(qnk_storage_bytes(DType::IQ4XS, 320001536, 256) == UINT64_C(43520208896), "IQ4_XS compact row storage size mismatch");
    for (DType dtype : {DType::Q2K, DType::Q3K, DType::Q4K, DType::Q5K, DType::Q6K, DType::Q8K})
        block_check(qnk_block_size(dtype) == 256 && !qnk_shape_supported(dtype, 1, 32), "K-series ABI changed");
    block_check(qnk_block_size(DType::Q8_0) == 32 && qnk_block_bytes(DType::Q8_0) == 34, "Q8_0 ABI changed");
}

// ---------------------------------------------------------------------------
// Additional GGUF block families: IQ1_S/IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S,
// IQ3_XXS/IQ3_S, TQ1_0/TQ2_0 and the 128/64-value Q1_0/Q2_0. The decoders live
// in kernels/qnk_format.cpp and follow ggml/src/ggml-quants.c; the oracle below
// re-derives every value from the published block byte layout and the ggml grid
// tables, so it is independent of the runtime decoder loops.
// ---------------------------------------------------------------------------

static uint32_t extended_u16(const uint8_t* source)
{
    return static_cast<uint32_t>(source[0]) | (static_cast<uint32_t>(source[1]) << 8);
}

static uint32_t extended_u32(const uint8_t* source)
{
    return static_cast<uint32_t>(source[0]) | (static_cast<uint32_t>(source[1]) << 8)
           | (static_cast<uint32_t>(source[2]) << 16) | (static_cast<uint32_t>(source[3]) << 24);
}

static double extended_grid_byte(uint64_t entry, uint32_t index)
{
    return static_cast<double>(static_cast<uint8_t>(entry >> (index * 8)));
}

static double extended_grid_signed_byte(uint64_t entry, uint32_t index)
{
    const uint8_t byte = static_cast<uint8_t>(entry >> (index * 8));
    return static_cast<double>(byte >= 128 ? static_cast<int>(byte) - 256 : static_cast<int>(byte));
}

static double extended_grid_byte32(uint32_t entry, uint32_t index)
{
    return static_cast<double>(static_cast<uint8_t>(entry >> (index * 8)));
}

static double extended_iq_reference(DType dtype, const uint8_t* source, uint32_t lane)
{
    switch (dtype)
    {
    case DType::IQ2XXS:
    {
        const uint32_t group = lane / 32;
        const uint32_t sub = (lane % 32) / 8;
        const uint32_t index = lane % 8;
        const uint8_t* aux = source + 2 + group * 8;
        const uint32_t scale_signs = extended_u32(aux + 4);
        const double db = reference_half(source) * (0.5 + (scale_signs >> 28)) * 0.25;
        const uint8_t signs = ksigns_iq2xs[(scale_signs >> (7 * sub)) & 127u];
        const double value = db * extended_grid_byte(iq2xxs_grid[aux[sub]], index);
        return (signs & kmask_iq2xs[index]) != 0 ? -value : value;
    }
    case DType::IQ2XS:
    {
        const uint32_t group = lane / 32;
        const uint32_t sub = (lane % 32) / 8;
        const uint32_t index = lane % 8;
        const uint32_t code = extended_u16(source + 2 + (group * 4 + sub) * 2);
        const uint8_t scale = source[66 + group];
        const double db = reference_half(source) * (0.5 + (sub < 2 ? scale & 0x0fu : scale >> 4)) * 0.25;
        const uint8_t signs = ksigns_iq2xs[code >> 9];
        const double value = db * extended_grid_byte(iq2xs_grid[code & 511u], index);
        return (signs & kmask_iq2xs[index]) != 0 ? -value : value;
    }
    case DType::IQ2S:
    {
        const uint32_t group = lane / 32;
        const uint32_t sub = (lane % 32) / 8;
        const uint32_t index = lane % 8;
        const uint8_t scale = source[74 + group];
        const double db = reference_half(source) * (0.5 + (sub < 2 ? scale & 0x0fu : scale >> 4)) * 0.25;
        const uint32_t code = static_cast<uint32_t>(source[2 + group * 4 + sub])
                              | ((static_cast<uint32_t>(source[66 + group]) << (8 - 2 * sub)) & 0x300u);
        const uint8_t signs = source[2 + 32 + group * 4 + sub];
        const double value = db * extended_grid_byte(iq2s_grid[code & 1023u], index);
        return (signs & kmask_iq2xs[index]) != 0 ? -value : value;
    }
    case DType::IQ3XXS:
    {
        const uint32_t group = lane / 32;
        const uint32_t lane_in_group = (lane % 32) / 8;
        const uint32_t position = lane % 8;
        const uint32_t packed = extended_u32(source + 66 + group * 4);
        const double db = reference_half(source) * (0.5 + (packed >> 28)) * 0.5;
        const uint8_t signs = ksigns_iq2xs[(packed >> (7 * lane_in_group)) & 127u];
        const uint32_t code = position < 4 ? source[2 + group * 8 + lane_in_group * 2]
                                           : source[2 + group * 8 + lane_in_group * 2 + 1];
        const uint32_t sub = position < 4 ? position : position - 4;
        const double value = db * extended_grid_byte32(iq3xxs_grid[code], sub);
        return (signs & kmask_iq2xs[position]) != 0 ? -value : value;
    }
    case DType::IQ3S:
    {
        const uint32_t pair = lane / 64;
        const uint32_t half = (lane % 64) / 32;
        const uint32_t lane_in_half = (lane % 32) / 8;
        const uint32_t position = lane % 8;
        const uint8_t scale = source[106 + pair];
        const double db = reference_half(source) * (1.0 + 2.0 * (half == 0 ? scale & 0x0fu : scale >> 4));
        const uint8_t high = source[66 + pair * 2 + half];
        const uint8_t signs = source[74 + pair * 8 + half * 4 + lane_in_half];
        const uint8_t* qs = source + 2 + pair * 16 + half * 8;
        const uint32_t code = position < 4
                                  ? qs[lane_in_half * 2] | ((static_cast<uint32_t>(high) << (8 - 2 * lane_in_half)) & 0x100u)
                                  : qs[lane_in_half * 2 + 1] | ((static_cast<uint32_t>(high) << (7 - 2 * lane_in_half)) & 0x100u);
        const uint32_t sub = position < 4 ? position : position - 4;
        const double value = db * extended_grid_byte32(iq3s_grid[code], sub);
        return (signs & kmask_iq2xs[position]) != 0 ? -value : value;
    }
    case DType::IQ1S:
    {
        const uint32_t group = lane / 32;
        const uint32_t sub = (lane % 32) / 8;
        const uint32_t index = lane % 8;
        const uint32_t high = extended_u16(source + 34 + group * 2);
        const double dl = reference_half(source) * (2.0 * ((high >> 12) & 7u) + 1.0);
        const double delta = (high & 0x8000u) != 0 ? -0.125 : 0.125;
        const uint32_t code = source[2 + group * 4 + sub] | (((high >> (3 * sub)) & 7u) << 8);
        return dl * (extended_grid_signed_byte(iq1s_grid[code], index) + delta);
    }
    case DType::IQ1M:
    {
        const uint8_t* scales = source + 48;
        const uint32_t scale_bits = (extended_u16(scales) >> 12) | ((extended_u16(scales + 2) >> 8) & 0x00f0u)
                                    | ((extended_u16(scales + 4) >> 4) & 0x0f00u) | (extended_u16(scales + 6) & 0xf000u);
        const uint8_t scale_bytes[2] = {static_cast<uint8_t>(scale_bits), static_cast<uint8_t>(scale_bits >> 8)};
        const double d = reference_half(scale_bytes);
        const uint32_t group = lane / 32;
        const uint32_t sub = (lane % 32) / 8;
        const uint32_t index = lane % 8;
        const uint32_t group_scale = extended_u16(scales + (group / 2) * 2);
        const uint32_t shift = (group % 2) * 6;
        const double dl = d * (2.0 * ((group_scale >> (shift + (sub < 2 ? 0 : 3))) & 7u) + 1.0);
        const uint8_t high0 = source[32 + group * 2];
        const uint8_t high1 = source[33 + group * 2];
        const uint8_t* qs = source + group * 4;
        uint32_t code = 0;
        double delta = 0.125;
        switch (sub)
        {
        case 0:
            code = qs[0] | ((static_cast<uint32_t>(high0) << 8) & 0x700u);
            delta = (high0 & 0x08u) != 0 ? -0.125 : 0.125;
            break;
        case 1:
            code = qs[1] | ((static_cast<uint32_t>(high0) << 4) & 0x700u);
            delta = (high0 & 0x80u) != 0 ? -0.125 : 0.125;
            break;
        case 2:
            code = qs[2] | ((static_cast<uint32_t>(high1) << 8) & 0x700u);
            delta = (high1 & 0x08u) != 0 ? -0.125 : 0.125;
            break;
        default:
            code = qs[3] | ((static_cast<uint32_t>(high1) << 4) & 0x700u);
            delta = (high1 & 0x80u) != 0 ? -0.125 : 0.125;
            break;
        }
        return dl * (extended_grid_signed_byte(iq1s_grid[code], index) + delta);
    }
    case DType::TQ1_0:
    {
        static constexpr std::array<uint32_t, 5> pow3 = {1, 3, 9, 27, 81};
        const double d = reference_half(source + 52);
        uint32_t exponent = 0;
        uint32_t chunk = 0;
        uint32_t within = 0;
        if (lane < 160)
        {
            exponent = lane / 32;
            chunk = 0;
            within = lane % 32;
        }
        else if (lane < 240)
        {
            exponent = (lane - 160) / 16;
            chunk = 32;
            within = (lane - 160) % 16;
        }
        else
        {
            exponent = (lane - 240) / 4;
            chunk = 48;
            within = (lane - 240) % 4;
        }
        const uint32_t code = static_cast<uint8_t>(source[chunk + within] * pow3[exponent]);
        return static_cast<double>(static_cast<int>((code * 3u) >> 8) - 1) * d;
    }
    case DType::TQ2_0:
    {
        const double d = reference_half(source + 64);
        const uint32_t chunk = lane / 128;
        const uint32_t sub = (lane % 128) / 32;
        const uint32_t within = lane % 32;
        const uint32_t code = (source[chunk * 32 + within] >> (sub * 2)) & 3u;
        return static_cast<double>(static_cast<int>(code) - 1) * d;
    }
    case DType::Q1_0:
    {
        const double d = reference_half(source);
        return ((source[2 + lane / 8] >> (lane % 8)) & 1u) != 0 ? d : -d;
    }
    case DType::Q2_0:
    {
        const double d = reference_half(source);
        const uint32_t code = (source[2 + lane / 4] >> ((lane % 4) * 2)) & 3u;
        return static_cast<double>(static_cast<int>(code) - 1) * d;
    }
    default:
        return 0.0;
    }
}

static void make_extended_block(DType dtype, uint32_t seed, std::vector<uint8_t>& block)
{
    const size_t bytes = qnk_block_bytes(dtype);
    block.assign(bytes, 0);
    for (size_t index = 0; index < bytes; ++index)
        block[index] = static_cast<uint8_t>((index * 37u + seed * 53u + static_cast<uint32_t>(dtype) * 11u + 5u) & 0xffu);
    // Keep every super-block scale finite; the remaining bytes stay pseudorandom.
    if (dtype == DType::IQ1M)
    {
        static constexpr std::array<uint8_t, 8> scales = {0xbc, 0x0a, 0xef, 0x0d, 0x23, 0x41, 0x56, 0x24};
        std::copy(scales.begin(), scales.end(), block.begin() + 48);
    }
    else if (dtype == DType::TQ1_0)
    {
        write_half(block.data() + 52, 0x3000);
    }
    else if (dtype == DType::TQ2_0)
    {
        write_half(block.data() + 64, 0x3000);
    }
    else
    {
        write_half(block.data(), 0x3000);
    }
}

static uint64_t extended_table_fingerprint()
{
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    const auto mix = [&hash](uint64_t value, uint32_t width) {
        for (uint32_t byte = 0; byte < width; ++byte)
        {
            hash ^= (value >> (byte * 8)) & 0xffu;
            hash *= UINT64_C(0x100000001b3);
        }
    };
    for (const uint64_t value : iq2xxs_grid)
        mix(value, 8);
    for (const uint64_t value : iq2xs_grid)
        mix(value, 8);
    for (const uint64_t value : iq2s_grid)
        mix(value, 8);
    for (const uint32_t value : iq3xxs_grid)
        mix(value, 4);
    for (const uint32_t value : iq3s_grid)
        mix(value, 4);
    for (const uint64_t value : iq1s_grid)
        mix(value, 8);
    return hash;
}

static void test_extended_gguf_block_oracle()
{
    // Abi: element/byte widths and the storage helpers must follow the dtype,
    // not the 256-value maximum scratch tile.
    struct Abi
    {
        DType dtype;
        uint32_t elements;
        size_t bytes;
    };
    static constexpr std::array<Abi, 11> abi = {{
        {DType::IQ2XXS, 256, 66},
        {DType::IQ2XS, 256, 74},
        {DType::IQ2S, 256, 82},
        {DType::IQ3XXS, 256, 98},
        {DType::IQ3S, 256, 110},
        {DType::IQ1S, 256, 50},
        {DType::IQ1M, 256, 56},
        {DType::TQ1_0, 256, 54},
        {DType::TQ2_0, 256, 66},
        {DType::Q1_0, 128, 18},
        {DType::Q2_0, 64, 18},
    }};
    for (const Abi& entry : abi)
    {
        block_check(qnk_block_size(entry.dtype) == entry.elements
                        && qnk_block_bytes(entry.dtype) == entry.bytes,
                    "extended GGUF block ABI mismatch");
        block_check(qnk_shape_supported(entry.dtype, 1, entry.elements)
                        && !qnk_shape_supported(entry.dtype, 1, entry.elements - 1)
                        && qnk_storage_bytes(entry.dtype, 3, entry.elements * 2) == 3u * 2u * entry.bytes
                        && qnk_packed_storage_bytes(entry.dtype, 5, entry.elements) == 8u * entry.bytes,
                    "extended GGUF storage size mismatch");
    }

    // Ported grid tables must stay byte-identical to the reference ggml-common.h.
    block_check(extended_table_fingerprint() == UINT64_C(11351877488207179584),
                "ported IQ grid tables changed");
    // ksigns is not part of the fingerprint above, so keep its own checksum.
    uint64_t sum = 0;
    for (const uint8_t value : ksigns_iq2xs)
        sum += value;
    block_check(sum == 16320u, "ksigns table checksum mismatch");

    for (const Abi& entry : abi)
    {
        for (uint32_t seed = 0; seed < 3; ++seed)
        {
            std::vector<uint8_t> block;
            make_extended_block(entry.dtype, seed, block);
            std::array<float, qnk_block_elements + 8> decoded;
            decoded.fill(54321.0f);
            qnk_dequantize_block(entry.dtype, block.data(), decoded.data());
            block_check(std::all_of(decoded.begin() + entry.elements, decoded.end(),
                                    [](float value) { return value == 54321.0f; }),
                        "extended decoder wrote beyond its block width");
            std::array<float, qnk_block_elements> input{};
            double expected_dot = 0.0;
            for (uint32_t lane = 0; lane < entry.elements; ++lane)
            {
                const float expected = static_cast<float>(extended_iq_reference(entry.dtype, block.data(), lane));
                block_near(decoded[lane], expected, 3e-6);
                input[lane] = static_cast<float>(static_cast<int>((lane * 29 + seed * 7) % 31) - 15) * 0.0625f;
                expected_dot += static_cast<double>(expected) * input[lane];
            }
            block_near(qnk_dot_block(entry.dtype, block.data(), input.data()), expected_dot, 5e-5);
        }

        // The generic 8-row pack round-trips any block size.
        constexpr size_t rows = 5;
        const uint32_t columns = entry.elements * 2;
        std::vector<uint8_t> raw(static_cast<size_t>(qnk_storage_bytes(entry.dtype, rows, columns)));
        for (size_t index = 0; index < raw.size(); ++index)
            raw[index] = static_cast<uint8_t>((index * 71u + 13u) & 0xffu);
        for (size_t row = 0; row < rows; ++row)
            for (uint32_t block = 0; block < columns / entry.elements; ++block)
                write_half(raw.data() + (row * 2 + block) * entry.bytes, 0x3000);
        QnKPack packed;
        block_check(qnk_pack_weights(raw.data(), raw.size(), entry.dtype, rows, columns, packed)
                        && packed.valid() && packed.block_count == 2
                        && packed.storage.size() == qnk_packed_storage_bytes(entry.dtype, rows, columns),
                    "extended GGUF packed layout mismatch");
        for (size_t row = 0; row < rows; ++row)
            for (uint32_t block = 0; block < 2; ++block)
                block_check(std::memcmp(qnk_packed_block(packed, row, block),
                                        raw.data() + (row * 2 + block) * entry.bytes,
                                        entry.bytes)
                                == 0,
                            "extended GGUF packed block bytes changed");
    }
}

// Golden blocks cut from the target Qwen4 UD-IQ2_M GGUF package. The
// expected values were produced by an independent Python port of the
// dequantize_row_iq* formulas over the ggml-common.h grids,
// so these vectors also guard the ported grid tables.
static void test_extended_iq_model_blocks()
{
    static constexpr std::array<uint8_t, 82> golden_iq2s = {
        0xdd,
        0x0e,
        0xf0,
        0x0f,
        0x8f,
        0x96,
        0x60,
        0x5d,
        0x95,
        0x2a,
        0x84,
        0xe7,
        0xa1,
        0x92,
        0x2e,
        0xd0,
        0x73,
        0x36,
        0xea,
        0x00,
        0x76,
        0x6c,
        0xac,
        0x22,
        0x3e,
        0x87,
        0xee,
        0xe2,
        0x6e,
        0xc0,
        0x1e,
        0xe1,
        0x40,
        0x04,
        0x06,
        0xb3,
        0x99,
        0xa9,
        0x05,
        0xa3,
        0x98,
        0x5e,
        0xe9,
        0x58,
        0xa0,
        0x11,
        0x77,
        0x01,
        0xbd,
        0xe6,
        0xa8,
        0xc3,
        0x66,
        0xb7,
        0xc3,
        0xf7,
        0x89,
        0x2c,
        0x55,
        0x48,
        0x1a,
        0x4e,
        0xef,
        0xe5,
        0x6a,
        0x5f,
        0x94,
        0xf5,
        0x1e,
        0x56,
        0x60,
        0x83,
        0x70,
        0x63,
        0x8d,
        0x9f,
        0x9b,
        0x98,
        0xae,
        0xae,
        0xe8,
        0xe8,
    };
    static constexpr std::array<float, 256> expected_iq2s = {
        0.011310339f,
        -0.060793072f,
        -0.011310339f,
        0.011310339f,
        0.0353448093f,
        0.011310339f,
        0.0353448093f,
        0.011310339f,
        -0.0353448093f,
        -0.011310339f,
        0.060793072f,
        0.011310339f,
        -0.060793072f,
        -0.011310339f,
        0.0353448093f,
        -0.011310339f,
        -0.00712132454f,
        0.00712132454f,
        0.00712132454f,
        -0.0222541392f,
        -0.0222541392f,
        0.00712132454f,
        0.0382771194f,
        -0.00712132454f,
        -0.0222541392f,
        0.00712132454f,
        0.0382771194f,
        -0.0222541392f,
        0.00712132454f,
        -0.00712132454f,
        0.0222541392f,
        -0.0222541392f,
        -0.0129859447f,
        0.0405810773f,
        -0.0405810773f,
        0.0405810773f,
        0.0129859447f,
        0.069799453f,
        0.0405810773f,
        0.0129859447f,
        -0.0405810773f,
        -0.0405810773f,
        0.0129859447f,
        0.0405810773f,
        0.0129859447f,
        -0.069799453f,
        0.0405810773f,
        -0.0129859447f,
        0.0427803099f,
        0.00795912743f,
        0.00795912743f,
        -0.0427803099f,
        -0.0427803099f,
        0.0427803099f,
        0.00795912743f,
        -0.0427803099f,
        0.0248722732f,
        -0.00795912743f,
        -0.00795912743f,
        -0.00795912743f,
        -0.00795912743f,
        0.0427803099f,
        -0.0427803099f,
        0.0248722732f,
        -0.0301085413f,
        0.0301085413f,
        0.0096347332f,
        -0.0096347332f,
        0.0096347332f,
        -0.0096347332f,
        -0.0301085413f,
        -0.0301085413f,
        0.051786691f,
        0.0096347332f,
        0.0096347332f,
        -0.051786691f,
        -0.051786691f,
        0.0096347332f,
        -0.051786691f,
        0.051786691f,
        0.00795912743f,
        0.0427803099f,
        0.0427803099f,
        0.0427803099f,
        0.0427803099f,
        -0.00795912743f,
        0.0427803099f,
        -0.00795912743f,
        -0.0248722732f,
        0.0427803099f,
        0.00795912743f,
        0.00795912743f,
        -0.0427803099f,
        0.0248722732f,
        0.00795912743f,
        0.00795912743f,
        -0.0222541392f,
        -0.00712132454f,
        -0.00712132454f,
        0.0222541392f,
        -0.00712132454f,
        -0.0222541392f,
        -0.00712132454f,
        0.0222541392f,
        -0.00712132454f,
        0.00712132454f,
        0.0222541392f,
        0.00712132454f,
        0.0222541392f,
        0.0382771194f,
        0.0382771194f,
        0.00712132454f,
        -0.0427803099f,
        0.0248722732f,
        -0.0248722732f,
        -0.0248722732f,
        -0.0427803099f,
        -0.0427803099f,
        0.0248722732f,
        -0.00795912743f,
        0.0427803099f,
        -0.0248722732f,
        -0.00795912743f,
        0.00795912743f,
        0.0248722732f,
        -0.0248722732f,
        -0.0248722732f,
        -0.00795912743f,
        0.0121481419f,
        0.0652962625f,
        0.0379629433f,
        -0.0652962625f,
        0.0121481419f,
        -0.0121481419f,
        0.0379629433f,
        -0.0121481419f,
        -0.0121481419f,
        -0.0121481419f,
        0.0121481419f,
        0.0121481419f,
        0.0121481419f,
        0.0121481419f,
        -0.0121481419f,
        -0.0121481419f,
        0.0274904072f,
        -0.00879693031f,
        -0.0274904072f,
        0.00879693031f,
        0.0274904072f,
        -0.0472835004f,
        -0.00879693031f,
        0.0274904072f,
        -0.00879693031f,
        -0.0274904072f,
        -0.00879693031f,
        0.0274904072f,
        -0.0274904072f,
        -0.0472835004f,
        0.0274904072f,
        -0.00879693031f,
        -0.0121481419f,
        -0.0379629433f,
        0.0379629433f,
        0.0121481419f,
        0.0379629433f,
        0.0121481419f,
        -0.0379629433f,
        -0.0652962625f,
        -0.0379629433f,
        -0.0121481419f,
        -0.0121481419f,
        0.0121481419f,
        -0.0379629433f,
        -0.0121481419f,
        -0.0121481419f,
        -0.0121481419f,
        -0.00879693031f,
        0.00879693031f,
        0.00879693031f,
        -0.00879693031f,
        0.0472835004f,
        0.00879693031f,
        0.00879693031f,
        -0.00879693031f,
        0.00879693031f,
        0.0274904072f,
        -0.0274904072f,
        -0.00879693031f,
        0.00879693031f,
        -0.00879693031f,
        0.0274904072f,
        0.0274904072f,
        -0.0382771194f,
        0.00712132454f,
        -0.00712132454f,
        0.00712132454f,
        -0.0222541392f,
        0.00712132454f,
        -0.0222541392f,
        0.00712132454f,
        0.0382771194f,
        0.00712132454f,
        0.0382771194f,
        -0.0222541392f,
        0.00712132454f,
        0.00712132454f,
        -0.0222541392f,
        0.00712132454f,
        0.0121481419f,
        -0.0652962625f,
        0.0121481419f,
        -0.0379629433f,
        -0.0121481419f,
        0.0379629433f,
        0.0121481419f,
        0.0652962625f,
        0.0379629433f,
        -0.0121481419f,
        -0.0121481419f,
        -0.0121481419f,
        0.0652962625f,
        0.0379629433f,
        -0.0652962625f,
        0.0121481419f,
        -0.00712132454f,
        -0.0222541392f,
        -0.00712132454f,
        -0.0222541392f,
        0.00712132454f,
        -0.0222541392f,
        -0.0382771194f,
        -0.0222541392f,
        -0.00712132454f,
        0.00712132454f,
        -0.0382771194f,
        0.0222541392f,
        0.00712132454f,
        -0.00712132454f,
        -0.0222541392f,
        -0.00712132454f,
        0.0121481419f,
        -0.0379629433f,
        0.0121481419f,
        -0.0121481419f,
        0.0379629433f,
        -0.0379629433f,
        -0.0121481419f,
        0.0379629433f,
        -0.0121481419f,
        -0.0121481419f,
        -0.0121481419f,
        -0.0652962625f,
        -0.0379629433f,
        0.0121481419f,
        -0.0379629433f,
        0.0121481419f,
    };

    std::array<float, 256> decoded_iq2s{};
    qnk_dequantize_block(DType::IQ2S, golden_iq2s.data(), decoded_iq2s.data());
    for (uint32_t lane = 0; lane < 256; ++lane)
        block_near(decoded_iq2s[lane], expected_iq2s[lane], 2e-6);
    static constexpr std::array<uint8_t, 98> golden_iq3xxs = {
        0x6b,
        0x09,
        0x6d,
        0xaf,
        0x63,
        0x02,
        0x1e,
        0xcd,
        0xff,
        0x81,
        0xe4,
        0x2d,
        0x90,
        0xa5,
        0x01,
        0xd0,
        0x90,
        0xc6,
        0x54,
        0x98,
        0x1e,
        0x2b,
        0x11,
        0x71,
        0x53,
        0xcd,
        0xc1,
        0x14,
        0x51,
        0x0f,
        0x7b,
        0x62,
        0x6f,
        0x6c,
        0x0e,
        0x5b,
        0xbf,
        0x1c,
        0x11,
        0x35,
        0xca,
        0x63,
        0x2f,
        0x45,
        0x8e,
        0x08,
        0xf2,
        0x63,
        0x14,
        0x03,
        0x07,
        0x3a,
        0x4c,
        0x36,
        0x8c,
        0xae,
        0x00,
        0x14,
        0x98,
        0x62,
        0xc5,
        0x5d,
        0x65,
        0x4e,
        0x12,
        0xa6,
        0x43,
        0xbe,
        0xad,
        0x98,
        0x07,
        0x81,
        0x40,
        0x9c,
        0xf6,
        0xfe,
        0xf9,
        0xbc,
        0x5a,
        0xfc,
        0xd7,
        0xb0,
        0x5f,
        0x75,
        0x97,
        0xbb,
        0xd5,
        0x7f,
        0xa4,
        0xf9,
        0xa2,
        0xbb,
        0x97,
        0xf7,
        0x42,
        0x62,
        0xa4,
        0x9e,
    };
    static constexpr std::array<float, 256> expected_iq3xxs = {
        -0.00314152241f,
        -0.00942456722f,
        0.00942456722f,
        0.015707612f,
        0.0486935973f,
        0.00942456722f,
        -0.00314152241f,
        -0.0282737017f,
        0.00942456722f,
        0.00942456722f,
        -0.00314152241f,
        -0.015707612f,
        -0.0282737017f,
        -0.00314152241f,
        -0.00314152241f,
        -0.00314152241f,
        0.0219906569f,
        -0.0219906569f,
        -0.015707612f,
        0.00314152241f,
        -0.0282737017f,
        -0.00942456722f,
        0.015707612f,
        0.0345567465f,
        -0.00314152241f,
        0.0219906569f,
        -0.0408397913f,
        0.0486935973f,
        0.0282737017f,
        0.0486935973f,
        -0.0219906569f,
        -0.015707612f,
        -0.0408397913f,
        -0.0219906569f,
        -0.0219906569f,
        0.0408397913f,
        0.0219906569f,
        0.0486935973f,
        0.0282737017f,
        -0.00314152241f,
        0.0219906569f,
        -0.015707612f,
        0.00314152241f,
        0.0219906569f,
        0.00314152241f,
        0.00314152241f,
        0.0345567465f,
        -0.0219906569f,
        0.015707612f,
        -0.00314152241f,
        0.00314152241f,
        0.00314152241f,
        0.015707612f,
        0.00314152241f,
        0.0219906569f,
        -0.0345567465f,
        0.0219906569f,
        -0.015707612f,
        0.00314152241f,
        0.0219906569f,
        0.015707612f,
        -0.00942456722f,
        -0.00314152241f,
        -0.0345567465f,
        0.0114086866f,
        -0.0266202688f,
        -0.0266202688f,
        0.0114086866f,
        -0.0342260599f,
        -0.0342260599f,
        -0.0114086866f,
        -0.0266202688f,
        -0.0266202688f,
        0.0266202688f,
        -0.0190144777f,
        -0.00380289555f,
        -0.0342260599f,
        -0.0342260599f,
        -0.0342260599f,
        0.00380289555f,
        -0.041831851f,
        -0.0190144777f,
        -0.0114086866f,
        0.00380289555f,
        0.0266202688f,
        -0.0494376421f,
        -0.0114086866f,
        -0.0190144777f,
        -0.00380289555f,
        -0.0190144777f,
        -0.0266202688f,
        0.0114086866f,
        0.0342260599f,
        -0.0114086866f,
        -0.0190144777f,
        -0.041831851f,
        0.00380289555f,
        -0.058944881f,
        0.041831851f,
        -0.0342260599f,
        -0.0114086866f,
        0.0342260599f,
        -0.0114086866f,
        0.00380289555f,
        0.00380289555f,
        0.00380289555f,
        0.0266202688f,
        -0.0114086866f,
        -0.0190144777f,
        -0.0114086866f,
        -0.0114086866f,
        0.00380289555f,
        -0.00380289555f,
        -0.0342260599f,
        -0.0190144777f,
        -0.0190144777f,
        -0.0190144777f,
        0.00380289555f,
        -0.00380289555f,
        0.0190144777f,
        0.0114086866f,
        -0.0190144777f,
        -0.0114086866f,
        0.0190144777f,
        0.041831851f,
        0.00380289555f,
        0.0114086866f,
        0.0190144777f,
        -0.00380289555f,
        -0.0114086866f,
        -0.0114086866f,
        -0.00380289555f,
        -0.0342260599f,
        0.0190144777f,
        -0.041831851f,
        0.0114086866f,
        0.041831851f,
        -0.0190144777f,
        0.041831851f,
        -0.0342260599f,
        0.0190144777f,
        -0.0190144777f,
        -0.0190144777f,
        0.00380289555f,
        -0.041831851f,
        0.0190144777f,
        -0.0114086866f,
        -0.00380289555f,
        -0.00380289555f,
        0.0114086866f,
        -0.058944881f,
        -0.00380289555f,
        0.0494376421f,
        0.00380289555f,
        -0.0114086866f,
        -0.041831851f,
        -0.0114086866f,
        0.0114086866f,
        -0.00380289555f,
        0.0190144777f,
        -0.0153769255f,
        0.00512564182f,
        -0.0563820601f,
        0.00512564182f,
        -0.00512564182f,
        0.00512564182f,
        -0.0153769255f,
        0.0153769255f,
        -0.0256282091f,
        -0.0153769255f,
        -0.00512564182f,
        -0.0358794928f,
        -0.0153769255f,
        -0.0358794928f,
        -0.00512564182f,
        -0.00512564182f,
        -0.00512564182f,
        0.0461307764f,
        0.0153769255f,
        0.0794474483f,
        -0.0153769255f,
        0.0153769255f,
        0.00512564182f,
        0.0256282091f,
        -0.0153769255f,
        0.0461307764f,
        -0.0153769255f,
        -0.00512564182f,
        0.0153769255f,
        0.0153769255f,
        -0.00512564182f,
        0.00512564182f,
        0.0256282091f,
        -0.0256282091f,
        0.00512564182f,
        0.00512564182f,
        0.0153769255f,
        -0.00512564182f,
        0.00512564182f,
        0.0153769255f,
        -0.00512564182f,
        -0.0153769255f,
        -0.0256282091f,
        0.0153769255f,
        -0.0461307764f,
        -0.0153769255f,
        -0.0794474483f,
        0.00512564182f,
        0.0153769255f,
        -0.00512564182f,
        -0.00512564182f,
        -0.0358794928f,
        -0.0461307764f,
        0.00512564182f,
        -0.00512564182f,
        -0.0461307764f,
        0.00512564182f,
        0.00512564182f,
        -0.00512564182f,
        -0.00512564182f,
        -0.0153769255f,
        -0.0461307764f,
        0.0153769255f,
        0.00512564182f,
        0.0282737017f,
        -0.0282737017f,
        0.00942456722f,
        0.0219906569f,
        0.015707612f,
        0.00314152241f,
        -0.00314152241f,
        0.015707612f,
        0.00314152241f,
        0.0219906569f,
        -0.0486935973f,
        0.0282737017f,
        0.00942456722f,
        0.0486935973f,
        -0.0345567465f,
        0.00942456722f,
        -0.00314152241f,
        0.015707612f,
        0.00314152241f,
        0.015707612f,
        -0.00942456722f,
        0.015707612f,
        0.015707612f,
        0.00942456722f,
        -0.00314152241f,
        0.0219906569f,
        -0.00942456722f,
        0.00314152241f,
        -0.0408397913f,
        -0.00314152241f,
        -0.0345567465f,
        -0.0219906569f,
    };

    std::array<float, 256> decoded_iq3xxs{};
    qnk_dequantize_block(DType::IQ3XXS, golden_iq3xxs.data(), decoded_iq3xxs.data());
    for (uint32_t lane = 0; lane < 256; ++lane)
        block_near(decoded_iq3xxs[lane], expected_iq3xxs[lane], 2e-6);
    static constexpr std::array<uint8_t, 110> golden_iq3s = {
        0x5d,
        0x0a,
        0x89,
        0xfd,
        0x81,
        0x3f,
        0xdc,
        0x9a,
        0xe0,
        0xdb,
        0x78,
        0x06,
        0x9a,
        0xc4,
        0xf7,
        0x26,
        0x01,
        0x78,
        0xb9,
        0xeb,
        0xb3,
        0xc5,
        0x7c,
        0x12,
        0xe6,
        0x4b,
        0x06,
        0x7c,
        0xeb,
        0x3b,
        0xde,
        0xf2,
        0xf3,
        0x55,
        0x70,
        0x1d,
        0x49,
        0x29,
        0x10,
        0xd5,
        0xff,
        0x56,
        0x88,
        0xff,
        0x46,
        0xe7,
        0xff,
        0x89,
        0x74,
        0x01,
        0x92,
        0xff,
        0x2b,
        0x06,
        0x53,
        0xa9,
        0xa9,
        0x28,
        0x85,
        0xdd,
        0x3b,
        0x9f,
        0x4f,
        0xaa,
        0xa8,
        0x58,
        0x40,
        0x60,
        0x54,
        0x4a,
        0x81,
        0x4d,
        0x9c,
        0xcc,
        0x87,
        0x1f,
        0x69,
        0x8a,
        0x74,
        0xb5,
        0xb6,
        0xc2,
        0x57,
        0x89,
        0xcc,
        0xd2,
        0xd7,
        0x75,
        0xde,
        0x7f,
        0x91,
        0x23,
        0x11,
        0xaf,
        0x66,
        0x61,
        0xac,
        0xaf,
        0x82,
        0xba,
        0xa4,
        0xf3,
        0xf5,
        0xf3,
        0xcc,
        0x18,
        0xee,
        0xfa,
        0xdc,
        0x8c,
    };
    static constexpr std::array<float, 256> expected_iq3s = {
        -0.00563156605f,
        -0.0619472265f,
        -0.0168946981f,
        0.0168946981f,
        0.0168946981f,
        0.00563156605f,
        0.0506840944f,
        -0.0281578302f,
        -0.0394209623f,
        -0.00563156605f,
        -0.0168946981f,
        -0.0168946981f,
        -0.0281578302f,
        0.0281578302f,
        0.0394209623f,
        0.00563156605f,
        -0.0281578302f,
        0.00563156605f,
        0.0168946981f,
        -0.0281578302f,
        0.0506840944f,
        -0.00563156605f,
        -0.0394209623f,
        0.0168946981f,
        0.00563156605f,
        -0.0281578302f,
        0.00563156605f,
        -0.0844734907f,
        0.00563156605f,
        0.00563156605f,
        0.0168946981f,
        -0.0281578302f,
        0.0168946981f,
        0.0394209623f,
        -0.00563156605f,
        0.0168946981f,
        -0.0168946981f,
        -0.0168946981f,
        -0.00563156605f,
        0.00563156605f,
        -0.0506840944f,
        0.00563156605f,
        -0.0394209623f,
        0.0168946981f,
        -0.00563156605f,
        -0.00563156605f,
        0.00563156605f,
        -0.0281578302f,
        0.0506840944f,
        -0.0281578302f,
        -0.0394209623f,
        0.0281578302f,
        -0.0394209623f,
        -0.0732103586f,
        0.00563156605f,
        -0.0394209623f,
        0.0281578302f,
        -0.0394209623f,
        0.0506840944f,
        0.0281578302f,
        0.0168946981f,
        0.0394209623f,
        -0.00563156605f,
        -0.0168946981f,
        -0.0367022753f,
        -0.0367022753f,
        -0.0530143976f,
        0.0122340918f,
        -0.00407803059f,
        0.0285462141f,
        -0.0203901529f,
        0.0203901529f,
        -0.00407803059f,
        0.0203901529f,
        0.0367022753f,
        -0.0448583364f,
        0.0122340918f,
        0.00407803059f,
        0.00407803059f,
        -0.0203901529f,
        0.00407803059f,
        0.0203901529f,
        -0.0285462141f,
        -0.0367022753f,
        0.0122340918f,
        0.0448583364f,
        -0.00407803059f,
        -0.00407803059f,
        0.0203901529f,
        -0.00407803059f,
        0.0122340918f,
        0.0611704588f,
        -0.0611704588f,
        0.0122340918f,
        -0.0367022753f,
        -0.00407803059f,
        -0.0180598497f,
        -0.0180598497f,
        -0.00601994991f,
        0.00601994991f,
        -0.00601994991f,
        0.0300997496f,
        -0.0421396494f,
        -0.0541795492f,
        -0.00601994991f,
        0.0421396494f,
        -0.0300997496f,
        0.0300997496f,
        -0.0180598497f,
        -0.0300997496f,
        -0.0421396494f,
        0.0421396494f,
        0.0421396494f,
        -0.0180598497f,
        -0.0180598497f,
        -0.0300997496f,
        -0.00601994991f,
        0.00601994991f,
        -0.0421396494f,
        -0.0300997496f,
        -0.0300997496f,
        -0.0421396494f,
        -0.0421396494f,
        -0.0902992487f,
        -0.00601994991f,
        -0.0300997496f,
        -0.066219449f,
        0.00601994991f,
        -0.0339835882f,
        0.00485479832f,
        0.0242739916f,
        0.0436931849f,
        -0.00485479832f,
        0.014564395f,
        0.014564395f,
        -0.00485479832f,
        -0.00485479832f,
        -0.00485479832f,
        0.0436931849f,
        0.00485479832f,
        0.00485479832f,
        -0.00485479832f,
        0.0242739916f,
        0.00485479832f,
        -0.0534027815f,
        0.0436931849f,
        0.00485479832f,
        0.00485479832f,
        -0.00485479832f,
        0.0534027815f,
        0.00485479832f,
        0.0242739916f,
        -0.00485479832f,
        -0.0242739916f,
        -0.0436931849f,
        -0.0242739916f,
        0.014564395f,
        -0.00485479832f,
        0.0728219748f,
        -0.0339835882f,
        0.0157295465f,
        -0.0262159109f,
        -0.057675004f,
        0.0471886396f,
        0.00524318218f,
        -0.0262159109f,
        -0.0471886396f,
        0.0262159109f,
        -0.0681613684f,
        0.0157295465f,
        0.0471886396f,
        0.0367022753f,
        0.0157295465f,
        -0.0157295465f,
        -0.0157295465f,
        0.0786477327f,
        0.00524318218f,
        0.0262159109f,
        -0.0471886396f,
        -0.0262159109f,
        0.00524318218f,
        -0.057675004f,
        0.0157295465f,
        -0.0157295465f,
        -0.0367022753f,
        -0.0367022753f,
        -0.0262159109f,
        -0.0471886396f,
        0.0157295465f,
        -0.00524318218f,
        0.00524318218f,
        -0.00524318218f,
        0.0436931849f,
        -0.0242739916f,
        0.0242739916f,
        0.014564395f,
        0.00485479832f,
        0.0242739916f,
        0.0436931849f,
        -0.0242739916f,
        0.0436931849f,
        -0.014564395f,
        0.014564395f,
        -0.0339835882f,
        -0.0436931849f,
        -0.00485479832f,
        0.0534027815f,
        -0.0242739916f,
        0.0339835882f,
        0.0728219748f,
        -0.0534027815f,
        0.0339835882f,
        0.014564395f,
        -0.0339835882f,
        0.0436931849f,
        -0.014564395f,
        -0.014564395f,
        -0.0339835882f,
        0.0436931849f,
        0.014564395f,
        -0.014564395f,
        -0.00485479832f,
        -0.014564395f,
        -0.0339835882f,
        -0.00990378857f,
        0.0165063143f,
        -0.00990378857f,
        0.00990378857f,
        -0.00330126286f,
        -0.00990378857f,
        -0.00990378857f,
        -0.0165063143f,
        -0.00990378857f,
        -0.0165063143f,
        0.02310884f,
        0.02310884f,
        -0.0165063143f,
        -0.00990378857f,
        -0.00990378857f,
        -0.0363138914f,
        0.00330126286f,
        0.0297113657f,
        -0.0297113657f,
        -0.00330126286f,
        0.02310884f,
        0.02310884f,
        -0.0297113657f,
        -0.00990378857f,
        0.02310884f,
        0.0363138914f,
        0.0165063143f,
        -0.0363138914f,
        -0.00330126286f,
        0.0165063143f,
        0.0495189428f,
        0.02310884f,
    };

    std::array<float, 256> decoded_iq3s{};
    qnk_dequantize_block(DType::IQ3S, golden_iq3s.data(), decoded_iq3s.data());
    for (uint32_t lane = 0; lane < 256; ++lane)
        block_near(decoded_iq3s[lane], expected_iq3s[lane], 2e-6);
}
} // namespace moe
} // namespace ncnn

int main()
{
    try
    {
        std::cout << "[test_native_block_decoders]" << std::endl;
        ncnn::moe::test_native_block_decoders();
        std::cout << "[test_nvfp4_block_codec]" << std::endl;
        ncnn::moe::test_nvfp4_block_codec();
        std::cout << "[test_mxfp4_gguf_codec_and_embedding]" << std::endl;
        ncnn::moe::test_mxfp4_gguf_codec_and_embedding();
        std::cout << "[test_mxfp4_scale255_cpu_paths]" << std::endl;
        ncnn::moe::test_mxfp4_scale255_cpu_paths();
        std::cout << "[test_native_linear_and_embedding]" << std::endl;
        ncnn::moe::test_native_linear_and_embedding();
        std::cout << "[test_native_pairs_and_invalid_layouts]" << std::endl;
        ncnn::moe::test_native_pairs_and_invalid_layouts();
        std::cout << "[test_extended_gguf_block_oracle]" << std::endl;
        ncnn::moe::test_extended_gguf_block_oracle();
        std::cout << "[test_extended_iq_model_blocks]" << std::endl;
        ncnn::moe::test_extended_iq_model_blocks();
        std::cout << "native GGUF block CPU tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
