#ifndef NCNN_MOE_QNK_H
#define NCNN_MOE_QNK_H

#include "activationbuffer.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace ncnn {
namespace moe {

struct CpuQnkSidecar;

// Qn_K uses 256-value blocks; Q8_K is the activation format for its dot products.
// This is also the maximum scratch size. Native row strides use qnk_block_size.
static const uint32_t qnk_block_elements = 256;
static const uint32_t qnk_q8k_x4_block_bytes = 1168;

NCNN_MOE_NODISCARD inline bool qnk_uses_iq_grid(DType dtype) noexcept
{
    return dtype == DType::IQ2XXS || dtype == DType::IQ2XS || dtype == DType::IQ2S
           || dtype == DType::IQ3XXS || dtype == DType::IQ3S || dtype == DType::IQ1S
           || dtype == DType::IQ1M;
}

NCNN_MOE_NODISCARD uint32_t qnk_block_size(DType dtype) noexcept;
NCNN_MOE_NODISCARD size_t qnk_block_bytes(DType dtype) noexcept;
// Native decode slot shared by qnk_projection.comp, the Expert bank shaders and
// the host-offload shaders. One table keeps the three pipelines on the same
// weight-type ABI.
NCNN_MOE_NODISCARD uint32_t qnk_shader_type(DType dtype) noexcept;
// Raw block storage includes GGUF MXFP4. Qn_K packing excludes it.
NCNN_MOE_NODISCARD uint64_t block_storage_bytes(DType dtype, uint64_t rows, uint32_t columns) noexcept;
NCNN_MOE_NODISCARD uint64_t qnk_storage_bytes(DType dtype, size_t rows, uint32_t columns) noexcept;
NCNN_MOE_NODISCARD uint64_t qnk_packed_storage_bytes(DType dtype, size_t rows, uint32_t columns) noexcept;
NCNN_MOE_NODISCARD bool qnk_shape_supported(DType dtype, size_t rows, uint32_t columns) noexcept;

// Derived CPU layouts for one block-quantized matrix. Built lazily, immutable
// afterwards, and owned by the operator's sidecar so the lifetime follows the
// model instead of a process-global cache.
//   storage:    native layout, [8-row tile][block][row][raw block]
//   q8_compat:  K-quant expanded to Q8_0 blocks (34 B per 32 values)
//   q8_pack:    Q8_0 repacked for the 4x8 GEMM (144 B per 4 rows x 32 values)
//   repack:     x8 layout, [8-row tile][block][x8 block]; the same total byte
//               size as the native matrix and the input of the Q8_K prefill
//               GEMM (qnk_repack_weights below)
struct QnKPack
{
    std::vector<uint8_t> storage;
    std::vector<uint8_t> q8_compat;
    std::vector<uint8_t> q8_pack;
    std::vector<uint8_t> repack;
    DType dtype = DType::Q4K;
    size_t rows = 0;
    uint32_t columns = 0;
    uint32_t block_count = 0;

    void clear() noexcept
    {
        storage.clear();
        q8_compat.clear();
        q8_pack.clear();
        repack.clear();
        rows = 0;
        columns = 0;
        block_count = 0;
    }

    NCNN_MOE_NODISCARD bool valid() const noexcept
    {
        return is_qnk_dtype(dtype) && rows != 0 && columns != 0 && block_count != 0
               && !storage.empty();
    }

    NCNN_MOE_NODISCARD bool valid_repack() const noexcept
    {
        return is_qnk_dtype(dtype) && rows != 0 && columns != 0 && block_count != 0
               && !repack.empty();
    }

    NCNN_MOE_NODISCARD bool valid_shape(DType expected, size_t expected_rows, uint32_t expected_columns) const noexcept
    {
        return dtype == expected && rows == expected_rows && columns == expected_columns
               && block_count != 0;
    }
};

NCNN_MOE_NODISCARD inline const uint8_t* qnk_packed_block(const QnKPack& weights,
                                                          size_t row,
                                                          uint32_t block) noexcept
{
    const size_t tile = row / 8;
    const size_t lane = row % 8;
    const size_t block_bytes = qnk_block_bytes(weights.dtype);
    const size_t offset = (((tile * weights.block_count + block) * 8 + lane) * block_bytes);
    return weights.storage.data() + offset;
}

void qnk_dequantize_block(DType dtype, const uint8_t* block, float* output) noexcept;

NCNN_MOE_NODISCARD float qnk_dot_block(DType dtype,
                                       const uint8_t* block,
                                       const float* input) noexcept;

// Quantize float32 activations to Q8_K blocks.
void qnk_q8k_quantize(const float* source,
                      uint8_t* output,
                      uint32_t columns) noexcept;

// Native 256-value K-quant and IQ2/IQ3 formats that have an int8 Q8_K dot kernel.
NCNN_MOE_NODISCARD bool qnk_has_q8k(DType dtype) noexcept;

// Native 32-value and NVFP4 formats that consume Q8_0 activation blocks.
NCNN_MOE_NODISCARD bool qnk_q8_0_activation_dtype(DType dtype) noexcept;

// True when int8 activation kernels are enabled via OptimizationCpuInt8Activation.
NCNN_MOE_NODISCARD bool qnk_q8_enabled(uint64_t optimization_flags) noexcept;

// Q8_0 activation quantization shared by projections that consume the same
// input buffer (Q/K/V, gate/up). Consumers verify source address and shape;
// rebuild it after the input contents change in place.
struct QnkQ8Input
{
    const float* source = nullptr;
    size_t rows = 0;
    uint32_t columns = 0;
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<int32_t> sums;
    // Q8_K blocks for the native 256-value K-quant path: one 292-byte block
    // per 256 columns, row-major. Mutually exclusive with `codes`; the
    // consumer picks the representation its weights require.
    std::vector<uint8_t> k_blocks;
    // Four-token Q8_Kx4 blocks for the x8-repacked prefill GEMM: each
    // 1168-byte block interleaves four activation rows (deltas, 4-value code
    // groups and per-row bsums). `k_x4_groups` counts the padded four-token
    // groups (the final group may hold one to three rows).
    std::vector<uint8_t> k_x4;
    size_t k_x4_groups = 0;
};

// No-op (leaving the requested representation empty) when the int8 activation
// kernels are unavailable or the input is not float32 with 32/256-value
// columns. `k_blocks` selects the Q8_K representation used by K-quant weights.
void qnk_quantize_input(const ActivationBuffer& input, QnkQ8Input& quantized,
                        bool k_blocks = false) noexcept;

// Quantizes the same input into Q8_Kx4 blocks (four token rows packed
// together) for the x8-repacked prefill GEMM. A partial final group is padded
// with zero rows; `k_x4_groups` reflects the padded count. No-op when the
// input is not float32, `columns` is not a multiple of 256, or the Q8_K
// kernels are unavailable.
void qnk_quantize_input_kx4(const ActivationBuffer& input, QnkQ8Input& quantized) noexcept;

NCNN_MOE_NODISCARD inline bool qnk_q8_input_matches(const QnkQ8Input& quantized,
                                                    const ActivationBuffer& input) noexcept
{
    return quantized.rows != 0 && quantized.rows == input.rows()
           && quantized.columns == input.columns()
           && quantized.source == input.row(0)
           && (!quantized.codes.empty() || !quantized.k_blocks.empty());
}

NCNN_MOE_NODISCARD inline bool qnk_q8k_input_matches(const QnkQ8Input& quantized,
                                                     const ActivationBuffer& input) noexcept
{
    return quantized.rows != 0 && quantized.rows == input.rows()
           && quantized.columns == input.columns()
           && quantized.source == input.row(0)
           && !quantized.k_blocks.empty();
}

NCNN_MOE_NODISCARD inline bool qnk_q8k_x4_input_matches(const QnkQ8Input& quantized,
                                                        const ActivationBuffer& input) noexcept
{
    return quantized.rows != 0 && quantized.rows == input.rows()
           && quantized.columns == input.columns()
           && quantized.source == input.row(0)
           && !quantized.k_x4.empty();
}

// Capability query: true when every matrix uses a format that has an int8
// activation representation (Q8_0 for the native 32-value formats and NVFP4,
// always; native 256-value K-quants use Q8_K and require `allow_kquant` plus a
// backend with the Q8_K kernels). This does not select the path by itself: the
// dispatcher additionally requires qnk_q8_enabled() so the default flags keep exact FP32.
// flags keep exact FP32 activations.
NCNN_MOE_NODISCARD bool qnk_q8_act(const DType* dtypes, size_t count,
                                   bool allow_kquant = false) noexcept;

NCNN_MOE_NODISCARD bool qnk_pack_weights(const uint8_t* raw,
                                         size_t raw_bytes,
                                         DType dtype,
                                         size_t rows,
                                         uint32_t columns,
                                         QnKPack& output) noexcept;

// True for native formats with x8-repacked prefill GEMM (Q4_K, Q5_K, Q6_K).
NCNN_MOE_NODISCARD bool qnk_repack_dtype_supported(DType dtype) noexcept;

// Byte size of the x8-repacked copy of a native K-quant matrix.
NCNN_MOE_NODISCARD uint64_t qnk_repack_storage_bytes(DType dtype, size_t rows, uint32_t columns) noexcept;

// Builds the x8 layout consumed by the repacked prefill GEMM.
NCNN_MOE_NODISCARD bool qnk_repack_weights(const uint8_t* raw,
                                           size_t raw_bytes,
                                           DType dtype,
                                           size_t rows,
                                           uint32_t columns,
                                           std::vector<uint8_t>& output) noexcept;

// use_q8_activations selects the opt-in int8 activation kernels.
NCNN_MOE_NODISCARD bool forward_linear_qnk(std::initializer_list<const TensorData*> matrices,
                                           const ActivationBuffer& input,
                                           std::initializer_list<ActivationBuffer*> outputs,
                                           bool use_packed_weights,
                                           Span<CpuQnkSidecar* const> sidecars = {},
                                           bool use_q8_activations = false,
                                           QnkQ8Input* q8_input = nullptr);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_QNK_H
