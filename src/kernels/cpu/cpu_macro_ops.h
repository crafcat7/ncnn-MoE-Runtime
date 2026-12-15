#ifndef NCNN_MOE_KERNELS_CPU_MACRO_OPS_H
#define NCNN_MOE_KERNELS_CPU_MACRO_OPS_H

#include "ncnn/moe/platform.h"
#include "ncnn/moe/types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ncnn {
namespace moe {

struct CompiledOperator;
struct Mxfp4Q8PackedMatrix;
struct QnKPack;

// Opaque base for immutable CPU packed-weight sidecars owned by CompiledOperator.
class CpuPack
{
public:
    virtual ~CpuPack()
    {
    }
    NCNN_MOE_NODISCARD virtual uint64_t bytes() const noexcept = 0;
};

// Execution products are owned by the resident model or an Expert-cache
// Entry; TensorData contains only weight storage.
enum class WeightResidencyPolicy : uint8_t
{
    HostOnly,
    DeviceOnly,
    HybridDual
};

// lock-free QnK pack sidecar retaining replaced pointers until model destruction
struct CpuQnkSidecar
{
    AtomicPtr active;
    std::vector<const QnKPack*> retired;
};

struct CpuOperatorArtifacts
{
    CpuOperatorArtifacts() noexcept;
    ~CpuOperatorArtifacts();
    CpuOperatorArtifacts(const CpuOperatorArtifacts& other) noexcept;
    CpuOperatorArtifacts& operator=(const CpuOperatorArtifacts& other) noexcept;
    CpuOperatorArtifacts(CpuOperatorArtifacts&& other) noexcept;
    CpuOperatorArtifacts& operator=(CpuOperatorArtifacts&& other) noexcept;

    mutable AtomicPtr mxfp4_q8_packed;
    mutable CpuQnkSidecar qnk_packed;
    mutable AtomicPtr packed;
    WeightResidencyPolicy residency;

    NCNN_MOE_NODISCARD bool allows_cpu_pack(uint64_t weight_bytes = 0,
                                            bool explicit_opt = false) const noexcept
    {
        if (residency == WeightResidencyPolicy::DeviceOnly)
            return false;
        if (residency == WeightResidencyPolicy::HybridDual)
            return explicit_opt || (weight_bytes > 0 && weight_bytes <= 16ull * 1024 * 1024);
        return true;
    }

    void release_host_packs() const noexcept;
};

// Returns opaque CPU packed-weight sidecars from `op`, keeping compute
// kernels decoupled from `graph/compiledoperator.h`.
NCNN_MOE_NODISCARD const CpuOperatorArtifacts* cpu_artifacts(const CompiledOperator* op) noexcept;

// Whole-operator CPU dispatch table. Entries own tiling, threading, and
// optional packed sidecars; leaf ISA primitives live in CpuMicroOps.
struct CpuMacroOps
{
    // FP32 dense linear (ncnn packed InnerProduct when enabled and beneficial).
    bool (*f32_linear)(const float* w,
                       uint32_t out_cols,
                       uint32_t in_cols,
                       const float* in,
                       size_t in_stride,
                       size_t rows,
                       float* out,
                       size_t out_stride,
                       int threads,
                       AtomicPtr* pack,
                       bool allow_pack) = nullptr;

    // Row-wise RMSNorm, LayerNorm, and Softmax whole-operator entries.
    bool (*rms_norm)(const float* in,
                     size_t rows,
                     uint32_t cols,
                     const TensorData& w,
                     float eps,
                     float offset,
                     float* out) = nullptr;
    bool (*layer_norm)(const float* in,
                       size_t rows,
                       uint32_t cols,
                       const TensorData& w,
                       const TensorData& b,
                       float eps,
                       float* out) = nullptr;
    void (*softmax)(float* v, uint32_t rows, uint32_t cols) noexcept = nullptr;

    // BF16 dense linear.
    void (*bfloat16_single_token_linear)(const uint16_t* weights,
                                         const float* input,
                                         uint32_t output_columns,
                                         uint32_t input_columns,
                                         float* output,
                                         int thread_count) noexcept = nullptr;
    void (*bfloat16_batched_linear)(const uint16_t* weights,
                                    const float* input,
                                    size_t input_stride,
                                    size_t token_count,
                                    uint32_t output_columns,
                                    uint32_t input_columns,
                                    float* output,
                                    size_t output_stride,
                                    int thread_count,
                                    std::vector<uint16_t>& packed_input) = nullptr;

    // FP8 E4M3 weight rows against a BF16-quantized activation batch.
    void (*bfloat16_float8_e4m3_block_dot_rows_batch)(const uint8_t* weights,
                                                      uint32_t weight_row_stride,
                                                      const float* scales,
                                                      const float* input,
                                                      size_t input_stride,
                                                      uint32_t count,
                                                      uint32_t block_size,
                                                      uint32_t row_count,
                                                      size_t output_stride,
                                                      size_t token_count,
                                                      float* output) noexcept = nullptr;

    // MXFP4 linear operators.  The packed/scales pointers stay plain so the
    // macro layer does not depend on the runtime's weight-format structs.
    void (*mxfp4_gemm_row)(const uint8_t* packed,
                           const uint8_t* scales,
                           uint32_t block_count,
                           const float* input,
                           size_t input_stride,
                           size_t token_count,
                           float* output,
                           size_t output_stride) noexcept = nullptr;
    void (*mxfp4_matmul_rows2)(const uint8_t* first_packed,
                               const uint8_t* first_scales,
                               const uint8_t* second_packed,
                               const uint8_t* second_scales,
                               uint32_t block_count,
                               const float* input,
                               size_t input_stride,
                               size_t token_count,
                               float* first_output,
                               size_t first_output_stride,
                               float* second_output,
                               size_t second_output_stride) noexcept = nullptr;
    void (*mxfp4_matmul_row_pairs)(const uint8_t* packed,
                                   const uint8_t* scales,
                                   uint32_t block_count,
                                   uint32_t row_pair_count,
                                   const float* input,
                                   size_t input_stride,
                                   size_t token_count,
                                   float* first_output,
                                   size_t first_pair_stride,
                                   size_t first_token_stride,
                                   float* second_output,
                                   size_t second_pair_stride,
                                   size_t second_token_stride) noexcept = nullptr;
    void (*mxfp4_q8_gemm_row)(const uint8_t* packed,
                              const uint8_t* scales,
                              uint32_t block_count,
                              const int8_t* input,
                              size_t input_stride,
                              const float* input_scales,
                              size_t scale_stride,
                              size_t token_count,
                              float* output,
                              size_t output_stride) noexcept = nullptr;
    void (*mxfp4_q8_matmul_rows2)(const uint8_t* first_packed,
                                  const uint8_t* first_scales,
                                  const uint8_t* second_packed,
                                  const uint8_t* second_scales,
                                  uint32_t block_count,
                                  const int8_t* input,
                                  size_t input_stride,
                                  const float* input_scales,
                                  size_t scale_stride,
                                  size_t token_count,
                                  float* first_output,
                                  size_t first_output_stride,
                                  float* second_output,
                                  size_t second_output_stride) noexcept = nullptr;
    void (*mxfp4_q8_matmul_row_pairs)(const uint8_t* packed,
                                      const uint8_t* scales,
                                      uint32_t block_count,
                                      uint32_t row_pair_count,
                                      const int8_t* input,
                                      size_t input_stride,
                                      const float* input_scales,
                                      size_t scale_stride,
                                      size_t token_count,
                                      float* first_output,
                                      size_t first_pair_stride,
                                      size_t first_token_stride,
                                      float* second_output,
                                      size_t second_pair_stride,
                                      size_t second_token_stride) noexcept = nullptr;
    void (*mxfp4_q8_packed_gemm)(const uint8_t* packed,
                                 uint32_t row_count,
                                 uint32_t block_count,
                                 uint32_t tile_rows,
                                 const int8_t* input,
                                 size_t input_stride,
                                 const float* input_scales,
                                 size_t scale_stride,
                                 size_t token_count,
                                 float* output,
                                 size_t output_stride) noexcept = nullptr;

    // QnK whole-operator kernels.
    void (*qnk_prefill_q8_0)(const uint8_t* weights,
                             size_t rows,
                             uint32_t columns,
                             const int8_t* codes,
                             const float* scales,
                             size_t token_count,
                             float* output,
                             size_t output_stride) noexcept = nullptr;
    void (*qnk_prefill_q8_0_rows8)(const uint8_t* weights,
                                   size_t rows,
                                   uint32_t columns,
                                   const int8_t* codes,
                                   const float* scales,
                                   size_t token_count,
                                   float* output,
                                   size_t output_stride) noexcept = nullptr;
    void (*qnk_prefill_q8)(DType dtype,
                           const uint8_t* weights,
                           size_t rows,
                           uint32_t columns,
                           const int8_t* codes,
                           const float* scales,
                           const int32_t* sums,
                           size_t token_count,
                           float* output,
                           size_t output_stride) noexcept = nullptr;
    void (*qnk_prefill_q8_rows8)(DType dtype,
                                 const uint8_t* weights,
                                 size_t rows,
                                 uint32_t columns,
                                 const int8_t* codes,
                                 const float* scales,
                                 const int32_t* sums,
                                 size_t token_count,
                                 float* output,
                                 size_t output_stride) noexcept = nullptr;
    void (*qnk_prefill_q8_0_gemm4)(const uint8_t* weight_pack,
                                   size_t rows,
                                   uint32_t columns,
                                   const uint8_t* activation_pack,
                                   const float* activation_scales,
                                   size_t token_count,
                                   float* output,
                                   size_t output_stride) noexcept = nullptr;
    void (*qnk_prefill_q8_0_gemm8)(const uint8_t* weight_pack,
                                   size_t rows,
                                   uint32_t columns,
                                   const uint8_t* activation_pack,
                                   const float* activation_scales,
                                   size_t token_count,
                                   float* output,
                                   size_t output_stride) noexcept = nullptr;
    void (*qnk_prefill_q8_0_gemm16)(const uint8_t* weight_pack,
                                    size_t rows,
                                    uint32_t columns,
                                    const uint8_t* activation_pack,
                                    const float* activation_scales,
                                    size_t token_count,
                                    float* output,
                                    size_t output_stride) noexcept = nullptr;
};

NCNN_MOE_NODISCARD const CpuMacroOps& cpu_macro_ops() noexcept;

// Native row-parallel macro operators backed by CpuMicroOps.
NCNN_MOE_NODISCARD bool native_rms_norm(const float* in,
                                        size_t rows,
                                        uint32_t cols,
                                        const TensorData& w,
                                        float eps,
                                        float offset,
                                        float* out);
NCNN_MOE_NODISCARD bool native_layer_norm(const float* in,
                                          size_t rows,
                                          uint32_t cols,
                                          const TensorData& w,
                                          const TensorData& b,
                                          float eps,
                                          float* out);
void native_softmax(float* v, uint32_t rows, uint32_t cols) noexcept;

void register_scalar_macro_ops(CpuMacroOps& ops) noexcept;
void register_x86_macro_ops(CpuMacroOps& ops, uint64_t enabled_isa) noexcept;
void register_arm_macro_ops(CpuMacroOps& ops, uint64_t enabled_isa) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_KERNELS_CPU_MACRO_OPS_H
