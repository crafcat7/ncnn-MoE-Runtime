#ifndef NCNN_MOE_MULTIMODAL_MM_H
#define NCNN_MOE_MULTIMODAL_MM_H

#include "kernels/activationbuffer.h"
#include "ncnn/moe/compat.h"
#include "models/mmconfig.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ncnn {
namespace moe {

class SafetensorsArchive;

enum class VitNorm : uint8_t
{
    Layer = 0,
    Rms = 1
};

enum class VitMlp : uint8_t
{
    GeluTanh = 0,
    SwiGlu = 2,
    GeGlu = 3
};

enum class VitHeadNorm : uint8_t
{
    None = 0,
    QkVNoScale = 1
};

enum class VitQkv : uint8_t
{
    Fused = 0,
    Split = 1
};

enum class VitRes : uint8_t
{
    Pre = 0,
    PrePost = 1
};

enum class VitScale : uint8_t
{
    InvSqrt = 0,
    Unity = 1
};

enum class VitRope : uint8_t
{
    Qwen2D = 1,
    Axial2D = 2
};

// Parameterized ViT block execution descriptor.
struct VitSpec
{
    uint32_t depth;
    uint32_t dim;
    uint32_t nh;
    uint32_t kv_nh;
    uint32_t hd;
    uint32_t inter;
    float eps;
    VitNorm norm;
    VitMlp mlp;
    VitHeadNorm hnorm;
    VitQkv qkv;
    VitRes res;
    VitScale scale;
    VitRope rope;
};

struct VitBlk
{
    TensorData n1_w, n1_b;
    TensorData qkv_w, qkv_b, q_w, k_w, v_w;
    std::vector<float> qn_f32, kn_f32;
    TensorData o_w, o_b, pan_w, pan_b;
    TensorData n2_w, n2_b;
    TensorData fc1_w, fc1_b, gate_w, gate_b, up_w, up_b, fc2_w, fc2_b;
    TensorData pfn_w, pfn_b;
};

struct BmpImg
{
    uint32_t w = 0;
    uint32_t h = 0;
    std::vector<uint8_t> rgb;
};

struct ConformerBlk
{
    TensorData fs_n1, fs_w1, fs_b1, fs_w2, fs_b2, fs_n2;
    TensorData at_n1, at_qw, at_qb, at_kw, at_kb, at_vw, at_vb, at_ow, at_ob, at_n2;
    TensorData lc_n1, lc_sw, lc_sb, lc_cn, lc_ew, lc_eb, lc_n2;
    std::vector<float> lc_dw_f32, lc_db_f32;
    TensorData fe_n1, fe_w1, fe_b1, fe_w2, fe_b2, fe_n2, fnorm;
};

// Shared internal tensor/math helpers across ViT, Audio, and MmEngine.
NCNN_MOE_NODISCARD Result<TensorData> load_mm_req(const SafetensorsArchive& archive, const std::string& name, bool allow_quant = false);
NCNN_MOE_NODISCARD TensorData load_mm_opt(const SafetensorsArchive& archive, const std::string& name);
void unpack_f32(const TensorData& tensor, std::vector<float>& dst);
void mm_linear(const TensorData& w, const TensorData& b, const ActivationBuffer& in, ActivationBuffer& out, uint64_t opt_flags);
NCNN_MOE_NODISCARD ActivationBuffer mm_linear_alloc(const TensorData& w, const TensorData& b, const ActivationBuffer& in, uint64_t opt_flags);
void mm_norm(VitNorm kind, const TensorData& w, const TensorData& b, float eps, const ActivationBuffer& in, ActivationBuffer& out);
// Zero-dependency BMP and WAV codecs.
NCNN_MOE_NODISCARD Result<BmpImg> read_bmp(Span<const uint8_t> data);
NCNN_MOE_NODISCARD Result<std::vector<uint8_t>> write_bmp(uint32_t w, uint32_t h, Span<const uint8_t> rgb);
NCNN_MOE_NODISCARD Result<std::vector<float>> wav_to_mel(Span<const uint8_t> wav, uint32_t mel_bins, uint32_t& frames);

// Little-endian scalar readers shared by the BMP and WAV codecs.
inline uint16_t read_le16(const uint8_t* p) noexcept
{
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_le32(const uint8_t* p) noexcept
{
    return static_cast<uint32_t>(p[0])
           | (static_cast<uint32_t>(p[1]) << 8)
           | (static_cast<uint32_t>(p[2]) << 16)
           | (static_cast<uint32_t>(p[3]) << 24);
}

// Bidirectional ViT core execution.
void build_split_rope(uint32_t gh, uint32_t gw, uint32_t hd, float theta, std::vector<float>& cos_tbl, std::vector<float>& sin_tbl);
void build_gemma4_rope(Span<const int32_t> pos, uint32_t hd, float theta, std::vector<uint8_t>& valid, std::vector<float>& cos_tbl, std::vector<float>& sin_tbl);
NCNN_MOE_NODISCARD Result<void> vit_fwd(const VitSpec& spec,
                                        const std::vector<VitBlk>& blocks,
                                        ActivationBuffer& hidden,
                                        Span<const float> rope_cos,
                                        Span<const float> rope_sin,
                                        Span<const uint8_t> valid_mask,
                                        uint32_t seg_len,
                                        uint64_t opt_flags);

// Lazy-loading multimodal encoder/decoder runtime shared across all model families.
class MmEngine
{
public:
    MmEngine(MmCfg cfg, FilePath root, uint64_t opt_flags = 0);

    // Public BMP and WAV I/O entrypoints.
    NCNN_MOE_NODISCARD Result<VisOut> enc_bmp(Span<const uint8_t> bmp);
    NCNN_MOE_NODISCARD Result<VisOut> enc_bmp_frames(Span<const Span<const uint8_t>> bmps);
    NCNN_MOE_NODISCARD Result<std::vector<uint8_t>> dec_bmp(Span<const int32_t> codes, uint32_t h, uint32_t w);
    NCNN_MOE_NODISCARD Result<AudOut> enc_wav(Span<const uint8_t> wav);

private:
    NCNN_MOE_NODISCARD Result<AudOut> enc_mel(Span<const float> mel, uint32_t frames, uint32_t bins);
    NCNN_MOE_NODISCARD Result<AudOut> enc_mel_locked(Span<const float> mel, uint32_t frames, uint32_t bins);
    NCNN_MOE_NODISCARD Result<VisOut> enc_patches(Span<const float> patches,
                                                  Span<const int32_t> pos,
                                                  uint32_t t,
                                                  uint32_t h,
                                                  uint32_t w);
    NCNN_MOE_NODISCARD Result<VisOut> enc_patches_locked(Span<const float> patches,
                                                         Span<const int32_t> pos,
                                                         uint32_t t,
                                                         uint32_t h,
                                                         uint32_t w);
    NCNN_MOE_NODISCARD Result<std::vector<uint8_t>> dec_bmp_locked(Span<const int32_t> codes, uint32_t h, uint32_t w);
    MmCfg m_cfg;
    FilePath m_root;
    uint64_t m_opt = 0;
    Mutex m_mu;

#if NCNN_MOE_WITH_VISION
    bool m_cb_ready = false;
    bool m_enc_ready = false;
    bool m_dec_ready = false;

    // Vision encoder state.
    TensorData m_patch_w, m_patch_b;
    std::vector<float> m_pos_f32;
    VitSpec m_vit_spec{};
    std::vector<VitBlk> m_vit_blocks;
    TensorData m_post_nw, m_post_nb;
    TensorData m_mfc1_w, m_mfc1_b, m_mfc2_w, m_mfc2_b;
    std::vector<float> m_std_b_f32, m_std_s_f32;
    TensorData m_proj_w;
    TensorData m_qemb_w, m_qemb_b;

    // L24SQ discrete codebook and decoder state.
    std::vector<float> m_cb_f32;
    TensorData m_pq_w, m_pq_b;
    VitSpec m_dec_spec{};
    std::vector<VitBlk> m_dec_blocks;
    TensorData m_dec_nw, m_ffn_w, m_ffn_b, m_cout_w, m_cout_b;
#endif

#if NCNN_MOE_WITH_AUDIO
    // Unpack convolution filters once to keep dtype checks out of the inner loop.
    bool m_aud_ready = false;
    uint32_t m_c0_out = 0, m_c0_k = 0;
    uint32_t m_c1_out = 0, m_c1_k = 0;
    std::vector<float> m_c0_w, m_c0_b, m_n0_w, m_n0_b;
    std::vector<float> m_c1_w, m_c1_b, m_n1_w, m_n1_b;
    TensorData m_aud_in_w, m_aud_in_b;
    std::vector<ConformerBlk> m_conformer;
    TensorData m_aud_out_w, m_aud_out_b;
#endif

    NCNN_MOE_NODISCARD Result<void> load_cb(const SafetensorsArchive& archive);
    NCNN_MOE_NODISCARD Result<void> load_vis_enc();
    NCNN_MOE_NODISCARD Result<void> load_vis_dec();
    NCNN_MOE_NODISCARD Result<void> load_aud();

    NCNN_MOE_NODISCARD Result<void> load_l24sq_enc(const SafetensorsArchive& archive);
    NCNN_MOE_NODISCARD Result<void> load_qwen_enc(const SafetensorsArchive& archive);
    NCNN_MOE_NODISCARD Result<void> load_gemma4_enc(const SafetensorsArchive& archive);
    NCNN_MOE_NODISCARD Result<void> load_deepseek_enc(const SafetensorsArchive& archive);
    NCNN_MOE_NODISCARD Result<void> load_l24sq_blocks(const SafetensorsArchive& archive,
                                                      const std::string& prefix,
                                                      std::vector<VitBlk>& blocks);

    NCNN_MOE_NODISCARD Result<VisOut> enc_qwen(Span<const float> patches, uint32_t t, uint32_t h, uint32_t w);
    NCNN_MOE_NODISCARD Result<VisOut> enc_gemma4(Span<const float> pixels, Span<const int32_t> pos, uint32_t h, uint32_t w);
    NCNN_MOE_NODISCARD Result<VisOut> enc_deepseek(Span<const float> patches, uint32_t h, uint32_t w);
    NCNN_MOE_NODISCARD Result<VisOut> enc_l24sq(Span<const float> chw, uint32_t h, uint32_t w);

    NCNN_MOE_NODISCARD Result<VisOut> enc_bmp_qwen(const std::vector<BmpImg>& images);
    NCNN_MOE_NODISCARD Result<VisOut> enc_bmp_gemma4(const std::vector<BmpImg>& images);
    NCNN_MOE_NODISCARD Result<VisOut> enc_bmp_deepseek(const std::vector<BmpImg>& images);
    NCNN_MOE_NODISCARD Result<VisOut> enc_bmp_l24sq(const std::vector<BmpImg>& images);
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MULTIMODAL_MM_H
