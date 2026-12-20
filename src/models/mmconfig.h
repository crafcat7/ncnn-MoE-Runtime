#ifndef NCNN_MOE_MODELS_MMCONFIG_H
#define NCNN_MOE_MODELS_MMCONFIG_H

#include "ncnn/moe/multimodal.h"

namespace ncnn {
namespace moe {

// Vision encoder architecture variants.
enum class VisArch : uint8_t
{
    None = 0,
    Qwen = 1,
    Gemma4 = 2,
    DeepSeek = 3,
    L24sq = 4
};

// Audio encoder architecture variants.
enum class AudArch : uint8_t
{
    None = 0,
    Gemma4 = 1
};

// Vision encoder parameters parsed from checkpoint config.
struct VitCfg
{
    VisArch arch = VisArch::None;
    uint32_t depth = 0;
    uint32_t dim = 0;
    uint32_t nh = 0;
    uint32_t kv_nh = 0;
    uint32_t hd = 0;
    uint32_t inter = 0;
    uint32_t patch = 16;
    uint32_t tp = 1;
    uint32_t merge = 1;
    uint32_t out_dim = 0;
    uint32_t pos_sz = 0;
    uint32_t max_tok = 0;
    float eps = 1e-6f;
    float theta = 10000.0f;

    // Discrete codebook / decoder parameters (L24SQ-ViT).
    uint32_t cb_sz = 0;
    uint32_t cb_dim = 0;
    bool cb_l2 = true;
    bool use_ffn = false;
    bool zero_mean = true;
    float cmin = -1.0f;
    float cmax = 1.0f;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return arch != VisArch::None && dim != 0 && depth != 0;
    }

    NCNN_MOE_NODISCARD uint32_t patch_cols() const noexcept
    {
        return 3 * tp * patch * patch;
    }
};

// Audio encoder parameters parsed from checkpoint config.
struct AudCfg
{
    AudArch arch = AudArch::None;
    uint32_t depth = 0;
    uint32_t dim = 0;
    uint32_t nh = 0;
    uint32_t inter = 0;
    uint32_t mel_bins = 128;
    uint32_t conv_k = 5;
    uint32_t out_dim = 0;
    uint32_t lctx = 0;
    uint32_t rctx = 0;
    float eps = 1e-6f;
    float logit_cap = 50.0f;
    float res_w = 0.5f;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return arch != AudArch::None && dim != 0 && depth != 0;
    }
};

// Internal multimodal descriptor built by model adapters.
struct MmCfg
{
    uint32_t in_mods = 0;
    uint32_t out_mods = 0;
    VisMode vis_mode = VisMode::None;
    VitCfg vit;
    AudCfg aud;

    int32_t vis_start = -1;
    int32_t vis_end = -1;
    int32_t img_tok = -1;
    int32_t vid_tok = -1;
    int32_t aud_start = -1;
    int32_t aud_end = -1;
    int32_t aud_tok = -1;
    int32_t vis_row = -1;
    uint32_t disc_start = 0;
    uint32_t disc_count = 0;

    bool uses_mrope = false;
    bool text_first = false;
    bool vid_frames = false;

    uint32_t min_px = 65536;
    uint32_t max_px = 16777216;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return in_mods != 0 || out_mods != 0;
    }

    NCNN_MOE_NODISCARD MmInfo to_info() const noexcept
    {
        MmInfo info;
        info.in_mods = in_mods;
        info.out_mods = out_mods;
        info.vis_mode = vis_mode;
        info.patch = vit.patch;
        info.mel_bins = aud.mel_bins;
        info.uses_mrope = uses_mrope;
        info.text_first = text_first;
        return info;
    }
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELS_MMCONFIG_H
