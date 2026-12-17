#ifndef NCNN_MOE_MULTIMODAL_H
#define NCNN_MOE_MULTIMODAL_H

#include "ncnn/moe/platform.h"
#include <cstdint>
#include <vector>

#define NCNN_MOE_MOD_IMAGE_BIT 0
#define NCNN_MOE_MOD_VIDEO_BIT 1
#define NCNN_MOE_MOD_AUDIO_BIT 2

namespace ncnn {
namespace moe {

// Bitmask flags for multimodal input/output capabilities.
enum MmModFlag : uint32_t
{
    MmModImage = UINT32_C(1) << NCNN_MOE_MOD_IMAGE_BIT,
    MmModVideo = UINT32_C(1) << NCNN_MOE_MOD_VIDEO_BIT,
    MmModAudio = UINT32_C(1) << NCNN_MOE_MOD_AUDIO_BIT
};

// Encoding mode used for visual inputs and outputs.
enum class VisMode : uint8_t
{
    None = 0,
    Continuous = 1,
    Discrete = 2
};

// Public summary of a model's multimodal capabilities.
struct MmInfo
{
    MmInfo()
        : in_mods(0),
          out_mods(0),
          vis_mode(VisMode::None),
          patch(16),
          mel_bins(128),
          uses_mrope(false),
          text_first(false)
    {
    }

    uint32_t in_mods;
    uint32_t out_mods;
    VisMode vis_mode;
    uint32_t patch;
    uint32_t mel_bins;
    bool uses_mrope;
    bool text_first;

    NCNN_MOE_NODISCARD bool enabled() const noexcept
    {
        return in_mods != 0 || out_mods != 0;
    }
};

// Opaque internal configuration parsed by model adapters.
struct MmCfg;

// Encoded visual output containing continuous embeddings or discrete codes.
struct VisOut
{
    VisOut()
        : n_tok(0),
          t(1),
          h(0),
          w(0)
    {
    }

    std::vector<float> emb;
    std::vector<int32_t> codes;
    uint32_t n_tok;
    uint32_t t;
    uint32_t h;
    uint32_t w;
};

// Encoded audio output containing projected Conformer feature frames.
struct AudOut
{
    AudOut()
        : n_tok(0)
    {
    }

    std::vector<float> emb;
    uint32_t n_tok;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MULTIMODAL_H
