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
    uint32_t in_mods = 0;
    uint32_t out_mods = 0;
    VisMode vis_mode = VisMode::None;
    uint32_t patch = 16;
    uint32_t mel_bins = 128;
    bool uses_mrope = false;
    bool text_first = false;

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
    std::vector<float> emb;
    std::vector<int32_t> codes;
    uint32_t n_tok = 0;
    uint32_t t = 1;
    uint32_t h = 0;
    uint32_t w = 0;
};

// Encoded audio output containing projected Conformer feature frames.
struct AudOut
{
    std::vector<float> emb;
    uint32_t n_tok = 0;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MULTIMODAL_H
