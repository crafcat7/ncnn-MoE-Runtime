#ifndef NCNN_MOE_MODEL_H
#define NCNN_MOE_MODEL_H

#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/multimodal.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ncnn {
namespace moe {

struct CompiledModel;

// Virtual visual-token range exposed by a multimodal tokenizer.
struct VisionTokens
{
    uint32_t start = 0;
    uint32_t count = 0;

    [[nodiscard]] bool enabled() const noexcept
    {
        return count != 0;
    }
};

class Model
{
public:
    [[nodiscard]] const MoeModelDescriptor& descriptor() const noexcept;
    [[nodiscard]] HybridMode hybrid_mode() const noexcept;
    [[nodiscard]] uint32_t vulkan_device_index() const noexcept;
    [[nodiscard]] const std::vector<uint32_t>& vulkan_device_indices() const noexcept;

    // Format a UTF-8 JSON array of text messages with the model's chat template.
    // Invalid UTF-8 is rejected; callers handle console or locale conversion.
    // Tokenizer assets are loaded once with the model. An empty stop list
    // means native text handling is unavailable; token-ID execution still works.
    // reasoning_effort applies to Qwen4-family chat encodings only.
    [[nodiscard]] Result<std::vector<int32_t>> encode(std::string_view messages,
                                                      bool enable_thinking = true,
                                                      std::string_view reasoning_effort = {},
                                                      bool preserve_thinking = true) const;
    // Encode plain text with the model tokenizer, without chat framing.
    [[nodiscard]] Result<std::vector<int32_t>> encode_text(std::string_view text) const;
    // Each text stream owns its pending UTF-8 bytes. Pass -1 and final=true
    // to flush an incomplete final character without appending another token.
    [[nodiscard]] Result<std::string> decode(int32_t token_id, std::string& pending, bool final = false) const;
    [[nodiscard]] const std::vector<int32_t>& stop_tokens() const noexcept;
    [[nodiscard]] bool plain_chat() const noexcept;
    // Virtual visual tokens; count is zero when the model has no vision
    // vocabulary.
    [[nodiscard]] VisionTokens vision_tokens() const noexcept;
    // Returns multimodal capability metadata.
    [[nodiscard]] const MmInfo& mm_info() const noexcept;
    // Encodes an uncompressed 24/32-bit BMP image.
    [[nodiscard]] Result<VisOut> encode_bmp(std::span<const uint8_t> bmp) const;
    // Encodes a sequence of uncompressed 24/32-bit BMP video frames.
    [[nodiscard]] Result<VisOut> encode_bmp_frames(std::span<const std::span<const uint8_t>> bmps) const;
    // Decodes discrete visual codes into a 24-bit BMP image buffer.
    [[nodiscard]] Result<std::vector<uint8_t>> decode_bmp(std::span<const int32_t> codes, uint32_t h, uint32_t w) const;
    // Encodes an uncompressed 16-bit PCM WAV audio clip.
    [[nodiscard]] Result<AudOut> encode_wav(std::span<const uint8_t> wav) const;

private:
    explicit Model(std::shared_ptr<const CompiledModel> _compiled);

    std::shared_ptr<const CompiledModel> compiled;

    friend class Runtime;
    friend const CompiledModel& model_compiled(const Model& model) noexcept;
};

using ModelPtr = std::shared_ptr<Model>;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODEL_H
