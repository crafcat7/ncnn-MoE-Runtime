#ifndef NCNN_MOE_MODEL_H
#define NCNN_MOE_MODEL_H

#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/multimodal.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ncnn {
namespace moe {

struct CompiledModel;
class ModelPrivate;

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

// Holds a compiled MoE model, shared weights, and tokenizer/multimodal assets.
class Model
{
public:
    // Constructs an empty unloaded model.
    Model();

    // Releases model references and destroys internal state.
    ~Model();

    // Returns true if no compiled model is loaded.
    bool empty() const;

    // Releases the compiled model and shared caches.
    void clear();

    // Encodes plain UTF-8 text into out_tokens without chat framing.
    // Returns NCNN_MOE_OK on success, or a negative NCNN_MOE_ERR_* code on failure.
    int encode_text(const char* text, size_t text_len, std::vector<int32_t>* out_tokens) const;

    // Returns the parsed model architecture descriptor.
    [[nodiscard]] const MoeModelDescriptor& descriptor() const noexcept;

    // Returns the active hybrid CPU/Vulkan execution mode.
    [[nodiscard]] HybridMode hybrid_mode() const noexcept;

    // Returns the primary Vulkan device index.
    [[nodiscard]] uint32_t vulkan_device_index() const noexcept;

    // Returns all Vulkan device indices configured for this model.
    [[nodiscard]] const std::vector<uint32_t>& vulkan_device_indices() const noexcept;

    // Formats a UTF-8 JSON array of text messages with the model chat template.
    [[nodiscard]] Result<std::vector<int32_t>> encode(std::string_view messages,
                                                      bool enable_thinking = true,
                                                      std::string_view reasoning_effort = {},
                                                      bool preserve_thinking = true) const;

    // Encodes plain text with the model tokenizer without chat framing.
    [[nodiscard]] Result<std::vector<int32_t>> encode_text(std::string_view text) const;

    // Decodes one token ID with caller-owned pending UTF-8 state.
    [[nodiscard]] Result<std::string> decode(int32_t token_id, std::string& pending, bool final = false) const;

    // Returns token IDs that terminate generation.
    [[nodiscard]] const std::vector<int32_t>& stop_tokens() const noexcept;

    // Returns true when chat formatting uses plain text fallback.
    [[nodiscard]] bool plain_chat() const noexcept;

    // Returns the virtual visual-token range for multimodal prompts.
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
    Model(const Model&);
    Model& operator=(const Model&);

    ModelPrivate* const d;

    friend class Runtime;
    friend const CompiledModel& model_compiled(const Model& model) noexcept;
};

using ModelPtr = std::shared_ptr<Model>;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODEL_H
