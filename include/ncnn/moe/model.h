#ifndef NCNN_MOE_MODEL_H
#define NCNN_MOE_MODEL_H

#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/multimodal.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"
#include "ncnn/moe/compat.h"

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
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

    NCNN_MOE_NODISCARD bool enabled() const noexcept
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
    NCNN_MOE_NODISCARD const MoeModelDescriptor& descriptor() const noexcept;

    // Returns the active hybrid CPU/Vulkan execution mode.
    NCNN_MOE_NODISCARD HybridMode hybrid_mode() const noexcept;

    // Returns the primary Vulkan device index.
    NCNN_MOE_NODISCARD uint32_t vulkan_device_index() const noexcept;

    // Returns all Vulkan device indices configured for this model.
    NCNN_MOE_NODISCARD const std::vector<uint32_t>& vulkan_device_indices() const noexcept;

    // Formats a UTF-8 JSON array of text messages with the model chat template.
    NCNN_MOE_NODISCARD Result<std::vector<int32_t>> encode(StringView messages,
                                                           bool enable_thinking = true,
                                                           StringView reasoning_effort = {},
                                                           bool preserve_thinking = true) const;

    // Encodes plain text with the model tokenizer without chat framing.
    NCNN_MOE_NODISCARD Result<std::vector<int32_t>> encode_text(StringView text) const;

    // Decodes one token ID with caller-owned pending UTF-8 state.
    NCNN_MOE_NODISCARD Result<std::string> decode(int32_t token_id, std::string& pending, bool final = false) const;

    // Returns token IDs that terminate generation.
    NCNN_MOE_NODISCARD const std::vector<int32_t>& stop_tokens() const noexcept;

    // Returns true when chat formatting uses plain text fallback.
    NCNN_MOE_NODISCARD bool plain_chat() const noexcept;

    // Returns the virtual visual-token range for multimodal prompts.
    NCNN_MOE_NODISCARD VisionTokens vision_tokens() const noexcept;

    // Returns multimodal capability metadata.
    NCNN_MOE_NODISCARD const MmInfo& mm_info() const noexcept;

    // Encodes an uncompressed 24/32-bit BMP image.
    NCNN_MOE_NODISCARD Result<VisOut> encode_bmp(Span<const uint8_t> bmp) const;

    // Encodes a sequence of uncompressed 24/32-bit BMP video frames.
    NCNN_MOE_NODISCARD Result<VisOut> encode_bmp_frames(Span<const Span<const uint8_t>> bmps) const;

    // Decodes discrete visual codes into a 24-bit BMP image buffer.
    NCNN_MOE_NODISCARD Result<std::vector<uint8_t>> decode_bmp(Span<const int32_t> codes, uint32_t h, uint32_t w) const;

    // Encodes an uncompressed 16-bit PCM WAV audio clip.
    NCNN_MOE_NODISCARD Result<AudOut> encode_wav(Span<const uint8_t> wav) const;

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
