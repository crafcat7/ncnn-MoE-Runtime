#ifndef NCNN_MOE_MODEL_H
#define NCNN_MOE_MODEL_H

#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/multimodal.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/types.h"

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

namespace ncnn {
namespace moe {

struct CompiledModel;
class ModelPrivate;

// virtual visual-token range exposed by multimodal tokenizer
struct VisionTokens
{
    VisionTokens()
        : start(0), count(0)
    {
    }

    VisionTokens(uint32_t _start, uint32_t _count)
        : start(_start), count(_count)
    {
    }

    uint32_t start;
    uint32_t count;

    bool enabled() const
    {
        return count != 0;
    }
};

// compiled model, shared weights, and tokenizer/multimodal assets
class Model
{
public:
    // empty init
    Model();
    // clear and destroy
    ~Model();

    bool empty() const;

    // unload model weights and caches
    void clear();

    // return last error string, or empty string if none
    const char* last_error() const;

    const MoeModelDescriptor& descriptor() const;

    HybridMode hybrid_mode() const;

    uint32_t vulkan_device_index() const;

    const std::vector<uint32_t>& vulkan_device_indices() const;

    const std::vector<int32_t>& stop_tokens() const;

    bool plain_chat() const;

    VisionTokens vision_tokens() const;

    // Reports the checkpoint's modalities independently of the linked encoders.
    const MmInfo& mm_info() const;

    // encode plain UTF-8 text without chat framing
    // return 0 if success
    int encode_text(const char* text, size_t text_len, std::vector<int32_t>* out_tokens) const;

    // encode UTF-8 JSON message array with chat template
    // return 0 if success
    int encode_chat(const char* messages,
                    size_t messages_len,
                    std::vector<int32_t>* out_tokens,
                    bool enable_thinking = true,
                    const char* reasoning_effort = 0,
                    bool preserve_thinking = true) const;

    // decode one token id with caller-owned pending UTF-8 state
    // return 0 if success
    int decode_token(int32_t token_id, std::string* pending, std::string* out_text, bool final = false) const;

    // The media methods below require ncnn::moe_embeddings or ncnn::moe.
    // Encodes an uncompressed 24-bit or 32-bit BMP image.
    int encode_bmp(const uint8_t* bmp_data, size_t bmp_size, VisOut* out) const;

    // Encodes a sequence of uncompressed 24-bit or 32-bit BMP frames.
    int encode_bmp_frames(const uint8_t* const* frames, const size_t* frame_sizes, size_t frame_count, VisOut* out) const;

    // Decodes discrete visual codes into a 24-bit BMP buffer.
    int decode_bmp(const int32_t* codes, size_t code_count, uint32_t h, uint32_t w, std::vector<uint8_t>* out_bmp) const;

    // Encodes uncompressed 16-bit PCM WAV audio.
    int encode_wav(const uint8_t* wav_data, size_t wav_size, AudOut* out) const;

private:
    Model(const Model&);
    Model& operator=(const Model&);

    ModelPrivate* const d;

    friend class Runtime;
    friend const CompiledModel& model_compiled(const Model& model) noexcept;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODEL_H
