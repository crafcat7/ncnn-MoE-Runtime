#ifndef NCNN_MOE_MODELS_TOKENIZER_H
#define NCNN_MOE_MODELS_TOKENIZER_H

#include "ncnn/moe/compat.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

class GgufArchive;

class Tokenizer final
{
public:
    Tokenizer();
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    bool load(const std::string& model_directory, size_t vocabulary_size = 0, const GgufArchive* gguf = nullptr);

    std::vector<int32_t> encode(StringView text) const;
    std::vector<int32_t> encode_chat(StringView messages_json,
                                     bool enable_thinking,
                                     StringView reasoning_effort = {},
                                     bool preserve_thinking = true) const;
    std::string decode(int32_t id, std::string& pending, bool final = false) const;
    const std::vector<int32_t>& stop_tokens() const noexcept
    {
        return stops;
    }
    bool plain_chat() const noexcept
    {
        return plain;
    }
    uint32_t vision_start_token() const noexcept
    {
        return vision_start_id;
    }
    uint32_t vision_token_count() const noexcept
    {
        return vision_count;
    }

private:
    Tokenizer(const Tokenizer&);
    Tokenizer& operator=(const Tokenizer&);

    struct EncodeScratch;

    enum : uint8_t
    {
        Present = 1,
        Special = 2,
        Visible = 4
    };

    struct Entry
    {
        uint32_t offset = 0;
        uint32_t length = 0;
        uint8_t flags = 0;
    };
    static_assert(sizeof(Entry) == 12, "token index layout changed");

    struct Merge
    {
        uint32_t rank;
        uint32_t id;
    };

    struct AddedTokenNode
    {
        std::vector<std::pair<uint8_t, uint32_t>> edges;
        uint32_t token_id = 0;
        bool terminal = false;
    };

    // Appends one added-token spelling to the matcher trie. Returns false when
    // the node budget is exceeded or the spelling already maps to another id.
    static bool add_added_token(std::vector<AddedTokenNode>& trie, StringView content, uint32_t id);

    enum class Family : uint8_t
    {
        None,
        GptOss,
        DeepSeekV4,
        Qwen3,
        Qwen36,
        Qwen38,
        Qwen4,
        Phi,
        Gemma4,
        Ling,
        NemotronH
    };

    bool load_impl(const std::string& model_directory, const std::string& asset_directory, size_t vocabulary_size);
    bool load_qwen4(const std::string& model_directory, size_t vocabulary_size);
    bool load_phi(StringView tokenizer, StringView config, StringView model_config,
                  size_t vocabulary_size);
    bool load_gemma4(StringView tokenizer, StringView config, StringView model_config,
                     size_t vocabulary_size);
    bool load_sentencepiece(StringView tokenizer, StringView config, StringView model_config,
                            size_t vocabulary_size, Family target_family);
    bool load_gguf_impl(const GgufArchive& archive, size_t vocabulary_size);
    void encode_impl(StringView text,
                     bool use_added,
                     EncodeScratch& scratch,
                     std::vector<int32_t>& ids) const;
    void bpe(StringView raw, std::vector<int32_t>& ids, EncodeScratch& scratch) const;

    std::vector<Entry> index;
    std::vector<uint8_t> bytes;
    std::unordered_map<uint64_t, Merge> merges;
    std::unordered_map<std::string, uint32_t> raw_piece_ids;
    std::vector<AddedTokenNode> added_token_trie;
    std::vector<int32_t> stops;
    std::array<int32_t, 256> byte_ids{};
    std::vector<uint8_t> rstrip;
    std::unordered_map<uint32_t, uint32_t> char_ids;
    Family family = Family::None;
    bool ignore_merges = false;
    bool tiktoken_bpe = false;
    bool merge_leading_system_messages = false;
    bool plain = false;
    // Gemma4 12B/26B/31B open the model turn with an empty thought channel when
    // thinking is disabled; E2B/E4B do not.
    bool gemma4_empty_thought_channel = false;
    std::string vision_prefix;
    std::string vision_suffix;
    uint32_t vision_start_id = 0;
    uint32_t vision_count = 0;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODELS_TOKENIZER_H
