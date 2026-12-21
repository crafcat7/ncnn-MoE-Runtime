#include "modeladapter.h"

#include "ggufmodel.h"
#include "json.h"
#include "kernels/int4.h"
#include "kernels/qnk.h"
#include "mmconfig.h"
#include "modeladapter_deepseekv4.h"
#include "modeladapter_gemma4.h"
#include "modeladapter_gptoss.h"
#include "modeladapter_ling.h"
#include "modeladapter_nemotronh.h"
#include "modeladapter_phimoe.h"
#include "modeladapter_qwen3.h"
#include "modeladapter_qwen3_5.h"
#include "modeladapter_qwen4exp.h"
#include "safetensors.h"
#include "storage/weightstore.h"
#include "tensornames.h"
#include "tokenizer.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <utility>

namespace ncnn {
namespace moe {

static Result<std::string> read_text_file(const FilePath& path)
{
    std::ifstream stream = fs_open_ifstream(path, std::ios::binary);
    if (!stream)
        return Error{ErrorCode::IoError, "cannot open manifest: " + path.string()};

    std::ostringstream contents;
    contents << stream.rdbuf();
    if (!stream.good() && !stream.eof())
        return Error{ErrorCode::IoError, "cannot read manifest: " + path.string()};
    return contents.str();
}

static Result<std::shared_ptr<const SafetensorsArchive>> open_index(const ModelPackage& package, ModelInput* input)
{
    if (input && input->index)
        return input->index;

    auto opened = input && input->gguf
                      ? SafetensorsArchive::from_gguf(*input->gguf)
                      : SafetensorsArchive::open(package.weights_path.empty() ? package.root : package.weights_path,
                                                 package.manifest.raw_json);
    if (!opened)
        return opened.error();
    std::shared_ptr<const SafetensorsArchive> index = std::make_shared<SafetensorsArchive>(std::move(opened).value());
    if (input)
        input->index = index;
    return index;
}

Result<std::shared_ptr<const SafetensorsArchive>> BuiltinAdapter::open_weights(const ModelPackage& package) const
{
    return open_index(package, input);
}

static VisArch model_mmproj_arch(StringView model_type) noexcept
{
    if (model_type == "qwen3_5" || model_type == "qwen3_5_moe"
        || model_type == "qwen4_exp" || model_type == "qwen4_moe")
        return VisArch::Qwen;
    if (model_type == "deepseek_v4")
        return VisArch::DeepSeek;
    return VisArch::None;
}

static Result<void> attach_mmproj(ModelInput& input,
                                  MoeModelDescriptor& desc,
                                  const FilePath& model_path,
                                  const FilePath& ext_mm)
{
    const VisArch arch = model_mmproj_arch(desc.model_type);
    if (arch == VisArch::None)
    {
        if (!ext_mm.empty())
            return Error{ErrorCode::UnsupportedModel, "model does not support mmproj: " + desc.model_type};
        return {};
    }

    FilePath mm;
    if (!ext_mm.empty())
    {
        if (!fs_absolute(ext_mm, &mm) || mm.empty() || (!fs_is_regular_file(mm) && !fs_is_directory(mm)))
            return Error{ErrorCode::IoError, "cannot resolve mmproj path: " + ext_mm.string()};
    }
    else if (input.gguf && !desc.mm_cfg)
    {
        auto found = discover_mmproj_gguf(model_path);
        if (found)
            mm = std::move(*found);
    }
    if (mm.empty())
        return {};

    if (fs_is_regular_file(mm) && has_gguf_source(mm))
    {
        auto ar = GgufArchive::open(mm);
        if (!ar)
            return ar.error();
        auto cfg = gguf_mmproj_config(ar.value(), arch, desc.hidden_size, input.package.manifest.raw_json);
        if (!cfg)
            return cfg.error();
        MmCfg c = std::move(cfg).value();
        if (desc.mm_cfg)
        {
            if (c.img_tok < 0) c.img_tok = desc.mm_cfg->img_tok;
            if (c.vid_tok < 0) c.vid_tok = desc.mm_cfg->vid_tok;
            if (c.vis_start < 0) c.vis_start = desc.mm_cfg->vis_start;
            if (c.vis_end < 0) c.vis_end = desc.mm_cfg->vis_end;
        }
        desc.mm_info = c.to_info();
        desc.mm_cfg = std::make_shared<MmCfg>(std::move(c));
        input.mmproj_path = std::move(mm);
        return {};
    }

    const FilePath cp = fs_is_directory(mm) ? mm / "config.json" : mm;
    if (!fs_is_regular_file(cp))
        return Error{ErrorCode::InvalidArgument, "mmproj directory requires config.json: " + mm.string()};
    auto json = read_text_file(cp);
    if (!json)
        return json.error();
    const bool had = desc.mm_cfg != nullptr;
    auto st = arch == VisArch::DeepSeek
                  ? parse_deepseek_vision_config(json.value(), desc)
                  : parse_qwen_vision_config(json.value(), desc, "mmproj ");
    if (!st)
        return st.error();
    if (!desc.mm_cfg || (!had && !desc.mm_cfg->vit.enabled()))
        return Error{ErrorCode::InvalidModel, "mmproj config.json has no vision_config: " + cp.string()};
    input.mmproj_path = fs_is_directory(mm) ? mm : mm.parent_path();
    return {};
}

Result<MoeModelDescriptor> ModelInput::open(const FilePath& model_path,
                                            const std::vector<ModelAdapter*>& adapters,
                                            bool use_builtin,
                                            const FilePath& mmproj)
{
    if (model_path.empty())
        return Error{ErrorCode::InvalidArgument, "model path cannot be empty"};

    FilePath path;
    if (!fs_absolute(model_path, &path) || path.empty())
        return Error{ErrorCode::IoError, "cannot resolve model path: " + model_path.string()};

    const bool directory = fs_is_directory(path);
    package.root = directory ? path : path.parent_path();
    if (has_gguf_source(path))
    {
        auto source = GgufArchive::open(path);
        if (!source)
            return source.error();
        gguf = std::make_shared<GgufArchive>(std::move(source).value());
        auto manifest = gguf_model_manifest(*gguf);
        if (!manifest)
            return manifest.error();
        package.manifest.raw_json = std::move(manifest).value();
        package.weights_path = path;
    }
    else
    {
        const FilePath config = directory ? path / "config.json" : path;
        if (directory && !fs_is_regular_file(config))
        {
            return Error{ErrorCode::InvalidArgument,
                         "no config.json or GGUF model files found directly in model directory: " + path.string()
                             + "; subdirectories are not searched; select the directory containing model files or a GGUF file"};
        }
        auto manifest = read_text_file(config);
        if (!manifest)
            return manifest.error();
        package.manifest.raw_json = std::move(manifest).value();
    }
    auto type = read_manifest_string(package.manifest.raw_json, "model_type");
    if (!type)
        return type.error();
    package.manifest.model_type = std::move(type).value();

    Result<MoeModelDescriptor> parsed = Error{ErrorCode::UnsupportedModel, "no adapter registered for model_type: " + package.manifest.model_type};
    if (use_builtin)
    {
        BuiltinAdapter* selected = nullptr;
        if (GptOssModelAdapter().can_load(package.manifest))
            selected = new GptOssModelAdapter();
        else if (DeepSeekV4ModelAdapter().can_load(package.manifest))
            selected = new DeepSeekV4ModelAdapter();
        else if (Gemma4ModelAdapter().can_load(package.manifest))
            selected = new Gemma4ModelAdapter();
        else if (Qwen3Adapter().can_load(package.manifest))
            selected = new Qwen3Adapter();
        else if (Qwen3_5MoeModelAdapter().can_load(package.manifest))
            selected = new Qwen3_5MoeModelAdapter();
        else if (Qwen4ExpModelAdapter().can_load(package.manifest))
            selected = new Qwen4ExpModelAdapter();
        else if (PhiMoeModelAdapter().can_load(package.manifest))
            selected = new PhiMoeModelAdapter();
        else if (LingModelAdapter().can_load(package.manifest))
            selected = new LingModelAdapter();
        else if (NemotronHModelAdapter().can_load(package.manifest))
            selected = new NemotronHModelAdapter();
        if (selected)
        {
            builtin.reset(selected);
            selected->input = this;
            adapter = selected;
            parsed = adapter->parse_model(package);
        }
    }
    if (!adapter)
    {
        for (const auto* candidate : adapters)
        {
            if (candidate && candidate->can_load(package.manifest))
            {
                adapter = candidate;
                parsed = adapter->parse_model(package);
                break;
            }
        }
    }
    if (!parsed)
        return parsed;
    auto mm_st = attach_mmproj(*this, parsed.value(), path, mmproj);
    if (!mm_st)
        return mm_st.error();
    return parsed;
}

Result<bool> ModelInput::native_weights(const MoeModelDescriptor& descriptor, bool packed, bool check_experts)
{
    if (gguf || (!packed && !check_experts))
        return gguf != nullptr;

    // A custom adapter can supply weights without a checkpoint archive.
    auto archive = open_index(package, this);
    if (!archive)
        return false;
    if (check_experts
        && (std::any_of(descriptor.layers.begin(), descriptor.layers.end(), [](const LayerDescriptor& layer) {
                return layer.moe.expert_count != 0 && layer.moe.expert_weight_dtype == DType::Int4;
            })
            || archive.value()->has_int4_experts()))
    {
        return Error{ErrorCode::UnsupportedModel,
                     "on-demand expert storage requires an explicitly file-backed Expert encoding"};
    }
    return packed && archive.value()->has_native_quantized_tensors();
}

Result<WeightMapping> ModelInput::map(MoeModelDescriptor& descriptor, std::vector<MappedExpert>* experts)
{
    if (experts)
        experts->clear();
    package.flags = ModelPackageDeferMxfp4Experts;
    auto mapped = adapter->map_weights(package, descriptor);
    package.flags = 0;
    if (!mapped || descriptor.layers.empty())
        return mapped;

    WeightMapping& weights = mapped.value();
    const size_t layers = descriptor.layers.size();
    const size_t rows = layers + descriptor.speculative_layer_count;
    const size_t stride = descriptor.expert_count;
    // Only routed layers need slots. Bound the index by the actual mapping.
    if (experts && stride && rows >= layers)
    {
        size_t count = descriptor.layers.back().moe.expert_count ? descriptor.speculative_layer_count : 0;
        for (const LayerDescriptor& layer : descriptor.layers)
            count += layer.moe.expert_count != 0;
        if (count <= weights.size() / stride)
            experts->resize(count * stride);
    }

    Span<MappedExpert> slots;
    if (experts)
        slots = *experts;
    std::string name;
    for (size_t index = 0; index < rows; ++index)
    {
        const bool draft = index >= layers;
        MoeDescriptor& moe = descriptor.layers[draft ? layers - 1 : index].moe;
        if (!moe.expert_count || (draft && !has_flag(moe.flags, MoeDescriptorFileBackedExperts)))
            continue;

        name.clear();
        name += draft ? speculative_layer_prefix(static_cast<uint32_t>(index - layers)) : layer_prefix(static_cast<uint32_t>(index));
        name += "experts.";
        const size_t base = name.size();
        MappedExpert* row = !draft && slots.size() >= moe.expert_count && stride == moe.expert_count ? slots.data() : nullptr;
        slots = slots.subspan(stride);
        bool managed = true;
        for (uint32_t id = 0; id < moe.expert_count; ++id)
        {
            name.resize(base);
            name.append(std::to_string(id)).append(".");
            const size_t length = name.size();
            const auto find = [&](const char* suffix) {
                name.resize(length);
                return weights.find(name.append(suffix));
            };

            // A fused draft may be materialized independently of the target.
            const bool known = !draft && adapter == builtin.get();
            const bool split = moe.layout == ExpertLayout::GateUpDown || moe.layout == ExpertLayout::UpDown;
            const auto packed = known && split ? weights.end() : find("gate_up.weight");
            if (draft && packed != weights.end())
            {
                managed = true;
                break;
            }
            if (!managed)
                continue;

            MappedExpert local;
            MappedExpert& slot = row ? row[id] : local;
            slot.down = find("down.weight");
            slot.first = packed;
            ExpertLayout layout = moe.layout == ExpertLayout::InterleavedGateUpDown
                                      ? ExpertLayout::InterleavedGateUpDown
                                      : ExpertLayout::PackedGateUpDown;
            if (packed == weights.end())
            {
                slot.up = find("up.weight");
                slot.first = known && moe.layout == ExpertLayout::UpDown ? weights.end() : find("gate.weight");
                layout = slot.first == weights.end() ? ExpertLayout::UpDown : ExpertLayout::GateUpDown;
                if (layout == ExpertLayout::UpDown)
                    slot.first = slot.up;
            }

            managed = slot.down != weights.end() && slot.first != weights.end();
            if (managed && layout == ExpertLayout::GateUpDown)
            {
                const TensorData& gate = slot.first->second;
                managed = slot.up != weights.end() && is_qnk_dtype(gate.dtype) && gate.mxfp4_file_storage
                          && check_qnk_expert(gate, slot.up->second, slot.down->second);
            }
            else if (managed)
                managed = is_file_expert_pair(slot.first->second, slot.down->second, layout);
            if (!managed && !draft)
                break;
            slot.ready = managed && layout == moe.layout;
            if (slot.ready && layout == ExpertLayout::GateUpDown)
            {
                slot.joined = has_flag(moe.flags, MoeDescriptorProjectionBias) ? 2 : 1;
                slot.own_files = adapter == builtin.get();
            }
        }
        if (managed)
            moe.flags |= MoeDescriptorFileBackedExperts;
        else
            moe.flags &= ~MoeDescriptorFileBackedExperts;
    }
    return mapped;
}

Result<void> ModelInput::materialize(WeightMapping& weights, const MoeModelDescriptor& descriptor)
{
    // Avoid prefaulting a partial model when any matrix needs an adapter transform.
    const bool direct = std::all_of(weights.begin(), weights.end(), [&](const WeightMapping::value_type& entry) {
        const TensorData& tensor = entry.second;
        const auto& file = tensor.mxfp4_file_storage;
        return !file || is_qnk_dtype(tensor.dtype)
               || (builtin && tensor.dtype == DType::MxFp4 && !file->interleave_rows && file->layout == WeightLayout::Separate);
    });
    if (direct)
    {
        auto it = weights.begin();
        for (; it != weights.end(); ++it)
        {
            TensorData& tensor = it->second;
            if (!tensor.mxfp4_file_storage)
                continue;
            if (!map_weight(tensor, *tensor.mxfp4_file_storage, !gguf))
                break;
            tensor.mxfp4_file_storage.reset();
        }
        if (it == weights.end())
            return {};
    }

    weights.clear();
    auto mapped = adapter->map_weights(package, descriptor);
    if (!mapped)
        return mapped.error();
    weights = std::move(mapped).value();
    return {};
}

std::shared_ptr<Tokenizer> ModelInput::tokenizer(uint32_t vocabulary_size)
{
    index.reset();
    auto result = std::make_shared<Tokenizer>();
    const FilePath& path = gguf ? package.weights_path : package.root;
    if (!result->load(path.string(), vocabulary_size, gguf.get()))
        return {};
    return result;
}

bool has_int4_or_qnk_experts(const WeightMapping& weights) noexcept
{
    return std::any_of(weights.begin(), weights.end(), [](const WeightMapping::value_type& item) {
        return (item.second.dtype == DType::Int4 || is_qnk_dtype(item.second.dtype))
               && item.first.find(".experts.") != std::string::npos;
    });
}

static bool is_json_digit(char value) noexcept
{
    return value >= '0' && value <= '9';
}

static int json_hex_digit(char value) noexcept
{
    if (value >= '0' && value <= '9')
        return value - '0';
    if (value >= 'a' && value <= 'f')
        return value - 'a' + 10;
    if (value >= 'A' && value <= 'F')
        return value - 'A' + 10;
    return -1;
}

static bool append_json_codepoint(uint32_t codepoint, std::string& output)
{
    if (codepoint > 0x10ffff
        || (codepoint >= 0xd800 && codepoint <= 0xdfff))
    {
        return false;
    }

    if (codepoint <= 0x7f)
    {
        output.push_back(static_cast<char>(codepoint));
    }
    else if (codepoint <= 0x7ff)
    {
        output.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
    else if (codepoint <= 0xffff)
    {
        output.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
    else
    {
        output.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
    return true;
}

static bool parse_json_hex_escape(StringView json, size_t& position, uint32_t& codepoint)
{
    if (json.size() - position < 4)
        return false;

    codepoint = 0;
    for (size_t i = 0; i < 4; ++i)
    {
        const int digit = json_hex_digit(json[position + i]);
        if (digit < 0)
            return false;
        codepoint = (codepoint << 4) | static_cast<uint32_t>(digit);
    }
    position += 4;
    return true;
}

bool parse_json_string(StringView json,
                       size_t& position,
                       std::string* decoded)
{
    if (position >= json.size() || json[position++] != '"')
        return false;
    if (decoded)
        decoded->clear();

    while (position < json.size())
    {
        const char value = json[position++];
        if (value == '"')
            return true;
        if (value == '\\')
        {
            if (position >= json.size())
                return false;
            const char escaped = json[position++];

            switch (escaped)
            {
            case '"':
            case '\\':
            case '/':
                if (decoded)
                    decoded->push_back(escaped);
                break;
            case 'b':
                if (decoded)
                    decoded->push_back('\b');
                break;
            case 'f':
                if (decoded)
                    decoded->push_back('\f');
                break;
            case 'n':
                if (decoded)
                    decoded->push_back('\n');
                break;
            case 'r':
                if (decoded)
                    decoded->push_back('\r');
                break;
            case 't':
                if (decoded)
                    decoded->push_back('\t');
                break;
            case 'u':
            {
                uint32_t codepoint = 0;
                if (!parse_json_hex_escape(json, position, codepoint))
                    return false;
                if (codepoint >= 0xd800 && codepoint <= 0xdbff)
                {
                    if (json.size() - position < 6
                        || json[position] != '\\' || json[position + 1] != 'u')
                    {
                        return false;
                    }
                    position += 2;
                    uint32_t low_surrogate = 0;
                    if (!parse_json_hex_escape(json, position, low_surrogate)
                        || low_surrogate < 0xdc00 || low_surrogate > 0xdfff)
                    {
                        return false;
                    }
                    codepoint = 0x10000
                                + ((codepoint - 0xd800) << 10)
                                + (low_surrogate - 0xdc00);
                }
                else if (codepoint >= 0xdc00 && codepoint <= 0xdfff)
                {
                    return false;
                }
                if (decoded && !append_json_codepoint(codepoint, *decoded))
                    return false;
                break;
            }
            default:
                return false;
            }
        }
        else
        {
            const unsigned char lead = static_cast<unsigned char>(value);
            if (lead < 0x20)
                return false;
            if (lead >= 0x80)
            {
                const size_t length = lead >= 0xc2 && lead <= 0xdf   ? 2
                                      : lead >= 0xe0 && lead <= 0xef ? 3
                                      : lead >= 0xf0 && lead <= 0xf4 ? 4
                                                                     : 0;
                if (length == 0 || json.size() - position < length - 1)
                    return false;
                uint32_t codepoint = lead & (0x7f >> length);
                for (size_t i = 0; i < length - 1; ++i)
                {
                    const unsigned char next = static_cast<unsigned char>(json[position + i]);
                    if ((next & 0xc0) != 0x80)
                        return false;
                    codepoint = (codepoint << 6) | (next & 0x3f);
                }
                if ((length == 3 && codepoint < 0x800)
                    || (length == 4 && codepoint < 0x10000)
                    || (codepoint >= 0xd800 && codepoint <= 0xdfff)
                    || codepoint > 0x10ffff)
                    return false;
                if (decoded)
                    decoded->append(json.data() + position - 1, length);
                position += length - 1;
                continue;
            }
            if (decoded)
                decoded->push_back(value);
        }
    }
    return false;
}

static bool is_json_number(StringView value) noexcept
{
    size_t position = 0;
    if (position < value.size() && value[position] == '-')
        ++position;
    if (position >= value.size())
        return false;

    if (value[position] == '0')
    {
        ++position;
        if (position < value.size() && is_json_digit(value[position]))
            return false;
    }
    else
    {
        if (value[position] < '1' || value[position] > '9')
            return false;
        while (position < value.size() && is_json_digit(value[position]))
            ++position;
    }

    if (position < value.size() && value[position] == '.')
    {
        ++position;
        const size_t fraction_start = position;
        while (position < value.size() && is_json_digit(value[position]))
            ++position;
        if (position == fraction_start)
            return false;
    }

    if (position < value.size() && (value[position] == 'e' || value[position] == 'E'))
    {
        ++position;
        if (position < value.size() && (value[position] == '+' || value[position] == '-'))
            ++position;
        const size_t exponent_start = position;
        while (position < value.size() && is_json_digit(value[position]))
            ++position;
        if (position == exponent_start)
            return false;
    }
    return position == value.size();
}

bool parse_json_value(StringView json, size_t& position)
{
    enum : uint8_t
    {
        Value,
        Done,
        ArrayFirst,
        ArrayValue,
        ArrayEnd,
        ObjectFirst,
        ObjectKey,
        ObjectColon,
        ObjectValue,
        ObjectEnd
    };
    // Ordinary requests stay on the stack; deeper JSON remains iterative.
    std::array<uint8_t, 64> states{};
    std::vector<uint8_t> overflow;
    size_t depth = 1;
    for (;;)
    {
        uint8_t& state = depth <= states.size() ? states[depth - 1] : overflow.back();
        if (state == Done)
            return position == json.size() || is_space(json[position])
                   || json[position] == ',' || json[position] == ']' || json[position] == '}';
        position = skip_space(json, position);
        if (position >= json.size())
            return false;
        const char c = json[position];
        if (((state == ArrayFirst || state == ArrayEnd) && c == ']')
            || ((state == ObjectFirst || state == ObjectEnd) && c == '}'))
        {
            ++position;
            if (depth > states.size())
                overflow.pop_back();
            --depth;
            continue;
        }
        if (state == ArrayEnd || state == ObjectEnd)
        {
            if (c != ',')
                return false;
            state = state == ArrayEnd ? ArrayValue : ObjectKey;
            ++position;
            continue;
        }
        if (state == ObjectFirst || state == ObjectKey)
        {
            if (!parse_json_string(json, position, nullptr))
                return false;
            state = ObjectColon;
            continue;
        }
        if (state == ObjectColon)
        {
            if (c != ':')
                return false;
            state = ObjectValue;
            ++position;
            continue;
        }
        state = state == Value ? Done : state == ObjectValue ? ObjectEnd
                                                             : ArrayEnd;
        if (c == '{' || c == '[')
        {
            ++position;
            const uint8_t next = c == '{' ? ObjectFirst : ArrayFirst;
            if (depth < states.size())
                states[depth] = next;
            else
                overflow.push_back(next);
            ++depth;
        }
        else if (c == '"')
        {
            if (!parse_json_string(json, position, nullptr))
                return false;
        }
        else
        {
            const size_t start = position;
            while (position < json.size() && !is_space(json[position])
                   && json[position] != ',' && json[position] != ']' && json[position] != '}')
                ++position;
            const StringView token = json.substr(start, position - start);
            if (token != "true" && token != "false" && token != "null" && !is_json_number(token))
                return false;
        }
    }
}

Optional<StringView> find_manifest_member(StringView json,
                                          StringView key)
{
    size_t position = 0;
    position = skip_space(json, position);
    if (position >= json.size() || json[position++] != '{')
        return nullopt;
    position = skip_space(json, position);
    if (position < json.size() && json[position] == '}')
        return nullopt;

    while (position < json.size())
    {
        std::string name;
        if (!parse_json_string(json, position, &name))
            return nullopt;
        position = skip_space(json, position);
        if (position >= json.size() || json[position++] != ':')
            return nullopt;
        position = skip_space(json, position);
        const size_t value_start = position;
        if (!parse_json_value(json, position))
            return nullopt;
        const size_t value_end = position;
        size_t delimiter = value_end;
        delimiter = skip_space(json, delimiter);
        if (delimiter >= json.size() || (json[delimiter] != ',' && json[delimiter] != '}'))
            return nullopt;
        if (StringView(name) == key)
            return json.substr(value_start, value_end - value_start);

        position = delimiter;
        if (position >= json.size())
            return nullopt;
        if (json[position] == '}')
            return nullopt;
        if (json[position++] != ',')
            return nullopt;
        position = skip_space(json, position);
        if (position >= json.size() || json[position] == '}')
            return nullopt;
    }
    return nullopt;
}

Optional<std::string> find_manifest_member(const std::string& json,
                                           const std::string& key)
{
    const Optional<StringView> value = find_manifest_member(StringView(json), StringView(key));
    if (!value)
        return nullopt;
    return std::string(*value);
}

Result<std::string> read_manifest_object(const std::string& json, const std::string& key, const char* prefix)
{
    const Optional<StringView> value = find_manifest_member(StringView(json), StringView(key));
    if (!value)
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest is missing object field: " + key};

    if (value->empty() || (*value)[0] != '{')
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "object field: " + key};
    return std::string(*value);
}

static bool is_json_uint(StringView value) noexcept
{
    if (value.empty())
        return false;
    if (value == "0")
        return true;
    if (value[0] < '1' || value[0] > '9')
        return false;
    for (size_t i = 1; i < value.size(); ++i)
    {
        if (!is_json_digit(value[i]))
            return false;
    }
    return true;
}

Result<uint32_t> read_manifest_uint32(const std::string& json, const std::string& key, const char* prefix)
{
    const Optional<StringView> value = find_manifest_member(StringView(json), StringView(key));
    if (!value)
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest is missing integer field: " + key};
    if (!is_json_uint(*value))
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "integer field: " + key};

    uint64_t parsed_value = 0;
    if (!parse_u64(value->data(), value->data() + value->size(), &parsed_value))
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "integer field: " + key};
    if (parsed_value > std::numeric_limits<uint32_t>::max())
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest integer is out of range: " + key};
    return static_cast<uint32_t>(parsed_value);
}

Result<std::string> read_manifest_string(const std::string& json, const std::string& key, const char* prefix)
{
    const Optional<StringView> value = find_manifest_member(StringView(json), StringView(key));
    if (!value)
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest is missing string field: " + key};

    size_t position = 0;
    std::string decoded;
    if (!parse_json_string(*value, position, &decoded))
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "string field: " + key};
    position = skip_space(*value, position);
    if (position != value->size())
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "string field: " + key};
    if (decoded.empty())
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest is missing string field: " + key};
    return decoded;
}

Result<float> read_manifest_float(const std::string& json, const std::string& key, const char* prefix)
{
    const Optional<StringView> value = find_manifest_member(StringView(json), StringView(key));
    if (!value)
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest is missing numeric field: " + key};
    if (!is_json_number(*value))
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "numeric field: " + key};
    try
    {
        const std::string token(*value);
        size_t consumed = 0;
        const float parsed_value = std::stof(token, &consumed);
        if (consumed != value->size() || !std::isfinite(parsed_value))
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "numeric field: " + key};
        return parsed_value;
    }
    catch (const std::exception&)
    {
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "numeric field: " + key};
    }
}

Result<bool> read_manifest_bool(const std::string& json, const std::string& key, const char* prefix)
{
    const Optional<StringView> value = find_manifest_member(StringView(json), StringView(key));
    if (!value)
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest is missing boolean field: " + key};
    if (*value != "true" && *value != "false")
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "boolean field: " + key};
    return *value == "true";
}

Result<std::vector<uint32_t>> read_manifest_uint32_array(const std::string& json, const std::string& key, const char* prefix)
{
    const Optional<StringView> value = find_manifest_member(StringView(json), StringView(key));
    if (!value)
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest is missing integer array: " + key};

    // Member lookup validates the complete JSON value; this loop checks the array elements.
    const StringView array = *value;
    if (array.empty() || array.front() != '[')
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "integer array: " + key};

    std::vector<uint32_t> result;
    size_t position = skip_space(array, 1);
    if (position < array.size() && array[position] == ']')
        return result;
    for (;;)
    {
        const size_t value_start = position;
        while (position < array.size() && !is_space(array[position])
               && array[position] != ',' && array[position] != ']')
            ++position;
        const StringView element = array.substr(value_start, position - value_start);
        if (!is_json_uint(element))
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "integer array: " + key};
        uint64_t parsed_value = 0;
        if (!parse_u64(element.data(), element.data() + element.size(), &parsed_value))
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "integer array: " + key};
        if (parsed_value > std::numeric_limits<uint32_t>::max())
            return Error{ErrorCode::InvalidModel,
                         std::string(prefix) + "integer array value is out of range: " + key};
        result.push_back(static_cast<uint32_t>(parsed_value));

        position = skip_space(array, position);
        if (position >= array.size())
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "integer array: " + key};
        if (array[position] == ']')
            break;
        if (array[position++] != ',')
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "integer array: " + key};
        position = skip_space(array, position);
        if (position >= array.size() || array[position] == ']')
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "integer array: " + key};
    }
    return result;
}

Result<std::vector<std::string>> read_manifest_string_array(const std::string& json, const std::string& key, const char* prefix)
{
    const Optional<StringView> value = find_manifest_member(StringView(json), StringView(key));
    if (!value)
        return Error{ErrorCode::InvalidModel, std::string(prefix) + "manifest is missing string array: " + key};

    const StringView array = *value;
    if (array.empty() || array.front() != '[')
        return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "string array: " + key};

    // Lookup has already validated the array structure; decode each string into owned output.
    std::vector<std::string> result;
    size_t position = skip_space(array, 1);
    if (position < array.size() && array[position] == ']')
        return result;
    for (;;)
    {
        std::string decoded;
        if (!parse_json_string(array, position, &decoded))
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "string array: " + key};

        result.push_back(std::move(decoded));
        position = skip_space(array, position);
        if (position >= array.size())
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "string array: " + key};
        if (array[position] == ']')
            break;
        if (array[position++] != ',')
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "string array: " + key};
        position = skip_space(array, position);
        if (position >= array.size() || array[position] == ']')
            return Error{ErrorCode::InvalidModel, "invalid " + std::string(prefix) + "string array: " + key};
    }
    return result;
}

float optional_manifest_float(const std::string& json, const std::string& key, float fallback)
{
    auto value = read_manifest_float(json, key);
    return value ? value.value() : fallback;
}

Result<uint32_t> read_dimensions(const std::string& json, MoeModelDescriptor& model,
                                 const char* prefix, const char* width,
                                 const char* experts, const char* top_k)
{
    uint32_t layers = 0;
    const std::pair<const char*, uint32_t*> fields[] = {
        {"vocab_size", &model.vocabulary_size},
        {"hidden_size", &model.hidden_size},
        {width, &model.intermediate_size},
        {"num_hidden_layers", &layers},
        {experts, &model.expert_count},
        {experts ? top_k : nullptr, &model.experts_per_token},
        {"num_attention_heads", &model.attention_head_count},
        {"num_key_value_heads", &model.kv_head_count},
        {"head_dim", &model.head_dimension},
    };
    for (const auto& field : fields)
    {
        if (!field.first)
            continue;
        auto value = read_manifest_uint32(json, field.first, prefix);
        if (!value)
            return value.error();
        *field.second = value.value();
    }
    model.activation_dtype = DType::BFloat16;
    model.kv_cache_dtype = DType::BFloat16;
    return layers;
}

Result<uint32_t> get_rotary_dimension(uint32_t head_dimension,
                                      float partial_rotary_factor,
                                      const char* description)
{
    const float value = static_cast<float>(head_dimension) * partial_rotary_factor;
    const float rounded = std::round(value);
    if (!std::isfinite(value) || value < 0.0f
        || static_cast<double>(rounded) > std::numeric_limits<uint32_t>::max())
    {
        return Error{ErrorCode::InvalidModel, description};
    }

    const uint32_t dimension = static_cast<uint32_t>(rounded);
    if (dimension == 0 || dimension > head_dimension || dimension % 2 != 0
        || std::fabs(value - static_cast<float>(dimension)) > 1e-4f)
    {
        return Error{ErrorCode::InvalidModel, description};
    }
    return dimension;
}

static Result<uint64_t> fnv1a64_file(const FilePath& path,
                                     const char* description)
{
    std::ifstream stream = fs_open_ifstream(path, std::ios::binary);
    if (!stream)
        return Error{ErrorCode::IoError, "cannot open " + std::string(description) + ": " + path.string()};

    uint64_t hash = UINT64_C(14695981039346656037);
    std::array<char, 64 * 1024> buffer;
    while (stream)
    {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = stream.gcount();
        for (std::streamsize i = 0; i < count; ++i)
        {
            hash ^= static_cast<unsigned char>(buffer[static_cast<size_t>(i)]);
            hash *= UINT64_C(1099511628211);
        }
    }

    if (!stream.eof())
        return Error{ErrorCode::IoError, "cannot read " + std::string(description) + ": " + path.string()};

    return hash;
}

Result<bool> optional_artifact_exists(const FilePath& path,
                                      const char* description)
{
    const bool exists = fs_exists(path);
    if (exists && !fs_is_regular_file(path))
        return Error{ErrorCode::InvalidModel, "the optional " + std::string(description) + " path is not a regular file"};
    return exists;
}

static std::string mxfp4_artifact_identity_name(const char* prefix,
                                                uint32_t layer_count,
                                                uint32_t mtp_layer_count,
                                                uint32_t expert_count,
                                                uint32_t hidden_size,
                                                uint32_t intermediate_size,
                                                uint64_t config_hash,
                                                uint64_t index_hash)
{
    std::ostringstream name;
    name << prefix
         << layer_count << '.' << mtp_layer_count << '.'
         << expert_count << '.'
         << hidden_size << '.'
         << intermediate_size << '.'
         << std::hex << std::setfill('0')
         << std::setw(16) << config_hash << '.'
         << std::setw(16) << index_hash;
    return name.str();
}

Result<void> validate_artifact_id(const SafetensorsArchive& archive,
                                  const ModelPackage& package,
                                  const char* identity_prefix,
                                  uint32_t layer_count,
                                  uint32_t mtp_layer_count,
                                  uint32_t expert_count,
                                  uint32_t hidden_size,
                                  uint32_t intermediate_size,
                                  const char* identity_description,
                                  const char* artifact_description)
{
    uint64_t config_hash = UINT64_C(14695981039346656037);
    for (unsigned char value : package.manifest.raw_json)
    {
        config_hash ^= value;
        config_hash *= UINT64_C(1099511628211);
    }
    auto index_hash = fnv1a64_file(package.root / "model.safetensors.index.json", identity_description);
    if (!index_hash)
        return index_hash.error();
    const std::string identity = mxfp4_artifact_identity_name(identity_prefix,
                                                              layer_count,
                                                              mtp_layer_count,
                                                              expert_count,
                                                              hidden_size,
                                                              intermediate_size,
                                                              config_hash,
                                                              index_hash.value());
    auto status = archive.check_bytes(identity, {0}, artifact_description);
    if (!status)
    {
        return Error{
            ErrorCode::InvalidModel,
            status.error().message
                + "; rebuild the artifact for this exact checkpoint or remove it to use BF16 Experts"};
    }
    return {};
}

Result<void> validate_artifact_bank(const SafetensorsArchive& archive,
                                    const std::string& prefix,
                                    uint32_t expert_count,
                                    uint32_t hidden_size,
                                    uint32_t intermediate_size,
                                    const char* description)
{
    auto status = archive.check_bytes(prefix + "gate_up.blocks",
                                      {expert_count, intermediate_size * 2, hidden_size / 32, 16},
                                      description);
    if (!status)
        return status.error();

    status = archive.check_bytes(prefix + "gate_up.scales",
                                 {expert_count, intermediate_size * 2, hidden_size / 32},
                                 description);
    if (!status)
        return status.error();

    status = archive.check_bytes(prefix + "down.blocks",
                                 {expert_count, hidden_size, intermediate_size / 32, 16},
                                 description);
    if (!status)
        return status.error();

    return archive.check_bytes(prefix + "down.scales",
                               {expert_count, hidden_size, intermediate_size / 32},
                               description);
}

Result<void> add_tensor(WeightMapping& mapping,
                        const SafetensorsArchive& archive,
                        std::string target,
                        const std::string& source,
                        uint32_t flags)
{
    auto tensor = archive.load_tensor(source, flags);
    if (!tensor)
        return tensor.error();

    mapping.emplace(std::move(target), std::move(tensor).value());
    return {};
}

Result<TensorData> select_tensor_rows(const TensorData& source,
                                      const std::vector<uint32_t>& rows)
{
    if (source.shape.size() != 2 || source.shape[0] == 0 || source.shape[1] == 0
        || rows.empty() || rows.size() > std::numeric_limits<uint32_t>::max())
    {
        return Error{ErrorCode::InvalidModel, "invalid matrix row selection"};
    }
    bool contiguous = true;
    for (size_t row = 0; row < rows.size(); ++row)
    {
        if (rows[row] >= source.shape[0])
            return Error{ErrorCode::InvalidModel, "matrix row selection is out of range"};
        if (static_cast<uint64_t>(rows[row]) != static_cast<uint64_t>(rows.front()) + row)
            contiguous = false;
    }

    const uint32_t columns = source.shape[1];
    if (source.dtype == DType::MxFp4)
    {
        if (columns % 32 != 0 || source.mxfp4_file_storage
            || source.mxfp4_blocks.size() != static_cast<uint64_t>(source.shape[0]) * columns / 2
            || source.mxfp4_scales.size() != static_cast<uint64_t>(source.shape[0]) * columns / 32)
            return Error{ErrorCode::InvalidModel, "invalid MXFP4 matrix row storage"};
        auto valid_columns = check_input_columns(source);
        if (!valid_columns)
            return valid_columns.error();
        TensorData result;
        result.dtype = DType::MxFp4;
        result.shape = {static_cast<uint32_t>(rows.size()), columns};
        result.input_column_indices = source.input_column_indices;
        const size_t block_row_bytes = columns / 2;
        const size_t scale_row_bytes = columns / 32;
        result.mxfp4_blocks.resize(rows.size() * block_row_bytes);
        result.mxfp4_scales.resize(rows.size() * scale_row_bytes);
        for (size_t row = 0; row < rows.size(); ++row)
        {
            std::memcpy(result.mxfp4_blocks.data() + row * block_row_bytes,
                        source.mxfp4_blocks.data() + static_cast<size_t>(rows[row]) * block_row_bytes,
                        block_row_bytes);
            std::memcpy(result.mxfp4_scales.data() + row * scale_row_bytes,
                        source.mxfp4_scales.data() + static_cast<size_t>(rows[row]) * scale_row_bytes,
                        scale_row_bytes);
        }
        return result;
    }
    const uint8_t* source_data = nullptr;
    uint64_t row_bytes = 0;
    uint64_t source_bytes = 0;
    TensorData result;
    result.dtype = source.dtype;
    result.shape = {static_cast<uint32_t>(rows.size()), columns};
    result.qnk_interleave_rows = source.qnk_interleave_rows;
    if (source.dtype == DType::BFloat16)
    {
        const auto values = source.bfloat16_values();
        if (values.size() != source.element_count())
            return Error{ErrorCode::InvalidModel, "invalid BF16 matrix row storage"};
        source_data = reinterpret_cast<const uint8_t*>(values.data());
        row_bytes = static_cast<uint64_t>(columns) * sizeof(uint16_t);
        source_bytes = values.size_bytes();
    }
    else if (source.dtype == DType::Float32)
    {
        const auto values = source.float32_values();
        if (values.size() != source.element_count())
            return Error{ErrorCode::InvalidModel, "invalid F32 matrix row storage"};
        source_data = reinterpret_cast<const uint8_t*>(values.data());
        row_bytes = static_cast<uint64_t>(columns) * sizeof(float);
        source_bytes = values.size_bytes();
    }
    else if (source.dtype == DType::Float8E4M3)
    {
        const auto values = source.float8_values();
        if (values.size() != source.element_count()
            || (!source.quantized_data.empty() && source.mapped_data)
            || (source.float8_scale_row_size != 1 && source.float8_scale_row_size != 128))
            return Error{ErrorCode::InvalidModel, "invalid FP8 matrix row storage"};
        const size_t scale_columns = columns / 128 + (columns % 128 != 0);
        const size_t scale_rows = source.shape[0] / source.float8_scale_row_size
                                  + (source.shape[0] % source.float8_scale_row_size != 0);
        if (scale_rows > std::numeric_limits<size_t>::max() / scale_columns
            || source.quantization_scales.size() != scale_rows * scale_columns
            || rows.size() > std::numeric_limits<size_t>::max() / scale_columns)
        {
            return Error{ErrorCode::InvalidModel, "invalid FP8 matrix row scales"};
        }
        for (float scale : source.quantization_scales)
            if (!(scale > 0.f) || !std::isfinite(scale))
                return Error{ErrorCode::InvalidModel, "invalid FP8 matrix row scale value"};
        source_data = values.data();
        row_bytes = columns;
        source_bytes = values.size();
        result.float8_scale_row_size = 1;
        result.quantization_scales.resize(rows.size() * scale_columns);
        for (size_t row = 0; row < rows.size(); ++row)
        {
            const size_t scale_row = rows[row] / source.float8_scale_row_size;
            std::copy_n(source.quantization_scales.data() + scale_row * scale_columns,
                        scale_columns, result.quantization_scales.data() + row * scale_columns);
        }
    }
    else if (source.dtype == DType::Int4)
    {
        auto status = validate_int4_tensor(source);
        if (!status)
            return status.error();
        const auto values = source.int4_values();
        source_data = values.data();
        row_bytes = columns / 2 + columns % 2;
        source_bytes = values.size();
        const size_t groups = columns / source.quantization_group_size
                              + (columns % source.quantization_group_size != 0);
        if (rows.size() > std::numeric_limits<size_t>::max() / groups)
            return Error{ErrorCode::InvalidModel, "INT4 matrix row selection is too large"};
        result.quantization_group_size = source.quantization_group_size;
        result.quantization_group_indices = source.quantization_group_indices;
        result.input_column_indices = source.input_column_indices;
        result.quantization_scales.resize(rows.size() * groups);
        result.quantization_zero_points.resize(rows.size() * groups);
        for (size_t row = 0; row < rows.size(); ++row)
        {
            std::copy_n(source.quantization_scales.data() + static_cast<size_t>(rows[row]) * groups,
                        groups, result.quantization_scales.data() + row * groups);
            std::copy_n(source.quantization_zero_points.data() + static_cast<size_t>(rows[row]) * groups,
                        groups, result.quantization_zero_points.data() + row * groups);
        }
    }
    else if (is_qnk_dtype(source.dtype))
    {
        if (!qnk_shape_supported(source.dtype, source.shape[0], columns))
            return Error{ErrorCode::InvalidModel, "invalid Qn_K matrix row shape"};
        auto status = check_input_columns(source);
        if (!status)
            return status.error();
        result.input_column_indices = source.input_column_indices;
        const auto values = source.qnk_values();
        source_data = values.data();
        source_bytes = values.size();
        row_bytes = qnk_storage_bytes(source.dtype, 1, columns);
    }
    else
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported matrix dtype for row selection"};
    }
    if (row_bytes == 0 || row_bytes > std::numeric_limits<size_t>::max() / rows.size()
        || source_bytes != row_bytes * source.shape[0])
    {
        return Error{ErrorCode::InvalidModel, "invalid matrix row byte count"};
    }
    const size_t selected_bytes = static_cast<size_t>(row_bytes * rows.size());
    const size_t stride = static_cast<size_t>(row_bytes);
    if (contiguous && source.mapped_data && source_data == source.mapped_data.get())
    {
        result.mapped_data = std::shared_ptr<const uint8_t>(source.mapped_data,
                                                            source.mapped_data.get() + static_cast<size_t>(rows.front()) * stride);
        result.mapped_size = selected_bytes;
        return result;
    }
    uint8_t* destination;
    if (source.dtype == DType::BFloat16)
    {
        result.bfloat16_data.resize(selected_bytes / sizeof(uint16_t));
        destination = reinterpret_cast<uint8_t*>(result.bfloat16_data.data());
    }
    else if (source.dtype == DType::Float32)
    {
        result.float32_data.resize(selected_bytes / sizeof(float));
        destination = reinterpret_cast<uint8_t*>(result.float32_data.data());
    }
    else
    {
        result.quantized_data.resize(selected_bytes);
        destination = result.quantized_data.data();
    }
    for (size_t row = 0; row < rows.size(); ++row)
        std::memcpy(destination + row * stride, source_data + static_cast<size_t>(rows[row]) * stride, stride);
    return result;
}

const std::pair<const char*, const char*> mlp_projections[3] = {
    {"gate.weight", "gate_proj.weight"},
    {"up.weight", "up_proj.weight"},
    {"down.weight", "down_proj.weight"}};

const std::pair<const char*, const char*> w_projections[3] = {
    {"gate.weight", "w1.weight"},
    {"up.weight", "w3.weight"},
    {"down.weight", "w2.weight"}};

static const std::pair<const char*, const char*> gate_up_projection("gate_up.weight", "gate_up_proj.weight");

Result<void> read_experts(const SafetensorsArchive& archive, const std::string& source,
                          MoeDescriptor& moe, const std::pair<const char*, const char*>* projections, bool mixed)
{
    std::string key;
    key.reserve(source.size() + 32);
    const bool fused = archive.contains_tensor(key.assign(source).append("0.").append(gate_up_projection.second));
    const std::pair<const char*, const char*> pair[] = {gate_up_projection, projections[2]};
    const auto* names = fused ? pair : projections;
    const int count = fused ? 2 : 3;
    for (uint32_t i = 0; i < moe.expert_count; ++i)
    {
        key.assign(source).append(std::to_string(i)).append(".");
        const size_t base = key.size();
        const auto has = [&](const char* suffix) {
            return archive.contains_tensor(key.replace(base, std::string::npos, suffix));
        };
        if ((i && has(gate_up_projection.second) != fused)
            || (fused && (has(projections[0].second) || has(projections[1].second))))
            return Error{ErrorCode::InvalidModel, "inconsistent Expert projection layout: " + key};
        for (int j = 0; j < count; ++j)
        {
            auto dtype = archive.tensor_dtype(key.replace(base, std::string::npos, names[j].second));
            if (!dtype)
                return dtype.error();
            // Mixed projections keep the first type as the planning estimate.
            if (i == 0 && j == 0)
                moe.expert_weight_dtype = dtype.value();
            const bool mx = moe.expert_weight_dtype == DType::MxFp4;
            if (!fused && (!mixed || mx) && (dtype.value() == DType::MxFp4) != mx)
                return Error{ErrorCode::InvalidModel, "inconsistent Expert projection layout: " + key};
        }
        if (!fused && moe.expert_weight_dtype == DType::MxFp4 && has("gate_up_proj_blocks"))
            return Error{ErrorCode::InvalidModel, "duplicate Expert projection encodings: " + key};
    }
    moe.layout = fused || moe.expert_weight_dtype == DType::MxFp4 ? ExpertLayout::InterleavedGateUpDown : ExpertLayout::GateUpDown;
    return {};
}

Result<void> add_experts(WeightMapping& mapping, const SafetensorsArchive& archive,
                         const std::string& source, const std::string& target,
                         const MoeDescriptor& moe, uint32_t hidden, uint32_t flags,
                         const std::pair<const char*, const char*>* projections)
{
    const bool packed = moe.layout == ExpertLayout::InterleavedGateUpDown;
    const bool interleave = packed && moe.expert_weight_dtype == DType::MxFp4
                            && !archive.contains_tensor(source + "0.gate_up_proj.weight");
    const uint32_t inter = moe.intermediate_size;
    const std::pair<const char*, const char*> pair[] = {gate_up_projection, projections[2]};
    const bool up = moe.layout == ExpertLayout::UpDown;
    const auto* names = packed ? pair : up ? projections + 1
                                           : projections;
    const int count = packed || up ? 2 : 3;
    std::string gate;
    std::string key;
    key.reserve(source.size() + 32);
    std::string dst = target + "experts.";
    const size_t base = dst.size();
    for (uint32_t i = 0; i < moe.expert_count; ++i)
    {
        const std::string id = std::to_string(i);
        key.assign(source).append(id).append(".");
        const size_t pos = key.size();
        dst.resize(base);
        dst.append(id).append(".");
        if (interleave)
        {
            gate.assign(key).append(projections[0].second);
            auto gate_up = archive.load_mxfp4(gate, {}, key.append(projections[1].second), {}, inter, hidden, flags);
            if (!gate_up)
                return gate_up.error();
            auto down = archive.load_mxfp4_tensor(key.replace(pos, std::string::npos, projections[2].second), {}, hidden, inter, flags);
            if (!down)
                return down.error();
            mapping.emplace(dst + "gate_up.weight", std::move(gate_up).value());
            mapping.emplace(dst + "down.weight", std::move(down).value());
            continue;
        }
        for (int j = 0; j < count; ++j)
        {
            const auto& proj = names[j];
            auto status = add_tensor(mapping, archive, dst + proj.first, key.replace(pos, std::string::npos, proj.second), flags);
            if (!status)
                return status.error();
        }
    }
    return {};
}

Result<void> add_bfloat16_experts(WeightMapping& mapping, const SafetensorsArchive& archive,
                                  const std::string& source, const std::string& target,
                                  const MoeDescriptor& moe, uint32_t hidden)
{
    const uint32_t inter = moe.intermediate_size;
    if (inter > UINT32_MAX / 2)
        return Error{ErrorCode::InvalidModel, "BF16 Expert dimensions overflow"};
    std::string dst = target + "experts.";
    const size_t base = dst.size();
    for (int j = 0; j < 2; ++j)
    {
        const auto input = archive.bank(source + (j ? "down_proj" : "gate_up_proj"));
        const char* suffix = j ? ".down.weight" : ".gate_up.weight";
        const uint32_t rows = j ? hidden : inter * 2;
        const uint32_t columns = j ? inter : hidden;
        auto bank = archive.map_bfloat16_bank(input.name, moe.expert_count, rows, columns);
        if (!bank)
            return bank.error();
        const size_t bytes = static_cast<size_t>(rows) * columns * sizeof(uint16_t);
        for (uint32_t i = 0; i < moe.expert_count; ++i)
        {
            TensorData slice;
            if (bank.value())
            {
                slice.dtype = DType::BFloat16;
                slice.shape = {rows, columns};
                slice.mapped_data = std::shared_ptr<const uint8_t>(bank.value(), bank.value().get() + i * bytes);
                slice.mapped_size = bytes;
            }
            else
            {
                auto loaded = archive.load_bfloat16_slice(input, i, {rows, columns});
                if (!loaded)
                    return loaded.error();
                slice = std::move(loaded).value();
            }
            dst.resize(base);
            mapping.emplace(dst.append(std::to_string(i)).append(suffix), std::move(slice));
        }
    }
    return {};
}

Result<void> add_mxfp4_experts(WeightMapping& mapping, const SafetensorsArchive& archive,
                               const std::string& source, const std::string& target,
                               const MoeDescriptor& moe, uint32_t hidden, uint32_t flags)
{
    const bool up = moe.layout == ExpertLayout::UpDown;
    const uint32_t inter = moe.intermediate_size;
    if (!up && inter > UINT32_MAX / 2)
        return Error{ErrorCode::InvalidModel, "MXFP4 Expert dimensions overflow"};
    const auto blocks = archive.bank(source + (up ? "up.blocks" : "gate_up.blocks"));
    const auto scales = archive.bank(source + (up ? "up.scales" : "gate_up.scales"));
    const auto down_blocks = archive.bank(source + "down.blocks");
    const auto down_scales = archive.bank(source + "down.scales");
    std::string key;
    std::string dst = target + "experts.";
    const size_t base = dst.size();
    for (uint32_t i = 0; i < moe.expert_count; ++i)
    {
        auto first = archive.load_mxfp4_expert(blocks, scales, key, i, up ? inter : inter * 2, hidden, flags);
        if (!first)
            return first.error();
        auto down = archive.load_mxfp4_expert(down_blocks, down_scales, key, i, hidden, inter, flags);
        if (!down)
            return down.error();
        dst.resize(base);
        dst.append(std::to_string(i));
        mapping.emplace(dst + (up ? ".up.weight" : ".gate_up.weight"), std::move(first).value());
        mapping.emplace(dst + ".down.weight", std::move(down).value());
    }
    return {};
}

static Result<void> add_query_gate(WeightMapping& mapping,
                                   const SafetensorsArchive& archive,
                                   const std::string& source,
                                   const std::string& target_prefix,
                                   uint32_t head_count,
                                   uint32_t head_dimension,
                                   uint32_t hidden_size,
                                   const char* description)
{
    const uint64_t query_rows = static_cast<uint64_t>(head_count) * head_dimension;
    if (query_rows == 0 || query_rows > std::numeric_limits<uint32_t>::max() / 2 || hidden_size == 0)
    {
        return Error{ErrorCode::InvalidModel, "invalid interleaved " + std::string(description) + " query/gate tensor: " + source};
    }
    const uint32_t combined_rows = static_cast<uint32_t>(query_rows * 2);
    if (query_rows * hidden_size > std::numeric_limits<size_t>::max() / (2 * sizeof(uint16_t)))
    {
        return Error{ErrorCode::InvalidModel, "invalid interleaved " + std::string(description) + " query/gate tensor: " + source};
    }
    auto loaded = archive.load_tensor(source);
    if (!loaded)
        return loaded.error();
    const TensorData& combined = loaded.value();
    if (combined.shape != std::vector<uint32_t>{combined_rows, hidden_size})
    {
        return Error{ErrorCode::InvalidModel, "invalid interleaved " + std::string(description) + " query/gate tensor: " + source};
    }

    std::vector<uint32_t> query_selection;
    std::vector<uint32_t> gate_selection;
    query_selection.reserve(static_cast<size_t>(query_rows));
    gate_selection.reserve(static_cast<size_t>(query_rows));
    for (uint32_t head = 0; head < head_count; ++head)
    {
        for (uint32_t row = 0; row < head_dimension; ++row)
        {
            query_selection.push_back(head * head_dimension * 2 + row);
            gate_selection.push_back(head * head_dimension * 2 + head_dimension + row);
        }
    }
    auto query = select_tensor_rows(combined, query_selection);
    if (!query)
        return query.error();
    auto gate = select_tensor_rows(combined, gate_selection);
    if (!gate)
        return gate.error();
    mapping.emplace(target_prefix + "attention.query.weight", std::move(query).value());
    mapping.emplace(target_prefix + "attention.output_gate.weight", std::move(gate).value());
    return {};
}

Result<void> add_qwen_attention(WeightMapping& mapping, const SafetensorsArchive& archive,
                                const std::string& source_prefix, const std::string& target_prefix,
                                uint32_t head_count, uint32_t head_dimension, uint32_t hidden_size, const char* description)
{
    auto ret = add_query_gate(mapping, archive, source_prefix + "self_attn.q_proj.weight", target_prefix,
                              head_count, head_dimension, hidden_size, description);
    if (!ret)
        return ret.error();

    const std::pair<const char*, const char*> attention_tensors[] = {
        {"attention.key.weight", "self_attn.k_proj.weight"},
        {"attention.value.weight", "self_attn.v_proj.weight"},
        {"attention.output.weight", "self_attn.o_proj.weight"},
        {"attention.query_norm.weight", "self_attn.q_norm.weight"},
        {"attention.key_norm.weight", "self_attn.k_norm.weight"},
    };
    for (const auto& item : attention_tensors)
    {
        ret = add_tensor(mapping, archive, target_prefix + item.first, source_prefix + item.second);
        if (!ret)
            return ret.error();
    }
    return {};
}

Result<void> add_qwen_gated_delta_net(WeightMapping& mapping, const SafetensorsArchive& archive,
                                      const std::string& source_prefix, const std::string& target_prefix)
{
    const std::pair<const char*, const char*> delta_tensors[] = {
        {"attention.delta.qkv.weight", "linear_attn.in_proj_qkv.weight"},
        {"attention.delta.z.weight", "linear_attn.in_proj_z.weight"},
        {"attention.delta.beta.weight", "linear_attn.in_proj_b.weight"},
        {"attention.delta.alpha.weight", "linear_attn.in_proj_a.weight"},
        {"attention.delta.convolution.weight", "linear_attn.conv1d.weight"},
        {"attention.delta.time_bias", "linear_attn.dt_bias"},
        {"attention.delta.decay_log", "linear_attn.A_log"},
        {"attention.delta.norm.weight", "linear_attn.norm.weight"},
        {"attention.output.weight", "linear_attn.out_proj.weight"},
    };
    for (const auto& item : delta_tensors)
    {
        auto ret = add_tensor(mapping, archive, target_prefix + item.first, source_prefix + item.second);
        if (!ret)
            return ret.error();
    }
    return {};
}

Result<void> read_qwen_moe(const SafetensorsArchive& archive, uint32_t layer_id,
                           uint32_t hidden, MoeDescriptor& moe)
{
    const std::string mlp = "model.language_model.layers." + std::to_string(layer_id) + ".mlp.";
    std::string key;
    key.reserve(mlp.size() + 40);
    for (int j = 0; j < 3; ++j)
    {
        key.assign(mlp).append("shared_expert.").append(mlp_projections[j].second);
        auto dtype = archive.tensor_dtype(key, moe.shared_expert_weight_dtype);
        if (!dtype)
            return dtype.error();
        if (j == 0)
            moe.shared_expert_weight_dtype = dtype.value();
    }

    const std::string src = mlp + "experts.";
    const bool split = archive.contains_tensor(key.assign(src).append("0.gate_proj.weight"));
    if (!split)
    {
        const std::string gate_name = src + "gate_up_proj";
        const std::string down_name = src + "down_proj";
        const SafetensorInfo* gate = archive.find(gate_name);
        const SafetensorInfo* down = archive.find(down_name);
        if ((gate && gate->is_bytes()) || (down && down->is_bytes()))
        {
            if (moe.intermediate_size > UINT32_MAX / 2)
                return Error{ErrorCode::InvalidModel, "Qwen expert dimensions overflow"};
            auto a = archive.find_qnk_expert_dtype(gate_name, moe.expert_count, moe.intermediate_size * 2, hidden, gate);
            auto b = archive.find_qnk_expert_dtype(down_name, moe.expert_count, hidden, moe.intermediate_size, down);
            if (!a || !b || a != b)
                return Error{ErrorCode::InvalidModel, "invalid Qwen Qn_K expert banks: " + src};
            moe.expert_weight_dtype = *a;
            return {};
        }
        if (gate && down)
            return {};
    }

    for (uint32_t i = 0; i < moe.expert_count; ++i)
    {
        key.assign(src).append(std::to_string(i)).append(".");
        const size_t base = key.size();
        for (int j = 0; j < 3; ++j)
        {
            key.replace(base, std::string::npos, mlp_projections[j].second);
            // A manifest can precede the weights, but a partial split bank is invalid.
            if (!split)
            {
                if (archive.contains_tensor(key, /*include_metadata=*/true))
                    return Error{ErrorCode::InvalidModel, "missing Qwen expert gate: " + src};
                continue;
            }
            auto dtype = archive.tensor_dtype(key);
            if (!dtype)
                return dtype.error();
            const DType type = dtype.value();
            if (!is_linear_weight(type))
                return Error{ErrorCode::UnsupportedModel, "unsupported Qwen expert dtype: " + key};
            if (i == 0 && j == 0)
                moe.expert_weight_dtype = type;
            if ((type == DType::MxFp4) != (moe.expert_weight_dtype == DType::MxFp4))
                return Error{ErrorCode::UnsupportedModel, "inconsistent Qwen native MXFP4 expert encodings: " + key};
            if (type == DType::Int4)
                moe.expert_weight_dtype = type;
        }
    }
    if (split)
        moe.layout = moe.expert_weight_dtype == DType::MxFp4 ? ExpertLayout::InterleavedGateUpDown : ExpertLayout::GateUpDown;
    return {};
}

// MTP consumes packed gate/up rows. Preserve the order of FP8 scale blocks
// and Qn_K blocks when joining the two projections.
static Result<TensorData> fuse_gate_up(const TensorData& gate, const TensorData& up)
{
    if (gate.dtype != up.dtype || gate.shape.size() != 2 || up.shape.size() != 2
        || gate.shape[0] == 0 || up.shape[0] == 0 || gate.shape[1] == 0
        || gate.shape[1] != up.shape[1] || !gate.input_column_indices.empty()
        || !up.input_column_indices.empty())
    {
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen MTP gate/up fusion"};
    }
    const uint64_t rows = static_cast<uint64_t>(gate.shape[0]) + up.shape[0];
    if (rows > UINT32_MAX)
        return Error{ErrorCode::InvalidModel, "MTP gate/up dimensions overflow"};
    TensorData fused;
    fused.dtype = gate.dtype;
    fused.shape = {static_cast<uint32_t>(rows), gate.shape[1]};
    if (gate.dtype == DType::Float8E4M3)
    {
        if (gate.float8_scale_row_size != 128 || up.float8_scale_row_size != 128
            || gate.shape[0] % 128 != 0 || up.shape[0] % 128 != 0)
        {
            return Error{ErrorCode::UnsupportedModel, "unsupported Qwen MTP FP8 gate/up fusion"};
        }
        const Span<const uint8_t> gate_values = gate.float8_values();
        const Span<const uint8_t> up_values = up.float8_values();
        const uint64_t input_blocks = (static_cast<uint64_t>(gate.shape[1]) + 127) / 128;
        if (gate_values.size() != static_cast<uint64_t>(gate.shape[0]) * gate.shape[1]
            || up_values.size() != static_cast<uint64_t>(up.shape[0]) * up.shape[1]
            || gate.quantization_scales.size() != static_cast<uint64_t>(gate.shape[0]) / 128 * input_blocks
            || up.quantization_scales.size() != static_cast<uint64_t>(up.shape[0]) / 128 * input_blocks)
        {
            return Error{ErrorCode::InvalidModel, "invalid Qwen MTP FP8 gate/up source"};
        }
        fused.float8_scale_row_size = 128;
        fused.quantized_data.reserve(static_cast<size_t>(gate_values.size() + up_values.size()));
        fused.quantized_data.insert(fused.quantized_data.end(), gate_values.begin(), gate_values.end());
        fused.quantized_data.insert(fused.quantized_data.end(), up_values.begin(), up_values.end());
        fused.quantization_scales = gate.quantization_scales;
        fused.quantization_scales.insert(fused.quantization_scales.end(),
                                         up.quantization_scales.begin(), up.quantization_scales.end());
        return fused;
    }
    if (!is_qnk_dtype(gate.dtype))
        return Error{ErrorCode::UnsupportedModel, "unsupported Qwen MTP gate/up fusion"};
    const uint64_t expected = qnk_storage_bytes(gate.dtype, fused.shape[0], fused.shape[1]);
    const uint64_t gate_expected = qnk_storage_bytes(gate.dtype, gate.shape[0], gate.shape[1]);
    const Span<const uint8_t> gate_values = gate.qnk_values();
    const Span<const uint8_t> up_values = up.qnk_values();
    if (!expected || expected > SIZE_MAX || gate_values.size() != gate_expected
        || up_values.size() != expected - gate_expected)
    {
        return Error{ErrorCode::InvalidModel, "invalid Qwen MTP gate/up source"};
    }
    fused.quantized_data.reserve(static_cast<size_t>(expected));
    fused.quantized_data.insert(fused.quantized_data.end(), gate_values.begin(), gate_values.end());
    fused.quantized_data.insert(fused.quantized_data.end(), up_values.begin(), up_values.end());
    return fused;
}

Result<void> add_qwen_moe(WeightMapping& mapping, const SafetensorsArchive& archive,
                          const std::string& source, const std::string& target,
                          const MoeDescriptor& moe, uint32_t hidden,
                          const std::string& bank, uint32_t flags, bool mtp)
{
    const std::pair<const char*, const char*> tensors[] = {
        {"router.weight", "mlp.gate.weight"},
        {"shared_expert.gate.weight", "mlp.shared_expert.gate_proj.weight"},
        {"shared_expert.up.weight", "mlp.shared_expert.up_proj.weight"},
        {"shared_expert.down.weight", "mlp.shared_expert.down_proj.weight"},
        {"shared_expert.router_gate.weight", "mlp.shared_expert_gate.weight"},
    };
    for (const auto& item : tensors)
    {
        auto ret = add_tensor(mapping, archive, target + item.first, source + item.second);
        if (!ret)
            return ret.error();
    }

    const std::string src = source + "mlp.experts.";
    const uint32_t count = moe.expert_count;
    const uint32_t inter = moe.intermediate_size;
    const DType type = moe.expert_weight_dtype;
    const uint32_t load_flags = has_flag(flags, ModelPackageDeferMxfp4Experts) ? SafetensorLoadDeferMxfp4Data : 0;
    if (!mtp && moe.layout == ExpertLayout::GateUpDown)
        return add_experts(mapping, archive, src, target, moe, hidden, load_flags);
    if (inter > UINT32_MAX / 2)
        return Error{ErrorCode::InvalidModel, "Qwen expert dimensions overflow"};

    // A quantized target may ship a separate BF16 draft bank.
    const SafetensorInfo* draft = mtp ? archive.find(src + "gate_up_proj") : nullptr;
    if (type == DType::BFloat16 || (draft && draft->is_bfloat16() && type != DType::MxFp4))
        return add_bfloat16_experts(mapping, archive, src, target, moe, hidden);
    if (type == DType::MxFp4)
    {
        if (!mtp && archive.contains_tensor(src + "0.gate_proj.weight"))
            return add_experts(mapping, archive, src, target, moe, hidden, load_flags);
        if (!bank.empty())
            return add_mxfp4_experts(mapping, archive, bank, target, moe, hidden, load_flags);
    }

    std::string dst = target + "experts.";
    const size_t pos = dst.size();
    if (!mtp && is_qnk_dtype(type))
    {
        const auto gate_name = archive.bank(src + "gate_up_proj");
        const auto down_name = archive.bank(src + "down_proj");
        for (uint32_t i = 0; i < count; ++i)
        {
            auto gate_up = archive.load_qnk_expert(gate_name, type, i, count, inter * 2, hidden, load_flags);
            if (!gate_up)
                return gate_up.error();
            auto down = archive.load_qnk_expert(down_name, type, i, count, hidden, inter, load_flags);
            if (!down)
                return down.error();
            dst.resize(pos);
            dst.append(std::to_string(i));
            mapping.emplace(dst + ".gate_up.weight", std::move(gate_up).value());
            mapping.emplace(dst + ".down.weight", std::move(down).value());
        }
        return {};
    }

    // The draft projection needs both sets of rows resident for fusion.
    std::string key;
    for (uint32_t i = 0; i < count; ++i)
    {
        const std::string id = std::to_string(i);
        key.assign(src).append(id).append(".");
        const size_t base = key.size();
        if (!mtp || !archive.contains_tensor(key.append(mlp_projections[0].second)))
            return Error{ErrorCode::UnsupportedModel, "unsupported Qwen expert weight encoding: " + src};
        auto gate = archive.load_tensor(key);
        if (!gate)
            return gate.error();
        auto up = archive.load_tensor(key.replace(base, std::string::npos, mlp_projections[1].second));
        if (!up)
            return up.error();
        auto gate_up = fuse_gate_up(gate.value(), up.value());
        if (!gate_up)
            return gate_up.error();
        dst.resize(pos);
        dst.append(id);
        mapping.emplace(dst + ".gate_up.weight", std::move(gate_up).value());
        auto ret = add_tensor(mapping, archive, dst + ".down.weight", key.replace(base, std::string::npos, mlp_projections[2].second));
        if (!ret)
            return ret.error();
    }
    return {};
}

Result<void> parse_mrope_config(const std::string& rope_json,
                                uint32_t rotary_dimension,
                                AttentionDescriptor& attention,
                                const char* prefix)
{
    if (!find_manifest_member(rope_json, "mrope_section"))
        return {};
    auto sections = read_manifest_uint32_array(rope_json, "mrope_section", prefix);
    if (!sections || sections.value().size() != 3)
        return Error{ErrorCode::InvalidModel, std::string("unsupported ") + prefix + "mRoPE sections"};
    const uint32_t sum = sections.value()[0] + sections.value()[1] + sections.value()[2];
    if (sum == 0 || sum * 2 != rotary_dimension)
        return Error{ErrorCode::InvalidModel, std::string("unsupported ") + prefix + "mRoPE sections"};
    attention.mrope_section[0] = sections.value()[0];
    attention.mrope_section[1] = sections.value()[1];
    attention.mrope_section[2] = sections.value()[2];
    attention.mrope_interleaved = 0;
    if (find_manifest_member(rope_json, "mrope_interleaved"))
    {
        auto interleaved = read_manifest_bool(rope_json, "mrope_interleaved", prefix);
        if (!interleaved)
            return interleaved.error();
        attention.mrope_interleaved = interleaved.value() ? 1u : 0u;
    }
    attention.flags |= AttentionDescriptorMrope;
    return {};
}

Result<void> parse_qwen_vision_config(const std::string& root_json,
                                      MoeModelDescriptor& descriptor,
                                      const char* prefix)
{
    const auto vision_member = find_manifest_member(root_json, "vision_config");
    if (!vision_member || *vision_member == "null")
        return {};
    if (vision_member->empty() || vision_member->front() != '{')
        return Error{ErrorCode::InvalidModel, std::string("invalid ") + prefix + "vision_config"};
    const std::string vision_json(*vision_member);

    const auto read_u32_opt = [&](const char* primary, const char* fallback, uint32_t def) -> uint32_t {
        if (find_manifest_member(vision_json, primary))
        {
            auto v = read_manifest_uint32(vision_json, primary, prefix);
            if (v)
                return v.value();
        }
        if (fallback != nullptr && find_manifest_member(vision_json, fallback))
        {
            auto v = read_manifest_uint32(vision_json, fallback, prefix);
            if (v)
                return v.value();
        }
        return def;
    };

    VitCfg v;
    v.arch = VisArch::Qwen;
    v.depth = read_u32_opt("depth", "num_hidden_layers", 12);
    v.dim = read_u32_opt("hidden_size", nullptr, 768);
    v.nh = read_u32_opt("num_heads", "num_attention_heads", 12);
    v.kv_nh = v.nh;
    v.hd = v.nh != 0 ? v.dim / v.nh : 0;
    v.inter = read_u32_opt("intermediate_size", nullptr, 3072);
    v.patch = read_u32_opt("patch_size", nullptr, 16);
    v.tp = read_u32_opt("temporal_patch_size", nullptr, 2);
    v.merge = read_u32_opt("spatial_merge_size", nullptr, 2);
    v.out_dim = read_u32_opt("out_hidden_size", nullptr, descriptor.hidden_size);
    v.pos_sz = read_u32_opt("num_position_embeddings", nullptr, 2304);
    v.eps = optional_manifest_float(vision_json, "layer_norm_epsilon",
                                    optional_manifest_float(vision_json, "rms_norm_eps", 1e-6f));
    v.theta = optional_manifest_float(vision_json, "rope_theta", 10000.0f);

    if (v.depth == 0 || v.dim == 0 || v.nh == 0
        || v.dim % v.nh != 0 || v.inter == 0
        || v.patch == 0 || v.tp == 0 || v.merge == 0
        || v.out_dim != descriptor.hidden_size)
    {
        return Error{ErrorCode::InvalidModel, std::string("unsupported ") + prefix + "vision_config dimensions"};
    }

    MmCfg mm = descriptor.mm_cfg ? *descriptor.mm_cfg : MmCfg{};
    mm.in_mods |= MmModImage | MmModVideo;
    mm.vis_mode = VisMode::Continuous;
    mm.vit = v;
    mm.uses_mrope = true;
    mm.min_px = 65536;
    mm.max_px = 16777216;
    for (int i = 0; i < 3; ++i)
    {
        mm.mean[i] = 0.5f;
        mm.std[i] = 0.5f;
    }

    const auto img_id = json_integer(root_json, "image_token_id");
    if (img_id && *img_id >= 0)
        mm.img_tok = static_cast<int32_t>(*img_id);
    const auto vid_id = json_integer(root_json, "video_token_id");
    if (vid_id && *vid_id >= 0)
        mm.vid_tok = static_cast<int32_t>(*vid_id);
    const auto start_id = json_integer(root_json, "vision_start_token_id");
    if (start_id && *start_id >= 0)
        mm.vis_start = static_cast<int32_t>(*start_id);
    const auto end_id = json_integer(root_json, "vision_end_token_id");
    if (end_id && *end_id >= 0)
        mm.vis_end = static_cast<int32_t>(*end_id);

    descriptor.mm_info = mm.to_info();
    descriptor.mm_cfg = std::make_shared<MmCfg>(std::move(mm));
    return {};
}

} // namespace moe
} // namespace ncnn
