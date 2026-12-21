#include "multimodal/mm.h"

#include "engine/model_private.h"
#include "graph/compiledmodel.h"
#include "kernels/bfloat16.h"
#include "kernels/ops.h"
#include "kernels/ops_internal.h"
#include "kernels/qnk.h"
#include "kernels/vector.h"
#include "models/safetensors.h"
#include "ncnn/moe/model.h"

#include <cstring>
#include <utility>

namespace ncnn {
namespace moe {

#if NCNN_MOE_WITH_VISION || NCNN_MOE_WITH_AUDIO
Result<TensorData> load_mm_req(const SafetensorsArchive& archive, const std::string& name, bool allow_quant)
{
    auto loaded = archive.load_tensor(name);
    if (!loaded)
        return Error{ErrorCode::InvalidModel, "missing multimodal tensor: " + name};
    TensorData t = std::move(loaded).value();
    if (t.dtype != DType::BFloat16 && t.dtype != DType::Float32
        && !(allow_quant && is_qnk_dtype(t.dtype)))
        return Error{ErrorCode::InvalidModel, "multimodal tensor requires BF16/F32 storage: " + name};
    return std::move(t);
}

TensorData load_mm_opt(const SafetensorsArchive& archive, const std::string& name)
{
    auto loaded = load_mm_req(archive, name);
    if (!loaded)
        return {};
    return std::move(loaded).value();
}

void unpack_f32(const TensorData& tensor, std::vector<float>& dst)
{
    if (tensor.shape.empty())
    {
        dst.clear();
        return;
    }
    const size_t n = tensor.element_count();
    dst.resize(n);
    if (tensor.dtype == DType::Float32)
    {
        std::memcpy(dst.data(), tensor.float32_values().data(), n * sizeof(float));
        return;
    }
    const auto vals = tensor.bfloat16_values();
    for (size_t i = 0; i < n; ++i)
        dst[i] = bfloat16_to_float(vals[i]);
}

void mm_linear(const TensorData& w, const TensorData& b, const ActivationBuffer& in, ActivationBuffer& out, uint64_t opt_flags)
{
    if (!b.shape.empty())
        forward_linear(w, b, in, out, opt_flags);
    else
        forward_linear(w, in, out, opt_flags);
}

ActivationBuffer mm_linear_alloc(const TensorData& w, const TensorData& b, const ActivationBuffer& in, uint64_t opt_flags)
{
    if (!b.shape.empty())
        return forward_linear(w, b, in, opt_flags);
    return forward_linear(w, in, opt_flags);
}

void mm_norm(VitNorm kind, const TensorData& w, const TensorData& b, float eps, const ActivationBuffer& in, ActivationBuffer& out)
{
    if (kind == VitNorm::Rms && b.shape.empty())
    {
        if (!w.shape.empty())
        {
            forward_rms_norm(in, w, eps, out, 0.0f);
            return;
        }
        out.reset(in.rows(), in.columns(), false);
        if (in.rows() == 0)
            return;
        std::memcpy(out.row(0), in.row(0), in.values().size() * sizeof(float));
        for (size_t row = 0; row < out.rows(); ++row)
            float_rms_scale_inplace(out.row(row), eps, out.columns());
        return;
    }
    forward_layer_norm(in, w, b, eps, out);
}

MmEngine::MmEngine(MmCfg cfg, FilePath root, uint64_t opt_flags)
    : m_cfg(std::move(cfg)), m_root(std::move(root)), m_opt(opt_flags)
{
}

MmEngine* ModelPrivate::encoder()
{
    if (!compiled || !compiled->descriptor.mm_cfg)
        return nullptr;

    // Concurrent first calls may prepare an empty encoder. Only the published
    // instance opens the files and owns the weights.
    std::shared_ptr<MmEngine> current = std::atomic_load(&mm);
    if (current)
        return current.get();
    auto next = std::make_shared<MmEngine>(*compiled->descriptor.mm_cfg, compiled->mm_root, compiled->opt.optimization_flags);
    if (std::atomic_compare_exchange_strong(&mm, &current, next))
        return next.get();
    return current.get();
}
#endif

int Model::encode_bmp(const uint8_t* data, size_t size, VisOut* out) const
{
    return encode_bmp_frames(&data, &size, 1, out);
}

int Model::encode_bmp_frames(const uint8_t* const* frames, const size_t* sizes, size_t count, VisOut* out) const
{
    if (!out || (count && (!frames || !sizes)))
    {
        d->set_error("invalid BMP arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < count; ++i)
    {
        if (!frames[i] && sizes[i])
        {
            d->set_error("frame pointer cannot be null");
            return NCNN_MOE_ERR_INVALID_ARG;
        }
    }
#if NCNN_MOE_WITH_VISION
    MmEngine* engine = (mm_info().in_mods & (MmModImage | MmModVideo)) ? d->encoder() : nullptr;
    if (engine)
    {
        std::vector<Span<const uint8_t>> spans;
        if (count > 1)
        {
            spans.reserve(count);
            for (size_t i = 0; i < count; ++i)
                spans.emplace_back(frames[i], sizes[i]);
        }
        auto ret = count == 1 ? engine->enc_bmp({frames[0], sizes[0]}) : engine->enc_bmp_frames(spans);
        if (!ret)
            return d->set_error(ret.error());
        *out = std::move(ret).value();
        d->set_error(nullptr);
        return NCNN_MOE_OK;
    }
#endif
    d->set_error("vision encoder is unavailable");
    return NCNN_MOE_ERR_UNSUPPORTED;
}

int Model::decode_bmp(const int32_t* codes, size_t count, uint32_t h, uint32_t w, std::vector<uint8_t>* out) const
{
    if (!out || (!codes && count))
    {
        d->set_error("invalid decode_bmp arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
#if NCNN_MOE_WITH_VISION
    MmEngine* engine = (mm_info().out_mods & MmModImage) ? d->encoder() : nullptr;
    if (engine)
    {
        auto ret = engine->dec_bmp({codes, count}, h, w);
        if (!ret)
            return d->set_error(ret.error());
        *out = std::move(ret).value();
        d->set_error(nullptr);
        return NCNN_MOE_OK;
    }
#endif
    d->set_error("vision decoder is unavailable");
    return NCNN_MOE_ERR_UNSUPPORTED;
}

int Model::encode_wav(const uint8_t* data, size_t size, AudOut* out) const
{
    if (!out || (!data && size))
    {
        d->set_error("invalid encode_wav arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
#if NCNN_MOE_WITH_AUDIO
    MmEngine* engine = (mm_info().in_mods & MmModAudio) ? d->encoder() : nullptr;
    if (engine)
    {
        auto ret = engine->enc_wav({data, size});
        if (!ret)
            return d->set_error(ret.error());
        *out = std::move(ret).value();
        d->set_error(nullptr);
        return NCNN_MOE_OK;
    }
#endif
    d->set_error("audio encoder is unavailable");
    return NCNN_MOE_ERR_UNSUPPORTED;
}

} // namespace moe
} // namespace ncnn
