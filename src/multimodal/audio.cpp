#include "multimodal/mm.h"

#include "kernels/ops.h"
#include "kernels/ops_internal.h"
#include "kernels/vector.h"
#include "models/safetensors.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

// In-place radix-2 Cooley-Tukey FFT over interleaved [re, im] pairs of length n.
static void fft_radix2(float* re, float* im, uint32_t n) noexcept
{
    for (uint32_t i = 1, j = 0; i < n; ++i)
    {
        uint32_t bit = n >> 1;
        for (; (j & bit) != 0; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
        {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const float two_pi = 6.28318530717958647692f;
    for (uint32_t len = 2; len <= n; len <<= 1)
    {
        const uint32_t half = len >> 1;
        const float angle = -two_pi / static_cast<float>(len);
        const float w_len_re = std::cos(angle);
        const float w_len_im = std::sin(angle);
        for (uint32_t i = 0; i < n; i += len)
        {
            float w_re = 1.0f;
            float w_im = 0.0f;
            for (uint32_t j = 0; j < half; ++j)
            {
                const float u_re = re[i + j];
                const float u_im = im[i + j];
                const float v_re = re[i + j + half] * w_re - im[i + j + half] * w_im;
                const float v_im = re[i + j + half] * w_im + im[i + j + half] * w_re;
                re[i + j] = u_re + v_re;
                im[i + j] = u_im + v_im;
                re[i + j + half] = u_re - v_re;
                im[i + j + half] = u_im - v_im;
                const float next_re = w_re * w_len_re - w_im * w_len_im;
                w_im = w_re * w_len_im + w_im * w_len_re;
                w_re = next_re;
            }
        }
    }
}

Result<std::vector<float>> wav_to_mel(Span<const uint8_t> wav, uint32_t mel_bins, uint32_t& frames)
{
    if (mel_bins == 0 || wav.size() < 44)
        return Error{ErrorCode::InvalidArgument, "invalid WAV buffer or mel bin count"};
    if (std::memcmp(wav.data(), "RIFF", 4) != 0 || std::memcmp(wav.data() + 8, "WAVE", 4) != 0)
        return Error{ErrorCode::InvalidArgument, "audio input must be an uncompressed RIFF WAVE file"};

    bool has_fmt = false;
    bool has_data = false;
    uint16_t format = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits = 0;
    size_t data_off = 0;
    size_t data_len = 0;

    size_t pos = 12;
    while (pos + 8 <= wav.size())
    {
        const uint32_t chunk_sz = read_le32(wav.data() + pos + 4);
        const size_t body = pos + 8;
        if (body + chunk_sz > wav.size())
            break;
        if (std::memcmp(wav.data() + pos, "fmt ", 4) == 0 && chunk_sz >= 16)
        {
            format = read_le16(wav.data() + body);
            channels = read_le16(wav.data() + body + 2);
            sample_rate = read_le32(wav.data() + body + 4);
            bits = read_le16(wav.data() + body + 14);
            has_fmt = true;
        }
        else if (std::memcmp(wav.data() + pos, "data", 4) == 0)
        {
            data_off = body;
            data_len = chunk_sz;
            has_data = true;
        }
        pos = body + chunk_sz + (chunk_sz & 1u);
    }

    if (!has_fmt || !has_data || format != 1 || channels == 0 || sample_rate == 0 || bits != 16)
        return Error{ErrorCode::InvalidArgument, "WAV input must be 16-bit uncompressed PCM"};

    const size_t frame_bytes = static_cast<size_t>(channels) * 2;
    const size_t src_count = data_len / frame_bytes;
    if (src_count == 0)
        return Error{ErrorCode::InvalidArgument, "WAV data chunk contains zero samples"};

    std::vector<float> mono(src_count);
    const uint8_t* pcm = wav.data() + data_off;
    const float inv_norm = 1.0f / (32768.0f * static_cast<float>(channels));
    for (size_t i = 0; i < src_count; ++i)
    {
        float sum = 0.0f;
        for (uint16_t ch = 0; ch < channels; ++ch)
        {
            const uint16_t raw = read_le16(pcm + (i * channels + ch) * 2);
            const int16_t signed_v = static_cast<int16_t>(raw);
            sum += static_cast<float>(signed_v);
        }
        mono[i] = sum * inv_norm;
    }

    const uint32_t target_rate = 16000;
    std::vector<float> samples;
    if (sample_rate != target_rate)
    {
        const size_t new_len = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(src_count) * target_rate / sample_rate)));
        samples.resize(new_len);
        const double ratio = static_cast<double>(src_count) / static_cast<double>(new_len);
        for (size_t i = 0; i < new_len; ++i)
        {
            const double p = static_cast<double>(i) * ratio;
            const size_t i0 = std::min(src_count - 1, static_cast<size_t>(p));
            const size_t i1 = std::min(src_count - 1, i0 + 1);
            const float frac = static_cast<float>(p - static_cast<double>(i0));
            samples[i] = mono[i0] * (1.0f - frac) + mono[i1] * frac;
        }
    }
    else
    {
        samples.swap(mono);
    }

    const uint32_t win_len = 400;
    const uint32_t hop_len = 160;
    const uint32_t n_fft = 512;
    const uint32_t spec_bins = n_fft / 2 + 1;
    if (samples.size() < win_len)
        samples.resize(win_len, 0.0f);

    frames = static_cast<uint32_t>(1 + (samples.size() - win_len) / hop_len);

    std::vector<float> hann(win_len);
    const float two_pi = 6.28318530717958647692f;
    for (uint32_t i = 0; i < win_len; ++i)
        hann[i] = 0.5f - 0.5f * std::cos(two_pi * static_cast<float>(i) / static_cast<float>(win_len));

    const auto hz_to_mel = [](double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); };
    const auto mel_to_hz = [](double mel) { return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0); };
    const double mel_lo = hz_to_mel(0.0);
    const double mel_hi = hz_to_mel(static_cast<double>(target_rate) * 0.5);
    std::vector<double> hz_pts(mel_bins + 2);
    for (uint32_t m = 0; m < mel_bins + 2; ++m)
        hz_pts[m] = mel_to_hz(mel_lo + (mel_hi - mel_lo) * static_cast<double>(m) / static_cast<double>(mel_bins + 1));

    // Store [mel_bins, spec_bins] transposed for SIMD dot products.
    std::vector<float> fb(static_cast<size_t>(mel_bins) * spec_bins, 0.0f);
    for (uint32_t m = 0; m < mel_bins; ++m)
    {
        const double l = hz_pts[m];
        const double c = hz_pts[m + 1];
        const double r = hz_pts[m + 2];
        float* row = fb.data() + static_cast<size_t>(m) * spec_bins;
        for (uint32_t b = 0; b < spec_bins; ++b)
        {
            const double freq = (static_cast<double>(target_rate) * 0.5) * static_cast<double>(b) / static_cast<double>(spec_bins - 1);
            const double low = (freq - l) / std::max(1e-12, c - l);
            const double up = (r - freq) / std::max(1e-12, r - c);
            row[b] = static_cast<float>(std::max(0.0, std::min(low, up)));
        }
    }

    std::vector<float> mel_out(static_cast<size_t>(frames) * mel_bins);
    std::vector<float> re(n_fft);
    std::vector<float> im(n_fft);
    std::vector<float> power(spec_bins);
    for (uint32_t f = 0; f < frames; ++f)
    {
        const float* src = samples.data() + static_cast<size_t>(f) * hop_len;
        std::memset(re.data(), 0, n_fft * sizeof(float));
        std::memset(im.data(), 0, n_fft * sizeof(float));
        for (uint32_t i = 0; i < win_len; ++i)
            re[i] = src[i] * hann[i];
        fft_radix2(re.data(), im.data(), n_fft);
        for (uint32_t b = 0; b < spec_bins; ++b)
            power[b] = re[b] * re[b] + im[b] * im[b];
        float* dst = mel_out.data() + static_cast<size_t>(f) * mel_bins;
        for (uint32_t m = 0; m < mel_bins; ++m)
        {
            const float e = float_dot(power.data(), fb.data() + static_cast<size_t>(m) * spec_bins, spec_bins);
            dst[m] = std::log(std::max(e, 1e-6f));
        }
    }
    return mel_out;
}

static TensorData load_first(const SafetensorsArchive& archive, std::initializer_list<std::string> names)
{
    for (const std::string& name : names)
    {
        if (archive.contains_tensor(name))
        {
            TensorData t = load_mm_opt(archive, name);
            if (!t.shape.empty())
                return t;
        }
    }
    return {};
}

// 2D strided-2 convolution with unpacked F32 weights/norms and ReLU epilogue.
static Result<std::vector<float>> conv2d(const std::vector<float>& w,
                                         uint32_t out_c,
                                         uint32_t in_c,
                                         uint32_t k,
                                         const std::vector<float>& b,
                                         const std::vector<float>& nw,
                                         const std::vector<float>& nb,
                                         float eps,
                                         Span<const float> in,
                                         uint32_t in_h,
                                         uint32_t in_w,
                                         uint32_t& out_h,
                                         uint32_t& out_w)
{
    const uint32_t pad = k / 2;
    out_h = (in_h + 2 * pad - k) / 2 + 1;
    out_w = (in_w + 2 * pad - k) / 2 + 1;
    if (out_h == 0 || out_w == 0)
        return Error{ErrorCode::InvalidArgument, "audio input is too short for subsampling"};

    const bool has_bias = !b.empty();
    const bool has_norm = !nw.empty();
    const bool has_beta = !nb.empty();
    std::vector<float> out(static_cast<size_t>(out_c) * out_h * out_w, 0.0f);
    for (uint32_t oc = 0; oc < out_c; ++oc)
    {
        const float bias = has_bias ? b[oc] : 0.0f;
        for (uint32_t oh = 0; oh < out_h; ++oh)
        {
            for (uint32_t ow = 0; ow < out_w; ++ow)
            {
                float sum = bias;
                for (uint32_t ic = 0; ic < in_c; ++ic)
                {
                    for (uint32_t fh = 0; fh < k; ++fh)
                    {
                        const int64_t ih = static_cast<int64_t>(oh * 2 + fh) - static_cast<int64_t>(pad);
                        if (ih < 0 || ih >= static_cast<int64_t>(in_h))
                            continue;
                        for (uint32_t fw = 0; fw < k; ++fw)
                        {
                            const int64_t iw = static_cast<int64_t>(ow * 2 + fw) - static_cast<int64_t>(pad);
                            if (iw < 0 || iw >= static_cast<int64_t>(in_w))
                                continue;
                            const size_t in_idx = (static_cast<size_t>(ic) * in_h + static_cast<size_t>(ih)) * in_w + static_cast<size_t>(iw);
                            const size_t w_idx = ((static_cast<size_t>(oc) * in_c + ic) * k + fh) * k + fw;
                            sum += in[in_idx] * w[w_idx];
                        }
                    }
                }
                out[(static_cast<size_t>(oc) * out_h + oh) * out_w + ow] = sum;
            }
        }
    }

    if (has_norm)
    {
        for (uint32_t oh = 0; oh < out_h; ++oh)
        {
            for (uint32_t ow = 0; ow < out_w; ++ow)
            {
                float mean = 0.0f;
                for (uint32_t oc = 0; oc < out_c; ++oc)
                    mean += out[(static_cast<size_t>(oc) * out_h + oh) * out_w + ow];
                mean /= static_cast<float>(out_c);
                float var = 0.0f;
                for (uint32_t oc = 0; oc < out_c; ++oc)
                {
                    const float d = out[(static_cast<size_t>(oc) * out_h + oh) * out_w + ow] - mean;
                    var += d * d;
                }
                const float inv = 1.0f / std::sqrt(var / static_cast<float>(out_c) + eps);
                for (uint32_t oc = 0; oc < out_c; ++oc)
                {
                    const size_t idx = (static_cast<size_t>(oc) * out_h + oh) * out_w + ow;
                    const float beta = has_beta ? nb[oc] : 0.0f;
                    out[idx] = (out[idx] - mean) * inv * nw[oc] + beta;
                }
            }
        }
    }

    for (float& value : out)
        value = std::max(0.0f, value);
    return out;
}

static void run_ffw_half(const TensorData& pre_n,
                         const TensorData& w1,
                         const TensorData& b1,
                         const TensorData& w2,
                         const TensorData& b2,
                         const TensorData& post_n,
                         float eps,
                         float res_w,
                         uint64_t opt_flags,
                         ActivationBuffer& hidden,
                         ActivationBuffer& norm_buf,
                         ActivationBuffer& mid_buf,
                         ActivationBuffer& out_buf)
{
    mm_norm(VitNorm::Rms, pre_n, TensorData{}, eps, hidden, norm_buf);
    mm_linear(w1, b1, norm_buf, mid_buf, opt_flags);
    float_silu_inplace(mid_buf.row(0), static_cast<uint32_t>(mid_buf.values().size()));
    mm_linear(w2, b2, mid_buf, out_buf, opt_flags);
    if (!post_n.shape.empty())
        forward_rms_norm(out_buf, post_n, eps, out_buf, 0.0f);
    float_scaled_add(hidden.row(0), out_buf.row(0), res_w, static_cast<uint32_t>(hidden.values().size()));
}

Result<void> MmEngine::load_aud()
{
    if (m_aud_ready)
        return {};
    const AudCfg& a = m_cfg.aud;
    if (!a.enabled() || a.nh == 0 || a.dim % a.nh != 0 || a.mel_bins == 0 || a.conv_k == 0)
        return Error{ErrorCode::InvalidArgument, "invalid audio encoder configuration"};

    auto opened = SafetensorsArchive::open(m_root);
    if (!opened)
        return opened.error();
    const SafetensorsArchive& archive = opened.value();

    const std::string sub = "model.audio_tower.subsample_conv_projection.";
    TensorData c0 = load_first(archive, {sub + "conv_0.conv.weight", sub + "conv_0.weight"});
    TensorData c1 = load_first(archive, {sub + "conv_1.conv.weight", sub + "conv_1.weight"});
    auto ip = load_mm_req(archive, sub + "input_proj_linear.weight");
    if (c0.shape.size() != 4 || c1.shape.size() != 4 || c0.shape[2] != c0.shape[3] || c1.shape[2] != c1.shape[3] || !ip)
        return Error{ErrorCode::InvalidModel, "missing or invalid audio subsample weights"};

    m_c0_out = c0.shape[0];
    m_c0_k = c0.shape[2];
    m_c1_out = c1.shape[0];
    m_c1_k = c1.shape[2];
    unpack_f32(c0, m_c0_w);
    unpack_f32(load_first(archive, {sub + "conv_0.conv.bias", sub + "conv_0.bias"}), m_c0_b);
    unpack_f32(load_mm_opt(archive, sub + "conv_0.norm.weight"), m_n0_w);
    unpack_f32(load_mm_opt(archive, sub + "conv_0.norm.bias"), m_n0_b);

    unpack_f32(c1, m_c1_w);
    unpack_f32(load_first(archive, {sub + "conv_1.conv.bias", sub + "conv_1.bias"}), m_c1_b);
    unpack_f32(load_mm_opt(archive, sub + "conv_1.norm.weight"), m_n1_w);
    unpack_f32(load_mm_opt(archive, sub + "conv_1.norm.bias"), m_n1_b);

    m_aud_in_w = std::move(ip).value();
    m_aud_in_b = load_mm_opt(archive, sub + "input_proj_linear.bias");

    m_conformer.resize(a.depth);
    for (uint32_t i = 0; i < a.depth; ++i)
    {
        const std::string p = "model.audio_tower.conformer." + std::to_string(i) + ".";
        ConformerBlk& l = m_conformer[i];

        l.fs_n1 = load_mm_opt(archive, p + "ffw_layer_start.pre_layer_norm.weight");
        auto fs1 = load_mm_req(archive, p + "ffw_layer_start.ffw_layer_1.weight");
        auto fs2 = load_mm_req(archive, p + "ffw_layer_start.ffw_layer_2.weight");
        if (!fs1 || !fs2)
            return Error{ErrorCode::InvalidModel, "missing audio conformer start FFW under " + p};
        l.fs_w1 = std::move(fs1).value();
        l.fs_b1 = load_mm_opt(archive, p + "ffw_layer_start.ffw_layer_1.bias");
        l.fs_w2 = std::move(fs2).value();
        l.fs_b2 = load_mm_opt(archive, p + "ffw_layer_start.ffw_layer_2.bias");
        l.fs_n2 = load_mm_opt(archive, p + "ffw_layer_start.post_layer_norm.weight");

        l.at_n1 = load_mm_opt(archive, p + "attention.pre_attn_norm.weight");
        auto aq = load_mm_req(archive, p + "attention.attn.q_proj.weight");
        auto ak = load_mm_req(archive, p + "attention.attn.k_proj.weight");
        auto av = load_mm_req(archive, p + "attention.attn.v_proj.weight");
        auto ao = load_mm_req(archive, p + "attention.attn.o_proj.weight");
        if (!aq || !ak || !av || !ao)
            return Error{ErrorCode::InvalidModel, "missing audio conformer attention under " + p};
        l.at_qw = std::move(aq).value();
        l.at_kw = std::move(ak).value();
        l.at_vw = std::move(av).value();
        l.at_ow = std::move(ao).value();
        l.at_qb = load_mm_opt(archive, p + "attention.attn.q_proj.bias");
        l.at_kb = load_mm_opt(archive, p + "attention.attn.k_proj.bias");
        l.at_vb = load_mm_opt(archive, p + "attention.attn.v_proj.bias");
        l.at_ob = load_mm_opt(archive, p + "attention.attn.o_proj.bias");
        l.at_n2 = load_mm_opt(archive, p + "attention.post_norm.weight");

        l.lc_n1 = load_mm_opt(archive, p + "lconv1d.pre_layer_norm.weight");
        auto ls = load_mm_req(archive, p + "lconv1d.linear_start.weight");
        auto dw = load_mm_req(archive, p + "lconv1d.depthwise_conv1d.weight");
        auto le = load_mm_req(archive, p + "lconv1d.linear_end.weight");
        if (!ls || !dw || !le)
            return Error{ErrorCode::InvalidModel, "missing audio conformer lconv1d under " + p};
        l.lc_sw = std::move(ls).value();
        l.lc_sb = load_mm_opt(archive, p + "lconv1d.linear_start.bias");
        unpack_f32(dw.value(), l.lc_dw_f32);
        unpack_f32(load_mm_opt(archive, p + "lconv1d.depthwise_conv1d.bias"), l.lc_db_f32);
        l.lc_cn = load_mm_opt(archive, p + "lconv1d.conv_norm.weight");
        l.lc_ew = std::move(le).value();
        l.lc_eb = load_mm_opt(archive, p + "lconv1d.linear_end.bias");
        l.lc_n2 = load_mm_opt(archive, p + "lconv1d.post_layer_norm.weight");

        l.fe_n1 = load_mm_opt(archive, p + "ffw_layer_end.pre_layer_norm.weight");
        auto fe1 = load_mm_req(archive, p + "ffw_layer_end.ffw_layer_1.weight");
        auto fe2 = load_mm_req(archive, p + "ffw_layer_end.ffw_layer_2.weight");
        if (!fe1 || !fe2)
            return Error{ErrorCode::InvalidModel, "missing audio conformer end FFW under " + p};
        l.fe_w1 = std::move(fe1).value();
        l.fe_b1 = load_mm_opt(archive, p + "ffw_layer_end.ffw_layer_1.bias");
        l.fe_w2 = std::move(fe2).value();
        l.fe_b2 = load_mm_opt(archive, p + "ffw_layer_end.ffw_layer_2.bias");
        l.fe_n2 = load_mm_opt(archive, p + "ffw_layer_end.post_layer_norm.weight");
        l.fnorm = load_mm_opt(archive, p + "norm.weight");
    }

    m_aud_out_w = load_first(archive, {"model.embed_audio.embedding_projection.weight", "model.audio_tower.output_proj.weight"});
    if (m_aud_out_w.shape.empty())
        return Error{ErrorCode::InvalidModel, "missing audio output projection weight"};
    m_aud_out_b = load_first(archive, {"model.embed_audio.embedding_projection.bias", "model.audio_tower.output_proj.bias"});

    m_aud_ready = true;
    return {};
}

Result<AudOut> MmEngine::enc_mel(Span<const float> mel, uint32_t frames, uint32_t bins)
{
    m_mu.lock();
    Result<AudOut> result = Error{ErrorCode::InternalError, "Audio forward failed"};
    try
    {
        result = enc_mel_locked(mel, frames, bins);
    }
    catch (...)
    {
        m_mu.unlock();
        throw;
    }
    m_mu.unlock();
    return result;
}

Result<AudOut> MmEngine::enc_mel_locked(Span<const float> mel, uint32_t frames, uint32_t bins)
{
    auto st = load_aud();
    if (!st)
        return st.error();

    const AudCfg& a = m_cfg.aud;
    if (frames == 0 || bins != a.mel_bins || mel.size() != static_cast<size_t>(frames) * bins)
        return Error{ErrorCode::InvalidArgument, "audio feature dimensions do not match mel_bins"};

    try
    {
        uint32_t c0_h = 0, c0_w = 0, c1_h = 0, c1_w = 0;
        auto sub0 = conv2d(m_c0_w, m_c0_out, 1, m_c0_k, m_c0_b, m_n0_w, m_n0_b, a.eps,
                           mel, frames, bins, c0_h, c0_w);
        if (!sub0)
            return sub0.error();
        auto sub1 = conv2d(m_c1_w, m_c1_out, m_c0_out, m_c1_k, m_c1_b, m_n1_w, m_n1_b, a.eps,
                           Span<const float>(sub0.value()), c0_h, c0_w, c1_h, c1_w);
        if (!sub1)
            return sub1.error();

        const uint32_t seq_len = c1_h;
        const uint32_t flat_dim = m_c1_out * c1_w;
        if (m_aud_in_w.shape.size() != 2 || m_aud_in_w.shape[0] != a.dim || m_aud_in_w.shape[1] != flat_dim)
            return Error{ErrorCode::InvalidModel, "audio input projection dimension mismatch"};

        ActivationBuffer sub_flat(seq_len, flat_dim);
        for (uint32_t t = 0; t < seq_len; ++t)
        {
            float* dst = sub_flat.row(t);
            for (uint32_t c = 0; c < m_c1_out; ++c)
            {
                for (uint32_t w = 0; w < c1_w; ++w)
                    dst[c * c1_w + w] = sub1.value()[(static_cast<size_t>(c) * c1_h + t) * c1_w + w];
            }
        }

        ActivationBuffer hidden = mm_linear_alloc(m_aud_in_w, m_aud_in_b, sub_flat, m_opt);
        const uint32_t nh = a.nh;
        const uint32_t hd = a.dim / nh;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const float logit_cap = a.logit_cap;

        ActivationBuffer norm_buf(seq_len, a.dim);
        ActivationBuffer ffw_mid(seq_len, a.inter);
        ActivationBuffer ffw_out(seq_len, a.dim);
        ActivationBuffer q_buf(seq_len, a.dim);
        ActivationBuffer k_buf(seq_len, a.dim);
        ActivationBuffer v_buf(seq_len, a.dim);
        ActivationBuffer attn_buf(seq_len, a.dim);
        ActivationBuffer conv_glu(seq_len, 2 * a.dim);
        ActivationBuffer gated(seq_len, a.dim);
        ActivationBuffer depthwise(seq_len, a.dim);

        for (uint32_t li = 0; li < a.depth; ++li)
        {
            const ConformerBlk& l = m_conformer[li];
            run_ffw_half(l.fs_n1, l.fs_w1, l.fs_b1, l.fs_w2, l.fs_b2, l.fs_n2,
                         a.eps, a.res_w, m_opt, hidden, norm_buf, ffw_mid, ffw_out);

            mm_norm(VitNorm::Rms, l.at_n1, TensorData{}, a.eps, hidden, norm_buf);
            mm_linear(l.at_qw, l.at_qb, norm_buf, q_buf, m_opt);
            mm_linear(l.at_kw, l.at_kb, norm_buf, k_buf, m_opt);
            mm_linear(l.at_vw, l.at_vb, norm_buf, v_buf, m_opt);

            const size_t total_tasks = static_cast<size_t>(nh) * seq_len;
            const auto run_attn = [&](size_t t0, size_t t1, std::vector<float>& scores) {
                for (size_t task = t0; task < t1; ++task)
                {
                    const uint32_t h = static_cast<uint32_t>(task / seq_len);
                    const uint32_t q_pos = static_cast<uint32_t>(task % seq_len);
                    const uint32_t kb = (a.lctx > 0 && q_pos > a.lctx) ? (q_pos - a.lctx) : 0;
                    const uint32_t ke = a.rctx > 0 ? std::min(seq_len, q_pos + a.rctx + 1) : seq_len;
                    const uint32_t kc = ke - kb;
                    const float* q_vec = q_buf.row(q_pos) + static_cast<size_t>(h) * hd;

                    if (logit_cap > 0.0f)
                    {
                        for (uint32_t ki = 0; ki < kc; ++ki)
                        {
                            const float* k_vec = k_buf.row(kb + ki) + static_cast<size_t>(h) * hd;
                            const float s = float_dot(q_vec, k_vec, hd) * attn_scale;
                            scores[ki] = logit_cap * std::tanh(s / logit_cap);
                        }
                    }
                    else
                    {
                        for (uint32_t ki = 0; ki < kc; ++ki)
                        {
                            const float* k_vec = k_buf.row(kb + ki) + static_cast<size_t>(h) * hd;
                            scores[ki] = float_dot(q_vec, k_vec, hd) * attn_scale;
                        }
                    }
                    const float max_s = f32_scale_max(scores.data(), 1.0f, kc);
                    const float sum_w = f32_softmax(scores.data(), kc, max_s);
                    const float inv_w = sum_w > 0.0f ? (1.0f / sum_w) : 0.0f;

                    float* dst = attn_buf.row(q_pos) + static_cast<size_t>(h) * hd;
                    std::memset(dst, 0, static_cast<size_t>(hd) * sizeof(float));
                    for (uint32_t ki = 0; ki < kc; ++ki)
                    {
                        const float* v_vec = v_buf.row(kb + ki) + static_cast<size_t>(h) * hd;
                        float_scaled_add(dst, v_vec, scores[ki], hd);
                    }
                    float_scale_inplace(dst, inv_w, hd);
                }
            };

#if defined(_OPENMP)
            if (allow_openmp_parallel_region() && total_tasks >= 64)
            {
#pragma omp parallel
                {
                    std::vector<float> scores(seq_len);
                    const int threads = omp_get_num_threads();
                    const int tid = omp_get_thread_num();
                    const size_t chunk = (total_tasks + static_cast<size_t>(threads) - 1) / static_cast<size_t>(threads);
                    const size_t begin = static_cast<size_t>(tid) * chunk;
                    const size_t end = std::min(total_tasks, begin + chunk);
                    if (begin < end)
                        run_attn(begin, end, scores);
                }
            }
            else
            {
                std::vector<float> scores(seq_len);
                run_attn(0, total_tasks, scores);
            }
#else
            {
                std::vector<float> scores(seq_len);
                run_attn(0, total_tasks, scores);
            }
#endif

            mm_linear(l.at_ow, l.at_ob, attn_buf, ffw_out, m_opt);
            if (!l.at_n2.shape.empty())
                forward_rms_norm(ffw_out, l.at_n2, a.eps, ffw_out, 0.0f);
            add_batch_inplace(hidden, ffw_out);

            // Causal 1D depthwise conv block (LConv1d) with SIMD GLU.
            mm_norm(VitNorm::Rms, l.lc_n1, TensorData{}, a.eps, hidden, norm_buf);
            mm_linear(l.lc_sw, l.lc_sb, norm_buf, conv_glu, m_opt);
            for (size_t r = 0; r < seq_len; ++r)
                float_sigmoid_mul(gated.row(r), conv_glu.row(r) + a.dim, conv_glu.row(r), a.dim);

            const uint32_t kernel = a.conv_k;
            const bool has_bias = !l.lc_db_f32.empty();
            for (uint32_t r = 0; r < seq_len; ++r)
            {
                float* dst = depthwise.row(r);
                if (has_bias)
                    std::memcpy(dst, l.lc_db_f32.data(), a.dim * sizeof(float));
                else
                    std::memset(dst, 0, a.dim * sizeof(float));

                const uint32_t tap_begin = r >= kernel - 1 ? 0u : kernel - 1 - r;
                for (uint32_t tap = tap_begin; tap < kernel; ++tap)
                {
                    const size_t sr = static_cast<size_t>(r) - (kernel - 1 - tap);
                    const float* src = gated.row(sr);
                    const float* dw = l.lc_dw_f32.data() + tap;
                    for (uint32_t col = 0; col < a.dim; ++col)
                        dst[col] += src[col] * dw[static_cast<size_t>(col) * kernel];
                }
            }
            if (!l.lc_cn.shape.empty())
                forward_rms_norm(depthwise, l.lc_cn, a.eps, depthwise, 0.0f);
            float_silu_inplace(depthwise.row(0), seq_len * a.dim);
            mm_linear(l.lc_ew, l.lc_eb, depthwise, ffw_out, m_opt);
            if (!l.lc_n2.shape.empty())
                forward_rms_norm(ffw_out, l.lc_n2, a.eps, ffw_out, 0.0f);
            add_batch_inplace(hidden, ffw_out);

            run_ffw_half(l.fe_n1, l.fe_w1, l.fe_b1, l.fe_w2, l.fe_b2, l.fe_n2,
                         a.eps, a.res_w, m_opt, hidden, norm_buf, ffw_mid, ffw_out);

            if (!l.fnorm.shape.empty())
                forward_rms_norm(hidden, l.fnorm, a.eps, hidden, 0.0f);
        }

        mm_norm(VitNorm::Rms, TensorData{}, TensorData{}, a.eps, hidden, norm_buf);
        ActivationBuffer proj = mm_linear_alloc(m_aud_out_w, m_aud_out_b, norm_buf, m_opt);

        AudOut out;
        out.n_tok = seq_len;
        out.emb.assign(proj.values().begin(), proj.values().end());
        return out;
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, std::string("Audio forward failed: ") + error.what()};
    }
}

Result<AudOut> MmEngine::enc_wav(Span<const uint8_t> wav)
{
    uint32_t frames = 0;
    const uint32_t bins = m_cfg.aud.mel_bins;
    auto mel = wav_to_mel(wav, bins, frames);
    if (!mel)
        return mel.error();
    return enc_mel(mel.value(), frames, bins);
}

} // namespace moe
} // namespace ncnn
