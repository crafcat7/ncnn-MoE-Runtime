#include "multimodal/mm.h"

#include "kernels/bfloat16.h"
#include "kernels/ops.h"
#include "kernels/ops_internal.h"
#include "kernels/vector.h"
#include "models/safetensors.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

static Result<void> expect_shape(const TensorData& t, std::initializer_list<uint32_t> expected, const char* name)
{
    if (t.shape.size() != expected.size() || !std::equal(t.shape.begin(), t.shape.end(), expected.begin()))
        return Error{ErrorCode::InvalidModel, std::string("unexpected multimodal tensor shape: ") + name};
    return {};
}

static float gelu_erf(float x) noexcept
{
    return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f));
}

static void put_u16(uint8_t* p, uint16_t v) noexcept
{
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

static void put_u32(uint8_t* p, uint32_t v) noexcept
{
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

Result<BmpImg> read_bmp(Span<const uint8_t> data)
{
    if (data.size() < 54 || data[0] != 'B' || data[1] != 'M')
        return Error{ErrorCode::InvalidArgument, "input is not a valid BMP image"};
    const uint32_t pix_off = read_le32(data.data() + 10);
    const uint32_t dib_sz = read_le32(data.data() + 14);
    if (dib_sz < 40 || pix_off < 14 + dib_sz || pix_off > data.size())
        return Error{ErrorCode::InvalidArgument, "unsupported BMP header layout"};

    const int32_t raw_w = static_cast<int32_t>(read_le32(data.data() + 18));
    const int32_t raw_h = static_cast<int32_t>(read_le32(data.data() + 22));
    const uint16_t planes = read_le16(data.data() + 26);
    const uint16_t bpp = read_le16(data.data() + 28);
    const uint32_t comp = read_le32(data.data() + 30);
    if (raw_w <= 0 || raw_h == 0 || planes != 1 || (bpp != 24 && bpp != 32) || (comp != 0 && !(bpp == 32 && comp == 3)))
        return Error{ErrorCode::InvalidArgument, "BMP must be uncompressed 24-bit or 32-bit RGB"};

    const uint32_t w = static_cast<uint32_t>(raw_w);
    const uint32_t h = static_cast<uint32_t>(raw_h < 0 ? -static_cast<int64_t>(raw_h) : static_cast<int64_t>(raw_h));
    const bool top_down = raw_h < 0;
    const size_t ch = bpp / 8;
    const size_t stride = ((static_cast<size_t>(w) * ch + 3) / 4) * 4;
    if (pix_off + stride * h > data.size())
        return Error{ErrorCode::InvalidArgument, "truncated BMP pixel payload"};

    BmpImg img;
    img.w = w;
    img.h = h;
    img.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (uint32_t y = 0; y < h; ++y)
    {
        const uint32_t sy = top_down ? y : (h - 1 - y);
        const uint8_t* src = data.data() + pix_off + static_cast<size_t>(sy) * stride;
        uint8_t* dst = img.rgb.data() + static_cast<size_t>(y) * w * 3;
        for (uint32_t x = 0; x < w; ++x)
        {
            dst[x * 3 + 0] = src[x * ch + 2];
            dst[x * 3 + 1] = src[x * ch + 1];
            dst[x * 3 + 2] = src[x * ch + 0];
        }
    }
    return img;
}

Result<std::vector<uint8_t>> write_bmp(uint32_t w, uint32_t h, Span<const uint8_t> rgb)
{
    if (w == 0 || h == 0 || rgb.size() != static_cast<size_t>(w) * h * 3)
        return Error{ErrorCode::InvalidArgument, "invalid RGB buffer dimensions for BMP"};
    const size_t stride = ((static_cast<size_t>(w) * 3 + 3) / 4) * 4;
    const size_t img_bytes = stride * h;
    std::vector<uint8_t> out(54 + img_bytes, 0);
    out[0] = 'B';
    out[1] = 'M';
    put_u32(out.data() + 2, static_cast<uint32_t>(out.size()));
    put_u32(out.data() + 10, 54);
    put_u32(out.data() + 14, 40);
    put_u32(out.data() + 18, w);
    put_u32(out.data() + 22, h);
    put_u16(out.data() + 26, 1);
    put_u16(out.data() + 28, 24);
    put_u32(out.data() + 34, static_cast<uint32_t>(img_bytes));

    for (uint32_t y = 0; y < h; ++y)
    {
        const uint32_t sy = h - 1 - y;
        const uint8_t* src = rgb.data() + static_cast<size_t>(sy) * w * 3;
        uint8_t* dst = out.data() + 54 + static_cast<size_t>(y) * stride;
        for (uint32_t x = 0; x < w; ++x)
        {
            dst[x * 3 + 0] = src[x * 3 + 2];
            dst[x * 3 + 1] = src[x * 3 + 1];
            dst[x * 3 + 2] = src[x * 3 + 0];
        }
    }
    return out;
}

static float cubic_catmull(float x) noexcept
{
    const float ax = std::fabs(x);
    if (ax <= 1.0f)
        return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
    if (ax < 2.0f)
        return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
    return 0.0f;
}

// Resizes uint8 RGB [src_h, src_w, 3] into float [dst_h, dst_w, 3] in [0, 1].
static std::vector<float> resize_bicubic(const BmpImg& src, uint32_t dst_w, uint32_t dst_h)
{
    if (src.w == dst_w && src.h == dst_h)
    {
        std::vector<float> exact(src.rgb.size());
        const float inv = 1.0f / 255.0f;
        for (size_t i = 0; i < exact.size(); ++i)
            exact[i] = static_cast<float>(src.rgb[i]) * inv;
        return exact;
    }

    const uint32_t sw = src.w;
    const uint32_t sh = src.h;
    std::vector<float> tmp(static_cast<size_t>(sh) * dst_w * 3, 0.0f);
    const float scale_x = static_cast<float>(sw) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(sh) / static_cast<float>(dst_h);

    for (uint32_t x = 0; x < dst_w; ++x)
    {
        const float cx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
        const int32_t ix = static_cast<int32_t>(std::floor(cx));
        float w_tap[4];
        int32_t x_idx[4];
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k)
        {
            const int32_t sx = ix - 1 + k;
            w_tap[k] = cubic_catmull(cx - static_cast<float>(sx));
            wsum += w_tap[k];
            x_idx[k] = clamp_i32(sx, 0, static_cast<int32_t>(sw) - 1);
        }
        const float norm = wsum != 0.0f ? (1.0f / (wsum * 255.0f)) : (1.0f / 255.0f);
        for (uint32_t y = 0; y < sh; ++y)
        {
            const uint8_t* row = src.rgb.data() + static_cast<size_t>(y) * sw * 3;
            float* dst = tmp.data() + (static_cast<size_t>(y) * dst_w + x) * 3;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            for (int k = 0; k < 4; ++k)
            {
                const uint8_t* p = row + static_cast<size_t>(x_idx[k]) * 3;
                c0 += w_tap[k] * static_cast<float>(p[0]);
                c1 += w_tap[k] * static_cast<float>(p[1]);
                c2 += w_tap[k] * static_cast<float>(p[2]);
            }
            dst[0] = c0 * norm;
            dst[1] = c1 * norm;
            dst[2] = c2 * norm;
        }
    }

    std::vector<float> out(static_cast<size_t>(dst_h) * dst_w * 3, 0.0f);
    for (uint32_t y = 0; y < dst_h; ++y)
    {
        const float cy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int32_t iy = static_cast<int32_t>(std::floor(cy));
        float w_tap[4];
        int32_t y_idx[4];
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k)
        {
            const int32_t sy = iy - 1 + k;
            w_tap[k] = cubic_catmull(cy - static_cast<float>(sy));
            wsum += w_tap[k];
            y_idx[k] = clamp_i32(sy, 0, static_cast<int32_t>(sh) - 1);
        }
        const float norm = wsum != 0.0f ? (1.0f / wsum) : 1.0f;
        float* dst = out.data() + static_cast<size_t>(y) * dst_w * 3;
        for (uint32_t x = 0; x < dst_w; ++x)
        {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            for (int k = 0; k < 4; ++k)
            {
                const float* p = tmp.data() + (static_cast<size_t>(y_idx[k]) * dst_w + x) * 3;
                c0 += w_tap[k] * p[0];
                c1 += w_tap[k] * p[1];
                c2 += w_tap[k] * p[2];
            }
            dst[x * 3 + 0] = clamp_f32(c0 * norm, 0.0f, 1.0f);
            dst[x * 3 + 1] = clamp_f32(c1 * norm, 0.0f, 1.0f);
            dst[x * 3 + 2] = clamp_f32(c2 * norm, 0.0f, 1.0f);
        }
    }
    return out;
}

static Result<std::pair<uint32_t, uint32_t>> smart_resize_dims(uint32_t h,
                                                               uint32_t w,
                                                               uint32_t factor,
                                                               uint32_t min_px,
                                                               uint32_t max_px)
{
    if (h == 0 || w == 0 || factor == 0)
        return Error{ErrorCode::InvalidArgument, "image dimensions and factor must be positive"};
    const double hi = static_cast<double>(std::max(h, w));
    const double lo = static_cast<double>(std::min(h, w));
    if (hi / lo > 200.0)
        return Error{ErrorCode::InvalidArgument, "image aspect ratio exceeds 200:1"};

    const double f = static_cast<double>(factor);
    uint32_t hb = std::max(factor, static_cast<uint32_t>(std::llround(static_cast<double>(h) / f)) * factor);
    uint32_t wb = std::max(factor, static_cast<uint32_t>(std::llround(static_cast<double>(w) / f)) * factor);
    const uint64_t area = static_cast<uint64_t>(hb) * wb;
    if (max_px != 0 && area > max_px)
    {
        const double beta = std::sqrt(static_cast<double>(h) * w / static_cast<double>(max_px));
        hb = std::max(factor, static_cast<uint32_t>(std::floor(static_cast<double>(h) / beta / f)) * factor);
        wb = std::max(factor, static_cast<uint32_t>(std::floor(static_cast<double>(w) / beta / f)) * factor);
    }
    else if (min_px != 0 && area < min_px)
    {
        const double beta = std::sqrt(static_cast<double>(min_px) / (static_cast<double>(h) * w));
        hb = std::max(factor, static_cast<uint32_t>(std::ceil(static_cast<double>(h) / f * beta)) * factor);
        wb = std::max(factor, static_cast<uint32_t>(std::ceil(static_cast<double>(w) / f * beta)) * factor);
    }
    return std::make_pair(hb, wb);
}

static Result<std::pair<uint32_t, uint32_t>> gemma4_target_dims(uint32_t h,
                                                                uint32_t w,
                                                                uint32_t patch,
                                                                uint32_t max_patches,
                                                                uint32_t merge)
{
    const uint64_t target_px = static_cast<uint64_t>(max_patches) * patch * patch;
    const double factor = std::sqrt(static_cast<double>(target_px) / static_cast<double>(std::max<uint64_t>(1, static_cast<uint64_t>(h) * w)));
    const uint32_t side = std::max<uint32_t>(1, merge) * patch;
    uint32_t th = static_cast<uint32_t>(std::floor((factor * h) / side)) * side;
    uint32_t tw = static_cast<uint32_t>(std::floor((factor * w) / side)) * side;
    if (th == 0 && tw == 0)
        return Error{ErrorCode::InvalidArgument, "image cannot fit Gemma-4 patch budget"};
    if (th == 0)
    {
        th = side;
        tw = std::max(side, static_cast<uint32_t>(std::floor(static_cast<double>(target_px / th) / side)) * side);
    }
    else if (tw == 0)
    {
        tw = side;
        th = std::max(side, static_cast<uint32_t>(std::floor(static_cast<double>(target_px / tw) / side)) * side);
    }
    while ((th / patch) * (tw / patch) > max_patches)
    {
        if (th >= tw && th > side)
            th -= side;
        else if (tw > side)
            tw -= side;
        else
            break;
    }
    return std::make_pair(th, tw);
}

Result<void> MmEngine::load_cb(const SafetensorsArchive& archive)
{
    if (m_cb_ready)
        return {};
    const VitCfg& v = m_cfg.vit;
    auto emb = load_mm_req(archive, "quantize.embedding.weight");
    if (!emb)
        return emb.error();
    auto st = expect_shape(emb.value(), {v.cb_sz, v.cb_dim}, "quantize.embedding.weight");
    if (!st)
        return st.error();
    unpack_f32(emb.value(), m_cb_f32);
    if (v.cb_l2)
    {
        for (uint32_t r = 0; r < v.cb_sz; ++r)
            float_l2_scale_inplace(m_cb_f32.data() + static_cast<size_t>(r) * v.cb_dim, 1e-12f, v.cb_dim);
    }
    m_cb_ready = true;
    return {};
}

// Loads a table of required tensors into their destination fields.
static Result<void> load_tensors(const SafetensorsArchive& archive,
                                 Span<const std::pair<std::string, TensorData*>> items,
                                 bool allow_quant = false)
{
    for (const auto& item : items)
    {
        auto tensor = load_mm_req(archive, item.first, allow_quant);
        if (!tensor)
            return tensor.error();
        *item.second = std::move(tensor).value();
    }
    return {};
}

static Result<TensorData> interleave_qwen_patch(const TensorData& w0, const TensorData& w1, const VitCfg& v)
{
    if (w0.dtype != w1.dtype || (w0.dtype != DType::BFloat16 && w0.dtype != DType::Float32))
        return Error{ErrorCode::InvalidModel, "mmproj temporal patch weights must match BF16/F32 dtype"};
    const size_t p2 = static_cast<size_t>(v.patch) * v.patch;
    const size_t n = static_cast<size_t>(v.dim) * 3 * p2;
    if (w0.element_count() != n || w1.element_count() != n)
        return Error{ErrorCode::InvalidModel, "mmproj temporal patch weight size mismatch"};

    TensorData out;
    out.dtype = w0.dtype;
    out.shape = {v.dim, v.patch_cols()};
    const bool f32 = w0.dtype == DType::Float32;
    const size_t p2b = p2 * (f32 ? sizeof(float) : sizeof(uint16_t));
    if (f32)
        out.float32_data.resize(n * 2);
    else
        out.bfloat16_data.resize(n * 2);
    const uint8_t* p0 = f32 ? reinterpret_cast<const uint8_t*>(w0.float32_values().data())
                            : reinterpret_cast<const uint8_t*>(w0.bfloat16_values().data());
    const uint8_t* p1 = f32 ? reinterpret_cast<const uint8_t*>(w1.float32_values().data())
                            : reinterpret_cast<const uint8_t*>(w1.bfloat16_values().data());
    uint8_t* dst = f32 ? reinterpret_cast<uint8_t*>(out.float32_data.data())
                       : reinterpret_cast<uint8_t*>(out.bfloat16_data.data());
    for (uint32_t o = 0; o < v.dim; ++o)
    {
        for (uint32_t c = 0; c < 3; ++c)
        {
            const size_t src = (static_cast<size_t>(o) * 3 + c) * p2b;
            const size_t d = (static_cast<size_t>(o) * 6 + c * 2) * p2b;
            std::memcpy(dst + d, p0 + src, p2b);
            std::memcpy(dst + d + p2b, p1 + src, p2b);
        }
    }
    return out;
}

// Loads one L24SQ encoder or decoder block stack; both share tensor names and
// differ only by the checkpoint prefix.
Result<void> MmEngine::load_l24sq_blocks(const SafetensorsArchive& archive,
                                         const std::string& prefix,
                                         std::vector<VitBlk>& blocks)
{
    blocks.resize(m_cfg.vit.depth);
    for (uint32_t index = 0; index < m_cfg.vit.depth; ++index)
    {
        const std::string base = prefix + std::to_string(index) + ".";
        VitBlk& block = blocks[index];
        const std::pair<std::string, TensorData*> items[] = {
            {base + "norm1.weight", &block.n1_w},
            {base + "attn.q_proj.weight", &block.q_w},
            {base + "attn.k_proj.weight", &block.k_w},
            {base + "attn.v_proj.weight", &block.v_w},
            {base + "attn.out_proj.weight", &block.o_w},
            {base + "norm2.weight", &block.n2_w},
            {base + "mlp.gate_proj.weight", &block.gate_w},
            {base + "mlp.up_proj.weight", &block.up_w},
            {base + "mlp.down_proj.weight", &block.fc2_w},
        };
        auto loaded = load_tensors(archive, items);
        if (!loaded)
            return loaded.error();
    }
    return {};
}

Result<void> MmEngine::load_l24sq_enc(const SafetensorsArchive& archive)
{
    const VitCfg& v = m_cfg.vit;
    auto cb = load_cb(archive);
    if (!cb)
        return cb.error();

    auto pw = load_mm_req(archive, "encoder.patch_embed.weight");
    if (!pw)
        return pw.error();
    if (pw.value().shape.size() != 4 || pw.value().shape[0] != v.dim)
        return Error{ErrorCode::InvalidModel, "unexpected L24SQ encoder.patch_embed.weight shape"};
    pw.value().shape = {v.dim, 3 * v.patch * v.patch};
    m_patch_w = std::move(pw).value();
    m_patch_b = load_mm_opt(archive, "encoder.patch_embed.bias");

    m_vit_spec = {v.depth, v.dim, v.nh, v.nh, v.dim / v.nh, v.inter, v.eps,
                  VitNorm::Rms, VitMlp::SwiGlu, VitHeadNorm::None, VitQkv::Split,
                  VitRes::Pre, VitScale::InvSqrt, VitRope::Axial2D};
    auto blocks = load_l24sq_blocks(archive, "encoder.blocks.", m_vit_blocks);
    if (!blocks)
        return blocks.error();

    const std::pair<std::string, TensorData*> items[] = {
        {"encoder.norm.weight", &m_post_nw},
        {"quant_embed.weight", &m_qemb_w},
    };
    auto loaded = load_tensors(archive, items);
    if (!loaded)
        return loaded.error();
    m_qemb_b = load_mm_opt(archive, "quant_embed.bias");
    return {};
}

Result<void> MmEngine::load_qwen_enc(const SafetensorsArchive& archive)
{
    const VitCfg& v = m_cfg.vit;
    auto pw = load_mm_req(archive, "model.visual.patch_embed.proj.weight");
    auto pb = load_mm_req(archive, "model.visual.patch_embed.proj.bias");
    auto pos = load_mm_req(archive, "model.visual.pos_embed.weight");
    if (!pw || !pb || !pos)
        return Error{ErrorCode::InvalidModel, "missing Qwen vision patch/pos weights"};
    if ((pw.value().shape.size() != 2 && pw.value().shape.size() != 4 && pw.value().shape.size() != 5) || pw.value().shape[0] != v.dim)
        return Error{ErrorCode::InvalidModel, "unexpected Qwen patch weight shape"};
    TensorData pw1 = load_mm_opt(archive, "model.visual.patch_embed.proj.weight.1");
    if (!pw1.shape.empty())
    {
        if (v.tp != 2)
            return Error{ErrorCode::InvalidModel, "unexpected temporal patch slice for Qwen vision"};
        auto merged_pw = interleave_qwen_patch(pw.value(), pw1, v);
        if (!merged_pw)
            return merged_pw.error();
        m_patch_w = std::move(merged_pw).value();
    }
    else
    {
        uint64_t cols = 1;
        for (size_t dim = 1; dim < pw.value().shape.size(); ++dim)
            cols *= pw.value().shape[dim];
        if (cols != v.patch_cols())
            return Error{ErrorCode::InvalidModel, "Qwen patch column count mismatch"};
        pw.value().shape = {v.dim, static_cast<uint32_t>(cols)};
        m_patch_w = std::move(pw).value();
    }
    auto st = expect_shape(pb.value(), {v.dim}, "patch_embed.proj.bias");
    if (!st)
        return st.error();
    st = expect_shape(pos.value(), {v.pos_sz, v.dim}, "pos_embed.weight");
    if (!st)
        return st.error();
    m_patch_b = std::move(pb).value();
    unpack_f32(pos.value(), m_pos_f32);

    m_vit_spec = {v.depth, v.dim, v.nh, v.nh, v.dim / v.nh, v.inter, v.eps,
                  VitNorm::Layer, VitMlp::GeluTanh, VitHeadNorm::None, VitQkv::Fused,
                  VitRes::Pre, VitScale::InvSqrt, VitRope::Qwen2D};
    m_vit_blocks.resize(v.depth);
    for (uint32_t index = 0; index < v.depth; ++index)
    {
        const std::string base = "model.visual.blocks." + std::to_string(index) + ".";
        VitBlk& block = m_vit_blocks[index];
        const std::pair<std::string, TensorData*> dense[] = {
            {base + "norm1.weight", &block.n1_w},
            {base + "norm1.bias", &block.n1_b},
            {base + "norm2.weight", &block.n2_w},
            {base + "norm2.bias", &block.n2_b},
            {base + "attn.qkv.bias", &block.qkv_b},
            {base + "attn.proj.bias", &block.o_b},
            {base + "mlp.linear_fc1.bias", &block.fc1_b},
            {base + "mlp.linear_fc2.bias", &block.fc2_b},
        };
        auto loaded = load_tensors(archive, dense, false);
        if (!loaded)
            return loaded.error();
        const std::pair<std::string, TensorData*> linear[] = {
            {base + "attn.qkv.weight", &block.qkv_w},
            {base + "attn.proj.weight", &block.o_w},
            {base + "mlp.linear_fc1.weight", &block.fc1_w},
            {base + "mlp.linear_fc2.weight", &block.fc2_w},
        };
        loaded = load_tensors(archive, linear, true);
        if (!loaded)
            return loaded.error();
    }

    const uint32_t merge_cols = v.dim * v.merge * v.merge;
    const std::pair<std::string, TensorData*> merger_dense[] = {
        {"model.visual.merger.norm.weight", &m_post_nw},
        {"model.visual.merger.norm.bias", &m_post_nb},
        {"model.visual.merger.linear_fc1.bias", &m_mfc1_b},
        {"model.visual.merger.linear_fc2.bias", &m_mfc2_b},
    };
    auto loaded = load_tensors(archive, merger_dense, false);
    if (!loaded)
        return loaded.error();
    const std::pair<std::string, TensorData*> merger_linear[] = {
        {"model.visual.merger.linear_fc1.weight", &m_mfc1_w},
        {"model.visual.merger.linear_fc2.weight", &m_mfc2_w},
    };
    loaded = load_tensors(archive, merger_linear, true);
    if (!loaded)
        return loaded.error();
    st = expect_shape(m_mfc1_w, {merge_cols, merge_cols}, "merger.linear_fc1.weight");
    if (!st)
        return st.error();
    st = expect_shape(m_mfc2_w, {v.out_dim, merge_cols}, "merger.linear_fc2.weight");
    if (!st)
        return st.error();
    return {};
}

Result<void> MmEngine::load_gemma4_enc(const SafetensorsArchive& archive)
{
    const VitCfg& v = m_cfg.vit;
    auto pw = load_mm_req(archive, "model.vision_tower.patch_embedder.input_proj.weight");
    auto pt = load_mm_req(archive, "model.vision_tower.patch_embedder.position_embedding_table");
    auto proj = load_mm_req(archive, "model.embed_vision.embedding_projection.weight");
    if (!pw || !pt || !proj)
        return Error{ErrorCode::InvalidModel, "missing Gemma-4 vision weights"};
    auto st = expect_shape(pw.value(), {v.dim, v.patch_cols()}, "patch_embedder.input_proj.weight");
    if (!st)
        return st.error();
    st = expect_shape(pt.value(), {2, v.pos_sz, v.dim}, "position_embedding_table");
    if (!st)
        return st.error();
    st = expect_shape(proj.value(), {v.out_dim, v.dim}, "embed_vision");
    if (!st)
        return st.error();
    m_patch_w = std::move(pw).value();
    unpack_f32(pt.value(), m_pos_f32);
    m_proj_w = std::move(proj).value();
    unpack_f32(load_mm_opt(archive, "model.vision_tower.std_bias"), m_std_b_f32);
    unpack_f32(load_mm_opt(archive, "model.vision_tower.std_scale"), m_std_s_f32);

    m_vit_spec = {v.depth, v.dim, v.nh, v.kv_nh, v.hd, v.inter, v.eps,
                  VitNorm::Rms, VitMlp::GeGlu, VitHeadNorm::QkVNoScale, VitQkv::Split,
                  VitRes::PrePost, VitScale::Unity, VitRope::Axial2D};
    m_vit_blocks.resize(v.depth);
    for (uint32_t index = 0; index < v.depth; ++index)
    {
        const std::string base = "model.vision_tower.encoder.layers." + std::to_string(index) + ".";
        VitBlk& block = m_vit_blocks[index];
        TensorData qn_raw;
        TensorData kn_raw;
        const std::pair<std::string, TensorData*> items[] = {
            {base + "input_layernorm.weight", &block.n1_w},
            {base + "self_attn.q_proj.linear.weight", &block.q_w},
            {base + "self_attn.k_proj.linear.weight", &block.k_w},
            {base + "self_attn.v_proj.linear.weight", &block.v_w},
            {base + "self_attn.o_proj.linear.weight", &block.o_w},
            {base + "self_attn.q_norm.weight", &qn_raw},
            {base + "self_attn.k_norm.weight", &kn_raw},
            {base + "post_attention_layernorm.weight", &block.pan_w},
            {base + "pre_feedforward_layernorm.weight", &block.n2_w},
            {base + "mlp.gate_proj.linear.weight", &block.gate_w},
            {base + "mlp.up_proj.linear.weight", &block.up_w},
            {base + "mlp.down_proj.linear.weight", &block.fc2_w},
            {base + "post_feedforward_layernorm.weight", &block.pfn_w},
        };
        auto loaded = load_tensors(archive, items);
        if (!loaded)
            return loaded.error();
        unpack_f32(qn_raw, block.qn_f32);
        unpack_f32(kn_raw, block.kn_f32);
    }
    return {};
}

Result<void> MmEngine::load_deepseek_enc(const SafetensorsArchive& archive)
{
    const VitCfg& v = m_cfg.vit;
    auto pw = load_mm_req(archive, "model.vision.patch_embed.proj.weight");
    if (!pw)
        return pw.error();
    if (pw.value().shape.size() == 4)
    {
        if (pw.value().shape[0] != v.dim)
            return Error{ErrorCode::InvalidModel, "unexpected DeepSeek-V4 patch embedding shape"};
        pw.value().shape = {v.dim, 3 * v.patch * v.patch};
    }
    auto st = expect_shape(pw.value(), {v.dim, v.patch_cols()}, "model.vision.patch_embed.proj.weight");
    if (!st)
        return st.error();
    m_patch_w = std::move(pw).value();
    m_patch_b = load_mm_opt(archive, "model.vision.patch_embed.proj.bias");

    m_vit_spec = {v.depth, v.dim, v.nh, v.nh, v.dim / v.nh, v.inter, v.eps,
                  VitNorm::Rms, VitMlp::SwiGlu, VitHeadNorm::None, VitQkv::Fused,
                  VitRes::Pre, VitScale::InvSqrt, VitRope::Axial2D};
    m_vit_blocks.resize(v.depth);
    for (uint32_t index = 0; index < v.depth; ++index)
    {
        const std::string base = "model.vision.blocks." + std::to_string(index) + ".";
        VitBlk& block = m_vit_blocks[index];
        const std::pair<std::string, TensorData*> dense[] = {
            {base + "norm1.weight", &block.n1_w},
            {base + "norm2.weight", &block.n2_w},
        };
        auto loaded = load_tensors(archive, dense, false);
        if (!loaded)
            return loaded.error();
        const std::pair<std::string, TensorData*> linear[] = {
            {base + "attn.qkv.weight", &block.qkv_w},
            {base + "attn.proj.weight", &block.o_w},
            {base + "mlp.gate_proj.weight", &block.gate_w},
            {base + "mlp.up_proj.weight", &block.up_w},
            {base + "mlp.down_proj.weight", &block.fc2_w},
        };
        loaded = load_tensors(archive, linear, true);
        if (!loaded)
            return loaded.error();
        block.n1_b = load_mm_opt(archive, base + "norm1.bias");
        block.n2_b = load_mm_opt(archive, base + "norm2.bias");
        block.qkv_b = load_mm_opt(archive, base + "attn.qkv.bias");
        block.o_b = load_mm_opt(archive, base + "attn.proj.bias");
    }
    // The first block's bias presence selects the normalization variant.
    if (!m_vit_blocks.empty() && !m_vit_blocks[0].n1_b.shape.empty())
        m_vit_spec.norm = VitNorm::Layer;

    m_post_nw = load_mm_opt(archive, "model.vision.norm.weight");
    m_post_nb = load_mm_opt(archive, "model.vision.norm.bias");

    const std::pair<std::string, TensorData*> aligner[] = {
        {"model.aligner.w1.weight", &m_mfc1_w},
        {"model.aligner.w2.weight", &m_mfc2_w},
    };
    auto loaded = load_tensors(archive, aligner, true);
    if (!loaded)
        return loaded.error();
    m_mfc1_b = load_mm_opt(archive, "model.aligner.w1.bias");
    m_mfc2_b = load_mm_opt(archive, "model.aligner.w2.bias");
    return {};
}

Result<void> MmEngine::load_vis_enc()
{
    if (m_enc_ready)
        return {};
    const VitCfg& v = m_cfg.vit;
    if (!v.enabled())
        return Error{ErrorCode::UnsupportedModel, "model does not configure a vision encoder"};

    if (v.arch == VisArch::L24sq)
    {
        const FilePath tok = m_root / "Nemotron-Labs-Image-Tokenizer" / "model.safetensors";
        auto opened = SafetensorsArchive::open_file(tok);
        if (!opened)
            return opened.error();
        auto loaded = load_l24sq_enc(opened.value());
        if (!loaded)
            return loaded.error();
        m_enc_ready = true;
        return {};
    }

    auto opened = SafetensorsArchive::open(m_root);
    if (!opened)
        return opened.error();
    const SafetensorsArchive& ar = opened.value();

    if (v.arch == VisArch::Qwen)
    {
        auto loaded = load_qwen_enc(ar);
        if (!loaded)
            return loaded.error();
        m_enc_ready = true;
        return {};
    }

    if (v.arch == VisArch::Gemma4)
    {
        auto loaded = load_gemma4_enc(ar);
        if (!loaded)
            return loaded.error();
        m_enc_ready = true;
        return {};
    }

    if (v.arch == VisArch::DeepSeek)
    {
        auto loaded = load_deepseek_enc(ar);
        if (!loaded)
            return loaded.error();
        m_enc_ready = true;
        return {};
    }

    return Error{ErrorCode::UnsupportedModel, "unsupported vision encoder architecture"};
}

Result<void> MmEngine::load_vis_dec()
{
    if (m_dec_ready)
        return {};
    const VitCfg& v = m_cfg.vit;
    if (v.arch != VisArch::L24sq || !v.enabled())
        return Error{ErrorCode::UnsupportedModel, "model does not support native image decoding"};

    const FilePath tok = m_root / "Nemotron-Labs-Image-Tokenizer" / "model.safetensors";
    auto opened = SafetensorsArchive::open_file(tok);
    if (!opened)
        return opened.error();
    const SafetensorsArchive& ar = opened.value();
    auto cb = load_cb(ar);
    if (!cb)
        return cb.error();

    auto pq = load_mm_req(ar, "post_quant_embed.weight");
    if (!pq)
        return pq.error();
    m_pq_w = std::move(pq).value();
    m_pq_b = load_mm_opt(ar, "post_quant_embed.bias");

    m_dec_spec = {v.depth, v.dim, v.nh, v.nh, v.dim / v.nh, v.inter, v.eps,
                  VitNorm::Rms, VitMlp::SwiGlu, VitHeadNorm::None, VitQkv::Split,
                  VitRes::Pre, VitScale::InvSqrt, VitRope::Axial2D};

    m_dec_blocks.resize(v.depth);
    auto blocks = load_l24sq_blocks(ar, "decoder.blocks.", m_dec_blocks);
    if (!blocks)
        return blocks.error();

    auto dn = load_mm_req(ar, "decoder.norm.weight");
    auto co = load_mm_req(ar, "decoder.conv_out.weight");
    if (!dn || !co)
        return Error{ErrorCode::InvalidModel, "missing L24SQ decoder output weights"};
    m_dec_nw = std::move(dn).value();
    m_cout_w = std::move(co).value();
    m_cout_b = load_mm_opt(ar, "decoder.conv_out.bias");
    if (v.use_ffn)
    {
        auto fw = load_mm_req(ar, "decoder.ffn.0.weight");
        if (!fw)
            return fw.error();
        m_ffn_w = std::move(fw).value();
        m_ffn_b = load_mm_opt(ar, "decoder.ffn.0.bias");
    }
    m_dec_ready = true;
    return {};
}

Result<VisOut> MmEngine::enc_patches(Span<const float> patches,
                                     Span<const int32_t> pos,
                                     uint32_t t,
                                     uint32_t h,
                                     uint32_t w)
{
    m_mu.lock();
    Result<VisOut> result = Error{ErrorCode::InternalError, "Vision forward failed"};
    try
    {
        result = enc_patches_locked(patches, pos, t, h, w);
    }
    catch (...)
    {
        m_mu.unlock();
        throw;
    }
    m_mu.unlock();
    return result;
}

Result<VisOut> MmEngine::enc_patches_locked(Span<const float> patches,
                                            Span<const int32_t> pos,
                                            uint32_t t,
                                            uint32_t h,
                                            uint32_t w)
{
    auto st = load_vis_enc();
    if (!st)
        return st.error();

    switch (m_cfg.vit.arch)
    {
    case VisArch::Qwen:
        return enc_qwen(patches, t, h, w);
    case VisArch::Gemma4:
        return enc_gemma4(patches, pos, h, w);
    case VisArch::DeepSeek:
        return enc_deepseek(patches, h, w);
    case VisArch::L24sq:
        return enc_l24sq(patches, h, w);
    default:
        return Error{ErrorCode::UnsupportedModel, "unsupported vision encoder architecture"};
    }
}

Result<VisOut> MmEngine::enc_qwen(Span<const float> patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w)
{
    const VitCfg& v = m_cfg.vit;
    if (grid_t == 0 || grid_h == 0 || grid_w == 0)
        return Error{ErrorCode::InvalidArgument, "vision grid dimensions must be positive"};
    if (grid_h % v.merge != 0 || grid_w % v.merge != 0)
        return Error{ErrorCode::InvalidArgument, "vision grid must contain complete merge blocks"};
    const size_t rows = static_cast<size_t>(grid_t) * grid_h * grid_w;
    const uint32_t patch_cols = v.patch_cols();
    if (patches.size() != rows * patch_cols)
        return Error{ErrorCode::InvalidArgument, "patch count does not match vision grid"};

    const uint32_t hidden = v.dim;
    const uint32_t hd = hidden / v.nh;
    const uint32_t rope_half = hd / 2;
    const uint32_t inv_cnt = rope_half / 2;
    if (inv_cnt == 0 || rope_half * 2 != hd)
        return Error{ErrorCode::InvalidArgument, "invalid vision head dimension"};

    try
    {
        ActivationBuffer patch_in(rows, patch_cols);
        std::memcpy(patch_in.row(0), patches.data(), patches.size() * sizeof(float));
        ActivationBuffer hs = mm_linear_alloc(m_patch_w, m_patch_b, patch_in, m_opt);

        const uint32_t side = static_cast<uint32_t>(std::llround(std::sqrt(static_cast<double>(v.pos_sz))));
        if (side == 0 || side * side != v.pos_sz)
            return Error{ErrorCode::InvalidModel, "vision position embedding count is not square"};

        std::vector<float> cos_tbl(rows * hd);
        std::vector<float> sin_tbl(rows * hd);
        std::vector<float> rot(rope_half);
        std::vector<float> inv_freq(inv_cnt);
        const float theta = v.theta > 0.0f ? v.theta : 10000.0f;
        for (uint32_t i = 0; i < inv_cnt; ++i)
            inv_freq[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(rope_half));

        const auto pos_coord = [](uint32_t coord, uint32_t ext, uint32_t s) -> float {
            if (ext <= 1)
                return 0.0f;
            return static_cast<float>(coord) * static_cast<float>(s - 1) / static_cast<float>(ext - 1);
        };
        const uint32_t m = v.merge;
        const uint32_t mh = grid_h / m;
        const uint32_t mw = grid_w / m;
        const uint32_t per_frame = grid_h * grid_w;
        for (uint32_t t = 0; t < grid_t; ++t)
        {
            for (uint32_t bh = 0; bh < mh; ++bh)
            {
                for (uint32_t bw = 0; bw < mw; ++bw)
                {
                    for (uint32_t ih = 0; ih < m; ++ih)
                    {
                        for (uint32_t iw = 0; iw < m; ++iw)
                        {
                            const uint32_t ph = bh * m + ih;
                            const uint32_t pw = bw * m + iw;
                            const size_t tok = static_cast<size_t>(t) * per_frame + ((bh * mw + bw) * (m * m) + ih * m + iw);

                            const float fh = pos_coord(ph, grid_h, side);
                            const float fw = pos_coord(pw, grid_w, side);
                            const uint32_t h0 = std::min(static_cast<uint32_t>(std::floor(fh)), side - 1);
                            const uint32_t w0 = std::min(static_cast<uint32_t>(std::floor(fw)), side - 1);
                            const uint32_t h1 = std::min(h0 + 1, side - 1);
                            const uint32_t w1 = std::min(w0 + 1, side - 1);
                            const float dh = fh - static_cast<float>(h0);
                            const float dw = fw - static_cast<float>(w0);
                            const float k00 = (1.0f - dh) * (1.0f - dw);
                            const float k01 = (1.0f - dh) * dw;
                            const float k10 = dh * (1.0f - dw);
                            const float k11 = dh * dw;

                            const float* p00 = m_pos_f32.data() + (static_cast<size_t>(h0) * side + w0) * hidden;
                            const float* p01 = m_pos_f32.data() + (static_cast<size_t>(h0) * side + w1) * hidden;
                            const float* p10 = m_pos_f32.data() + (static_cast<size_t>(h1) * side + w0) * hidden;
                            const float* p11 = m_pos_f32.data() + (static_cast<size_t>(h1) * side + w1) * hidden;
                            float* hrow = hs.row(tok);
                            for (uint32_t col = 0; col < hidden; ++col)
                                hrow[col] += p00[col] * k00 + p01[col] * k01 + p10[col] * k10 + p11[col] * k11;

                            for (uint32_t i = 0; i < inv_cnt; ++i)
                            {
                                rot[i] = static_cast<float>(ph) * inv_freq[i];
                                rot[inv_cnt + i] = static_cast<float>(pw) * inv_freq[i];
                            }
                            float* cp = cos_tbl.data() + tok * hd;
                            float* sp = sin_tbl.data() + tok * hd;
                            for (uint32_t i = 0; i < rope_half; ++i)
                            {
                                const float ang = rot[i];
                                cp[i] = std::cos(ang);
                                sp[i] = std::sin(ang);
                            }
                            // Rotate-half duplicates the second half of the table.
                            std::memcpy(cp + rope_half, cp, rope_half * sizeof(float));
                            std::memcpy(sp + rope_half, sp, rope_half * sizeof(float));
                        }
                    }
                }
            }
        }

        const uint32_t merge_unit = m * m;
        const size_t merged_rows = rows / merge_unit;
        auto vit_st = vit_fwd(m_vit_spec, m_vit_blocks, hs, cos_tbl, sin_tbl, {}, per_frame, m_opt);
        if (!vit_st)
            return vit_st.error();

        ActivationBuffer merged_norm = forward_layer_norm(hs, m_post_nw, m_post_nb, v.eps);
        ActivationBuffer grouped(merged_rows, hidden * merge_unit);
        for (size_t row = 0; row < merged_rows; ++row)
        {
            float* dst = grouped.row(row);
            for (uint32_t unit = 0; unit < merge_unit; ++unit)
                std::memcpy(dst + unit * hidden, merged_norm.row(row * merge_unit + unit), hidden * sizeof(float));
        }

        ActivationBuffer fc1 = mm_linear_alloc(m_mfc1_w, m_mfc1_b, grouped, m_opt);
        float* f1v = fc1.row(0);
        const size_t f1_n = fc1.values().size();
        for (size_t i = 0; i < f1_n; ++i)
            f1v[i] = gelu_erf(f1v[i]);
        ActivationBuffer merged = mm_linear_alloc(m_mfc2_w, m_mfc2_b, fc1, m_opt);

        VisOut out;
        out.emb.assign(merged.values().begin(), merged.values().end());
        out.n_tok = static_cast<uint32_t>(merged_rows);
        out.t = grid_t;
        out.h = mh;
        out.w = mw;
        return out;
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, std::string("Qwen ViT failed: ") + error.what()};
    }
}

Result<VisOut> MmEngine::enc_gemma4(Span<const float> pixels,
                                    Span<const int32_t> pos,
                                    uint32_t grid_h,
                                    uint32_t grid_w)
{
    const VitCfg& v = m_cfg.vit;
    if (grid_h == 0 || grid_w == 0)
        return Error{ErrorCode::InvalidArgument, "Gemma-4 vision grid must be positive"};
    const uint32_t patch_cols = v.patch_cols();
    if (pixels.size() % patch_cols != 0)
        return Error{ErrorCode::InvalidArgument, "Gemma-4 pixel count is not a whole number of patches"};
    const size_t rows = pixels.size() / patch_cols;
    if (rows == 0 || rows < static_cast<uint64_t>(grid_h) * grid_w)
        return Error{ErrorCode::InvalidArgument, "Gemma-4 pixels do not cover grid"};
    if (pos.size() != rows * 2)
        return Error{ErrorCode::InvalidArgument, "Gemma-4 position count mismatch"};
    if ((v.hd / 2) % 2 != 0)
        return Error{ErrorCode::InvalidArgument, "Gemma-4 head dimension must be divisible by 4"};

    try
    {
        std::vector<uint8_t> valid;
        std::vector<float> cos_tbl, sin_tbl;
        build_gemma4_rope(pos, v.hd, v.theta, valid, cos_tbl, sin_tbl);

        ActivationBuffer scaled(rows, patch_cols);
        const float* psrc = pixels.data();
        float* pdst = scaled.row(0);
        const size_t n_pix = rows * patch_cols;
        for (size_t i = 0; i < n_pix; ++i)
            pdst[i] = 2.0f * (psrc[i] - 0.5f);

        ActivationBuffer hs = forward_linear(m_patch_w, scaled, m_opt);
        const uint32_t hidden = v.dim;
        for (size_t row = 0; row < rows; ++row)
        {
            if (valid[row] == 0)
                continue;
            const int32_t x = pos[row * 2];
            const int32_t y = pos[row * 2 + 1];
            if (x >= static_cast<int32_t>(v.pos_sz) || y >= static_cast<int32_t>(v.pos_sz))
                return Error{ErrorCode::InvalidArgument, "Gemma-4 position exceeds table"};
            const float* xp = m_pos_f32.data() + static_cast<size_t>(x) * hidden;
            const float* yp = m_pos_f32.data() + (static_cast<size_t>(v.pos_sz) + static_cast<size_t>(y)) * hidden;
            float* dst = hs.row(row);
            for (uint32_t col = 0; col < hidden; ++col)
                dst[col] += xp[col] + yp[col];
        }

        auto vit_st = vit_fwd(m_vit_spec, m_vit_blocks, hs, cos_tbl, sin_tbl, valid, static_cast<uint32_t>(rows), m_opt);
        if (!vit_st)
            return vit_st.error();

        const uint32_t pool = v.merge;
        const uint64_t valid_patches = static_cast<uint64_t>(grid_h) * grid_w;
        if (valid_patches % (pool * pool) != 0)
            return Error{ErrorCode::InvalidArgument, "Gemma-4 patch count not divisible by pooling kernel"};
        const uint32_t out_toks = static_cast<uint32_t>(valid_patches / (pool * pool));
        int32_t max_x = 0, max_y = 0;
        for (size_t r = 0; r < rows; ++r)
        {
            if (valid[r] == 0)
                continue;
            max_x = std::max(max_x, pos[r * 2]);
            max_y = std::max(max_y, pos[r * 2 + 1]);
        }
        const uint32_t stride = static_cast<uint32_t>((max_x + 1) / static_cast<int32_t>(pool));
        const uint32_t groups = stride * static_cast<uint32_t>((max_y + 1) / static_cast<int32_t>(pool));
        if (groups != out_toks)
            return Error{ErrorCode::InvalidArgument, "Gemma-4 pooling group mismatch"};

        ActivationBuffer pooled(groups, hidden);
        for (size_t r = 0; r < rows; ++r)
        {
            if (valid[r] == 0)
                continue;
            const uint32_t grp = static_cast<uint32_t>(pos[r * 2] / static_cast<int32_t>(pool))
                                 + stride * static_cast<uint32_t>(pos[r * 2 + 1] / static_cast<int32_t>(pool));
            const float* src = hs.row(r);
            float* dst = pooled.row(grp);
            for (uint32_t col = 0; col < hidden; ++col)
                dst[col] += src[col];
        }
        const float pool_scale = std::sqrt(static_cast<float>(hidden)) / static_cast<float>(pool * pool);
        float_scale_inplace(pooled.row(0), pool_scale, static_cast<uint32_t>(pooled.values().size()));

        if (!m_std_b_f32.empty() && !m_std_s_f32.empty())
        {
            for (size_t r = 0; r < groups; ++r)
            {
                float* row = pooled.row(r);
                for (uint32_t col = 0; col < hidden; ++col)
                    row[col] = (row[col] - m_std_b_f32[col]) * m_std_s_f32[col];
            }
        }
        for (size_t r = 0; r < groups; ++r)
            float_rms_scale_inplace(pooled.row(r), v.eps, hidden);
        ActivationBuffer proj = forward_linear(m_proj_w, pooled, m_opt);

        VisOut out;
        out.emb.assign(proj.values().begin(), proj.values().end());
        out.n_tok = out_toks;
        out.t = 1;
        out.h = grid_h / pool;
        out.w = grid_w / pool;
        return out;
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, std::string("Gemma-4 ViT failed: ") + error.what()};
    }
}

Result<VisOut> MmEngine::enc_deepseek(Span<const float> patches, uint32_t grid_h, uint32_t grid_w)
{
    const VitCfg& v = m_cfg.vit;
    const uint32_t r = std::max<uint32_t>(1, v.merge);
    if (grid_h == 0 || grid_w == 0 || grid_h % r != 0 || grid_w % r != 0)
        return Error{ErrorCode::InvalidArgument, "DeepSeek-V4 vision grid must be divisible by downsample_ratio"};
    const size_t rows = static_cast<size_t>(grid_h) * grid_w;
    const uint32_t patch_cols = v.patch_cols();
    if (patches.size() != rows * patch_cols)
        return Error{ErrorCode::InvalidArgument, "DeepSeek-V4 patch count does not match grid"};

    try
    {
        ActivationBuffer patch_in(rows, patch_cols);
        std::memcpy(patch_in.row(0), patches.data(), patches.size() * sizeof(float));
        ActivationBuffer hs = mm_linear_alloc(m_patch_w, m_patch_b, patch_in, m_opt);

        std::vector<float> cos_tbl, sin_tbl;
        build_split_rope(grid_h, grid_w, m_vit_spec.hd, v.theta, cos_tbl, sin_tbl);
        auto vit_st = vit_fwd(m_vit_spec, m_vit_blocks, hs, cos_tbl, sin_tbl, {}, static_cast<uint32_t>(rows), m_opt);
        if (!vit_st)
            return vit_st.error();

        if (!m_post_nw.shape.empty())
        {
            ActivationBuffer post_buf(hs.rows(), hs.columns());
            mm_norm(m_post_nb.shape.empty() ? VitNorm::Rms : VitNorm::Layer, m_post_nw, m_post_nb, v.eps, hs, post_buf);
            hs.swap(post_buf);
        }

        const uint32_t mh = grid_h / r;
        const uint32_t mw = grid_w / r;
        const size_t mrows = static_cast<size_t>(mh) * mw;
        ActivationBuffer grouped(mrows, v.dim * r * r);
        for (uint32_t bh = 0; bh < mh; ++bh)
        {
            for (uint32_t bw = 0; bw < mw; ++bw)
            {
                float* dst = grouped.row(static_cast<size_t>(bh) * mw + bw);
                for (uint32_t ih = 0; ih < r; ++ih)
                {
                    for (uint32_t iw = 0; iw < r; ++iw)
                    {
                        const size_t sr = static_cast<size_t>(bh * r + ih) * grid_w + (bw * r + iw);
                        std::memcpy(dst + (ih * r + iw) * v.dim, hs.row(sr), v.dim * sizeof(float));
                    }
                }
            }
        }

        ActivationBuffer w1 = mm_linear_alloc(m_mfc1_w, m_mfc1_b, grouped, m_opt);
        float* w1v = w1.row(0);
        const size_t w1n = w1.values().size();
        for (size_t i = 0; i < w1n; ++i)
            w1v[i] = gelu_erf(w1v[i]);
        ActivationBuffer w2 = mm_linear_alloc(m_mfc2_w, m_mfc2_b, w1, m_opt);

        VisOut out;
        out.emb.assign(w2.values().begin(), w2.values().end());
        out.n_tok = static_cast<uint32_t>(mrows);
        out.t = 1;
        out.h = mh;
        out.w = mw;
        return out;
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, std::string("DeepSeek-V4 ViT failed: ") + error.what()};
    }
}

Result<VisOut> MmEngine::enc_l24sq(Span<const float> chw, uint32_t grid_h, uint32_t grid_w)
{
    const VitCfg& v = m_cfg.vit;
    if (grid_h == 0 || grid_w == 0)
        return Error{ErrorCode::InvalidArgument, "L24SQ grid must be positive"};
    const uint32_t p = v.patch;
    const uint32_t height = grid_h * p;
    const uint32_t width = grid_w * p;
    if (chw.size() != static_cast<size_t>(3) * height * width)
        return Error{ErrorCode::InvalidArgument, "L24SQ tensor must be CHW [3, grid_h*p, grid_w*p]"};

    try
    {
        const size_t rows = static_cast<size_t>(grid_h) * grid_w;
        ActivationBuffer patch_in(rows, 3 * p * p);
        for (uint32_t gh = 0; gh < grid_h; ++gh)
        {
            for (uint32_t gw = 0; gw < grid_w; ++gw)
            {
                float* dst = patch_in.row(static_cast<size_t>(gh) * grid_w + gw);
                for (uint32_t c = 0; c < 3; ++c)
                {
                    for (uint32_t py = 0; py < p; ++py)
                    {
                        const size_t sr = (static_cast<size_t>(c) * height + gh * p + py) * width + gw * p;
                        std::memcpy(dst + (c * p + py) * p, chw.data() + sr, p * sizeof(float));
                    }
                }
            }
        }

        ActivationBuffer hs = mm_linear_alloc(m_patch_w, m_patch_b, patch_in, m_opt);

        std::vector<float> cos_tbl, sin_tbl;
        build_split_rope(grid_h, grid_w, m_vit_spec.hd, v.theta, cos_tbl, sin_tbl);
        auto vit_st = vit_fwd(m_vit_spec, m_vit_blocks, hs, cos_tbl, sin_tbl, {}, static_cast<uint32_t>(rows), m_opt);
        if (!vit_st)
            return vit_st.error();

        ActivationBuffer normed = forward_rms_norm(hs, m_post_nw, v.eps, 0.0f);
        ActivationBuffer z = mm_linear_alloc(m_qemb_w, m_qemb_b, normed, m_opt);

        const uint32_t cb_sz = v.cb_sz;
        const uint32_t cb_dim = v.cb_dim;
        std::vector<int32_t> codes(rows, 0);

        const auto find_range = [&](size_t r0, size_t r1) {
            std::vector<float> zn(cb_dim);
            if (v.cb_l2)
            {
                for (size_t r = r0; r < r1; ++r)
                {
                    std::memcpy(zn.data(), z.row(r), cb_dim * sizeof(float));
                    float_l2_scale_inplace(zn.data(), 1e-12f, cb_dim);
                    float best = -std::numeric_limits<float>::infinity();
                    uint32_t best_id = 0;
                    for (uint32_t id = 0; id < cb_sz; ++id)
                    {
                        const float dot = float_dot(zn.data(), m_cb_f32.data() + static_cast<size_t>(id) * cb_dim, cb_dim);
                        if (dot > best)
                        {
                            best = dot;
                            best_id = id;
                        }
                    }
                    codes[r] = static_cast<int32_t>(best_id);
                }
            }
            else
            {
                for (size_t r = r0; r < r1; ++r)
                {
                    const float* zr = z.row(r);
                    float best = std::numeric_limits<float>::infinity();
                    uint32_t best_id = 0;
                    for (uint32_t id = 0; id < cb_sz; ++id)
                    {
                        const float* cb = m_cb_f32.data() + static_cast<size_t>(id) * cb_dim;
                        float d2 = 0.0f;
                        for (uint32_t d = 0; d < cb_dim; ++d)
                        {
                            const float diff = zr[d] - cb[d];
                            d2 += diff * diff;
                        }
                        if (d2 < best)
                        {
                            best = d2;
                            best_id = id;
                        }
                    }
                    codes[r] = static_cast<int32_t>(best_id);
                }
            }
        };

#if defined(_OPENMP)
        if (allow_openmp_parallel_region() && rows >= 256)
        {
#pragma omp parallel
            {
                const int threads = omp_get_num_threads();
                const int tid = omp_get_thread_num();
                const size_t chunk = (rows + static_cast<size_t>(threads) - 1) / static_cast<size_t>(threads);
                const size_t begin = static_cast<size_t>(tid) * chunk;
                const size_t end = std::min(rows, begin + chunk);
                if (begin < end)
                    find_range(begin, end);
            }
        }
        else
        {
            find_range(0, rows);
        }
#else
        find_range(0, rows);
#endif

        VisOut out;
        out.codes = std::move(codes);
        out.n_tok = static_cast<uint32_t>(rows);
        out.t = 1;
        out.h = grid_h;
        out.w = grid_w;
        return out;
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, std::string("L24SQ encode failed: ") + error.what()};
    }
}

Result<VisOut> MmEngine::enc_bmp(Span<const uint8_t> bmp)
{
    const Span<const uint8_t> one[] = {bmp};
    return enc_bmp_frames(one);
}

Result<VisOut> MmEngine::enc_bmp_frames(Span<const Span<const uint8_t>> bmps)
{
    if (bmps.empty())
        return Error{ErrorCode::InvalidArgument, "at least one BMP image is required"};

    std::vector<BmpImg> images;
    images.reserve(bmps.size());
    for (Span<const uint8_t> raw : bmps)
    {
        auto parsed = read_bmp(raw);
        if (!parsed)
            return parsed.error();
        images.push_back(std::move(parsed).value());
    }

    // Each architecture packs pixels into patches differently; the shared tail
    // (ViT forward + merger) starts at enc_patches.
    switch (m_cfg.vit.arch)
    {
    case VisArch::Qwen:
        return enc_bmp_qwen(images);
    case VisArch::Gemma4:
        return enc_bmp_gemma4(images);
    case VisArch::DeepSeek:
        return enc_bmp_deepseek(images);
    case VisArch::L24sq:
        return enc_bmp_l24sq(images);
    default:
        return Error{ErrorCode::UnsupportedModel, "model does not configure a BMP vision encoder"};
    }
}

Result<VisOut> MmEngine::enc_bmp_qwen(const std::vector<BmpImg>& images)
{
    const VitCfg& v = m_cfg.vit;
    const uint32_t p = std::max<uint32_t>(1, v.patch);
    const uint32_t m = std::max<uint32_t>(1, v.merge);
    const uint32_t tp = std::max<uint32_t>(1, v.tp);
    auto dims = smart_resize_dims(images[0].h, images[0].w, p * m, m_cfg.min_px, m_cfg.max_px);
    if (!dims)
        return dims.error();
    const uint32_t th = dims.value().first;
    const uint32_t tw = dims.value().second;
    const uint32_t gh = th / p;
    const uint32_t gw = tw / p;

    float inv_std[3] = {1.0f, 1.0f, 1.0f};
    for (uint32_t c = 0; c < 3; ++c)
        inv_std[c] = 1.0f / m_cfg.std[c];

    std::vector<std::vector<float>> planes;
    planes.reserve(images.size() + tp);
    const size_t hw = static_cast<size_t>(th) * tw;
    for (const BmpImg& img : images)
    {
        const std::vector<float> hwc = resize_bicubic(img, tw, th);
        std::vector<float> chw(3 * hw);
        for (size_t idx = 0; idx < hw; ++idx)
        {
            for (uint32_t c = 0; c < 3; ++c)
                chw[c * hw + idx] = (hwc[idx * 3 + c] - m_cfg.mean[c]) * inv_std[c];
        }
        planes.push_back(std::move(chw));
    }
    while (planes.size() % tp != 0)
        planes.push_back(planes.back());

    const uint32_t gt = static_cast<uint32_t>(planes.size() / tp);
    const uint32_t mh = gh / m;
    const uint32_t mw = gw / m;
    const uint32_t pcols = 3 * tp * p * p;
    std::vector<float> patches(static_cast<size_t>(gt) * gh * gw * pcols);
    size_t out_row = 0;
    for (uint32_t t = 0; t < gt; ++t)
    {
        for (uint32_t bh = 0; bh < mh; ++bh)
        {
            for (uint32_t bw = 0; bw < mw; ++bw)
            {
                for (uint32_t ih = 0; ih < m; ++ih)
                {
                    for (uint32_t iw = 0; iw < m; ++iw)
                    {
                        const uint32_t ph = bh * m + ih;
                        const uint32_t pw = bw * m + iw;
                        float* dst = patches.data() + out_row++ * pcols;
                        for (uint32_t c = 0; c < 3; ++c)
                        {
                            for (uint32_t dt = 0; dt < tp; ++dt)
                            {
                                const float* ch_ptr = planes[t * tp + dt].data() + static_cast<size_t>(c) * hw;
                                for (uint32_t py = 0; py < p; ++py)
                                {
                                    const size_t sr = static_cast<size_t>(ph * p + py) * tw + pw * p;
                                    std::memcpy(dst + ((c * tp + dt) * p + py) * p, ch_ptr + sr, p * sizeof(float));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return enc_patches(patches, {}, gt, gh, gw);
}

Result<VisOut> MmEngine::enc_bmp_gemma4(const std::vector<BmpImg>& images)
{
    if (images.size() != 1)
        return Error{ErrorCode::InvalidArgument, "Gemma-4 processes video frames individually"};
    const VitCfg& v = m_cfg.vit;
    const uint32_t p = std::max<uint32_t>(1, v.patch);
    const uint32_t m = std::max<uint32_t>(1, v.merge);
    const uint32_t max_tok = v.max_tok != 0 ? v.max_tok : 280;
    const uint32_t max_patches = max_tok * m * m;
    auto dims = gemma4_target_dims(images[0].h, images[0].w, p, max_patches, m);
    if (!dims)
        return dims.error();
    const uint32_t th = dims.value().first;
    const uint32_t tw = dims.value().second;
    const uint32_t gh = th / p;
    const uint32_t gw = tw / p;
    const std::vector<float> hwc = resize_bicubic(images[0], tw, th);

    const uint32_t pcols = p * p * 3;
    std::vector<float> pixels(static_cast<size_t>(max_patches) * pcols, 0.0f);
    std::vector<int32_t> pos(static_cast<size_t>(max_patches) * 2, -1);
    for (uint32_t gy = 0; gy < gh; ++gy)
    {
        for (uint32_t gx = 0; gx < gw; ++gx)
        {
            const size_t row = static_cast<size_t>(gy) * gw + gx;
            pos[row * 2 + 0] = static_cast<int32_t>(gx);
            pos[row * 2 + 1] = static_cast<int32_t>(gy);
            float* dst = pixels.data() + row * pcols;
            for (uint32_t py = 0; py < p; ++py)
            {
                const size_t sr = (static_cast<size_t>(gy * p + py) * tw + gx * p) * 3;
                std::memcpy(dst + py * p * 3, hwc.data() + sr, p * 3 * sizeof(float));
            }
        }
    }
    return enc_patches(pixels, pos, 1, gh, gw);
}

Result<VisOut> MmEngine::enc_bmp_deepseek(const std::vector<BmpImg>& images)
{
    if (images.size() != 1)
        return Error{ErrorCode::InvalidArgument, "DeepSeek-V4 only supports single-image BMP encoding"};
    const VitCfg& v = m_cfg.vit;
    const uint32_t p = std::max<uint32_t>(1, v.patch);
    const uint32_t r = std::max<uint32_t>(1, v.merge);
    const uint32_t max_px = std::min<uint32_t>(m_cfg.max_px, 1048576);
    auto dims = smart_resize_dims(images[0].h, images[0].w, p * r, m_cfg.min_px, max_px);
    if (!dims)
        return dims.error();
    const uint32_t th = dims.value().first;
    const uint32_t tw = dims.value().second;
    const uint32_t gh = th / p;
    const uint32_t gw = tw / p;
    const std::vector<float> hwc = resize_bicubic(images[0], tw, th);
    const uint32_t pcols = 3 * p * p;
    std::vector<float> patches(static_cast<size_t>(gh) * gw * pcols);
    float inv_std[3] = {1.0f, 1.0f, 1.0f};
    for (uint32_t c = 0; c < 3; ++c)
        inv_std[c] = 1.0f / m_cfg.std[c];
    for (uint32_t gy = 0; gy < gh; ++gy)
    {
        for (uint32_t gx = 0; gx < gw; ++gx)
        {
            float* dst = patches.data() + (static_cast<size_t>(gy) * gw + gx) * pcols;
            for (uint32_t c = 0; c < 3; ++c)
            {
                for (uint32_t py = 0; py < p; ++py)
                {
                    for (uint32_t px = 0; px < p; ++px)
                    {
                        const size_t si = ((static_cast<size_t>(gy * p + py) * tw) + (gx * p + px)) * 3 + c;
                        dst[(c * p + py) * p + px] = (hwc[si] - m_cfg.mean[c]) * inv_std[c];
                    }
                }
            }
        }
    }
    return enc_patches(patches, {}, 1, gh, gw);
}

Result<VisOut> MmEngine::enc_bmp_l24sq(const std::vector<BmpImg>& images)
{
    if (images.size() != 1)
        return Error{ErrorCode::InvalidArgument, "L24SQ only supports single-image BMP encoding"};
    const VitCfg& v = m_cfg.vit;
    const uint32_t p = std::max<uint32_t>(1, v.patch);
    const uint32_t max_side = 1024;
    uint32_t rw = images[0].w;
    uint32_t rh = images[0].h;
    if (std::max(rw, rh) > max_side)
    {
        const float scale = static_cast<float>(max_side) / static_cast<float>(std::max(rw, rh));
        rw = std::max(p, static_cast<uint32_t>(std::llround(rw * scale)));
        rh = std::max(p, static_cast<uint32_t>(std::llround(rh * scale)));
    }
    const std::vector<float> hwc = resize_bicubic(images[0], rw, rh);
    const uint32_t ph = ((rh + p - 1) / p) * p;
    const uint32_t pw = ((rw + p - 1) / p) * p;
    const float scale = v.zero_mean ? 2.0f : 1.0f;
    const float offset = v.zero_mean ? -1.0f : 0.0f;
    std::vector<float> chw(static_cast<size_t>(3) * ph * pw);
    for (uint32_t c = 0; c < 3; ++c)
    {
        for (uint32_t y = 0; y < ph; ++y)
        {
            const uint32_t sy = std::min(y, rh - 1);
            for (uint32_t x = 0; x < pw; ++x)
            {
                const uint32_t sx = std::min(x, rw - 1);
                const float value = hwc[(static_cast<size_t>(sy) * rw + sx) * 3 + c];
                chw[(static_cast<size_t>(c) * ph + y) * pw + x] = value * scale + offset;
            }
        }
    }
    return enc_patches(chw, {}, 1, ph / p, pw / p);
}

Result<std::vector<uint8_t>> MmEngine::dec_bmp(Span<const int32_t> codes, uint32_t height, uint32_t width)
{
    m_mu.lock();
    Result<std::vector<uint8_t>> result = Error{ErrorCode::InternalError, "L24SQ decode failed"};
    try
    {
        result = dec_bmp_locked(codes, height, width);
    }
    catch (...)
    {
        m_mu.unlock();
        throw;
    }
    m_mu.unlock();
    return result;
}

Result<std::vector<uint8_t>> MmEngine::dec_bmp_locked(Span<const int32_t> codes, uint32_t height, uint32_t width)
{
    auto st = load_vis_dec();
    if (!st)
        return st.error();

    const VitCfg& v = m_cfg.vit;
    if (height == 0 || width == 0 || height % v.patch != 0 || width % v.patch != 0)
        return Error{ErrorCode::InvalidArgument, "decode_bmp dimensions must be multiples of patch"};
    const uint32_t gh = height / v.patch;
    const uint32_t gw = width / v.patch;
    const size_t rows = static_cast<size_t>(gh) * gw;
    if (codes.size() != rows)
        return Error{ErrorCode::InvalidArgument, "code count does not match image grid"};

    try
    {
        ActivationBuffer quant(rows, v.cb_dim);
        for (size_t r = 0; r < rows; ++r)
        {
            const int32_t code = codes[r];
            if (code < 0 || static_cast<uint32_t>(code) >= v.cb_sz)
                return Error{ErrorCode::InvalidArgument, "visual code index is outside codebook"};
            std::memcpy(quant.row(r), m_cb_f32.data() + static_cast<size_t>(code) * v.cb_dim, v.cb_dim * sizeof(float));
        }

        ActivationBuffer hs = mm_linear_alloc(m_pq_w, m_pq_b, quant, m_opt);
        std::vector<float> cos_tbl, sin_tbl;
        build_split_rope(gh, gw, m_dec_spec.hd, v.theta, cos_tbl, sin_tbl);
        auto vit_st = vit_fwd(m_dec_spec, m_dec_blocks, hs, cos_tbl, sin_tbl, {}, static_cast<uint32_t>(rows), m_opt);
        if (!vit_st)
            return vit_st.error();

        ActivationBuffer x = forward_rms_norm(hs, m_dec_nw, v.eps, 0.0f);
        if (v.use_ffn)
        {
            x = mm_linear_alloc(m_ffn_w, m_ffn_b, x, m_opt);
            float* xv = x.row(0);
            const size_t xn = x.values().size();
            for (size_t i = 0; i < xn; ++i)
                xv[i] = std::tanh(xv[i]);
        }
        ActivationBuffer patches = mm_linear_alloc(m_cout_w, m_cout_b, x, m_opt);

        const uint32_t p = v.patch;
        const float range = v.cmax - v.cmin;
        if (!(range > 0.0f))
            return Error{ErrorCode::InvalidModel, "invalid L24SQ clamp_range"};

        std::vector<uint8_t> rgb(static_cast<size_t>(height) * width * 3);
        const float inv_range = 255.0f / range;
        for (uint32_t bh = 0; bh < gh; ++bh)
        {
            for (uint32_t bw = 0; bw < gw; ++bw)
            {
                const float* src = patches.row(static_cast<size_t>(bh) * gw + bw);
                for (uint32_t c = 0; c < 3; ++c)
                {
                    for (uint32_t py = 0; py < p; ++py)
                    {
                        for (uint32_t px = 0; px < p; ++px)
                        {
                            const float clamped = clamp_f32(src[(c * p + py) * p + px], v.cmin, v.cmax);
                            const float scaled = std::llround((clamped - v.cmin) * inv_range);
                            const uint8_t u8 = static_cast<uint8_t>(clamp_f32(scaled, 0.0f, 255.0f));
                            const size_t dst_idx = ((static_cast<size_t>(bh * p + py) * width) + (bw * p + px)) * 3 + c;
                            rgb[dst_idx] = u8;
                        }
                    }
                }
            }
        }
        return write_bmp(width, height, rgb);
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, std::string("L24SQ decode failed: ") + error.what()};
    }
}

} // namespace moe
} // namespace ncnn
