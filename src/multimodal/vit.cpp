#include "multimodal/mm.h"

#include "kernels/activation.h"
#include "kernels/ops.h"
#include "kernels/ops_internal.h"
#include "kernels/vector.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

// Applies RMS head normalization over [rows, nh * hd]. Weighted heads and
// weightless heads use separate loops so the hot loop stays branch-free.
static void norm_heads_rms(float* base,
                           size_t stride,
                           size_t rows,
                           uint32_t nh,
                           uint32_t hd,
                           const float* weight,
                           float eps) noexcept
{
    if (weight == nullptr)
    {
        for (size_t r = 0; r < rows; ++r)
        {
            float* row = base + r * stride;
            for (uint32_t h = 0; h < nh; ++h)
                float_rms_scale_inplace(row + static_cast<size_t>(h) * hd, eps, hd);
        }
        return;
    }
    for (size_t r = 0; r < rows; ++r)
    {
        float* row = base + r * stride;
        for (uint32_t h = 0; h < nh; ++h)
        {
            float* v = row + static_cast<size_t>(h) * hd;
            float_rms_scale_inplace(v, eps, hd);
            for (uint32_t i = 0; i < hd; ++i)
                v[i] *= weight[i];
        }
    }
}

// Applies 1D RoPE across [rows, nh * hd] using SIMD vector_rope kernels.
static void apply_rope_1d(float* base,
                          size_t stride,
                          size_t rows,
                          uint32_t nh,
                          uint32_t hd,
                          const float* cos_tbl,
                          const float* sin_tbl) noexcept
{
    for (size_t r = 0; r < rows; ++r)
    {
        float* row = base + r * stride;
        const float* c = cos_tbl + r * hd;
        const float* s = sin_tbl + r * hd;
        for (uint32_t h = 0; h < nh; ++h)
            float_rope_inplace(row + static_cast<size_t>(h) * hd, c, s, hd);
    }
}

// Applies 2D axial RoPE across two half-head halves via SIMD float_rope_inplace.
static void apply_rope_2d(float* base,
                          size_t stride,
                          size_t rows,
                          uint32_t nh,
                          uint32_t hd,
                          const float* cos_tbl,
                          const float* sin_tbl) noexcept
{
    const uint32_t half = hd / 2;
    for (size_t r = 0; r < rows; ++r)
    {
        float* row = base + r * stride;
        const float* c0 = cos_tbl + r * hd;
        const float* s0 = sin_tbl + r * hd;
        const float* c1 = c0 + half;
        const float* s1 = s0 + half;
        for (uint32_t h = 0; h < nh; ++h)
        {
            float* vec = row + static_cast<size_t>(h) * hd;
            float_rope_inplace(vec, c0, s0, half);
            float_rope_inplace(vec + half, c1, s1, half);
        }
    }
}

// Computes bidirectional self-attention. Dense segments attend over the whole
// segment; masked segments attend over the packed valid indices only. Both
// paths share one row-index array so the inner loops stay branch-free.
static void run_vit_attn(const float* q_base,
                         size_t q_stride,
                         const float* k_base,
                         size_t k_stride,
                         const float* v_base,
                         size_t v_stride,
                         ActivationBuffer& out,
                         uint32_t nh,
                         uint32_t kv_nh,
                         uint32_t hd,
                         float scale,
                         size_t seg_count,
                         uint32_t seg_len,
                         Span<const size_t> valid_idx)
{
    const uint32_t kv_grp = nh / kv_nh;
    const bool dense_all = valid_idx.empty();
    const uint32_t q_count = dense_all ? seg_len : static_cast<uint32_t>(valid_idx.size());
    const uint32_t k_count = q_count;

    std::vector<size_t> dense_rows;
    const size_t* rows = valid_idx.data();
    if (dense_all)
    {
        dense_rows.resize(q_count);
        for (uint32_t index = 0; index < q_count; ++index)
            dense_rows[index] = index;
        rows = dense_rows.data();
    }

    const size_t tasks_per_seg = static_cast<size_t>(nh) * q_count;
    const size_t total_tasks = (dense_all ? seg_count : 1) * tasks_per_seg;

    const auto worker = [&](size_t t0, size_t t1, std::vector<float>& scores) {
        for (size_t task = t0; task < t1; ++task)
        {
            const size_t seg = task / tasks_per_seg;
            const size_t rem = task % tasks_per_seg;
            const size_t head = rem / q_count;
            const size_t qi = rem % q_count;
            const size_t seg_base = dense_all ? seg * seg_len : 0;
            const size_t q_row = seg_base + rows[qi];
            const size_t kvh = head / kv_grp;
            const float* q_vec = q_base + q_row * q_stride + head * hd;

            for (uint32_t ki = 0; ki < k_count; ++ki)
            {
                const float* k_vec = k_base + (seg_base + rows[ki]) * k_stride + kvh * hd;
                scores[ki] = float_dot(q_vec, k_vec, hd);
            }
            const float max_s = f32_scale_max(scores.data(), scale, k_count);
            const float sum_w = f32_softmax(scores.data(), k_count, max_s);

            float* dst = out.row(q_row) + head * hd;
            std::memset(dst, 0, static_cast<size_t>(hd) * sizeof(float));
            for (uint32_t ki = 0; ki < k_count; ++ki)
            {
                const float* v_vec = v_base + (seg_base + rows[ki]) * v_stride + kvh * hd;
                float_scaled_add(dst, v_vec, scores[ki], hd);
            }
            float_scale_inplace(dst, sum_w > 0.0f ? 1.0f / sum_w : 0.0f, hd);
        }
    };

#if defined(_OPENMP)
    if (allow_openmp_parallel_region() && total_tasks >= 64)
    {
#pragma omp parallel
        {
            std::vector<float> scores(k_count);
            const int threads = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            const size_t chunk = (total_tasks + static_cast<size_t>(threads) - 1) / static_cast<size_t>(threads);
            const size_t begin = static_cast<size_t>(tid) * chunk;
            const size_t end = std::min(total_tasks, begin + chunk);
            if (begin < end)
                worker(begin, end, scores);
        }
        return;
    }
#endif
    std::vector<float> scores(k_count);
    worker(0, total_tasks, scores);
}

void build_split_rope(uint32_t gh,
                      uint32_t gw,
                      uint32_t hd,
                      float theta,
                      std::vector<float>& cos_tbl,
                      std::vector<float>& sin_tbl)
{
    const uint32_t half = hd / 2;
    const uint32_t quarter = hd / 4;
    const size_t rows = static_cast<size_t>(gh) * gw;
    cos_tbl.resize(rows * hd);
    sin_tbl.resize(rows * hd);

    std::vector<float> inv_freq(quarter);
    for (uint32_t i = 0; i < quarter; ++i)
        inv_freq[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(half));

    for (uint32_t h = 0; h < gh; ++h)
    {
        for (uint32_t w = 0; w < gw; ++w)
        {
            const size_t row = static_cast<size_t>(h) * gw + w;
            float* c = cos_tbl.data() + row * hd;
            float* s = sin_tbl.data() + row * hd;
            for (uint32_t i = 0; i < quarter; ++i)
            {
                const float ah = static_cast<float>(h) * inv_freq[i];
                const float aw = static_cast<float>(w) * inv_freq[i];
                c[i] = std::cos(ah);
                c[quarter + i] = c[i];
                s[i] = std::sin(ah);
                s[quarter + i] = s[i];
                c[half + i] = std::cos(aw);
                c[half + quarter + i] = c[half + i];
                s[half + i] = std::sin(aw);
                s[half + quarter + i] = s[half + i];
            }
        }
    }
}

void build_gemma4_rope(Span<const int32_t> pos,
                       uint32_t hd,
                       float theta,
                       std::vector<uint8_t>& valid,
                       std::vector<float>& cos_tbl,
                       std::vector<float>& sin_tbl)
{
    const size_t rows = pos.size() / 2;
    const uint32_t half = hd / 2;
    const uint32_t quarter = half / 2;
    valid.assign(rows, 0);
    cos_tbl.assign(rows * hd, 0.0f);
    sin_tbl.assign(rows * hd, 0.0f);

    std::vector<float> inv_freq(quarter);
    for (uint32_t i = 0; i < quarter; ++i)
        inv_freq[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(half));

    for (size_t r = 0; r < rows; ++r)
    {
        const int32_t x = pos[r * 2];
        const int32_t y = pos[r * 2 + 1];
        if (x < 0 || y < 0)
            continue;
        valid[r] = 1;
        float* c = cos_tbl.data() + r * hd;
        float* s = sin_tbl.data() + r * hd;
        for (uint32_t axis = 0; axis < 2; ++axis)
        {
            const int32_t coord = axis == 0 ? x : y;
            for (uint32_t i = 0; i < quarter; ++i)
            {
                const float angle = static_cast<float>(coord) * inv_freq[i];
                const float cv = std::cos(angle);
                const float sv = std::sin(angle);
                c[axis * half + i] = cv;
                s[axis * half + i] = sv;
                c[axis * half + quarter + i] = cv;
                s[axis * half + quarter + i] = sv;
            }
        }
    }
}

Result<void> vit_fwd(const VitSpec& spec,
                     const std::vector<VitBlk>& blocks,
                     ActivationBuffer& hidden,
                     Span<const float> rope_cos,
                     Span<const float> rope_sin,
                     Span<const uint8_t> valid_mask,
                     uint32_t seg_len,
                     uint64_t opt_flags)
{
    if (spec.depth == 0 || blocks.size() != spec.depth)
        return Error{ErrorCode::InvalidArgument, "ViT block count does not match depth"};
    const size_t rows = hidden.rows();
    if (rows == 0 || hidden.columns() != spec.dim)
        return Error{ErrorCode::InvalidArgument, "ViT hidden state shape mismatch"};

    const uint32_t nh = spec.nh;
    const uint32_t kv_nh = spec.kv_nh == 0 ? nh : spec.kv_nh;
    if (nh == 0 || kv_nh == 0 || nh % kv_nh != 0)
        return Error{ErrorCode::InvalidArgument, "invalid ViT head configuration"};
    const uint32_t hd = spec.hd == 0 ? (spec.dim / nh) : spec.hd;
    const uint32_t attn_cols = nh * hd;
    const uint32_t kv_cols = kv_nh * hd;
    if (hd == 0)
        return Error{ErrorCode::InvalidArgument, "invalid ViT head configuration"};

    const uint32_t s_len = seg_len == 0 ? static_cast<uint32_t>(rows) : seg_len;
    if (rows % s_len != 0)
        return Error{ErrorCode::InvalidArgument, "ViT rows must be divisible by segment length"};
    const size_t seg_count = rows / s_len;

    std::vector<size_t> valid_idx;
    if (!valid_mask.empty())
    {
        if (valid_mask.size() != rows)
            return Error{ErrorCode::InvalidArgument, "ViT valid mask size mismatch"};
        valid_idx.reserve(rows);
        for (size_t r = 0; r < rows; ++r)
        {
            if (valid_mask[r] != 0)
                valid_idx.push_back(r);
        }
    }
    if (rope_cos.size() != rows * hd || rope_sin.size() != rows * hd)
        return Error{ErrorCode::InvalidArgument, "ViT RoPE table size mismatch"};

    const float scale = spec.scale == VitScale::Unity ? 1.0f : (1.0f / std::sqrt(static_cast<float>(hd)));
    const bool fused_qkv = spec.qkv == VitQkv::Fused;

    try
    {
        ActivationBuffer qkv(fused_qkv ? rows : 0, fused_qkv ? 3 * attn_cols : 0);
        ActivationBuffer q_buf(fused_qkv ? 0 : rows, fused_qkv ? 0 : attn_cols);
        ActivationBuffer k_buf(fused_qkv ? 0 : rows, fused_qkv ? 0 : kv_cols);
        ActivationBuffer v_buf(fused_qkv ? 0 : rows, fused_qkv ? 0 : kv_cols);
        ActivationBuffer attn(rows, attn_cols);
        ActivationBuffer norm_buf(rows, spec.dim);
        ActivationBuffer proj_buf(rows, spec.dim);
        ActivationBuffer fc1_buf(rows, spec.inter);
        ActivationBuffer up_buf(spec.mlp == VitMlp::SwiGlu || spec.mlp == VitMlp::GeGlu ? rows : 0,
                                spec.mlp == VitMlp::SwiGlu || spec.mlp == VitMlp::GeGlu ? spec.inter : 0);

        float* q_base = fused_qkv ? qkv.row(0) : q_buf.row(0);
        float* k_base = fused_qkv ? qkv.row(0) + attn_cols : k_buf.row(0);
        float* v_base = fused_qkv ? qkv.row(0) + 2 * attn_cols : v_buf.row(0);
        const size_t q_stride = fused_qkv ? 3 * attn_cols : attn_cols;
        const size_t kv_stride = fused_qkv ? 3 * attn_cols : kv_cols;

        for (uint32_t layer_idx = 0; layer_idx < spec.depth; ++layer_idx)
        {
            const VitBlk& b = blocks[layer_idx];
            mm_norm(spec.norm, b.n1_w, b.n1_b, spec.eps, hidden, norm_buf);

            if (fused_qkv)
            {
                mm_linear(b.qkv_w, b.qkv_b, norm_buf, qkv, opt_flags);
            }
            else
            {
                mm_linear(b.q_w, TensorData{}, norm_buf, q_buf, opt_flags);
                mm_linear(b.k_w, TensorData{}, norm_buf, k_buf, opt_flags);
                mm_linear(b.v_w, TensorData{}, norm_buf, v_buf, opt_flags);
            }

            if (spec.hnorm == VitHeadNorm::QkVNoScale)
            {
                norm_heads_rms(q_base, q_stride, rows, nh, hd, b.qn_f32.empty() ? nullptr : b.qn_f32.data(), spec.eps);
                norm_heads_rms(k_base, kv_stride, rows, kv_nh, hd, b.kn_f32.empty() ? nullptr : b.kn_f32.data(), spec.eps);
                norm_heads_rms(v_base, kv_stride, rows, kv_nh, hd, nullptr, spec.eps);
            }

            if (spec.rope == VitRope::Qwen2D)
            {
                apply_rope_1d(q_base, q_stride, rows, nh, hd, rope_cos.data(), rope_sin.data());
                apply_rope_1d(k_base, kv_stride, rows, kv_nh, hd, rope_cos.data(), rope_sin.data());
            }
            else
            {
                apply_rope_2d(q_base, q_stride, rows, nh, hd, rope_cos.data(), rope_sin.data());
                apply_rope_2d(k_base, kv_stride, rows, kv_nh, hd, rope_cos.data(), rope_sin.data());
            }

            run_vit_attn(q_base, q_stride, k_base, kv_stride, v_base, kv_stride, attn,
                         nh, kv_nh, hd, scale, seg_count, s_len, valid_idx);

            mm_linear(b.o_w, b.o_b, attn, proj_buf, opt_flags);
            if (spec.res == VitRes::PrePost)
            {
                mm_norm(spec.norm, b.pan_w, b.pan_b, spec.eps, proj_buf, norm_buf);
                add_batch_inplace(hidden, norm_buf);
            }
            else
            {
                add_batch_inplace(hidden, proj_buf);
            }

            mm_norm(spec.norm, b.n2_w, b.n2_b, spec.eps, hidden, norm_buf);
            const size_t elem_count = rows * spec.inter;
            if (spec.mlp == VitMlp::SwiGlu)
            {
                mm_linear(b.gate_w, b.gate_b, norm_buf, fc1_buf, opt_flags);
                mm_linear(b.up_w, b.up_b, norm_buf, up_buf, opt_flags);
                float_silu_mul(fc1_buf.row(0), fc1_buf.row(0), up_buf.row(0), 1.0f, 0.0f, static_cast<uint32_t>(elem_count));
            }
            else if (spec.mlp == VitMlp::GeGlu)
            {
                mm_linear(b.gate_w, b.gate_b, norm_buf, fc1_buf, opt_flags);
                mm_linear(b.up_w, b.up_b, norm_buf, up_buf, opt_flags);
                float* g = fc1_buf.row(0);
                const float* u = up_buf.row(0);
                for (size_t i = 0; i < elem_count; ++i)
                    g[i] = gelu_tanh(g[i]) * u[i];
            }
            else
            {
                mm_linear(b.fc1_w, b.fc1_b, norm_buf, fc1_buf, opt_flags);
                float* v = fc1_buf.row(0);
                for (size_t i = 0; i < elem_count; ++i)
                    v[i] = gelu_tanh(v[i]);
            }
            mm_linear(b.fc2_w, b.fc2_b, fc1_buf, proj_buf, opt_flags);

            if (spec.res == VitRes::PrePost)
            {
                mm_norm(spec.norm, b.pfn_w, b.pfn_b, spec.eps, proj_buf, norm_buf);
                add_batch_inplace(hidden, norm_buf);
            }
            else
            {
                add_batch_inplace(hidden, proj_buf);
            }
        }

        return {};
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, std::string("ViT forward failed: ") + error.what()};
    }
}

} // namespace moe
} // namespace ncnn
