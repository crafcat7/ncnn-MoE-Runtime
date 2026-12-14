#include "kernels/cpu/ncnn/ncnn_macro.h"

#include "engine/cpu.h"
#include "kernels/cpu/cpu_ops.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/compat.h"

#include <allocator.h>
#include <cpu.h>
#include <layer.h>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <layer/gemm.h>
#else
#include <layer/innerproduct.h>
#endif
#include <layer/layernorm.h>
#include <layer/rmsnorm.h>
#include <layer_type.h>
#include <mat.h>
#include <option.h>
#include <platform.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

// Configures a per-thread ncnn workspace allocator for transient GEMM buffers.
struct ConfiguredPool
{
    ncnn::PoolAllocator pool;
    ConfiguredPool()
    {
        // Trim oversized peak buffers instead of pinning prefill allocations.
        pool.set_size_compare_ratio(0.75f);
        pool.set_size_drop_threshold(4);
    }
};

static int ncnn_max_threads() noexcept
{
    const int limit = static_cast<int>(cpu_openmp_thread_limit());
    const int big = ncnn::get_physical_big_cpu_count();
    return big > 0 ? std::min(limit, big) : limit;
}

static int ncnn_threads() noexcept
{
#if defined(_OPENMP)
    if (omp_in_parallel() != 0)
        return 1;
#endif
    return ncnn_max_threads();
}

static ncnn::PoolAllocator* ncnn_linear_pool() noexcept
{
    static thread_local ConfiguredPool holder;
    return &holder.pool;
}

static ncnn::Option make_opt(int threads, bool pack = true, bool use_pool = false) noexcept
{
    ncnn::Option opt;
    opt.num_threads = std::max(1, threads);
    opt.use_packing_layout = pack;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.lightmode = true;
    // Only bind workspace_allocator so external top_blob views (allocator == nullptr)
    // keep matching Mat::create's allocator check and write in-place to `out`.
    if (use_pool)
        opt.workspace_allocator = ncnn_linear_pool();
    return opt;
}

static ncnn::Mat mat_view(float* data, size_t rows, uint32_t cols) noexcept
{
    return ncnn::Mat(static_cast<int>(cols), static_cast<int>(rows), data, sizeof(float));
}

static ncnn::Mat mat_view(const float* data, size_t rows, uint32_t cols) noexcept
{
    return mat_view(const_cast<float*>(data), rows, cols);
}

static ncnn::Mat mat_view_1d(float* data, size_t count) noexcept
{
    return ncnn::Mat(static_cast<int>(count), data, sizeof(float));
}

static ncnn::Mat mat_view_1d(const float* data, size_t count) noexcept
{
    return mat_view_1d(const_cast<float*>(data), count);
}

// Dense FP32 linear operator using ARM64 Gemm (constantB=1) or InnerProduct.
class LinearPack final : public CpuPack
{
public:
    ncnn::Layer* layer = nullptr;
    uint32_t out_cols = 0;
    uint32_t in_cols = 0;
    int nt = 1;
    uint64_t pack_bytes = 0;

    ~LinearPack() override
    {
        if (layer != nullptr)
        {
            ncnn::Option opt = make_opt(nt);
            layer->destroy_pipeline(opt);
            delete layer;
        }
    }

    uint64_t bytes() const noexcept override
    {
        return pack_bytes;
    }
};

static std::shared_ptr<const LinearPack> get_linear_pack(const float* w,
                                                         uint32_t out_cols,
                                                         uint32_t in_cols,
                                                         std::shared_ptr<const CpuPack>* slot)
{
    if (slot != nullptr)
    {
        const std::shared_ptr<const CpuPack> fast = std::atomic_load_explicit(slot, std::memory_order_acquire);
        if (fast)
        {
            const auto* pack = static_cast<const LinearPack*>(fast.get());
            if (pack->out_cols == out_cols && pack->in_cols == in_cols && pack->layer != nullptr)
                return std::static_pointer_cast<const LinearPack>(fast);
        }
    }

    // Shard build mutexes by weight address to serialize only the cold pack.
    static std::mutex build_locks[64];
    const uintptr_t addr = reinterpret_cast<uintptr_t>(w);
    std::mutex& build_mutex = build_locks[(addr >> 6) & 63u];
    build_mutex.lock();
    try
    {
        if (slot != nullptr)
        {
            const std::shared_ptr<const CpuPack> cached = std::atomic_load_explicit(slot, std::memory_order_acquire);
            if (cached)
            {
                const auto* pack = static_cast<const LinearPack*>(cached.get());
                if (pack->out_cols == out_cols && pack->in_cols == in_cols && pack->layer != nullptr)
                {
                    build_mutex.unlock();
                    return std::static_pointer_cast<const LinearPack>(cached);
                }
            }
        }

        // Always pack using canonical host threads so an OpenMP worker never pins nt = 1.
        const int nt = (static_cast<uint64_t>(out_cols) * in_cols >= 512ull * 1024)
                           ? ncnn_max_threads()
                           : 1;
        auto built = std::make_shared<LinearPack>();
        built->out_cols = out_cols;
        built->in_cols = in_cols;
        built->nt = nt;

        ncnn::ParamDict pd;
#if defined(__aarch64__) || defined(_M_ARM64)
        auto* raw = static_cast<ncnn::Gemm*>(ncnn::create_layer_cpu(ncnn::LayerType::Gemm));
        if (raw == nullptr)
        {
            build_mutex.unlock();
            return {};
        }
        built->layer = raw;
        pd.set(0, 1.0f);
        pd.set(1, 1.0f);
        pd.set(2, 0);
        pd.set(3, 1);
        pd.set(4, 0);
        pd.set(5, 1);
        pd.set(6, 1);
        pd.set(7, 0);
        pd.set(8, static_cast<int>(out_cols));
        pd.set(9, static_cast<int>(in_cols));
        pd.set(10, -1);
        pd.set(12, 1);
        pd.set(13, 1);
        if (raw->load_param(pd) != 0)
        {
            build_mutex.unlock();
            return {};
        }
        // Weight storage is immutable for the model lifetime; wrap without copy.
        raw->B_data = mat_view(w, out_cols, in_cols);
#else
        auto* raw = static_cast<ncnn::InnerProduct*>(ncnn::create_layer_cpu(ncnn::LayerType::InnerProduct));
        if (raw == nullptr)
        {
            build_mutex.unlock();
            return {};
        }
        built->layer = raw;
        const int weight_size = static_cast<int>(static_cast<uint64_t>(out_cols) * in_cols);
        pd.set(0, static_cast<int>(out_cols));
        pd.set(1, 0);
        pd.set(2, weight_size);
        if (raw->load_param(pd) != 0)
        {
            build_mutex.unlock();
            return {};
        }
        // Weight storage is immutable for the model lifetime; wrap without copy.
        raw->weight_data = mat_view_1d(w, static_cast<size_t>(weight_size));
#endif

        const ncnn::Option opt = make_opt(nt);
        if (raw->create_pipeline(opt) != 0)
        {
            build_mutex.unlock();
            return {};
        }

        built->pack_bytes = static_cast<uint64_t>(out_cols) * in_cols * sizeof(float);
        if (slot != nullptr)
            std::atomic_store_explicit(slot, std::shared_ptr<const CpuPack>(built), std::memory_order_release);
        build_mutex.unlock();
        return built;
    }
    catch (...)
    {
        build_mutex.unlock();
        throw;
    }
}

static bool f32_linear(const float* w,
                       uint32_t out_cols,
                       uint32_t in_cols,
                       const float* in,
                       size_t in_stride,
                       size_t rows,
                       float* out,
                       size_t out_stride,
                       int threads,
                       std::shared_ptr<const CpuPack>* pack,
                       bool allow_pack)
{
    if (!allow_pack || pack == nullptr || w == nullptr || in == nullptr || out == nullptr)
        return false;
    if (rows == 0 || in_cols < 64 || out_cols == 0 || in_stride != in_cols || out_stride != out_cols)
        return false;
    const uint64_t elems = static_cast<uint64_t>(out_cols) * in_cols;
#if defined(__aarch64__) || defined(_M_ARM64)
    (void)threads;
    // Gemm beats native NEON on M >= 8 and small decode (<= 2M weights).
    if (rows < 8 && !(rows == 1 && elems <= 2ull * 1024 * 1024))
        return false;
#if defined(_OPENMP)
    if (omp_in_parallel() != 0 && elems >= 512ull * 1024)
        return false;
#endif
#else
    // InnerProduct wins on prefill (M >= 32) and small-N decode.
    if (rows < 32 && !(rows == 1 && out_cols <= 512))
        return false;
#endif
    const uint64_t int_max = static_cast<uint64_t>(std::numeric_limits<int>::max());
    if (elems > int_max || rows > int_max)
        return false;

    const std::shared_ptr<const LinearPack> cached = get_linear_pack(w, out_cols, in_cols, pack);
    if (!cached)
        return false;
    // Bypass thread-local pool for large workspaces so peak buffers return immediately to the OS.
    const bool use_pool = rows * static_cast<uint64_t>(in_cols) <= 256ull * 1024;
#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(_OPENMP)
    if (omp_in_parallel() != 0 && cached->nt > 1)
        return false;
#endif
    const ncnn::Option opt = make_opt(cached->nt, true, use_pool);
    const std::vector<ncnn::Mat> bottom = {mat_view(in, rows, in_cols)};
    std::vector<ncnn::Mat> top = {mat_view(out, rows, out_cols)};
    if (cached->layer->forward(bottom, top, opt) != 0)
        return false;
    const ncnn::Mat& res = top[0];
#else
    const int call_nt = std::min(std::max(1, threads), ncnn_threads());
    const ncnn::Option opt = make_opt(call_nt, true, use_pool);
    const ncnn::Mat in_mat = mat_view(in, rows, in_cols);
    ncnn::Mat res = mat_view(out, rows, out_cols);
    if (cached->layer->forward(in_mat, res, opt) != 0)
        return false;
#endif
    if (res.data != out)
    {
        if (res.dims != 2
            || res.w != static_cast<int>(out_cols)
            || res.h != static_cast<int>(rows)
            || res.elemsize != sizeof(float))
        {
            return false;
        }
        std::memcpy(out, res.data, rows * static_cast<size_t>(out_cols) * sizeof(float));
    }
    return true;
}

// Stateless thread-local RMSNorm and LayerNorm wrappers.

struct NormScratch
{
    ncnn::RMSNorm* rms = nullptr;
    ncnn::LayerNorm* ln = nullptr;
    std::vector<float> gamma_buf;
    std::vector<float> beta_buf;

    ~NormScratch()
    {
        delete rms;
        delete ln;
    }
};

static NormScratch& norm_scratch() noexcept
{
    static thread_local NormScratch scratch;
    return scratch;
}

static bool bind_norm_param(const TensorData& src,
                            uint32_t cols,
                            float offset,
                            std::vector<float>& buf,
                            ncnn::Mat& dst)
{
    if (src.element_count() != cols)
        return false;
    if (src.dtype == DType::Float32)
    {
        const Span<const float> vals = src.float32_values();
        if (vals.size() != cols)
            return false;
        if (offset == 0.0f)
        {
            dst = mat_view_1d(vals.data(), cols);
            return true;
        }
        buf.resize(cols);
        for (uint32_t i = 0; i < cols; ++i)
            buf[i] = vals[i] + offset;
        dst = mat_view_1d(buf.data(), cols);
        return true;
    }
    if (src.dtype == DType::BFloat16)
    {
        const Span<const uint16_t> vals = src.bfloat16_values();
        if (vals.size() != cols)
            return false;
        buf.resize(cols);
        for (uint32_t i = 0; i < cols; ++i)
            buf[i] = bit_cast_u32_to_f32(static_cast<uint32_t>(vals[i]) << 16) + offset;
        dst = mat_view_1d(buf.data(), cols);
        return true;
    }
    return false;
}

static bool run_norm_layer(const ncnn::Layer* layer, const float* in, size_t rows, uint32_t cols, float* out)
{
#if defined(_OPENMP)
    const int team = std::min(ncnn_threads(), static_cast<int>(rows));
    if (out != in && rows > 1 && team > 1)
    {
        // Copy and normalize per-thread slices in one OpenMP region so ncnn does
        // not spawn a second barriered loop after a single-threaded memcpy.
        std::atomic<bool> ok{true};
#pragma omp parallel num_threads(team)
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            const size_t nthreads = static_cast<size_t>(omp_get_num_threads());
            const size_t r0 = rows * tid / nthreads;
            const size_t r1 = rows * (tid + 1) / nthreads;
            if (r1 > r0)
            {
                const size_t off = r0 * cols;
                const size_t count = r1 - r0;
                std::memcpy(out + off, in + off, count * cols * sizeof(float));
                const ncnn::Option opt = make_opt(1);
                ncnn::Mat mat = mat_view(out + off, count, cols);
                if (layer->forward_inplace(mat, opt) != 0)
                    ok.store(false, std::memory_order_relaxed);
            }
        }
        return ok.load(std::memory_order_relaxed);
    }
#endif
    if (out != in)
        std::memcpy(out, in, rows * static_cast<size_t>(cols) * sizeof(float));

    const ncnn::Option opt = make_opt(std::min(ncnn_threads(), static_cast<int>(rows)));
    ncnn::Mat mat = mat_view(out, rows, cols);
    return layer->forward_inplace(mat, opt) == 0;
}

static bool ncnn_rms_norm(const float* in,
                          size_t rows,
                          uint32_t cols,
                          const TensorData& w,
                          float eps,
                          float offset,
                          float* out)
{
    if (in == nullptr || out == nullptr || rows == 0 || cols == 0
        || (w.dtype != DType::Float32 && w.dtype != DType::BFloat16)
        || w.shape.size() != 1 || w.shape[0] != cols)
    {
        return false;
    }

    NormScratch& s = norm_scratch();
    if (s.rms == nullptr)
        s.rms = static_cast<ncnn::RMSNorm*>(ncnn::create_layer_cpu(ncnn::LayerType::RMSNorm));
    if (s.rms == nullptr || !bind_norm_param(w, cols, offset, s.gamma_buf, s.rms->gamma_data))
        return false;

    s.rms->affine_size = static_cast<int>(cols);
    s.rms->eps = eps;
    s.rms->affine = 1;
    const bool ok = run_norm_layer(s.rms, in, rows, cols, out);
    s.rms->gamma_data.release();
    return ok;
}

static bool ncnn_layer_norm(const float* in,
                            size_t rows,
                            uint32_t cols,
                            const TensorData& w,
                            const TensorData& b,
                            float eps,
                            float* out)
{
    if (in == nullptr || out == nullptr || rows == 0 || cols == 0
        || (w.dtype != DType::Float32 && w.dtype != DType::BFloat16)
        || (b.dtype != DType::Float32 && b.dtype != DType::BFloat16)
        || w.shape.size() != 1 || b.shape.size() != 1
        || w.shape[0] != cols || b.shape[0] != cols)
    {
        return false;
    }

    NormScratch& s = norm_scratch();
    if (s.ln == nullptr)
        s.ln = static_cast<ncnn::LayerNorm*>(ncnn::create_layer_cpu(ncnn::LayerType::LayerNorm));
    if (s.ln == nullptr
        || !bind_norm_param(w, cols, 0.0f, s.gamma_buf, s.ln->gamma_data)
        || !bind_norm_param(b, cols, 0.0f, s.beta_buf, s.ln->beta_data))
    {
        if (s.ln != nullptr)
        {
            s.ln->gamma_data.release();
            s.ln->beta_data.release();
        }
        return false;
    }

    s.ln->affine_size = static_cast<int>(cols);
    s.ln->eps = eps;
    s.ln->affine = 1;
    const bool ok = run_norm_layer(s.ln, in, rows, cols, out);
    s.ln->gamma_data.release();
    s.ln->beta_data.release();
    return ok;
}

// Stateless ncnn Softmax and Swish layers.

struct StaticLayer
{
    ncnn::Layer* layer = nullptr;

    StaticLayer(int type_index, const ncnn::ParamDict& pd)
    {
        ncnn::Layer* raw = ncnn::create_layer_cpu(type_index);
        if (raw == nullptr)
            return;
        const ncnn::Option opt = make_opt(ncnn_threads());
        if (raw->load_param(pd) != 0 || raw->create_pipeline(opt) != 0)
        {
            delete raw;
            return;
        }
        layer = raw;
    }

    ~StaticLayer()
    {
        if (layer != nullptr)
        {
            ncnn::Option opt;
            layer->destroy_pipeline(opt);
            delete layer;
        }
    }
};

static ncnn::ParamDict softmax_params()
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 1);
    return pd;
}

static ncnn::Layer* swish_layer() noexcept
{
    static const StaticLayer shared(ncnn::LayerType::Swish, ncnn::ParamDict{});
    return shared.layer;
}

static void softmax(float* v, uint32_t rows, uint32_t cols) noexcept
{
    if (v == nullptr || rows == 0 || cols == 0)
        return;
    // Small router vectors run faster directly on micro kernels without ncnn::Mat setup.
    if (static_cast<uint64_t>(rows) * cols <= 256)
    {
        native_softmax(v, rows, cols);
        return;
    }
    // ncnn::Softmax is stateless across widths; share one static instance.
    static const StaticLayer shared(ncnn::LayerType::Softmax, softmax_params());
    if (shared.layer == nullptr)
    {
        native_softmax(v, rows, cols);
        return;
    }

    const ncnn::Option opt = make_opt(std::min(ncnn_threads(), static_cast<int>(rows)));
    ncnn::Mat mat = mat_view(v, rows, cols);
    if (shared.layer->forward_inplace(mat, opt) != 0)
        native_softmax(v, rows, cols);
}

static decltype(CpuMicroOps{}.float_silu_inplace) g_silu_fb = nullptr;
static decltype(CpuMicroOps{}.float_silu_mul) g_silu_mul_fb = nullptr;
static uint32_t g_silu_min = 64;
static uint32_t g_silu_mul_min = 64;

static void silu_inplace(float* v, uint32_t n) noexcept
{
    if (n == 0 || v == nullptr)
        return;
    const uint32_t int_max = static_cast<uint32_t>(std::numeric_limits<int>::max());
    ncnn::Layer* layer = (n >= g_silu_min && n <= int_max) ? swish_layer() : nullptr;
    if (layer == nullptr)
    {
        g_silu_fb(v, n);
        return;
    }

    // FP32 ncnn::Swish::forward_inplace cannot fail cleanly without mutating `v`;
    // never re-run the in-place native kernel after entering forward_inplace.
    const ncnn::Option opt = make_opt(1, false);
    ncnn::Mat mat = mat_view_1d(v, n);
    (void)layer->forward_inplace(mat, opt);
}

static void silu_mul(float* dst,
                     const float* gate,
                     const float* up,
                     float alpha,
                     float off,
                     uint32_t n) noexcept
{
    if (n == 0 || dst == nullptr || gate == nullptr || up == nullptr)
        return;
    const uint32_t int_max = static_cast<uint32_t>(std::numeric_limits<int>::max());
    if (n < g_silu_mul_min || n > int_max || alpha != 1.0f || off != 0.0f)
    {
        g_silu_mul_fb(dst, gate, up, alpha, off, n);
        return;
    }
    const uintptr_t dst_begin = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t dst_end = dst_begin + static_cast<size_t>(n) * sizeof(float);
    const uintptr_t up_begin = reinterpret_cast<uintptr_t>(up);
    const uintptr_t up_end = up_begin + static_cast<size_t>(n) * sizeof(float);
    const uintptr_t gate_begin = reinterpret_cast<uintptr_t>(gate);
    const uintptr_t gate_end = gate_begin + static_cast<size_t>(n) * sizeof(float);
    const bool bad_overlap = (dst_begin < up_end && up_begin < dst_end)
                             || (dst != gate && dst_begin < gate_end && gate_begin < dst_end);
    ncnn::Layer* layer = bad_overlap ? nullptr : swish_layer();
    if (layer == nullptr)
    {
        g_silu_mul_fb(dst, gate, up, alpha, off, n);
        return;
    }

    if (dst != gate)
        std::memcpy(dst, gate, static_cast<size_t>(n) * sizeof(float));

    const ncnn::Option opt = make_opt(1, false);
    ncnn::Mat mat = mat_view_1d(dst, n);
    if (layer->forward_inplace(mat, opt) != 0)
    {
        if (dst != gate)
            g_silu_mul_fb(dst, gate, up, alpha, off, n);
        return;
    }
    float* __restrict d = dst;
    const float* __restrict u = up;
    for (uint32_t i = 0; i < n; ++i)
        d[i] *= u[i];
}

void register_ncnn_macro_ops(CpuMacroOps& ops) noexcept
{
    ops.f32_linear = f32_linear;
    ops.rms_norm = ncnn_rms_norm;
    ops.layer_norm = ncnn_layer_norm;
    ops.softmax = softmax;
}

void register_ncnn_micro_ops(CpuMicroOps& ops, uint64_t enabled_isa) noexcept
{
    if (enabled_isa == 0)
    {
        g_silu_min = 64;
        g_silu_mul_min = 64;
    }
    else if ((enabled_isa & CpuIsaArmNeon) != 0)
    {
        g_silu_min = 256;
        g_silu_mul_min = 512;
    }
    else
    {
        return;
    }
    g_silu_fb = ops.float_silu_inplace;
    g_silu_mul_fb = ops.float_silu_mul;
    ops.float_silu_inplace = silu_inplace;
    ops.float_silu_mul = silu_mul;
}

const char* ncnn_cpu_arch_name() noexcept
{
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    if (ncnn::cpu_support_x86_avx512_bf16() != 0)
        return "x86-avx512-bf16";
    if (ncnn::cpu_support_x86_avx512() != 0)
        return "x86-avx512";
    if (ncnn::cpu_support_x86_avx2() != 0)
        return "x86-avx2";
    if (ncnn::cpu_support_x86_avx() != 0)
        return "x86-avx";
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (ncnn::cpu_support_arm_sve2() != 0)
        return "arm-sve2";
    if (ncnn::cpu_support_arm_bf16() != 0)
        return "arm-bf16";
    if (ncnn::cpu_support_arm_asimdhp() != 0)
        return "arm-neon-fp16";
    if (ncnn::cpu_support_arm_neon() != 0)
        return "arm-neon";
#endif
    return "scalar";
}

const char* ncnn_version_string() noexcept
{
#ifdef NCNN_VERSION_STRING
    return NCNN_VERSION_STRING;
#else
    return "unknown";
#endif
}

int ncnn_kmp_blocktime() noexcept
{
#if defined(_OPENMP)
    return ncnn::get_kmp_blocktime();
#else
    return 0;
#endif
}

void ncnn_set_kmp_blocktime(int blocktime) noexcept
{
#if defined(_OPENMP)
    ncnn::set_kmp_blocktime(blocktime);
#else
    (void)blocktime;
#endif
}

} // namespace moe
} // namespace ncnn
