#include "kernels/cpu/ncnn/ncnn_macro.h"

#include "engine/cpu.h"
#include "kernels/cpu/cpu_ops.h"
#include "ncnn/moe/runtime.h"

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
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

static int ncnn_threads() noexcept
{
#if defined(_OPENMP)
    if (omp_in_parallel() != 0)
        return 1;
#endif
    const int limit = static_cast<int>(cpu_openmp_thread_limit());
    const int big = ncnn::get_physical_big_cpu_count();
    return big > 0 ? std::min(limit, big) : limit;
}

static ncnn::PoolAllocator* ncnn_linear_pool() noexcept
{
    static ncnn::PoolAllocator pool;
    return &pool;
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
                                                         int threads,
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
    const std::lock_guard<std::mutex> lock(build_locks[(addr >> 6) & 63u]);
    if (slot != nullptr)
    {
        const std::shared_ptr<const CpuPack> cached = std::atomic_load_explicit(slot, std::memory_order_acquire);
        if (cached)
        {
            const auto* pack = static_cast<const LinearPack*>(cached.get());
            if (pack->out_cols == out_cols && pack->in_cols == in_cols && pack->layer != nullptr)
                return std::static_pointer_cast<const LinearPack>(cached);
        }
    }

    const int nt = (static_cast<uint64_t>(out_cols) * in_cols >= 512ull * 1024)
                       ? std::max(1, threads)
                       : 1;
    auto built = std::make_shared<LinearPack>();
    built->out_cols = out_cols;
    built->in_cols = in_cols;
    built->nt = nt;

    ncnn::ParamDict pd;
#if defined(__aarch64__) || defined(_M_ARM64)
    auto* raw = static_cast<ncnn::Gemm*>(ncnn::create_layer_cpu(ncnn::LayerType::Gemm));
    if (raw == nullptr)
        return {};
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
        return {};
    // Weight storage is immutable for the model lifetime; wrap without copy.
    raw->B_data = mat_view(w, out_cols, in_cols);
#else
    auto* raw = static_cast<ncnn::InnerProduct*>(ncnn::create_layer_cpu(ncnn::LayerType::InnerProduct));
    if (raw == nullptr)
        return {};
    built->layer = raw;
    const int weight_size = static_cast<int>(static_cast<uint64_t>(out_cols) * in_cols);
    pd.set(0, static_cast<int>(out_cols));
    pd.set(1, 0);
    pd.set(2, weight_size);
    if (raw->load_param(pd) != 0)
        return {};
    // Weight storage is immutable for the model lifetime; wrap without copy.
    raw->weight_data = mat_view_1d(w, static_cast<size_t>(weight_size));
#endif

    const ncnn::Option opt = make_opt(nt);
    if (raw->create_pipeline(opt) != 0)
        return {};

    built->pack_bytes = static_cast<uint64_t>(out_cols) * in_cols * sizeof(float);
    if (slot != nullptr)
        std::atomic_store_explicit(slot, std::shared_ptr<const CpuPack>(built), std::memory_order_release);
    return built;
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
    // Gemm beats native NEON on M >= 8 and small decode (<= 2M weights).
    if (rows < 8 && !(rows == 1 && elems <= 2ull * 1024 * 1024))
        return false;
#if defined(_OPENMP)
    if (omp_in_parallel() != 0 && elems >= 512ull * 1024)
        return false;
#else
    (void)threads;
#endif
#else
    // InnerProduct wins on prefill (M >= 32) and small-N decode.
    if (rows < 32 && !(rows == 1 && out_cols <= 512))
        return false;
#endif
    const uint64_t int_max = static_cast<uint64_t>(std::numeric_limits<int>::max());
    if (elems > int_max || rows > int_max)
        return false;

    const int nt = std::min(std::max(1, threads), ncnn_threads());
    const std::shared_ptr<const LinearPack> cached = get_linear_pack(w, out_cols, in_cols, nt, pack);
    if (!cached)
        return false;
#if defined(_OPENMP)
    if (omp_in_parallel() != 0 && cached->nt > 1)
        return false;
#endif

    const ncnn::Option opt = make_opt(cached->nt, true, true);
#if defined(__aarch64__) || defined(_M_ARM64)
    const std::vector<ncnn::Mat> bottom = {mat_view(in, rows, in_cols)};
    std::vector<ncnn::Mat> top = {mat_view(out, rows, out_cols)};
    if (cached->layer->forward(bottom, top, opt) != 0)
        return false;
    const ncnn::Mat& res = top[0];
#else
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

// Cached RMSNorm and LayerNorm parameter blobs.

struct NormKey
{
    const void* gamma = nullptr;
    const void* beta = nullptr;
    uint32_t cols = 0;
    uint32_t eps_bits = 0;
    uint32_t offset_bits = 0;
    uint8_t gamma_dtype = 0;
    uint8_t beta_dtype = 0;

    bool operator==(const NormKey& other) const noexcept
    {
        return gamma == other.gamma && beta == other.beta
               && cols == other.cols && eps_bits == other.eps_bits
               && offset_bits == other.offset_bits
               && gamma_dtype == other.gamma_dtype && beta_dtype == other.beta_dtype;
    }
};

struct NormKeyHash
{
    size_t operator()(const NormKey& k) const noexcept
    {
        uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k.gamma));
        h ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k.beta)) + 0x9e3779b97f4a7c15ull
             + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.cols) << 32;
        h ^= static_cast<uint64_t>(k.eps_bits) ^ (static_cast<uint64_t>(k.offset_bits) << 17);
        h ^= static_cast<uint64_t>(k.gamma_dtype) << 8;
        h ^= static_cast<uint64_t>(k.beta_dtype) << 16;
        return static_cast<size_t>(h);
    }
};

struct CachedNorm
{
    ncnn::Layer* layer = nullptr;
    ncnn::Mat gamma_data;
    ncnn::Mat beta_data;

    ~CachedNorm()
    {
        if (layer != nullptr)
        {
            ncnn::Option opt;
            layer->destroy_pipeline(opt);
            delete layer;
        }
    }
};

static bool fill_norm_param(const TensorData& src, uint32_t cols, ncnn::Mat& dst, float offset = 0.0f)
{
    if (src.element_count() != cols)
        return false;
    dst = ncnn::Mat(static_cast<int>(cols));
    if (dst.empty())
        return false;
    float* ptr = dst;
    if (src.dtype == DType::Float32)
    {
        const std::span<const float> vals = src.float32_values();
        if (vals.size() != cols)
            return false;
        if (offset == 0.0f)
        {
            std::memcpy(ptr, vals.data(), static_cast<size_t>(cols) * sizeof(float));
        }
        else
        {
            for (uint32_t i = 0; i < cols; ++i)
                ptr[i] = vals[i] + offset;
        }
        return true;
    }
    if (src.dtype == DType::BFloat16)
    {
        const std::span<const uint16_t> vals = src.bfloat16_values();
        if (vals.size() != cols)
            return false;
        for (uint32_t i = 0; i < cols; ++i)
            ptr[i] = std::bit_cast<float>(static_cast<uint32_t>(vals[i]) << 16) + offset;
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

static std::shared_ptr<CachedNorm> get_cached_norm(const TensorData& w,
                                                   const TensorData* b,
                                                   uint32_t cols,
                                                   float eps,
                                                   float offset = 0.0f)
{
    const void* g_ptr = w.dtype == DType::Float32
                            ? static_cast<const void*>(w.float32_values().data())
                            : static_cast<const void*>(w.bfloat16_values().data());
    const void* b_ptr = b == nullptr
                            ? nullptr
                            : (b->dtype == DType::Float32
                                   ? static_cast<const void*>(b->float32_values().data())
                                   : static_cast<const void*>(b->bfloat16_values().data()));
    const NormKey key{
        g_ptr,
        b_ptr,
        cols,
        std::bit_cast<uint32_t>(eps),
        std::bit_cast<uint32_t>(offset),
        static_cast<uint8_t>(w.dtype),
        b == nullptr ? static_cast<uint8_t>(0) : static_cast<uint8_t>(b->dtype),
    };

    static std::mutex cache_mu;
    static std::unordered_map<NormKey, std::shared_ptr<CachedNorm>, NormKeyHash> cache;
    const std::lock_guard<std::mutex> lock(cache_mu);
    const auto it = cache.find(key);
    if (it != cache.end())
        return it->second;

    if (cache.size() >= 64)
        cache.clear();

    auto cached = std::make_shared<CachedNorm>();
    ncnn::ParamDict pd;
    pd.set(0, static_cast<int>(cols));
    pd.set(1, eps);
    pd.set(2, 1);

    if (b != nullptr)
    {
        auto* raw = static_cast<ncnn::LayerNorm*>(ncnn::create_layer_cpu(ncnn::LayerType::LayerNorm));
        if (raw == nullptr)
            return {};
        cached->layer = raw;
        if (raw->load_param(pd) != 0
            || !fill_norm_param(w, cols, cached->gamma_data)
            || !fill_norm_param(*b, cols, cached->beta_data))
        {
            return {};
        }
        raw->gamma_data = cached->gamma_data;
        raw->beta_data = cached->beta_data;
    }
    else
    {
        auto* raw = static_cast<ncnn::RMSNorm*>(ncnn::create_layer_cpu(ncnn::LayerType::RMSNorm));
        if (raw == nullptr)
            return {};
        cached->layer = raw;
        if (raw->load_param(pd) != 0 || !fill_norm_param(w, cols, cached->gamma_data, offset))
            return {};
        raw->gamma_data = cached->gamma_data;
    }

    const ncnn::Option opt = make_opt(ncnn_threads());
    if (cached->layer->create_pipeline(opt) != 0)
        return {};

    cache.emplace(key, cached);
    return cached;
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

    const std::shared_ptr<CachedNorm> cached = get_cached_norm(w, nullptr, cols, eps, offset);
    if (!cached)
        return false;
    return run_norm_layer(cached->layer, in, rows, cols, out);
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

    const std::shared_ptr<CachedNorm> cached = get_cached_norm(w, &b, cols, eps);
    if (!cached)
        return false;
    return run_norm_layer(cached->layer, in, rows, cols, out);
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
    ncnn::Layer* layer = n >= g_silu_min ? swish_layer() : nullptr;
    if (layer == nullptr)
    {
        g_silu_fb(v, n);
        return;
    }

    const ncnn::Option opt = make_opt(1, false);
    ncnn::Mat mat = mat_view_1d(v, n);
    if (layer->forward_inplace(mat, opt) != 0)
        g_silu_fb(v, n);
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
    if (n < g_silu_mul_min || alpha != 1.0f || off != 0.0f)
    {
        g_silu_mul_fb(dst, gate, up, alpha, off, n);
        return;
    }
    const uintptr_t dst_begin = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t dst_end = dst_begin + static_cast<size_t>(n) * sizeof(float);
    const uintptr_t up_begin = reinterpret_cast<uintptr_t>(up);
    const uintptr_t up_end = up_begin + static_cast<size_t>(n) * sizeof(float);
    ncnn::Layer* layer = (dst_begin < up_end && up_begin < dst_end) ? nullptr : swish_layer();
    if (layer == nullptr)
    {
        g_silu_mul_fb(dst, gate, up, alpha, off, n);
        return;
    }

    if (dst != gate)
        std::memmove(dst, gate, static_cast<size_t>(n) * sizeof(float));

    const ncnn::Option opt = make_opt(1, false);
    ncnn::Mat mat = mat_view_1d(dst, n);
    if (layer->forward_inplace(mat, opt) != 0)
    {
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
