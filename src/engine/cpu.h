#ifndef NCNN_MOE_CPU_H
#define NCNN_MOE_CPU_H

#include "ncnn/moe/platform.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>

#define NCNN_MOE_CPUID_1_ECX_SSSE3_BIT        9
#define NCNN_MOE_CPUID_1_ECX_FMA_BIT          12
#define NCNN_MOE_CPUID_1_ECX_OSXSAVE_BIT      27
#define NCNN_MOE_CPUID_1_ECX_AVX_BIT          28
#define NCNN_MOE_CPUID_7_EBX_AVX2_BIT         5
#define NCNN_MOE_CPUID_7_EBX_AVX512F_BIT      16
#define NCNN_MOE_CPUID_7_EBX_AVX512DQ_BIT     17
#define NCNN_MOE_CPUID_7_EBX_AVX512BW_BIT     30
#define NCNN_MOE_CPUID_7_EBX_AVX512VL_BIT     31
#define NCNN_MOE_CPUID_7_ECX_AVX512VNNI_BIT   11
#define NCNN_MOE_CPUID_7_1_EAX_AVXVNNI_BIT    4
#define NCNN_MOE_CPUID_7_1_EAX_AVX512BF16_BIT 5
#define NCNN_MOE_CPUID_7_EDX_AMX_BF16_BIT     22
#define NCNN_MOE_CPUID_7_EDX_AMX_TILE_BIT     24
#define NCNN_MOE_CPUID_7_EDX_AMX_INT8_BIT     25
#define NCNN_MOE_XSTATE_XMM_BIT               1
#define NCNN_MOE_XSTATE_YMM_BIT               2
#define NCNN_MOE_XSTATE_OPMASK_BIT            5
#define NCNN_MOE_XSTATE_ZMM_HI256_BIT         6
#define NCNN_MOE_XSTATE_HI16_ZMM_BIT          7
#define NCNN_MOE_XSTATE_TILECFG_BIT           17
#define NCNN_MOE_XSTATE_TILEDATA_BIT          18

namespace ncnn {
namespace moe {

NCNN_MOE_NODISCARD uint64_t cpu_isa_flags() noexcept;
NCNN_MOE_NODISCARD std::string cpu_isa_names(uint64_t flags);
NCNN_MOE_NODISCARD uint32_t get_physical_cpu_count();

NCNN_MOE_NODISCARD uint64_t physical_memory_size() noexcept;
NCNN_MOE_NODISCARD uint64_t available_memory_size() noexcept;

typedef void (*CpuTaskFunc)(void* userdata);

// A caller owns at most one outstanding callback. wait() releases the slot
// before the caller reuses the input or reads the result.
class CpuTaskWorker
{
public:
    CpuTaskWorker() = default;
    ~CpuTaskWorker();

    NCNN_MOE_NODISCARD bool try_submit(CpuTaskFunc fn, void* userdata) noexcept;
    void wait() noexcept;

private:
    CpuTaskWorker(const CpuTaskWorker&);
    CpuTaskWorker& operator=(const CpuTaskWorker&);

    void worker_loop();

    Mutex mutex;
    ConditionVariable ready;
    ConditionVariable finished;
    std::thread worker;
    CpuTaskFunc task = nullptr;
    void* data = nullptr;
    bool stop = false;
};

struct CpuThreadBudget
{
    uint32_t num_threads;
    uint32_t num_io_threads;
    // Staged teams can expand into the static I/O and service reservation.
    uint32_t max_threads;
};

NCNN_MOE_NODISCARD CpuThreadBudget resolve_cpu_thread_budget(uint32_t num_io_threads = 0) noexcept;

// Scopes thread limits and parallel wait time; explicit wait settings win,
// and prior runtime state is restored.
class CpuOpenMpThreadLimitScope
{
public:
    CpuOpenMpThreadLimitScope() noexcept;
    ~CpuOpenMpThreadLimitScope() noexcept;

    void set(uint32_t limit) noexcept;

private:
    CpuOpenMpThreadLimitScope(const CpuOpenMpThreadLimitScope&);
    CpuOpenMpThreadLimitScope& operator=(const CpuOpenMpThreadLimitScope&);

    uint32_t previous = 0;
    int previous_blocktime = 0;
    bool restore_blocktime = false;
};

// Returns the current thread's OpenMP limit.
NCNN_MOE_NODISCARD uint32_t cpu_openmp_thread_limit() noexcept;

// Leases compute capacity without creating threads or managing I/O workers.
class CpuThreadBudgetController
{
public:
    class Lease
    {
    public:
        Lease()
            : owner(0),
              count(0),
              base_count(0)
        {
        }
        ~Lease();

        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&& other) noexcept;

        NCNN_MOE_NODISCARD uint32_t size() const noexcept
        {
            return count;
        }
        NCNN_MOE_NODISCARD bool empty() const noexcept
        {
            return count == 0;
        }

    private:
        friend class CpuThreadBudgetController;
        Lease(const Lease&);
        Lease& operator=(const Lease&);
        Lease(CpuThreadBudgetController* _owner, uint32_t _count, uint32_t _base_count) noexcept;
        void release() noexcept;

        CpuThreadBudgetController* owner;
        uint32_t count;
        uint32_t base_count;
    };

    explicit CpuThreadBudgetController(CpuThreadBudget _thread_budget) noexcept;

    NCNN_MOE_NODISCARD const CpuThreadBudget& budget() const noexcept
    {
        return thread_budget;
    }

    // Acquires up to requested compute threads, blocking until at least one is available.
    NCNN_MOE_NODISCARD Lease acquire_compute(uint32_t requested, bool use_extra_threads = true);

    // Attempts a lock-free non-blocking acquisition of up to requested compute threads.
    NCNN_MOE_NODISCARD Lease try_acquire_compute(uint32_t requested, bool use_extra_threads = true) noexcept;

    // Returns the number of currently available compute threads without locking.
    NCNN_MOE_NODISCARD uint32_t available(bool use_extra_threads = true) const noexcept;

private:
    void release(const Lease& lease) noexcept;

    CpuThreadBudget thread_budget;
    AtomicUint64 packed_state;
    AtomicInt32 waiters;
    mutable Mutex wait_mutex;
    ConditionVariable changed;
};

// Pin the calling OpenMP worker to a distinct physical CPU core.  On Windows
// the default placement can put a full team on the SMT siblings of half the
// cores, which roughly halves GEMM throughput.  Idempotent per thread.
void cpu_bind_thread() noexcept;

// Select a team size for the given work shape.
NCNN_MOE_NODISCARD uint32_t choose_cpu_team_size(uint64_t work_units,
                                                 uint32_t independent_work_items,
                                                 uint32_t threads_per_work_item,
                                                 uint32_t available_threads) noexcept;

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_CPU_H
