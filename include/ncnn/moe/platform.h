#ifndef NCNN_MOE_PLATFORM_H
#define NCNN_MOE_PLATFORM_H

#include <stddef.h>
#include <stdint.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

// Common status codes returned by C++03 runtime interfaces.
#define NCNN_MOE_OK                0
#define NCNN_MOE_ERR_INVALID_ARG   (-1)
#define NCNN_MOE_ERR_IO            (-2)
#define NCNN_MOE_ERR_INVALID_MODEL (-3)
#define NCNN_MOE_ERR_UNSUPPORTED   (-4)
#define NCNN_MOE_ERR_INTERNAL      (-5)
#define NCNN_MOE_ERR_BUSY          (-6)
#define NCNN_MOE_ERR_OUT_OF_MEMORY (-7)

#if defined(_MSC_VER)
#define NCNN_MOE_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define NCNN_MOE_FORCEINLINE inline __attribute__((always_inline))
#else
#define NCNN_MOE_FORCEINLINE inline
#endif

#define NCNN_MOE_UNUSED(x) ((void)(x))

namespace ncnn {
namespace moe {

// Provides 32-bit atomic operations without C++11 <atomic>.
struct AtomicInt32
{
    volatile int32_t value;

    // Initializes the atomic value before concurrent access.
    void init(int32_t v)
    {
        value = v;
    }

    // Loads the current value with acquire semantics.
    int32_t load() const
    {
#if defined(_MSC_VER)
        return static_cast<int32_t>(_InterlockedOr(const_cast<volatile long*>(reinterpret_cast<const volatile long*>(&value)), 0));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(const_cast<volatile int32_t*>(&value), __ATOMIC_ACQUIRE);
#else
        return value;
#endif
    }

    // Stores a new value with release semantics.
    void store(int32_t v)
    {
#if defined(_MSC_VER)
        _InterlockedExchange(reinterpret_cast<volatile long*>(&value), static_cast<long>(v));
#elif defined(__GNUC__) || defined(__clang__)
        __atomic_store_n(&value, v, __ATOMIC_RELEASE);
#else
        value = v;
#endif
    }

    // Atomically adds delta and returns the previous value.
    int32_t fetch_add(int32_t delta)
    {
#if defined(_MSC_VER)
        return static_cast<int32_t>(_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(&value), static_cast<long>(delta)));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_fetch_add(&value, delta, __ATOMIC_ACQ_REL);
#else
        int32_t prev = value;
        value = prev + delta;
        return prev;
#endif
    }

    // Atomically subtracts delta and returns the previous value.
    int32_t fetch_sub(int32_t delta)
    {
#if defined(_MSC_VER)
        return static_cast<int32_t>(_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(&value), -static_cast<long>(delta)));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_fetch_sub(&value, delta, __ATOMIC_ACQ_REL);
#else
        int32_t prev = value;
        value = prev - delta;
        return prev;
#endif
    }

    // Atomically replaces the value and returns the previous value.
    int32_t exchange(int32_t desired)
    {
#if defined(_MSC_VER)
        return static_cast<int32_t>(_InterlockedExchange(reinterpret_cast<volatile long*>(&value), static_cast<long>(desired)));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_exchange_n(&value, desired, __ATOMIC_ACQ_REL);
#else
        int32_t prev = value;
        value = desired;
        return prev;
#endif
    }

    // Atomically compares with *expected and stores desired on match.
    // Updates *expected with the observed value on mismatch.
    bool compare_exchange(int32_t* expected, int32_t desired)
    {
#if defined(_MSC_VER)
        const long exp = static_cast<long>(*expected);
        const long prev = _InterlockedCompareExchange(reinterpret_cast<volatile long*>(&value), static_cast<long>(desired), exp);
        if (prev == exp)
            return true;
        *expected = static_cast<int32_t>(prev);
        return false;
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_compare_exchange_n(&value, expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#else
        if (value == *expected)
        {
            value = desired;
            return true;
        }
        *expected = value;
        return false;
#endif
    }
};

// Provides 64-bit atomic operations without C++11 <atomic>.
struct AtomicUint64
{
    volatile uint64_t value;

    // Initializes the atomic value before concurrent access.
    void init(uint64_t v)
    {
        value = v;
    }

    // Loads the current value with acquire semantics.
    uint64_t load() const
    {
#if defined(_MSC_VER)
        return static_cast<uint64_t>(_InterlockedOr64(const_cast<volatile long long*>(reinterpret_cast<const volatile long long*>(&value)), 0));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(const_cast<volatile uint64_t*>(&value), __ATOMIC_ACQUIRE);
#else
        return value;
#endif
    }

    // Stores a new value with release semantics.
    void store(uint64_t v)
    {
#if defined(_MSC_VER)
        _InterlockedExchange64(reinterpret_cast<volatile long long*>(&value), static_cast<long long>(v));
#elif defined(__GNUC__) || defined(__clang__)
        __atomic_store_n(&value, v, __ATOMIC_RELEASE);
#else
        value = v;
#endif
    }

    // Atomically adds delta and returns the previous value.
    uint64_t fetch_add(uint64_t delta)
    {
#if defined(_MSC_VER)
        return static_cast<uint64_t>(_InterlockedExchangeAdd64(reinterpret_cast<volatile long long*>(&value), static_cast<long long>(delta)));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_fetch_add(&value, delta, __ATOMIC_ACQ_REL);
#else
        uint64_t prev = value;
        value = prev + delta;
        return prev;
#endif
    }

    // Atomically subtracts delta and returns the previous value.
    uint64_t fetch_sub(uint64_t delta)
    {
#if defined(_MSC_VER)
        return static_cast<uint64_t>(_InterlockedExchangeAdd64(reinterpret_cast<volatile long long*>(&value), -static_cast<long long>(delta)));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_fetch_sub(&value, delta, __ATOMIC_ACQ_REL);
#else
        uint64_t prev = value;
        value = prev - delta;
        return prev;
#endif
    }

    // Atomically replaces the value and returns the previous value.
    uint64_t exchange(uint64_t desired)
    {
#if defined(_MSC_VER)
        return static_cast<uint64_t>(_InterlockedExchange64(reinterpret_cast<volatile long long*>(&value), static_cast<long long>(desired)));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_exchange_n(&value, desired, __ATOMIC_ACQ_REL);
#else
        uint64_t prev = value;
        value = desired;
        return prev;
#endif
    }

    // Atomically compares with *expected and stores desired on match.
    // Updates *expected with the observed value on mismatch.
    bool compare_exchange(uint64_t* expected, uint64_t desired)
    {
#if defined(_MSC_VER)
        const long long exp = static_cast<long long>(*expected);
        const long long prev = _InterlockedCompareExchange64(reinterpret_cast<volatile long long*>(&value), static_cast<long long>(desired), exp);
        if (prev == exp)
            return true;
        *expected = static_cast<uint64_t>(prev);
        return false;
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_compare_exchange_n(&value, expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#else
        if (value == *expected)
        {
            value = desired;
            return true;
        }
        *expected = value;
        return false;
#endif
    }
};

// Provides pointer atomic operations without C++11 <atomic>.
struct AtomicPtr
{
    void* volatile value;

    // Initializes the atomic pointer before concurrent access.
    void init(void* v)
    {
        value = v;
    }

    // Loads the current pointer with acquire semantics.
    void* load() const
    {
#if defined(_MSC_VER)
        return _InterlockedCompareExchangePointer(const_cast<void* volatile*>(&value), 0, 0);
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(const_cast<void* volatile*>(&value), __ATOMIC_ACQUIRE);
#else
        return value;
#endif
    }

    // Stores a new pointer with release semantics.
    void store(void* v)
    {
#if defined(_MSC_VER)
        _InterlockedExchangePointer(&value, v);
#elif defined(__GNUC__) || defined(__clang__)
        __atomic_store_n(&value, v, __ATOMIC_RELEASE);
#else
        value = v;
#endif
    }

    // Atomically replaces the pointer and returns the previous pointer.
    void* exchange(void* desired)
    {
#if defined(_MSC_VER)
        return _InterlockedExchangePointer(&value, desired);
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_exchange_n(&value, desired, __ATOMIC_ACQ_REL);
#else
        void* prev = value;
        value = desired;
        return prev;
#endif
    }

    // Atomically compares with *expected and stores desired on match.
    // Updates *expected with the observed pointer on mismatch.
    bool compare_exchange(void** expected, void* desired)
    {
#if defined(_MSC_VER)
        void* const exp = *expected;
        void* const prev = _InterlockedCompareExchangePointer(&value, desired, exp);
        if (prev == exp)
            return true;
        *expected = prev;
        return false;
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_compare_exchange_n(&value, expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#else
        if (value == *expected)
        {
            value = desired;
            return true;
        }
        *expected = value;
        return false;
#endif
    }
};

// Emits a short spin-wait hint inside lock-free retry loops.
static NCNN_MOE_FORCEINLINE void cpu_pause()
{
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_pause();
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("yield" : : : "memory");
#endif
}

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_PLATFORM_H
