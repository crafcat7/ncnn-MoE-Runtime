#ifndef NCNN_MOE_PLATFORM_H
#define NCNN_MOE_PLATFORM_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <string>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if !defined(_WIN32)
#include <pthread.h>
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

#if (__cplusplus >= 201703L) || (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L)
#define NCNN_MOE_NODISCARD [[nodiscard]]
#else
#define NCNN_MOE_NODISCARD
#endif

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

// spin-wait hint for lock-free loops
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

class ConditionVariable;

// mutual exclusion lock
class Mutex
{
public:
    Mutex();
    ~Mutex();
    void lock();
    void unlock();

private:
    Mutex(const Mutex&);
    Mutex& operator=(const Mutex&);
    friend class ConditionVariable;

#if defined(_WIN32)
    void* handle;
#else
    pthread_mutex_t mutex;
#endif
};

// condition variable paired with Mutex
class ConditionVariable
{
public:
    ConditionVariable();
    ~ConditionVariable();
    void wait(Mutex& mutex);
    // return true if signaled, false on timeout
    bool wait_for_ms(Mutex& mutex, uint32_t timeout_ms);
    bool wait_for_us(Mutex& mutex, uint32_t timeout_us);
    void signal();
    void broadcast();

private:
    ConditionVariable(const ConditionVariable&);
    ConditionVariable& operator=(const ConditionVariable&);

#if defined(_WIN32)
    void* handle;
#else
    pthread_cond_t cond;
#endif
};

// return monotonic timestamp in microseconds
uint64_t monotonic_time_us();

// sleep current thread for milliseconds
void sleep_ms(uint32_t ms);

// Reinterprets 32-bit float bits as an unsigned integer without strict-aliasing UB.
static NCNN_MOE_FORCEINLINE uint32_t bit_cast_f32_to_u32(float value) noexcept
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Reinterprets 32-bit unsigned integer bits as a float.
static NCNN_MOE_FORCEINLINE float bit_cast_u32_to_f32(uint32_t bits) noexcept
{
    float value = 0.0f;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// Reinterprets 64-bit float bits as an unsigned integer.
static NCNN_MOE_FORCEINLINE uint64_t bit_cast_f64_to_u64(double value) noexcept
{
    uint64_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Reinterprets 64-bit unsigned integer bits as a double.
static NCNN_MOE_FORCEINLINE double bit_cast_u64_to_f64(uint64_t bits) noexcept
{
    double value = 0.0;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// Reinterprets 8-bit unsigned bits as a signed int8.
static NCNN_MOE_FORCEINLINE int8_t bit_cast_u8_to_i8(uint8_t bits) noexcept
{
    int8_t value = 0;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// Reinterprets 16-bit unsigned bits as a signed int16.
static NCNN_MOE_FORCEINLINE int16_t bit_cast_u16_to_i16(uint16_t bits) noexcept
{
    int16_t value = 0;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// Reinterprets 32-bit unsigned bits as a signed int32.
static NCNN_MOE_FORCEINLINE int32_t bit_cast_u32_to_i32(uint32_t bits) noexcept
{
    int32_t value = 0;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// Reinterprets 64-bit unsigned bits as a signed int64.
static NCNN_MOE_FORCEINLINE int64_t bit_cast_u64_to_i64(uint64_t bits) noexcept
{
    int64_t value = 0;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// Reinterprets 64-bit signed bits as an unsigned int64.
static NCNN_MOE_FORCEINLINE uint64_t bit_cast_i64_to_u64(int64_t value) noexcept
{
    uint64_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Returns the number of trailing zero bits in mask, or 32 when mask is zero.
static NCNN_MOE_FORCEINLINE int countr_zero_u32(uint32_t mask) noexcept
{
    if (mask == 0)
        return 32;
#if defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanForward(&index, mask);
    return static_cast<int>(index);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(mask);
#else
    int count = 0;
    while ((mask & 1u) == 0u)
    {
        mask >>= 1;
        ++count;
    }
    return count;
#endif
}

// Clamps a float into [lo, hi].
static NCNN_MOE_FORCEINLINE float clamp_f32(float value, float lo, float hi) noexcept
{
    return value < lo ? lo : (value > hi ? hi : value);
}

// Clamps a double into [lo, hi].
static NCNN_MOE_FORCEINLINE double clamp_f64(double value, double lo, double hi) noexcept
{
    return value < lo ? lo : (value > hi ? hi : value);
}

// Clamps a 32-bit signed integer into [lo, hi].
static NCNN_MOE_FORCEINLINE int32_t clamp_i32(int32_t value, int32_t lo, int32_t hi) noexcept
{
    return value < lo ? lo : (value > hi ? hi : value);
}

// Clamps a 64-bit signed integer into [lo, hi].
static NCNN_MOE_FORCEINLINE int64_t clamp_i64(int64_t value, int64_t lo, int64_t hi) noexcept
{
    return value < lo ? lo : (value > hi ? hi : value);
}

// Clamps a 32-bit unsigned integer into [lo, hi].
static NCNN_MOE_FORCEINLINE uint32_t clamp_u32(uint32_t value, uint32_t lo, uint32_t hi) noexcept
{
    return value < lo ? lo : (value > hi ? hi : value);
}

// Clamps a 64-bit unsigned integer into [lo, hi].
static NCNN_MOE_FORCEINLINE uint64_t clamp_u64(uint64_t value, uint64_t lo, uint64_t hi) noexcept
{
    return value < lo ? lo : (value > hi ? hi : value);
}

// Returns true when text[0..text_len) begins with prefix[0..prefix_len).
inline bool str_starts_with(const char* text, size_t text_len, const char* prefix, size_t prefix_len) noexcept
{
    if (prefix_len == 0)
        return true;
    if (!text || !prefix || text_len < prefix_len)
        return false;
    return memcmp(text, prefix, prefix_len) == 0;
}

// Returns true when text[0..text_len) begins with NUL-terminated prefix.
inline bool str_starts_with(const char* text, size_t text_len, const char* prefix) noexcept
{
    if (!prefix)
        return false;
    return str_starts_with(text, text_len, prefix, strlen(prefix));
}

// Returns true when text begins with prefix.
inline bool str_starts_with(const std::string& text, const char* prefix) noexcept
{
    return str_starts_with(text.data(), text.size(), prefix);
}

// Returns true when text begins with prefix.
inline bool str_starts_with(const std::string& text, const std::string& prefix) noexcept
{
    return str_starts_with(text.data(), text.size(), prefix.data(), prefix.size());
}

// Returns true when text[0..text_len) ends with suffix[0..suffix_len).
inline bool str_ends_with(const char* text, size_t text_len, const char* suffix, size_t suffix_len) noexcept
{
    if (suffix_len == 0)
        return true;
    if (!text || !suffix || text_len < suffix_len)
        return false;
    return memcmp(text + text_len - suffix_len, suffix, suffix_len) == 0;
}

// Returns true when text[0..text_len) ends with NUL-terminated suffix.
inline bool str_ends_with(const char* text, size_t text_len, const char* suffix) noexcept
{
    if (!suffix)
        return false;
    return str_ends_with(text, text_len, suffix, strlen(suffix));
}

// Returns true when text ends with suffix.
inline bool str_ends_with(const std::string& text, const char* suffix) noexcept
{
    return str_ends_with(text.data(), text.size(), suffix);
}

// Returns true when text ends with suffix.
inline bool str_ends_with(const std::string& text, const std::string& suffix) noexcept
{
    return str_ends_with(text.data(), text.size(), suffix.data(), suffix.size());
}

// Parses an exact unsigned 32-bit decimal integer from [begin, end).
// Matches std::from_chars semantics: no whitespace/sign prefix and fails on partial match or overflow.
inline bool parse_u32(const char* begin, const char* end, uint32_t* out) noexcept
{
    if (!begin || !end || begin >= end || !out)
        return false;
    uint32_t acc = 0;
    for (const char* p = begin; p < end; ++p)
    {
        const char ch = *p;
        if (ch < '0' || ch > '9')
            return false;
        const uint32_t digit = static_cast<uint32_t>(ch - '0');
        if (acc > (UINT32_MAX - digit) / 10u)
            return false;
        acc = acc * 10u + digit;
    }
    *out = acc;
    return true;
}

// Parses an exact unsigned 64-bit decimal integer from [begin, end).
inline bool parse_u64(const char* begin, const char* end, uint64_t* out) noexcept
{
    if (!begin || !end || begin >= end || !out)
        return false;
    uint64_t acc = 0;
    for (const char* p = begin; p < end; ++p)
    {
        const char ch = *p;
        if (ch < '0' || ch > '9')
            return false;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (acc > (UINT64_MAX - digit) / 10ull)
            return false;
        acc = acc * 10ull + digit;
    }
    *out = acc;
    return true;
}

// Parses an exact signed 64-bit decimal integer from [begin, end).
inline bool parse_i64(const char* begin, const char* end, int64_t* out) noexcept
{
    if (!begin || !end || begin >= end || !out)
        return false;
    bool negative = false;
    const char* p = begin;
    if (*p == '-')
    {
        negative = true;
        ++p;
    }
    if (p >= end)
        return false;
    const uint64_t limit = negative ? (static_cast<uint64_t>(INT64_MAX) + 1ull) : static_cast<uint64_t>(INT64_MAX);
    uint64_t mag = 0;
    for (; p < end; ++p)
    {
        const char ch = *p;
        if (ch < '0' || ch > '9')
            return false;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (mag > (limit - digit) / 10ull)
            return false;
        mag = mag * 10ull + digit;
    }
    if (negative)
    {
        if (mag == limit)
            *out = INT64_MIN;
        else
            *out = -static_cast<int64_t>(mag);
    }
    else
    {
        *out = static_cast<int64_t>(mag);
    }
    return true;
}

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_PLATFORM_H
