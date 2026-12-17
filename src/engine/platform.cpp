#include "ncnn/moe/platform.h"

#if defined(_WIN32)
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <errno.h>
#include <time.h>
#endif

namespace ncnn {
namespace moe {

#if defined(_WIN32)

static_assert(sizeof(SRWLOCK) == sizeof(void*), "SRWLOCK size mismatch");
static_assert(sizeof(CONDITION_VARIABLE) == sizeof(void*), "CONDITION_VARIABLE size mismatch");

Mutex::Mutex()
    : handle(0)
{
    InitializeSRWLock(reinterpret_cast<SRWLOCK*>(&handle));
}

Mutex::~Mutex()
{
}

void Mutex::lock()
{
    AcquireSRWLockExclusive(reinterpret_cast<SRWLOCK*>(&handle));
}

void Mutex::unlock()
{
    ReleaseSRWLockExclusive(reinterpret_cast<SRWLOCK*>(&handle));
}

ConditionVariable::ConditionVariable()
    : handle(0)
{
    InitializeConditionVariable(reinterpret_cast<CONDITION_VARIABLE*>(&handle));
}

ConditionVariable::~ConditionVariable()
{
}

void ConditionVariable::wait(Mutex& mutex)
{
    SleepConditionVariableSRW(reinterpret_cast<CONDITION_VARIABLE*>(&handle),
                              reinterpret_cast<SRWLOCK*>(&mutex.handle),
                              INFINITE,
                              0);
}

bool ConditionVariable::wait_for_ms(Mutex& mutex, uint32_t timeout_ms)
{
    const BOOL ok = SleepConditionVariableSRW(reinterpret_cast<CONDITION_VARIABLE*>(&handle),
                                              reinterpret_cast<SRWLOCK*>(&mutex.handle),
                                              static_cast<DWORD>(timeout_ms),
                                              0);
    if (ok)
        return true;
    return GetLastError() != ERROR_TIMEOUT;
}

bool ConditionVariable::wait_for_us(Mutex& mutex, uint32_t timeout_us)
{
    const uint32_t ms = timeout_us == 0 ? 1u : (timeout_us / 1000u + (timeout_us % 1000u != 0 ? 1u : 0u));
    return wait_for_ms(mutex, ms);
}

void ConditionVariable::signal()
{
    WakeConditionVariable(reinterpret_cast<CONDITION_VARIABLE*>(&handle));
}

void ConditionVariable::broadcast()
{
    WakeAllConditionVariable(reinterpret_cast<CONDITION_VARIABLE*>(&handle));
}

uint64_t monotonic_time_us()
{
    LARGE_INTEGER freq;
    LARGE_INTEGER counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    if (freq.QuadPart <= 0)
        return 0;
    const uint64_t ticks = static_cast<uint64_t>(counter.QuadPart);
    const uint64_t hz = static_cast<uint64_t>(freq.QuadPart);
    return (ticks / hz) * 1000000ULL + ((ticks % hz) * 1000000ULL) / hz;
}

void sleep_ms(uint32_t ms)
{
    Sleep(static_cast<DWORD>(ms));
}

#else // defined(_WIN32)

Mutex::Mutex()
{
    pthread_mutex_init(&mutex, 0);
}

Mutex::~Mutex()
{
    pthread_mutex_destroy(&mutex);
}

void Mutex::lock()
{
    pthread_mutex_lock(&mutex);
}

void Mutex::unlock()
{
    pthread_mutex_unlock(&mutex);
}

ConditionVariable::ConditionVariable()
{
    pthread_cond_init(&cond, 0);
}

ConditionVariable::~ConditionVariable()
{
    pthread_cond_destroy(&cond);
}

void ConditionVariable::wait(Mutex& mutex)
{
    pthread_cond_wait(&cond, &mutex.mutex);
}

bool ConditionVariable::wait_for_ms(Mutex& mutex, uint32_t timeout_ms)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += static_cast<time_t>(timeout_ms / 1000u);
    ts.tv_nsec += static_cast<long>((timeout_ms % 1000u) * 1000000u);
    if (ts.tv_nsec >= 1000000000L)
    {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }
    const int rc = pthread_cond_timedwait(&cond, &mutex.mutex, &ts);
    return rc != ETIMEDOUT;
}

bool ConditionVariable::wait_for_us(Mutex& mutex, uint32_t timeout_us)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    const uint64_t total_ns = static_cast<uint64_t>(ts.tv_nsec) + static_cast<uint64_t>(timeout_us) * 1000ULL;
    ts.tv_sec += static_cast<time_t>(total_ns / 1000000000ULL);
    ts.tv_nsec = static_cast<long>(total_ns % 1000000000ULL);
    const int rc = pthread_cond_timedwait(&cond, &mutex.mutex, &ts);
    return rc != ETIMEDOUT;
}

void ConditionVariable::signal()
{
    pthread_cond_signal(&cond);
}

void ConditionVariable::broadcast()
{
    pthread_cond_broadcast(&cond);
}

uint64_t monotonic_time_us()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000ULL + static_cast<uint64_t>(ts.tv_nsec) / 1000ULL;
}

void sleep_ms(uint32_t ms)
{
    struct timespec req;
    req.tv_sec = static_cast<time_t>(ms / 1000u);
    req.tv_nsec = static_cast<long>((ms % 1000u) * 1000000u);
    while (nanosleep(&req, &req) == -1 && errno == EINTR)
    {
    }
}

#endif // defined(_WIN32)

} // namespace moe
} // namespace ncnn
