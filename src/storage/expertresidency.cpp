#include "expertresidency.h"

#include "ncnn/moe/platform.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>

#define NCNN_MOE_RESIDENCY_SHARD_COUNT 64
#define NCNN_MOE_RESIDENCY_SHARD_MASK  63

namespace ncnn {
namespace moe {

// Stores host and device registration reference counts for one expert key.
struct ResidencyCopyCounts
{
    ResidencyCopyCounts()
        : host(0),
          device(0)
    {
    }

    uint64_t host;
    uint64_t device;
};

// Transparent hash functor allowing string_view lookups into string maps.
struct ResidencyStringHash
{
    using is_transparent = void;

    size_t operator()(std::string_view value) const noexcept
    {
        return std::hash<std::string_view>{}(value);
    }
};

// Protects one shard of the expert residency registry with a TTAS spinlock.
struct ResidencyShard
{
    ResidencyShard()
    {
        lock_flag.init(0);
        host_copies.init(0);
        device_copies.init(0);
    }

    AtomicInt32 lock_flag;
    AtomicUint64 host_copies;
    AtomicUint64 device_copies;
    std::unordered_map<std::string, ResidencyCopyCounts, ResidencyStringHash, std::equal_to<>> copies;
};

// Holds all sharded residency tables for one coordinator instance.
struct ExpertResidencyCoordinator::State
{
    ResidencyShard shards[NCNN_MOE_RESIDENCY_SHARD_COUNT];
};

static size_t residency_shard_index(std::string_view key) noexcept
{
    return ResidencyStringHash()(key) & NCNN_MOE_RESIDENCY_SHARD_MASK;
}

static void residency_shard_lock(ResidencyShard* shard) noexcept
{
    while (shard->lock_flag.exchange(1) != 0)
    {
        while (shard->lock_flag.load() != 0)
            cpu_pause();
    }
}

static void residency_shard_unlock(ResidencyShard* shard) noexcept
{
    shard->lock_flag.store(0);
}

// Tracks one active residency token and releases its shard reference on destruction.
struct ResidencyRegistration
{
    ResidencyRegistration(std::shared_ptr<ExpertResidencyCoordinator::State> _owner,
                          std::string_view _key,
                          size_t _shard_index,
                          bool _device)
        : owner(std::move(_owner)),
          key(_key),
          shard_index(_shard_index),
          device(_device),
          active(false)
    {
    }

    ~ResidencyRegistration()
    {
        if (!active)
            return;
        ResidencyShard& shard = owner->shards[shard_index];
        residency_shard_lock(&shard);
        const auto existing = shard.copies.find(key);
        if (existing != shard.copies.end())
        {
            if (device)
            {
                --existing->second.device;
                shard.device_copies.fetch_sub(1);
            }
            else
            {
                --existing->second.host;
                shard.host_copies.fetch_sub(1);
            }
            if (existing->second.host == 0 && existing->second.device == 0)
                shard.copies.erase(existing);
        }
        residency_shard_unlock(&shard);
    }

    std::shared_ptr<ExpertResidencyCoordinator::State> owner;
    std::string key;
    size_t shard_index;
    bool device;
    bool active;
};

ExpertResidencyCoordinator::ExpertResidencyCoordinator()
    : state(std::make_shared<State>())
{
}

ExpertResidencyCoordinator::~ExpertResidencyCoordinator() = default;

std::shared_ptr<const void> ExpertResidencyCoordinator::register_copy(std::string_view key, bool device) noexcept
{
    if (key.empty())
        return {};
    const size_t shard_index = residency_shard_index(key);
    ResidencyShard& shard = state->shards[shard_index];
    try
    {
        auto registration = std::make_shared<ResidencyRegistration>(state, key, shard_index, device);
        residency_shard_lock(&shard);
        try
        {
            auto existing = shard.copies.try_emplace(registration->key);
            if (device)
            {
                ++existing.first->second.device;
                shard.device_copies.fetch_add(1);
            }
            else
            {
                ++existing.first->second.host;
                shard.host_copies.fetch_add(1);
            }
            registration->active = true;
        }
        catch (...)
        {
            residency_shard_unlock(&shard);
            throw;
        }
        residency_shard_unlock(&shard);
        return registration;
    }
    catch (...)
    {
        return {};
    }
}

std::shared_ptr<const void> ExpertResidencyCoordinator::register_host(std::string_view key) noexcept
{
    return register_copy(key, false);
}

std::shared_ptr<const void> ExpertResidencyCoordinator::register_device(std::string_view key) noexcept
{
    return register_copy(key, true);
}

bool ExpertResidencyCoordinator::host_resident(std::string_view key) const
{
    if (key.empty())
        return false;
    ResidencyShard& shard = state->shards[residency_shard_index(key)];
    if (shard.host_copies.load() == 0)
        return false;
    residency_shard_lock(&shard);
    const auto existing = shard.copies.find(key);
    const bool resident = existing != shard.copies.end() && existing->second.host != 0;
    residency_shard_unlock(&shard);
    return resident;
}

bool ExpertResidencyCoordinator::device_resident(std::string_view key) const
{
    if (key.empty())
        return false;
    ResidencyShard& shard = state->shards[residency_shard_index(key)];
    if (shard.device_copies.load() == 0)
        return false;
    residency_shard_lock(&shard);
    const auto existing = shard.copies.find(key);
    const bool resident = existing != shard.copies.end() && existing->second.device != 0;
    residency_shard_unlock(&shard);
    return resident;
}

} // namespace moe
} // namespace ncnn
