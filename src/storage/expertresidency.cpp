#include "expertresidency.h"

#include "ncnn/moe/platform.h"
#include "ncnn/moe/compat.h"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#define NCNN_MOE_RESIDENCY_SHARD_COUNT 64
#define NCNN_MOE_RESIDENCY_SHARD_MASK  63

namespace ncnn {
namespace moe {

// Stores host and device registration reference counts for one expert key.
struct ResidencyCopyCounts
{
    // Registrations borrow the same bytes until the last copy is released.
    std::vector<char> key;
    uint64_t host = 0;
    uint64_t device = 0;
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
    // Keep at most one released key buffer per shard.
    std::vector<char> spare;
    std::unordered_map<StringView, ResidencyCopyCounts, StringViewHash> copies;
};

// Holds all sharded residency tables for one coordinator instance.
struct ExpertResidencyCoordinator::State
{
    ResidencyShard shards[NCNN_MOE_RESIDENCY_SHARD_COUNT];
};

static size_t residency_shard_index(StringView key) noexcept
{
    return hash_string_view(key) & NCNN_MOE_RESIDENCY_SHARD_MASK;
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

ResidencyRegistration::ResidencyRegistration(bool device)
    : device(device)
{
}

ResidencyRegistration::~ResidencyRegistration()
{
    reset();
}

void ResidencyRegistration::reset() noexcept
{
    if (!owner)
        return;

    ResidencyShard& shard = owner->shards[shard_index];
    residency_shard_lock(&shard);
    const auto it = shard.copies.find(key);
    if (device)
    {
        --it->second.device;
        shard.device_copies.fetch_sub(1);
    }
    else
    {
        --it->second.host;
        shard.host_copies.fetch_sub(1);
    }
    if (!it->second.host && !it->second.device)
    {
        shard.spare.swap(it->second.key);
        shard.copies.erase(it);
    }
    residency_shard_unlock(&shard);
    key = {};
    owner.reset();
}

bool ResidencyRegistration::bind(const ExpertResidencyCoordinator& coordinator, StringView name) noexcept
{
    reset();
    if (name.empty())
        return false;

    shard_index = static_cast<uint32_t>(residency_shard_index(name));
    ResidencyShard& shard = coordinator.state->shards[shard_index];
    residency_shard_lock(&shard);
    try
    {
        auto it = shard.copies.find(name);
        if (it == shard.copies.end())
        {
            ResidencyCopyCounts copy;
            copy.key.swap(shard.spare);
            copy.key.assign(name.data(), name.data() + name.size());
            const StringView stored(copy.key.data(), copy.key.size());
            it = shard.copies.emplace(stored, std::move(copy)).first;
        }
        if (device)
        {
            ++it->second.device;
            shard.device_copies.fetch_add(1);
        }
        else
        {
            ++it->second.host;
            shard.host_copies.fetch_add(1);
        }
        key = it->first;
        owner = coordinator.state;
    }
    catch (...)
    {
        residency_shard_unlock(&shard);
        return false;
    }
    residency_shard_unlock(&shard);
    return true;
}

ExpertResidencyCoordinator::ExpertResidencyCoordinator()
    : state(std::make_shared<State>())
{
}

ExpertResidencyCoordinator::~ExpertResidencyCoordinator()
{
}

std::shared_ptr<const void> ExpertResidencyCoordinator::register_copy(StringView key, bool device) noexcept
{
    if (key.empty())
        return {};
    try
    {
        auto registration = std::make_shared<ResidencyRegistration>(device);
        if (!registration->bind(*this, key))
            return {};
        return registration;
    }
    catch (...)
    {
        return {};
    }
}

std::shared_ptr<const void> ExpertResidencyCoordinator::register_host(StringView key) noexcept
{
    return register_copy(key, false);
}

std::shared_ptr<const void> ExpertResidencyCoordinator::register_device(StringView key) noexcept
{
    return register_copy(key, true);
}

bool ExpertResidencyCoordinator::host_resident(StringView key) const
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

bool ExpertResidencyCoordinator::device_resident(StringView key) const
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
