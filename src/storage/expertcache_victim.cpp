#include "expertcache_victim.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <limits>
#include <string_view>
#include <utility>

namespace ncnn {
namespace moe {

static void add_statistics(ExpertVictimCacheStatistics& destination, const ExpertVictimCacheStatistics& source)
{
    destination.hits += source.hits;
    destination.misses += source.misses;
    destination.admissions += source.admissions;
    destination.filtered_admissions += source.filtered_admissions;
    destination.reused_admissions += source.reused_admissions;
    destination.probe_admissions += source.probe_admissions;
    destination.stores += source.stores;
    destination.evictions += source.evictions;
    destination.dropped_admissions += source.dropped_admissions;
    destination.restore_failures += source.restore_failures;
    destination.bytes_uploaded += source.bytes_uploaded;
    destination.bytes_downloaded += source.bytes_downloaded;
    destination.mapped_stores += source.mapped_stores;
    destination.mapped_restores += source.mapped_restores;
    destination.resident_size += source.resident_size;
    destination.pending_size += source.pending_size;
}

ReuseFilteredExpertVictimCache::ReuseFilteredExpertVictimCache(std::shared_ptr<ExpertVictimCache> _inner, uint32_t _reuse_probe_interval)
    : inner(std::move(_inner)),
      reuse_probe_interval(std::max(1u, _reuse_probe_interval))
{
    reuse_probe_ticket.init(0);
    filtered_admissions.init(0);
    reused_admissions.init(0);
    probe_admissions.init(0);
}

void ReuseFilteredExpertVictimCache::set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator)
{
    inner->set_residency_coordinator(std::move(coordinator));
}

void ReuseFilteredExpertVictimCache::admit(std::string key,
                                           std::shared_ptr<const TensorData> gate_up,
                                           std::shared_ptr<const TensorData> down,
                                           ExpertVictimExecutionMetadata execution)
{
    bool reused = false;
    if (reuse_probe_interval > 1)
    {
        const uint64_t size = payload_size(gate_up, down);
        history_mutex.lock();
        try
        {
            const auto existing = history_index.find(key);
            if (existing != history_index.end())
            {
                reused = true;
                history.splice(history.end(), history, existing->second);
                existing->second = std::prev(history.end());
            }
            else if (size != 0 && size <= inner->capacity())
            {
                history.push_back({key, size});
                const auto position = std::prev(history.end());
                history_index[position->key] = position;
                history_size += size;
                trim_history_locked();
            }
        }
        catch (...)
        {
            history_mutex.unlock();
            throw;
        }
        history_mutex.unlock();
    }
    if (!reused && reuse_probe_interval > 1)
    {
        const uint64_t ticket = reuse_probe_ticket.fetch_add(1);
        if (ticket % reuse_probe_interval != 0)
        {
            filtered_admissions.fetch_add(1);
            return;
        }
    }
    if (reused)
    {
        reused_admissions.fetch_add(1);
    }
    else
    {
        probe_admissions.fetch_add(1);
    }
    inner->admit(std::move(key), std::move(gate_up), std::move(down), execution);
}

std::optional<ExpertVictimPair> ReuseFilteredExpertVictimCache::restore(const std::string& key,
                                                                        const TensorData& gate_up_source,
                                                                        const TensorData& down_source)
{
    return inner->restore(key, gate_up_source, down_source);
}

void ReuseFilteredExpertVictimCache::wait_for_background_work()
{
    inner->wait_for_background_work();
}

ExpertVictimCacheStatistics ReuseFilteredExpertVictimCache::statistics() const
{
    ExpertVictimCacheStatistics result = inner->statistics();
    result.filtered_admissions += filtered_admissions.load();
    result.reused_admissions += reused_admissions.load();
    result.probe_admissions += probe_admissions.load();
    return result;
}

uint64_t ReuseFilteredExpertVictimCache::capacity() const noexcept
{
    return inner->capacity();
}

bool ReuseFilteredExpertVictimCache::add_size(uint64_t& size, size_t count)
{
    if (count > std::numeric_limits<uint64_t>::max() - size)
        return false;
    size += static_cast<uint64_t>(count);
    return true;
}

uint64_t ReuseFilteredExpertVictimCache::payload_size(const std::shared_ptr<const TensorData>& gate_up, const std::shared_ptr<const TensorData>& down)
{
    if (!gate_up || !down)
        return 0;
    uint64_t size = 0;
    if (!add_size(size, gate_up->mxfp4_blocks.size())
        || !add_size(size, gate_up->mxfp4_scales.size())
        || !add_size(size, down->mxfp4_blocks.size())
        || !add_size(size, down->mxfp4_scales.size()))
        return 0;
    return size;
}

void ReuseFilteredExpertVictimCache::trim_history_locked()
{
    const uint64_t cache_size = inner->capacity();
    while (history_size > cache_size && !history.empty())
    {
        history_size -= history.front().size;
        history_index.erase(history.front().key);
        history.pop_front();
    }
}

ShardedExpertVictimCache::ShardedExpertVictimCache(std::vector<std::shared_ptr<ExpertVictimCache>> _shards)
    : shards(std::move(_shards))
{
    for (const auto& item : shards)
        total_size += item->capacity();
}

void ShardedExpertVictimCache::set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator)
{
    for (const auto& item : shards)
        item->set_residency_coordinator(coordinator);
}

void ShardedExpertVictimCache::admit(std::string key,
                                     std::shared_ptr<const TensorData> gate_up,
                                     std::shared_ptr<const TensorData> down,
                                     ExpertVictimExecutionMetadata execution)
{
    shard(key).admit(std::move(key), std::move(gate_up), std::move(down), execution);
}

std::optional<ExpertVictimPair> ShardedExpertVictimCache::restore(const std::string& key,
                                                                  const TensorData& gate_up_source,
                                                                  const TensorData& down_source)
{
    return shard(key).restore(key, gate_up_source, down_source);
}

void ShardedExpertVictimCache::wait_for_background_work()
{
    for (const auto& item : shards)
        item->wait_for_background_work();
}

ExpertVictimCacheStatistics ShardedExpertVictimCache::statistics() const
{
    ExpertVictimCacheStatistics aggregate;
    for (const auto& item : shards)
    {
        add_statistics(aggregate, item->statistics());
    }
    return aggregate;
}

uint64_t ShardedExpertVictimCache::capacity() const noexcept
{
    return total_size;
}

ExpertVictimCache& ShardedExpertVictimCache::shard(const std::string& key) const
{
    const size_t index = std::hash<std::string_view>{}(key) % shards.size();
    return *shards[index];
}

std::shared_ptr<ExpertVictimCache> create_reuse_victim_cache(std::shared_ptr<ExpertVictimCache> inner, uint32_t reuse_probe_interval)
{
    if (!inner)
        return {};
    return std::make_shared<ReuseFilteredExpertVictimCache>(std::move(inner), reuse_probe_interval);
}

std::shared_ptr<ExpertVictimCache> create_sharded_victim_cache(std::vector<std::shared_ptr<ExpertVictimCache>> shards)
{
    shards.erase(std::remove(shards.begin(), shards.end(), nullptr), shards.end());
    if (shards.empty())
        return {};
    if (shards.size() == 1)
        return std::move(shards.front());
    return std::make_shared<ShardedExpertVictimCache>(std::move(shards));
}

} // namespace moe
} // namespace ncnn
