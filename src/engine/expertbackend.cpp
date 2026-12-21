#include "expertbackend.h"
#include "backends/vulkan/core/tensor.h"
#include "ncnn/moe/compat.h"

#include <algorithm>
#include <unordered_map>
#include <utility>

namespace ncnn {
namespace moe {

// Holds one child device slice inside MultiDeviceExpertDemandSubmission.
struct MultiDeviceDemandChild
{
    size_t count;
    std::unique_ptr<ExpertDemandSubmission> submission;
};

// Holds one child device submission inside MultiDeviceExpertBackend::Submission.
struct MultiDeviceExpertChildSubmission
{
    std::vector<size_t> request_indices;
    std::vector<ExpertRequest> requests;
    std::unique_ptr<ExpertSubmission> submission;
    bool reservation_shape_valid = true;
};

void expert_backend_enter_foreground(const std::shared_ptr<ExpertBackend>& backend) noexcept
{
    if (backend)
        backend->set_foreground_active(true);
}

void expert_backend_leave_foreground(const std::shared_ptr<ExpertBackend>& backend) noexcept
{
    if (backend)
        backend->set_foreground_active(false);
}

size_t ExpertBackend::prepare_demand_batch(Span<const ExpertDemandRequest> requests,
                                           Span<std::shared_ptr<const void>> pins)
{
    for (auto& pin : pins) pin.reset();
    if (requests.size() != pins.size()) return 0;
    size_t prepared = 0;
    for (const auto& request : requests)
    {
        const bool ready = prepare_demand(request, pins[prepared]);
        if (!ready)
            break;
        ++prepared;
    }
    return prepared;
}

class CompletedExpertDemandSubmission final : public ExpertDemandSubmission
{
public:
    CompletedExpertDemandSubmission(std::vector<std::shared_ptr<const void>> _pins, size_t _prepared)
        : pins(std::move(_pins)), prepared(_prepared)
    {
    }

    size_t wait(Span<std::shared_ptr<const void>> outputs) override
    {
        for (auto& output : outputs) output.reset();
        if (aborted || outputs.size() != pins.size()) return 0;
        for (size_t index = 0; index < prepared; ++index) outputs[index] = pins[index];
        return prepared;
    }

    void abort() noexcept override
    {
        aborted = true;
        pins.clear();
    }

private:
    std::vector<std::shared_ptr<const void>> pins;
    size_t prepared = 0;
    bool aborted = false;
};

class MultiDeviceExpertDemandSubmission final : public ExpertDemandSubmission
{
public:
    explicit MultiDeviceExpertDemandSubmission(size_t request_count)
        : pins(request_count)
    {
    }

    ~MultiDeviceExpertDemandSubmission() override
    {
        if (!waited && !aborted) abort();
    }

    size_t wait(Span<std::shared_ptr<const void>> outputs) override
    {
        for (auto& output : outputs) output.reset();
        if (aborted || outputs.size() != pins.size()) return 0;
        if (!waited)
        {
            size_t offset = 0;
            bool prefix_open = true;
            for (auto& child : children)
            {
                if (prefix_open && child.submission)
                {
                    auto child_pins = Span<std::shared_ptr<const void>>(pins).subspan(offset, child.count);
                    const size_t child_prepared = child.submission->wait(child_pins);
                    bool valid = child_prepared <= child.count;
                    if (valid)
                        for (size_t index = 0; index < child_prepared; ++index) valid = valid && static_cast<bool>(child_pins[index]);
                    if (!valid)
                    {
                        child.submission->abort();
                        for (auto& pin : child_pins) pin.reset();
                    }
                    else
                    {
                        prepared += child_prepared;
                    }
                    prefix_open = valid && child_prepared == child.count;
                }
                else
                {
                    prefix_open = false;
                    if (child.submission) child.submission->abort();
                }
                offset += child.count;
            }
            for (size_t index = prepared; index < pins.size(); ++index) pins[index].reset();
            waited = true;
        }
        for (size_t index = 0; index < prepared; ++index) outputs[index] = pins[index];
        return prepared;
    }

    void abort() noexcept override
    {
        if (aborted) return;
        aborted = true;
        for (auto& child : children)
            if (child.submission) child.submission->abort();
        pins.clear();
    }

    std::vector<MultiDeviceDemandChild> children;

private:
    std::vector<std::shared_ptr<const void>> pins;
    size_t prepared = 0;
    bool waited = false;
    bool aborted = false;
};

std::unique_ptr<ExpertDemandSubmission> ExpertBackend::begin_demand_batch(Span<const ExpertDemandRequest> requests,
                                                                          std::unique_ptr<ExpertDemandSubmission>)
{
    std::vector<std::shared_ptr<const void>> pins(requests.size());
    size_t prepared = prepare_demand_batch(requests, pins);
    bool valid = prepared <= pins.size();
    if (valid)
        for (size_t index = 0; index < prepared; ++index) valid = valid && static_cast<bool>(pins[index]);
    if (!valid) prepared = 0;
    for (size_t index = prepared; index < pins.size(); ++index) pins[index].reset();
    return std::unique_ptr<CompletedExpertDemandSubmission>(new CompletedExpertDemandSubmission(std::move(pins), prepared));
}

static void add_statistics(ExpertBackendStatistics& destination, const ExpertBackendStatistics& source)
{
    destination.hits += source.hits;
    destination.misses += source.misses;
    destination.admissions += source.admissions;
    destination.stores += source.stores;
    destination.evictions += source.evictions;
    destination.dropped_admissions += source.dropped_admissions;
    destination.executions += source.executions;
    destination.execution_failures += source.execution_failures;
    destination.bytes_uploaded += source.bytes_uploaded;
    destination.resident_size += source.resident_size;
    destination.pending_size += source.pending_size;
    destination.arc_recent_size += source.arc_recent_size;
    destination.arc_frequent_size += source.arc_frequent_size;
    destination.arc_recent_target_size += source.arc_recent_target_size;
    destination.arc_recent_ghost_size += source.arc_recent_ghost_size;
    destination.arc_frequent_ghost_size += source.arc_frequent_ghost_size;
    destination.device_source_hits += source.device_source_hits;
    destination.device_source_misses += source.device_source_misses;
    destination.device_source_executions += source.device_source_executions;
    destination.device_source_execution_failures += source.device_source_execution_failures;
    destination.route_aggregation_batches += source.route_aggregation_batches;
    destination.route_aggregation_routes += source.route_aggregation_routes;
    destination.route_aggregation_bytes_saved += source.route_aggregation_bytes_saved;
}

class MultiDeviceExpertBackend final : public ExpertBackend
{
public:
    MultiDeviceExpertBackend(std::vector<std::shared_ptr<ExpertBackend>> _backends,
                             std::vector<uint32_t> device_indices,
                             std::vector<uint32_t> _residency_group_devices,
                             bool _key_sharded);

    void admit(const ExpertDemandRequest& request) override;

    bool prepare_demand(const ExpertDemandRequest& request,
                        std::shared_ptr<const void>& pin) override;

    size_t prepare_demand_batch(Span<const ExpertDemandRequest> requests,
                                Span<std::shared_ptr<const void>> pins) override;

    std::unique_ptr<ExpertDemandSubmission> begin_demand_batch(Span<const ExpertDemandRequest> requests,
                                                               std::unique_ptr<ExpertDemandSubmission> idle = {}) override;

    void set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator) override;

    std::unique_ptr<ExpertSubmission> submit_batch(Span<const ExpertRequest> requests) override;

    void set_foreground_active(bool active) noexcept override;

    void wait_for_background_work() override;

    ExpertBackendStatistics statistics() const override;
    uint64_t cache_physical_bytes(uint32_t device) const override
    {
        const auto it = device_to_backend.find(device);
        return it == device_to_backend.end() ? 0 : backends[it->second]->cache_physical_bytes(device);
    }

private:
    class Submission final : public ExpertSubmission
    {
    public:
        Submission(MultiDeviceExpertBackend* owner,
                   Span<const ExpertRequest> requests,
                   std::vector<std::vector<size_t>> request_indices);

        ~Submission() override;

        Span<const ExpertStatus> reservations() const noexcept override;

        std::vector<ExpertStatus> wait() override;

        void wait(std::vector<ExpertStatus>& results) override;

        bool commit() override;

        void abort() noexcept override;

    private:
        std::vector<ExpertRequest> client_requests;
        std::vector<ActivationBuffer> private_outputs;
        std::vector<MultiDeviceExpertChildSubmission> children;
        std::vector<ExpertStatus> planned;
        std::vector<ExpertStatus> final;
        bool waited = false;
        bool committed = false;
        bool aborted = false;
    };

    size_t backend_for_group(uint32_t residency_group) const;

    size_t fallback_backend(StringView key) const;

    std::vector<std::shared_ptr<ExpertBackend>> backends;
    std::vector<uint32_t> residency_group_devices;
    std::unordered_map<uint32_t, size_t> device_to_backend;
    mutable Mutex placement_mutex;
    std::unordered_map<std::string, size_t> key_placements;
    bool key_sharded = false;
};

MultiDeviceExpertBackend::MultiDeviceExpertBackend(std::vector<std::shared_ptr<ExpertBackend>> _backends, std::vector<uint32_t> device_indices, std::vector<uint32_t> _residency_group_devices, bool _key_sharded)
    : backends(std::move(_backends)),
      residency_group_devices(std::move(_residency_group_devices)),
      key_sharded(_key_sharded)
{
    for (size_t index = 0; index < device_indices.size(); ++index)
    {
        device_to_backend.emplace(device_indices[index], index);
    }
}

void MultiDeviceExpertBackend::admit(const ExpertDemandRequest& request)
{
    if (backends.empty() || request.key.empty())
        return;
    const size_t backend_index = key_sharded ? fallback_backend(request.key) : backend_for_group(request.residency_group);
    if (!key_sharded)
    {
        placement_mutex.lock();
        try
        {
            key_placements[std::string(request.key)] = backend_index;
        }
        catch (...)
        {
            placement_mutex.unlock();
            throw;
        }
        placement_mutex.unlock();
    }
    if (backend_index >= backends.size())
        return;
    backends[backend_index]->admit(request);
}

bool MultiDeviceExpertBackend::prepare_demand(const ExpertDemandRequest& request,
                                              std::shared_ptr<const void>& pin)
{
    pin.reset();
    if (backends.empty() || request.key.empty())
        return false;
    const size_t backend_index = key_sharded ? fallback_backend(request.key) : backend_for_group(request.residency_group);
    if (!key_sharded)
    {
        placement_mutex.lock();
        try
        {
            key_placements[std::string(request.key)] = backend_index;
        }
        catch (...)
        {
            placement_mutex.unlock();
            throw;
        }
        placement_mutex.unlock();
    }
    if (backend_index >= backends.size())
        return false;
    return backends[backend_index]->prepare_demand(request, pin);
}

size_t MultiDeviceExpertBackend::prepare_demand_batch(Span<const ExpertDemandRequest> requests,
                                                      Span<std::shared_ptr<const void>> pins)
{
    for (auto& pin : pins) pin.reset();
    if (requests.size() != pins.size() || backends.empty()) return 0;
    size_t prepared = 0;
    while (prepared < requests.size())
    {
        if (requests[prepared].key.empty()) break;
        const auto select = [this](const ExpertDemandRequest& request) {
            return key_sharded ? fallback_backend(request.key) : backend_for_group(request.residency_group);
        };
        const size_t backend_index = select(requests[prepared]);
        if (backend_index >= backends.size()) break;
        size_t count = 1;
        while (prepared + count < requests.size() && !requests[prepared + count].key.empty()
               && select(requests[prepared + count]) == backend_index) ++count;
        if (!key_sharded)
        {
            placement_mutex.lock();
            try
            {
                for (size_t index = 0; index < count; ++index)
                    key_placements[std::string(requests[prepared + index].key)] = backend_index;
            }
            catch (...)
            {
                placement_mutex.unlock();
                throw;
            }
            placement_mutex.unlock();
        }
        const size_t child_prepared = backends[backend_index]->prepare_demand_batch(requests.subspan(prepared, count), pins.subspan(prepared, count));
        if (child_prepared > count)
        {
            for (size_t index = prepared; index < pins.size(); ++index) pins[index].reset();
            return prepared;
        }
        prepared += child_prepared;
        if (child_prepared != count) break;
    }
    return prepared;
}

std::unique_ptr<ExpertDemandSubmission> MultiDeviceExpertBackend::begin_demand_batch(Span<const ExpertDemandRequest> requests,
                                                                                     std::unique_ptr<ExpertDemandSubmission>)
{
    auto work = std::unique_ptr<MultiDeviceExpertDemandSubmission>(new MultiDeviceExpertDemandSubmission(requests.size()));
    if (backends.empty()) return work;
    size_t cursor = 0;
    while (cursor < requests.size())
    {
        if (requests[cursor].key.empty()) break;
        const auto select = [this](const ExpertDemandRequest& request) {
            return key_sharded ? fallback_backend(request.key) : backend_for_group(request.residency_group);
        };
        const size_t backend_index = select(requests[cursor]);
        if (backend_index >= backends.size()) break;
        size_t count = 1;
        while (cursor + count < requests.size() && !requests[cursor + count].key.empty()
               && select(requests[cursor + count]) == backend_index) ++count;
        if (!key_sharded)
        {
            placement_mutex.lock();
            try
            {
                for (size_t index = 0; index < count; ++index)
                    key_placements[std::string(requests[cursor + index].key)] = backend_index;
            }
            catch (...)
            {
                placement_mutex.unlock();
                throw;
            }
            placement_mutex.unlock();
        }
        auto child = backends[backend_index]->begin_demand_batch(requests.subspan(cursor, count));
        work->children.push_back({count, std::move(child)});
        cursor += count;
    }
    return work;
}

void MultiDeviceExpertBackend::set_residency_coordinator(std::shared_ptr<ExpertResidencyCoordinator> coordinator)
{
    for (const auto& backend : backends)
        backend->set_residency_coordinator(coordinator);
}

std::unique_ptr<ExpertSubmission> MultiDeviceExpertBackend::submit_batch(Span<const ExpertRequest> requests)
{
    std::vector<std::vector<size_t>> request_indices(backends.size());
    if (key_sharded)
    {
        for (size_t request_index = 0; request_index < requests.size(); ++request_index)
        {
            const size_t backend_index = fallback_backend(requests[request_index].key);
            if (backend_index < backends.size())
                request_indices[backend_index].push_back(request_index);
        }
    }
    else
    {
        placement_mutex.lock();
        for (size_t request_index = 0; request_index < requests.size(); ++request_index)
        {
            const auto placed = key_placements.find(std::string(requests[request_index].key));
            const size_t backend_index = placed == key_placements.end() ? fallback_backend(requests[request_index].key) : placed->second;
            if (backend_index < backends.size())
                request_indices[backend_index].push_back(request_index);
        }
        placement_mutex.unlock();
    }
    return std::unique_ptr<Submission>(new Submission(this, requests, std::move(request_indices)));
}

void MultiDeviceExpertBackend::set_foreground_active(bool active) noexcept
{
    for (const auto& backend : backends)
        backend->set_foreground_active(active);
}

void MultiDeviceExpertBackend::wait_for_background_work()
{
    for (const auto& backend : backends)
        backend->wait_for_background_work();
}

ExpertBackendStatistics MultiDeviceExpertBackend::statistics() const
{
    ExpertBackendStatistics aggregate;
    for (const auto& backend : backends)
        add_statistics(aggregate, backend->statistics());
    return aggregate;
}

MultiDeviceExpertBackend::Submission::Submission(MultiDeviceExpertBackend* owner, Span<const ExpertRequest> requests, std::vector<std::vector<size_t>> request_indices)
    : client_requests(requests.begin(), requests.end()),
      private_outputs(requests.size()),
      planned(requests.size(), ExpertStatus::NotResident),
      final(planned)
{
    children.reserve(owner->backends.size());
    size_t mapped_count = 0;
    for (size_t backend_index = 0; backend_index < owner->backends.size(); ++backend_index)
    {
        if (request_indices[backend_index].empty())
        {
            continue;
        }
        MultiDeviceExpertChildSubmission child;
        child.request_indices = std::move(request_indices[backend_index]);
        mapped_count += child.request_indices.size();
        child.requests.reserve(child.request_indices.size());
        for (size_t request_index : child.request_indices)
        {
            ExpertRequest child_request = requests[request_index];
            child_request.output = &private_outputs[request_index];
            // Let the framework combine multi-device outputs on CPU.
            child_request.route_aggregation = {};
            // Cross-device aggregation uses completed host outputs.
            child_request.device_output = nullptr;
            child.requests.push_back(child_request);
        }
        child.submission = owner->backends[backend_index]->submit_batch(child.requests);
        if (child.submission)
        {
            const auto child_planned = child.submission->reservations();
            child.reservation_shape_valid = child_planned.size() == child.request_indices.size();
            if (!child.reservation_shape_valid)
            {
                child.submission->abort();
                for (const size_t request_index : child.request_indices)
                    planned[request_index] = ExpertStatus::Failed;
            }
            else
            {
                for (size_t index = 0; index < child_planned.size(); ++index)
                {
                    planned[child.request_indices[index]] = child_planned[index];
                }
            }
        }
        else
        {
            for (const size_t request_index : child.request_indices)
                planned[request_index] = ExpertStatus::Failed;
        }
        children.push_back(std::move(child));
    }
    if (mapped_count != requests.size())
    {
        for (size_t request_index = 0; request_index < requests.size(); ++request_index)
        {
            const bool mapped = std::any_of(children.begin(), children.end(), [request_index](const MultiDeviceExpertChildSubmission& child) {
                return std::find(child.request_indices.begin(), child.request_indices.end(), request_index) != child.request_indices.end();
            });
            if (!mapped)
                planned[request_index] = ExpertStatus::Failed;
        }
    }
    final = planned;
}

MultiDeviceExpertBackend::Submission::~Submission()
{
    if (!waited)
        (void)wait();
    if (!committed && !aborted)
        abort();
}

Span<const ExpertStatus> MultiDeviceExpertBackend::Submission::reservations() const noexcept
{
    return planned;
}

std::vector<ExpertStatus> MultiDeviceExpertBackend::Submission::wait()
{
    std::vector<ExpertStatus> results;
    wait(results);
    return results;
}

void MultiDeviceExpertBackend::Submission::wait(std::vector<ExpertStatus>& results)
{
    if (waited)
    {
        results.assign(final.begin(), final.end());
        return;
    }
    for (MultiDeviceExpertChildSubmission& child : children)
    {
        if (!child.submission)
            continue;
        results.clear();
        child.submission->wait(results);
        const std::vector<ExpertStatus>& child_final = results;
        bool result_shape_valid = child.reservation_shape_valid && child_final.size() == child.request_indices.size();
        if (result_shape_valid)
        {
            for (size_t index = 0; index < child_final.size(); ++index)
            {
                const size_t request_index = child.request_indices[index];
                if (child_final[index] == ExpertStatus::Executed
                    && planned[request_index] != ExpertStatus::Executed)
                {
                    result_shape_valid = false;
                    break;
                }
            }
        }
        if (!result_shape_valid)
        {
            child.submission->abort();
            for (const size_t request_index : child.request_indices)
                final[request_index] = ExpertStatus::Failed;
            continue;
        }
        for (size_t index = 0; index < child_final.size(); ++index)
        {
            const size_t request_index = child.request_indices[index];
            final[request_index] = child_final[index];
        }
    }
    waited = true;
    results.assign(final.begin(), final.end());
}

bool MultiDeviceExpertBackend::Submission::commit()
{
    if (!waited)
        (void)wait();
    if (committed || aborted)
        return committed;
    for (size_t index = 0; index < final.size(); ++index)
    {
        if (final[index] != ExpertStatus::Executed)
            continue;
        if (!client_requests[index].output)
        {
            abort();
            return false;
        }
    }
    for (MultiDeviceExpertChildSubmission& child : children)
    {
        if (child.submission)
        {
            bool child_has_executed = false;
            for (const size_t request_index : child.request_indices)
            {
                child_has_executed = child_has_executed || final[request_index] == ExpertStatus::Executed;
            }
            if (child_has_executed && !child.submission->commit())
            {
                abort();
                return false;
            }
            if (!child_has_executed)
                child.submission->abort();
        }
    }
    for (size_t index = 0; index < final.size(); ++index)
    {
        if (final[index] == ExpertStatus::Executed)
            client_requests[index].output->swap(private_outputs[index]);
        if (client_requests[index].device_output)
            client_requests[index].device_output->reset();
    }
    committed = true;
    return true;
}

void MultiDeviceExpertBackend::Submission::abort() noexcept
{
    if (committed || aborted)
        return;
    aborted = true;
    for (MultiDeviceExpertChildSubmission& child : children)
    {
        if (child.submission)
            child.submission->abort();
    }
}

size_t MultiDeviceExpertBackend::backend_for_group(uint32_t residency_group) const
{
    if (residency_group < residency_group_devices.size())
    {
        const auto backend = device_to_backend.find(residency_group_devices[residency_group]);
        if (backend != device_to_backend.end())
        {
            return backend->second;
        }
        return backends.size();
    }
    return static_cast<size_t>(residency_group) % backends.size();
}

size_t MultiDeviceExpertBackend::fallback_backend(StringView key) const
{
    return hash_string_view(key) % backends.size();
}

std::shared_ptr<ExpertBackend> create_multi_device(std::vector<std::shared_ptr<ExpertBackend>> backends, std::vector<uint32_t> device_indices, std::vector<uint32_t> residency_group_devices)
{
    if (backends.empty() || backends.size() != device_indices.size())
    {
        return {};
    }
    for (const auto& backend : backends)
    {
        if (!backend)
            return {};
    }
    if (backends.size() == 1
        && std::all_of(residency_group_devices.begin(), residency_group_devices.end(), [&](uint32_t device) {
               return device == device_indices.front();
           }))
        return backends.front();
    return std::make_shared<MultiDeviceExpertBackend>(std::move(backends), std::move(device_indices), std::move(residency_group_devices), false);
}

std::shared_ptr<ExpertBackend> create_key_sharded(std::vector<std::shared_ptr<ExpertBackend>> backends, std::vector<uint32_t> device_indices)
{
    if (backends.empty() || backends.size() != device_indices.size())
    {
        return {};
    }
    for (const auto& backend : backends)
    {
        if (!backend)
            return {};
    }
    if (backends.size() == 1)
        return backends.front();
    return std::make_shared<MultiDeviceExpertBackend>(std::move(backends), std::move(device_indices), std::vector<uint32_t>(), true);
}

} // namespace moe
} // namespace ncnn
