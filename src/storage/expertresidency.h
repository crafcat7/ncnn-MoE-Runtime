#ifndef NCNN_MOE_EXPERTRESIDENCY_H
#define NCNN_MOE_EXPERTRESIDENCY_H

#include "ncnn/moe/compat.h"
#include <memory>

namespace ncnn {
namespace moe {

// Advisory ready-copy registry shared by the host and device caches. It
// never calls either cache; all cache locks may safely precede this registry's
// mutex. Queries are snapshots, so neither cache relies on another copy for
// correctness and ordinary file-backed reload remains available.
class ExpertResidencyCoordinator
{
public:
    ExpertResidencyCoordinator();
    ~ExpertResidencyCoordinator();

    // Publish only successfully loaded/uploaded ready copies. A registration
    // is removed when the last owner of its token releases it; tokens retain
    // their registry state safely beyond this coordinator's lifetime. Empty
    // tokens on allocation failure disable only the advisory eviction hint.
    NCNN_MOE_NODISCARD std::shared_ptr<const void> register_host(StringView key) noexcept;
    NCNN_MOE_NODISCARD std::shared_ptr<const void> register_device(StringView key) noexcept;
    NCNN_MOE_NODISCARD bool host_resident(StringView key) const;
    NCNN_MOE_NODISCARD bool device_resident(StringView key) const;

private:
    ExpertResidencyCoordinator(const ExpertResidencyCoordinator&);
    ExpertResidencyCoordinator& operator=(const ExpertResidencyCoordinator&);
    struct State;
    NCNN_MOE_NODISCARD std::shared_ptr<const void> register_copy(StringView key, bool device) noexcept;
    std::shared_ptr<State> state;

    friend class ResidencyRegistration;
};

// Cache entries own their registration directly. Only independently shared
// registrations need a separate control block.
class ResidencyRegistration
{
public:
    explicit ResidencyRegistration(bool device);
    ~ResidencyRegistration();

    bool bind(const ExpertResidencyCoordinator& coordinator, StringView name) noexcept;
    void reset() noexcept;

private:
    ResidencyRegistration(const ResidencyRegistration&);
    ResidencyRegistration& operator=(const ResidencyRegistration&);

    std::shared_ptr<ExpertResidencyCoordinator::State> owner;
    StringView key;
    uint32_t shard_index = 0;
    const bool device;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_EXPERTRESIDENCY_H
