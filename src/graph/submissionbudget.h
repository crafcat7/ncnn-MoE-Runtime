#ifndef NCNN_MOE_SUBMISSIONBUDGET_H
#define NCNN_MOE_SUBMISSIONBUDGET_H

#include "ncnn/moe/platform.h"

#include <algorithm>
#include <cmath>

namespace ncnn {
namespace moe {

// Start execution early, then amortize queue submissions over larger batches.
// Work is estimated from compiled tensor dimensions, independently of model
// identity. A boundary never implies a fence or a shorter resource lifetime.
class GpuSubmissionBudget
{
public:
    explicit GpuSubmissionBudget(double total_work, double divisor) noexcept
        : target(clamp_f64(std::isfinite(total_work) && divisor > 0.0 ? total_work / divisor : max_work(),
                           1.0, max_work()))
    {
    }

    // Ask before recording the next indivisible stage. An oversized first stage
    // still has to be recorded: submitting an empty command cannot make progress.
    NCNN_MOE_NODISCARD bool would_flush_before(double next_work) const noexcept
    {
        return pending > 0 && pending + bounded_work(next_work) >= target;
    }

    void record(double work) noexcept
    {
        pending = std::min(max_work(), pending + bounded_work(work));
    }

    // Call only after a successful queue submission. Merely considering a
    // boundary, or choosing to retain the tail, must not advance the budget.
    void submitted() noexcept
    {
        if (pending == 0) return;
        pending = 0;
        if (growth_steps < 3)
        {
            target = std::min(max_work(), target * 2.0);
            ++growth_steps;
        }
    }

private:
    static double max_work() noexcept
    {
        return 200e9;
    }

    static double bounded_work(double work) noexcept
    {
        // Keep pending finite even when an estimate overflows. A missing,
        // negative, or NaN estimate still represents one recorded stage.
        return std::min(max_work(), std::max(1.0, work));
    }

    double target, pending = 0;
    unsigned growth_steps = 0;
};

} // namespace moe
} // namespace ncnn
#endif
