#include "ncnn/moe/scheduler.h"

#include "cpu.h"
#include "executor.h"
#include "graph/compiledmodel.h"
#include "kernels/ops.h"
#include "ncnn/moe/compat.h"
#include "session_private.h"
#include "sessionstate.h"

#include <algorithm>
#include <exception>
#include <thread>
#include <vector>

namespace ncnn {
namespace moe {

// The synchronous caller owns this batch until the last worker signals done.
// Only the queue mutex protects the links and the two work counters.
struct Batch
{
    const PrefillBatchRequest* prefill = 0;
    const DecodeBatchRequest* decode = 0;
    PrefillBatchOutput* prefill_out = 0;
    DecodeBatchOutput* decode_out = 0;
    size_t count = 0;

    Batch* next = 0;
    size_t jobs = 0;
    size_t claimed = 0;
    size_t remaining = 0;
    ConditionVariable done;

    Session* session(size_t i) const
    {
        return prefill ? prefill[i].session : decode[i].session;
    }

    void finish(size_t i, uint64_t length) const;
    int fail(int status, const char* message, size_t index = SIZE_MAX) const;
};

class BatchSchedulerPrivate
{
public:
    BatchSchedulerPrivate();
    ~BatchSchedulerPrivate();

    int init(const SchedulerOptions& opt);
    void clear();
    bool empty() const;
    int run(Batch& batch);
    SchedulerStatistics statistics() const;

    void worker_loop();
    static void run_single(const Batch& batch, size_t i);
    void run_staged(const Batch& batch, BatchWorkspace& workspace, std::vector<DecodeBatchEntry>& entries);

    CpuThreadBudgetController cpu_budget;
    AtomicInt32 num_workers;
    bool use_staged_decode;
    bool stopping;
    uint32_t team_size;
    std::vector<std::thread> workers;
    Batch* head = 0;
    Batch* tail = 0;
    Mutex queue_mutex;
    ConditionVariable queue_ready;
    AtomicUint64 prefill_batches;
    AtomicUint64 decode_batches;
    AtomicUint64 staged_prefill_batches;
    AtomicUint64 staged_decode_batches;
};

void Batch::finish(size_t i, uint64_t length) const
{
    if (prefill)
    {
        prefill_out[i].processed_tokens = static_cast<uint32_t>(prefill[i].input_count);
        prefill_out[i].status = NCNN_MOE_OK;
        prefill_out[i].error_message[0] = '\0';
    }
    else
    {
        decode_out[i].sequence_length = length;
        decode_out[i].status = NCNN_MOE_OK;
        decode_out[i].error_message[0] = '\0';
    }
}

int Batch::fail(int status, const char* message, size_t index) const
{
    // Independent jobs own one output each. Staged failures affect all rows.
    const size_t first = index == SIZE_MAX ? 0 : index;
    const size_t end = index == SIZE_MAX ? count : index + 1;
    for (size_t i = first; i < end; ++i)
    {
        if (prefill)
        {
            PrefillBatchOutput& out = prefill_out[i];
            out.logits.clear();
            out.processed_tokens = 0;
            out.status = status;
            copy_session_error(out.error_message, sizeof(out.error_message), message);
        }
        else
        {
            DecodeBatchOutput& out = decode_out[i];
            out.logits.clear();
            out.sequence_length = 0;
            out.status = status;
            copy_session_error(out.error_message, sizeof(out.error_message), message);
        }
    }
    return status;
}

void BatchSchedulerPrivate::run_single(const Batch& batch, size_t i)
{
    SessionPrivate& session = *batch.session(i)->d;
    const Result<void> result = batch.prefill
                                    ? session.prefill_unlocked(batch.prefill[i].input_ids, batch.prefill[i].input_count, 0, 1)
                                    : session.decode_unlocked(batch.decode[i].input_id, 1);
    if (!result)
    {
        batch.fail(error_to_status_code(result.error().code), result.error().message.c_str(), i);
        return;
    }

    std::vector<float>& logits = batch.prefill ? batch.prefill_out[i].logits : batch.decode_out[i].logits;
    const Span<const float> values = session.state->logits.values();
    logits.assign(values.begin(), values.end());
    batch.finish(i, session.token_count);
}

void BatchSchedulerPrivate::run_staged(const Batch& batch, BatchWorkspace& workspace, std::vector<DecodeBatchEntry>& entries)
{
    const CompiledModel& model = *batch.session(0)->d->compiled;
    const PrefillBatchRequest* prefill = batch.prefill;
    size_t shared_steps = 1;
    size_t longest = 1;
    size_t tail = 0;
#if defined(_OPENMP)
    uint64_t work_units = 0;
#endif

    // Validate the entire batch before changing any session. The first
    // column is also the whole input for decode.
    entries.clear();
    entries.reserve(batch.count);
    for (size_t i = 0; i < batch.count; ++i)
    {
        SessionPrivate& session = *batch.session(i)->d;
        const size_t count = prefill ? prefill[i].input_count : 1;
        const int32_t* ids = prefill ? prefill[i].input_ids : &batch.decode[i].input_id;
        auto valid = session.check_input(ids, count);
        if (!valid)
        {
            batch.fail(error_to_status_code(valid.error().code), valid.error().message.c_str());
            return;
        }
        std::vector<float>* output = prefill ? (count == 1 ? &batch.prefill_out[i].logits : nullptr)
                                             : &batch.decode_out[i].logits;
        entries.push_back({ids[0], &session.stats, session.state, session.token_count, output});
        // The second longest prompt determines the last shared column.
        if (count > longest)
        {
            shared_steps = longest;
            longest = count;
            tail = i;
        }
        else
            shared_steps = std::max(shared_steps, count);
#if defined(_OPENMP)
        work_units += prefill ? count : team_size;
#endif
    }

#if defined(_OPENMP)
    CpuOpenMpThreadLimitScope thread_limit;
    const uint32_t current = cpu_openmp_thread_limit();
    const uint32_t available = std::min(cpu_budget.budget().max_threads, current + cpu_budget.available());
    thread_limit.set(choose_cpu_team_size(work_units, static_cast<uint32_t>(batch.count), team_size, available));

    // Many short rows can still cost less than starting an OpenMP team.
    // Use the same workload limits as the linear kernels for the whole batch.
    const auto& desc = model.descriptor;
    const uint64_t width = std::max(desc.vocabulary_size, std::max(desc.hidden_size, desc.intermediate_size));
    const uint64_t work = saturating_multiply_u64(width * desc.hidden_size, prefill ? work_units : batch.count);
    const uint32_t threads = cpu_linear_team_size(work, desc.activation_dtype);
    CpuThreadBudgetController::Lease extra_compute;
    if (threads > current)
        extra_compute = cpu_budget.try_acquire_compute(threads - current, true);
    thread_limit.set(std::min(threads, current + extra_compute.size()));
#endif
    for (const auto& entry : entries)
        entry.state->execution_failed = true;

    for (size_t pos = 1;; ++pos)
    {
        auto ret = forward_decode_batch(model, entries, workspace);
        if (!ret)
        {
            batch.fail(error_to_status_code(ret.error().code), ret.error().message.c_str());
            return;
        }
        if (pos == shared_steps)
            break;

        // Only prefill has another column. Drop finished prompts and project
        // just the rows that reach their last token in the next step.
        entries.clear();
        for (size_t i = 0; i < batch.count; ++i)
        {
            const auto& request = prefill[i];
            if (pos >= request.input_count)
                continue;
            SessionPrivate& session = *request.session->d;
            entries.push_back({request.input_ids[pos], &session.stats, session.state, session.token_count + pos,
                               pos + 1 == request.input_count ? &batch.prefill_out[i].logits : nullptr});
        }
    }

    // A single remaining prompt can use the session's normal chunk size.
    if (shared_steps < longest)
    {
        const auto& request = prefill[tail];
        SessionPrivate& session = *request.session->d;
        const Span<const int32_t> remaining(request.input_ids + shared_steps, longest - shared_steps);
        auto ret = session.prefill_rows(remaining, session.token_count + shared_steps, LogitsOutput::Last);
        if (!ret)
        {
            batch.fail(error_to_status_code(ret.error().code), ret.error().message.c_str());
            return;
        }
        const auto values = session.state->logits.values();
        batch.prefill_out[tail].logits.assign(values.begin(), values.end());
    }

    for (size_t i = 0; i < batch.count; ++i)
    {
        SessionPrivate& session = *batch.session(i)->d;
        session.commit_execution(prefill ? prefill[i].input_count : 0, prefill ? 0 : 1);
        batch.finish(i, session.token_count);
    }
}

BatchSchedulerPrivate::BatchSchedulerPrivate()
    : cpu_budget(resolve_cpu_thread_budget()),
      use_staged_decode(true),
      stopping(false),
      team_size(1)
{
    num_workers.init(0);
    prefill_batches.init(0);
    decode_batches.init(0);
    staged_prefill_batches.init(0);
    staged_decode_batches.init(0);
}

BatchSchedulerPrivate::~BatchSchedulerPrivate()
{
    clear();
}

int BatchSchedulerPrivate::init(const SchedulerOptions& opt)
{
    clear();
    const CpuThreadBudget& thread_budget = cpu_budget.budget();
    uint32_t num_threads = opt.num_threads == 0 ? std::min(4u, thread_budget.num_threads) : opt.num_threads;
    num_threads = std::max(1u, std::min(num_threads, thread_budget.num_threads));
#if defined(_OPENMP)
    team_size = std::max(1u, thread_budget.num_threads / num_threads);
#else
    team_size = 1;
#endif
    use_staged_decode = opt.use_staged_decode;
    stopping = false;
    try
    {
        workers.reserve(num_threads);
        for (uint32_t i = 0; i < num_threads; ++i)
            workers.emplace_back(&BatchSchedulerPrivate::worker_loop, this);
        num_workers.store(static_cast<int32_t>(num_threads));
        return NCNN_MOE_OK;
    }
    catch (...)
    {
        clear();
        return NCNN_MOE_ERR_INTERNAL;
    }
}

void BatchSchedulerPrivate::clear()
{
    if (!workers.empty())
    {
        queue_mutex.lock();
        num_workers.store(0);
        stopping = true;
        queue_mutex.unlock();
        queue_ready.broadcast();
        for (size_t i = 0; i < workers.size(); ++i)
        {
            if (workers[i].joinable())
                workers[i].join();
        }
        workers.clear();
    }
    prefill_batches.store(0);
    decode_batches.store(0);
    staged_prefill_batches.store(0);
    staged_decode_batches.store(0);
}

bool BatchSchedulerPrivate::empty() const
{
    return num_workers.load() == 0;
}

int BatchSchedulerPrivate::run(Batch& batch)
{
    // Serialize reservation with shutdown so a batch cannot arrive after workers exit.
    queue_mutex.lock();
    if (empty())
    {
        queue_mutex.unlock();
        return batch.fail(NCNN_MOE_ERR_INVALID_ARG, "scheduler is not initialized");
    }

    // Acquisition never waits. Only a conflict needs a duplicate check.
    size_t held = 0;
    int status = NCNN_MOE_OK;
    bool has_mrope = false;
    bool staged = batch.count > 1 && (batch.prefill || use_staged_decode);
    for (size_t i = 0; i < batch.count; ++i)
    {
        Session* session = batch.session(i);
        if (!session || (batch.prefill && (!batch.prefill[i].input_ids || !batch.prefill[i].input_count)))
        {
            status = batch.fail(NCNN_MOE_ERR_INVALID_ARG, "batch requires sessions and non-empty inputs");
            break;
        }
        status = session->d->acquire();
        if (status == NCNN_MOE_ERR_BUSY)
        {
            for (size_t j = 0; j < i; ++j)
            {
                if (batch.session(j) == session)
                    status = NCNN_MOE_ERR_INVALID_ARG;
            }
            batch.fail(status, status == NCNN_MOE_ERR_BUSY ? "session is busy" : "batch requires unique sessions");
            break;
        }
        if (status != NCNN_MOE_OK)
        {
            batch.fail(status, "batch requires initialized sessions");
            break;
        }
        ++held;
        has_mrope |= session->d->mrope_next.has_value();
        if (staged && i && session->d->compiled != batch.session(0)->d->compiled)
        {
            if (batch.prefill)
            {
                status = batch.fail(NCNN_MOE_ERR_INVALID_ARG, "staged prefill sessions must share one loaded model");
                break;
            }
            staged = false;
        }
    }

    if (status == NCNN_MOE_OK)
    {
        // Staged rows only carry a cache offset. Preserve each session's
        // independent rotary position when continuing a media prompt.
        batch.jobs = staged && !has_mrope ? 1 : batch.count;
        batch.remaining = batch.jobs;
        if (tail)
            tail->next = &batch;
        else
            head = &batch;
        tail = &batch;
        if (batch.jobs == 1)
            queue_ready.signal();
        else
            queue_ready.broadcast();
        while (batch.remaining)
            batch.done.wait(queue_mutex);
    }
    queue_mutex.unlock();

    while (held)
        batch.session(--held)->d->release_busy();
    if (status != NCNN_MOE_OK)
        return status;
    for (size_t i = 0; i < batch.jobs; ++i)
    {
        const int result = batch.prefill ? batch.prefill_out[i].status : batch.decode_out[i].status;
        if (result != NCNN_MOE_OK)
            return result;
    }
    return status;
}

SchedulerStatistics BatchSchedulerPrivate::statistics() const
{
    SchedulerStatistics result;
    result.prefill_batches = prefill_batches.load();
    result.decode_batches = decode_batches.load();
    result.staged_prefill_batches = staged_prefill_batches.load();
    result.staged_decode_batches = staged_decode_batches.load();
    result.num_threads = static_cast<uint32_t>(num_workers.load());
    return result;
}

void BatchSchedulerPrivate::worker_loop()
{
    CpuOpenMpThreadLimitScope thread_limit;
    BatchWorkspace workspace;
    std::vector<DecodeBatchEntry> entries;
    for (;;)
    {
        queue_mutex.lock();
        while (!stopping && !head)
            queue_ready.wait(queue_mutex);
        if (!head)
        {
            queue_mutex.unlock();
            return;
        }
        Batch& batch = *head;
        const size_t index = batch.claimed++;
        if (batch.claimed == batch.jobs)
        {
            head = batch.next;
            if (!head)
                tail = 0;
        }
        queue_mutex.unlock();

        const bool staged = batch.jobs == 1 && batch.count > 1;
        try
        {
            CpuThreadBudgetController::Lease lease = cpu_budget.acquire_compute(team_size, false);
            thread_limit.set(std::max(1u, lease.size()));
            if (staged)
            {
                run_staged(batch, workspace, entries);
                (batch.prefill ? staged_prefill_batches : staged_decode_batches).fetch_add(1);
            }
            else
            {
                run_single(batch, index);
            }
        }
        catch (const std::exception& error)
        {
            batch.fail(NCNN_MOE_ERR_INTERNAL, error.what(), staged ? SIZE_MAX : index);
        }
        catch (...)
        {
            batch.fail(NCNN_MOE_ERR_INTERNAL, "batch worker failed", staged ? SIZE_MAX : index);
        }

        // The caller cannot leave its stack frame until it reacquires this lock.
        queue_mutex.lock();
        if (--batch.remaining == 0)
            batch.done.signal();
        queue_mutex.unlock();
    }
}

BatchScheduler::BatchScheduler()
    : d(new BatchSchedulerPrivate)
{
}

BatchScheduler::~BatchScheduler()
{
    delete d;
}

int BatchScheduler::init(const SchedulerOptions& opt)
{
    if (!d)
        return NCNN_MOE_ERR_INTERNAL;
    return d->init(opt);
}

void BatchScheduler::clear()
{
    if (d)
        d->clear();
}

bool BatchScheduler::empty() const
{
    return !d || d->empty();
}

int BatchScheduler::run_prefill(const PrefillBatchRequest* requests,
                                size_t count,
                                std::vector<PrefillBatchOutput>* out_results)
{
    if (empty() || !out_results || (count && !requests))
        return NCNN_MOE_ERR_INVALID_ARG;

    d->prefill_batches.fetch_add(1);
    try
    {
        out_results->resize(count);
    }
    catch (const std::exception&)
    {
        out_results->clear();
        return NCNN_MOE_ERR_INTERNAL;
    }
    if (!count)
        return NCNN_MOE_OK;

    Batch batch;
    batch.count = count;
    batch.prefill = requests;
    batch.prefill_out = out_results->data();
    return d->run(batch);
}

int BatchScheduler::run_decode(const DecodeBatchRequest* requests,
                               size_t count,
                               std::vector<DecodeBatchOutput>* out_results)
{
    if (empty() || !out_results || (count && !requests))
        return NCNN_MOE_ERR_INVALID_ARG;

    d->decode_batches.fetch_add(1);
    try
    {
        out_results->resize(count);
    }
    catch (const std::exception&)
    {
        out_results->clear();
        return NCNN_MOE_ERR_INTERNAL;
    }
    if (!count)
        return NCNN_MOE_OK;

    Batch batch;
    batch.count = count;
    batch.decode = requests;
    batch.decode_out = out_results->data();
    return d->run(batch);
}

SchedulerStatistics BatchScheduler::statistics() const
{
    if (!d)
        return SchedulerStatistics();
    return d->statistics();
}

} // namespace moe
} // namespace ncnn
