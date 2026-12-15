#include "ncnn/moe/scheduler.h"

#include "cpu.h"
#include "executor.h"
#include "graph/compiledmodel.h"
#include "ncnn/moe/compat.h"
#include "session_private.h"
#include "sessionstate.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <list>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

struct BatchWaitState
{
    BatchWaitState()
    {
        remaining.init(0);
    }

    Mutex mutex;
    ConditionVariable done;
    AtomicUint64 remaining;
};

struct BatchWorkItem
{
    typedef void (*ExecuteFunc)(void* userdata, BatchWorkspace& workspace);

    BatchWorkItem()
        : fn(0), userdata(0)
    {
    }

    ExecuteFunc fn;
    void* userdata;
};

struct SinglePrefillTask
{
    const PrefillBatchRequest* request;
    PrefillBatchOutput* output;
    BatchWaitState* wait_state;
};

struct StagedPrefillTask
{
    BatchSchedulerPrivate* scheduler;
    const Session* const* lock_order_unused;
    Session* const* sessions;
    const PrefillBatchRequest* requests;
    size_t count;
    std::vector<PrefillBatchOutput>* outputs;
    int status;
    BatchWaitState* wait_state;
};

struct SingleDecodeTask
{
    const DecodeBatchRequest* request;
    DecodeBatchOutput* output;
    BatchWaitState* wait_state;
};

struct StagedDecodeTask
{
    BatchSchedulerPrivate* scheduler;
    Session* const* sessions;
    const DecodeBatchRequest* requests;
    size_t count;
    std::vector<DecodeBatchOutput>* outputs;
    int status;
    BatchWaitState* wait_state;
};

class BatchSchedulerPrivate
{
public:
    BatchSchedulerPrivate();
    ~BatchSchedulerPrivate();

    int init(const SchedulerOptions& opt);
    void clear();
    bool empty() const;

    int run_prefill(const PrefillBatchRequest* requests,
                    size_t count,
                    std::vector<PrefillBatchOutput>* out_results);
    int run_decode(const DecodeBatchRequest* requests,
                   size_t count,
                   std::vector<DecodeBatchOutput>* out_results);
    SchedulerStatistics statistics() const;

    void worker_loop();
    void enqueue_work(BatchWorkItem::ExecuteFunc fn, void* userdata);

    static void release_busy_sessions(Session* const* sessions, size_t count);
    static int acquire_busy_sessions(Session* const* sessions, size_t count);
    static void execute_single_prefill_task(void* userdata, BatchWorkspace& workspace);
    static int run_staged_prefill_locked(const PrefillBatchRequest* requests,
                                         size_t count,
                                         BatchWorkspace& workspace,
                                         std::vector<PrefillBatchOutput>* outputs);
    static void execute_staged_prefill_task(void* userdata, BatchWorkspace& workspace);
    static void execute_single_decode_task(void* userdata, BatchWorkspace& workspace);
    static int run_staged_decode_locked(const DecodeBatchRequest* requests,
                                        size_t count,
                                        BatchWorkspace& workspace,
                                        std::vector<DecodeBatchOutput>* outputs);
    static void execute_staged_decode_task(void* userdata, BatchWorkspace& workspace);

#if defined(_OPENMP)
    uint32_t prepare_staging_team(uint64_t work_units,
                                  uint32_t independent_work_items,
                                  CpuThreadBudgetController::Lease& extra_compute);
#endif

    CpuThreadBudgetController cpu_budget;
    bool initialized;
    bool use_staged_decode;
    bool stopping;
    uint32_t team_size;
    std::vector<std::thread> workers;
    std::list<BatchWorkItem> queue;
    Mutex queue_mutex;
    ConditionVariable queue_ready;
    AtomicUint64 prefill_batches;
    AtomicUint64 decode_batches;
    AtomicUint64 staged_prefill_batches;
    AtomicUint64 staged_decode_batches;
};

static const char* const token_id_error_message = "token id is outside the model vocabulary";
static const char* const execution_failure_error_message = "session is unavailable after an execution failure; reset is required";

static void copy_scheduler_error(char* dst, size_t capacity, const char* src)
{
    if (!dst || capacity == 0)
        return;
    if (!src)
    {
        dst[0] = '\0';
        return;
    }
    size_t len = std::strlen(src);
    if (len >= capacity)
        len = capacity - 1;
    std::memcpy(dst, src, len);
    dst[len] = '\0';
}

static int error_to_status_code(ErrorCode code)
{
    switch (code)
    {
    case ErrorCode::InvalidArgument:
        return NCNN_MOE_ERR_INVALID_ARG;
    case ErrorCode::IoError:
        return NCNN_MOE_ERR_IO;
    case ErrorCode::InvalidModel:
        return NCNN_MOE_ERR_INVALID_MODEL;
    case ErrorCode::UnsupportedModel:
        return NCNN_MOE_ERR_UNSUPPORTED;
    case ErrorCode::InternalError:
    default:
        return NCNN_MOE_ERR_INTERNAL;
    }
}

static bool valid_token_id(const MoeModelDescriptor& descriptor, int32_t token_id) noexcept
{
    return token_id >= 0 && static_cast<uint32_t>(token_id) < descriptor.vocabulary_size;
}

static int sort_unique_sessions(std::vector<Session*>& sessions)
{
    std::sort(sessions.begin(), sessions.end(), std::less<Session*>());
    if (std::adjacent_find(sessions.begin(), sessions.end()) != sessions.end())
        return NCNN_MOE_ERR_INVALID_ARG;
    return NCNN_MOE_OK;
}

void BatchSchedulerPrivate::release_busy_sessions(Session* const* sessions, size_t count)
{
    for (size_t i = count; i != 0; --i)
        sessions[i - 1]->d->release_busy();
}

int BatchSchedulerPrivate::acquire_busy_sessions(Session* const* sessions, size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        if (!sessions[i]->d->try_acquire_busy())
        {
            release_busy_sessions(sessions, i);
            return NCNN_MOE_ERR_BUSY;
        }
    }
    return NCNN_MOE_OK;
}

static void finish_wait_item(BatchWaitState* wait_state)
{
    if (wait_state->remaining.fetch_sub(1) == 1)
    {
        wait_state->mutex.lock();
        wait_state->done.broadcast();
        wait_state->mutex.unlock();
    }
}

static void wait_for_batch(BatchWaitState* wait_state)
{
    wait_state->mutex.lock();
    while (wait_state->remaining.load() != 0)
        wait_state->done.wait(wait_state->mutex);
    wait_state->mutex.unlock();
}

static void scheduler_worker_entry(BatchSchedulerPrivate* scheduler)
{
    scheduler->worker_loop();
}

void BatchSchedulerPrivate::execute_single_prefill_task(void* userdata, BatchWorkspace&)
{
    SinglePrefillTask* task = static_cast<SinglePrefillTask*>(userdata);
    Session* session = task->request->session;
    PrefillBatchOutput* out = task->output;
    try
    {
        Result<void> executed = session->d->prefill_unlocked(task->request->input_ids,
                                                             task->request->input_count,
                                                             0,
                                                             1);
        if (!executed)
        {
            out->status = error_to_status_code(executed.error().code);
            copy_scheduler_error(out->error_message, sizeof(out->error_message), executed.error().message.c_str());
        }
        else
        {
            const float* src = session->d->logits_ptr();
            const size_t count = session->d->logits_count();
            out->logits.resize(count);
            if (count > 0 && src)
                std::memcpy(&out->logits[0], src, count * sizeof(float));
            out->processed_tokens = static_cast<uint32_t>(task->request->input_count);
            out->status = NCNN_MOE_OK;
            out->error_message[0] = '\0';
        }
    }
    catch (const std::exception& error)
    {
        out->status = NCNN_MOE_ERR_INTERNAL;
        copy_scheduler_error(out->error_message, sizeof(out->error_message), error.what());
    }
    catch (...)
    {
        out->status = NCNN_MOE_ERR_INTERNAL;
        copy_scheduler_error(out->error_message, sizeof(out->error_message), "prefill worker failed");
    }
    finish_wait_item(task->wait_state);
}

int BatchSchedulerPrivate::run_staged_prefill_locked(const PrefillBatchRequest* requests,
                                                     size_t count,
                                                     BatchWorkspace& workspace,
                                                     std::vector<PrefillBatchOutput>* outputs)
{
    outputs->assign(count, PrefillBatchOutput());
    const CompiledModel& compiled = *requests[0].session->d->compiled;
    const uint32_t max_context_length = SessionPrivate::context_limit(compiled.descriptor);
    size_t maximum_tokens = 0;

    for (size_t index = 0; index < count; ++index)
    {
        SessionPrivate& session = *requests[index].session->d;
        if (session.state->execution_failed)
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = NCNN_MOE_ERR_INTERNAL;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     execution_failure_error_message);
            }
            return NCNN_MOE_ERR_INTERNAL;
        }
        if (!requests[index].input_ids || requests[index].input_count == 0)
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     "staged prefill requires non-empty input sequences");
            }
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        if (requests[index].input_count > std::numeric_limits<uint32_t>::max())
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     "prefill token count exceeds uint32 range");
            }
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        if (max_context_length > 0
            && requests[index].input_count > max_context_length - std::min<uint64_t>(session.token_count, max_context_length))
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     "prefill exceeds the model context length");
            }
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        for (size_t ti = 0; ti < requests[index].input_count; ++ti)
        {
            if (!valid_token_id(compiled.descriptor, requests[index].input_ids[ti]))
            {
                for (size_t k = 0; k < count; ++k)
                {
                    (*outputs)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                    copy_scheduler_error((*outputs)[k].error_message,
                                         sizeof((*outputs)[k].error_message),
                                         token_id_error_message);
                }
                return NCNN_MOE_ERR_INVALID_ARG;
            }
        }
        maximum_tokens = std::max(maximum_tokens, requests[index].input_count);
    }

    for (size_t index = 0; index < count; ++index)
    {
        SessionPrivate& session = *requests[index].session->d;
        session.state->execution_failed = true;
        session.stats_scratch = session.stats;
    }

    std::vector<DecodeBatchEntry> entries;
    entries.reserve(count);

    for (size_t token_index = 0; token_index < maximum_tokens; ++token_index)
    {
        entries.clear();
        for (size_t session_index = 0; session_index < count; ++session_index)
        {
            if (token_index >= requests[session_index].input_count)
                continue;
            SessionPrivate& session = *requests[session_index].session->d;
            DecodeBatchEntry entry;
            entry.input_id = requests[session_index].input_ids[token_index];
            entry.statistics = &session.stats_scratch;
            entry.state = session.state;
            entry.position_offset = session.token_count + token_index;
            entry.logits = (token_index + 1 == requests[session_index].input_count)
                               ? &(*outputs)[session_index].logits
                               : 0;
            entries.push_back(entry);
        }

        Result<void> executed = forward_decode_batch(compiled, entries, workspace);
        if (!executed)
        {
            const int err = error_to_status_code(executed.error().code);
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = err;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     executed.error().message.c_str());
            }
            return err;
        }
        for (size_t session_index = 0; session_index < count; ++session_index)
        {
            if (token_index >= requests[session_index].input_count)
                continue;
            SessionPrivate& session = *requests[session_index].session->d;
            Result<void> speculative_context = update_speculative_context(compiled,
                                                                          session.stats_scratch,
                                                                          *session.state);
            if (!speculative_context)
            {
                const int err = error_to_status_code(speculative_context.error().code);
                for (size_t k = 0; k < count; ++k)
                {
                    (*outputs)[k].status = err;
                    copy_scheduler_error((*outputs)[k].error_message,
                                         sizeof((*outputs)[k].error_message),
                                         speculative_context.error().message.c_str());
                }
                return err;
            }
        }
    }

    for (size_t index = 0; index < count; ++index)
    {
        SessionPrivate& session = *requests[index].session->d;
        session.commit_execution(requests[index].input_count, 0);
        (*outputs)[index].processed_tokens = static_cast<uint32_t>(requests[index].input_count);
        (*outputs)[index].status = NCNN_MOE_OK;
        (*outputs)[index].error_message[0] = '\0';
    }
    return NCNN_MOE_OK;
}

void BatchSchedulerPrivate::execute_staged_prefill_task(void* userdata, BatchWorkspace& workspace)
{
    StagedPrefillTask* task = static_cast<StagedPrefillTask*>(userdata);
    try
    {
#if defined(_OPENMP)
        CpuOpenMpThreadLimitScope thread_limit;
        CpuThreadBudgetController::Lease extra_compute;
        uint64_t work_units = 0;
        for (size_t i = 0; i < task->count; ++i)
            work_units += static_cast<uint64_t>(task->requests[i].input_count);
        thread_limit.set(task->scheduler->prepare_staging_team(work_units,
                                                               static_cast<uint32_t>(task->count),
                                                               extra_compute));
#endif
        task->status = run_staged_prefill_locked(task->requests, task->count, workspace, task->outputs);
        task->scheduler->staged_prefill_batches.fetch_add(1);
    }
    catch (const std::exception& error)
    {
        task->status = NCNN_MOE_ERR_INTERNAL;
        task->outputs->assign(task->count, PrefillBatchOutput());
        for (size_t i = 0; i < task->count; ++i)
        {
            (*task->outputs)[i].status = NCNN_MOE_ERR_INTERNAL;
            copy_scheduler_error((*task->outputs)[i].error_message,
                                 sizeof((*task->outputs)[i].error_message),
                                 error.what());
        }
    }
    catch (...)
    {
        task->status = NCNN_MOE_ERR_INTERNAL;
        task->outputs->assign(task->count, PrefillBatchOutput());
        for (size_t i = 0; i < task->count; ++i)
        {
            (*task->outputs)[i].status = NCNN_MOE_ERR_INTERNAL;
            copy_scheduler_error((*task->outputs)[i].error_message,
                                 sizeof((*task->outputs)[i].error_message),
                                 "staged prefill worker failed");
        }
    }
    finish_wait_item(task->wait_state);
}

void BatchSchedulerPrivate::execute_single_decode_task(void* userdata, BatchWorkspace&)
{
    SingleDecodeTask* task = static_cast<SingleDecodeTask*>(userdata);
    Session* session = task->request->session;
    DecodeBatchOutput* out = task->output;
    try
    {
        Result<void> executed = session->d->decode_unlocked(task->request->input_id, 1);
        if (!executed)
        {
            out->status = error_to_status_code(executed.error().code);
            copy_scheduler_error(out->error_message, sizeof(out->error_message), executed.error().message.c_str());
        }
        else
        {
            const float* src = session->d->logits_ptr();
            const size_t count = session->d->logits_count();
            out->logits.resize(count);
            if (count > 0 && src)
                std::memcpy(&out->logits[0], src, count * sizeof(float));
            out->sequence_length = session->sequence_length();
            out->status = NCNN_MOE_OK;
            out->error_message[0] = '\0';
        }
    }
    catch (const std::exception& error)
    {
        out->status = NCNN_MOE_ERR_INTERNAL;
        copy_scheduler_error(out->error_message, sizeof(out->error_message), error.what());
    }
    catch (...)
    {
        out->status = NCNN_MOE_ERR_INTERNAL;
        copy_scheduler_error(out->error_message, sizeof(out->error_message), "decode worker failed");
    }
    finish_wait_item(task->wait_state);
}

int BatchSchedulerPrivate::run_staged_decode_locked(const DecodeBatchRequest* requests,
                                                    size_t count,
                                                    BatchWorkspace& workspace,
                                                    std::vector<DecodeBatchOutput>* outputs)
{
    outputs->assign(count, DecodeBatchOutput());
    const CompiledModel& compiled = *requests[0].session->d->compiled;
    const uint32_t max_context_length = SessionPrivate::context_limit(compiled.descriptor);

    for (size_t index = 0; index < count; ++index)
    {
        SessionPrivate& session = *requests[index].session->d;
        if (session.state->execution_failed)
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = NCNN_MOE_ERR_INTERNAL;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     execution_failure_error_message);
            }
            return NCNN_MOE_ERR_INTERNAL;
        }
        if (max_context_length > 0 && session.token_count >= max_context_length)
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     "decode exceeds the model context length");
            }
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        if (!valid_token_id(compiled.descriptor, requests[index].input_id))
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     token_id_error_message);
            }
            return NCNN_MOE_ERR_INVALID_ARG;
        }
    }

    std::vector<DecodeBatchEntry> entries(count);
    for (size_t index = 0; index < count; ++index)
    {
        SessionPrivate& session = *requests[index].session->d;
        session.state->execution_failed = true;
        session.stats_scratch = session.stats;
        entries[index].input_id = requests[index].input_id;
        entries[index].statistics = &session.stats_scratch;
        entries[index].state = session.state;
        entries[index].position_offset = session.token_count;
        entries[index].logits = &(*outputs)[index].logits;
    }

    Result<void> executed = forward_decode_batch(compiled, entries, workspace);
    if (!executed)
    {
        const int err = error_to_status_code(executed.error().code);
        for (size_t k = 0; k < count; ++k)
        {
            (*outputs)[k].status = err;
            copy_scheduler_error((*outputs)[k].error_message,
                                 sizeof((*outputs)[k].error_message),
                                 executed.error().message.c_str());
        }
        return err;
    }
    for (size_t index = 0; index < count; ++index)
    {
        SessionPrivate& session = *requests[index].session->d;
        Result<void> speculative_context = update_speculative_context(compiled,
                                                                      session.stats_scratch,
                                                                      *session.state);
        if (!speculative_context)
        {
            const int err = error_to_status_code(speculative_context.error().code);
            for (size_t k = 0; k < count; ++k)
            {
                (*outputs)[k].status = err;
                copy_scheduler_error((*outputs)[k].error_message,
                                     sizeof((*outputs)[k].error_message),
                                     speculative_context.error().message.c_str());
            }
            return err;
        }
    }

    for (size_t index = 0; index < count; ++index)
    {
        SessionPrivate& session = *requests[index].session->d;
        session.commit_execution(0, 1);
        (*outputs)[index].sequence_length = session.token_count;
        (*outputs)[index].status = NCNN_MOE_OK;
        (*outputs)[index].error_message[0] = '\0';
    }
    return NCNN_MOE_OK;
}

void BatchSchedulerPrivate::execute_staged_decode_task(void* userdata, BatchWorkspace& workspace)
{
    StagedDecodeTask* task = static_cast<StagedDecodeTask*>(userdata);
    try
    {
#if defined(_OPENMP)
        CpuOpenMpThreadLimitScope thread_limit;
        CpuThreadBudgetController::Lease extra_compute;
        const uint64_t work_units = static_cast<uint64_t>(task->count) * task->scheduler->team_size;
        thread_limit.set(task->scheduler->prepare_staging_team(work_units,
                                                               static_cast<uint32_t>(task->count),
                                                               extra_compute));
#endif
        task->status = run_staged_decode_locked(task->requests, task->count, workspace, task->outputs);
        task->scheduler->staged_decode_batches.fetch_add(1);
    }
    catch (const std::exception& error)
    {
        task->status = NCNN_MOE_ERR_INTERNAL;
        task->outputs->assign(task->count, DecodeBatchOutput());
        for (size_t i = 0; i < task->count; ++i)
        {
            (*task->outputs)[i].status = NCNN_MOE_ERR_INTERNAL;
            copy_scheduler_error((*task->outputs)[i].error_message,
                                 sizeof((*task->outputs)[i].error_message),
                                 error.what());
        }
    }
    catch (...)
    {
        task->status = NCNN_MOE_ERR_INTERNAL;
        task->outputs->assign(task->count, DecodeBatchOutput());
        for (size_t i = 0; i < task->count; ++i)
        {
            (*task->outputs)[i].status = NCNN_MOE_ERR_INTERNAL;
            copy_scheduler_error((*task->outputs)[i].error_message,
                                 sizeof((*task->outputs)[i].error_message),
                                 "staged decode worker failed");
        }
    }
    finish_wait_item(task->wait_state);
}

BatchSchedulerPrivate::BatchSchedulerPrivate()
    : cpu_budget(resolve_cpu_thread_budget()),
      initialized(false),
      use_staged_decode(true),
      stopping(false),
      team_size(1)
{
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
            workers.push_back(std::thread(&scheduler_worker_entry, this));
        initialized = true;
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
    queue.clear();
    initialized = false;
    stopping = false;
    use_staged_decode = true;
    team_size = 1;
    prefill_batches.store(0);
    decode_batches.store(0);
    staged_prefill_batches.store(0);
    staged_decode_batches.store(0);
}

bool BatchSchedulerPrivate::empty() const
{
    return !initialized;
}

void BatchSchedulerPrivate::enqueue_work(BatchWorkItem::ExecuteFunc fn, void* userdata)
{
    BatchWorkItem item;
    item.fn = fn;
    item.userdata = userdata;
    queue_mutex.lock();
    queue.push_back(item);
    queue_mutex.unlock();
    queue_ready.signal();
}

int BatchSchedulerPrivate::run_prefill(const PrefillBatchRequest* requests,
                                       size_t count,
                                       std::vector<PrefillBatchOutput>* out_results)
{
    if (empty() || !out_results || (count > 0 && !requests))
        return NCNN_MOE_ERR_INVALID_ARG;

    prefill_batches.fetch_add(1);
    if (count == 0)
    {
        out_results->clear();
        return NCNN_MOE_OK;
    }

    out_results->assign(count, PrefillBatchOutput());
    if (count == 1)
    {
        Session* session = requests[0].session;
        if (!session || session->empty() || !requests[0].input_ids || requests[0].input_count == 0)
        {
            (*out_results)[0].status = NCNN_MOE_ERR_INVALID_ARG;
            copy_scheduler_error((*out_results)[0].error_message,
                                 sizeof((*out_results)[0].error_message),
                                 "a prefill batch requires unique sessions and non-empty inputs");
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        if (!session->d->try_acquire_busy())
        {
            (*out_results)[0].status = NCNN_MOE_ERR_BUSY;
            copy_scheduler_error((*out_results)[0].error_message,
                                 sizeof((*out_results)[0].error_message),
                                 "session is busy");
            return NCNN_MOE_ERR_BUSY;
        }
        BatchWaitState wait_state;
        wait_state.remaining.store(1);
        SinglePrefillTask task;
        task.request = &requests[0];
        task.output = &(*out_results)[0];
        task.wait_state = &wait_state;
        enqueue_work(&execute_single_prefill_task, &task);
        wait_for_batch(&wait_state);
        session->d->release_busy();
        return (*out_results)[0].status;
    }

    std::vector<Session*> lock_order;
    lock_order.reserve(count);
    const CompiledModel* model = 0;
    for (size_t i = 0; i < count; ++i)
    {
        Session* session = requests[i].session;
        if (!session || session->empty() || !requests[i].input_ids || requests[i].input_count == 0)
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*out_results)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                copy_scheduler_error((*out_results)[k].error_message,
                                     sizeof((*out_results)[k].error_message),
                                     "a prefill batch requires unique sessions and non-empty inputs");
            }
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        if (!model)
        {
            model = session->d->compiled.get();
        }
        else if (session->d->compiled.get() != model)
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*out_results)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                copy_scheduler_error((*out_results)[k].error_message,
                                     sizeof((*out_results)[k].error_message),
                                     "staged prefill sessions must share one loaded model");
            }
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        lock_order.push_back(session);
    }

    if (sort_unique_sessions(lock_order) != NCNN_MOE_OK)
    {
        for (size_t k = 0; k < count; ++k)
        {
            (*out_results)[k].status = NCNN_MOE_ERR_INVALID_ARG;
            copy_scheduler_error((*out_results)[k].error_message,
                                 sizeof((*out_results)[k].error_message),
                                 "staged prefill requires unique sessions");
        }
        return NCNN_MOE_ERR_INVALID_ARG;
    }

    if (acquire_busy_sessions(&lock_order[0], lock_order.size()) != NCNN_MOE_OK)
    {
        for (size_t k = 0; k < count; ++k)
        {
            (*out_results)[k].status = NCNN_MOE_ERR_BUSY;
            copy_scheduler_error((*out_results)[k].error_message,
                                 sizeof((*out_results)[k].error_message),
                                 "staged prefill sessions are busy");
        }
        return NCNN_MOE_ERR_BUSY;
    }

    BatchWaitState wait_state;
    wait_state.remaining.store(1);
    StagedPrefillTask task;
    task.scheduler = this;
    task.lock_order_unused = 0;
    task.sessions = &lock_order[0];
    task.requests = requests;
    task.count = count;
    task.outputs = out_results;
    task.status = NCNN_MOE_OK;
    task.wait_state = &wait_state;
    enqueue_work(&execute_staged_prefill_task, &task);
    wait_for_batch(&wait_state);
    release_busy_sessions(&lock_order[0], lock_order.size());
    return task.status;
}

int BatchSchedulerPrivate::run_decode(const DecodeBatchRequest* requests,
                                      size_t count,
                                      std::vector<DecodeBatchOutput>* out_results)
{
    if (empty() || !out_results || (count > 0 && !requests))
        return NCNN_MOE_ERR_INVALID_ARG;

    decode_batches.fetch_add(1);
    if (count == 0)
    {
        out_results->clear();
        return NCNN_MOE_OK;
    }

    out_results->assign(count, DecodeBatchOutput());
    const bool attempt_stage = use_staged_decode && count > 1;
    std::vector<Session*> lock_order;
    lock_order.reserve(count);
    const CompiledModel* model = 0;
    bool same_model = true;

    for (size_t i = 0; i < count; ++i)
    {
        Session* session = requests[i].session;
        if (!session || session->empty())
        {
            for (size_t k = 0; k < count; ++k)
            {
                (*out_results)[k].status = NCNN_MOE_ERR_INVALID_ARG;
                copy_scheduler_error((*out_results)[k].error_message,
                                     sizeof((*out_results)[k].error_message),
                                     "a decode batch requires unique non-null sessions");
            }
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        lock_order.push_back(session);
        if (attempt_stage)
        {
            if (!model)
                model = session->d->compiled.get();
            else if (session->d->compiled.get() != model)
                same_model = false;
        }
    }

    if (sort_unique_sessions(lock_order) != NCNN_MOE_OK)
    {
        for (size_t k = 0; k < count; ++k)
        {
            (*out_results)[k].status = NCNN_MOE_ERR_INVALID_ARG;
            copy_scheduler_error((*out_results)[k].error_message,
                                 sizeof((*out_results)[k].error_message),
                                 "a decode batch requires unique non-null sessions");
        }
        return NCNN_MOE_ERR_INVALID_ARG;
    }

    if (acquire_busy_sessions(&lock_order[0], lock_order.size()) != NCNN_MOE_OK)
    {
        for (size_t k = 0; k < count; ++k)
        {
            (*out_results)[k].status = NCNN_MOE_ERR_BUSY;
            copy_scheduler_error((*out_results)[k].error_message,
                                 sizeof((*out_results)[k].error_message),
                                 "decode batch sessions are busy");
        }
        return NCNN_MOE_ERR_BUSY;
    }

    if (attempt_stage && same_model)
    {
        BatchWaitState wait_state;
        wait_state.remaining.store(1);
        StagedDecodeTask task;
        task.scheduler = this;
        task.sessions = &lock_order[0];
        task.requests = requests;
        task.count = count;
        task.outputs = out_results;
        task.status = NCNN_MOE_OK;
        task.wait_state = &wait_state;
        enqueue_work(&execute_staged_decode_task, &task);
        wait_for_batch(&wait_state);
        release_busy_sessions(&lock_order[0], lock_order.size());
        return task.status;
    }

    BatchWaitState wait_state;
    wait_state.remaining.store(count);
    std::vector<SingleDecodeTask> tasks(count);
    for (size_t i = 0; i < count; ++i)
    {
        tasks[i].request = &requests[i];
        tasks[i].output = &(*out_results)[i];
        tasks[i].wait_state = &wait_state;
        enqueue_work(&execute_single_decode_task, &tasks[i]);
    }
    wait_for_batch(&wait_state);
    release_busy_sessions(&lock_order[0], lock_order.size());

    for (size_t i = 0; i < count; ++i)
    {
        if ((*out_results)[i].status != NCNN_MOE_OK)
            return (*out_results)[i].status;
    }
    return NCNN_MOE_OK;
}

SchedulerStatistics BatchSchedulerPrivate::statistics() const
{
    SchedulerStatistics result;
    result.prefill_batches = prefill_batches.load();
    result.decode_batches = decode_batches.load();
    result.staged_prefill_batches = staged_prefill_batches.load();
    result.staged_decode_batches = staged_decode_batches.load();
    result.num_threads = static_cast<uint32_t>(workers.size());
    return result;
}

#if defined(_OPENMP)
uint32_t BatchSchedulerPrivate::prepare_staging_team(uint64_t work_units,
                                                     uint32_t independent_work_items,
                                                     CpuThreadBudgetController::Lease& extra_compute)
{
    const uint32_t current_team_size = cpu_openmp_thread_limit();
    const uint32_t available_for_team = std::max(1u,
                                                 std::min(cpu_budget.budget().max_threads,
                                                          current_team_size + cpu_budget.available()));
    const uint32_t desired_team_size = choose_cpu_team_size(work_units,
                                                            independent_work_items,
                                                            team_size,
                                                            available_for_team);
    if (desired_team_size > current_team_size)
        extra_compute = cpu_budget.try_acquire_compute(desired_team_size - current_team_size, true);
    return std::max(1u, std::min(desired_team_size, current_team_size + extra_compute.size()));
}
#endif

void BatchSchedulerPrivate::worker_loop()
{
    CpuOpenMpThreadLimitScope thread_limit;
    BatchWorkspace workspace;
    for (;;)
    {
        queue_mutex.lock();
        while (!stopping && queue.empty())
            queue_ready.wait(queue_mutex);
        if (stopping && queue.empty())
        {
            queue_mutex.unlock();
            return;
        }
        const BatchWorkItem work = queue.front();
        queue.pop_front();
        queue_mutex.unlock();

        CpuThreadBudgetController::Lease compute_lease = cpu_budget.acquire_compute(team_size, false);
        thread_limit.set(std::max(1u, compute_lease.size()));
        work.fn(work.userdata, workspace);
    }
}

BatchScheduler::BatchScheduler()
    : d(new BatchSchedulerPrivate)
{
}

BatchScheduler::~BatchScheduler()
{
    clear();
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
    if (!d)
        return NCNN_MOE_ERR_INTERNAL;
    return d->run_prefill(requests, count, out_results);
}

int BatchScheduler::run_decode(const DecodeBatchRequest* requests,
                               size_t count,
                               std::vector<DecodeBatchOutput>* out_results)
{
    if (!d)
        return NCNN_MOE_ERR_INTERNAL;
    return d->run_decode(requests, count, out_results);
}

SchedulerStatistics BatchScheduler::statistics() const
{
    if (!d)
        return SchedulerStatistics();
    return d->statistics();
}

} // namespace moe
} // namespace ncnn
