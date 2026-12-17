#ifndef NCNN_MOE_SCHEDULER_H
#define NCNN_MOE_SCHEDULER_H

#include "ncnn/moe/platform.h"
#include "ncnn/moe/session.h"

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace ncnn {
namespace moe {

class BatchSchedulerPrivate;

struct PrefillBatchRequest
{
    PrefillBatchRequest()
        : session(0), input_ids(0), input_count(0)
    {
    }

    Session* session;
    const int32_t* input_ids;
    size_t input_count;
};

struct PrefillBatchOutput
{
    PrefillBatchOutput()
        : status(NCNN_MOE_OK), processed_tokens(0)
    {
        error_message[0] = '\0';
    }

    int status;
    std::vector<float> logits;
    uint32_t processed_tokens;
    char error_message[NCNN_MOE_SESSION_ERROR_CAPACITY];
};

struct DecodeBatchRequest
{
    DecodeBatchRequest()
        : session(0), input_id(-1)
    {
    }

    Session* session;
    int32_t input_id;
};

struct DecodeBatchOutput
{
    DecodeBatchOutput()
        : status(NCNN_MOE_OK), sequence_length(0)
    {
        error_message[0] = '\0';
    }

    int status;
    std::vector<float> logits;
    uint64_t sequence_length;
    char error_message[NCNN_MOE_SESSION_ERROR_CAPACITY];
};

struct SchedulerOptions
{
    SchedulerOptions()
        : num_threads(0), use_staged_decode(true)
    {
    }

    // zero selects automatic thread count
    uint32_t num_threads;
    bool use_staged_decode;
};

struct SchedulerStatistics
{
    SchedulerStatistics()
        : prefill_batches(0),
          decode_batches(0),
          staged_prefill_batches(0),
          staged_decode_batches(0),
          num_threads(0)
    {
    }

    uint64_t prefill_batches;
    uint64_t decode_batches;
    uint64_t staged_prefill_batches;
    uint64_t staged_decode_batches;
    uint32_t num_threads;
};

// multi-session prefill/decode batch scheduler
class BatchScheduler
{
public:
    // empty init
    BatchScheduler();
    // clear and destroy
    ~BatchScheduler();

    // initialize worker threads
    // return 0 if success
    int init(const SchedulerOptions& opt = SchedulerOptions());

    // stop workers and release state
    void clear();

    bool empty() const;

    // run prefill batch synchronously
    // return 0 if success
    int run_prefill(const PrefillBatchRequest* requests,
                    size_t count,
                    std::vector<PrefillBatchOutput>* out_results);

    // run decode batch synchronously
    // return 0 if success
    int run_decode(const DecodeBatchRequest* requests,
                   size_t count,
                   std::vector<DecodeBatchOutput>* out_results);

    SchedulerStatistics statistics() const;

private:
    BatchScheduler(const BatchScheduler&);
    BatchScheduler& operator=(const BatchScheduler&);

    BatchSchedulerPrivate* const d;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_SCHEDULER_H
