#include "ncnn/moe/model.h"
#include "ncnn/moe/modeladapter.h"
#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/multimodal.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/sampler.h"
#include "ncnn/moe/scheduler.h"
#include "ncnn/moe/session.h"
#include "ncnn/moe/statistics.h"
#include "ncnn/moe/types.h"

#include <iostream>
#include <vector>

namespace ncnn {
namespace moe {

static int test_platform_atomics()
{
    AtomicInt32 i32;
    i32.init(10);
    if (i32.load() != 10)
        return 1;
    if (i32.fetch_add(5) != 10 || i32.load() != 15)
        return 1;
    if (i32.fetch_sub(3) != 15 || i32.load() != 12)
        return 1;
    if (i32.exchange(20) != 12 || i32.load() != 20)
        return 1;
    int32_t expected_i32 = 99;
    if (i32.compare_exchange(&expected_i32, 30) || expected_i32 != 20 || i32.load() != 20)
        return 1;
    if (!i32.compare_exchange(&expected_i32, 30) || i32.load() != 30)
        return 1;
    i32.store(42);
    if (i32.load() != 42)
        return 1;

    AtomicUint64 u64;
    u64.init(100ULL);
    if (u64.load() != 100ULL)
        return 1;
    if (u64.fetch_add(50ULL) != 100ULL || u64.load() != 150ULL)
        return 1;
    if (u64.fetch_sub(25ULL) != 150ULL || u64.load() != 125ULL)
        return 1;
    if (u64.exchange(200ULL) != 125ULL || u64.load() != 200ULL)
        return 1;
    uint64_t expected_u64 = 123ULL;
    if (u64.compare_exchange(&expected_u64, 300ULL) || expected_u64 != 200ULL || u64.load() != 200ULL)
        return 1;
    if (!u64.compare_exchange(&expected_u64, 300ULL) || u64.load() != 300ULL)
        return 1;
    u64.store(420ULL);
    if (u64.load() != 420ULL)
        return 1;

    int a = 1;
    int b = 2;
    AtomicPtr ptr;
    ptr.init(&a);
    if (ptr.load() != &a)
        return 1;
    if (ptr.exchange(&b) != &a || ptr.load() != &b)
        return 1;
    void* expected_ptr = &a;
    if (ptr.compare_exchange(&expected_ptr, 0) || expected_ptr != &b || ptr.load() != &b)
        return 1;
    if (!ptr.compare_exchange(&expected_ptr, &a) || ptr.load() != &a)
        return 1;
    ptr.store(0);
    if (ptr.load() != 0)
        return 1;
    return 0;
}

static int test_platform_sync()
{
    Mutex mutex;
    ConditionVariable cv;
    mutex.lock();
    const bool signaled = cv.wait_for_ms(mutex, 5);
    mutex.unlock();
    if (signaled)
    {
        std::cerr << "un-signaled wait_for_ms must time out\n";
        return 1;
    }

    const uint64_t t0 = monotonic_time_us();
    const uint64_t t1 = monotonic_time_us();
    if (t1 < t0)
    {
        std::cerr << "monotonic_time_us moved backwards\n";
        return 1;
    }
    return 0;
}

static int test_standalone_sampler()
{
    const float logits[5] = {0.1f, 2.5f, -1.0f, 2.4f, 0.2f};
    Sampler sampler;
    sampler.init(12345ULL);

    SamplingOptions greedy;
    greedy.temperature = 0.0f;
    SampledToken token;
    if (sampler.sample(logits, 5, greedy, &token) != NCNN_MOE_OK || token.token_id != 1)
    {
        std::cerr << "greedy sampler failed\n";
        return 1;
    }

    SamplingOptions invalid;
    invalid.top_p = 0.0f;
    if (Sampler::validate_options(invalid) != NCNN_MOE_ERR_INVALID_ARG
        || sampler.sample(logits, 5, invalid, &token) != NCNN_MOE_ERR_INVALID_ARG)
    {
        std::cerr << "invalid sampling options must fail\n";
        return 1;
    }

    SamplingOptions stochastic;
    stochastic.temperature = 0.8f;
    stochastic.top_k = 3;
    stochastic.top_p = 0.9f;
    stochastic.min_p = 0.05f;

    Sampler replay;
    sampler.init(777ULL);
    replay.init(777ULL);
    for (int step = 0; step < 8; ++step)
    {
        SampledToken t0;
        SampledToken t1;
        if (sampler.sample(logits, 5, stochastic, &t0) != NCNN_MOE_OK
            || replay.sample(logits, 5, stochastic, &t1) != NCNN_MOE_OK
            || t0.token_id != t1.token_id)
        {
            std::cerr << "deterministic sampler replay mismatch\n";
            return 1;
        }
    }
    sampler.clear();
    replay.clear();
    return 0;
}

static int test_non_raii_api_guards()
{
    Runtime runtime;
    Model model;
    Session session;
    if (!model.empty() || !session.empty())
    {
        std::cerr << "default Model and Session must start empty\n";
        return 1;
    }

    model.clear();
    session.clear();
    if (!model.empty() || !session.empty())
    {
        std::cerr << "cleared Model and Session must stay empty\n";
        return 1;
    }

    if (runtime.load_model(0, &model) != NCNN_MOE_ERR_INVALID_ARG || runtime.last_error()[0] == '\0')
    {
        std::cerr << "load_model(0, &model) must fail with invalid argument and error message\n";
        return 1;
    }
    if (runtime.load_model("", &model) != NCNN_MOE_ERR_INVALID_ARG || runtime.last_error()[0] == '\0')
    {
        std::cerr << "load_model(\"\", &model) must fail with invalid argument and error message\n";
        return 1;
    }
    if (runtime.create_session(&model, &session) != NCNN_MOE_ERR_INVALID_ARG || runtime.last_error()[0] == '\0')
    {
        std::cerr << "create_session with empty Model must fail with invalid argument\n";
        return 1;
    }
    if (runtime.synchronize_model_caches(&model) != NCNN_MOE_ERR_INVALID_ARG || runtime.last_error()[0] == '\0')
    {
        std::cerr << "synchronize_model_caches with empty Model must fail with invalid argument\n";
        return 1;
    }
    if (session.reset() != NCNN_MOE_ERR_INVALID_ARG)
    {
        std::cerr << "reset on empty Session must fail with invalid argument\n";
        return 1;
    }

    Prefill prefill = session.create_prefill();
    Decode decode = session.create_decode();
    Generator generator = session.create_generator();
    const int32_t dummy = 0;
    GenerationResult gen_out;
    if (prefill.run(&dummy, 1, 1) != NCNN_MOE_ERR_INVALID_ARG || prefill.last_error()[0] == '\0')
        return 1;
    if (decode.step(0, 1) != NCNN_MOE_ERR_INVALID_ARG || decode.last_error()[0] == '\0')
        return 1;
    if (generator.run(&dummy, 1, GenerationOptions(), &gen_out) != NCNN_MOE_ERR_INVALID_ARG || generator.last_error()[0] == '\0')
        return 1;

    return 0;
}

static int test_public_scheduler_api()
{
    Runtime runtime;
    BatchScheduler scheduler;
    if (!scheduler.empty())
    {
        std::cerr << "default BatchScheduler must start empty\n";
        return 1;
    }

    SchedulerOptions opt;
    opt.num_threads = 1;
    if (runtime.create_scheduler(&scheduler, opt) != NCNN_MOE_OK || scheduler.empty())
    {
        std::cerr << "create_scheduler failed\n";
        return 1;
    }

    std::vector<PrefillBatchOutput> prefill_out;
    if (scheduler.run_prefill(0, 0, &prefill_out) != NCNN_MOE_OK || !prefill_out.empty())
    {
        std::cerr << "empty prefill batch must succeed with empty output\n";
        return 1;
    }

    DecodeBatchRequest bad_req;
    bad_req.session = 0;
    bad_req.input_id = 0;
    std::vector<DecodeBatchOutput> decode_out;
    if (scheduler.run_decode(&bad_req, 1, &decode_out) != NCNN_MOE_ERR_INVALID_ARG
        || decode_out.size() != 1
        || decode_out[0].status != NCNN_MOE_ERR_INVALID_ARG)
    {
        std::cerr << "decode request without a session must fail\n";
        return 1;
    }

    const SchedulerStatistics stats = scheduler.statistics();
    if (stats.num_threads != 1 || stats.prefill_batches != 1 || stats.decode_batches != 1)
    {
        std::cerr << "scheduler statistics must reflect submitted batches\n";
        return 1;
    }
    scheduler.clear();
    if (!scheduler.empty())
    {
        std::cerr << "cleared BatchScheduler must be empty\n";
        return 1;
    }
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    if (ncnn::moe::test_platform_atomics() != 0)
    {
        std::cerr << "platform atomics test failed\n";
        return 1;
    }
    if (ncnn::moe::test_platform_sync() != 0)
        return 1;
    if (ncnn::moe::test_standalone_sampler() != 0)
        return 1;
    if (ncnn::moe::test_non_raii_api_guards() != 0)
        return 1;
    return ncnn::moe::test_public_scheduler_api();
}
