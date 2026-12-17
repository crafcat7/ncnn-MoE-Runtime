#include "modeladapter_fixture.h"
#include "testutil.h"

#include "ncnn/moe/runtime.h"
#include "ncnn/moe/scheduler.h"
#include "ncnn/moe/session.h"

#include <cstdlib>
#include <new>
#include <vector>

// Fail one allocation on the submitting thread only. Workers run normally.
static thread_local bool fail_next = false;

void* operator new(size_t size)
{
    if (fail_next)
    {
        fail_next = false;
        throw std::bad_alloc();
    }
    if (void* ptr = std::malloc(size ? size : 1))
        return ptr;
    throw std::bad_alloc();
}

void operator delete(void* ptr) noexcept
{
    std::free(ptr);
}

#if defined(__cpp_sized_deallocation)
void operator delete(void* ptr, size_t) noexcept
{
    std::free(ptr);
}
#endif

namespace ncnn {
namespace moe {

static int test_session_allocation()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_alloc_"));
    Runtime runtime;
    runtime.register_adapter(new FixtureModelAdapter());
    Model model;
    LoadOption opt;
    opt.hybrid_mode = HybridMode::CpuOnly;
    TEST_CHECK(runtime.load_model(package.dir.c_str(), &model, opt) == NCNN_MOE_OK);

    Session first;
    for (int prior = 0; prior < 2; ++prior)
    {
        fail_next = true;
        const int status = runtime.create_session(&model, &first);
        fail_next = false;
        TEST_CHECK(status == NCNN_MOE_ERR_INTERNAL && runtime.last_error()[0]);
        TEST_CHECK(first.empty() == (prior == 0));
        TEST_CHECK(first.sequence_length() == static_cast<uint64_t>(prior));
        if (prior)
        {
            Decode decode = first.create_decode();
            TEST_CHECK(decode.step(0, 1) == NCNN_MOE_OK && first.sequence_length() == 2);
        }
        TEST_CHECK(runtime.create_session(&model, &first) == NCNN_MOE_OK);
        TEST_CHECK(!runtime.last_error()[0] && first.sequence_length() == 0);
        const int32_t token = 1;
        Prefill prefill = first.create_prefill();
        TEST_CHECK(prefill.run(&token, 1, 1) == NCNN_MOE_OK);
        TEST_CHECK(first.sequence_length() == 1);
    }

    Session second;
    TEST_CHECK(runtime.create_session(&model, &second) == NCNN_MOE_OK);
    BatchScheduler scheduler;
    SchedulerOptions options;
    options.num_threads = 2;
    options.use_staged_decode = false;
    TEST_CHECK(scheduler.init(options) == NCNN_MOE_OK);
    DecodeBatchRequest requests[2];
    requests[0].session = &first;
    requests[1].session = &second;
    requests[0].input_id = requests[1].input_id = 0;
    std::vector<DecodeBatchOutput> outputs;

    // An output allocation failure must leave both sessions untouched.
    fail_next = true;
    const int status = scheduler.run_decode(requests, 2, &outputs);
    fail_next = false;
    TEST_CHECK(status == NCNN_MOE_ERR_INTERNAL && outputs.empty());
    TEST_CHECK(first.sequence_length() == 1 && second.sequence_length() == 0);
    TEST_CHECK(scheduler.run_decode(requests, 2, &outputs) == NCNN_MOE_OK);

    // Reusing the outputs must not allocate on the submitting thread.
    fail_next = true;
    const int retry = scheduler.run_decode(requests, 2, &outputs);
    const bool allocated = !fail_next;
    fail_next = false;
    TEST_CHECK(retry == NCNN_MOE_OK && !allocated);
    TEST_CHECK(first.sequence_length() == 3 && second.sequence_length() == 2);
    package.cleanup();
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    return ncnn::moe::test_session_allocation();
}
