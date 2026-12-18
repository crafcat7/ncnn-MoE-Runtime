#include "modeladapter_fixture.h"
#include "testutil.h"

#include "engine/memorysnapshot.h"
#include "graph/memoryplan.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/sampler.h"
#include "ncnn/moe/scheduler.h"
#include "ncnn/moe/session.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace ncnn {
namespace moe {

struct StreamCapture
{
    StreamCapture()
        : stop_on_index(-1), busy_probe_session(0), busy_probe_rc(NCNN_MOE_OK)
    {
    }

    int32_t stop_on_index;
    Session* busy_probe_session;
    int busy_probe_rc;
    bool snapshot_rejected = false;
    std::vector<StreamToken> tokens;
};

static int capture_stream_token(const StreamToken* token, void* userdata)
{
    StreamCapture* capture = static_cast<StreamCapture*>(userdata);
    capture->tokens.push_back(*token);
    if (capture->busy_probe_session)
    {
        capture->snapshot_rejected = !MemorySnapshot::capture(*capture->busy_probe_session);
#if NCNN_MOE_WITH_VULKAN
        const auto image = MemorySnapshot::capture_qsa(*capture->busy_probe_session, {0, MemoryRole::Qsa, false}, 4096, 65536);
        capture->snapshot_rejected &= !image && image.error().message == "session is busy";
#endif
        Decode probe = capture->busy_probe_session->create_decode();
        capture->busy_probe_rc = probe.step(0, 1);
        capture->busy_probe_session = 0;
    }
    if (capture->stop_on_index >= 0 && static_cast<int32_t>(token->index) >= capture->stop_on_index)
        return 0;
    return 1;
}

static int decode_test_token_text(int32_t token_id, std::string* out_text, void*)
{
    *out_text = "tok_" + std::to_string(token_id);
    return NCNN_MOE_OK;
}

static int compare_vectors(const std::vector<float>& actual, const std::vector<float>& expected, float tol, const char* tag)
{
    TEST_CHECK(actual.size() == expected.size());
    return test_compare_floats(actual.data(), expected.data(), actual.size(), tol, tag);
}

static int extract_prefill_logits(const Prefill& prefill, std::vector<float>* out)
{
    const size_t n = prefill.logits_size();
    out->resize(n);
    if (n == 0)
        return NCNN_MOE_OK;
    return prefill.extract_logits(&(*out)[0], n);
}

static int extract_decode_logits(const Decode& decode, std::vector<float>* out)
{
    const size_t n = decode.logits_size();
    out->resize(n);
    if (n == 0)
        return NCNN_MOE_OK;
    return decode.extract_logits(&(*out)[0], n);
}

static int test_session_prefill_decode_and_transactional_errors()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_prefill_"));

    Runtime runtime;
    runtime.register_adapter(new FixtureModelAdapter());

    LoadOption cpu_opt;
    cpu_opt.hybrid_mode = HybridMode::CpuOnly;
    Model model;
    TEST_CHECK(runtime.load_model(package.dir.c_str(), &model, cpu_opt) == NCNN_MOE_OK);
    TEST_CHECK(model.descriptor().model_type == "test_moe");
    TEST_CHECK(model.descriptor().layers.size() == 1);

    SessionOptions full_opt;
    full_opt.prefill_chunk_size = 512;
    SessionOptions chunk_opt;
    chunk_opt.prefill_chunk_size = 1;

    Session full_session;
    Session chunk_session;
    TEST_CHECK(runtime.create_session(&model, &full_session, full_opt) == NCNN_MOE_OK);
    TEST_CHECK(runtime.create_session(&model, &chunk_session, chunk_opt) == NCNN_MOE_OK);

    Prefill full_prefill = full_session.create_prefill();
    Prefill chunk_prefill = chunk_session.create_prefill();
    const int32_t prompt[3] = {0, 1, 2};
    TEST_CHECK(full_prefill.run(prompt, 3, 1) == NCNN_MOE_OK);
    TEST_CHECK(chunk_prefill.run(prompt, 3, 1) == NCNN_MOE_OK);
    TEST_CHECK(full_prefill.processed_tokens() == 3);
    TEST_CHECK(chunk_prefill.processed_tokens() == 3);
    TEST_CHECK(full_session.sequence_length() == 3);
    TEST_CHECK(chunk_session.sequence_length() == 3);

    std::vector<float> full_logits;
    std::vector<float> chunk_logits;
    TEST_CHECK(extract_prefill_logits(full_prefill, &full_logits) == NCNN_MOE_OK);
    TEST_CHECK(extract_prefill_logits(chunk_prefill, &chunk_logits) == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(chunk_logits, full_logits, 1e-5f, "chunked_prefill") == 0);

    // Invalid token IDs must fail transactionally without mutating session sequence length or KV state.
    Decode full_decode = full_session.create_decode();
    TEST_CHECK(full_decode.step(99, 1) == NCNN_MOE_ERR_INVALID_ARG);
    TEST_CHECK(full_session.sequence_length() == 3);

    const int32_t bad_prompt[2] = {1, -1};
    TEST_CHECK(chunk_prefill.run(bad_prompt, 2, 1) == NCNN_MOE_ERR_INVALID_ARG);
    TEST_CHECK(chunk_session.sequence_length() == 3);

    Decode chunk_decode = chunk_session.create_decode();
    TEST_CHECK(full_decode.step(3, 1) == NCNN_MOE_OK);
    TEST_CHECK(chunk_decode.step(3, 1) == NCNN_MOE_OK);
    TEST_CHECK(full_decode.sequence_length() == 4);
    TEST_CHECK(chunk_decode.sequence_length() == 4);

    std::vector<float> full_step_logits;
    std::vector<float> chunk_step_logits;
    TEST_CHECK(extract_decode_logits(full_decode, &full_step_logits) == NCNN_MOE_OK);
    TEST_CHECK(extract_decode_logits(chunk_decode, &chunk_step_logits) == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(chunk_step_logits, full_step_logits, 1e-5f, "post_error_decode") == 0);

    // Reset must restore sequence state cleanly for repeated execution.
    TEST_CHECK(full_session.reset() == NCNN_MOE_OK);
    TEST_CHECK(full_session.sequence_length() == 0);
    TEST_CHECK(full_prefill.run(prompt, 3, 1) == NCNN_MOE_OK);
    std::vector<float> rerun_logits;
    TEST_CHECK(extract_prefill_logits(full_prefill, &rerun_logits) == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(rerun_logits, full_logits, 1e-5f, "post_reset_prefill") == 0);

    package.cleanup();
    return 0;
}

static int test_layered_roles_and_non_raii_session_flow()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_roles_"));

    Runtime runtime;
    runtime.register_adapter(new FixtureModelAdapter());

    LoadOption load_opt;
    load_opt.hybrid_mode = HybridMode::CpuOnly;

    Model model;
    Session session;
    Session ref_session;
    TEST_CHECK(model.empty());
    TEST_CHECK(session.empty());
    TEST_CHECK(runtime.load_model(package.dir.c_str(), &model, load_opt) == NCNN_MOE_OK);
    TEST_CHECK(!model.empty());
    TEST_CHECK(runtime.create_session(&model, &session) == NCNN_MOE_OK);
    TEST_CHECK(runtime.create_session(&model, &ref_session) == NCNN_MOE_OK);
    TEST_CHECK(!session.empty());

    const int32_t full_prompt[4] = {0, 1, 2, 3};
    Prefill ref_prefill = ref_session.create_prefill();
    TEST_CHECK(ref_prefill.run(full_prompt, 4, 1) == NCNN_MOE_OK);
    std::vector<float> ref_prefill_logits;
    TEST_CHECK(extract_prefill_logits(ref_prefill, &ref_prefill_logits) == NCNN_MOE_OK);

    Prefill prefill = session.create_prefill();
    const int32_t prefix[2] = {0, 1};
    const int32_t suffix[2] = {2, 3};
    TEST_CHECK(prefill.run(prefix, 2, 0) == NCNN_MOE_OK);
    TEST_CHECK(prefill.processed_tokens() == 2);
    TEST_CHECK(prefill.logits() == 0);
    TEST_CHECK(prefill.logits_size() == 0);
    TEST_CHECK(session.sequence_length() == 2);

    TEST_CHECK(prefill.run(suffix, 2, 1) == NCNN_MOE_OK);
    TEST_CHECK(prefill.processed_tokens() == 2);
    TEST_CHECK(session.sequence_length() == 4);
    TEST_CHECK(prefill.logits() != 0);
    TEST_CHECK(prefill.logits_size() == ref_prefill_logits.size());

    std::vector<float> extracted_prefill;
    TEST_CHECK(extract_prefill_logits(prefill, &extracted_prefill) == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(extracted_prefill, ref_prefill_logits, 1e-5f, "role_prefill") == 0);

    Decode ref_decode = ref_session.create_decode();
    TEST_CHECK(ref_decode.step(1, 1) == NCNN_MOE_OK);
    TEST_CHECK(ref_decode.step(2, 1) == NCNN_MOE_OK);
    std::vector<float> ref_decode_logits;
    TEST_CHECK(extract_decode_logits(ref_decode, &ref_decode_logits) == NCNN_MOE_OK);

    Decode decode = session.create_decode();
    TEST_CHECK(decode.step(1, 0) == NCNN_MOE_OK);
    TEST_CHECK(decode.logits() == 0);
    TEST_CHECK(decode.logits_size() == 0);
    TEST_CHECK(decode.sequence_length() == 5);

    TEST_CHECK(decode.step(2, 1) == NCNN_MOE_OK);
    TEST_CHECK(decode.sequence_length() == 6);
    TEST_CHECK(decode.logits() != 0);
    TEST_CHECK(decode.logits_size() == ref_decode_logits.size());

    std::vector<float> extracted_decode;
    TEST_CHECK(extract_decode_logits(decode, &extracted_decode) == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(extracted_decode, ref_decode_logits, 1e-5f, "role_decode") == 0);

    Sampler sampler;
    sampler.init(0);
    SamplingOptions greedy;
    greedy.temperature = 0.0f;
    SampledToken sampled;
    TEST_CHECK(sampler.sample(decode.logits(), decode.logits_size(), greedy, &sampled) == NCNN_MOE_OK);
    TEST_CHECK(sampled.token_id >= 0 && sampled.token_id < 4);

    TEST_CHECK(session.reset() == NCNN_MOE_OK);
    TEST_CHECK(session.sequence_length() == 0);
    TEST_CHECK(runtime.synchronize_model_caches(&model) == NCNN_MOE_OK);

    // The bound role may finish before clear, observe a busy owner or find an empty session.
    std::thread closer([&]() { session.clear(); });
    const int status = decode.step(0, 1);
    closer.join();
    TEST_CHECK(status == NCNN_MOE_OK || status == NCNN_MOE_ERR_BUSY || status == NCNN_MOE_ERR_INVALID_ARG);
    TEST_CHECK(session.empty() && session.reset() == NCNN_MOE_ERR_INVALID_ARG);
    TEST_CHECK(!decode.logits() && decode.logits_size() == 0);
    TEST_CHECK(prefill.run(prefix, 2, 1) == NCNN_MOE_ERR_INVALID_ARG);

    decode.clear();
    prefill.clear();
    TEST_CHECK(decode.step(0, 1) != NCNN_MOE_OK);
    TEST_CHECK(decode.last_error()[0] != '\0');
    TEST_CHECK(prefill.run(prefix, 2, 1) != NCNN_MOE_OK);
    TEST_CHECK(prefill.last_error()[0] != '\0');

    model.clear();
    TEST_CHECK(model.empty());

    package.cleanup();
    return 0;
}

static int test_sampler_boundaries()
{
    Sampler sampler;
    SamplingOptions options;
    options.top_p = 0.75f;
    std::vector<float> logits(256, 0.0f);
    std::vector<SampledToken> candidates;
    float normalizer = 0.0f;
    // An equal tail still contributes to the denominator beyond the first 64 IDs.
    const size_t sizes[] = {256, 65};
    for (size_t vocab_size : sizes)
    {
        TEST_CHECK(sampler.build_distribution(logits.data(), vocab_size, options, candidates, &normalizer) == NCNN_MOE_OK);
        TEST_CHECK(candidates.size() == (vocab_size * 3 + 3) / 4);
        TEST_CHECK_NEAR(normalizer, static_cast<float>(candidates.size()) / vocab_size, 1e-6f);
        for (size_t i = 0; i < candidates.size(); ++i)
        {
            TEST_CHECK(candidates[i].token_id == static_cast<int32_t>(i));
            TEST_CHECK_NEAR(candidates[i].probability, 1.0f / vocab_size, 1e-6f);
        }
    }

    // Top-p uses only the finite logits retained by top-k.
    const float mixed[] = {0.0f, 1.0f, 1.0f, 1.0f, std::numeric_limits<float>::quiet_NaN()};
    options.top_k = 3;
    options.top_p = 0.65f;
    TEST_CHECK(sampler.build_distribution(mixed, 5, options, candidates, &normalizer) == NCNN_MOE_OK);
    TEST_CHECK(candidates.size() == 2 && candidates[0].token_id == 1 && candidates[1].token_id == 2);
    TEST_CHECK_NEAR(normalizer, 2.0f / 3.0f, 1e-6f);

    const SampledToken target[] = {SampledToken(0, 0.5f), SampledToken(3, 0.5f)};
    const SampledToken draft(0, 1.0f);
    SampledToken out;
    TEST_CHECK(sampler.sample_residual(0, 1, &draft, 1, 4, &out) == NCNN_MOE_ERR_INVALID_ARG);
    TEST_CHECK(sampler.sample_residual(target, 2, 0, 1, 4, &out) == NCNN_MOE_ERR_INVALID_ARG);
    const SampledToken invalid[] = {SampledToken(), SampledToken(4, 1.0f)};
    for (size_t i = 0; i < 2; ++i)
    {
        TEST_CHECK(sampler.sample_residual(&invalid[i], 1, 0, 0, 4, &out) == NCNN_MOE_ERR_INVALID_ARG);
        TEST_CHECK(sampler.sample_residual(target, 2, &invalid[i], 1, 4, &out) == NCNN_MOE_ERR_INVALID_ARG);
    }
    TEST_CHECK(sampler.sample_residual(target, 2, &draft, 1, 4, &out) == NCNN_MOE_OK);
    TEST_CHECK(out.token_id == 3 && out.probability == 1.0f);
    TEST_CHECK(sampler.sample_residual(target, 1, 0, 0, 4, &out) == NCNN_MOE_OK);
    TEST_CHECK(out.token_id == 0 && out.probability == 1.0f);

    // A uniform residual must stay normalized across a large vocabulary.
    const int32_t vocab_size = 100000;
    candidates.clear();
    candidates.reserve(vocab_size);
    for (int32_t i = 0; i < vocab_size; ++i)
        candidates.emplace_back(i, 1.0f / vocab_size);
    TEST_CHECK(sampler.sample_residual(candidates.data(), vocab_size, 0, 0, vocab_size, &out) == NCNN_MOE_OK);
    TEST_CHECK_NEAR(out.probability * vocab_size, 1.0f, 1e-6f);
    return 0;
}

static int test_sampling_and_streaming_generation()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_gen_"));

    Runtime runtime;
    runtime.register_adapter(new FixtureModelAdapter());
    LoadOption cpu_opt;
    cpu_opt.hybrid_mode = HybridMode::CpuOnly;
    Model model;
    TEST_CHECK(runtime.load_model(package.dir.c_str(), &model, cpu_opt) == NCNN_MOE_OK);

    SessionOptions sopt;
    sopt.sampling_seed = 1234;
    Session session;
    TEST_CHECK(runtime.create_session(&model, &session, sopt) == NCNN_MOE_OK);

    // Greedy argmax must skip NaN and break ties deterministically toward the lowest token index.
    std::vector<float> logits(4, 1.0f);
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    logits[1] = 5.0f;
    logits[2] = 5.0f;
    Sampler sampler;
    sampler.init(sopt.sampling_seed);
    SamplingOptions greedy_opt;
    greedy_opt.temperature = 0.0f;
    SampledToken sampled;
    TEST_CHECK(sampler.sample(logits.data(), logits.size(), greedy_opt, &sampled) == NCNN_MOE_OK);
    TEST_CHECK(sampled.token_id == 1);
    TEST_CHECK_NEAR(sampled.probability, 1.0f, 1e-6f);

    const int32_t prompt[2] = {0, 1};
    GenerationOptions gen_opt;
    gen_opt.max_new_tokens = 4;
    gen_opt.sampling.temperature = 0.0f;
    gen_opt.use_speculative = false;

    Generator generator = session.create_generator();
    StreamCapture full_capture;
    full_capture.busy_probe_session = &session;
    GenerationResult full_gen;
    TEST_CHECK(generator.run(prompt, 2, gen_opt, &full_gen,
                             &capture_stream_token, &full_capture,
                             &decode_test_token_text, 0)
               == NCNN_MOE_OK);
    TEST_CHECK(full_capture.busy_probe_rc == NCNN_MOE_ERR_BUSY);
    TEST_CHECK(full_capture.snapshot_rejected);
    TEST_CHECK(full_gen.tokens.size() == 4);
    TEST_CHECK(full_capture.tokens.size() == 4);
    TEST_CHECK(!full_gen.stopped_by_callback);
    TEST_CHECK(full_gen.tokens[0].text == "tok_" + std::to_string(full_gen.tokens[0].token_id));

    TEST_CHECK(session.reset() == NCNN_MOE_OK);
    StreamCapture early_capture;
    early_capture.stop_on_index = 1;
    GenerationResult stopped_gen;
    TEST_CHECK(generator.run(prompt, 2, gen_opt, &stopped_gen,
                             &capture_stream_token, &early_capture)
               == NCNN_MOE_OK);
    TEST_CHECK(stopped_gen.stopped_by_callback);
    TEST_CHECK(stopped_gen.tokens.size() == 2);

    package.cleanup();
    return 0;
}

static int test_batch_scheduler_and_memory_planner()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_sched_"));

    Runtime runtime;
    runtime.register_adapter(new FixtureModelAdapter());
    LoadOption cpu_opt;
    cpu_opt.hybrid_mode = HybridMode::CpuOnly;
    Model model;
    TEST_CHECK(runtime.load_model(package.dir.c_str(), &model, cpu_opt) == NCNN_MOE_OK);

    Session s1;
    Session s2;
    Session ref1;
    Session ref2;
    TEST_CHECK(runtime.create_session(&model, &s1) == NCNN_MOE_OK);
    TEST_CHECK(runtime.create_session(&model, &s2) == NCNN_MOE_OK);
    TEST_CHECK(runtime.create_session(&model, &ref1) == NCNN_MOE_OK);
    TEST_CHECK(runtime.create_session(&model, &ref2) == NCNN_MOE_OK);

    SchedulerOptions sched_opt;
    sched_opt.num_threads = 2;
    sched_opt.use_staged_decode = true;
    BatchScheduler scheduler;
    TEST_CHECK(runtime.create_scheduler(&scheduler, sched_opt) == NCNN_MOE_OK);

    const int32_t p1[2] = {0, 1};
    const int32_t p2[2] = {2, 3};

    std::vector<PrefillBatchRequest> prefill_reqs(2);
    prefill_reqs[0].session = &s1;
    prefill_reqs[0].input_ids = p1;
    prefill_reqs[0].input_count = 2;
    prefill_reqs[1].session = &s2;
    prefill_reqs[1].input_ids = p2;
    prefill_reqs[1].input_count = 1;

    std::vector<PrefillBatchOutput> sched_prefill;
    TEST_CHECK(scheduler.run_prefill(prefill_reqs.data(), prefill_reqs.size(), &sched_prefill) == NCNN_MOE_OK);

    Prefill ref1_pre = ref1.create_prefill();
    Prefill ref2_pre = ref2.create_prefill();
    TEST_CHECK(ref1_pre.run(p1, 2, 1) == NCNN_MOE_OK);
    TEST_CHECK(ref2_pre.run(p2, 1, 1) == NCNN_MOE_OK);
    std::vector<float> exp_p1;
    std::vector<float> exp_p2;
    TEST_CHECK(extract_prefill_logits(ref1_pre, &exp_p1) == NCNN_MOE_OK);
    TEST_CHECK(extract_prefill_logits(ref2_pre, &exp_p2) == NCNN_MOE_OK);

    TEST_CHECK(sched_prefill.size() == 2);
    TEST_CHECK(sched_prefill[0].status == NCNN_MOE_OK && sched_prefill[1].status == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(sched_prefill[0].logits, exp_p1, 1e-5f, "sched_prefill_0") == 0);
    TEST_CHECK(compare_vectors(sched_prefill[1].logits, exp_p2, 1e-5f, "sched_prefill_1") == 0);

    std::vector<DecodeBatchRequest> decode_reqs(2);
    decode_reqs[0].session = &s1;
    decode_reqs[0].input_id = 1;
    decode_reqs[1].session = &s2;
    decode_reqs[1].input_id = 0;

    std::vector<DecodeBatchOutput> sched_decode;
    TEST_CHECK(scheduler.run_decode(decode_reqs.data(), decode_reqs.size(), &sched_decode) == NCNN_MOE_OK);

    Decode ref1_dec = ref1.create_decode();
    Decode ref2_dec = ref2.create_decode();
    TEST_CHECK(ref1_dec.step(1, 1) == NCNN_MOE_OK);
    TEST_CHECK(ref2_dec.step(0, 1) == NCNN_MOE_OK);
    std::vector<float> exp_d1;
    std::vector<float> exp_d2;
    TEST_CHECK(extract_decode_logits(ref1_dec, &exp_d1) == NCNN_MOE_OK);
    TEST_CHECK(extract_decode_logits(ref2_dec, &exp_d2) == NCNN_MOE_OK);

    TEST_CHECK(sched_decode.size() == 2);
    TEST_CHECK(sched_decode[0].status == NCNN_MOE_OK && sched_decode[1].status == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(sched_decode[0].logits, exp_d1, 1e-5f, "sched_decode_0") == 0);
    TEST_CHECK(compare_vectors(sched_decode[1].logits, exp_d2, 1e-5f, "sched_decode_1") == 0);

    const SchedulerStatistics stats = scheduler.statistics();
    TEST_CHECK(stats.prefill_batches == 1 && stats.staged_prefill_batches == 1);
    TEST_CHECK(stats.decode_batches == 1 && stats.staged_decode_batches == 1);

    // Duplicate sessions must release the first reservation and clear reused outputs.
    decode_reqs[1].session = &s1;
    TEST_CHECK(scheduler.run_decode(decode_reqs.data(), 2, &sched_decode) == NCNN_MOE_ERR_INVALID_ARG);
    TEST_CHECK(sched_decode[0].logits.empty() && sched_decode[1].logits.empty());
    decode_reqs[1].session = &s2;

    // Reuse the same caller stack for short batches while another thread reads metrics.
    sched_opt.use_staged_decode = false;
    TEST_CHECK(scheduler.init(sched_opt) == NCNN_MOE_OK);
    int batch_status = NCNN_MOE_OK;
    AtomicInt32 ready;
    ready.init(0);
    std::thread caller([&]() {
        ready.store(1);
        for (size_t i = 0; i < 64 && batch_status == NCNN_MOE_OK; ++i)
        {
            const size_t count = 1 + i % 2;
            batch_status = scheduler.run_decode(decode_reqs.data(), count, &sched_decode);
        }
    });
    DecodeBatchRequest other;
    other.session = &ref1;
    other.input_id = 1;
    std::vector<DecodeBatchOutput> outputs;
    while (!ready.load())
        std::this_thread::yield();
    uint64_t previous = 1;
    bool valid = true;
    for (size_t i = 0; i < 32; ++i)
    {
        const int status = scheduler.run_decode(&other, 1, &outputs);
        const uint64_t current = s1.metrics().cumulative.decode_tokens;
        valid = valid && status == NCNN_MOE_OK && current >= previous;
        previous = current;
    }
    caller.join();
    TEST_CHECK(batch_status == NCNN_MOE_OK && valid);
    TEST_CHECK(s1.statistics().decode_tokens == 65 && s2.statistics().decode_tokens == 33);
    TEST_CHECK(ref1.statistics().decode_tokens == 33 && scheduler.statistics().decode_batches == 96);

    // A worker that returns immediately on an invalid token must still release its session.
    const uint64_t length = s1.sequence_length();
    decode_reqs[0].input_id = -1;
    TEST_CHECK(scheduler.run_decode(decode_reqs.data(), 1, &sched_decode) == NCNN_MOE_ERR_INVALID_ARG);
    TEST_CHECK(s1.sequence_length() == length);
    TEST_CHECK(scheduler.run_prefill(prefill_reqs.data(), 1, &sched_prefill) == NCNN_MOE_OK);
    TEST_CHECK(s1.sequence_length() == length + 2);

    // Invalid memory mode and truncated weight files must be rejected cleanly with Error.
    LoadOption bad_mem_opt;
    bad_mem_opt.expert_memory_mode = static_cast<ExpertMemoryMode>(-1);
    static const uint64_t gi_b = 1024ull * 1024ull * 1024ull;
    Result<ModelMemoryPlan> bad_plan = plan_model_memory(model.descriptor(), bad_mem_opt, 32 * gi_b);
    TEST_CHECK(!bad_plan && bad_plan.error().code == ErrorCode::InvalidArgument);

    SessionTestPackage broken_package;
    TEST_CHECK(broken_package.init("ncnn_moe_session_broken_", true));
    Model broken_model;
    TEST_CHECK(runtime.load_model(broken_package.dir.c_str(), &broken_model, cpu_opt) != NCNN_MOE_OK);
    broken_package.cleanup();

    package.cleanup();
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    ncnn::moe::test_srand(7767517);
    return 0
           || ncnn::moe::test_session_prefill_decode_and_transactional_errors()
           || ncnn::moe::test_layered_roles_and_non_raii_session_flow()
           || ncnn::moe::test_sampler_boundaries()
           || ncnn::moe::test_sampling_and_streaming_generation()
           || ncnn::moe::test_batch_scheduler_and_memory_planner();
}
