#include "modeladapter_fixture.h"
#include "testutil.h"

#include "graph/memoryplan.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/platform.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/scheduler.h"
#include "ncnn/moe/session.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ncnn {
namespace moe {

struct SessionTestPackage
{
    std::string dir;

    bool init(const char* prefix, bool truncated_weights = false)
    {
        dir = test_make_temp_dir(prefix);
        if (dir.empty())
            return false;

        const std::string manifest_path = dir + "/config.json";
        FILE* manifest = fopen(manifest_path.c_str(), "wb");
        if (!manifest)
            return false;
        const char* json = "{\n"
                           "  \"model_type\": \"test_moe\",\n"
                           "  \"vocabulary_size\": 4,\n"
                           "  \"hidden_size\": 2,\n"
                           "  \"intermediate_size\": 2,\n"
                           "  \"layer_count\": 1,\n"
                           "  \"expert_count\": 2,\n"
                           "  \"experts_per_token\": 1,\n"
                           "  \"expert_activation\": \"relu\",\n"
                           "  \"expert_layout\": \"up_down\",\n"
                           "  \"normalize_topk_weights\": true,\n"
                           "  \"use_expert_bias\": false,\n"
                           "  \"norm_epsilon\": 0.00001,\n"
                           "  \"weights_file\": \"model.test.bin\"\n"
                           "}\n";
        const size_t json_len = strlen(json);
        const bool manifest_ok = fwrite(json, 1, json_len, manifest) == json_len;
        fclose(manifest);
        if (!manifest_ok)
            return false;

        const std::string weights_path = dir + "/model.test.bin";
        FILE* weights = fopen(weights_path.c_str(), "wb");
        if (!weights)
            return false;

        if (truncated_weights)
        {
            const float one = 1.0f;
            const bool ok = fwrite(&one, sizeof(float), 1, weights) == 1;
            fclose(weights);
            return ok;
        }

        static const float values[40] = {
            1.0f,
            0.0f,
            0.0f,
            1.0f,
            1.0f,
            1.0f,
            -1.0f,
            0.0f,
            1.0f,
            1.0f,
            1.0f,
            -1.0f,
            -1.0f,
            1.0f,
            1.0f,
            0.0f,
            0.0f,
            1.0f,
            1.0f,
            0.0f,
            0.0f,
            1.0f,
            1.0f,
            0.0f,
            0.0f,
            1.0f,
            2.0f,
            0.0f,
            0.0f,
            2.0f,
            1.0f,
            1.0f,
            1.0f,
            0.0f,
            0.0f,
            1.0f,
            1.0f,
            1.0f,
            -1.0f,
            0.0f,
        };
        const bool weights_ok = fwrite(values, sizeof(float), 40, weights) == 40;
        fclose(weights);
        return weights_ok;
    }

    void cleanup()
    {
        if (!dir.empty())
        {
            test_remove_temp_dir(dir);
            dir.clear();
        }
    }
};

struct StreamCapture
{
    int32_t stop_on_index = -1;
    std::vector<StreamToken> tokens;

    bool on_token(const StreamToken& token)
    {
        tokens.push_back(token);
        if (stop_on_index >= 0 && static_cast<int32_t>(token.index) >= stop_on_index)
            return false;
        return true;
    }
};

static int compare_vectors(const std::vector<float>& actual, const std::vector<float>& expected, float tol, const char* tag)
{
    TEST_CHECK(actual.size() == expected.size());
    return test_compare_floats(actual.data(), expected.data(), actual.size(), tol, tag);
}

static int test_session_prefill_decode_and_transactional_errors()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_prefill_"));

    Runtime runtime;
    runtime.register_adapter(std::make_shared<FixtureModelAdapter>());

    Option cpu_opt;
    cpu_opt.hybrid_mode = HybridMode::CpuOnly;
    Result<ModelPtr> model_res = runtime.load_model(package.dir, cpu_opt);
    TEST_CHECK(static_cast<bool>(model_res));
    const ModelPtr& model = model_res.value();
    TEST_CHECK(model->descriptor().model_type == "test_moe");
    TEST_CHECK(model->descriptor().layers.size() == 1);

    SessionOptions full_opt;
    full_opt.prefill_chunk_size = 512;
    SessionOptions chunk_opt;
    chunk_opt.prefill_chunk_size = 1;

    Result<SessionPtr> full_session_res = runtime.create_session(model, full_opt);
    Result<SessionPtr> chunk_session_res = runtime.create_session(model, chunk_opt);
    TEST_CHECK(static_cast<bool>(full_session_res));
    TEST_CHECK(static_cast<bool>(chunk_session_res));
    const SessionPtr& full_session = full_session_res.value();
    const SessionPtr& chunk_session = chunk_session_res.value();

    std::vector<int32_t> prompt;
    prompt.push_back(0);
    prompt.push_back(1);
    prompt.push_back(2);

    Result<PrefillResult> full_prefill = full_session->prefill(prompt);
    Result<PrefillResult> chunk_prefill = chunk_session->prefill(prompt);
    TEST_CHECK(static_cast<bool>(full_prefill));
    TEST_CHECK(static_cast<bool>(chunk_prefill));
    TEST_CHECK(full_prefill.value().processed_tokens == 3);
    TEST_CHECK(chunk_prefill.value().processed_tokens == 3);
    TEST_CHECK(full_session->sequence_length() == 3);
    TEST_CHECK(chunk_session->sequence_length() == 3);
    TEST_CHECK(compare_vectors(chunk_prefill.value().logits, full_prefill.value().logits, 1e-5f, "chunked_prefill") == 0);

    // Invalid token IDs must fail transactionally without mutating session sequence length or KV state.
    Result<DecodeResult> bad_decode = full_session->decode(99);
    TEST_CHECK(!bad_decode);
    TEST_CHECK(bad_decode.error().code == ErrorCode::InvalidArgument);
    TEST_CHECK(full_session->sequence_length() == 3);

    std::vector<int32_t> bad_prompt;
    bad_prompt.push_back(1);
    bad_prompt.push_back(-1);
    Result<PrefillResult> bad_chunk = chunk_session->prefill(bad_prompt);
    TEST_CHECK(!bad_chunk);
    TEST_CHECK(bad_chunk.error().code == ErrorCode::InvalidArgument);
    TEST_CHECK(chunk_session->sequence_length() == 3);

    Result<DecodeResult> full_step = full_session->decode(3);
    Result<DecodeResult> chunk_step = chunk_session->decode(3);
    TEST_CHECK(static_cast<bool>(full_step));
    TEST_CHECK(static_cast<bool>(chunk_step));
    TEST_CHECK(full_step.value().sequence_length == 4);
    TEST_CHECK(chunk_step.value().sequence_length == 4);
    TEST_CHECK(compare_vectors(chunk_step.value().logits, full_step.value().logits, 1e-5f, "post_error_decode") == 0);

    // Reset must restore sequence state cleanly for repeated execution.
    TEST_CHECK(static_cast<bool>(full_session->reset()));
    TEST_CHECK(full_session->sequence_length() == 0);
    Result<PrefillResult> rerun_prefill = full_session->prefill(prompt);
    TEST_CHECK(static_cast<bool>(rerun_prefill));
    TEST_CHECK(compare_vectors(rerun_prefill.value().logits, full_prefill.value().logits, 1e-5f, "post_reset_prefill") == 0);

    package.cleanup();
    return 0;
}

static int test_layered_roles_and_non_raii_session_flow()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_roles_"));

    Runtime runtime;
    runtime.register_adapter(std::make_shared<FixtureModelAdapter>());

    LoadOption load_opt;
    load_opt.hybrid_mode = HybridMode::CpuOnly;

    Model model;
    Session session;
    TEST_CHECK(model.empty());
    TEST_CHECK(session.empty());
    TEST_CHECK(runtime.load_model(package.dir.c_str(), &model, load_opt) == NCNN_MOE_OK);
    TEST_CHECK(!model.empty());
    TEST_CHECK(runtime.create_session(&model, &session) == NCNN_MOE_OK);
    TEST_CHECK(!session.empty());

    // Reference RAII path for numerical parity against Prefill/Decode role objects.
    Option raii_opt;
    raii_opt.hybrid_mode = HybridMode::CpuOnly;
    Result<ModelPtr> ref_model_res = runtime.load_model(package.dir, raii_opt);
    TEST_CHECK(static_cast<bool>(ref_model_res));
    Result<SessionPtr> ref_session_res = runtime.create_session(ref_model_res.value());
    TEST_CHECK(static_cast<bool>(ref_session_res));
    const SessionPtr& ref_session = ref_session_res.value();

    std::vector<int32_t> full_prompt;
    full_prompt.push_back(0);
    full_prompt.push_back(1);
    full_prompt.push_back(2);
    full_prompt.push_back(3);
    Result<PrefillResult> ref_prefill = ref_session->prefill(full_prompt);
    TEST_CHECK(static_cast<bool>(ref_prefill));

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
    TEST_CHECK(prefill.logits_size() == ref_prefill.value().logits.size());

    std::vector<float> extracted_prefill(prefill.logits_size());
    TEST_CHECK(prefill.extract_logits(&extracted_prefill[0], extracted_prefill.size()) == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(extracted_prefill, ref_prefill.value().logits, 1e-5f, "role_prefill") == 0);

    Result<DecodeResult> ref_d1 = ref_session->decode(1);
    Result<DecodeResult> ref_d2 = ref_session->decode(2);
    TEST_CHECK(static_cast<bool>(ref_d1) && static_cast<bool>(ref_d2));

    Decode decode = session.create_decode();
    TEST_CHECK(decode.step(1, 0) == NCNN_MOE_OK);
    TEST_CHECK(decode.logits() == 0);
    TEST_CHECK(decode.logits_size() == 0);
    TEST_CHECK(decode.sequence_length() == 5);

    TEST_CHECK(decode.step(2, 1) == NCNN_MOE_OK);
    TEST_CHECK(decode.sequence_length() == 6);
    TEST_CHECK(decode.logits() != 0);
    TEST_CHECK(decode.logits_size() == ref_d2.value().logits.size());

    std::vector<float> extracted_decode(decode.logits_size());
    TEST_CHECK(decode.extract_logits(&extracted_decode[0], extracted_decode.size()) == NCNN_MOE_OK);
    TEST_CHECK(compare_vectors(extracted_decode, ref_d2.value().logits, 1e-5f, "role_decode") == 0);

    SamplingOptions greedy;
    greedy.temperature = 0.0f;
    SampledToken sampled;
    TEST_CHECK(session.sample_token(decode.logits(), decode.logits_size(), greedy, &sampled) == NCNN_MOE_OK);
    TEST_CHECK(sampled.token_id >= 0 && sampled.token_id < 4);

    TEST_CHECK(session.reset_state() == NCNN_MOE_OK);
    TEST_CHECK(session.sequence_length() == 0);
    TEST_CHECK(runtime.synchronize_model_caches(&model) == NCNN_MOE_OK);

    decode.clear();
    prefill.clear();
    TEST_CHECK(decode.step(0, 1) != NCNN_MOE_OK);
    TEST_CHECK(decode.last_error()[0] != '\0');
    TEST_CHECK(prefill.run(prefix, 2, 1) != NCNN_MOE_OK);
    TEST_CHECK(prefill.last_error()[0] != '\0');

    session.clear();
    model.clear();
    TEST_CHECK(session.empty());
    TEST_CHECK(model.empty());

    package.cleanup();
    return 0;
}

static int test_sampling_and_streaming_generation()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_gen_"));

    Runtime runtime;
    runtime.register_adapter(std::make_shared<FixtureModelAdapter>());
    Option cpu_opt;
    cpu_opt.hybrid_mode = HybridMode::CpuOnly;
    Result<ModelPtr> model_res = runtime.load_model(package.dir, cpu_opt);
    TEST_CHECK(static_cast<bool>(model_res));

    SessionOptions sopt;
    sopt.sampling_seed = 1234;
    Result<SessionPtr> session_res = runtime.create_session(model_res.value(), sopt);
    TEST_CHECK(static_cast<bool>(session_res));
    const SessionPtr& session = session_res.value();

    // Greedy argmax must skip NaN and break ties deterministically toward the lowest token index.
    std::vector<float> logits(4, 1.0f);
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    logits[1] = 5.0f;
    logits[2] = 5.0f;
    SamplingOptions greedy_opt;
    greedy_opt.temperature = 0.0f;
    Result<SampledToken> sampled = session->sample(logits, greedy_opt);
    TEST_CHECK(static_cast<bool>(sampled));
    TEST_CHECK(sampled.value().token_id == 1);
    TEST_CHECK_NEAR(sampled.value().probability, 1.0f, 1e-6f);

    std::vector<int32_t> prompt;
    prompt.push_back(0);
    prompt.push_back(1);
    GenerationOptions gen_opt;
    gen_opt.max_new_tokens = 4;
    gen_opt.sampling.temperature = 0.0f;
    gen_opt.use_speculative = false;

    StreamCapture full_capture;
    Result<GenerationResult> full_gen = session->generate(prompt, gen_opt, [&full_capture](const StreamToken& token) { return full_capture.on_token(token); }, [](int32_t id) { return "tok_" + std::to_string(id); });
    TEST_CHECK(static_cast<bool>(full_gen));
    TEST_CHECK(full_gen.value().tokens.size() == 4);
    TEST_CHECK(full_capture.tokens.size() == 4);
    TEST_CHECK(!full_gen.value().stopped_by_callback);
    TEST_CHECK(full_gen.value().tokens[0].text == "tok_" + std::to_string(full_gen.value().tokens[0].token_id));

    TEST_CHECK(static_cast<bool>(session->reset()));
    StreamCapture early_capture;
    early_capture.stop_on_index = 1;
    Result<GenerationResult> stopped_gen = session->generate(prompt,
                                                             gen_opt,
                                                             [&early_capture](const StreamToken& token) { return early_capture.on_token(token); });
    TEST_CHECK(static_cast<bool>(stopped_gen));
    TEST_CHECK(stopped_gen.value().stopped_by_callback);
    TEST_CHECK(stopped_gen.value().tokens.size() == 2);

    package.cleanup();
    return 0;
}

static int test_batch_scheduler_and_memory_planner()
{
    SessionTestPackage package;
    TEST_CHECK(package.init("ncnn_moe_session_sched_"));

    Runtime runtime;
    runtime.register_adapter(std::make_shared<FixtureModelAdapter>());
    Option cpu_opt;
    cpu_opt.hybrid_mode = HybridMode::CpuOnly;
    Result<ModelPtr> model_res = runtime.load_model(package.dir, cpu_opt);
    TEST_CHECK(static_cast<bool>(model_res));
    const ModelPtr& model = model_res.value();

    Result<SessionPtr> s1 = runtime.create_session(model);
    Result<SessionPtr> s2 = runtime.create_session(model);
    Result<SessionPtr> ref1 = runtime.create_session(model);
    Result<SessionPtr> ref2 = runtime.create_session(model);
    TEST_CHECK(static_cast<bool>(s1) && static_cast<bool>(s2));
    TEST_CHECK(static_cast<bool>(ref1) && static_cast<bool>(ref2));

    SchedulerOptions sched_opt;
    sched_opt.num_threads = 2;
    sched_opt.use_staged_decode = true;
    Result<BatchSchedulerPtr> sched_res = runtime.create_scheduler(sched_opt);
    TEST_CHECK(static_cast<bool>(sched_res));
    const BatchSchedulerPtr& scheduler = sched_res.value();

    std::vector<int32_t> p1;
    p1.push_back(0);
    p1.push_back(1);
    std::vector<int32_t> p2;
    p2.push_back(2);
    p2.push_back(3);

    std::vector<PrefillBatchRequest> prefill_reqs(2);
    prefill_reqs[0].session = s1.value();
    prefill_reqs[0].input_ids = p1;
    prefill_reqs[1].session = s2.value();
    prefill_reqs[1].input_ids = p2;

    std::vector<Result<PrefillResult>> sched_prefill = scheduler->submit_prefill(prefill_reqs).get();
    Result<PrefillResult> exp_p1 = ref1.value()->prefill(p1);
    Result<PrefillResult> exp_p2 = ref2.value()->prefill(p2);
    TEST_CHECK(sched_prefill.size() == 2 && static_cast<bool>(exp_p1) && static_cast<bool>(exp_p2));
    TEST_CHECK(static_cast<bool>(sched_prefill[0]) && static_cast<bool>(sched_prefill[1]));
    TEST_CHECK(compare_vectors(sched_prefill[0].value().logits, exp_p1.value().logits, 1e-5f, "sched_prefill_0") == 0);
    TEST_CHECK(compare_vectors(sched_prefill[1].value().logits, exp_p2.value().logits, 1e-5f, "sched_prefill_1") == 0);

    std::vector<DecodeBatchRequest> decode_reqs(2);
    decode_reqs[0].session = s1.value();
    decode_reqs[0].input_id = 1;
    decode_reqs[1].session = s2.value();
    decode_reqs[1].input_id = 0;

    std::vector<Result<DecodeResult>> sched_decode = scheduler->submit_decode(decode_reqs).get();
    Result<DecodeResult> exp_d1 = ref1.value()->decode(1);
    Result<DecodeResult> exp_d2 = ref2.value()->decode(0);
    TEST_CHECK(sched_decode.size() == 2 && static_cast<bool>(exp_d1) && static_cast<bool>(exp_d2));
    TEST_CHECK(static_cast<bool>(sched_decode[0]) && static_cast<bool>(sched_decode[1]));
    TEST_CHECK(compare_vectors(sched_decode[0].value().logits, exp_d1.value().logits, 1e-5f, "sched_decode_0") == 0);
    TEST_CHECK(compare_vectors(sched_decode[1].value().logits, exp_d2.value().logits, 1e-5f, "sched_decode_1") == 0);

    const SchedulerStatistics stats = scheduler->statistics();
    TEST_CHECK(stats.prefill_batches == 1);
    TEST_CHECK(stats.decode_batches == 1);

    // Invalid memory mode and truncated weight files must be rejected cleanly with Error.
    Option bad_mem_opt;
    bad_mem_opt.expert_memory_mode = static_cast<ExpertMemoryMode>(-1);
    static const uint64_t gi_b = 1024ull * 1024ull * 1024ull;
    Result<ModelMemoryPlan> bad_plan = plan_model_memory(model->descriptor(), bad_mem_opt, 32 * gi_b);
    TEST_CHECK(!bad_plan && bad_plan.error().code == ErrorCode::InvalidArgument);

    SessionTestPackage broken_package;
    TEST_CHECK(broken_package.init("ncnn_moe_session_broken_", true));
    Result<ModelPtr> broken_res = runtime.load_model(broken_package.dir, cpu_opt);
    TEST_CHECK(!broken_res);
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
           || ncnn::moe::test_sampling_and_streaming_generation()
           || ncnn::moe::test_batch_scheduler_and_memory_planner();
}
