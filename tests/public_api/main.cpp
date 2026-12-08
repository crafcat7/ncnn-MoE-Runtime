#include "ncnn/moe/modeladapter.h"
#include "ncnn/moe/modeldescriptor.h"
#include "ncnn/moe/model.h"
#include "ncnn/moe/multimodal.h"
#include "ncnn/moe/option.h"
#include "ncnn/moe/result.h"
#include "ncnn/moe/runtime.h"
#include "ncnn/moe/scheduler.h"
#include "ncnn/moe/session.h"
#include "ncnn/moe/types.h"

#include <iostream>
#include <span>
#include <type_traits>
#include <utility>

namespace ncnn {
namespace moe {

static_assert(std::is_same_v<
              decltype(std::declval<ModelAdapter&>().parse_model(std::declval<const ModelPackage&>())),
              Result<MoeModelDescriptor>>);
static_assert(std::is_same_v<
              decltype(std::declval<ModelAdapter&>().map_weights(std::declval<const ModelPackage&>(),
                                                                 std::declval<const MoeModelDescriptor&>())),
              Result<WeightMapping>>);
static_assert(std::is_same_v<decltype(std::declval<const Model&>().encode(std::string_view{})), Result<std::vector<int32_t>>>);
static_assert(std::is_same_v<decltype(std::declval<const Model&>().decode(0, std::declval<std::string&>())), Result<std::string>>);
static_assert(std::is_same_v<decltype(std::declval<const Model&>().stop_tokens()), const std::vector<int32_t>&>);
static_assert(std::is_same_v<decltype(std::declval<const Model&>().mm_info()), const MmInfo&>);
static_assert(std::is_same_v<decltype(std::declval<const Model&>().encode_bmp(std::declval<std::span<const uint8_t>>())), Result<VisOut>>);
static_assert(std::is_same_v<decltype(std::declval<Session&>().prefill(std::declval<std::span<const int32_t>>())), Result<PrefillResult>>);

static int test_public_api()
{
    Runtime runtime;
    ModelPtr model;
    auto session = runtime.create_session(model);
    if (session || session.error().code != ErrorCode::InvalidArgument)
    {
        std::cerr << "creating a session without a model must fail\n";
        return 1;
    }

    auto sync = runtime.synchronize_model_caches(model);
    if (sync || sync.error().code != ErrorCode::InvalidArgument)
    {
        std::cerr << "synchronizing a null model must fail\n";
        return 1;
    }

    SchedulerOptions opt;
    opt.num_threads = 1;
    auto ret = runtime.create_scheduler(opt);
    if (!ret)
    {
        std::cerr << ret.error().message << '\n';
        return 1;
    }

    BatchSchedulerPtr scheduler = std::move(ret).value();
    auto prefill = scheduler->submit_prefill({}).get();
    if (!prefill.empty())
    {
        std::cerr << "an empty prefill batch must return no results\n";
        return 1;
    }

    auto decode = scheduler->submit_decode({DecodeBatchRequest{nullptr, 0}}).get();
    if (decode.size() != 1 || decode.front() || decode.front().error().code != ErrorCode::InvalidArgument)
    {
        std::cerr << "a decode request without a session must fail\n";
        return 1;
    }

    const SchedulerStatistics stats = scheduler->statistics();
    if (stats.num_threads != 1 || stats.prefill_batches != 1 || stats.decode_batches != 1)
    {
        std::cerr << "scheduler statistics must reflect the submitted batches\n";
        return 1;
    }
    return 0;
}

} // namespace moe
} // namespace ncnn

int main()
{
    return ncnn::moe::test_public_api();
}
