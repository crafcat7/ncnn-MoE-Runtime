#include "ncnn/moe/runtime.h"

#include "graph/compiledmodel.h"
#include "cpu.h"
#include "expertbackend.h"
#include "modelloader.h"
#include "models/modeladapter_gptoss.h"
#include "models/modeladapter_deepseekv4.h"
#include "models/modeladapter_gemma4.h"
#include "models/modeladapter_qwen3.h"
#include "models/modeladapter_qwen3_5.h"
#include "models/modeladapter_qwen4exp.h"
#include "models/modeladapter_phimoe.h"
#include "models/modeladapter_ling.h"
#include "models/modeladapter_nemotronh.h"
#include "models/tokenizer.h"
#include "multimodal/mm.h"
#include "kernels/mxfp4.h"
#include "kernels/float8.h"
#include "kernels/ops.h"
#include "storage/expertcache.h"
#include "backends/capabilities.h"
#include "backends/vulkan/vulkan.h"

#include <algorithm>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ncnn {
namespace moe {

Model::Model(std::shared_ptr<const CompiledModel> _compiled)
    : compiled(std::move(_compiled))
{
}

const MoeModelDescriptor& Model::descriptor() const noexcept
{
    return compiled->descriptor;
}

HybridMode Model::hybrid_mode() const noexcept
{
    return compiled->opt.hybrid_mode;
}

uint32_t Model::vulkan_device_index() const noexcept
{
    return compiled->opt.vulkan_device_index;
}

const std::vector<uint32_t>& Model::vulkan_device_indices() const noexcept
{
    return compiled->opt.vulkan_device_indices;
}

Result<std::vector<int32_t>> Model::encode(std::string_view messages,
                                           bool enable_thinking,
                                           std::string_view reasoning_effort,
                                           bool preserve_thinking) const
{
    if (!compiled->tokenizer)
        return Error{ErrorCode::UnsupportedModel, "native text requires supported tokenizer assets in the model directory"};
    try
    {
        return compiled->tokenizer->encode_chat(messages, enable_thinking, reasoning_effort, preserve_thinking);
    }
    catch (const std::invalid_argument& error)
    {
        return Error{ErrorCode::InvalidArgument, error.what()};
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
}

Result<std::vector<int32_t>> Model::encode_text(std::string_view text) const
{
    if (!compiled->tokenizer)
        return Error{ErrorCode::UnsupportedModel, "native text requires supported tokenizer assets in the model directory"};
    try
    {
        return compiled->tokenizer->encode(text);
    }
    catch (const std::invalid_argument& error)
    {
        return Error{ErrorCode::InvalidArgument, error.what()};
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
}

Result<std::string> Model::decode(int32_t token_id, std::string& pending, bool final) const
{
    if (!compiled->tokenizer)
        return Error{ErrorCode::UnsupportedModel, "native text requires supported tokenizer assets in the model directory"};
    if (token_id < -1 || (token_id == -1 && !final)
        || (token_id >= 0 && static_cast<uint32_t>(token_id) >= compiled->descriptor.vocabulary_size))
        return Error{ErrorCode::InvalidArgument, "token ID is outside the model vocabulary"};
    try
    {
        return compiled->tokenizer->decode(token_id, pending, final);
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
}

const std::vector<int32_t>& Model::stop_tokens() const noexcept
{
    static const std::vector<int32_t> empty;
    return compiled->tokenizer ? compiled->tokenizer->stop_tokens() : empty;
}

bool Model::plain_chat() const noexcept
{
    return compiled->tokenizer && compiled->tokenizer->plain_chat();
}

VisionTokens Model::vision_tokens() const noexcept
{
    if (!compiled->tokenizer)
        return {};
    return {compiled->tokenizer->vision_start_token(), compiled->tokenizer->vision_token_count()};
}

const MmInfo& Model::mm_info() const noexcept
{
    return compiled->descriptor.mm_info;
}

Result<VisOut> Model::encode_bmp(std::span<const uint8_t> bmp) const
{
    if (!compiled->mm)
        return Error{ErrorCode::UnsupportedModel, "model does not enable multimodal encoding"};
    return compiled->mm->enc_bmp(bmp);
}

Result<VisOut> Model::encode_bmp_frames(std::span<const std::span<const uint8_t>> bmps) const
{
    if (!compiled->mm)
        return Error{ErrorCode::UnsupportedModel, "model does not enable multimodal encoding"};
    return compiled->mm->enc_bmp_frames(bmps);
}

Result<std::vector<uint8_t>> Model::decode_bmp(std::span<const int32_t> codes, uint32_t h, uint32_t w) const
{
    if (!compiled->mm)
        return Error{ErrorCode::UnsupportedModel, "model does not enable multimodal decoding"};
    return compiled->mm->dec_bmp(codes, h, w);
}

Result<AudOut> Model::encode_wav(std::span<const uint8_t> wav) const
{
    if (!compiled->mm)
        return Error{ErrorCode::UnsupportedModel, "model does not enable audio encoding"};
    return compiled->mm->enc_wav(wav);
}

const CompiledModel& model_compiled(const Model& model) noexcept
{
    return *model.compiled;
}

Runtime::Runtime()
{
    runtime_info.physical_memory_size = physical_memory_size();
    runtime_info.available_memory_size = available_memory_size();
    runtime_info.cpu_count = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t physical_cpu_count = get_physical_cpu_count();
    runtime_info.physical_cpu_count = physical_cpu_count == 0 ? runtime_info.cpu_count : physical_cpu_count;
    const BackendCapabilities backend_caps = query_backend_capabilities();
    runtime_info.cpu_isa_flags = backend_caps.cpu.detected_isa_flags;
    runtime_info.cpu_linear_num_threads = cpu_linear_num_threads();
    runtime_info.float8_linear_row_group_size = float8_linear_row_group_size(OptimizationDefaultFlags);
    runtime_info.mxfp4_decode_row_pair_group_size = backend_caps.cpu.mxfp4_decode_pair_group;
    const MxFp4KernelKind kernel = backend_caps.cpu.mxfp4_kind;
    if (kernel == MxFp4KernelKind::ArmNeon)
        runtime_info.flags |= RuntimeMxfp4Neon;
    else if (kernel == MxFp4KernelKind::ArmSve2)
        runtime_info.flags |= RuntimeMxfp4Sve2;
    if (kernel == MxFp4KernelKind::X86Avx2)
        runtime_info.flags |= RuntimeMxfp4Avx2;
    if (kernel == MxFp4KernelKind::X86Avx512)
        runtime_info.flags |= RuntimeMxfp4Avx512;
#if defined(_OPENMP)
    runtime_info.flags |= RuntimeOpenmp;
    runtime_info.num_threads = static_cast<uint32_t>(std::max(1, omp_get_max_threads()));
#endif
#if defined(NCNN_MOE_WITH_VULKAN) && NCNN_MOE_WITH_VULKAN
    runtime_info.gpu_infos = get_gpu_infos();
    if (!runtime_info.gpu_infos.empty())
    {
        runtime_info.flags |= RuntimeVulkan | RuntimeVulkanCpu | RuntimeVulkanAttention | RuntimeVulkanVictim
                              | RuntimeVulkanDoubleBuffer | RuntimeMxfp4Vulkan;
        const uint32_t default_gpu_index = get_default_gpu_index();
        if (default_gpu_index < runtime_info.gpu_infos.size())
            runtime_info.default_gpu_index = default_gpu_index;
    }
    if (runtime_info.gpu_infos.size() > 1)
    {
        runtime_info.flags |= RuntimeVulkanMultiDevice;
    }
#endif
    register_adapter(std::make_shared<GptOssModelAdapter>());
    register_adapter(std::make_shared<DeepSeekV4ModelAdapter>());
    register_adapter(std::make_shared<Gemma4ModelAdapter>());
    register_adapter(std::make_shared<Qwen3Adapter>());
    register_adapter(std::make_shared<Qwen3_5MoeModelAdapter>());
    register_adapter(std::make_shared<Qwen4ExpModelAdapter>());
    register_adapter(std::make_shared<PhiMoeModelAdapter>());
    register_adapter(std::make_shared<LingModelAdapter>());
    register_adapter(std::make_shared<NemotronHModelAdapter>());
}

void Runtime::register_adapter(std::shared_ptr<ModelAdapter> adapter)
{
    if (adapter)
        adapters.push_back(std::move(adapter));
}

Result<ModelPtr> Runtime::load_model(const std::filesystem::path& model_path, const Option& opt)
{
    auto compiled_model = std::make_shared<CompiledModel>();
    ModelLoader loader(runtime_info, adapters, opt, *compiled_model);
    auto ret = loader.load(model_path);
    if (!ret)
        return ret.error();

    return ModelPtr(new Model(std::move(compiled_model)));
}

Result<void> Runtime::synchronize_model_caches(const ModelPtr& model)
{
    if (!model)
    {
        return Error{ErrorCode::InvalidArgument, "model cannot be null"};
    }
    const CompiledModel& compiled = model_compiled(*model);
    if (compiled.expert_cache)
        compiled.expert_cache->wait_for_background_work();
    if (compiled.expert_backend)
        compiled.expert_backend->wait_for_background_work();
    return {};
}

Result<SessionPtr> Runtime::create_session(const ModelPtr& model, const SessionOptions& opt)
{
    if (!model)
        return Error{ErrorCode::InvalidArgument, "model cannot be null"};
    return SessionPtr(new Session(model, opt));
}

Result<BatchSchedulerPtr> Runtime::create_scheduler(const SchedulerOptions& opt)
{
    return BatchSchedulerPtr(new BatchScheduler(opt));
}

} // namespace moe
} // namespace ncnn
