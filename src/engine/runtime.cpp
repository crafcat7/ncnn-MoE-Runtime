#include "ncnn/moe/runtime.h"

#include "backends/capabilities.h"
#include "backends/vulkan/vulkan.h"
#include "cpu.h"
#include "expertbackend.h"
#include "graph/compiledmodel.h"
#include "kernels/float8.h"
#include "kernels/mxfp4.h"
#include "kernels/ops.h"
#include "modelloader.h"
#include "models/modeladapter_deepseekv4.h"
#include "models/modeladapter_gemma4.h"
#include "models/modeladapter_gptoss.h"
#include "models/modeladapter_ling.h"
#include "models/modeladapter_nemotronh.h"
#include "models/modeladapter_phimoe.h"
#include "models/modeladapter_qwen3.h"
#include "models/modeladapter_qwen3_5.h"
#include "models/modeladapter_qwen4exp.h"
#include "models/tokenizer.h"
#include "multimodal/mm.h"
#include "storage/expertcache.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

// Fixed buffer capacity for runtime diagnostic messages.
#define NCNN_MOE_RUNTIME_ERROR_CAPACITY 160

namespace ncnn {
namespace moe {

// Stores compiled model ownership behind Model::d.
class ModelPrivate
{
public:
    std::shared_ptr<const CompiledModel> compiled;
};

// Stores adapter registry, probed hardware info, and last error behind Runtime::d.
class RuntimePrivate
{
public:
    RuntimePrivate()
    {
        error_message[0] = '\0';
    }

    void set_error(const char* message);

    std::vector<std::shared_ptr<ModelAdapter>> adapters;
    RuntimeInfo runtime_info;
    char error_message[NCNN_MOE_RUNTIME_ERROR_CAPACITY];
};

static int map_error_code(ErrorCode code)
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

void RuntimePrivate::set_error(const char* message)
{
    if (!message)
    {
        error_message[0] = '\0';
        return;
    }
    size_t len = std::strlen(message);
    if (len >= sizeof(error_message))
        len = sizeof(error_message) - 1;
    std::memcpy(error_message, message, len);
    error_message[len] = '\0';
}

Model::Model()
    : d(new ModelPrivate)
{
}

Model::Model(std::shared_ptr<const CompiledModel> _compiled)
    : d(new ModelPrivate)
{
    d->compiled = std::move(_compiled);
}

Model::~Model()
{
    clear();
    delete d;
}

bool Model::empty() const
{
    return !d || !d->compiled;
}

void Model::clear()
{
    if (d)
        d->compiled.reset();
}

int Model::encode_text(const char* text, size_t text_len, std::vector<int32_t>* out_tokens) const
{
    if (!out_tokens || (!text && text_len > 0))
        return NCNN_MOE_ERR_INVALID_ARG;
    out_tokens->clear();
    if (empty() || !d->compiled->tokenizer)
        return NCNN_MOE_ERR_UNSUPPORTED;
    try
    {
        *out_tokens = d->compiled->tokenizer->encode(std::string_view(text ? text : "", text_len));
        return NCNN_MOE_OK;
    }
    catch (const std::invalid_argument&)
    {
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    catch (...)
    {
        return NCNN_MOE_ERR_INTERNAL;
    }
}

const MoeModelDescriptor& Model::descriptor() const noexcept
{
    static const MoeModelDescriptor empty_descriptor;
    return (!empty()) ? d->compiled->descriptor : empty_descriptor;
}

HybridMode Model::hybrid_mode() const noexcept
{
    return (!empty()) ? d->compiled->opt.hybrid_mode : HybridMode::CpuOnly;
}

uint32_t Model::vulkan_device_index() const noexcept
{
    return (!empty()) ? d->compiled->opt.vulkan_device_index : 0;
}

const std::vector<uint32_t>& Model::vulkan_device_indices() const noexcept
{
    static const std::vector<uint32_t> empty_indices;
    return (!empty()) ? d->compiled->opt.vulkan_device_indices : empty_indices;
}

Result<std::vector<int32_t>> Model::encode(std::string_view messages,
                                           bool enable_thinking,
                                           std::string_view reasoning_effort,
                                           bool preserve_thinking) const
{
    if (empty() || !d->compiled->tokenizer)
        return Error{ErrorCode::UnsupportedModel, "native text requires supported tokenizer assets in the model directory"};
    try
    {
        return d->compiled->tokenizer->encode_chat(messages, enable_thinking, reasoning_effort, preserve_thinking);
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
    if (empty() || !d->compiled->tokenizer)
        return Error{ErrorCode::UnsupportedModel, "native text requires supported tokenizer assets in the model directory"};
    try
    {
        return d->compiled->tokenizer->encode(text);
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
    if (empty() || !d->compiled->tokenizer)
        return Error{ErrorCode::UnsupportedModel, "native text requires supported tokenizer assets in the model directory"};
    if (token_id < -1 || (token_id == -1 && !final)
        || (token_id >= 0 && static_cast<uint32_t>(token_id) >= d->compiled->descriptor.vocabulary_size))
        return Error{ErrorCode::InvalidArgument, "token ID is outside the model vocabulary"};
    try
    {
        return d->compiled->tokenizer->decode(token_id, pending, final);
    }
    catch (const std::exception& error)
    {
        return Error{ErrorCode::InternalError, error.what()};
    }
}

const std::vector<int32_t>& Model::stop_tokens() const noexcept
{
    static const std::vector<int32_t> empty_tokens;
    return (!empty() && d->compiled->tokenizer) ? d->compiled->tokenizer->stop_tokens() : empty_tokens;
}

bool Model::plain_chat() const noexcept
{
    return !empty() && d->compiled->tokenizer && d->compiled->tokenizer->plain_chat();
}

VisionTokens Model::vision_tokens() const noexcept
{
    if (empty() || !d->compiled->tokenizer)
        return {};
    return {d->compiled->tokenizer->vision_start_token(), d->compiled->tokenizer->vision_token_count()};
}

const MmInfo& Model::mm_info() const noexcept
{
    static const MmInfo empty_info;
    return (!empty()) ? d->compiled->descriptor.mm_info : empty_info;
}

Result<VisOut> Model::encode_bmp(std::span<const uint8_t> bmp) const
{
    if (empty() || !d->compiled->mm)
        return Error{ErrorCode::UnsupportedModel, "model does not enable multimodal encoding"};
    return d->compiled->mm->enc_bmp(bmp);
}

Result<VisOut> Model::encode_bmp_frames(std::span<const std::span<const uint8_t>> bmps) const
{
    if (empty() || !d->compiled->mm)
        return Error{ErrorCode::UnsupportedModel, "model does not enable multimodal encoding"};
    return d->compiled->mm->enc_bmp_frames(bmps);
}

Result<std::vector<uint8_t>> Model::decode_bmp(std::span<const int32_t> codes, uint32_t h, uint32_t w) const
{
    if (empty() || !d->compiled->mm)
        return Error{ErrorCode::UnsupportedModel, "model does not enable multimodal decoding"};
    return d->compiled->mm->dec_bmp(codes, h, w);
}

Result<AudOut> Model::encode_wav(std::span<const uint8_t> wav) const
{
    if (empty() || !d->compiled->mm)
        return Error{ErrorCode::UnsupportedModel, "model does not enable audio encoding"};
    return d->compiled->mm->enc_wav(wav);
}

const CompiledModel& model_compiled(const Model& model) noexcept
{
    return *model.d->compiled;
}

Runtime::Runtime()
    : d(new RuntimePrivate)
{
    d->runtime_info.physical_memory_size = physical_memory_size();
    d->runtime_info.available_memory_size = available_memory_size();
    d->runtime_info.cpu_count = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t physical_cpu_count = get_physical_cpu_count();
    d->runtime_info.physical_cpu_count = physical_cpu_count == 0 ? d->runtime_info.cpu_count : physical_cpu_count;
    const BackendCapabilities backend_caps = query_backend_capabilities();
    d->runtime_info.cpu_isa_flags = backend_caps.cpu.detected_isa_flags;
    d->runtime_info.cpu_linear_num_threads = cpu_linear_num_threads();
    d->runtime_info.float8_linear_row_group_size = float8_linear_row_group_size(OptimizationDefaultFlags);
    d->runtime_info.mxfp4_decode_row_pair_group_size = backend_caps.cpu.mxfp4_decode_pair_group;
    const MxFp4KernelKind kernel = backend_caps.cpu.mxfp4_kind;
    if (kernel == MxFp4KernelKind::ArmNeon)
        d->runtime_info.flags |= RuntimeMxfp4Neon;
    else if (kernel == MxFp4KernelKind::ArmSve2)
        d->runtime_info.flags |= RuntimeMxfp4Sve2;
    if (kernel == MxFp4KernelKind::X86Avx2)
        d->runtime_info.flags |= RuntimeMxfp4Avx2;
    if (kernel == MxFp4KernelKind::X86Avx512)
        d->runtime_info.flags |= RuntimeMxfp4Avx512;
#if defined(_OPENMP)
    d->runtime_info.flags |= RuntimeOpenmp;
    d->runtime_info.num_threads = static_cast<uint32_t>(std::max(1, omp_get_max_threads()));
#endif
#if defined(NCNN_MOE_WITH_VULKAN) && NCNN_MOE_WITH_VULKAN
    d->runtime_info.gpu_infos = get_gpu_infos();
    if (!d->runtime_info.gpu_infos.empty())
    {
        d->runtime_info.flags |= RuntimeVulkan | RuntimeVulkanCpu | RuntimeVulkanAttention | RuntimeVulkanVictim
                                 | RuntimeVulkanDoubleBuffer | RuntimeMxfp4Vulkan;
        const uint32_t default_gpu_index = get_default_gpu_index();
        if (default_gpu_index < d->runtime_info.gpu_infos.size())
            d->runtime_info.default_gpu_index = default_gpu_index;
    }
    if (d->runtime_info.gpu_infos.size() > 1)
    {
        d->runtime_info.flags |= RuntimeVulkanMultiDevice;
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

Runtime::~Runtime()
{
    clear();
    delete d;
}

void Runtime::clear()
{
    if (d)
    {
        d->adapters.clear();
        d->error_message[0] = '\0';
    }
}

const RuntimeInfo& Runtime::info() const noexcept
{
    return d->runtime_info;
}

void Runtime::register_adapter(std::shared_ptr<ModelAdapter> adapter)
{
    if (adapter)
        d->adapters.push_back(std::move(adapter));
}

int Runtime::load_model(const char* model_path, Model* out_model, const LoadOption& opt)
{
    if (!model_path || !*model_path || !out_model)
    {
        d->set_error("model path and output model cannot be null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    out_model->clear();
    auto compiled_model = std::make_shared<CompiledModel>();
    ModelLoader loader(d->runtime_info, d->adapters, opt, *compiled_model);
    auto ret = loader.load(std::filesystem::path(model_path));
    if (!ret)
    {
        d->set_error(ret.error().message.c_str());
        return map_error_code(ret.error().code);
    }
    out_model->d->compiled = std::move(compiled_model);
    d->error_message[0] = '\0';
    return NCNN_MOE_OK;
}

int Runtime::synchronize_model_caches(const Model* model)
{
    if (!model || model->empty())
    {
        d->set_error("model cannot be null or empty");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    const CompiledModel& compiled = model_compiled(*model);
    if (compiled.expert_cache)
        compiled.expert_cache->wait_for_background_work();
    if (compiled.expert_backend)
        compiled.expert_backend->wait_for_background_work();
    d->error_message[0] = '\0';
    return NCNN_MOE_OK;
}

int Runtime::create_session(const Model* model, Session* out_session, const SessionOptions& opt)
{
    if (!model || model->empty() || !out_session)
    {
        d->set_error("model and output session cannot be null or empty");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    out_session->init_compiled(model->d->compiled, opt);
    d->error_message[0] = '\0';
    return NCNN_MOE_OK;
}

const char* Runtime::last_error() const
{
    return d ? d->error_message : "";
}

Result<ModelPtr> Runtime::load_model(const std::filesystem::path& model_path, const Option& opt)
{
    auto compiled_model = std::make_shared<CompiledModel>();
    ModelLoader loader(d->runtime_info, d->adapters, opt, *compiled_model);
    auto ret = loader.load(model_path);
    if (!ret)
        return ret.error();

    return ModelPtr(new Model(std::move(compiled_model)));
}

Result<void> Runtime::synchronize_model_caches(const ModelPtr& model)
{
    if (!model || model->empty())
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
    if (!model || model->empty())
        return Error{ErrorCode::InvalidArgument, "model cannot be null"};
    return SessionPtr(new Session(model->d->compiled, opt));
}

Result<BatchSchedulerPtr> Runtime::create_scheduler(const SchedulerOptions& opt)
{
    return BatchSchedulerPtr(new BatchScheduler(opt));
}

} // namespace moe
} // namespace ncnn
