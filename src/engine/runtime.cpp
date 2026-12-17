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
#include "session_private.h"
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
#include "ncnn/moe/compat.h"
#include "storage/expertcache.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

#define NCNN_MOE_RUNTIME_ERROR_CAPACITY 160

namespace ncnn {
namespace moe {

// compiled model state owned by Model
class ModelPrivate
{
public:
    ModelPrivate()
    {
        error_message[0] = '\0';
    }

    void set_error(const char* message) const;

    std::shared_ptr<const CompiledModel> compiled;
    mutable char error_message[NCNN_MOE_RUNTIME_ERROR_CAPACITY];
};

// adapter registry, hardware info, and error buffer owned by Runtime
class RuntimePrivate
{
public:
    RuntimePrivate()
    {
        error_message[0] = '\0';
    }

    void set_error(const char* message);

    std::vector<ModelAdapter*> adapters;
    RuntimeInfo runtime_info;
    char error_message[NCNN_MOE_RUNTIME_ERROR_CAPACITY];
};

static void copy_runtime_error(char* dst, size_t capacity, const char* message)
{
    if (!dst || capacity == 0)
        return;
    if (!message)
    {
        dst[0] = '\0';
        return;
    }
    size_t len = std::strlen(message);
    if (len >= capacity)
        len = capacity - 1;
    std::memcpy(dst, message, len);
    dst[len] = '\0';
}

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

void ModelPrivate::set_error(const char* message) const
{
    copy_runtime_error(error_message, sizeof(error_message), message);
}

void RuntimePrivate::set_error(const char* message)
{
    copy_runtime_error(error_message, sizeof(error_message), message);
}

Model::Model()
    : d(new ModelPrivate)
{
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
    {
        d->compiled.reset();
        d->error_message[0] = '\0';
    }
}

const char* Model::last_error() const
{
    return d ? d->error_message : "";
}

const MoeModelDescriptor& Model::descriptor() const
{
    static const MoeModelDescriptor empty_descriptor;
    return (!empty()) ? d->compiled->descriptor : empty_descriptor;
}

HybridMode Model::hybrid_mode() const
{
    return (!empty()) ? d->compiled->opt.hybrid_mode : HybridMode::CpuOnly;
}

uint32_t Model::vulkan_device_index() const
{
    return (!empty()) ? d->compiled->opt.vulkan_device_index : 0;
}

const std::vector<uint32_t>& Model::vulkan_device_indices() const
{
    static const std::vector<uint32_t> empty_indices;
    return (!empty()) ? d->compiled->opt.vulkan_device_indices : empty_indices;
}

const std::vector<int32_t>& Model::stop_tokens() const
{
    static const std::vector<int32_t> empty_tokens;
    return (!empty() && d->compiled->tokenizer) ? d->compiled->tokenizer->stop_tokens() : empty_tokens;
}

bool Model::plain_chat() const
{
    return !empty() && d->compiled->tokenizer && d->compiled->tokenizer->plain_chat();
}

VisionTokens Model::vision_tokens() const
{
    if (empty() || !d->compiled->tokenizer)
        return VisionTokens();
    return VisionTokens(d->compiled->tokenizer->vision_start_token(),
                        d->compiled->tokenizer->vision_token_count());
}

const MmInfo& Model::mm_info() const
{
    static const MmInfo empty_info;
    return (!empty()) ? d->compiled->descriptor.mm_info : empty_info;
}

int Model::encode_text(const char* text, size_t text_len, std::vector<int32_t>* out_tokens) const
{
    if (!out_tokens || (!text && text_len > 0))
    {
        if (d)
            d->set_error("invalid encode_text arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    out_tokens->clear();
    if (empty() || !d->compiled->tokenizer)
    {
        if (d)
            d->set_error("native text requires supported tokenizer assets in the model directory");
        return NCNN_MOE_ERR_UNSUPPORTED;
    }
    try
    {
        *out_tokens = d->compiled->tokenizer->encode(StringView(text ? text : "", text_len));
        d->error_message[0] = '\0';
        return NCNN_MOE_OK;
    }
    catch (const std::invalid_argument& error)
    {
        d->set_error(error.what());
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    catch (const std::exception& error)
    {
        d->set_error(error.what());
        return NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        d->set_error("encode_text failed");
        return NCNN_MOE_ERR_INTERNAL;
    }
}

int Model::encode_chat(const char* messages,
                       size_t messages_len,
                       std::vector<int32_t>* out_tokens,
                       bool enable_thinking,
                       const char* reasoning_effort,
                       bool preserve_thinking) const
{
    if (!out_tokens || (!messages && messages_len > 0))
    {
        if (d)
            d->set_error("invalid encode_chat arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    out_tokens->clear();
    if (empty() || !d->compiled->tokenizer)
    {
        if (d)
            d->set_error("native text requires supported tokenizer assets in the model directory");
        return NCNN_MOE_ERR_UNSUPPORTED;
    }
    try
    {
        const StringView effort = reasoning_effort ? StringView(reasoning_effort) : StringView();
        *out_tokens = d->compiled->tokenizer->encode_chat(StringView(messages ? messages : "", messages_len),
                                                          enable_thinking,
                                                          effort,
                                                          preserve_thinking);
        d->error_message[0] = '\0';
        return NCNN_MOE_OK;
    }
    catch (const std::invalid_argument& error)
    {
        d->set_error(error.what());
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    catch (const std::exception& error)
    {
        d->set_error(error.what());
        return NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        d->set_error("encode_chat failed");
        return NCNN_MOE_ERR_INTERNAL;
    }
}

int Model::decode_token(int32_t token_id, std::string* pending, std::string* out_text, bool final) const
{
    if (!pending || !out_text)
    {
        if (d)
            d->set_error("pending and out_text cannot be null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    out_text->clear();
    if (empty() || !d->compiled->tokenizer)
    {
        if (d)
            d->set_error("native text requires supported tokenizer assets in the model directory");
        return NCNN_MOE_ERR_UNSUPPORTED;
    }
    if (token_id < -1 || (token_id == -1 && !final)
        || (token_id >= 0 && static_cast<uint32_t>(token_id) >= d->compiled->descriptor.vocabulary_size))
    {
        d->set_error("token ID is outside the model vocabulary");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    try
    {
        *out_text = d->compiled->tokenizer->decode(token_id, *pending, final);
        d->error_message[0] = '\0';
        return NCNN_MOE_OK;
    }
    catch (const std::exception& error)
    {
        d->set_error(error.what());
        return NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        d->set_error("decode_token failed");
        return NCNN_MOE_ERR_INTERNAL;
    }
}

int Model::encode_bmp(const uint8_t* bmp_data, size_t bmp_size, VisOut* out) const
{
    if (!out || (!bmp_data && bmp_size > 0))
    {
        if (d)
            d->set_error("invalid encode_bmp arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (empty() || !d->compiled->mm)
    {
        if (d)
            d->set_error("model does not enable multimodal encoding");
        return NCNN_MOE_ERR_UNSUPPORTED;
    }
    Result<VisOut> ret = d->compiled->mm->enc_bmp(Span<const uint8_t>(bmp_data, bmp_size));
    if (!ret)
    {
        d->set_error(ret.error().message.c_str());
        return map_error_code(ret.error().code);
    }
    *out = std::move(ret).value();
    d->error_message[0] = '\0';
    return NCNN_MOE_OK;
}

int Model::encode_bmp_frames(const uint8_t* const* frames, const size_t* frame_sizes, size_t frame_count, VisOut* out) const
{
    if (!out || (frame_count > 0 && (!frames || !frame_sizes)))
    {
        if (d)
            d->set_error("invalid encode_bmp_frames arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (empty() || !d->compiled->mm)
    {
        if (d)
            d->set_error("model does not enable multimodal encoding");
        return NCNN_MOE_ERR_UNSUPPORTED;
    }
    std::vector<Span<const uint8_t>> spans(frame_count);
    for (size_t i = 0; i < frame_count; ++i)
    {
        if (!frames[i] && frame_sizes[i] > 0)
        {
            d->set_error("frame pointer cannot be null");
            return NCNN_MOE_ERR_INVALID_ARG;
        }
        spans[i] = Span<const uint8_t>(frames[i], frame_sizes[i]);
    }
    Result<VisOut> ret = d->compiled->mm->enc_bmp_frames(spans);
    if (!ret)
    {
        d->set_error(ret.error().message.c_str());
        return map_error_code(ret.error().code);
    }
    *out = std::move(ret).value();
    d->error_message[0] = '\0';
    return NCNN_MOE_OK;
}

int Model::decode_bmp(const int32_t* codes, size_t code_count, uint32_t h, uint32_t w, std::vector<uint8_t>* out_bmp) const
{
    if (!out_bmp || (!codes && code_count > 0))
    {
        if (d)
            d->set_error("invalid decode_bmp arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (empty() || !d->compiled->mm)
    {
        if (d)
            d->set_error("model does not enable multimodal decoding");
        return NCNN_MOE_ERR_UNSUPPORTED;
    }
    Result<std::vector<uint8_t>> ret = d->compiled->mm->dec_bmp(Span<const int32_t>(codes, code_count), h, w);
    if (!ret)
    {
        d->set_error(ret.error().message.c_str());
        return map_error_code(ret.error().code);
    }
    *out_bmp = std::move(ret).value();
    d->error_message[0] = '\0';
    return NCNN_MOE_OK;
}

int Model::encode_wav(const uint8_t* wav_data, size_t wav_size, AudOut* out) const
{
    if (!out || (!wav_data && wav_size > 0))
    {
        if (d)
            d->set_error("invalid encode_wav arguments");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    if (empty() || !d->compiled->mm)
    {
        if (d)
            d->set_error("model does not enable audio encoding");
        return NCNN_MOE_ERR_UNSUPPORTED;
    }
    Result<AudOut> ret = d->compiled->mm->enc_wav(Span<const uint8_t>(wav_data, wav_size));
    if (!ret)
    {
        d->set_error(ret.error().message.c_str());
        return map_error_code(ret.error().code);
    }
    *out = std::move(ret).value();
    d->error_message[0] = '\0';
    return NCNN_MOE_OK;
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
        d->runtime_info.flags |= RuntimeVulkanMultiDevice;
#endif
    register_adapter(new GptOssModelAdapter());
    register_adapter(new DeepSeekV4ModelAdapter());
    register_adapter(new Gemma4ModelAdapter());
    register_adapter(new Qwen3Adapter());
    register_adapter(new Qwen3_5MoeModelAdapter());
    register_adapter(new Qwen4ExpModelAdapter());
    register_adapter(new PhiMoeModelAdapter());
    register_adapter(new LingModelAdapter());
    register_adapter(new NemotronHModelAdapter());
}

Runtime::~Runtime()
{
    clear();
    delete d;
}

void Runtime::clear()
{
    if (!d)
        return;
    for (size_t i = 0; i < d->adapters.size(); ++i)
        delete d->adapters[i];
    d->adapters.clear();
    d->error_message[0] = '\0';
}

const RuntimeInfo& Runtime::info() const
{
    return d->runtime_info;
}

void Runtime::register_adapter(ModelAdapter* adapter)
{
    if (adapter)
        d->adapters.push_back(adapter);
}

int Runtime::load_model(const char* model_path, Model* out_model, const LoadOption& opt)
{
    if (!model_path || !*model_path || !out_model)
    {
        d->set_error("model path and output model cannot be null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    out_model->clear();
    std::shared_ptr<CompiledModel> compiled_model(new CompiledModel());
    ModelLoader loader(d->runtime_info, d->adapters, opt, *compiled_model);
    Result<void> ret = loader.load(FilePath(model_path));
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
    if (!out_session->d->try_acquire_busy())
    {
        d->set_error("session is busy");
        return NCNN_MOE_ERR_BUSY;
    }
    int status = NCNN_MOE_OK;
    try
    {
        out_session->d->init(model->d->compiled, opt);
        d->error_message[0] = '\0';
    }
    catch (const std::exception& error)
    {
        d->set_error(error.what());
        status = NCNN_MOE_ERR_INTERNAL;
    }
    catch (...)
    {
        d->set_error("session initialization failed");
        status = NCNN_MOE_ERR_INTERNAL;
    }
    out_session->d->release_busy();
    return status;
}

int Runtime::create_scheduler(BatchScheduler* out_scheduler, const SchedulerOptions& opt)
{
    if (!out_scheduler)
    {
        d->set_error("output scheduler cannot be null");
        return NCNN_MOE_ERR_INVALID_ARG;
    }
    const int status = out_scheduler->init(opt);
    if (status != NCNN_MOE_OK)
    {
        d->set_error("failed to initialize batch scheduler");
        return status;
    }
    d->error_message[0] = '\0';
    return NCNN_MOE_OK;
}

const char* Runtime::last_error() const
{
    return d ? d->error_message : "";
}

} // namespace moe
} // namespace ncnn
