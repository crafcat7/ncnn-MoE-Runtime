#include "modelloader.h"

#include "backends/vulkan/expert/backend.h"
#include "backends/vulkan/net/memory.h"
#include "backends/vulkan/net/model.h"
#include "backends/vulkan/vulkan.h"
#include "cpu.h"
#include "expert.h"
#include "expertbackend.h"
#include "graph/compiler.h"
#include "graph/memoryplan.h"
#include "graphresources.h"
#include "kernels/mxfp4.h"
#include "kernels/qnk.h"
#include "models/ggufmodel.h"
#include "models/modeladapter.h"
#include "models/safetensors.h"
#include "models/tokenizer.h"
#include "multimodal/mm.h"
#include "ncnn/moe/compat.h"
#include "storage/expertcache.h"
#include "storage/expertcache_victim.h"
#include "storage/expertresidency.h"
#include "storage/mappedfile.h"

#include <algorithm>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <set>
#include <sstream>
#include <utility>

namespace ncnn {
namespace moe {

static bool support_cpu_packed_weights(const MoeModelDescriptor& descriptor,
                                       const Option& opt) noexcept
{
    for (const LayerDescriptor& layer : descriptor.layers)
    {
        if (layer.moe.expert_count == 0)
            continue;
        const DType dtype = layer.moe.expert_weight_dtype;
        if (is_qnk_dtype(dtype))
            return true;
        if (dtype == DType::MxFp4
            && has_flag(opt.optimization_flags,
                        OptimizationCpuMxfp4Q8)
            && mxfp4_q8_ready())
        {
            return true;
        }
    }
    return false;
}

static Result<std::string> read_text_file(const FilePath& path)
{
    std::ifstream stream = fs_open_ifstream(path, std::ios::binary);
    if (!stream)
        return Error{ErrorCode::IoError, "cannot open manifest: " + path.string()};

    std::ostringstream contents;
    contents << stream.rdbuf();
    if (!stream.good() && !stream.eof())
        return Error{ErrorCode::IoError, "cannot read manifest: " + path.string()};
    return contents.str();
}

static Result<std::vector<uint64_t>> distribute_gpu_cache_size(uint64_t total_size,
                                                               uint64_t expert_pair_size,
                                                               const std::vector<uint32_t>& device_indices,
                                                               const std::vector<GpuInfo>& gpu_infos,
                                                               StringView cache_name)
{
    if (total_size == 0)
        return std::vector<uint64_t>();
    if (device_indices.empty())
    {
        return Error{ErrorCode::InvalidArgument, std::string(cache_name) + " requires at least one active Vulkan device"};
    }
    if (expert_pair_size == 0 || device_indices.size() > total_size / expert_pair_size)
    {
        return Error{ErrorCode::InvalidArgument, std::string(cache_name) + " cannot hold one Expert pair per active Vulkan device"};
    }

    uint64_t total_score = 0;
    for (uint32_t device_index : device_indices)
    {
        const uint64_t score = std::max(1u, gpu_infos[device_index].rough_score);
        if (total_score > std::numeric_limits<uint64_t>::max() - score)
            return Error{ErrorCode::InvalidArgument, "Vulkan device score sum overflows"};
        total_score += score;
    }

    std::vector<uint64_t> sizes(device_indices.size());
    const uint64_t minimum_size = expert_pair_size * device_indices.size();
    const uint64_t remaining_size = total_size - minimum_size;
    uint64_t assigned_size = 0;
    for (size_t i = 0; i < device_indices.size(); ++i)
    {
        const uint64_t score = std::max(1u, gpu_infos[device_indices[i]].rough_score);
        const uint64_t extra_size = i + 1 == device_indices.size()
                                        ? remaining_size - assigned_size
                                        : remaining_size / total_score * score + remaining_size % total_score * score / total_score;
        sizes[i] = expert_pair_size + extra_size;
        assigned_size += extra_size;
    }
    return sizes;
}

ModelLoader::ModelLoader(const RuntimeInfo& _info,
                         const std::vector<ModelAdapter*>& _adapters,
                         const Option& _opt,
                         CompiledModel& _model)
    : info(_info),
      adapters(_adapters),
      opt(_opt),
      model(_model)
{
}

Result<void> ModelLoader::validate_option()
{
    if (opt.hybrid_mode != HybridMode::CpuOnly
        && opt.hybrid_mode != HybridMode::HybridExperts
        && opt.hybrid_mode != HybridMode::GpuOnly
        && opt.hybrid_mode != HybridMode::Auto)
        return Error{ErrorCode::InvalidArgument, "invalid HybridMode"};
    if (opt.hybrid_mode == HybridMode::GpuOnly
        && has_flag(opt.flags, OptionDisableGpuExpertExecution))
    {
        return Error{ErrorCode::InvalidArgument, "GPU-only mode cannot disable Vulkan expert execution"};
    }
    if (opt.hybrid_mode == HybridMode::GpuOnly && opt.expert_host_layers != 0)
    {
        return Error{ErrorCode::InvalidArgument,
                     "expert_host_layers places routed Experts on the host, which GPU-only mode cannot express; "
                     "use the hybrid or CPU backend"};
    }
    if (opt.expert_io_mode != ExpertIoMode::Auto
        && opt.expert_io_mode != ExpertIoMode::Mmap
        && opt.expert_io_mode != ExpertIoMode::Direct
        && opt.expert_io_mode != ExpertIoMode::Buffered)
        return Error{ErrorCode::InvalidArgument, "invalid ExpertIoMode"};
    if (opt.num_concurrent_sessions == 0 || opt.num_concurrent_sessions > 1024)
        return Error{ErrorCode::InvalidArgument, "num_concurrent_sessions must be between 1 and 1024"};
    if (opt.expert_memory_mode != ExpertMemoryMode::Auto
        && opt.expert_memory_mode != ExpertMemoryMode::Eager
        && opt.expert_memory_mode != ExpertMemoryMode::OnDemand)
    {
        return Error{ErrorCode::InvalidArgument, "expert memory mode is invalid"};
    }
    if (opt.host_memory_budget != 0 && info.physical_memory_size != 0
        && opt.host_memory_budget > info.physical_memory_size)
    {
        return Error{ErrorCode::InvalidArgument, "host memory budget exceeds detected physical memory"};
    }
    if (opt.expert_gpu_cache_size > std::numeric_limits<uint64_t>::max() - opt.expert_gpu_victim_cache_size)
        return Error{ErrorCode::InvalidArgument, "the combined Expert GPU cache capacity overflows"};
    if (has_flag(opt.flags, OptionDisableGpuExpertExecution)
        && (opt.expert_gpu_cache_size != 0 || opt.expert_gpu_victim_cache_size != 0))
    {
        return Error{ErrorCode::InvalidArgument, "GPU Expert execution cannot be disabled while an Expert GPU cache is configured"};
    }

    return {};
}

Result<void> ModelLoader::resolve_gpu_devices()
{
    const bool support_vulkan = has_flag(info.flags, RuntimeVulkanCpu);
    if (uses_vulkan(opt.hybrid_mode) && !support_vulkan)
        return Error{ErrorCode::UnsupportedModel, "Vulkan modes require a Vulkan device and Vulkan-enabled ncnn"};

    if (!opt.vulkan_device_indices.empty())
    {
        if (opt.vulkan_device_index != automatic_vulkan_device_index && opt.vulkan_device_index != opt.vulkan_device_indices.front())
            return Error{ErrorCode::InvalidArgument, "vulkan_device_index must match the first explicit Vulkan device"};
    }
    else
    {
        uint32_t device_index = opt.vulkan_device_index;
        if (device_index == automatic_vulkan_device_index && !info.gpu_infos.empty())
            device_index = info.default_gpu_index;
        if (device_index != automatic_vulkan_device_index)
            opt.vulkan_device_indices.push_back(device_index);
    }

    std::set<uint32_t> unique_indices;
    for (uint32_t device_index : opt.vulkan_device_indices)
    {
        if (device_index >= info.gpu_infos.size())
            return Error{ErrorCode::InvalidArgument, "a Vulkan device index is out of range"};
        if (!unique_indices.insert(device_index).second)
            return Error{ErrorCode::InvalidArgument, "Vulkan device indices must be unique"};
    }

    if (!opt.vulkan_device_indices.empty())
        opt.vulkan_device_index = opt.vulkan_device_indices.front();

    auto_hybrid_mode = (opt.hybrid_mode == HybridMode::Auto);
    if (auto_hybrid_mode)
    {
        const bool use_vulkan = support_vulkan && opt.vulkan_device_index != automatic_vulkan_device_index && info.gpu_infos[opt.vulkan_device_index].type != VulkanDeviceType::Cpu;
        opt.hybrid_mode = use_vulkan ? HybridMode::HybridExperts : HybridMode::CpuOnly;
    }

    if (opt.hybrid_mode != HybridMode::CpuOnly)
    {
        if (opt.hybrid_mode == HybridMode::GpuOnly && opt.vulkan_device_indices.empty())
            return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires at least one usable Vulkan GPU"};
        for (uint32_t device_index : opt.vulkan_device_indices)
        {
            if (info.gpu_infos[device_index].type == VulkanDeviceType::Cpu)
                return Error{ErrorCode::UnsupportedModel, "Vulkan CPU devices cannot participate in heterogeneous placement"};
        }
    }

    return {};
}

Result<void> ModelLoader::load_package(const FilePath& model_path)
{
    if (model_path.empty())
        return Error{ErrorCode::InvalidArgument, "model path cannot be empty"};

    FilePath resolved_model_path;
    if (!fs_absolute(model_path, &resolved_model_path) || resolved_model_path.empty())
        return Error{ErrorCode::IoError, "cannot resolve model path: " + model_path.string()};

    FilePath root = resolved_model_path;
    FilePath manifest_path;
    const bool model_directory = fs_is_directory(resolved_model_path);
    if (model_directory)
        manifest_path = resolved_model_path / "config.json";
    else
    {
        manifest_path = resolved_model_path;
        root = resolved_model_path.parent_path();
    }

    const bool gguf = has_gguf_source(resolved_model_path);
    if (model_directory && !gguf && !fs_is_regular_file(manifest_path))
    {
        return Error{ErrorCode::InvalidArgument,
                     "no config.json or GGUF model files found directly in model directory: " + resolved_model_path.string()
                         + "; subdirectories are not searched; select the directory containing model files or a GGUF file"};
    }
    auto manifest_json = [&]() -> Result<std::string> {
        if (!gguf)
            return read_text_file(manifest_path);
        auto archive = GgufArchive::open(resolved_model_path);
        if (!archive)
            return archive.error();
        return gguf_model_manifest(archive.value());
    }();
    if (!manifest_json)
        return manifest_json.error();

    auto model_type = read_manifest_string(manifest_json.value(), "model_type");
    if (!model_type)
        return model_type.error();

    package = ModelPackage();
    package.root = root;
    package.manifest.model_type = std::move(model_type).value();
    package.manifest.raw_json = std::move(manifest_json).value();
    package.flags = 0;
    if (gguf)
        package.weights_path = resolved_model_path;

    for (size_t i = 0; i < adapters.size(); ++i)
    {
        ModelAdapter* candidate = adapters[i];
        if (candidate && candidate->can_load(package.manifest))
        {
            adapter = candidate;
            break;
        }
    }
    if (!adapter)
        return Error{ErrorCode::UnsupportedModel, "no adapter registered for model_type: " + package.manifest.model_type};

    auto parsed = adapter->parse_model(package);
    if (!parsed)
        return parsed.error();
    descriptor = std::move(parsed).value();

    auto valid = validate_model_descriptor(descriptor);
    if (!valid)
        return valid.error();

    return {};
}

Result<WeightMapping> ModelLoader::load_weights()
{
    if (opt.expert_host_layers > descriptor.layers.size())
        return Error{ErrorCode::InvalidArgument, "expert_host_layers exceeds the model layer count"};
    const bool reserve_cpu_packed_weights = has_flag(opt.optimization_flags, OptimizationCpuPackedWeights);
    // ModelLoader sets weights_path only for GGUF, which always takes the native-weight path.
    bool use_native_weights = !package.weights_path.empty();
    if (!use_native_weights)
    {
        auto archive = SafetensorsArchive::open(package.root, package.manifest.raw_json);
        if (archive)
        {
            const bool needs_cache = opt.expert_memory_mode == ExpertMemoryMode::OnDemand || opt.expert_cache_size != 0;
            if (needs_cache && descriptor.expert_count != 0
                && (std::any_of(descriptor.layers.begin(), descriptor.layers.end(), [](const LayerDescriptor& layer) {
                        return layer.moe.expert_count != 0 && layer.moe.expert_weight_dtype == DType::Int4;
                    })
                    || archive.value().has_int4_experts()))
            {
                return Error{ErrorCode::UnsupportedModel,
                             "on-demand expert storage requires an explicitly file-backed Expert encoding"};
            }
            use_native_weights = archive.value().has_native_quantized_tensors()
                                 || (!reserve_cpu_packed_weights && archive.value().has_float8_tensors());
        }
    }

    if (reserve_cpu_packed_weights
        && std::any_of(descriptor.layers.begin(), descriptor.layers.end(), [](const LayerDescriptor& layer) {
               return layer.dense.enabled()
                      && (is_qnk_dtype(layer.dense.gate_weight_dtype)
                          || is_qnk_dtype(layer.dense.up_weight_dtype)
                          || is_qnk_dtype(layer.dense.down_weight_dtype));
           }))
    {
        return Error{
            ErrorCode::UnsupportedModel,
            "dense Qn_K FFNs require OptimizationCpuPackedWeights to be clear; CPU packed weights are supported for routed Experts only"};
    }
    if (reserve_cpu_packed_weights && !support_cpu_packed_weights(descriptor, opt))
    {
        return Error{
            ErrorCode::UnsupportedModel,
            "CPU packed weights are unavailable for this model or CPU"};
    }
    if (use_native_weights && reserve_cpu_packed_weights)
        return Error{ErrorCode::UnsupportedModel, "native imported weights require OptimizationCpuPackedWeights to be clear"};

    // Every adapter supplies the same canonical storage inventory before any
    // resource decision. Deferred ranges avoid loading the Expert working set.
    const uint32_t old_flags = package.flags;
    package.flags |= ModelPackageDeferMxfp4Experts;
    auto mapped = adapter->map_weights(package, descriptor);
    package.flags = old_flags;
    if (!mapped)
        return mapped.error();
    WeightMapping& weights = mapped.value();
    normalize_expert_storage(descriptor, weights);

    const bool use_vulkan_compute = uses_vulkan(opt.hybrid_mode);
    const bool vulkan = use_vulkan_compute && has_flag(info.flags, RuntimeVulkan);
    auto planned = plan_model_memory(descriptor,
                                     opt,
                                     info.physical_memory_size,
                                     vulkan,
                                     available_memory_size(),
                                     reserve_cpu_packed_weights ? nullptr : &weights,
                                     use_vulkan_compute && has_flag(info.flags, RuntimeVulkanAttention));
    if (!planned)
        return planned.error();
    auto& plan = model.memory_plan;
    plan = std::move(planned).value();

    // Limit explicit caches to the payload left on the GPU.
    if (plan.expert_host_layers && !plan.expert_gpu_layers)
    {
        opt.expert_gpu_cache_size = 0;
        opt.expert_gpu_victim_cache_size = 0;
    }
    else if (plan.estimated_gpu_expert_size && plan.expert_pair_size)
    {
        const uint64_t payload = plan.estimated_gpu_expert_size;
        const uint64_t capacity = payload - payload % plan.expert_pair_size;
        opt.expert_gpu_victim_cache_size = std::min(opt.expert_gpu_victim_cache_size, capacity);
        opt.expert_gpu_cache_size = std::min(opt.expert_gpu_cache_size, capacity - opt.expert_gpu_victim_cache_size);
    }

    const bool on_demand = plan.selected_mode == ExpertMemoryMode::OnDemand;
    const bool file_backed = on_demand && std::all_of(descriptor.layers.begin(), descriptor.layers.end(), [](const LayerDescriptor& layer) {
                                 return !layer.moe.expert_count || has_flag(layer.moe.flags, MoeDescriptorFileBackedExperts);
                             });
    const uint64_t requested = opt.expert_gpu_cache_size + opt.expert_gpu_victim_cache_size;
    use_auto_gpu_cache = !requested && file_backed && plan.expert_gpu_layers;
    if (requested && !vulkan)
        return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache requires Vulkan mixed execution"};
    if (requested && (on_demand || opt.expert_gpu_victim_cache_size))
    {
        const bool quantized = std::any_of(weights.begin(), weights.end(), [](const WeightMapping::value_type& item) {
            return (item.second.dtype == DType::Int4 || is_qnk_dtype(item.second.dtype))
                   && item.first.find(".experts.") != std::string::npos;
        });
        const bool dense = std::any_of(descriptor.layers.begin(), descriptor.layers.end(), [](const LayerDescriptor& layer) {
            return layer.dense.enabled();
        });
        if (quantized && opt.expert_gpu_victim_cache_size)
            return Error{ErrorCode::UnsupportedModel, "the Expert GPU victim cache requires MXFP4 Expert weights"};
        if (dense && !on_demand && opt.expert_gpu_victim_cache_size)
            return Error{ErrorCode::UnsupportedModel, "the Expert GPU victim cache requires file-backed Expert weights"};
        if (on_demand && !quantized && !dense)
        {
            if (!file_backed)
                return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache requires file-backed MXFP4 or BF16 Expert weights"};
            if (!has_flag(info.flags, RuntimeVulkanVictim))
                return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache requires Vulkan mixed execution"};
            if (requested < plan.expert_pair_size)
                return Error{ErrorCode::InvalidArgument, "the Expert GPU cache cannot hold one Expert pair"};
        }
    }

    if (on_demand)
        return mapped;

    // Eager Qn_K weights can use the mapped checkpoint blocks directly.
    // Other deferred formats need the adapter's eager mapping.
    bool remap = false;
    for (auto& entry : weights)
    {
        TensorData& tensor = entry.second;
        const auto& storage = tensor.mxfp4_file_storage;
        if (!storage)
            continue;
        if (!is_qnk_dtype(tensor.dtype))
        {
            remap = true;
            break;
        }
        auto primary = MappedFileRange::open(storage->blocks_path, storage->blocks_offset, storage->blocks_size);
        if (!primary)
        {
            remap = true;
            break;
        }
        if (storage->secondary_blocks_path.empty())
        {
            if (package.weights_path.empty())
                primary.value()->prefault();
            tensor.mapped_data = primary.value()->share_data();
            tensor.mapped_size = storage->blocks_size;
        }
        else
        {
            auto secondary = MappedFileRange::open(storage->secondary_blocks_path, storage->secondary_blocks_offset,
                                                   storage->secondary_blocks_size);
            if (!secondary
                || storage->secondary_blocks_size > std::numeric_limits<size_t>::max()
                || storage->blocks_size > std::numeric_limits<size_t>::max() - storage->secondary_blocks_size)
            {
                remap = true;
                break;
            }
            tensor.quantized_data.resize(static_cast<size_t>(storage->blocks_size + storage->secondary_blocks_size));
            std::copy_n(primary.value()->data(), static_cast<size_t>(storage->blocks_size), tensor.quantized_data.data());
            std::copy_n(secondary.value()->data(), static_cast<size_t>(storage->secondary_blocks_size),
                        tensor.quantized_data.data() + static_cast<size_t>(storage->blocks_size));
        }
        tensor.mxfp4_file_storage.reset();
    }
    if (!remap)
        return mapped;

    weights.clear();
    return adapter->map_weights(package, descriptor);
}

Result<void> ModelLoader::compile_model(WeightMapping&& weights)
{
    // Capability selection consumes these options during compilation, before
    // any host/device Expert cache is constructed.
    model.opt.flags = opt.flags;
    model.opt.expert_io_mode = opt.expert_io_mode;
    model.opt.expert_host_layers = opt.expert_host_layers;
    auto& plan = model.memory_plan;
    const bool use_vulkan_compute = uses_vulkan(opt.hybrid_mode);
    const bool use_file_backed_experts = plan.selected_mode == ExpertMemoryMode::OnDemand;
    const GpuInfo* gpu_info = nullptr;
    if (opt.vulkan_device_index != automatic_vulkan_device_index)
        gpu_info = &info.gpu_infos[opt.vulkan_device_index];

    CompilerOption compiler_opt;
    compiler_opt.flags = 0;
    if (use_vulkan_compute)
        compiler_opt.vulkan_runtime = create_vulkan_runtime();
    compiler_opt.device_index = opt.vulkan_device_index;
    compiler_opt.num_concurrent_sessions = opt.num_concurrent_sessions;
    compiler_opt.gpu_expert_cache_reserve = opt.expert_gpu_cache_size + opt.expert_gpu_victim_cache_size;
    compiler_opt.gpu_heap_budget = gpu_info ? gpu_info->heap_budget : 0;

    auto cache_reserves = distribute_gpu_cache_size(compiler_opt.gpu_expert_cache_reserve,
                                                    std::max<uint64_t>(1, plan.expert_pair_size),
                                                    opt.vulkan_device_indices,
                                                    info.gpu_infos,
                                                    "the combined Expert GPU cache");
    if (!cache_reserves)
        return cache_reserves.error();
    compiler_opt.gpu_expert_cache_reserves = std::move(cache_reserves).value();
    // Placement keeps a separate budget for every device, including live
    // allocations which predate this model.
    std::vector<GpuInfo> live_infos;
#if defined(NCNN_MOE_WITH_VULKAN) && NCNN_MOE_WITH_VULKAN
    if (use_vulkan_compute)
        live_infos = get_gpu_infos();
#endif
    for (uint32_t device_index : opt.vulkan_device_indices)
    {
        const GpuInfo& gpu = device_index < live_infos.size() ? live_infos[device_index] : info.gpu_infos[device_index];
        compiler_opt.gpu_resources.push_back({device_index, gpu.heap_budget, gpu.heap_usage});
    }

    compiler_opt.optimization_flags = opt.optimization_flags;
    compiler_opt.device_indices = opt.vulkan_device_indices;
    compiler_opt.device_scores.reserve(opt.vulkan_device_indices.size());
    for (uint32_t device_index : opt.vulkan_device_indices)
    {
        compiler_opt.device_scores.push_back(std::max(1u, info.gpu_infos[device_index].rough_score));
    }
    if (has_flag(info.flags, RuntimeCpu))
        compiler_opt.flags |= BackendCpuExecution;
    if (use_vulkan_compute && has_flag(info.flags, RuntimeVulkan))
        compiler_opt.flags |= BackendVulkanDense;
    if (use_vulkan_compute
        && has_flag(info.flags, RuntimeVulkanAttention)
        && has_flag(opt.optimization_flags, OptimizationVulkanAttention))
    {
        compiler_opt.flags |= BackendVulkanAttention;
    }
    if (use_vulkan_compute && !has_flag(opt.flags, OptionDisableGpuExpertExecution))
    {
        compiler_opt.flags |= BackendVulkanExperts;
    }
    if (has_flag(info.flags, RuntimeMxfp4Cpu))
        compiler_opt.flags |= BackendMxfp4CpuKernel;
    if (use_file_backed_experts)
        compiler_opt.flags |= BackendFileBackedExperts;

    auto ret = compile_model_validated(std::move(descriptor),
                                       std::move(weights),
                                       model,
                                       opt.hybrid_mode,
                                       compiler_opt);
    if (!ret)
        return ret.error();

    return finalize_model_memory_plan(plan, opt, model.released_dense_host_size);
}

uint32_t ModelLoader::resolve_expert_io_threads() const
{
    if (opt.num_expert_io_threads != 0)
    {
        return std::min(opt.num_expert_io_threads,
                        resolve_cpu_thread_budget(opt.num_expert_io_threads).num_io_threads);
    }

    uint32_t max_active_experts = 1;
    for (const Net* graph : {&model.net, &model.speculative.net})
        for (const auto& layer : graph->layer_plans)
            max_active_experts = std::max(max_active_experts, layer.moe.top_k);

    const uint32_t max_io_threads = max_active_experts > std::numeric_limits<uint32_t>::max() / 2
                                        ? std::numeric_limits<uint32_t>::max()
                                        : max_active_experts * 2;
    return std::min(max_io_threads, resolve_cpu_thread_budget().num_io_threads);
}

#if NCNN_MOE_WITH_VULKAN
Result<void> ModelLoader::configure_gpu_cache(std::shared_ptr<ExpertVictimCache>& victim_cache)
{
    const auto& plan = model.memory_plan;
    const bool on_demand = plan.selected_mode == ExpertMemoryMode::OnDemand;
    const bool automatic = on_demand ? use_auto_gpu_cache : !opt.expert_gpu_cache_size;
    if (!automatic && !opt.expert_gpu_cache_size && !opt.expert_gpu_victim_cache_size)
        return {};

    std::vector<uint32_t> devices;
    std::vector<GpuExpertSize> sizes;
    uint64_t entry = 0;
    uint64_t min_dense = UINT64_MAX;
    for (uint32_t device : model.opt.vulkan_device_indices)
    {
        auto size = gpu_expert_size(model, device);
        if (size.payload == UINT64_MAX)
            return Error{ErrorCode::InvalidArgument, "Expert GPU storage size overflows"};
        if (!size.entry && !on_demand)
            continue;
        // Deferred weights may only expose their file-side estimate.
        if (!size.entry)
        {
            size.entry = plan.expert_pair_size;
            size.payload = plan.estimated_gpu_expert_size ? plan.estimated_gpu_expert_size : UINT64_MAX;
        }
        devices.push_back(device);
        sizes.push_back(size);
        entry = std::max(entry, size.entry);
        min_dense = std::min(min_dense, size.min_dense);
    }
    if (devices.empty())
    {
        if (!automatic)
            return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache has no eligible Experts"};
        return {};
    }
    if (on_demand)
        entry = plan.expert_pair_size;
    else if (!model.descriptor.expert_count && min_dense != UINT64_MAX)
    {
        entry = min_dense;
        if (!automatic && opt.expert_gpu_cache_size / devices.size() < entry)
            return Error{ErrorCode::InvalidArgument, "the Expert GPU cache cannot hold one complete GPU FFN allocation"};
    }

    // Automatic sizing needs a heap sample after persistent uploads.
    const auto live = get_gpu_infos();
    const bool current = live.size() == info.gpu_infos.size();
    if (!current && model.gated_residual_chain)
        return Error{ErrorCode::UnsupportedModel, "gated residual execution requires a live Vulkan heap budget"};
    if (!current && automatic)
        return {};
    const auto& gpus = current ? live : info.gpu_infos;
    for (uint32_t device : devices)
        if (device >= gpus.size())
            return Error{ErrorCode::InvalidArgument, "the Expert GPU cache references an unavailable Vulkan device"};

    auto cache_sizes = distribute_gpu_cache_size(opt.expert_gpu_cache_size, entry, devices, gpus, "the executable Expert GPU cache");
    if (!cache_sizes)
        return cache_sizes.error();
    auto victim_sizes = distribute_gpu_cache_size(opt.expert_gpu_victim_cache_size, entry, devices, gpus, "the Expert GPU victim cache");
    if (!victim_sizes)
        return victim_sizes.error();

    const bool use_victim = opt.expert_gpu_victim_cache_size && !has_flag(opt.flags, OptionDisableGpuVictimExecution);
    std::vector<std::shared_ptr<ExpertVictimCache>> shards;
    std::vector<std::shared_ptr<ExpertBackend>> backends;
    uint64_t total = 0;
    for (size_t i = 0; i < devices.size(); ++i)
    {
        const uint32_t device = devices[i];
        const auto& gpu = gpus[device];
        const GpuResourceSnapshot heap{device, gpu.heap_budget, gpu.heap_usage};
        const auto resource = std::find_if(plan.gpu_devices.begin(), plan.gpu_devices.end(), [device](const GpuResourcePlan& item) {
            return item.initial.device_index == device;
        });
        if (resource == plan.gpu_devices.end())
            return Error{ErrorCode::InternalError, "Expert GPU device is missing from the resource plan"};
        const uint64_t capacity = resource->cache_capacity(heap);
        const uint64_t victim = victim_sizes.value().empty() ? 0 : victim_sizes.value()[i];
        uint64_t cache = cache_sizes.value().empty() ? 0 : cache_sizes.value()[i];
        if (automatic)
            cache = gpu_cache_target(capacity, sizes[i].entry, sizes[i].payload, resource->expert_cache_reserve);
        if (victim > capacity || cache > capacity - victim)
            return Error{ErrorCode::InvalidArgument, "Expert GPU caches exceed the remaining budget on device " + std::to_string(device)
                                                         + " (cache=" + std::to_string(cache) + ", victim=" + std::to_string(victim)
                                                         + ", available=" + std::to_string(capacity) + ")"};
        if (victim)
        {
            auto shard = create_vulkan_victim_cache(victim, device, model.vulkan_runtime, opt.optimization_flags, victim);
            if (!shard)
                return Error{ErrorCode::UnsupportedModel, "cannot create an Expert GPU victim-cache shard"};
            shards.push_back(std::move(shard));
        }
        if (!cache && !use_victim)
            continue;
        if (!on_demand)
            cache = std::min(cache, sizes[i].payload);
        if (cache > UINT64_MAX - total)
            return Error{ErrorCode::InvalidArgument, "Expert GPU cache size overflows"};
        auto backend = create_vulkan_expert_backend(cache, device, use_victim ? shards.back() : nullptr,
                                                    model.vulkan_runtime, opt.optimization_flags, gpu_cache_limit(cache, capacity - victim));
        if (!backend)
        {
            if (automatic && !on_demand)
                continue;
            return Error{ErrorCode::UnsupportedModel, "cannot create a Vulkan Expert backend"};
        }
        devices[backends.size()] = device;
        backends.push_back(std::move(backend));
        total += cache;
    }

    if (!shards.empty())
    {
        victim_cache = create_sharded_victim_cache(std::move(shards));
        if (!victim_cache)
            return Error{ErrorCode::UnsupportedModel, "cannot create the sharded Expert GPU victim cache"};
    }
    if (backends.empty())
        return {};

    devices.resize(backends.size());
    if (use_victim)
        model.expert_backend = create_key_sharded(std::move(backends), std::move(devices));
    else
    {
        std::vector<uint32_t> groups;
        groups.reserve(model.net.layer_plans.size() + model.speculative.net.layer_plans.size());
        for (const Net* graph : {&model.net, &model.speculative.net})
            for (const auto& layer : graph->layer_plans)
                groups.push_back(layer.vulkan_device_index);

        model.expert_backend = create_multi_device(std::move(backends), std::move(devices), std::move(groups));
    }
    if (!model.expert_backend)
        return Error{ErrorCode::UnsupportedModel, "cannot create the Vulkan Expert backend"};
    model.opt.expert_gpu_cache_size = total;
    return {};
}
#endif

Result<void> ModelLoader::configure_expert_cache()
{
    model.opt.expert_gpu_cache_size = 0;
    model.opt.expert_gpu_victim_cache_size = opt.expert_gpu_victim_cache_size;
    std::shared_ptr<ExpertVictimCache> victim_cache;
#if NCNN_MOE_WITH_VULKAN
    if (uses_vulkan(model.opt.hybrid_mode) && !has_flag(opt.flags, OptionDisableGpuExpertExecution))
    {
        auto ret = configure_gpu_cache(victim_cache);
        if (!ret)
            return ret.error();
    }
#endif
    if (model.memory_plan.selected_mode != ExpertMemoryMode::OnDemand)
        return {};

    // Mapped BF16 weights can bypass buffered reads. Deferred FP32 blocks
    // still need conversion before execution.
    const auto has_deferred_f32_bf16 = [&](const Net& graph) {
        return std::any_of(graph.layer_plans.begin(), graph.layer_plans.end(), [&](const CompiledLayerPlan& layer) {
            return std::any_of(layer.moe.experts.begin(), layer.moe.experts.end(), [&](const ExpertPlan& expert) {
                const TensorHandle primary = ffn_cache_primary_weight(expert);
                return (primary != invalid_tensor_handle && is_deferred_f32_bf16(model.weights.at(primary)))
                       || (expert.down_weight != invalid_tensor_handle && is_deferred_f32_bf16(model.weights.at(expert.down_weight)));
            });
        });
    };
    if (model.opt.expert_io_mode == ExpertIoMode::Auto
        && std::all_of(model.descriptor.layers.begin(), model.descriptor.layers.end(), [](const LayerDescriptor& layer) {
               return layer.moe.expert_count == 0
                      || (layer.moe.expert_weight_dtype == DType::BFloat16
                          && has_flag(layer.moe.flags, MoeDescriptorFileBackedExperts));
           })
        && !has_deferred_f32_bf16(model.net) && !has_deferred_f32_bf16(model.speculative.net))
    {
        model.opt.expert_io_mode = ExpertIoMode::Mmap;
    }

    const uint32_t num_io_threads = resolve_expert_io_threads();
    model.opt.num_expert_io_threads = num_io_threads;

    const size_t group_count = model.net.layer_plans.size() + model.speculative.net.layer_plans.size();
    if (group_count > std::numeric_limits<uint32_t>::max())
        return Error{ErrorCode::InvalidModel, "the total Expert residency-group count overflows"};

    uint32_t cache_flags = 0;
    if (has_flag(opt.flags, OptionForwardAwareCache))
        cache_flags |= ExpertCacheForwardAwareEviction;
    if (has_flag(opt.flags, OptionRouterPrediction))
        cache_flags |= ExpertCacheAllowSpeculativeEviction;
    if (has_flag(opt.flags, OptionCrossExpertReadCoalescing))
        cache_flags |= ExpertCacheCrossExpertReadCoalescing;

    const bool coordinate_gpu_caches = model.expert_backend || victim_cache;
    model.expert_cache = std::make_shared<ExpertCache>(model.memory_plan.expert_cache_size,
                                                       num_io_threads,
                                                       std::move(victim_cache),
                                                       model.opt.expert_io_mode,
                                                       cache_flags,
                                                       static_cast<uint32_t>(group_count),
                                                       has_flag(model.opt.optimization_flags, OptimizationCpuPackedWeights));
    if (coordinate_gpu_caches)
    {
        auto residency = std::make_shared<ExpertResidencyCoordinator>();
        model.expert_cache->set_residency_coordinator(residency);
        if (model.expert_backend)
            model.expert_backend->set_residency_coordinator(std::move(residency));
    }
    return {};
}

Result<void> ModelLoader::load(const FilePath& model_path)
{
    auto ret = validate_option();
    if (!ret)
        return ret.error();
    ret = resolve_gpu_devices();
    if (!ret)
        return ret.error();

    ret = load_package(model_path);
    if (!ret)
        return ret.error();

    // File payload estimates can be smaller than the aligned Vulkan banks.
    // Keep the user's quota for admission against the actual allocation sizes.
    const uint64_t bank_budget = opt.expert_gpu_cache_size;
    auto weights = load_weights();
    if (!weights)
        return weights.error();

    ret = compile_model(std::move(weights).value());
    if (!ret)
        return ret.error();

    // An explicit victim cache needs the streaming backend. Gated residual
    // layers also keep it as a fallback before admitting optional banks.
    if (opt.expert_host_layers != 0 || opt.expert_gpu_victim_cache_size != 0 || model.gated_residual_chain)
    {
        ret = prepare_graph(model, default_prefill_rows);
    }
    else
    {
        ret = prepare_expert_banks(model, default_prefill_rows, bank_budget);
    }
    if (!ret)
        return ret.error();

    if (model.gpu_expert_banks.empty())
    {
        // A dense segment only pays off when the resident Expert bank chain
        // owns the whole graph. Without it, keep the ordinary dense node path
        // instead of materializing the device hidden at that layer.
        for (size_t index = 0; index < model.gpu_segments.size()
                               && index < model.net.layer_plans.size();
             ++index)
            if (model.net.layer_plans[index].dense_ffn.down_weight != invalid_tensor_handle)
                model.gpu_segments[index].reset();
    }
    const bool partial_banks = model.resident_bank_layers != 0
                               && model.resident_bank_layers < model.net.layer_plans.size();
    const bool streaming = model.gpu_expert_banks.empty() || partial_banks;
    if (streaming)
    {
        // A resident prefix and its streaming tail share one explicit quota.
        if (partial_banks && bank_budget)
        {
            if (model.gpu_expert_bank_size >= bank_budget)
                return Error{ErrorCode::InvalidArgument, "resident Expert banks leave no budget for the streaming tail"};
            opt.expert_gpu_cache_size = bank_budget - model.gpu_expert_bank_size;
        }
        ret = configure_expert_cache();
        if (!ret)
            return ret.error();
    }

    bool experts_ready = !streaming || model.expert_backend;
    if (!experts_ready)
    {
        const bool host_only = opt.expert_host_layers && !model.memory_plan.expert_gpu_layers;
        if (!host_only && std::any_of(model.net.layers.begin(), model.net.layers.end(), [](const Layer& node) {
                return node.kind == LayerKind::ExpertGroup && node.backend == ExecutionBackend::Vulkan;
            }))
            return Error{ErrorCode::UnsupportedModel, "GPU Expert placement requires an executable device cache; CPU retry is disabled"};

        experts_ready = !model.descriptor.expert_count
                        && std::none_of(model.net.layer_plans.begin(), model.net.layer_plans.end(), [](const CompiledLayerPlan& layer) {
                               return layer.dense_ffn.use_gpu_cache;
                           });
        if (model.opt.hybrid_mode == HybridMode::GpuOnly && !experts_ready)
            return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires a Vulkan expert backend"};

        // Hybrid execution can combine host Expert outputs on the GPU.
        if (model.gated_residual_chain && model.gpu_expert_banks.empty() && model.opt.hybrid_mode != HybridMode::HybridExperts)
            return Error{ErrorCode::UnsupportedModel, "continuous gated residual Vulkan execution requires an executable GPU Expert cache within the remaining memory budget"};
    }

    if (model.gated_residual_chain && opt.expert_host_layers == 0)
    {
        ret = prepare_expert_banks(model, default_prefill_rows, opt.expert_gpu_cache_size);
        if (!ret)
            return ret.error();
        experts_ready = experts_ready || !model.gpu_expert_banks.empty();
    }

    if (auto_hybrid_mode)
        finalize_auto_hybrid_mode(experts_ready);

    auto tokenizer = std::make_shared<Tokenizer>();
    if (tokenizer->load((package.weights_path.empty() ? package.root : package.weights_path).string(), model.descriptor.vocabulary_size))
        model.tokenizer = std::move(tokenizer);

    if (model.tokenizer && model.descriptor.mm_cfg && model.descriptor.mm_cfg->enabled())
    {
        auto resolve_special = [&](const char* piece) -> int32_t {
            const std::vector<int32_t> ids = model.tokenizer->encode(piece);
            return ids.size() == 1 ? ids[0] : -1;
        };
        auto resolve_if_unset = [&](int32_t& dst, std::initializer_list<const char*> candidates) {
            if (dst >= 0)
                return;
            for (const char* c : candidates)
            {
                const int32_t id = resolve_special(c);
                if (id >= 0)
                {
                    dst = id;
                    return;
                }
            }
        };
        MmCfg mm = *model.descriptor.mm_cfg;
        if (mm.disc_count == 0 && model.tokenizer->vision_token_count() != 0)
        {
            mm.disc_start = static_cast<uint32_t>(std::max<int32_t>(0, model.tokenizer->vision_start_token()));
            mm.disc_count = model.tokenizer->vision_token_count();
        }
        if (mm.vis_mode != VisMode::None)
        {
            resolve_if_unset(mm.vis_start, {"<|vision_start|>", "<|image>", "<|vis_start|>"});
            resolve_if_unset(mm.vis_end, {"<|vision_end|>", "<image|>", "<|vis_end|>"});
            resolve_if_unset(mm.img_tok, {"<|image_pad|>", "<|image|>", "<image>"});
            resolve_if_unset(mm.vid_tok, {"<|video_pad|>"});
            resolve_if_unset(mm.vis_row, {"<|vis_sep|>"});
        }
        if ((mm.in_mods & MmModAudio) != 0)
        {
            resolve_if_unset(mm.aud_start, {"<|audio>"});
            resolve_if_unset(mm.aud_end, {"<audio|>"});
            resolve_if_unset(mm.aud_tok, {"<|audio|>"});
        }
        model.descriptor.mm_info = mm.to_info();
        model.descriptor.mm_cfg = std::make_shared<MmCfg>(std::move(mm));
    }

    if (model.descriptor.mm_cfg && model.descriptor.mm_cfg->enabled())
    {
        const FilePath mm_root = package.root.empty() ? package.weights_path.parent_path() : package.root;
        model.mm = std::make_shared<MmEngine>(*model.descriptor.mm_cfg, mm_root, model.opt.optimization_flags);
    }

    return {};
}

static bool is_gpu_compute_node(LayerKind kind) noexcept
{
    return kind == LayerKind::Attention || kind == LayerKind::DenseFfn || kind == LayerKind::ExpertGroup || kind == LayerKind::SharedExpertGroup || kind == LayerKind::LmHead;
}

void ModelLoader::finalize_auto_hybrid_mode(bool experts_ready) noexcept
{
    bool has_vulkan = false;
    bool all_compute_vulkan = true;
    Net* graphs[2] = {&model.net, &model.speculative.net};
    for (const Net* graph : graphs)
    {
        for (const Layer& node : graph->layers)
        {
            if (node.backend == ExecutionBackend::Vulkan)
                has_vulkan = true;
            if (is_gpu_compute_node(node.kind) && node.backend != ExecutionBackend::Vulkan)
                all_compute_vulkan = false;
        }
    }

    if (!has_vulkan)
    {
        model.opt.hybrid_mode = HybridMode::CpuOnly;
        model.opt.vulkan_device_indices.clear();
        model.opt.vulkan_device_index = automatic_vulkan_device_index;
        return;
    }

    model.opt.hybrid_mode = HybridMode::HybridExperts;
    if (!all_compute_vulkan || !experts_ready || model.opt.expert_host_layers
        || has_flag(model.opt.flags, OptionDisableGpuExpertExecution))
        return;

    // Keep CPU fallback for BF16 models whose routed weights exceed the cache.
    if (model.gpu_expert_banks.empty() && model.expert_backend
        && model.descriptor.expert_count && model.opt.expert_gpu_cache_size)
    {
        uint64_t total = 0;
        bool bf16 = true;
        for (const auto& layer : model.net.layer_plans)
        {
            for (const auto& expert : layer.moe.experts)
            {
                const TensorHandle gate = ffn_gate_weight(expert);
                if (gate == invalid_tensor_handle || expert.down_weight == invalid_tensor_handle)
                    continue;
                if (model.weights.at(gate).dtype != DType::BFloat16 || model.weights.at(expert.down_weight).dtype != DType::BFloat16)
                {
                    bf16 = false;
                    break;
                }
                total = saturating_add_u64(total, expert.weight_size);
            }
            if (!bf16) break;
        }
        if (bf16 && total > model.opt.expert_gpu_cache_size)
            return;
    }

    model.opt.hybrid_mode = HybridMode::GpuOnly;
    for (Net* graph : graphs)
    {
        for (Layer& node : graph->layers)
        {
            if (is_gpu_compute_node(node.kind))
                node.backend_mask = ExecutionBackendVulkan;
            if (node.kind == LayerKind::ExpertGroup)
                node.flags &= ~LayerCpuPrefetch;
        }
    }
}

} // namespace moe
} // namespace ncnn
