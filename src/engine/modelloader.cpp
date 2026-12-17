#include "kernels/bfloat16.h"
#include "kernels/qnk.h"

#include <array>
#include "modelloader.h"

#include "cpu.h"
#include "expertbackend.h"
#include "expert.h"
#include "graphresources.h"
#include "graph/compiler.h"
#include "kernels/mxfp4.h"
#include "models/modeladapter.h"
#include "models/safetensors.h"
#include "models/tokenizer.h"
#include "models/ggufmodel.h"
#include "multimodal/mm.h"
#include "storage/expertcache.h"
#include "storage/expertresidency.h"
#include "storage/expertcache_victim.h"
#include "storage/mappedfile.h"
#include "graph/memoryplan.h"
#include "backends/vulkan/vulkan.h"
#include "backends/vulkan/net/model.h"
#include "backends/vulkan/expert/backend.h"
#include "ncnn/moe/compat.h"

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
    std::vector<uint64_t> sizes(device_indices.size(), 0);
    if (total_size == 0)
        return sizes;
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

static GpuResourcePlan cache_resource_plan(const CompiledModel& model, const GpuInfo& gpu)
{
    const auto found = std::find_if(model.memory_plan.gpu_devices.begin(), model.memory_plan.gpu_devices.end(),
                                    [&](const GpuResourcePlan& plan) { return plan.initial.device_index == gpu.device_index; });
    if (found != model.memory_plan.gpu_devices.end())
        return *found;
    auto plan = make_gpu_resource_plan({gpu.device_index, gpu.heap_budget, gpu.heap_usage},
                                       model.opt.num_concurrent_sessions);
    const uint64_t pending = vulkan_pending_reserve(model, gpu.device_index);
    const uint64_t sessions = plan.num_concurrent_sessions;
    plan.admitted.workspace_size = pending / sessions + (pending % sessions != 0);
    return plan;
}

static uint64_t available_gpu_cache_size(const CompiledModel& model, const GpuInfo& gpu,
                                         uint64_t minimum_entry_size,
                                         uint64_t total_size = std::numeric_limits<uint64_t>::max())
{
    return gpu_resource_cache_capacity(cache_resource_plan(model, gpu),
                                       {gpu.device_index, gpu.heap_budget, gpu.heap_usage},
                                       minimum_entry_size, total_size);
}

static std::vector<uint64_t> get_auto_gpu_cache_sizes(uint64_t expert_pair_size,
                                                      const std::vector<uint32_t>& device_indices,
                                                      const std::vector<GpuInfo>& gpu_infos,
                                                      const CompiledModel& model)
{
    std::vector<uint64_t> sizes(device_indices.size(), 0);
    if (expert_pair_size == 0 || device_indices.empty())
        return sizes;
    for (size_t i = 0; i < device_indices.size(); ++i)
    {
        if (device_indices[i] >= gpu_infos.size())
            return {};
        const uint64_t available = available_gpu_cache_size(model, gpu_infos[device_indices[i]], expert_pair_size);
        const uint64_t headroom = available >= UINT64_C(1024) * 1024 * 1024
                                      ? UINT64_C(256) * 1024 * 1024
                                      : (available >= UINT64_C(512) * 1024 * 1024
                                             ? UINT64_C(128) * 1024 * 1024
                                             : 0);
        if (headroom != 0 && available > expert_pair_size + headroom)
        {
            const uint64_t target = available - headroom;
            sizes[i] = target - target % expert_pair_size;
        }
        else
        {
            sizes[i] = available;
        }
    }
    return sizes;
}

static uint64_t sum_sizes(const std::vector<uint64_t>& sizes) noexcept
{
    uint64_t total = 0;
    for (uint64_t size : sizes)
    {
        if (size > std::numeric_limits<uint64_t>::max() - total)
            return std::numeric_limits<uint64_t>::max();
        total += size;
    }
    return total;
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

Result<void> ModelLoader::plan_memory()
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
    native_weights = std::move(mapped).value();
    normalize_expert_storage(descriptor, *native_weights);
    // Dense projections keep their checkpoint encoding on the device. Every
    // dense Vulkan path prepares
    // its native block payload directly: QnkLinear_vulkan (including the fused
    // QKVGI and QnkExpert chains) runs multi-row prefill through its 4-row Qn_K
    // tile pipeline and one-row decode through the block-quantized stream, and
    // the gated-residual macro chain, shared Experts, hyper-connections and the
    // LM head all create their operator from the stored dtype. Expanding these
    // matrices to BF16 at load time therefore bought a BF16/cooperative-matrix
    // prefill epilogue at the cost of duplicating every dense weight in host
    // RAM at load time and in the persistent GPU budget. Dropping the expansion
    // keeps the device persistent size at the checkpoint's real block size,
    // which is what `--gpu-cache-mb` is budgeted against: on the 40-layer
    // 256-Expert Q4_K_XL Qwen4 model the dense persistent estimate drops by
    // ~2 GiB, so a larger GPU Expert cache no longer trips the gated-residual
    // persistent-weight admission check. A stored input-column permutation is
    // no longer a reason to skip conversion because nothing is converted; the
    // Qn_K shader keeps applying it during the GEMM.
    native_quantized_experts = std::any_of(native_weights->begin(), native_weights->end(), [](const WeightMapping::value_type& item) {
        return item.first.find(".experts.") != std::string::npos
               && (item.second.dtype == DType::Int4 || is_qnk_dtype(item.second.dtype));
    });
    const bool use_vulkan_compute = uses_vulkan(opt.hybrid_mode);
    const bool use_vulkan_dense_host_release = use_vulkan_compute && has_flag(info.flags, RuntimeVulkan);

    const uint64_t available_size = available_memory_size();
    auto planned = plan_model_memory(descriptor,
                                     opt,
                                     info.physical_memory_size,
                                     use_vulkan_dense_host_release,
                                     available_size,
                                     reserve_cpu_packed_weights,
                                     !reserve_cpu_packed_weights && native_weights ? &*native_weights : nullptr,
                                     use_vulkan_compute && has_flag(info.flags, RuntimeVulkanAttention));
    if (!planned)
        return planned.error();
    plan = std::move(planned).value();

    // Static host/GPU Expert placement. Host
    // layers keep pageable file-backed Experts, so they are not part of the
    // device cache working set: both the explicit cache budget and the resident
    // admission only cover the remaining layers.
    if (plan.expert_host_layers != 0 && plan.expert_gpu_layers == 0)
    {
        // Every routed Expert lives on the host: a device cache would reserve
        // heap that no layer can fill.
        opt.expert_gpu_cache_size = 0;
        opt.expert_gpu_victim_cache_size = 0;
    }
    else if (plan.estimated_gpu_expert_size != 0 && plan.expert_pair_size != 0)
    {
        // A device cache can never hold more than the GPU-side Expert payload.
        // Clamp an oversized explicit request instead of reserving device budget
        // the placement cannot consume; this is what lets `--gpu-cache-mb` pair
        // with a partially host-placed model. The per-layer admission still
        // rejects caches which are too small for one active Expert set.
        const uint64_t capacity = plan.estimated_gpu_expert_size / plan.expert_pair_size
                                  * plan.expert_pair_size;
        if (opt.expert_gpu_victim_cache_size > capacity)
            opt.expert_gpu_victim_cache_size = capacity;
        const uint64_t remaining = capacity - std::min(capacity, opt.expert_gpu_victim_cache_size);
        if (opt.expert_gpu_cache_size > remaining)
            opt.expert_gpu_cache_size = remaining;
    }

    const bool use_file_backed_experts = plan.selected_mode == ExpertMemoryMode::OnDemand;
    const bool use_file_backed_mxfp4 = use_file_backed_experts
                                       && std::all_of(descriptor.layers.begin(),
                                                      descriptor.layers.end(),
                                                      [](const LayerDescriptor& layer) {
                                                          return layer.moe.expert_count == 0
                                                                 || layer.moe.expert_weight_dtype == DType::MxFp4;
                                                      });
    const bool native_file_backed_qnk_experts = native_weights
                                                && std::any_of(native_weights->begin(),
                                                               native_weights->end(),
                                                               [](const WeightMapping::value_type& item) {
                                                                   return item.first.find(".experts.") != std::string::npos
                                                                          && is_qnk_dtype(item.second.dtype)
                                                                          && static_cast<bool>(item.second.mxfp4_file_storage);
                                                               });
    const bool has_deferred_bf16 = native_weights
                                   && std::any_of(native_weights->begin(),
                                                  native_weights->end(),
                                                  [](const WeightMapping::value_type& item) {
                                                      return item.first.find(".experts.") != std::string::npos
                                                             && is_deferred_f32_bf16(item.second);
                                                  });
    const bool use_file_backed_qnk = use_file_backed_experts && native_file_backed_qnk_experts;
    const bool use_file_backed_bf16 = use_file_backed_experts && has_deferred_bf16;
    if (plan.selected_mode == ExpertMemoryMode::Eager && native_weights
        && std::any_of(native_weights->begin(), native_weights->end(), [](const WeightMapping::value_type& item) {
               return static_cast<bool>(item.second.mxfp4_file_storage);
           }))
    {
        bool ready = std::all_of(native_weights->begin(), native_weights->end(), [](const WeightMapping::value_type& item) {
            return !item.second.mxfp4_file_storage || is_qnk_dtype(item.second.dtype);
        });
        if (ready)
        {
            for (auto& entry : *native_weights)
            {
                TensorData& tensor = entry.second;
                const auto storage = tensor.mxfp4_file_storage;
                if (!storage)
                    continue;
                auto primary = MappedFileRange::open(storage->blocks_path, storage->blocks_offset, storage->blocks_size);
                if (!primary)
                {
                    ready = false;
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
                        ready = false;
                        break;
                    }
                    tensor.quantized_data.resize(static_cast<size_t>(storage->blocks_size + storage->secondary_blocks_size));
                    std::copy_n(primary.value()->data(), static_cast<size_t>(storage->blocks_size), tensor.quantized_data.data());
                    std::copy_n(secondary.value()->data(), static_cast<size_t>(storage->secondary_blocks_size),
                                tensor.quantized_data.data() + static_cast<size_t>(storage->blocks_size));
                }
                tensor.mxfp4_file_storage.reset();
            }
        }
        if (!ready)
            native_weights.reset();
    }
    const bool support_gpu_cache = use_file_backed_experts
                                   && std::all_of(descriptor.layers.begin(),
                                                  descriptor.layers.end(),
                                                  [](const LayerDescriptor& layer) {
                                                      if (layer.moe.expert_count == 0)
                                                          return true;
                                                      return has_flag(layer.moe.flags, MoeDescriptorFileBackedExperts);
                                                  });
    if (use_file_backed_mxfp4 || use_file_backed_qnk || use_file_backed_bf16)
        package.flags |= ModelPackageDeferMxfp4Experts;

    requested_gpu_cache_size = opt.expert_gpu_cache_size + opt.expert_gpu_victim_cache_size;
    if (native_quantized_experts && opt.expert_gpu_victim_cache_size != 0)
        return Error{ErrorCode::UnsupportedModel, "the Expert GPU victim cache requires MXFP4 Expert weights"};

    // Storage capability enables a cache; each backend still checks the
    // actual Expert dtype, layout, activation and device before execution.
    use_auto_gpu_cache = use_vulkan_compute
                         && !has_flag(opt.flags, OptionDisableGpuExpertExecution)
                         && support_gpu_cache
                         && plan.expert_gpu_layers != 0
                         && requested_gpu_cache_size == 0;
    if (requested_gpu_cache_size == 0)
        return {};
    const bool resident_dense_ffn = std::any_of(descriptor.layers.begin(), descriptor.layers.end(), [](const LayerDescriptor& layer) {
        return layer.dense.enabled();
    });
    if (native_quantized_experts || resident_dense_ffn)
    {
        if (!use_vulkan_compute || !has_flag(info.flags, RuntimeVulkan))
            return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache requires Vulkan mixed execution"};
        if (resident_dense_ffn && !use_file_backed_experts && opt.expert_gpu_victim_cache_size != 0)
            return Error{ErrorCode::UnsupportedModel, "the Expert GPU victim cache requires file-backed Expert weights"};
        return {};
    }
    if (!use_vulkan_compute || !has_flag(info.flags, RuntimeVulkan))
        return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache requires Vulkan mixed execution"};
    if (!use_file_backed_experts)
        return {}; // Resident tensors use the same remaining device budget.
    if (!support_gpu_cache)
        return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache requires file-backed MXFP4 or BF16 Expert weights"};
    if (!use_vulkan_compute || !has_flag(info.flags, RuntimeVulkanVictim))
        return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache requires Vulkan mixed execution"};
    if (requested_gpu_cache_size < plan.expert_pair_size)
        return Error{ErrorCode::InvalidArgument, "the Expert GPU cache cannot hold one Expert pair"};

    return {};
}

Result<void> ModelLoader::compile_model()
{
    // Capability selection consumes these options during compilation, before
    // any host/device Expert cache is constructed.
    model.opt.flags = opt.flags;
    model.opt.expert_io_mode = opt.expert_io_mode;
    // Published before execution so the Expert dispatch can route the first
    // layers to the host-CPU lane without a per-layer graph marker.
    model.opt.expert_host_layers = opt.expert_host_layers;
    const bool use_vulkan_compute = uses_vulkan(opt.hybrid_mode);
    auto weights = native_weights ? Result<WeightMapping>(std::move(*native_weights)) : adapter->map_weights(package, descriptor);
    native_weights.reset();
    if (!weights)
        return weights.error();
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
    compiler_opt.gpu_expert_cache_reserve = requested_gpu_cache_size;
    compiler_opt.gpu_heap_budget = gpu_info ? gpu_info->heap_budget : 0;

    auto cache_reserves = distribute_gpu_cache_size(requested_gpu_cache_size,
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
                                       std::move(weights).value(),
                                       model,
                                       opt.hybrid_mode,
                                       compiler_opt);
    if (!ret)
        return ret.error();

    auto finalized_plan = finalize_model_memory_plan(plan, opt, model.released_dense_host_size);
    if (!finalized_plan)
        return finalized_plan.error();
    plan.gpu_devices = std::move(model.memory_plan.gpu_devices);
    model.memory_plan = plan;
    return {};
}

uint32_t ModelLoader::resolve_expert_io_threads() const
{
    if (opt.num_expert_io_threads != 0)
    {
        return std::min(opt.num_expert_io_threads,
                        resolve_cpu_thread_budget(opt.num_expert_io_threads).num_io_threads);
    }

    uint32_t max_active_experts = 1;
    for (const CompiledLayerPlan& layer : model.net.layer_plans)
        max_active_experts = std::max(max_active_experts, layer.moe.top_k);
    for (const CompiledLayerPlan& layer : model.speculative.net.layer_plans)
        max_active_experts = std::max(max_active_experts, layer.moe.top_k);

    const uint32_t max_io_threads = max_active_experts > std::numeric_limits<uint32_t>::max() / 2
                                        ? std::numeric_limits<uint32_t>::max()
                                        : max_active_experts * 2;
    return std::min(max_io_threads, resolve_cpu_thread_budget().num_io_threads);
}

Result<void> ModelLoader::resolve_gpu_cache_sizes(std::vector<uint64_t>& gpu_cache_sizes,
                                                  std::vector<uint64_t>& gpu_victim_cache_sizes)
{
    const std::vector<uint32_t>& device_indices = model.opt.vulkan_device_indices;
    std::vector<GpuInfo> live_gpu_infos;

#if defined(NCNN_MOE_WITH_VULKAN) && NCNN_MOE_WITH_VULKAN
    if (uses_vulkan(model.opt.hybrid_mode))
    {
        // Dense weights have already been allocated, so use the live budget.
        live_gpu_infos = get_gpu_infos();
    }
#endif
    const bool use_live_gpu_infos = live_gpu_infos.size() == info.gpu_infos.size()
                                    && std::all_of(device_indices.begin(), device_indices.end(),
                                                   [&live_gpu_infos](uint32_t device_index) {
                                                       return device_index < live_gpu_infos.size();
                                                   });
    const std::vector<GpuInfo>& gpu_infos = use_live_gpu_infos ? live_gpu_infos : info.gpu_infos;
    if (model.gated_residual_chain && !use_live_gpu_infos)
        return Error{ErrorCode::UnsupportedModel, "gated residual device execution requires a live Vulkan heap budget for Expert cache admission"};

    // Loading-time free heap predates dense and persistent attention uploads.
    // If the live query is unavailable, leave the automatic cache disabled
    // instead of admitting Experts against stale free-memory information.
    if (use_auto_gpu_cache && use_live_gpu_infos)
    {
        std::vector<uint64_t> sizes = get_auto_gpu_cache_sizes(plan.expert_pair_size,
                                                               device_indices,
                                                               gpu_infos,
                                                               model);
        const uint64_t pair_size = plan.expert_pair_size;
        const bool valid = !sizes.empty()
                           && std::any_of(sizes.begin(),
                                          sizes.end(),
                                          [pair_size](uint64_t size) {
                                              return size >= pair_size;
                                          });
        if (valid)
        {
            // A device cache can only ever hold the GPU-side Expert payload.
            // Host-placed layers are excluded from plan.estimated_gpu_expert_size,
            // so an automatic size derived from free heap must not reserve (or
            // report) capacity that no layer can fill.
            if (plan.estimated_gpu_expert_size != 0)
            {
                const uint64_t entry = std::max<uint64_t>(1, plan.expert_pair_size);
                const uint64_t capacity = plan.estimated_gpu_expert_size / entry * entry;
                for (uint64_t& size : sizes)
                    size = std::min(size, capacity);
            }
            model.opt.expert_gpu_cache_size = sum_sizes(sizes);
            gpu_cache_sizes = std::move(sizes);
        }
    }

    if (gpu_cache_sizes.empty())
    {
        auto sizes = distribute_gpu_cache_size(model.opt.expert_gpu_cache_size,
                                               plan.expert_pair_size,
                                               device_indices,
                                               gpu_infos,
                                               "the executable Expert GPU cache");
        if (!sizes)
            return sizes.error();
        gpu_cache_sizes = std::move(sizes).value();
    }

    auto sizes = distribute_gpu_cache_size(model.opt.expert_gpu_victim_cache_size,
                                           plan.expert_pair_size,
                                           device_indices,
                                           gpu_infos,
                                           "the Expert GPU victim cache");
    if (!sizes)
        return sizes.error();
    gpu_victim_cache_sizes = std::move(sizes).value();

    for (size_t i = 0; i < device_indices.size(); ++i)
    {
        const uint64_t cache_size = gpu_cache_sizes[i];
        const uint64_t victim_size = gpu_victim_cache_sizes[i];
        if (cache_size == 0 && victim_size == 0)
            continue;
        if (cache_size > std::numeric_limits<uint64_t>::max() - victim_size)
            return Error{ErrorCode::InvalidArgument, "the combined per-device Expert GPU cache capacity overflows"};

        const uint64_t heap_budget = gpu_infos[device_indices[i]].heap_budget;
        if (heap_budget == 0 || cache_size + victim_size > heap_budget)
            return Error{ErrorCode::InvalidArgument, "combined per-device Expert GPU caches exceed the Vulkan heap budget"};
        const auto& gpu = gpu_infos[device_indices[i]];
        if (cache_size + victim_size > available_gpu_cache_size(model, gpu, 1))
            return Error{ErrorCode::InvalidArgument, "combined Expert GPU caches leave insufficient memory for Vulkan attention state and workspace"};
    }

    return {};
}

Result<std::shared_ptr<ExpertVictimCache>> ModelLoader::create_expert_victim_cache(const std::vector<uint64_t>& gpu_victim_cache_sizes,
                                                                                   std::vector<std::shared_ptr<ExpertVictimCache>>& victim_caches)
{
    if (model.opt.expert_gpu_victim_cache_size == 0)
        return std::shared_ptr<ExpertVictimCache>();

    const std::vector<uint32_t>& device_indices = model.opt.vulkan_device_indices;
    victim_caches.reserve(device_indices.size());
    for (size_t i = 0; i < device_indices.size(); ++i)
    {
        auto shard = create_vulkan_victim_cache(gpu_victim_cache_sizes[i],
                                                device_indices[i],
                                                model.vulkan_runtime,
                                                model.opt.optimization_flags,
                                                gpu_victim_cache_sizes[i]);
        if (!shard)
            return Error{ErrorCode::UnsupportedModel, "cannot create an Expert GPU victim-cache shard"};
        victim_caches.push_back(std::move(shard));
    }

    std::shared_ptr<ExpertVictimCache> victim_cache = create_sharded_victim_cache(victim_caches);
    if (!victim_cache)
        return Error{ErrorCode::UnsupportedModel, "cannot create the sharded Expert GPU victim cache"};

    return victim_cache;
}

Result<void> ModelLoader::create_expert_backend(const std::vector<uint64_t>& gpu_cache_sizes,
                                                const std::vector<std::shared_ptr<ExpertVictimCache>>& victim_caches)
{
    const bool use_victim_source = !has_flag(opt.flags, OptionDisableGpuVictimExecution)
                                   && !victim_caches.empty();
    if (model.opt.expert_gpu_cache_size == 0 && !use_victim_source)
        return {};

    const std::vector<uint32_t>& device_indices = model.opt.vulkan_device_indices;
    std::vector<std::shared_ptr<ExpertBackend>> backends;
    std::vector<uint32_t> cache_devices;
    backends.reserve(device_indices.size());
    for (size_t i = 0; i < device_indices.size(); ++i)
    {
        if (gpu_cache_sizes[i] == 0 && !use_victim_source)
            continue;
        auto backend = create_vulkan_expert_backend(gpu_cache_sizes[i],
                                                    device_indices[i],
                                                    !use_victim_source ? std::shared_ptr<ExpertVictimCache>() : victim_caches[i],
                                                    model.vulkan_runtime,
                                                    model.opt.optimization_flags);
        if (!backend)
            return Error{ErrorCode::UnsupportedModel, "cannot create a Vulkan Expert execution cache/source backend"};
        backends.push_back(std::move(backend));
        cache_devices.push_back(device_indices[i]);
    }

    if (use_victim_source)
    {
        model.expert_backend = create_key_sharded(std::move(backends),
                                                  cache_devices);
    }
    else
    {
        std::vector<uint32_t> group_device_indices;
        group_device_indices.reserve(model.net.layer_plans.size() + model.speculative.net.layer_plans.size());
        for (const CompiledLayerPlan& layer : model.net.layer_plans)
            group_device_indices.push_back(layer.vulkan_device_index);
        for (const CompiledLayerPlan& layer : model.speculative.net.layer_plans)
            group_device_indices.push_back(layer.vulkan_device_index);

        model.expert_backend = create_multi_device(std::move(backends),
                                                   cache_devices,
                                                   std::move(group_device_indices));
    }

    if (!model.expert_backend)
        return Error{ErrorCode::UnsupportedModel, "cannot create the Vulkan Expert execution cache/source backend"};
    return {};
}

Result<void> ModelLoader::configure_expert_cache()
{
    model.opt.expert_io_mode = opt.expert_io_mode;
    // Host-placed Expert layers are dispatched in Expert execution, not by a
    // graph-node backend, so this must survive even when no device cache is
    // constructed below.
    model.opt.expert_host_layers = opt.expert_host_layers;
    model.opt.expert_gpu_cache_size = opt.expert_gpu_cache_size;
    model.opt.expert_gpu_victim_cache_size = opt.expert_gpu_victim_cache_size;
    model.opt.flags = opt.flags;
    if (model.memory_plan.selected_mode != ExpertMemoryMode::OnDemand)
        return {};
    // BF16 Expert banks stay zero-copy mmap slices. For that storage the
    // mapped-file loader feeds compute straight from the page cache and is
    // substantially faster than the adaptive/buffered file reads used for
    // deferred quantized blocks; keep the adaptive policy for those.
    // The loader's descriptor was moved into the compiled model, so the
    // decisions after compilation must read model.descriptor.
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
        && !has_deferred_f32_bf16(model.net)
        && !has_deferred_f32_bf16(model.speculative.net)
        && std::all_of(model.descriptor.layers.begin(), model.descriptor.layers.end(), [](const LayerDescriptor& layer) {
               return layer.moe.expert_count == 0
                      || (layer.moe.expert_weight_dtype == DType::BFloat16
                          && has_flag(layer.moe.flags, MoeDescriptorFileBackedExperts));
           }))
    {
        model.opt.expert_io_mode = ExpertIoMode::Mmap;
    }

    const uint32_t num_io_threads = resolve_expert_io_threads();
    model.opt.num_expert_io_threads = num_io_threads;

    std::vector<uint64_t> gpu_cache_sizes;
    std::vector<uint64_t> gpu_victim_cache_sizes;
    auto ret = resolve_gpu_cache_sizes(gpu_cache_sizes, gpu_victim_cache_sizes);
    if (!ret)
        return ret.error();
    std::vector<std::shared_ptr<ExpertVictimCache>> victim_caches;
    auto victim_cache = create_expert_victim_cache(gpu_victim_cache_sizes, victim_caches);
    if (!victim_cache)
        return victim_cache.error();
    ret = create_expert_backend(gpu_cache_sizes, victim_caches);
    if (!ret)
        return ret.error();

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

    const bool coordinate_gpu_caches = model.expert_backend || static_cast<bool>(victim_cache.value());
    model.expert_cache = std::make_shared<ExpertCache>(plan.expert_cache_size,
                                                       num_io_threads,
                                                       std::move(victim_cache).value(),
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

Result<void> ModelLoader::configure_resident()
{
    if (!uses_vulkan(opt.hybrid_mode)
        || has_flag(opt.flags, OptionDisableGpuExpertExecution)
        || model.expert_backend)
    {
        return {};
    }

    // Effective capacity describes a constructed cache, including when an
    // undersized dense request leaves execution on the CPU.
    model.opt.expert_gpu_cache_size = 0;
    std::vector<uint32_t> device_indices = model.opt.vulkan_device_indices;
    if (device_indices.empty())
        device_indices.push_back(model.opt.vulkan_device_index);
    std::vector<uint64_t> max_pair_sizes(device_indices.size());
    std::vector<uint64_t> total_sizes(device_indices.size());
    uint64_t smallest_dense_entry_size = std::numeric_limits<uint64_t>::max();
    bool invalid_storage_size = false;
    const auto add_size = [&](uint64_t& total, uint64_t size) {
        if (size > std::numeric_limits<uint64_t>::max() - total)
            invalid_storage_size = true;
        else
            total += size;
    };
    const auto inspect_graph = [&](const Net& graph, bool apply_host_layers) {
        for (const CompiledLayerPlan& layer : graph.layer_plans)
        {
            // Host-placed Experts stay pageable and never enter the device
            // cache budget or its active-set sizing.
            if (apply_host_layers && layer.layer_id < opt.expert_host_layers)
                continue;
            const auto found = std::find(device_indices.begin(), device_indices.end(), layer.vulkan_device_index);
            const size_t device = found == device_indices.end() ? 0 : static_cast<size_t>(found - device_indices.begin());
            uint64_t layer_total = 0;
            uint64_t layer_maximum = 0;
            std::vector<const ExpertPlan*> experts;
            experts.reserve(layer.moe.experts.size() + 1);
            if (layer.dense_ffn.use_gpu_cache)
                experts.push_back(&layer.dense_ffn);
            for (const ExpertPlan& expert : layer.moe.experts)
                experts.push_back(&expert);
            for (const ExpertPlan* expert_ptr : experts)
            {
                const ExpertPlan& expert = *expert_ptr;
                // Native cache sizing covers all executable Expert layouts.
                if (expert.down_weight == invalid_tensor_handle)
                    continue;
                const TensorHandle primary = ffn_gate_weight(expert);
                if (primary == invalid_tensor_handle)
                    continue;

                const TensorData& gate_up = model.weights.at(primary);
                const TensorData& down = model.weights.at(expert.down_weight);
                const TensorHandle separate_up = ffn_up_weight(expert);
                const TensorData* up = separate_up == invalid_tensor_handle
                                           ? nullptr
                                           : &model.weights.at(separate_up);
                const TensorHandle gate_bias = ffn_gate_bias(expert);
                const auto quantized = [&](const TensorData& matrix) {
                    return matrix.dtype == DType::Int4 || matrix.dtype == DType::MxFp4 || is_qnk_dtype(matrix.dtype)
                           || matrix.dtype == DType::BFloat16 || matrix.dtype == DType::Float32
                           || matrix.dtype == DType::Float8E4M3;
                };
                if (expert.use_gpu_cache
                    || ((quantized(gate_up) || quantized(down) || (up && quantized(*up)))
                        && support_vulkan_expert(expert, gate_up, down, model.opt.optimization_flags, up)))
                {
                    const uint64_t bytes = quant_expert_bytes(gate_up, up, down,
                                                              device_indices[device],
                                                              model.vulkan_runtime,
                                                              model.opt.optimization_flags,
                                                              gate_bias == invalid_tensor_handle ? nullptr : &model.weights.at(gate_bias),
                                                              (!up || expert.up_bias == invalid_tensor_handle) ? nullptr : &model.weights.at(expert.up_bias),
                                                              expert.down_bias == invalid_tensor_handle ? nullptr : &model.weights.at(expert.down_bias),
                                                              expert.activation, expert.activation_limit);
                    // A storage size of zero also denotes an unsupported
                    // device/dtype combination. Keep its CPU implementation.
                    if (bytes == 0)
                        continue;
                    if (expert.use_gpu_cache && bytes != 0)
                        smallest_dense_entry_size = std::min(smallest_dense_entry_size, bytes);
                    add_size(layer_total, bytes);
                    layer_maximum = std::max(layer_maximum, bytes);
                }
            }
            if (layer_maximum == 0)
                continue;
            add_size(total_sizes[device], layer_total);
            max_pair_sizes[device] = std::max(max_pair_sizes[device], layer_maximum);
        }
    };
    inspect_graph(model.net, true);
    inspect_graph(model.speculative.net, false);
    if (invalid_storage_size)
        return Error{ErrorCode::InvalidArgument, "resident quantized Expert GPU storage size is invalid or overflows"};

    std::vector<size_t> active_indices;
    std::vector<uint32_t> resident_devices;
    uint64_t maximum_pair_size = 0;
    for (size_t index = 0; index < device_indices.size(); ++index)
    {
        if (max_pair_sizes[index] == 0)
            continue;
        active_indices.push_back(index);
        resident_devices.push_back(device_indices[index]);
        maximum_pair_size = std::max(maximum_pair_size, max_pair_sizes[index]);
    }
    if (active_indices.empty())
    {
        if (opt.expert_gpu_cache_size != 0)
            return Error{ErrorCode::UnsupportedModel, "the Expert GPU cache has no eligible quantized Experts"};
        return {};
    }

    // Query after dense and persistent attention uploads. Automatic admission
    // must not reserve against the stale loading-time free heap.
    const std::vector<GpuInfo> live_gpu_infos = get_gpu_infos();
    const bool live_budget_available = live_gpu_infos.size() == info.gpu_infos.size()
                                       && std::all_of(resident_devices.begin(), resident_devices.end(), [&](uint32_t device) {
                                              return device < live_gpu_infos.size();
                                          });
    const std::vector<GpuInfo>& gpu_infos = live_budget_available ? live_gpu_infos : info.gpu_infos;
    std::vector<uint64_t> cache_sizes(resident_devices.size());
    const bool explicit_cache = opt.expert_gpu_cache_size != 0;
    if (explicit_cache)
    {
        if (std::any_of(resident_devices.begin(), resident_devices.end(), [&](uint32_t device) { return device >= gpu_infos.size(); }))
            return Error{ErrorCode::InvalidArgument, "the Expert GPU cache references an unavailable Vulkan device"};
        const bool pure_dense = model.descriptor.expert_count == 0
                                && smallest_dense_entry_size != std::numeric_limits<uint64_t>::max();
        const uint64_t minimum_entry_size = pure_dense ? smallest_dense_entry_size : maximum_pair_size;
        if (pure_dense && opt.expert_gpu_cache_size / resident_devices.size() < minimum_entry_size)
            return Error{ErrorCode::InvalidArgument, "the Expert GPU cache cannot hold one complete GPU FFN allocation"};
        auto distributed = distribute_gpu_cache_size(opt.expert_gpu_cache_size, minimum_entry_size,
                                                     resident_devices, gpu_infos, "the executable quantized Expert GPU cache");
        if (!distributed)
            return distributed.error();
        cache_sizes = std::move(distributed).value();
        for (size_t index = 0; index < cache_sizes.size(); ++index)
        {
            const uint64_t heap_budget = gpu_infos[resident_devices[index]].heap_budget;
            if (heap_budget == 0 || cache_sizes[index] > heap_budget)
                return Error{ErrorCode::InvalidArgument, "the quantized Expert GPU cache exceeds the Vulkan heap budget"};
            const auto& gpu = gpu_infos[resident_devices[index]];
            if (cache_sizes[index] > available_gpu_cache_size(model, gpu, 1))
                return Error{ErrorCode::InvalidArgument, "the quantized Expert GPU cache leaves insufficient memory for Vulkan attention state and workspace"};
            cache_sizes[index] = std::min(cache_sizes[index], total_sizes[active_indices[index]]);
        }
    }
    else
    {
        if (!live_budget_available)
            return {};
        for (size_t index = 0; index < cache_sizes.size(); ++index)
        {
            const size_t device = active_indices[index];
            const auto available = get_auto_gpu_cache_sizes(max_pair_sizes[device], {resident_devices[index]},
                                                            gpu_infos, model);
            if (available.size() != 1)
                continue;
            cache_sizes[index] = quant_cache_size(available.front(), total_sizes[device],
                                                  max_pair_sizes[device]);
        }
    }

    std::vector<std::shared_ptr<ExpertBackend>> backends;
    std::vector<uint32_t> cache_devices;
    uint64_t total_cache_size = 0;
    for (size_t index = 0; index < resident_devices.size(); ++index)
    {
        const uint64_t cache_size = cache_sizes[index];
        if (cache_size == 0)
            continue;
        if (cache_size > std::numeric_limits<uint64_t>::max() - total_cache_size)
            return Error{ErrorCode::InvalidArgument, "resident quantized Expert GPU capacities overflow"};
        auto backend = create_vulkan_expert_backend(cache_size, resident_devices[index], nullptr,
                                                    model.vulkan_runtime, model.opt.optimization_flags);
        if (!backend)
        {
            if (explicit_cache)
                return Error{ErrorCode::UnsupportedModel, "cannot create a Vulkan quantized Expert execution backend"};
            continue;
        }
        total_cache_size += cache_size;
        backends.push_back(std::move(backend));
        cache_devices.push_back(resident_devices[index]);
    }
    if (backends.empty())
        return {};
    std::vector<uint32_t> group_device_indices;
    group_device_indices.reserve(model.net.layer_plans.size() + model.speculative.net.layer_plans.size());
    for (const CompiledLayerPlan& layer : model.net.layer_plans)
        group_device_indices.push_back(layer.vulkan_device_index);
    for (const CompiledLayerPlan& layer : model.speculative.net.layer_plans)
        group_device_indices.push_back(layer.vulkan_device_index);
    model.expert_backend = create_multi_device(std::move(backends), std::move(cache_devices),
                                               std::move(group_device_indices));
    if (!model.expert_backend)
        return Error{ErrorCode::UnsupportedModel, "cannot create the Vulkan quantized Expert execution backend"};
    model.opt.expert_gpu_cache_size = total_cache_size;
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

    ret = plan_memory();
    if (!ret)
        return ret.error();

    ret = compile_model();
    if (!ret)
        return ret.error();

    // Gated residual layers retain the streaming cache as a prefill fallback.
    // Admit their banks only after that cache has been configured.
    if (opt.expert_host_layers != 0 || model.gated_residual_chain)
    {
        ret = prepare_graph(model, default_prefill_rows);
    }
    else
    {
        ret = prepare_model_expert_banks(model, default_prefill_rows, opt.expert_gpu_cache_size);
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
    if (model.gpu_expert_banks.empty() || partial_banks)
    {
        ret = configure_expert_cache();
        if (!ret)
            return ret.error();
        ret = configure_resident();
        if (!ret)
            return ret.error();
    }
    // A fully host-placed model has no device Expert payload left to back with
    // a cache; Expert dispatch handles those layers from host storage.
    const bool all_experts_host_placed = opt.expert_host_layers != 0 && plan.expert_gpu_layers == 0;
    if (!model.expert_backend && (model.gpu_expert_banks.empty() || partial_banks)
        && !all_experts_host_placed
        && std::any_of(model.net.layers.begin(), model.net.layers.end(), [](const Layer& node) {
               return node.kind == LayerKind::ExpertGroup && node.backend == ExecutionBackend::Vulkan;
           }))
        return Error{ErrorCode::UnsupportedModel, "GPU Expert placement requires an executable device cache; CPU retry is disabled"};
    if (model.opt.hybrid_mode == HybridMode::GpuOnly && !model.expert_backend && (model.gpu_expert_banks.empty() || partial_banks))
    {
        const bool needs_expert_backend = model.descriptor.expert_count != 0
                                          || std::any_of(model.net.layer_plans.begin(), model.net.layer_plans.end(),
                                                         [](const CompiledLayerPlan& lp) { return lp.dense_ffn.use_gpu_cache; });
        if (needs_expert_backend)
            return Error{ErrorCode::UnsupportedModel, "GPU-only mode requires a Vulkan expert backend"};
    }
    if (model.gated_residual_chain && !model.expert_backend && model.gpu_expert_banks.empty())
    {
        // Hybrid execution can combine host Expert outputs on the GPU, so a
        // checkpoint whose Expert encoding has no Vulkan kernel yet (for
        // example blockwise FP8) still runs: Expert waves fall back to the CPU
        // and the resident gated-residual chain uploads their results. Only
        // GPU-only mode requires the Experts themselves to stay on the device.
        if (model.opt.hybrid_mode != HybridMode::HybridExperts)
            return Error{ErrorCode::UnsupportedModel, "continuous gated residual Vulkan execution requires an executable GPU Expert cache within the remaining memory budget"};
    }

    if (model.gated_residual_chain && opt.expert_host_layers == 0)
    {
        ret = prepare_model_expert_banks(model, default_prefill_rows, opt.expert_gpu_cache_size);
        if (!ret)
            return ret.error();
    }

    finalize_auto_hybrid_mode(partial_banks);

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

void ModelLoader::finalize_auto_hybrid_mode(bool partial_banks) noexcept
{
    if (!auto_hybrid_mode)
        return;

    bool has_vulkan = false;
    bool all_compute_vulkan = true;
    const Net* graphs[2] = {&model.net, &model.speculative.net};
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
    if (model.opt.expert_host_layers != 0)
    {
        // Static host placement is a mixed-execution policy. An automatic
        // upgrade to GPU-only would make every Expert device-resident again and
        // silently drop the requested placement.
        model.opt.hybrid_mode = HybridMode::HybridExperts;
        return;
    }

    const bool needs_expert_backend = model.descriptor.expert_count != 0
                                      || std::any_of(model.net.layer_plans.begin(), model.net.layer_plans.end(),
                                                     [](const CompiledLayerPlan& lp) { return lp.dense_ffn.use_gpu_cache; });
    bool oversized_bf16 = false;
    if (model.gpu_expert_banks.empty() && model.expert_backend != nullptr
        && model.descriptor.expert_count != 0 && model.opt.expert_gpu_cache_size != 0)
    {
        uint64_t total_routed_bytes = 0;
        bool has_bfloat16 = false;
        bool all_bfloat16 = true;
        for (const CompiledLayerPlan& layer : model.net.layer_plans)
        {
            for (const ExpertPlan& expert : layer.moe.experts)
            {
                const TensorHandle gate = ffn_gate_weight(expert);
                if (gate == invalid_tensor_handle || expert.down_weight == invalid_tensor_handle)
                    continue;
                if (model.weights.at(gate).dtype == DType::BFloat16
                    && model.weights.at(expert.down_weight).dtype == DType::BFloat16)
                {
                    has_bfloat16 = true;
                }
                else
                {
                    all_bfloat16 = false;
                }
                if (total_routed_bytes > std::numeric_limits<uint64_t>::max() - expert.weight_size)
                    total_routed_bytes = std::numeric_limits<uint64_t>::max();
                else
                    total_routed_bytes += expert.weight_size;
            }
        }
        oversized_bf16 = has_bfloat16 && all_bfloat16
                         && total_routed_bytes > model.opt.expert_gpu_cache_size;
    }
    const bool gpu_experts_ready = !needs_expert_backend || model.expert_backend != nullptr || (!model.gpu_expert_banks.empty() && !partial_banks);
    const bool gpu_experts_allowed = (model.opt.flags & OptionDisableGpuExpertExecution) == 0;
    if (all_compute_vulkan && gpu_experts_allowed && gpu_experts_ready && !oversized_bf16)
    {
        model.opt.hybrid_mode = HybridMode::GpuOnly;
        Net* mutable_graphs[2] = {&model.net, &model.speculative.net};
        for (Net* graph : mutable_graphs)
        {
            for (Layer& node : graph->layers)
            {
                if (is_gpu_compute_node(node.kind))
                    node.backend_mask = ExecutionBackendVulkan;
                if (node.kind == LayerKind::ExpertGroup)
                    node.flags &= ~LayerCpuPrefetch;
            }
        }
        return;
    }

    model.opt.hybrid_mode = HybridMode::HybridExperts;
}

} // namespace moe
} // namespace ncnn
