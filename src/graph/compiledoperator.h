#ifndef NCNN_MOE_COMPILEDOPERATOR_H
#define NCNN_MOE_COMPILEDOPERATOR_H

#include "layerplan.h"
#include "denseoperator.h"
#include "kernels/cpu/cpu_macro_ops.h"
#include "ncnn/moe/platform.h"

#include <cstddef>
#include <cstdint>
#include <cassert>
#include <memory>
#include <vector>

namespace ncnn {
namespace moe {

class Linear;
class DenseOperator;
class Bfloat16Linear_vulkan;
class Float8Linear_vulkan;
class QnkLinear_vulkan;
class QnkExpert_vulkan;
class Attention_vulkan;
class LatentAttention_vulkan;
class LatentLayer_vulkan;
class LayerHead_vulkan;
class GatedDeltaNet_vulkan;
class Mamba2_vulkan;
class QsaAttention_vulkan;
class GatedResidualLayer_vulkan;

struct CompiledOperator
{
    std::shared_ptr<Bfloat16Linear_vulkan> bfloat16;
    std::shared_ptr<Float8Linear_vulkan> float8;
    std::shared_ptr<QnkLinear_vulkan> qnk;
    std::shared_ptr<QnkExpert_vulkan> qnk_expert;
    std::shared_ptr<Attention_vulkan> attention;
    std::shared_ptr<LatentAttention_vulkan> latent_attention;
    std::shared_ptr<LatentLayer_vulkan> latent_layer;
    std::shared_ptr<LayerHead_vulkan> layer_head;
    std::shared_ptr<GatedDeltaNet_vulkan> gated_delta;
    std::shared_ptr<Mamba2_vulkan> mamba2;
    std::shared_ptr<QsaAttention_vulkan> qsa_attention;
    std::shared_ptr<GatedResidualLayer_vulkan> gated_residual_layer;

    // Capability queries keep callers from probing individual backend members.
    NCNN_MOE_NODISCARD bool has_dense() const noexcept
    {
        return dense || command_graph_linear || bfloat16 || float8 || qnk;
    }

    NCNN_MOE_NODISCARD bool has_device_dense() const noexcept
    {
        return bfloat16 || float8 || qnk;
    }

    // Backend-neutral dense surface, bound once after model preparation.
    std::shared_ptr<DenseOperator> dense;
    // Typed InnerProduct view required by CommandGraph_vulkan fusion chains.
    std::shared_ptr<Linear> command_graph_linear;

    // Created lazily when the explicit CPU packed-weight option is enabled
    // and host residency allows CPU artifacts.
    CpuOperatorArtifacts cpu;
};

class CompiledOperatorTable
{
public:
    void bind_weight_count(size_t count)
    {
        entries.clear();
        weight_count = 0;
        entries.resize(count);
        weight_count = count;
    }

    NCNN_MOE_NODISCARD CompiledOperatorHandle allocate()
    {
        const CompiledOperatorHandle handle = static_cast<CompiledOperatorHandle>(entries.size());
        entries.emplace_back();
        return handle;
    }

    NCNN_MOE_NODISCARD size_t size() const noexcept
    {
        return entries.size();
    }

    NCNN_MOE_NODISCARD uint64_t cpu_packed_bytes() const noexcept
    {
        uint64_t total = 0;
        for (const CompiledOperator& entry : entries)
        {
            const CpuPack* packed = static_cast<const CpuPack*>(entry.cpu.packed.load());
            if (packed)
                total += packed->bytes();
        }
        return total;
    }

    NCNN_MOE_NODISCARD const CompiledOperator& at(CompiledOperatorHandle handle) const noexcept
    {
        return handle < entries.size() ? entries[handle] : empty_operator;
    }

    NCNN_MOE_NODISCARD CompiledOperator& at_mutable(CompiledOperatorHandle handle)
    {
        assert(handle != invalid_compiled_operator_handle);
        assert(handle < entries.size());
        return entries[handle];
    }

    NCNN_MOE_NODISCARD const CompiledOperator& at_weight(TensorHandle handle) const noexcept
    {
        // Weight-indexed products live at their weight handle. Fused/shared
        // products must use their explicit arena handle with at().
        return at(handle);
    }

    NCNN_MOE_NODISCARD const CompiledOperator* find_weight(TensorHandle handle) const noexcept
    {
        // CPU lazy caches must not use the shared empty_operator as an owner.
        return handle < weight_count ? &entries[handle] : nullptr;
    }

    NCNN_MOE_NODISCARD CompiledOperator& at_weight_mutable(TensorHandle handle)
    {
        assert(handle < weight_count);
        return at_mutable(handle);
    }

private:
    std::vector<CompiledOperator> entries;
    size_t weight_count = 0;
    CompiledOperator empty_operator;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_COMPILEDOPERATOR_H
