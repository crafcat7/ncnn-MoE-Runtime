#ifndef NCNN_MOE_WEIGHTSTORE_H
#define NCNN_MOE_WEIGHTSTORE_H

#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

namespace ncnn {
namespace moe {

typedef uint32_t TensorHandle;
static const TensorHandle invalid_tensor_handle = 0xffffffffu;

// Materialize one native matrix without rebuilding the model's tensor mapping.
NCNN_MOE_NODISCARD bool map_weight(TensorData& tensor, const WeightStorage& file, bool prefault);
NCNN_MOE_NODISCARD bool is_linear_weight(DType dtype) noexcept;
NCNN_MOE_NODISCARD bool is_mapped_bf16(const TensorData& tensor) noexcept;
NCNN_MOE_NODISCARD bool is_file_expert_pair(const TensorData& first, const TensorData& down, ExpertLayout layout) noexcept;
NCNN_MOE_NODISCARD Result<void> check_qnk_expert(const TensorData& gate, const TensorData& up, const TensorData& down);
NCNN_MOE_NODISCARD Result<uint64_t> file_tensor_size(const TensorData& tensor);
NCNN_MOE_NODISCARD Result<uint64_t> packed_quant_size(DType dtype, uint64_t rows, uint64_t columns, const char* name);
struct ExpertPairSize
{
    uint64_t stored = 0;
    uint64_t resident = 0;
};

NCNN_MOE_NODISCARD Result<ExpertPairSize> expert_pair_size(const TensorData& gate_up, const TensorData& down, bool packed);
// Includes mapped data, owned arrays and the decoded size of deferred ranges.
NCNN_MOE_NODISCARD Result<uint64_t> tensor_storage_size(const TensorData& tensor, uint64_t* file_size = nullptr);
NCNN_MOE_NODISCARD bool is_deferred_f32_bf16(const TensorData& tensor) noexcept;
NCNN_MOE_NODISCARD bool has_bf16_payload(const TensorData& tensor) noexcept;

// Immutable model weights are owned by this store.  Backend compilation
// products are deliberately kept in CompiledOperatorTable and never attached
// to TensorData entries.
class WeightStore
{
public:
    void reserve(size_t count)
    {
        tensors.reserve(count);
    }
    NCNN_MOE_NODISCARD TensorHandle add(TensorData&& tensor);
    NCNN_MOE_NODISCARD Result<TensorHandle> add(std::string name, TensorData tensor);

    NCNN_MOE_NODISCARD const TensorData& at(TensorHandle handle) const
    {
        assert(handle < tensors.size());
        return tensors[handle];
    }
    NCNN_MOE_NODISCARD TensorData& at_mutable(TensorHandle handle)
    {
        assert(handle < tensors.size());
        return tensors[handle];
    }
    void bind_pair(TensorHandle first, TensorHandle down, TensorHandle id)
    {
        tensors[first].pair_id = tensors[down].pair_id = id;
    }
    // Only individually added weights have a persistent name.
    NCNN_MOE_NODISCARD TensorHandle find_handle(const std::string& name) const noexcept;
    NCNN_MOE_NODISCARD size_t size() const noexcept
    {
        return tensors.size();
    }

private:
    std::vector<TensorData> tensors;
    std::unordered_map<std::string, TensorHandle> handles;
};

// Temporary slots in MoE layer order, followed by draft planning slots. Successful
// lookups remain valid until binding erases the entry or eager loading remaps it.
struct MappedExpert
{
    WeightMapping::iterator first;
    WeightMapping::iterator up;
    WeightMapping::iterator down;
    uint64_t total = 0;
    uint64_t resident = 0;
    uint32_t count = 0;
    bool ready = false;
    // Up and its optional bias are consumed directly from the mapping.
    uint8_t joined = 0;
    // Only the built-in loader creates mutable ranges private to this load.
    bool own_files = false;
};

// A compilation scope borrows the adapter index and reuses one lookup key.
// Only handles survive in the target and draft plans.
struct WeightBinding
{
    WeightStore& store;
    WeightMapping& mapping;
    std::string prefix;
    std::string name;

    NCNN_MOE_NODISCARD Result<void> reserve(size_t joined = 0);
    void finalize();
    NCNN_MOE_NODISCARD WeightMapping::iterator find(const char* suffix);
    NCNN_MOE_NODISCARD Result<void> check(WeightMapping::iterator it, std::initializer_list<uint32_t> shape,
                                          const DType* expected) const;
    NCNN_MOE_NODISCARD Result<void> bind(WeightMapping::iterator it, std::initializer_list<uint32_t> shape,
                                         TensorHandle& dst, const DType* expected, bool optional = false);
    NCNN_MOE_NODISCARD Result<void> tensor(const char* suffix, std::initializer_list<uint32_t> shape,
                                           DType dtype, TensorHandle& dst, bool optional = false);
    NCNN_MOE_NODISCARD Result<void> linear(const char* suffix, std::initializer_list<uint32_t> shape,
                                           TensorHandle& dst, bool optional = false);
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_WEIGHTSTORE_H
