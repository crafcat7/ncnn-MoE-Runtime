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
NCNN_MOE_NODISCARD bool map_weight(TensorData& tensor, const MxFp4FileStorage& file, bool prefault);
NCNN_MOE_NODISCARD bool is_linear_weight(DType dtype) noexcept;
NCNN_MOE_NODISCARD bool is_mapped_bf16(const TensorData& tensor) noexcept;
NCNN_MOE_NODISCARD Result<uint64_t> file_tensor_size(const TensorData& tensor);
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
    NCNN_MOE_NODISCARD Result<void> load(WeightMapping mapping);
    NCNN_MOE_NODISCARD Result<TensorHandle> add(std::string name, TensorData tensor);
    void finalize() noexcept;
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
    // Only layer binding needs the name index.
    NCNN_MOE_NODISCARD TensorHandle find_handle(const std::string& name) const noexcept;
    NCNN_MOE_NODISCARD size_t size() const noexcept
    {
        return tensors.size();
    }

private:
    std::vector<TensorData> tensors;
    std::unordered_map<std::string, TensorHandle> handles;
};

// Linear projections keep their stored encoding. Other tensors must match the declared type.
NCNN_MOE_NODISCARD Result<void> bind_tensor(const WeightStore& weights, const std::string& name,
                                            std::initializer_list<uint32_t> shape, DType dtype, TensorHandle& destination);
NCNN_MOE_NODISCARD Result<void> bind_linear(const WeightStore& weights, const std::string& name,
                                            std::initializer_list<uint32_t> shape, TensorHandle& destination);

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_WEIGHTSTORE_H
