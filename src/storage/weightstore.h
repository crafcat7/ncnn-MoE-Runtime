#ifndef NCNN_MOE_WEIGHTSTORE_H
#define NCNN_MOE_WEIGHTSTORE_H

#include "ncnn/moe/result.h"
#include "ncnn/moe/types.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace ncnn {
namespace moe {

using TensorHandle = uint32_t;
static constexpr TensorHandle invalid_tensor_handle = std::numeric_limits<TensorHandle>::max();

// Immutable model weights are owned by this store.  Backend compilation
// products are deliberately kept in CompiledOperatorTable and never attached
// to TensorData entries.
class WeightStore
{
public:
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
    // Name lookup is retained during compilation; finalize drops this index for existing weights.
    NCNN_MOE_NODISCARD TensorHandle find_handle(const std::string& name) const noexcept;
    NCNN_MOE_NODISCARD size_t size() const noexcept
    {
        return tensors.size();
    }

private:
    std::vector<TensorData> tensors;
    std::unordered_map<std::string, TensorHandle> handles;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_WEIGHTSTORE_H
