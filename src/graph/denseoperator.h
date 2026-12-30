#ifndef NCNN_MOE_DENSEOPERATOR_H
#define NCNN_MOE_DENSEOPERATOR_H

#include "kernels/activationbuffer.h"
#include "ncnn/moe/platform.h"

#include <cstdint>

namespace ncnn {
namespace moe {

// Host interface for a compiled dense projection.
class DenseOperator
{
public:
    virtual ~DenseOperator()
    {
    }

    NCNN_MOE_NODISCARD virtual bool valid() const noexcept = 0;
    NCNN_MOE_NODISCARD virtual DType dtype() const noexcept = 0;
    NCNN_MOE_NODISCARD virtual bool forward(const ActivationBuffer& input,
                                            ActivationBuffer& output) const = 0;
    NCNN_MOE_NODISCARD virtual uint32_t input_columns() const noexcept = 0;
    NCNN_MOE_NODISCARD virtual uint32_t output_columns() const noexcept = 0;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_DENSEOPERATOR_H
