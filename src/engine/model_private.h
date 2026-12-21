#ifndef NCNN_MOE_MODEL_PRIVATE_H
#define NCNN_MOE_MODEL_PRIVATE_H

#include "ncnn/moe/result.h"

#include <memory>

#define NCNN_MOE_RUNTIME_ERROR_CAPACITY 160

namespace ncnn {
namespace moe {

struct CompiledModel;
class MmEngine;

// A session shares the compiled weights. Only Model owns the optional encoders.
class ModelPrivate
{
public:
    ModelPrivate()
    {
        error_message[0] = '\0';
    }

    void set_error(const char* message) const;
    int set_error(const Error& error) const;
    MmEngine* encoder();

    std::shared_ptr<const CompiledModel> compiled;
    std::shared_ptr<MmEngine> mm;
    mutable char error_message[NCNN_MOE_RUNTIME_ERROR_CAPACITY];
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_MODEL_PRIVATE_H
