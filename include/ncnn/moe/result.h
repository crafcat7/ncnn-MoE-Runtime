#ifndef NCNN_MOE_RESULT_H
#define NCNN_MOE_RESULT_H

#include <cassert>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

namespace ncnn {
namespace moe {

enum class ErrorCode
{
    InvalidArgument,
    IoError,
    InvalidModel,
    UnsupportedModel,
    InternalError
};

struct Error
{
    Error()
        : code(ErrorCode::InternalError)
    {
    }

    Error(ErrorCode err_code, const std::string& err_message)
        : code(err_code),
          message(err_message)
    {
    }

    ErrorCode code;
    std::string message;
};

template<typename T>
class Result
{
public:
    Result(T value)
        : has_val(true)
    {
        new (&storage) T(std::move(value));
    }

    Result(Error error)
        : has_val(false)
    {
        new (&storage) Error(std::move(error));
    }

    Result(const Result& other)
        : has_val(other.has_val)
    {
        if (has_val)
            new (&storage) T(*other.val_ptr());
        else
            new (&storage) Error(*other.err_ptr());
    }

    Result(Result&& other) noexcept
        : has_val(other.has_val)
    {
        if (has_val)
            new (&storage) T(std::move(*other.val_ptr()));
        else
            new (&storage) Error(std::move(*other.err_ptr()));
    }

    Result& operator=(const Result& other)
    {
        if (this == &other)
            return *this;
        if (has_val && other.has_val)
        {
            *val_ptr() = *other.val_ptr();
        }
        else if (!has_val && !other.has_val)
        {
            *err_ptr() = *other.err_ptr();
        }
        else if (other.has_val)
        {
            T copy(*other.val_ptr());
            destroy();
            has_val = true;
            new (&storage) T(std::move(copy));
        }
        else
        {
            Error copy(*other.err_ptr());
            destroy();
            has_val = false;
            new (&storage) Error(std::move(copy));
        }
        return *this;
    }

    Result& operator=(Result&& other) noexcept
    {
        if (this == &other)
            return *this;
        if (has_val && other.has_val)
        {
            *val_ptr() = std::move(*other.val_ptr());
        }
        else if (!has_val && !other.has_val)
        {
            *err_ptr() = std::move(*other.err_ptr());
        }
        else
        {
            destroy();
            has_val = other.has_val;
            if (has_val)
                new (&storage) T(std::move(*other.val_ptr()));
            else
                new (&storage) Error(std::move(*other.err_ptr()));
        }
        return *this;
    }

    ~Result()
    {
        destroy();
    }

    explicit operator bool() const noexcept
    {
        return has_val;
    }

    T& value() &
    {
        assert(has_val);
        return *val_ptr();
    }

    const T& value() const&
    {
        assert(has_val);
        return *val_ptr();
    }

    T&& value() &&
    {
        assert(has_val);
        return std::move(*val_ptr());
    }

    const Error& error() const
    {
        assert(!has_val);
        return *err_ptr();
    }

private:
    static const size_t storage_size = sizeof(T) > sizeof(Error) ? sizeof(T) : sizeof(Error);
    static const size_t storage_align = alignof(T) > alignof(Error) ? alignof(T) : alignof(Error);
    typedef typename std::aligned_storage<storage_size, storage_align>::type StorageType;

    T* val_ptr() noexcept
    {
        return reinterpret_cast<T*>(&storage);
    }

    const T* val_ptr() const noexcept
    {
        return reinterpret_cast<const T*>(&storage);
    }

    Error* err_ptr() noexcept
    {
        return reinterpret_cast<Error*>(&storage);
    }

    const Error* err_ptr() const noexcept
    {
        return reinterpret_cast<const Error*>(&storage);
    }

    void destroy() noexcept
    {
        if (has_val)
            val_ptr()->~T();
        else
            err_ptr()->~Error();
    }

    StorageType storage;
    bool has_val;
};

template<>
class Result<void>
{
public:
    Result()
        : has_error(false)
    {
    }

    Result(Error error)
        : has_error(true), failure(std::move(error))
    {
    }

    explicit operator bool() const noexcept
    {
        return !has_error;
    }

    const Error& error() const
    {
        assert(has_error);
        return failure;
    }

private:
    bool has_error;
    Error failure;
};

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_RESULT_H
