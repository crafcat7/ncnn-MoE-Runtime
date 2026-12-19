#ifndef NCNN_MOE_COMPAT_H
#define NCNN_MOE_COMPAT_H

#include "ncnn/moe/platform.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <fstream>
#include <ios>
#include <new>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ncnn {
namespace moe {

// Sentinel value for empty Optional<T>.
struct NullOpt
{
};

static const NullOpt nullopt = NullOpt();

// C++11 non-owning contiguous array view replacing std::span.
template<typename T>
class Span
{
public:
    typedef T value_type;
    typedef size_t size_type;
    typedef T* iterator;
    typedef const T* const_iterator;

    Span() noexcept
        : ptr(0), count(0)
    {
    }

    Span(T* data_ptr, size_t elem_count) noexcept
        : ptr(data_ptr), count(elem_count)
    {
    }

    Span(T* begin_ptr, T* end_ptr) noexcept
        : ptr(begin_ptr),
          count(begin_ptr && end_ptr >= begin_ptr ? static_cast<size_t>(end_ptr - begin_ptr) : 0)
    {
    }

    template<typename U,
             typename std::enable_if<std::is_convertible<U (*)[], T (*)[]>::value, int>::type = 0>
    Span(const Span<U>& other) noexcept
        : ptr(other.data()), count(other.size())
    {
    }

    template<typename U, size_t N,
             typename std::enable_if<std::is_convertible<U (*)[], T (*)[]>::value, int>::type = 0>
    Span(U (&arr)[N]) noexcept
        : ptr(arr), count(N)
    {
    }

    template<typename U, size_t N,
             typename std::enable_if<std::is_const<T>::value && std::is_same<const U, T>::value, int>::type = 0>
    Span(const std::array<U, N>& arr) noexcept
        : ptr(arr.data()), count(N)
    {
    }

    template<typename U, size_t N,
             typename std::enable_if<std::is_same<U, T>::value || (std::is_const<T>::value && std::is_same<const U, T>::value), int>::type = 0>
    Span(std::array<U, N>& arr) noexcept
        : ptr(arr.data()), count(N)
    {
    }

    template<typename U, typename Alloc,
             typename std::enable_if<std::is_const<T>::value && std::is_same<const U, T>::value, int>::type = 0>
    Span(const std::vector<U, Alloc>& vec) noexcept
        : ptr(vec.data()), count(vec.size())
    {
    }

    template<typename U, typename Alloc,
             typename std::enable_if<std::is_same<U, T>::value || (std::is_const<T>::value && std::is_same<const U, T>::value), int>::type = 0>
    Span(std::vector<U, Alloc>& vec) noexcept
        : ptr(vec.data()), count(vec.size())
    {
    }

    NCNN_MOE_NODISCARD T* data() const noexcept
    {
        return ptr;
    }

    NCNN_MOE_NODISCARD size_t size() const noexcept
    {
        return count;
    }

    NCNN_MOE_NODISCARD size_t size_bytes() const noexcept
    {
        return count * sizeof(T);
    }

    NCNN_MOE_NODISCARD bool empty() const noexcept
    {
        return count == 0;
    }

    iterator begin() const noexcept
    {
        return ptr;
    }

    iterator end() const noexcept
    {
        return ptr + count;
    }

    T& front() const noexcept
    {
        assert(count > 0);
        return ptr[0];
    }

    T& back() const noexcept
    {
        assert(count > 0);
        return ptr[count - 1];
    }

    T& operator[](size_t index) const noexcept
    {
        assert(index < count);
        return ptr[index];
    }

    NCNN_MOE_NODISCARD Span<T> first(size_t elem_count) const noexcept
    {
        return Span<T>(ptr, elem_count <= count ? elem_count : count);
    }

    NCNN_MOE_NODISCARD Span<T> last(size_t elem_count) const noexcept
    {
        const size_t n = elem_count <= count ? elem_count : count;
        return Span<T>(ptr + (count - n), n);
    }

    NCNN_MOE_NODISCARD Span<T> subspan(size_t offset, size_t elem_count = static_cast<size_t>(-1)) const noexcept
    {
        if (offset >= count)
            return Span<T>();
        const size_t avail = count - offset;
        const size_t n = elem_count < avail ? elem_count : avail;
        return Span<T>(ptr + offset, n);
    }

private:
    T* ptr;
    size_t count;
};

// C++11 optional value holder replacing std::optional.
template<typename T>
class Optional
{
public:
    Optional() noexcept
        : present(false)
    {
    }

    Optional(NullOpt) noexcept
        : present(false)
    {
    }

    Optional(const T& v)
        : present(true)
    {
        new (&storage) T(v);
    }

    Optional(T&& v)
        : present(true)
    {
        new (&storage) T(std::move(v));
    }

    template<typename U,
             typename std::enable_if<std::is_constructible<T, U&&>::value
                                         && !std::is_same<typename std::decay<U>::type, Optional<T>>::value
                                         && !std::is_same<typename std::decay<U>::type, NullOpt>::value
                                         && (!std::is_same<T, bool>::value || std::is_same<typename std::decay<U>::type, bool>::value),
                                     int>::type = 0>
    Optional(U&& v)
        : present(true)
    {
        new (&storage) T(std::forward<U>(v));
    }

    Optional(const Optional& other)
        : present(other.present)
    {
        if (present)
            new (&storage) T(*other.ptr());
    }

    Optional(Optional&& other) noexcept
        : present(other.present)
    {
        if (present)
            new (&storage) T(std::move(*other.ptr()));
    }

    ~Optional()
    {
        reset();
    }

    Optional& operator=(NullOpt) noexcept
    {
        reset();
        return *this;
    }

    Optional& operator=(const T& v)
    {
        if (present)
        {
            *ptr() = v;
        }
        else
        {
            new (&storage) T(v);
            present = true;
        }
        return *this;
    }

    Optional& operator=(T&& v)
    {
        if (present)
        {
            *ptr() = std::move(v);
        }
        else
        {
            new (&storage) T(std::move(v));
            present = true;
        }
        return *this;
    }

    Optional& operator=(const Optional& other)
    {
        if (this == &other)
            return *this;
        if (other.present)
            *this = *other.ptr();
        else
            reset();
        return *this;
    }

    Optional& operator=(Optional&& other) noexcept
    {
        if (this == &other)
            return *this;
        if (other.present)
            *this = std::move(*other.ptr());
        else
            reset();
        return *this;
    }

    void reset() noexcept
    {
        if (present)
        {
            ptr()->~T();
            present = false;
        }
    }

    template<typename... Args>
    T& emplace(Args&&... args)
    {
        reset();
        new (&storage) T(std::forward<Args>(args)...);
        present = true;
        return *ptr();
    }

    NCNN_MOE_NODISCARD bool has_value() const noexcept
    {
        return present;
    }

    explicit operator bool() const noexcept
    {
        return present;
    }

    T* operator->() noexcept
    {
        assert(present);
        return ptr();
    }

    const T* operator->() const noexcept
    {
        assert(present);
        return ptr();
    }

    T& operator*() & noexcept
    {
        assert(present);
        return *ptr();
    }

    const T& operator*() const& noexcept
    {
        assert(present);
        return *ptr();
    }

    T&& operator*() && noexcept
    {
        assert(present);
        return std::move(*ptr());
    }

    T& value() & noexcept
    {
        assert(present);
        return *ptr();
    }

    const T& value() const& noexcept
    {
        assert(present);
        return *ptr();
    }

    T&& value() && noexcept
    {
        assert(present);
        return std::move(*ptr());
    }

    template<typename U>
    T value_or(U&& fallback) const
    {
        return present ? *ptr() : static_cast<T>(std::forward<U>(fallback));
    }

private:
    typedef typename std::aligned_storage<sizeof(T), alignof(T)>::type StorageType;

    T* ptr() noexcept
    {
        return reinterpret_cast<T*>(&storage);
    }

    const T* ptr() const noexcept
    {
        return reinterpret_cast<const T*>(&storage);
    }

    StorageType storage;
    bool present;
};

// C++11 non-owning byte-string view replacing std::string_view.
class StringView
{
public:
    enum : size_t
    {
        npos = static_cast<size_t>(-1)
    };
    typedef const char* const_iterator;

    StringView() noexcept
        : ptr(0), len(0)
    {
    }

    StringView(const char* s) noexcept
        : ptr(s), len(s ? strlen(s) : 0)
    {
    }

    StringView(const char* s, size_t count) noexcept
        : ptr(s), len(count)
    {
    }

    StringView(const std::string& s) noexcept
        : ptr(s.data()), len(s.size())
    {
    }

    NCNN_MOE_NODISCARD const char* data() const noexcept
    {
        return ptr;
    }

    NCNN_MOE_NODISCARD size_t size() const noexcept
    {
        return len;
    }

    NCNN_MOE_NODISCARD size_t length() const noexcept
    {
        return len;
    }

    NCNN_MOE_NODISCARD bool empty() const noexcept
    {
        return len == 0;
    }

    const_iterator begin() const noexcept
    {
        return ptr;
    }

    const_iterator end() const noexcept
    {
        return ptr + len;
    }

    char front() const noexcept
    {
        return ptr[0];
    }

    char back() const noexcept
    {
        return ptr[len - 1];
    }

    char operator[](size_t index) const noexcept
    {
        return ptr[index];
    }

    void remove_prefix(size_t n) noexcept
    {
        const size_t step = n <= len ? n : len;
        ptr += step;
        len -= step;
    }

    void remove_suffix(size_t n) noexcept
    {
        const size_t step = n <= len ? n : len;
        len -= step;
    }

    NCNN_MOE_NODISCARD StringView substr(size_t pos, size_t count = npos) const noexcept
    {
        if (pos >= len)
            return StringView();
        const size_t avail = len - pos;
        const size_t n = count < avail ? count : avail;
        return StringView(ptr + pos, n);
    }

    int compare(StringView other) const noexcept
    {
        const size_t n = len < other.len ? len : other.len;
        if (n > 0)
        {
            const int cmp = memcmp(ptr, other.ptr, n);
            if (cmp != 0)
                return cmp;
        }
        return len < other.len ? -1 : (len > other.len ? 1 : 0);
    }

    int compare(size_t pos, size_t count, StringView other) const noexcept
    {
        return substr(pos, count).compare(other);
    }

    size_t find(char ch, size_t pos = 0) const noexcept
    {
        for (size_t i = pos; i < len; ++i)
            if (ptr[i] == ch)
                return i;
        return npos;
    }

    size_t find(StringView needle, size_t pos = 0) const noexcept
    {
        if (needle.len == 0)
            return pos <= len ? pos : npos;
        if (needle.len > len || pos > len - needle.len)
            return npos;
        const size_t limit = len - needle.len;
        for (size_t i = pos; i <= limit; ++i)
            if (memcmp(ptr + i, needle.ptr, needle.len) == 0)
                return i;
        return npos;
    }

    size_t rfind(char ch, size_t pos = npos) const noexcept
    {
        if (len == 0)
            return npos;
        size_t i = pos < len ? pos : (len - 1);
        for (;;)
        {
            if (ptr[i] == ch)
                return i;
            if (i == 0)
                break;
            --i;
        }
        return npos;
    }

    size_t rfind(StringView needle, size_t pos = npos) const noexcept
    {
        if (needle.len == 0)
            return pos < len ? pos : len;
        if (needle.len > len)
            return npos;
        const size_t max_start = len - needle.len;
        size_t i = pos < max_start ? pos : max_start;
        for (;;)
        {
            if (memcmp(ptr + i, needle.ptr, needle.len) == 0)
                return i;
            if (i == 0)
                break;
            --i;
        }
        return npos;
    }

    size_t find_first_of(StringView chars, size_t pos = 0) const noexcept
    {
        for (size_t i = pos; i < len; ++i)
            if (chars.find(ptr[i]) != npos)
                return i;
        return npos;
    }

    size_t find_last_of(StringView chars, size_t pos = npos) const noexcept
    {
        if (len == 0)
            return npos;
        size_t i = pos < len ? pos : (len - 1);
        for (;;)
        {
            if (chars.find(ptr[i]) != npos)
                return i;
            if (i == 0)
                break;
            --i;
        }
        return npos;
    }

    NCNN_MOE_NODISCARD std::string to_string() const
    {
        return len == 0 ? std::string() : std::string(ptr, len);
    }

    explicit operator std::string() const
    {
        return to_string();
    }

private:
    const char* ptr;
    size_t len;
};

// Concrete non-template hash functor for StringView keys in C++11 unordered containers.
struct StringViewHash
{
    size_t operator()(StringView value) const noexcept
    {
        size_t hash = sizeof(size_t) == 8 ? static_cast<size_t>(14695981039346656037ULL)
                                          : static_cast<size_t>(2166136261U);
        const size_t prime = sizeof(size_t) == 8 ? static_cast<size_t>(1099511628211ULL)
                                                 : static_cast<size_t>(16777619U);
        for (size_t i = 0; i < value.size(); ++i)
        {
            hash ^= static_cast<unsigned char>(value[i]);
            hash *= prime;
        }
        return hash;
    }
};

// Lightweight C++11 UTF-8 file path wrapper replacing std::filesystem::path.
class FilePath
{
public:
    FilePath()
    {
    }

    FilePath(const char* p)
        : value(p ? p : "")
    {
    }

    FilePath(const std::string& p)
        : value(p)
    {
    }

    NCNN_MOE_NODISCARD bool empty() const noexcept
    {
        return value.empty();
    }

    NCNN_MOE_NODISCARD const std::string& string() const noexcept
    {
        return value;
    }

    NCNN_MOE_NODISCARD const char* c_str() const noexcept
    {
        return value.c_str();
    }

    NCNN_MOE_NODISCARD bool is_absolute() const noexcept
    {
        if (value.empty())
            return false;
        if (value[0] == '/' || value[0] == '\\')
            return true;
        return value.size() >= 3
               && ((value[0] >= 'A' && value[0] <= 'Z') || (value[0] >= 'a' && value[0] <= 'z'))
               && value[1] == ':' && (value[2] == '/' || value[2] == '\\');
    }

    NCNN_MOE_NODISCARD FilePath filename() const
    {
        const size_t sep = find_last_sep(value);
        return FilePath(sep == std::string::npos ? value : value.substr(sep + 1));
    }

    NCNN_MOE_NODISCARD FilePath extension() const
    {
        const FilePath base = filename();
        const std::string& fn = base.value;
        if (fn.empty() || fn == "." || fn == "..")
            return FilePath();
        const size_t dot = fn.rfind('.');
        if (dot == std::string::npos || dot == 0)
            return FilePath();
        return FilePath(fn.substr(dot));
    }

    NCNN_MOE_NODISCARD FilePath stem() const
    {
        const FilePath base = filename();
        const std::string& fn = base.value;
        const std::string ext = extension().string();
        if (ext.empty())
            return base;
        return FilePath(fn.substr(0, fn.size() - ext.size()));
    }

    NCNN_MOE_NODISCARD FilePath parent_path() const
    {
        const size_t sep = find_last_sep(value);
        if (sep == std::string::npos)
            return FilePath();
        if (sep == 0)
            return FilePath(value.substr(0, 1));
        if (sep == 2
            && ((value[0] >= 'A' && value[0] <= 'Z') || (value[0] >= 'a' && value[0] <= 'z'))
            && value[1] == ':')
            return FilePath(value.substr(0, 3));
        return FilePath(value.substr(0, sep));
    }

    FilePath operator/(const FilePath& rhs) const
    {
        if (rhs.empty())
            return *this;
        if (rhs.is_absolute() || value.empty())
            return rhs;
        std::string joined = value;
        const char back = joined[joined.size() - 1];
        if (back != '/' && back != '\\')
            joined.push_back('/');
        size_t offset = 0;
        while (offset < rhs.value.size() && (rhs.value[offset] == '/' || rhs.value[offset] == '\\'))
            ++offset;
        joined.append(rhs.value, offset, rhs.value.size() - offset);
        return FilePath(joined);
    }

    FilePath operator/(const char* rhs) const
    {
        return *this / FilePath(rhs);
    }

    FilePath operator/(const std::string& rhs) const
    {
        return *this / FilePath(rhs);
    }

#if defined(_WIN32)
    NCNN_MOE_NODISCARD std::wstring wstring() const;
#endif

private:
    static size_t find_last_sep(const std::string& s) noexcept
    {
        const size_t fwd = s.rfind('/');
        const size_t bwd = s.rfind('\\');
        if (fwd == std::string::npos)
            return bwd;
        if (bwd == std::string::npos)
            return fwd;
        return fwd > bwd ? fwd : bwd;
    }

    std::string value;
};

template<typename T>
inline bool operator==(const Optional<T>& lhs, const Optional<T>& rhs)
{
    if (lhs.has_value() != rhs.has_value())
        return false;
    return !lhs.has_value() || *lhs == *rhs;
}

template<typename T>
inline bool operator!=(const Optional<T>& lhs, const Optional<T>& rhs)
{
    return !(lhs == rhs);
}

template<typename T>
inline bool operator==(const Optional<T>& lhs, NullOpt) noexcept
{
    return !lhs.has_value();
}

template<typename T>
inline bool operator!=(const Optional<T>& lhs, NullOpt) noexcept
{
    return lhs.has_value();
}

template<typename T>
inline bool operator==(NullOpt, const Optional<T>& rhs) noexcept
{
    return !rhs.has_value();
}

template<typename T>
inline bool operator!=(NullOpt, const Optional<T>& rhs) noexcept
{
    return rhs.has_value();
}

template<typename T, typename U>
inline bool operator==(const Optional<T>& lhs, const U& rhs)
{
    return lhs.has_value() && *lhs == rhs;
}

template<typename T, typename U>
inline bool operator!=(const Optional<T>& lhs, const U& rhs)
{
    return !(lhs == rhs);
}

template<typename U, typename T>
inline bool operator==(const U& lhs, const Optional<T>& rhs)
{
    return rhs.has_value() && lhs == *rhs;
}

template<typename U, typename T>
inline bool operator!=(const U& lhs, const Optional<T>& rhs)
{
    return !(lhs == rhs);
}

inline bool operator==(StringView lhs, StringView rhs) noexcept
{
    return lhs.size() == rhs.size() && (lhs.empty() || memcmp(lhs.data(), rhs.data(), lhs.size()) == 0);
}

inline bool operator!=(StringView lhs, StringView rhs) noexcept
{
    return !(lhs == rhs);
}

inline bool operator<(StringView lhs, StringView rhs) noexcept
{
    return lhs.compare(rhs) < 0;
}

inline bool operator<=(StringView lhs, StringView rhs) noexcept
{
    return lhs.compare(rhs) <= 0;
}

inline bool operator>(StringView lhs, StringView rhs) noexcept
{
    return lhs.compare(rhs) > 0;
}

inline bool operator>=(StringView lhs, StringView rhs) noexcept
{
    return lhs.compare(rhs) >= 0;
}

inline std::ostream& operator<<(std::ostream& os, StringView sv)
{
    if (!sv.empty())
        os.write(sv.data(), static_cast<std::streamsize>(sv.size()));
    return os;
}

inline std::string& append_string_view(std::string& dst, StringView sv)
{
    if (!sv.empty())
        dst.append(sv.data(), sv.size());
    return dst;
}

inline std::string& operator+=(std::string& dst, StringView sv)
{
    return append_string_view(dst, sv);
}

inline size_t hash_string_view(StringView value) noexcept
{
    return StringViewHash()(value);
}

inline bool operator==(const FilePath& lhs, const FilePath& rhs) noexcept
{
    return lhs.string() == rhs.string();
}

inline bool operator!=(const FilePath& lhs, const FilePath& rhs) noexcept
{
    return !(lhs == rhs);
}

inline bool operator<(const FilePath& lhs, const FilePath& rhs) noexcept
{
    return lhs.string() < rhs.string();
}

inline FilePath operator/(const char* lhs, const FilePath& rhs)
{
    return FilePath(lhs) / rhs;
}

inline FilePath operator/(const std::string& lhs, const FilePath& rhs)
{
    return FilePath(lhs) / rhs;
}

// Opens a binary/text input stream portably across UTF-8 Windows paths and POSIX.
inline std::ifstream fs_open_ifstream(const FilePath& path, std::ios_base::openmode mode = std::ios::in)
{
#if defined(_WIN32)
    return std::ifstream(path.wstring().c_str(), mode);
#else
    return std::ifstream(path.c_str(), mode);
#endif
}

// Opens a binary/text output stream portably across UTF-8 Windows paths and POSIX.
inline std::ofstream fs_open_ofstream(const FilePath& path, std::ios_base::openmode mode = std::ios::out)
{
#if defined(_WIN32)
    return std::ofstream(path.wstring().c_str(), mode);
#else
    return std::ofstream(path.c_str(), mode);
#endif
}

NCNN_MOE_NODISCARD bool fs_exists(const FilePath& path) noexcept;
NCNN_MOE_NODISCARD bool fs_is_directory(const FilePath& path) noexcept;
NCNN_MOE_NODISCARD bool fs_is_regular_file(const FilePath& path) noexcept;
NCNN_MOE_NODISCARD bool fs_file_size(const FilePath& path, uint64_t* out_size) noexcept;
NCNN_MOE_NODISCARD bool fs_last_write_time(const FilePath& path, uint64_t* out_ticks) noexcept;
NCNN_MOE_NODISCARD bool fs_absolute(const FilePath& path, FilePath* out_path);
NCNN_MOE_NODISCARD bool fs_list_directory(const FilePath& dir, std::vector<FilePath>* out_entries);
bool fs_create_directory(const FilePath& path) noexcept;
bool fs_create_directories(const FilePath& path) noexcept;
bool fs_remove_all(const FilePath& path) noexcept;
FilePath fs_temp_directory();

} // namespace moe
} // namespace ncnn

#endif // NCNN_MOE_COMPAT_H
