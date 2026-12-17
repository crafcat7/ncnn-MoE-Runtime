#include "ncnn/moe/compat.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ncnn {
namespace moe {

#if defined(_WIN32)
static std::wstring utf8_or_acp_to_wide(const std::string& input)
{
    if (input.empty())
        return std::wstring();
    int wide_len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, input.data(), static_cast<int>(input.size()), nullptr, 0);
    UINT code_page = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (wide_len <= 0)
    {
        code_page = CP_ACP;
        flags = 0;
        wide_len = MultiByteToWideChar(code_page, flags, input.data(), static_cast<int>(input.size()), nullptr, 0);
        if (wide_len <= 0)
            return std::wstring();
    }
    std::wstring out(static_cast<size_t>(wide_len), L'\0');
    MultiByteToWideChar(code_page, flags, input.data(), static_cast<int>(input.size()), &out[0], wide_len);
    return out;
}

static std::string wide_to_utf8(const wchar_t* wide, int wide_len)
{
    if (!wide || wide_len == 0)
        return std::string();
    const int utf8_len = WideCharToMultiByte(CP_UTF8, 0, wide, wide_len, nullptr, 0, nullptr, nullptr);
    if (utf8_len <= 0)
        return std::string();
    std::string out(static_cast<size_t>(utf8_len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide, wide_len, &out[0], utf8_len, nullptr, nullptr);
    return out;
}

std::wstring FilePath::wstring() const
{
    return utf8_or_acp_to_wide(value);
}
#endif

bool fs_exists(const FilePath& path) noexcept
{
    if (path.empty())
        return false;
#if defined(_WIN32)
    return GetFileAttributesW(path.wstring().c_str()) != INVALID_FILE_ATTRIBUTES;
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0;
#endif
}

bool fs_is_directory(const FilePath& path) noexcept
{
    if (path.empty())
        return false;
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(path.wstring().c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

bool fs_is_regular_file(const FilePath& path) noexcept
{
    if (path.empty())
        return false;
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(path.wstring().c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

bool fs_file_size(const FilePath& path, uint64_t* out_size) noexcept
{
    if (!out_size || path.empty())
        return false;
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA data;
    if (!GetFileAttributesExW(path.wstring().c_str(), GetFileExInfoStandard, &data))
        return false;
    if ((data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0)
        return false;
    *out_size = (static_cast<uint64_t>(data.nFileSizeHigh) << 32) | static_cast<uint64_t>(data.nFileSizeLow);
    return true;
#else
    struct stat st;
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode))
        return false;
    *out_size = static_cast<uint64_t>(st.st_size);
    return true;
#endif
}

bool fs_last_write_time(const FilePath& path, uint64_t* out_ticks) noexcept
{
    if (!out_ticks || path.empty())
        return false;
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA data;
    if (!GetFileAttributesExW(path.wstring().c_str(), GetFileExInfoStandard, &data))
        return false;
    *out_ticks = (static_cast<uint64_t>(data.ftLastWriteTime.dwHighDateTime) << 32)
                 | static_cast<uint64_t>(data.ftLastWriteTime.dwLowDateTime);
    return true;
#else
    struct stat st;
    if (stat(path.c_str(), &st) != 0)
        return false;
#if defined(__APPLE__)
    const struct timespec modified = st.st_mtimespec;
#else
    const struct timespec modified = st.st_mtim;
#endif
    *out_ticks = static_cast<uint64_t>(modified.tv_sec) * UINT64_C(1000000000)
                 + static_cast<uint64_t>(modified.tv_nsec);
    return true;
#endif
}

bool fs_absolute(const FilePath& path, FilePath* out_path)
{
    if (!out_path)
        return false;
    if (path.empty())
    {
        *out_path = FilePath();
        return false;
    }
#if defined(_WIN32)
    const std::wstring wide = path.wstring();
    if (wide.empty())
        return false;
    const DWORD needed = GetFullPathNameW(wide.c_str(), 0, nullptr, nullptr);
    if (needed == 0)
        return false;
    std::wstring buf(static_cast<size_t>(needed), L'\0');
    const DWORD written = GetFullPathNameW(wide.c_str(), needed, &buf[0], nullptr);
    if (written == 0 || written >= needed)
        return false;
    *out_path = FilePath(wide_to_utf8(buf.data(), static_cast<int>(written)));
    return !out_path->empty();
#else
    if (path.is_absolute())
    {
        *out_path = path;
        return true;
    }
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof(cwd)))
        return false;
    *out_path = FilePath(cwd) / path;
    return true;
#endif
}

bool fs_list_directory(const FilePath& dir, std::vector<FilePath>* out_entries)
{
    if (!out_entries || !fs_is_directory(dir))
        return false;
    out_entries->clear();
#if defined(_WIN32)
    const FilePath pattern = dir / "*";
    WIN32_FIND_DATAW find_data;
    HANDLE handle = FindFirstFileW(pattern.wstring().c_str(), &find_data);
    if (handle == INVALID_HANDLE_VALUE)
        return GetLastError() == ERROR_FILE_NOT_FOUND;
    do
    {
        if (wcscmp(find_data.cFileName, L".") == 0 || wcscmp(find_data.cFileName, L"..") == 0)
            continue;
        const std::string name = wide_to_utf8(find_data.cFileName, static_cast<int>(wcslen(find_data.cFileName)));
        if (!name.empty())
            out_entries->push_back(dir / name);
    } while (FindNextFileW(handle, &find_data) != 0);
    FindClose(handle);
    return true;
#else
    DIR* d = opendir(dir.c_str());
    if (!d)
        return false;
    struct dirent* ent = nullptr;
    while ((ent = readdir(d)) != nullptr)
    {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0)
            continue;
        out_entries->push_back(dir / ent->d_name);
    }
    closedir(d);
    return true;
#endif
}

bool fs_create_directory(const FilePath& path) noexcept
{
    if (path.empty())
        return false;
#if defined(_WIN32)
    if (CreateDirectoryW(path.wstring().c_str(), nullptr) != 0)
        return true;
    return GetLastError() == ERROR_ALREADY_EXISTS && fs_is_directory(path);
#else
    if (mkdir(path.c_str(), 0777) == 0)
        return true;
    return errno == EEXIST && fs_is_directory(path);
#endif
}

bool fs_create_directories(const FilePath& path) noexcept
{
    if (path.empty())
        return false;
    if (fs_is_directory(path))
        return true;

    const std::string& raw = path.string();
    std::string prefix;
    size_t i = 0;
#if defined(_WIN32)
    if (raw.size() >= 3 && raw[1] == ':' && (raw[2] == '/' || raw[2] == '\\'))
    {
        prefix = raw.substr(0, 3);
        i = 3;
    }
    else if (!raw.empty() && (raw[0] == '/' || raw[0] == '\\'))
    {
        prefix = raw.substr(0, 1);
        i = 1;
    }
#else
    if (!raw.empty() && raw[0] == '/')
    {
        prefix = "/";
        i = 1;
    }
#endif
    for (; i <= raw.size(); ++i)
    {
        if (i == raw.size() || raw[i] == '/' || raw[i] == '\\')
        {
            if (!prefix.empty())
            {
                const char last = prefix[prefix.size() - 1];
                if (last != '/' && last != '\\' && !(prefix.size() == 2 && prefix[1] == ':'))
                {
                    if (!fs_create_directory(FilePath(prefix)))
                        return false;
                }
            }
            if (i < raw.size() && !prefix.empty())
            {
                const char last = prefix[prefix.size() - 1];
                if (last != '/' && last != '\\')
                    prefix.push_back('/');
            }
        }
        else
        {
            prefix.push_back(raw[i]);
        }
    }
    return fs_is_directory(path);
}

#if !defined(_WIN32)
// Walk relative to each open directory. A link must remain a leaf even if a
// directory entry is replaced between the metadata check and openat().
static bool remove_entry_at(int parent, const char* name, bool trailing_slash = false) noexcept
{
    struct stat st;
    if (fstatat(parent, name, &st, AT_SYMLINK_NOFOLLOW) != 0)
        return errno == ENOENT;
    if (!S_ISDIR(st.st_mode))
    {
        if (trailing_slash && !S_ISLNK(st.st_mode))
            return false;
        return unlinkat(parent, name, 0) == 0 || errno == ENOENT;
    }

    const int fd = openat(parent, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0)
        return errno == ENOENT;
    DIR* dir = fdopendir(fd);
    if (!dir)
    {
        close(fd);
        return false;
    }
    bool ok = true;
    for (;;)
    {
        errno = 0;
        const struct dirent* entry = readdir(dir);
        if (!entry)
        {
            if (errno != 0)
                ok = false;
            break;
        }
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
            continue;
        if (!remove_entry_at(fd, entry->d_name))
            ok = false;
    }
    if (closedir(dir) != 0)
        ok = false;
    return ok && (unlinkat(parent, name, AT_REMOVEDIR) == 0 || errno == ENOENT);
}
#endif

bool fs_remove_all(const FilePath& path) noexcept
{
    if (path.empty())
        return true;
    const std::string& name = path.string();
#if defined(_WIN32)
    const char* separators = "/\\";
#else
    const char* separators = "/";
#endif
    // Reject roots and dot entries before opening a directory for traversal.
    const size_t last = name.find_last_not_of(separators);
    if (last == std::string::npos || name.find('\0') != std::string::npos)
        return false;
    const size_t first = name.find_last_of(separators, last) + 1;
    const size_t len = last + 1 - first;
    if (name.compare(first, len, ".") == 0 || name.compare(first, len, "..") == 0)
        return false;
    const bool trailing = last + 1 < name.size();
#if defined(_WIN32)
    if (name[last] == ':')
        return false;
    const std::wstring native = utf8_or_acp_to_wide(name.substr(0, last + 1));
    if (native.empty())
        return false;
    const DWORD attrs = GetFileAttributesW(native.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES)
    {
        const DWORD error = GetLastError();
        return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
    }
    if (attrs & FILE_ATTRIBUTE_REPARSE_POINT)
        return (attrs & FILE_ATTRIBUTE_DIRECTORY ? RemoveDirectoryW(native.c_str()) : DeleteFileW(native.c_str())) != 0;
    if (!(attrs & FILE_ATTRIBUTE_DIRECTORY))
        return !trailing && DeleteFileW(native.c_str()) != 0;

    std::vector<FilePath> entries;
    if (!fs_list_directory(path, &entries))
        return false;
    bool ok = true;
    for (size_t i = 0; i < entries.size(); ++i)
    {
        if (!fs_remove_all(entries[i]))
            ok = false;
    }
    return ok && RemoveDirectoryW(native.c_str()) != 0;
#else
    // POSIX resolves a trailing slash before applying AT_SYMLINK_NOFOLLOW.
    if (!trailing)
        return remove_entry_at(AT_FDCWD, name.c_str());
    char trimmed[PATH_MAX];
    if (last + 1 >= sizeof(trimmed))
        return false;
    memcpy(trimmed, name.data(), last + 1);
    trimmed[last + 1] = '\0';
    return remove_entry_at(AT_FDCWD, trimmed, true);
#endif
}

FilePath fs_temp_directory()
{
#if defined(_WIN32)
    wchar_t buf[MAX_PATH + 2];
    const DWORD len = GetTempPathW(MAX_PATH + 1, buf);
    if (len > 0 && len <= MAX_PATH)
        return FilePath(wide_to_utf8(buf, static_cast<int>(len)));
    return FilePath(".");
#else
    const char* tmp = getenv("TMPDIR");
    if (tmp && tmp[0] != '\0')
        return FilePath(tmp);
    return FilePath("/tmp");
#endif
}

} // namespace moe
} // namespace ncnn
