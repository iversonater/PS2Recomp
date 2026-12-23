#include "launcher_platform.h"

#if defined(_WIN32)

#define NOMINMAX
#include <windows.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <tlhelp32.h>

#include <map>

namespace
{
    std::wstring widen(const std::string &text)
    {
        if (text.empty())
            return {};
        const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
        std::wstring out(static_cast<size_t>(size), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size);
        return out;
    }

    std::string narrow(const std::wstring &text)
    {
        if (text.empty())
            return {};
        const int size = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0,
                                             nullptr, nullptr);
        std::string out(static_cast<size_t>(size), '\0');
        WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size, nullptr,
                            nullptr);
        return out;
    }

    std::wstring parentOf(const std::wstring &path)
    {
        const size_t slash = path.find_last_of(L"\\/");
        return slash == std::wstring::npos ? std::wstring() : path.substr(0, slash);
    }

    std::string lastError()
    {
        wchar_t *message = nullptr;
        FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                       nullptr, GetLastError(), 0, reinterpret_cast<wchar_t *>(&message), 0, nullptr);
        std::string text = message ? narrow(message) : "unknown error";
        if (message)
            LocalFree(message);
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r'))
            text.pop_back();
        return text;
    }

    std::string pick(const std::string &title, const std::string &start, bool folders)
    {
        std::string result;
        const HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        IFileOpenDialog *dialog = nullptr;
        if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog))))
        {
            DWORD options = 0;
            dialog->GetOptions(&options);
            dialog->SetOptions(options | FOS_FORCEFILESYSTEM | (folders ? FOS_PICKFOLDERS : 0));
            dialog->SetTitle(widen(title).c_str());
            std::wstring startDir = widen(start);
            if (!folders)
                startDir = parentOf(startDir);
            IShellItem *folder = nullptr;
            if (!startDir.empty() &&
                SUCCEEDED(SHCreateItemFromParsingName(startDir.c_str(), nullptr, IID_PPV_ARGS(&folder))))
            {
                dialog->SetFolder(folder);
                folder->Release();
            }
            if (SUCCEEDED(dialog->Show(nullptr)))
            {
                IShellItem *item = nullptr;
                if (SUCCEEDED(dialog->GetResult(&item)))
                {
                    wchar_t *path = nullptr;
                    if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)))
                    {
                        result = narrow(path);
                        CoTaskMemFree(path);
                    }
                    item->Release();
                }
            }
            dialog->Release();
        }
        if (SUCCEEDED(init))
            CoUninitialize();
        return result;
    }
}

namespace LauncherPlatform
{
    std::string executableDir()
    {
        std::wstring path(MAX_PATH, L'\0');
        for (;;)
        {
            const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
            if (length < path.size())
            {
                path.resize(length);
                break;
            }
            path.resize(path.size() * 2);
        }
        return narrow(parentOf(path));
    }

    bool launchGame(const std::string &runner, const std::string &gameFile,
                    const std::vector<std::pair<std::string, std::string>> &env, const std::string &logPath,
                    std::string &error, uintptr_t &game)
    {
        game = 0;
        // Environment block: the launcher's own variables with the settings on top (sorted, as Windows wants).
        std::map<std::wstring, std::wstring> vars;
        std::map<std::wstring, std::wstring> upperToKey;
        if (wchar_t *block = GetEnvironmentStringsW())
        {
            for (const wchar_t *entry = block; *entry; entry += wcslen(entry) + 1)
            {
                const std::wstring line(entry);
                const size_t eq = line.find(L'=', 1); // entries such as "=C:=C:\" start with '='
                if (eq != std::wstring::npos)
                    vars[line.substr(0, eq)] = line.substr(eq + 1);
            }
            FreeEnvironmentStringsW(block);
        }
        for (const auto &[key, value] : env)
        {
            const std::wstring wkey = widen(key);
            // Variable names are case-insensitive: replace any existing spelling.
            for (auto it = vars.begin(); it != vars.end(); ++it)
                if (_wcsicmp(it->first.c_str(), wkey.c_str()) == 0)
                {
                    vars.erase(it);
                    break;
                }
            vars[wkey] = widen(value);
        }
        std::wstring block;
        for (const auto &[key, value] : vars)
        {
            block += key + L"=" + value;
            block.push_back(L'\0');
        }
        block.push_back(L'\0');

        const std::wstring wGame = widen(gameFile);
        const std::wstring workDir = parentOf(wGame);
        std::wstring commandLine = L"\"" + widen(runner) + L"\" \"" + wGame + L"\"";

        SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
        HANDLE log = CreateFileW(widen(logPath).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                                 CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        if (log != INVALID_HANDLE_VALUE)
        {
            startup.dwFlags = STARTF_USESTDHANDLES;
            startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
            startup.hStdOutput = log;
            startup.hStdError = log;
        }
        PROCESS_INFORMATION process{};
        const BOOL ok = CreateProcessW(nullptr, commandLine.data(), nullptr, nullptr, log != INVALID_HANDLE_VALUE,
                                       CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW, block.data(),
                                       workDir.empty() ? nullptr : workDir.c_str(), &startup, &process);
        if (!ok)
            error = lastError();
        if (log != INVALID_HANDLE_VALUE)
            CloseHandle(log);
        if (ok)
        {
            CloseHandle(process.hThread);
            game = reinterpret_cast<uintptr_t>(process.hProcess);
        }
        return ok != FALSE;
    }

    void waitForGame(uintptr_t game)
    {
        if (!game)
            return;
        WaitForSingleObject(reinterpret_cast<HANDLE>(game), INFINITE);
        CloseHandle(reinterpret_cast<HANDLE>(game));
    }

    void releaseGame(uintptr_t game)
    {
        if (game)
            CloseHandle(reinterpret_cast<HANDLE>(game));
    }

    bool isRunning(const std::string &exeName)
    {
        const std::wstring wanted = widen(exeName);
        bool found = false;
        const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snapshot == INVALID_HANDLE_VALUE)
            return false;
        PROCESSENTRY32W entry{};
        entry.dwSize = sizeof(entry);
        for (BOOL ok = Process32FirstW(snapshot, &entry); ok && !found; ok = Process32NextW(snapshot, &entry))
            found = _wcsicmp(entry.szExeFile, wanted.c_str()) == 0;
        CloseHandle(snapshot);
        return found;
    }

    std::string runnerAlias(const std::string &runner, const std::string &exeName, std::string &error)
    {
        const std::wstring source = widen(runner), folder = parentOf(source);
        const std::wstring alias = folder + L"\\" + widen(exeName);
        if (GetFileAttributesW((folder + L"\\Qt6Core.dll").c_str()) != INVALID_FILE_ATTRIBUTES)
        {
            error = "the game is in the same folder as PCSX2; move it to a folder of its own";
            return {};
        }
        if (GetFileAttributesW(alias.c_str()) != INVALID_FILE_ATTRIBUTES && !DeleteFileW(alias.c_str()))
        {
            error = exeName + " could not be replaced: " + lastError();
            return {};
        }
        if (!CreateHardLinkW(alias.c_str(), source.c_str(), nullptr) && !CopyFileW(source.c_str(), alias.c_str(), FALSE))
        {
            error = exeName + " could not be created: " + lastError();
            return {};
        }
        return narrow(alias);
    }

    bool openProgram(const std::string &path, std::string &error, uintptr_t &program)
    {
        program = 0;
        const std::wstring file = widen(path), folder = parentOf(file);
        SHELLEXECUTEINFOW info{};
        info.cbSize = sizeof(info);
        info.fMask = SEE_MASK_NOCLOSEPROCESS;
        info.lpVerb = L"open";
        info.lpFile = file.c_str();
        info.lpDirectory = folder.c_str();
        info.nShow = SW_SHOWNORMAL;
        if (ShellExecuteExW(&info))
        {
            program = reinterpret_cast<uintptr_t>(info.hProcess);
            return true;
        }
        error = lastError();
        return false;
    }

    void closeProgram(uintptr_t program)
    {
        if (!program)
            return;
        const HANDLE process = reinterpret_cast<HANDLE>(program);
        const auto closeWindows = [](HWND window, LPARAM wanted) -> BOOL
        {
            DWORD owner = 0;
            GetWindowThreadProcessId(window, &owner);
            if (owner == static_cast<DWORD>(wanted) && IsWindowVisible(window))
                PostMessageW(window, WM_CLOSE, 0, 0);
            return TRUE;
        };
        if (WaitForSingleObject(process, 0) == WAIT_TIMEOUT)
            EnumWindows(closeWindows, static_cast<LPARAM>(GetProcessId(process)));
        CloseHandle(process);
    }

    std::string pickFolder(const std::string &title, const std::string &start)
    {
        return pick(title, start, true);
    }

    std::string pickFile(const std::string &title, const std::string &start)
    {
        return pick(title, start, false);
    }

    std::string documentsDir()
    {
        wchar_t *path = nullptr;
        std::string result;
        if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Documents, 0, nullptr, &path)))
            result = narrow(path);
        if (path)
            CoTaskMemFree(path);
        return result;
    }
}

#else

#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

namespace LauncherPlatform
{
    std::string executableDir()
    {
        char path[4096] = {};
        const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
        std::string text = length > 0 ? std::string(path, static_cast<size_t>(length)) : std::string(".");
        const size_t slash = text.find_last_of('/');
        return slash == std::string::npos ? std::string(".") : text.substr(0, slash);
    }

    bool launchGame(const std::string &runner, const std::string &gameFile,
                    const std::vector<std::pair<std::string, std::string>> &env, const std::string &logPath,
                    std::string &error, uintptr_t &game)
    {
        game = 0;
        const pid_t pid = fork();
        if (pid < 0)
        {
            error = "fork failed";
            return false;
        }
        if (pid == 0)
        {
            for (const auto &[key, value] : env)
                setenv(key.c_str(), value.c_str(), 1);
            const size_t slash = gameFile.find_last_of('/');
            if (slash != std::string::npos && chdir(gameFile.substr(0, slash).c_str()) != 0)
                _exit(127);
            if (FILE *log = std::fopen(logPath.c_str(), "w"))
            {
                dup2(fileno(log), 1);
                dup2(fileno(log), 2);
            }
            execl(runner.c_str(), runner.c_str(), gameFile.c_str(), static_cast<char *>(nullptr));
            _exit(127);
        }
        game = static_cast<uintptr_t>(pid);
        return true;
    }

    void waitForGame(uintptr_t game)
    {
        if (game)
            waitpid(static_cast<pid_t>(game), nullptr, 0);
    }

    void releaseGame(uintptr_t) {}

    bool isRunning(const std::string &) { return false; }
    std::string runnerAlias(const std::string &, const std::string &, std::string &error)
    {
        error = "this mod only runs on Windows";
        return {};
    }
    bool openProgram(const std::string &, std::string &error, uintptr_t &)
    {
        error = "this mod only runs on Windows";
        return false;
    }
    void closeProgram(uintptr_t) {}

    std::string pickFolder(const std::string &, const std::string &) { return {}; }
    std::string pickFile(const std::string &, const std::string &) { return {}; }

    std::string documentsDir()
    {
        const char *home = std::getenv("HOME");
        return home ? std::string(home) + "/Documents" : std::string();
    }
}

#endif
