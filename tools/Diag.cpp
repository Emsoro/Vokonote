// SPDX-License-Identifier: MIT
// Standalone diagnostics for Vokonote startup failures.
// Writes vokonote_diag.log next to this exe (or %TEMP% when that is not writable),
// then launches Vokonote.exe and records its exit code. Unlike Vokonote's own
// log, this one also captures loader-stage failures such as 0xc0000142 that
// happen before wWinMain is ever entered.
#include <windows.h>
#include <tlhelp32.h>

#include <cstdio>
#include <string>
#include <vector>

#ifndef LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
#define LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR 0x00000100
#endif

namespace {

FILE* g_log = nullptr;

std::wstring Utf8ToWide(const std::string& text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(),
                                         static_cast<int>(text.size()), nullptr, 0);
    if (size <= 0) return {};
    std::wstring result(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()),
                        result.data(), size);
    return result;
}

std::string WideToUtf8(const std::wstring& text) {
    if (text.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(),
                                         static_cast<int>(text.size()), nullptr, 0,
                                         nullptr, nullptr);
    if (size <= 0) return {};
    std::string result(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()),
                        result.data(), size, nullptr, nullptr);
    return result;
}

std::string Now() {
    SYSTEMTIME t{};
    GetLocalTime(&t);
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02d %02d:%02d:%02d.%03d",
                  t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond,
                  t.wMilliseconds);
    return buffer;
}

void Log(const std::string& text) {
    if (g_log == nullptr) return;
    std::fprintf(g_log, "[%s] %s\n", Now().c_str(), text.c_str());
    std::fflush(g_log);
}

std::string ErrorText(DWORD error) {
    wchar_t* message = nullptr;
    FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                       FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr, error, 0, reinterpret_cast<wchar_t*>(&message), 0, nullptr);
    std::string result = message != nullptr ? WideToUtf8(message) : "unknown error";
    if (message != nullptr) LocalFree(message);
    while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
        result.pop_back();
    }
    return result;
}

std::string OsVersion() {
    using RtlGetVersionFn = LONG(WINAPI*)(RTL_OSVERSIONINFOW*);
    auto fn = reinterpret_cast<RtlGetVersionFn>(
        GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion"));
    if (fn == nullptr) return "RtlGetVersion unavailable";
    RTL_OSVERSIONINFOW info{};
    info.dwOSVersionInfoSize = sizeof(info);
    if (fn(&info) != 0) return "RtlGetVersion failed";
    char buffer[128];
    std::snprintf(buffer, sizeof(buffer), "%lu.%lu build %lu",
                  info.dwMajorVersion, info.dwMinorVersion, info.dwBuildNumber);
    return buffer;
}

std::string ExeDir() {
    wchar_t buffer[MAX_PATH]{};
    const DWORD count = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
    std::wstring path(buffer, count);
    const size_t slash = path.find_last_of(L"\\/");
    if (slash != std::wstring::npos) path.resize(slash + 1);
    return WideToUtf8(path);
}

std::string CurrentDir() {
    wchar_t buffer[MAX_PATH]{};
    const DWORD count = GetCurrentDirectoryW(MAX_PATH, buffer);
    return WideToUtf8(std::wstring(buffer, count));
}

std::string LoadedModules() {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, 0);
    if (snapshot == INVALID_HANDLE_VALUE) {
        return "snapshot failed: " + ErrorText(GetLastError());
    }
    MODULEENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    std::string result;
    if (Module32FirstW(snapshot, &entry)) {
        do {
            if (!result.empty()) result += ", ";
            result += WideToUtf8(entry.szModule);
        } while (Module32NextW(snapshot, &entry));
    }
    CloseHandle(snapshot);
    return result;
}

bool FileExists(const std::string& path) {
    return GetFileAttributesW(Utf8ToWide(path).c_str()) != INVALID_FILE_ATTRIBUTES;
}

void CheckDependency(const std::string& dir, const std::string& name) {
    // VC++/UCRT 运行库是系统 DLL，不在 exe 目录也属正常；按名字从系统路径加载。
    const std::string localPath = dir + name;
    const bool local = FileExists(localPath);
    const DWORD flags = local
                            ? (LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
                            : LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    const std::wstring toLoad = Utf8ToWide(local ? localPath : name);
    const HMODULE module = LoadLibraryExW(toLoad.c_str(), nullptr, flags);
    if (module != nullptr) {
        Log("DLL " + name + ": loaded OK (" + (local ? "local" : "system") + ")");
        FreeLibrary(module);
    } else {
        const DWORD error = GetLastError();
        Log("DLL " + name + ": load failed (local=" + (local ? "yes" : "no") + "), " +
            std::to_string(error) + " - " + ErrorText(error));
    }
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    const std::string dir = ExeDir();
    std::string logPath = dir + "vokonote_diag.log";
    if (_wfopen_s(&g_log, Utf8ToWide(logPath).c_str(), L"wb") != 0) g_log = nullptr;
    if (g_log == nullptr) {
        wchar_t temp[MAX_PATH]{};
        const DWORD count = GetTempPathW(MAX_PATH, temp);
        if (count > 0 && count < MAX_PATH) {
            logPath = WideToUtf8(std::wstring(temp)) + "vokonote_diag.log";
            if (_wfopen_s(&g_log, Utf8ToWide(logPath).c_str(), L"wb") != 0) g_log = nullptr;
        }
    }
    if (g_log == nullptr) {
        std::fwprintf(stderr, L"cannot create vokonote_diag.log\n");
        return 2;
    }

    Log("=== Vokonote diagnostics ===");
    Log("log=" + logPath);
    Log("time=" + Now());
    Log("os=" + OsVersion());
    SYSTEM_INFO systemInfo{};
    GetSystemInfo(&systemInfo);
    Log("arch=" + std::to_string(systemInfo.wProcessorArchitecture) +
        " processors=" + std::to_string(systemInfo.dwNumberOfProcessors));
    Log("exeDir=" + dir);
    Log("cwd=" + CurrentDir());
    Log("cmdline=" + WideToUtf8(GetCommandLineW()));
    Log("modules(diag)=" + LoadedModules());

    const char* required[] = {
        "Vokonote.exe",
        "onnxruntime.dll",
        "models/SenseVoiceSmall-onnx/model_quant.onnx",
        "models/SenseVoiceSmall-onnx/tokens.json",
        "models/SenseVoiceSmall-onnx/am.mvn",
        "models/silero-vad-onnx/silero_vad.onnx",
        "models/opus-mt-en-zh-onnx/onnx/encoder_model.onnx",
        "models/opus-mt-en-zh-onnx/onnx/decoder_model_merged.onnx",
        "models/opus-mt-en-zh-onnx/source_vocab.tsv",
        "models/opus-mt-en-zh-onnx/target_vocab.tsv",
    };
    for (const char* relative : required) {
        Log(std::string("file ") + relative + ": " +
            (FileExists(dir + relative) ? "OK" : "MISSING"));
    }

    const char* dependencies[] = {
        "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll",
        "ucrtbase.dll", "onnxruntime.dll",
    };
    for (const char* name : dependencies) CheckDependency(dir, name);

    const std::wstring target = Utf8ToWide(dir) + L"Vokonote.exe";
    std::wstring command = L"\"" + target + L"\"";
    for (int i = 1; i < argc; ++i) {
        command += L" \"";
        command += argv[i];
        command += L"\"";
    }
    Log("launch=" + WideToUtf8(command));

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    std::vector<wchar_t> commandBuffer(command.begin(), command.end());
    commandBuffer.push_back(L'\0');
    if (!CreateProcessW(target.c_str(), commandBuffer.data(), nullptr, nullptr,
                        FALSE, 0, nullptr, Utf8ToWide(dir).c_str(), &startup,
                        &process)) {
        const DWORD error = GetLastError();
        Log("CreateProcessW failed: " + std::to_string(error) + " - " + ErrorText(error));
        fclose(g_log);
        g_log = nullptr;
        return 3;
    }

    Log("process started, pid=" + std::to_string(process.dwProcessId));
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exitCode = 0;
    GetExitCodeProcess(process.hProcess, &exitCode);
    char codeBuffer[64];
    std::snprintf(codeBuffer, sizeof(codeBuffer), "0x%08X (%lu)", exitCode, exitCode);
    Log("process exit code=" + std::string(codeBuffer));
    if (exitCode == 0xC0000142) {
        Log("HINT: 0xc0000142 = STATUS_DLL_INIT_FAILED. Usually a missing/broken "
            "VC++ redistributable or a dependency DLL; check the DLL lines above.");
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    Log("=== end ===");
    fclose(g_log);
    g_log = nullptr;
    return exitCode == 0 ? 0 : 1;
}
