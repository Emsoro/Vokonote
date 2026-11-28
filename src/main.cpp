// SPDX-License-Identifier: MIT
// Vokonote — offline simultaneous interpreter. Pure C++: Werfs UI + ONNX Runtime.
#include "VokonoteVm.h"
#include "SampleHost.h"
#include "util.h"
#include "Resources.h"
#include "Waml.h"
#include "Diagnostics.h"

#include <windows.h>
#include <shellscalingapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <cstdio>
#include <memory>

namespace {

// Surface WAML binding failures in vokonote.log instead of silently ignoring them.
class LogBindingErrors final : public wui::IBindingDiagnostics {
public:
    void OnBindingError(std::string_view scope, std::string_view path,
                        std::string_view message) override {
        it::Log("binding error: scope=" + std::string(scope) + " path=" +
                std::string(path) + " msg=" + std::string(message));
    }
};

std::string CurrentDirUtf8() {
    wchar_t buffer[MAX_PATH]{};
    const DWORD count = GetCurrentDirectoryW(MAX_PATH, buffer);
    return it::WideToUtf8(std::wstring(buffer, count));
}

std::string OsVersionUtf8() {
    using RtlGetVersionFn = LONG(WINAPI*)(RTL_OSVERSIONINFOW*);
    auto fn = reinterpret_cast<RtlGetVersionFn>(
        GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion"));
    if (fn == nullptr) return "unknown";
    RTL_OSVERSIONINFOW info{};
    info.dwOSVersionInfoSize = sizeof(info);
    if (fn(&info) != 0) return "unknown";
    char buffer[96];
    std::snprintf(buffer, sizeof(buffer), "%lu.%lu build %lu", info.dwMajorVersion,
                  info.dwMinorVersion, info.dwBuildNumber);
    return buffer;
}

std::string LoadedModulesUtf8() {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return "snapshot failed";
    MODULEENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    std::string result;
    if (Module32FirstW(snapshot, &entry)) {
        do {
            if (!result.empty()) result += ", ";
            result += it::WideToUtf8(entry.szModule);
        } while (Module32NextW(snapshot, &entry));
    }
    CloseHandle(snapshot);
    return result;
}

} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    // Must be set before GetDpiForSystem(), otherwise it reports a virtualised
    // 96 and the window would be created twice as large as the screen.
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    it::Log("main: starting");
    it::Log("main: pid=" + std::to_string(GetCurrentProcessId()));
    it::Log("main: exeDir=" + it::ExeDirUtf8());
    it::Log("main: cwd=" + CurrentDirUtf8());
    it::Log("main: os=" + OsVersionUtf8());
    it::Log("main: cmdline=" + it::WideToUtf8(GetCommandLineW()));
    it::Log("main: modules(start)=" + LoadedModulesUtf8());

    const bool selfTest = std::wstring(GetCommandLineW()).find(L"--selftest") !=
                          std::wstring::npos;
    auto vm = std::make_shared<app::VokonoteVm>(!selfTest);
    it::Log("main: VM constructed");
    it::Log("main: modules(after VM)=" + LoadedModulesUtf8());

    sample::HostOptions options;
    // WAML 已作为 WAML_DOC#1 资源编译进 exe，交付时无需附带 .waml 文件。
    // relativePath 仅供开发机用 WUI_WAML_DIR / WUI_WAML_LOOSE_FILES 覆盖时找松散文件。
    options.resourceType = L"WAML_DOC";
    options.resourceId = 1;
    options.relativePath = "Vokonote.waml";
    options.title = L"Vokonote — 离线同声传译（SenseVoice + Silero VAD + opus-mt）";
    // Prefer a generous window, but clamp it to the actual screen so the status
    // strip is never cut off by the display edge on small/remote desktops.
    UINT dpiX = 96, dpiY = 96;
    HMONITOR monitor = MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
    if (monitor != nullptr &&
        SUCCEEDED(GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &dpiX, &dpiY))) {
        // Use the monitor value; GetDpiForSystem can still report a virtualised
        // 96 before the host sets process DPI awareness.
    }
    const float dpiScale = std::max(1.0f, static_cast<float>(std::max(dpiX, dpiY)) / 96.0f);
    const float screenW = static_cast<float>(GetSystemMetrics(SM_CXSCREEN));
    const float screenH = static_cast<float>(GetSystemMetrics(SM_CYSCREEN));
    const float maxW = std::max(420.0f, (screenW - 80.0f) / dpiScale);
    const float maxH = std::max(320.0f, (screenH - 70.0f) / dpiScale);
    options.widthDip = std::min(1180.0f, maxW);
    options.heightDip = std::min(820.0f, maxH);
    // The inference threads push results into the VM's queue; the host drains
    // it on the UI thread once per frame so property sources stay single-threaded.
    options.onFrame = [vm](float) { return vm->DrainResults(); };

    LogBindingErrors bindingErrors;
    wui::SetBindingDiagnostics(&bindingErrors);

    if (selfTest) {
        auto loaded = wui::LoadWaml(L"WAML_DOC", 1, "Vokonote.waml");
        if (!loaded.ok) {
            it::Log("WAML load failed: " + loaded.error);
        } else {
            wui::ParseOptions parseOptions;
            parseOptions.fileName = loaded.FileName();
            wui::DiagnosticBag diagnostics;
            auto compiled = wui::CompileWaml(loaded.text, parseOptions, diagnostics);
            it::Log(std::string("WAML compile ") + (compiled ? "ok" : "FAILED") +
                    ": " + diagnostics.ToText());
        }
    }

    it::Log("main: entering RunSample");
    const int code = sample::RunSample(instance, options,
                                       std::static_pointer_cast<wui::RefObject>(vm));
    it::Log("main: RunSample returned " + std::to_string(code));
    // Static ONNX Runtime keeps global state whose CRT destructor can crash the
    // process on exit (0xC0000374). All work is finished here, so end the process
    // directly instead of running global destructors.
    ExitProcess(static_cast<UINT>(code));
}
