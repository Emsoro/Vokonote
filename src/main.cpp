// SPDX-License-Identifier: MIT
// Vokonote — offline simultaneous interpreter. Pure C++: Werfs UI + ONNX Runtime.
#include "VokonoteVm.h"
#include "SampleHost.h"
#include "util.h"

#include <windows.h>
#include <shellscalingapi.h>

#include <algorithm>
#include <memory>

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    // Must be set before GetDpiForSystem(), otherwise it reports a virtualised
    // 96 and the window would be created twice as large as the screen.
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    it::Log("main: starting");
    const bool selfTest = std::wstring(GetCommandLineW()).find(L"--selftest") !=
                          std::wstring::npos;
    auto vm = std::make_shared<app::VokonoteVm>(!selfTest);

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
    const float maxH = std::max(320.0f, (screenH - 130.0f) / dpiScale);
    options.widthDip = std::min(1180.0f, maxW);
    options.heightDip = std::min(760.0f, maxH);
    // The inference threads push results into the VM's queue; the host drains
    // it on the UI thread once per frame so property sources stay single-threaded.
    options.onFrame = [vm](float) { return vm->DrainResults(); };

    it::Log("main: entering RunSample");
    const int code = sample::RunSample(instance, options,
                                       std::static_pointer_cast<wui::RefObject>(vm));
    it::Log("main: RunSample returned " + std::to_string(code));
    return code;
}
