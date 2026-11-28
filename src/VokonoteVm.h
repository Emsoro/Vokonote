// SPDX-License-Identifier: MIT
#pragma once

#include "Mvvm.h"
#include "engine.h"

#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace app {

// The page's ViewModel. All properties are ordinary Werfs ObservableProperty
// instances, so the page uses the same bindings as any other C++ sample. The
// engine pushes results from its worker threads through PostResult(), which
// marshals them onto the UI thread before touching any property.
class VokonoteVm final : public wui::ObservableObject, private wui::IPropertyObserver {
public:
    explicit VokonoteVm(bool loadInBackground = true);
    ~VokonoteVm() override;

    void PostResult(it::Engine::Result result);
    void SetHwnd(void* hwnd) { hwnd_ = hwnd; }

    // Called on the UI thread by the host's onFrame hook. Returns true when a
    // property changed and the page needs repainting.
    bool DrainResults();

    wui::ObservableProperty<std::wstring> Heading{"Heading", L"Vokonote — 离线同声传译"};
    wui::ObservableProperty<std::wstring> Status{"Status", L"正在加载模型…"};
    wui::ObservableProperty<std::wstring> SourceText{"SourceText", L""};
    wui::ObservableProperty<std::wstring> TargetText{"TargetText", L""};
    wui::ObservableProperty<std::wstring> CaptionText{"CaptionText", L""};
    wui::ObservableProperty<std::wstring> Detail{"Detail", L""};
    wui::ObservableProperty<double> ListeningProgress{"ListeningProgress", 0.0};
    wui::ObservableProperty<double> Level{"Level", 0.0};
    wui::ObservableProperty<std::wstring> LevelText{"LevelText", L"电平 —"};
    wui::ObservableProperty<std::wstring> VadStatus{"VadStatus", L"静音"};
    wui::ObservableProperty<int> SegmentCount{"SegmentCount", 0};
    wui::ObservableProperty<int> AudioSourceIndex{"AudioSourceIndex", 0};
    wui::ObservableProperty<bool> AutoTranslateEnabled{"AutoTranslateEnabled", true};
    wui::ObservableProperty<bool> CanStart{"CanStart", true};
    wui::ObservableProperty<bool> CanStop{"CanStop", false};
    wui::ObservableProperty<wui::RefPtr> StartCommandValue{"StartCommand"};
    wui::ObservableProperty<wui::RefPtr> StopCommandValue{"StopCommand"};
    wui::ObservableProperty<wui::RefPtr> ClearCommandValue{"ClearCommand"};
    wui::ObservableProperty<wui::RefPtr> TestAudioCommandValue{"TestAudioCommand"};
    wui::ObservableProperty<wui::RefPtr> ExportCommandValue{"ExportCommand"};

private:
    void OnStart();
    void OnStop();
    void OnClear();
    void OnTestAudio();
    void OnExport();
    void OnSourceChanged(const wui::Value& value);
    void OnAutoTranslateChanged(const wui::Value& value);
    void InitializeEngine();

    std::unique_ptr<it::Engine> engine_;
    std::thread loader_;
    void* hwnd_ = nullptr;
    bool initialized_ = false;
    std::deque<it::Engine::Result> results_;
    std::mutex resultsMutex_;
    std::wstring sourceLog_;
    std::wstring targetLog_;
    std::wstring captionLog_;
    int lastLevel_ = -1;
    bool lastSpeaking_ = false;
    int lastSegmentCount_ = -1;
};

} // namespace app
