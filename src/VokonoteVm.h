// SPDX-License-Identifier: MIT
#pragma once

#include "Mvvm.h"
#include "engine.h"

#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace app {

// One structured row in the live caption list (meta / English / Chinese).
class CaptionRow final : public wui::ObservableObject {
public:
    CaptionRow() {
        Make("Meta", Meta);
        Make("En", En);
        Make("HasEnglish", HasEnglish);
        Make("Zh", Zh);
        Make("IsLatest", IsLatest);
    }

    wui::ObservableProperty<std::wstring> Meta{"Meta", L""};
    wui::ObservableProperty<std::wstring> En{"En", L""};
    wui::ObservableProperty<bool> HasEnglish{"HasEnglish", false};
    wui::ObservableProperty<std::wstring> Zh{"Zh", L""};
    wui::ObservableProperty<bool> IsLatest{"IsLatest", false};
};

// The page's ViewModel. All properties are ordinary Werfs ObservableProperty
// instances, so the page uses the same bindings as any other C++ sample. The
// engine pushes results from its worker threads through PostResult(), which
// marshals them onto the UI thread before touching any property.
class VokonoteVm final : public wui::ObservableObject {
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
    wui::ObservableProperty<std::wstring> PartialEnText{"PartialEnText", L""};
    wui::ObservableProperty<std::wstring> PartialZhText{"PartialZhText", L""};
    wui::ObservableProperty<bool> HasPartial{"HasPartial", false};
    wui::ObservableProperty<std::wstring> Detail{"Detail", L""};
    wui::ObservableProperty<std::wstring> ToggleText{"ToggleText", L"开始监听"};
    wui::ObservableProperty<std::wstring> LatencyText{"LatencyText", L"—"};
    wui::ObservableProperty<std::wstring> ProgressText{"ProgressText", L"100%"};
    wui::ObservableProperty<double> ProgressPercent{"ProgressPercent", 1.0};
    wui::ObservableProperty<wui::RefPtr> Captions{"Captions"};
    wui::ObservableProperty<double> CaptionScroll{"CaptionScroll", 0.0};
    wui::ObservableProperty<double> CaptionScrollMax{"CaptionScrollMax", 0.0};
    wui::ObservableProperty<double> CaptionViewportWidth{"CaptionViewportWidth", 0.0};
    wui::ObservableProperty<double> CaptionItemHeight{"CaptionItemHeight", 56.0};
    wui::ObservableProperty<bool> IsMicSelected{"IsMicSelected", true};
    wui::ObservableProperty<bool> IsSystemSelected{"IsSystemSelected", false};
    wui::ObservableProperty<bool> IsBothSelected{"IsBothSelected", false};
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
    wui::ObservableProperty<wui::RefPtr> ToggleCommandValue{"ToggleCommand"};

private:
    void OnStart();
    void OnStop();
    void OnClear();
    void OnTestAudio();
    void OnExport();
    void OnSourceChanged(const wui::Value& value);
    void OnSourceFlagsChanged(const wui::Value& value);
    void OnAutoTranslateChanged(const wui::Value& value);
    void UpdateCaptionItemHeight();
    void ClearPartial();
    void AppendPreview(const it::Engine::Result& result);
    static std::vector<std::wstring> SplitSentences(const std::wstring& text);
    static std::wstring JoinLines(const std::deque<std::wstring>& lines);
    void LogCaptionState(const char* event) const;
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
    // Live preview: up to 4 English clauses and 2 Chinese translations.
    std::deque<std::wstring> partialEnglishLines_;
    std::deque<std::wstring> partialChineseLines_;
    std::wstring partialSource_;
    std::wstring lastPartialTranslation_;
    // Sticky follow: only auto-scroll when the reader is already at the bottom.
    // A wheel/drag away detaches; returning to the bottom re-attaches.
    bool followCaptionEnd_ = true;
    bool captionHeightDirty_ = true;
    static constexpr size_t kCaptionHistoryLimit = 1000;
    int lastLevel_ = -1;
    bool lastSpeaking_ = false;
    int lastSegmentCount_ = -1;
    bool updatingSource_ = false;
    // Last seen toggle states, used to tell which button the user just clicked
    // (a new true) from one they unchecked; the selector is exclusive-or-none.
    bool prevMic_ = true;
    bool prevSystem_ = false;
    bool prevBoth_ = false;
    std::vector<std::unique_ptr<wui::IPropertyObserver>> observers_;
};

} // namespace app
