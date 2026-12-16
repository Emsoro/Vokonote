// SPDX-License-Identifier: MIT
#include "VokonoteVm.h"

#include "Widget.h"
#include "util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cwchar>
#include <ctime>
#include <fstream>
#include <functional>

namespace app {

namespace {

// The framework's IPropertyObserver callback carries only the new Value, not
// the property identity. A tiny adapter lets each binding route to its own handler.
class PropertyCallback final : public wui::IPropertyObserver {
public:
    explicit PropertyCallback(std::function<void(const wui::Value&)> fn)
        : fn_(std::move(fn)) {}
    void OnSourceChanged(const wui::Value& value) override { fn_(value); }

private:
    std::function<void(const wui::Value&)> fn_;
};

// A recogniser result carrying any CJK ideograph is treated as Chinese: the
// engine leaves such segments untranslated, so the text itself belongs on the
// translation line instead of the English line.
bool ContainsChinese(const std::wstring& text) {
    for (const wchar_t ch : text) {
        const unsigned int cp = static_cast<unsigned int>(ch);
        if ((cp >= 0x3400 && cp <= 0x4DBF) ||  // CJK Extension A
            (cp >= 0x4E00 && cp <= 0x9FFF) ||  // CJK Unified Ideographs
            (cp >= 0xF900 && cp <= 0xFAFF)) {  // Compatibility Ideographs
            return true;
        }
    }
    return false;
}

std::wstring MatchKey(const std::wstring& text) {
    std::wstring result;
    bool pendingSpace = false;
    for (wchar_t ch : text) {
        if (ch == L' ' || ch == L'\t' || ch == L'\n' || ch == L'\r') {
            pendingSpace = !result.empty();
            continue;
        }
        if (pendingSpace) { result.push_back(L' '); pendingSpace = false; }
        if (ch >= L'A' && ch <= L'Z') ch += L'a' - L'A';
        result.push_back(ch);
    }
    return result;
}

// Mirrors the framework TextBlock's greedy wrap so a row height can be derived
// from the same line breaks the paint code will use.
size_t WrappedLineCount(const std::wstring& text, float fontSize, int weight, float maxWidth) {
    wui::ITextService* svc = wui::TextSystem::Get();
    if (!svc || maxWidth <= 0 || text.empty()) return 1;
    size_t lines = 1;
    std::wstring current;
    size_t i = 0;
    while (i <= text.size()) {
        size_t end = i;
        while (end < text.size() && text[end] != L' ' && text[end] != L'\n') ++end;
        const std::wstring word = text.substr(i, end - i);
        const bool newline = end < text.size() && text[end] == L'\n';
        const std::wstring candidate = current.empty() ? word : current + L" " + word;
        if (current.empty() || svc->Measure(candidate, fontSize, weight).w <= maxWidth) {
            current = candidate;
        } else {
            ++lines;
            current = word;
        }
        if (!current.empty() && svc->Measure(current, fontSize, weight).w > maxWidth) {
            std::wstring piece;
            for (const wchar_t ch : current) {
                const std::wstring test = piece + ch;
                if (!piece.empty() && svc->Measure(test, fontSize, weight).w > maxWidth) {
                    ++lines;
                    piece = std::wstring(1, ch);
                } else {
                    piece = test;
                }
            }
            current = piece;
        }
        if (newline) {
            ++lines;
            current.clear();
        }
        if (end >= text.size()) break;
        i = end + 1;
    }
    return lines;
}

} // namespace

VokonoteVm::VokonoteVm(bool loadInBackground)
    : engine_(std::make_unique<it::Engine>()) {
    it::Log("VM: ctor begin");
    StartCommandValue.Set(std::make_shared<wui::RelayCommand>([this] { OnStart(); }));
    StopCommandValue.Set(std::make_shared<wui::RelayCommand>([this] { OnStop(); }));
    ClearCommandValue.Set(std::make_shared<wui::RelayCommand>([this] { OnClear(); }));
    TestAudioCommandValue.Set(
        std::make_shared<wui::RelayCommand>([this] { OnTestAudio(); }));
    ExportCommandValue.Set(
        std::make_shared<wui::RelayCommand>([this] { OnExport(); }));
    ToggleCommandValue.Set(std::make_shared<wui::RelayCommand>([this] {
        if (CanStop.Get()) OnStop();
        else OnStart();
    }));
    Captions.Set(std::make_shared<wui::ObservableList<CaptionRow>>());

    Make("Heading", Heading);
    Make("Status", Status);
    Make("SourceText", SourceText);
    Make("TargetText", TargetText);
    Make("CaptionText", CaptionText);
    Make("PartialEnText", PartialEnText);
    Make("PartialZhText", PartialZhText);
    Make("HasPartial", HasPartial);
    Make("Detail", Detail);
    Make("ToggleText", ToggleText);
    Make("LatencyText", LatencyText);
    Make("ProgressText", ProgressText);
    Make("ProgressPercent", ProgressPercent);
    Make("Captions", Captions);
    Make("CaptionScroll", CaptionScroll);
    Make("CaptionScrollMax", CaptionScrollMax);
    Make("CaptionViewportWidth", CaptionViewportWidth);
    Make("CaptionItemHeight", CaptionItemHeight);
    Make("IsMicSelected", IsMicSelected);
    Make("IsSystemSelected", IsSystemSelected);
    Make("IsBothSelected", IsBothSelected);
    Make("ListeningProgress", ListeningProgress);
    Make("Level", Level);
    Make("LevelText", LevelText);
    Make("VadStatus", VadStatus);
    Make("SegmentCount", SegmentCount);
    Make("AudioSourceIndex", AudioSourceIndex);
    Make("AutoTranslateEnabled", AutoTranslateEnabled);
    Make("CanStart", CanStart);
    Make("CanStop", CanStop);
    Make("StartCommand", StartCommandValue);
    Make("StopCommand", StopCommandValue);
    Make("ClearCommand", ClearCommandValue);
    Make("TestAudioCommand", TestAudioCommandValue);
    Make("ExportCommand", ExportCommandValue);
    Make("ToggleCommand", ToggleCommandValue);

    auto watch = [this](auto& property, auto handler) {
        auto callback = std::make_unique<PropertyCallback>(std::move(handler));
        property.Subscribe(callback.get());
        observers_.push_back(std::move(callback));
    };
    watch(AudioSourceIndex, [this](const wui::Value&) { OnSourceChanged({}); });
    watch(IsMicSelected, [this](const wui::Value&) { OnSourceFlagsChanged({}); });
    watch(IsSystemSelected, [this](const wui::Value&) { OnSourceFlagsChanged({}); });
    watch(IsBothSelected, [this](const wui::Value&) { OnSourceFlagsChanged({}); });
    watch(AutoTranslateEnabled, [this](const wui::Value&) { OnAutoTranslateChanged({}); });
    watch(CaptionScroll, [this](const wui::Value& value) {
        // The control publishes its offset here (wheel, drag or our own follow).
        // Only a position at the end counts as "following"; anywhere else is the
        // reader browsing history and must not be yanked back by new captions.
        const double max = CaptionScrollMax.Get();
        // Wheel and thumb drags rarely land on an exact pixel, so a small
        // tolerance still counts as "parked at the end".
        followCaptionEnd_ = max <= 0.0 || value.num >= max - 8.0;
        LogCaptionState(followCaptionEnd_ ? "scroll@end" : "scroll");
    });
    watch(CaptionScrollMax, [this](const wui::Value&) {
        // Logging only. Driving ScrollOffset from here created a feedback loop:
        // setting 1e9 re-laid out the list, which published a different max,
        // which set 1e9 again... The control now keeps toend on its own.
        LogCaptionState("max");
    });
    watch(CaptionViewportWidth, [this](const wui::Value&) {
        // The control publishes width from Arrange; writing ItemHeight here would
        // invalidate layout from inside layout. Defer to the frame hook.
        captionHeightDirty_ = true;
        LogCaptionState("viewport");
    });

    // Normal start: load models in the background so the window opens at once.
    // --selftest exits immediately, so it must finish loading synchronously
    // (joining a thread while ORT creates its thread pool deadlocks on exit).
    if (loadInBackground)
        loader_ = std::thread([this] { InitializeEngine(); });
    else
        InitializeEngine();
    it::Log("VM: ctor end");
}

VokonoteVm::~VokonoteVm() {
    it::Log("VM: dtor begin");
    if (loader_.joinable()) loader_.join();
    if (engine_) engine_->Stop();
    it::Log("VM: dtor end");
}

void VokonoteVm::InitializeEngine() {
    const std::string root = it::JoinPath(it::ExeDirUtf8(), "models");
    const bool ok = engine_->Initialize(root);
    std::string message;
    if (ok) {
        message = "模型就绪 — 可以选择音频来源并开始";
    } else {
        message = "模型加载失败，请查看 vokonote.log";
        it::Log("VM: engine initialization failed");
    }
    it::Engine::Result result;
    result.type = it::Engine::Result::Type::Status;
    result.message = message;
    result.phase = ok ? it::Engine::Result::StatusPhase::Info
                      : it::Engine::Result::StatusPhase::Error;
    PostResult(std::move(result));
}

std::vector<std::wstring> VokonoteVm::SplitSentences(const std::wstring& text) {
    std::vector<std::wstring> pieces;
    std::wstring current;
    for (wchar_t c : text) {
        current.push_back(c);
        if (c == L'.' || c == L'!' || c == L'?') {
            const size_t end = current.find_last_not_of(L" \t\r\n");
            if (end != std::wstring::npos) pieces.push_back(current.substr(0, end + 1));
            current.clear();
        }
    }
    const size_t end = current.find_last_not_of(L" \t\r\n");
    if (end != std::wstring::npos) pieces.push_back(current.substr(0, end + 1));

    // Let the text control wrap at its real width. Forcing a break every ten
    // words split clauses in the middle and made the preview look truncated.
    return pieces;
}

std::wstring VokonoteVm::JoinLines(const std::deque<std::wstring>& lines) {
    std::wstring out;
    for (const auto& line : lines) {
        if (!out.empty()) out += L"\n";
        out += line;
    }
    return out;
}

void VokonoteVm::ClearPartial() {
    partialEnglishLines_.clear();
    partialChineseLines_.clear();
    partialSource_.clear();
    lastPartialTranslation_.clear();
    PartialEnText.Set(L"");
    PartialZhText.Set(L"");
    HasPartial.Set(false);
}

void VokonoteVm::AppendPreview(const it::Engine::Result& result) {
    if (result.clearPreview) {
        ClearPartial();
        return;
    }
    const std::wstring source = it::Utf8ToWide(result.source);
    const std::wstring target = it::Utf8ToWide(result.target);
    if (!source.empty()) partialSource_ = source;
    if (!partialSource_.empty()) {
        const auto lines = SplitSentences(partialSource_);
        partialEnglishLines_.clear();
        const size_t begin = lines.size() > 4 ? lines.size() - 4 : 0;
        for (size_t i = begin; i < lines.size(); ++i)
            partialEnglishLines_.push_back(lines[i]);
    }
    // The engine re-translates the preview whenever its English text changes,
    // so each target is a fresh translation of the whole visible preview.
    // Replace the old Chinese instead of stacking stale lines on top of it.
    if (!target.empty() && target != lastPartialTranslation_) {
        partialChineseLines_.clear();
        partialChineseLines_.push_back(target);
        lastPartialTranslation_ = target;
    }
    PartialEnText.Set(JoinLines(partialEnglishLines_));
    PartialZhText.Set(JoinLines(partialChineseLines_));
    HasPartial.Set(!partialEnglishLines_.empty() || !partialChineseLines_.empty());
}

void VokonoteVm::UpdateCaptionItemHeight() {
    auto items = std::static_pointer_cast<wui::ObservableList<CaptionRow>>(Captions.Get());
    wui::ITextService* svc = wui::TextSystem::Get();
    const float metaH = svc ? svc->LineHeight(10.0f) : 13.0f;
    const float enH = svc ? svc->LineHeight(12.0f) : 16.0f;
    const float zhH = svc ? svc->LineHeight(17.0f) : 22.0f;
    // Leave room for the StackPanel Spacing=2 and a bottom gap large enough for
    // CJK descenders, otherwise the last translation line clips at the row edge.
    float height = metaH + 2.0f + zhH + 6.0f;
    if (items && CaptionViewportWidth.Get() > 0) {
        // Text sits behind the row template's 3-dip accent column plus the
        // StackPanel's 12-dip left margin; wrapping must use the same width as
        // the TextBlocks or the estimate loses a line and the row clips.
        const float textWidth = std::max(40.0f,
                                         static_cast<float>(CaptionViewportWidth.Get()) - 15.0f);
        for (size_t i = 0; i < items->Count(); ++i) {
            const auto row = items->At(i);
            if (!row) continue;
            float rowHeight = metaH + 2.0f;
            if (row->HasEnglish.Get()) {
                const size_t lines = WrappedLineCount(row->En.Get(), 12.0f, wui::WeightNormal,
                                                      textWidth);
                rowHeight += static_cast<float>(lines) * enH + 2.0f;
            }
            const size_t zhLines = WrappedLineCount(row->Zh.Get(), 17.0f, wui::WeightBold,
                                                    textWidth);
            rowHeight += static_cast<float>(zhLines) * zhH + 6.0f;
            height = std::max(height, rowHeight);
        }
    }
    CaptionItemHeight.Set(std::ceil(static_cast<double>(height)));
    LogCaptionState("height");
}

void VokonoteVm::LogCaptionState(const char* event) const {
    size_t count = 0;
    if (auto items = std::static_pointer_cast<wui::ObservableList<CaptionRow>>(Captions.Get())) {
        count = items->Count();
    }
    it::Log(std::string("caption ") + event +
            " count=" + std::to_string(count) +
            " offset=" + std::to_string(CaptionScroll.Get()) +
            " max=" + std::to_string(CaptionScrollMax.Get()) +
            " rowH=" + std::to_string(CaptionItemHeight.Get()) +
            " viewportW=" + std::to_string(CaptionViewportWidth.Get()));
}

void VokonoteVm::PostResult(it::Engine::Result result) {
    {
        std::lock_guard<std::mutex> guard(resultsMutex_);
        results_.push_back(std::move(result));
    }
    // The host's per-frame hook drains results on the UI thread; property
    // sources are not thread-safe, so never write them from the worker.
}

bool VokonoteVm::DrainResults() {
    std::deque<it::Engine::Result> pending;
    {
        std::lock_guard<std::mutex> guard(resultsMutex_);
        pending.swap(results_);
    }
    bool changed = false;
    while (!pending.empty()) {
        const it::Engine::Result& result = pending.front();
        if (result.type == it::Engine::Result::Type::Status) {
            Status.Set(it::Utf8ToWide(result.message));
            ListeningProgress.Set(0.0);
            using Phase = it::Engine::Result::StatusPhase;
            const bool readyToStart = engine_ && engine_->Ready() &&
                                      AudioSourceIndex.Get() >= 0;
            // Button state follows the session phase carried by the status,
            // not words in the message. "识别失败" is a skipped segment while
            // capture is still running, so Start must stay disabled.
            switch (result.phase) {
            case Phase::Active:
                CanStart.Set(false);
                CanStop.Set(true);
                ToggleText.Set(L"停止");
                break;
            case Phase::Inactive:
            case Phase::Error:
                CanStart.Set(readyToStart);
                CanStop.Set(false);
                ToggleText.Set(L"开始监听");
                break;
            case Phase::Info:
            default: {
                const bool running = engine_ && engine_->Running();
                CanStop.Set(running);
                CanStart.Set(!running && readyToStart);
                ToggleText.Set(running ? L"停止" : L"开始监听");
                break;
            }
            }
        } else if (result.type == it::Engine::Result::Type::Partial) {
            AppendPreview(result);
        } else {
            ClearPartial();
            const std::wstring source = it::Utf8ToWide(result.source);
            const std::wstring target = it::Utf8ToWide(result.target);
            const bool sourceIsChinese = ContainsChinese(source);
            const auto isBlank = [](const std::wstring& text) {
                return text.find_first_not_of(L" \t\r\n") == std::wstring::npos;
            };
            const std::wstring enText = sourceIsChinese ? std::wstring() : source;
            const std::wstring zhText = sourceIsChinese
                                            ? source
                                            : (target.empty() ? L"（无需翻译）" : target);
            const bool hasVisibleText = !(isBlank(enText) && isBlank(zhText));
            sourceLog_ += source + L"\n";
            targetLog_ += target + L"\n";
            // Keep only the last dozen lines so the text blocks stay readable.
            auto trim = [](std::wstring& text) {
                size_t lines = 0;
                for (size_t i = text.size(); i > 0; --i) {
                    if (text[i - 1] == L'\n') {
                        ++lines;
                        if (lines == 12) { text.erase(0, i); return; }
                    }
                }
            };
            trim(sourceLog_);
            trim(targetLog_);
            SourceText.Set(sourceLog_);
            TargetText.Set(targetLog_);
            // Single-column subtitles: English first, the Chinese translation
            // on the next line, then a blank line before the next segment.
            if (target.empty()) captionLog_ += source + L"\n\n";
            else captionLog_ += source + L"\n" + target + L"\n\n";
            auto trimCaption = [](std::wstring& text) {
                size_t lines = 0;
                for (size_t i = text.size(); i > 0; --i) {
                    if (text[i - 1] == L'\n') {
                        ++lines;
                        if (lines == 30) { text.erase(0, i); return; }
                    }
                }
            };
            trimCaption(captionLog_);
            CaptionText.Set(captionLog_);

            // Structured rows for the redesigned caption list. Keep a bounded
            // history so the control has something to scroll; the VM only follows
            // new rows while the reader is still parked at the bottom.
            auto items = std::static_pointer_cast<wui::ObservableList<CaptionRow>>(Captions.Get());
            if (items && hasVisibleText) {
                // A later ASR window often revises the tail of what was just
                // promoted. Replace those few rows instead of stacking an old
                // and a corrected version of the same sentence.
                const std::wstring matchKey = MatchKey(sourceIsChinese ? zhText : enText);
                if (matchKey.size() >= 12) {
                    size_t replaceFrom = items->Count();
                    const size_t lookBack = std::min<size_t>(5, items->Count());
                    for (size_t i = 0; i < lookBack; ++i) {
                        const size_t index = items->Count() - 1 - i;
                        auto oldRow = items->At(index);
                        if (!oldRow) break;
                        const std::wstring oldKey =
                            MatchKey(sourceIsChinese ? oldRow->Zh.Get() : oldRow->En.Get());
                        if (oldKey.size() >= 12 &&
                            matchKey.find(oldKey) != std::wstring::npos) {
                            replaceFrom = index;
                        }
                    }
                    while (items->Count() > replaceFrom)
                        items->RemoveAt(items->Count() - 1);
                }
                if (items->Count() > 0) {
                    auto previous = items->At(items->Count() - 1);
                    if (previous) previous->IsLatest.Set(false);
                }
                auto row = std::make_shared<CaptionRow>();
                const std::time_t now = std::time(nullptr);
                std::tm local{};
                localtime_s(&local, &now);
                wchar_t stamp[48];
                std::swprintf(stamp, 48, L"%02d:%02d:%02d · %ls",
                              local.tm_hour, local.tm_min, local.tm_sec,
                              sourceIsChinese ? L"ZH" : L"EN → ZH");
                row->Meta.Set(stamp);
                row->HasEnglish.Set(!enText.empty());
                row->En.Set(enText);
                row->Zh.Set(zhText);
                row->IsLatest.Set(true);
                items->Add(row);
                LogCaptionState("add");
                if (items->Count() > kCaptionHistoryLimit) {
                    items->RemoveAt(0);
                    // Dropping the oldest row shifts every visible row up by one.
                    // Compensate only when browsing history; a follower is already
                    // pinned to ScrollMax by the ScrollMax observer above.
                    if (!followCaptionEnd_) {
                        const double rowHeight = CaptionItemHeight.Get();
                        const double offset = CaptionScroll.Get();
                        if (offset > rowHeight)
                            CaptionScroll.Set(offset - rowHeight);
                        else
                            CaptionScroll.Set(0.0);
                    }
                    LogCaptionState("trim");
                }
                UpdateCaptionItemHeight();
            }

            wchar_t buffer[192];
            swprintf(buffer, 192, L"端到端 %llu ms · 丢句 %d · 模型 Moonshine / Opus-MT",
                     static_cast<unsigned long long>(result.latencyMs), result.dropped);
            Detail.Set(buffer);
            wchar_t latency[32];
            std::swprintf(latency, 32, L"%llu ms",
                          static_cast<unsigned long long>(result.latencyMs));
            LatencyText.Set(latency);
            ListeningProgress.Set(1.0);
        }
        changed = true;
        pending.pop_front();
    }
    // Live feedback: audio level, VAD state and the number of cut sentences.
    // These come from atomics on the worker threads, but are written into
    // ObservableProperty only here, on the UI thread.
    const int levelPercent = static_cast<int>(std::lround(engine_->CurrentLevel() * 100.0));
    if (levelPercent != lastLevel_) {
        lastLevel_ = levelPercent;
        Level.Set(engine_->CurrentLevel());
        wchar_t meter[64];
        swprintf(meter, 64, L"输入电平 %d%%", levelPercent);
        LevelText.Set(meter);
        changed = true;
    }
    const bool speaking = engine_->InSpeech();
    if (speaking != lastSpeaking_) {
        lastSpeaking_ = speaking;
        VadStatus.Set(speaking ? L"● 检测到语音" : L"○ 静音 / 等待语音");
        changed = true;
    }
    const int segments = engine_->SegmentCount();
    if (segments != lastSegmentCount_) {
        lastSegmentCount_ = segments;
        SegmentCount.Set(segments);
        changed = true;
    }
    if (captionHeightDirty_) {
        captionHeightDirty_ = false;
        UpdateCaptionItemHeight();
    }
    return changed;
}

void VokonoteVm::OnStart() {
    if (!engine_->Ready()) {
        Status.Set(L"模型仍在加载，请稍候…");
        return;
    }
    ClearPartial();
    const int index = AudioSourceIndex.Get();
    if (index < 0) {
        Status.Set(L"请先选择音频来源");
        return;
    }
    Status.Set(L"正在启动音频采集…");
    const auto kind = index == 0 ? it::AudioSource::Kind::Microphone
                                 : index == 1 ? it::AudioSource::Kind::System
                                              : it::AudioSource::Kind::Both;
    std::string error;
    if (!engine_->Start(kind, [this](it::Engine::Result result) {
            PostResult(std::move(result));
        }, error)) {
        Status.Set(it::Utf8ToWide("启动失败：" + error));
        CanStart.Set(true);
        CanStop.Set(false);
        ToggleText.Set(L"开始监听");
        it::Log("audio start failed: " + error);
    } else {
        CanStart.Set(false);
        CanStop.Set(true);
        ToggleText.Set(L"停止");
    }
}

void VokonoteVm::OnStop() {
    ClearPartial();
    engine_->Stop();
    Status.Set(L"已停止");
    ListeningProgress.Set(0.0);
    CanStart.Set(true);
    CanStop.Set(false);
    ToggleText.Set(L"开始监听");
}

void VokonoteVm::OnClear() {
    ClearPartial();
    sourceLog_.clear();
    targetLog_.clear();
    captionLog_.clear();
    SourceText.Set(L"");
    TargetText.Set(L"");
    CaptionText.Set(L"");
    Detail.Set(L"");
    LatencyText.Set(L"—");
    auto items = std::static_pointer_cast<wui::ObservableList<CaptionRow>>(Captions.Get());
    if (items) items->Clear();
    followCaptionEnd_ = true;
    CaptionScroll.Set(0.0);
    UpdateCaptionItemHeight();
}

void VokonoteVm::OnTestAudio() {
    if (!engine_->Ready()) {
        Status.Set(L"模型仍在加载，请稍候…");
        return;
    }
    ClearPartial();
    const std::string path = it::JoinPath(it::ExeDirUtf8(),
                                          "models/test_output.wav");
    Status.Set(L"正在载入测试音频…");
    std::string error;
    if (!engine_->StartFile(path, [this](it::Engine::Result result) {
            PostResult(std::move(result));
        }, error)) {
        Status.Set(it::Utf8ToWide("测试音频失败：" + error));
        CanStart.Set(true);
        CanStop.Set(false);
        ToggleText.Set(L"开始监听");
        it::Log("test audio failed: " + error);
    } else {
        CanStart.Set(false);
        CanStop.Set(true);
        ToggleText.Set(L"停止");
    }
}

void VokonoteVm::OnExport() {
    if (captionLog_.empty() && sourceLog_.empty()) {
        Status.Set(L"没有可导出的字幕");
        return;
    }
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_s(&local, &now);
    wchar_t stamp[64];
    std::wcsftime(stamp, 64, L"%Y%m%d_%H%M%S", &local);
    const std::wstring name = L"字幕导出_" + std::wstring(stamp) + L".txt";
    const std::wstring path = it::Utf8ToWide(it::JoinPath(it::ExeDirUtf8(),
                                                          it::WideToUtf8(name)));
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        Status.Set(L"导出失败：无法写入 " + name);
        return;
    }
    const std::string header = "Vokonote transcript\n\n";
    file.write(header.data(), static_cast<std::streamsize>(header.size()));
    const std::string captions = it::WideToUtf8(captionLog_);
    file.write(captions.data(), static_cast<std::streamsize>(captions.size()));
    const std::string footer = "\n\n--- English source ---\n" + it::WideToUtf8(sourceLog_);
    file.write(footer.data(), static_cast<std::streamsize>(footer.size()));
    file.close();
    Status.Set(L"已导出：" + name);
}

void VokonoteVm::OnSourceChanged(const wui::Value&) {
    // Keep the three segmented buttons in sync with the single source index.
    if (!updatingSource_) {
        updatingSource_ = true;
        const int index = AudioSourceIndex.Get();
        IsMicSelected.Set(index == 0);
        IsSystemSelected.Set(index == 1);
        IsBothSelected.Set(index == 2);
        updatingSource_ = false;
    }
    const int index = AudioSourceIndex.Get();
    if (index < 0) {
        // No source selected: capture must stop, and starting is disabled.
        ClearPartial();
        if (engine_ && engine_->Running()) engine_->Stop();
        CanStart.Set(false);
        CanStop.Set(false);
        ToggleText.Set(L"开始监听");
        Status.Set(L"请先选择音频来源");
        return;
    }
    CanStart.Set(engine_ && engine_->Ready());
    // Switching while listening restarts capture with the new source.
    if (engine_ && engine_->Running()) {
        const auto kind = index == 0 ? it::AudioSource::Kind::Microphone
                                     : index == 1 ? it::AudioSource::Kind::System
                                                  : it::AudioSource::Kind::Both;
        std::string error;
        if (!engine_->Start(kind, [this](it::Engine::Result result) {
                PostResult(std::move(result));
            }, error)) {
            Status.Set(it::Utf8ToWide("切换音频来源失败：" + error));
        } else {
            Status.Set(std::wstring(L"音频来源：") + it::Utf8ToWide(
                it::AudioSource::KindName(kind)));
        }
    }
}

void VokonoteVm::OnSourceFlagsChanged(const wui::Value&) {
    const bool mic = IsMicSelected.Get();
    const bool system = IsSystemSelected.Get();
    const bool both = IsBothSelected.Get();
    // Which button did the user just touch? A rising edge is a selection; a
    // falling edge on the only lit button means "no source".
    const int clicked = (both && !prevBoth_)    ? 2
                        : (system && !prevSystem_) ? 1
                        : (mic && !prevMic_)       ? 0
                                                   : -1;
    prevMic_ = mic;
    prevSystem_ = system;
    prevBoth_ = both;
    if (updatingSource_) return;

    // Exclusive-or-none: at most one button may stay lit, and unchecking the
    // lit one is allowed (no highlight, no capture source).
    const int index = clicked >= 0 ? clicked : -1;
    updatingSource_ = true;
    IsMicSelected.Set(index == 0);
    IsSystemSelected.Set(index == 1);
    IsBothSelected.Set(index == 2);
    updatingSource_ = false;
    AudioSourceIndex.Set(index); // triggers restart/stop logic
}

void VokonoteVm::OnAutoTranslateChanged(const wui::Value&) {
    if (engine_) engine_->SetAutoTranslate(AutoTranslateEnabled.Get());
}

} // namespace app
