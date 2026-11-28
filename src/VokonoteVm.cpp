// SPDX-License-Identifier: MIT
#include "VokonoteVm.h"

#include "util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cwchar>
#include <ctime>
#include <fstream>

namespace app {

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

    Make("Heading", Heading);
    Make("Status", Status);
    Make("SourceText", SourceText);
    Make("TargetText", TargetText);
    Make("CaptionText", CaptionText);
    Make("Detail", Detail);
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

    AudioSourceIndex.Subscribe(this);
    AutoTranslateEnabled.Subscribe(this);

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
    PostResult(std::move(result));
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
            const std::string& message = result.message;
            if (message.find("正在监听") != std::string::npos ||
                message.find("正在播放测试音频") != std::string::npos) {
                CanStart.Set(false);
                CanStop.Set(true);
            } else if (message.find("完成") != std::string::npos ||
                message.find("停止") != std::string::npos ||
                message.find("失败") != std::string::npos) {
                CanStart.Set(true);
                CanStop.Set(false);
            }
        } else {
            const std::wstring source = it::Utf8ToWide(result.source);
            const std::wstring target = it::Utf8ToWide(result.target);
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
            wchar_t buffer[192];
            swprintf(buffer, 192, L"端到端 %llu ms · 丢句 %d · 模型 SenseVoice / opus-mt",
                     static_cast<unsigned long long>(result.latencyMs), result.dropped);
            Detail.Set(buffer);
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
    return changed;
}

void VokonoteVm::OnStart() {
    if (!engine_->Ready()) {
        Status.Set(L"模型仍在加载，请稍候…");
        return;
    }
    Status.Set(L"正在启动音频采集…");
    const int index = AudioSourceIndex.Get();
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
        it::Log("audio start failed: " + error);
    } else {
        CanStart.Set(false);
        CanStop.Set(true);
    }
}

void VokonoteVm::OnStop() {
    engine_->Stop();
    Status.Set(L"已停止");
    ListeningProgress.Set(0.0);
    CanStart.Set(true);
    CanStop.Set(false);
}

void VokonoteVm::OnClear() {
    sourceLog_.clear();
    targetLog_.clear();
    captionLog_.clear();
    SourceText.Set(L"");
    TargetText.Set(L"");
    CaptionText.Set(L"");
    Detail.Set(L"");
}

void VokonoteVm::OnTestAudio() {
    if (!engine_->Ready()) {
        Status.Set(L"模型仍在加载，请稍候…");
        return;
    }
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
        it::Log("test audio failed: " + error);
    } else {
        CanStart.Set(false);
        CanStop.Set(true);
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

void VokonoteVm::OnSourceChanged(const wui::Value&) { // IPropertyObserver
    // Switching while listening restarts capture with the new source.
    if (engine_ && engine_->Running()) {
        const int index = AudioSourceIndex.Get();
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

void VokonoteVm::OnAutoTranslateChanged(const wui::Value&) {
    if (engine_) engine_->SetAutoTranslate(AutoTranslateEnabled.Get());
}

} // namespace app
