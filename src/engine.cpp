// SPDX-License-Identifier: MIT
#include "engine.h"

#include "moonshine.h"
#include "translator.h"
#include "util.h"
#include "vad.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

namespace it {
namespace {

constexpr float kVadThreshold = 0.5f;
constexpr size_t kSilenceBlocks = 9;   // ~288 ms at 32 ms/block
constexpr size_t kMinSpeechBlocks = 6;  // ~192 ms; very short slices are often misrecognised
constexpr size_t kMaxSpeechBlocks = 250; // ~8 s
constexpr size_t kPreRollSamples = 1600;  // 100 ms at 16 kHz
constexpr size_t kPostRollSamples = 960;  // 60 ms
constexpr size_t kMaxQueue = 3;

// Make-up gain for quiet capture devices. Fbank scales float samples by 32768
// and the model was trained on near-full-scale audio; a microphone usually
// arrives far below that while loopback is already close to it. Boost only,
// never attenuate, so loud system audio is left untouched.
constexpr double kAgcTargetRms = 0.12;
constexpr double kAgcGateRms = 0.006;  // do not amplify room noise during silence
constexpr double kAgcMaxGain = 12.0;
constexpr double kAgcAttack = 0.25;    // per 512-sample block
constexpr double kAgcRelease = 0.02;

std::unique_ptr<Asr> CreateAsr() {
    Log("engine: ASR backend = Moonshine streaming-medium");
    return std::make_unique<Moonshine>();
}

// The recogniser output is English; short VAD-cut utterances may still carry a
// utterances (and this quantised ONNX export ignores the language input).
// Decide from the text itself instead: translate only when it is English
// without Chinese characters, so a Chinese utterance is never written twice.
struct TextKind {
    bool english = false;
    bool otherScript = false; // Chinese / Japanese kana / Korean: never feed to the translator
};
TextKind ClassifyText(const std::string& text) {
    TextKind kind;
    size_t letters = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            ++letters;
            continue;
        }
        // Any 3-byte UTF-8 character is a CJK / kana / Hangul codepoint in the
        // languages this recogniser emits. A single one disqualifies the text
        // from English translation, even if Latin letters are also present.
        if (c >= 0xE0 && c <= 0xEF && i + 2 < text.size() &&
            (static_cast<unsigned char>(text[i + 1]) & 0xC0) == 0x80 &&
            (static_cast<unsigned char>(text[i + 2]) & 0xC0) == 0x80) {
            kind.otherScript = true;
            i += 2;
        }
    }
    kind.english = letters >= 2;
    return kind;
}

// Minimal reader for 16 kHz float32 WAV (the diagnostic audio fixture).
bool ReadFloatWav(const std::string& path, std::vector<float>& pcm) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    char header[12];
    file.read(header, 12);
    if (std::string(header, 4) != "RIFF" || std::string(header + 8, 4) != "WAVE")
        return false;
    int sampleRate = 0;
    while (true) {
        char id[4], sizeBytes[4];
        if (!file.read(id, 4) || !file.read(sizeBytes, 4)) break;
        const unsigned size = static_cast<unsigned char>(sizeBytes[0]) |
            (static_cast<unsigned char>(sizeBytes[1]) << 8) |
            (static_cast<unsigned char>(sizeBytes[2]) << 16) |
            (static_cast<unsigned char>(sizeBytes[3]) << 24);
        const std::string chunk(id, 4);
        if (chunk == "fmt ") {
            char format[16];
            file.read(format, 16);
            sampleRate = static_cast<unsigned char>(format[4]) |
                (static_cast<unsigned char>(format[5]) << 8) |
                (static_cast<unsigned char>(format[6]) << 16) |
                (static_cast<unsigned char>(format[7]) << 24);
            if (size > 16) file.seekg(size - 16, std::ios::cur);
        } else if (chunk == "data") {
            pcm.resize(size / sizeof(float));
            file.read(reinterpret_cast<char*>(pcm.data()), size);
            return sampleRate == 16000;
        } else {
            file.seekg(size + (size % 2), std::ios::cur);
        }
    }
    return false;
}

} // namespace

class Engine::Impl {
public:
    Impl() : vad_(std::make_unique<Vad>()), asr_(CreateAsr()),
             translator_(std::make_unique<Translator>()),
             audio_(std::make_unique<AudioSource>()) {}

    bool Initialize(const std::string& root) {
        if (!vad_->Initialize(JoinPath(root, "silero-vad-onnx/silero_vad.onnx"))) {
            Log("engine: VAD init failed");
            return false;
        }
        const std::string asrDir = JoinPath(root, "MoonshineStreamingMedium");
        if (!asr_->Initialize(asrDir)) {
            Log("engine: ASR init failed: " + asrDir);
            return false;
        }
        if (!translator_->Initialize(JoinPath(root, "opus-mt-en-zh-onnx"))) {
            Log("engine: translator init failed");
            return false;
        }
        ready_ = true;
        Log("engine: all models ready");
        return true;
    }

    bool Start(AudioSource::Kind kind, const ResultCallback& callback, std::string& error) {
        if (!ready_) { error = "模型尚未加载完成"; return false; }
        Stop();
        callback_ = callback;
        ResetState();
        threadsRunning_ = true;
        vadThread_ = std::thread([this] { VadLoop(); });
        inferThread_ = std::thread([this] { InferenceLoop(); });
        if (!audio_->Start(kind, [this](const float* data, size_t count) {
                PushAudio(data, count);
            }, error)) {
            threadsRunning_ = false;
            audioCv_.notify_all();
            segmentCv_.notify_all();
            vadThread_.join();
            inferThread_.join();
            return false;
        }
        EmitStatus("正在监听…（等待语音）");
        return true;
    }

    bool StartFile(const std::string& path, const ResultCallback& callback,
                   std::string& error) {
        if (!ready_) { error = "模型尚未加载完成"; return false; }
        Stop();
        callback_ = callback;
        ResetState();
        std::vector<float> pcm;
        if (!ReadFloatWav(path, pcm)) {
            error = "无法读取测试音频（需要 16 kHz float32 WAV）：" + path;
            return false;
        }
        threadsRunning_ = true;
        vadThread_ = std::thread([this] { VadLoop(); });
        inferThread_ = std::thread([this] { InferenceLoop(); });
        fileThread_ = std::thread([this, pcm = std::move(pcm)]() mutable {
            const size_t block = Vad::kWindow;
            for (size_t i = 0; i + block <= pcm.size(); i += block) {
                if (!threadsRunning_) break;
                PushAudio(pcm.data() + i, block);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            flush_.store(true);
            audioCv_.notify_all();
            EmitStatus("测试音频播放完成");
        });
        EmitStatus("正在播放测试音频…");
        return true;
    }

    void ResetState() {
        audioQueue_.clear();
        segmentQueue_.clear();
        vad_->ResetState();
        segments_ = std::deque<float>();
        speechBlocks_ = 0;
        silenceBlocks_ = 0;
        inSpeech_.store(false);
        dropCount_ = 0;
        flush_.store(false);
        level_.store(0.0);
        agcGain_ = 1.0;
    }

    void PushAudio(const float* data, size_t count) {
        double sum = 0.0;
        for (size_t i = 0; i < count; ++i) sum += static_cast<double>(data[i]) * data[i];
        const double rms = count ? std::sqrt(sum / count) : 0.0;
        // UI keeps showing the real input level; VAD and ASR get the gained copy.
        level_.store(std::min(1.0, rms * 8.0));

        double wanted = 1.0;
        if (rms > kAgcGateRms) wanted = std::min(kAgcMaxGain, kAgcTargetRms / rms);
        wanted = std::max(1.0, wanted);
        const double step = wanted > agcGain_ ? kAgcAttack : kAgcRelease;
        agcGain_ += (wanted - agcGain_) * step;
        const float gain = static_cast<float>(agcGain_);

        std::vector<float> gained(count);
        for (size_t i = 0; i < count; ++i) {
            gained[i] = std::clamp(data[i] * gain, -1.0f, 1.0f);
        }
        bool queued = false;
        {
            std::lock_guard<std::mutex> guard(audioMutex_);
            if (audioQueue_.size() <= 60) {
                audioQueue_.emplace_back(std::move(gained));
                queued = true;
            }
        }
        // The VAD thread waits on this condition variable; without the notify
        // it never wakes up and no segment is ever produced.
        if (queued) audioCv_.notify_all();
    }

    void Stop() {
        audio_->Stop();
        {
            std::lock_guard<std::mutex> guard(audioMutex_);
            threadsRunning_ = false;
        }
        audioCv_.notify_all();
        segmentCv_.notify_all();
        if (fileThread_.joinable()) fileThread_.join();
        if (vadThread_.joinable()) vadThread_.join();
        if (inferThread_.joinable()) inferThread_.join();
        if (callback_) EmitStatus("已停止");
    }

    void SetAutoTranslate(bool enabled) { autoTranslate_.store(enabled); }
    bool AutoTranslate() const { return autoTranslate_.load(); }
    bool Ready() const { return ready_; }
    bool IsAudioRunning() const { return audio_->Running(); }
    double CurrentLevel() const { return level_.load(); }
    bool InSpeech() const { return inSpeech_.load(); }
    int SegmentCount() const { return segmentCount_.load(); }

private:
    void Emit(Result result) {
        if (callback_) callback_(std::move(result));
    }
    void EmitStatus(const std::string& message) {
        Result result;
        result.type = Result::Type::Status;
        result.message = message;
        Emit(std::move(result));
    }
    void EmitSegment(const std::string& source, const std::string& target,
                     double latency, int dropped) {
        Result result;
        result.type = Result::Type::Segment;
        result.source = source;
        result.target = target;
        result.latencyMs = latency;
        result.dropped = dropped;
        Emit(std::move(result));
    }

    void VadLoop() {
        while (true) {
            std::vector<float> block;
            {
                std::unique_lock<std::mutex> lock(audioMutex_);
                audioCv_.wait(lock, [this] {
                    return !audioQueue_.empty() || !threadsRunning_ || flush_.load();
                });
                if ((!threadsRunning_ || flush_.load()) && audioQueue_.empty()) {
                    if (inSpeech_.load()) FinishSegment();
                    break;
                }
                block = std::move(audioQueue_.front());
                audioQueue_.pop_front();
            }
            const float probability = vad_->Process(block.data(), block.size());
            const bool speech = probability >= kVadThreshold;
            if (speech) {
                if (!inSpeech_) {
                    inSpeech_ = true;
                    speechBlocks_ = 0;
                    silenceBlocks_ = 0;
                    Log("VAD: speech start");
                    // Keep a short pre-roll so the first syllable is not cut.
                    const size_t keep = std::min(segments_.size(), kPreRollSamples);
                    std::deque<float> fresh(segments_.end() - static_cast<long>(keep),
                                            segments_.end());
                    segments_.swap(fresh);
                    vad_->ResetState();
                    vad_->Process(block.data(), block.size());
                }
                segments_.insert(segments_.end(), block.begin(), block.end());
                ++speechBlocks_;
                silenceBlocks_ = 0;
            } else if (inSpeech_) {
                segments_.insert(segments_.end(), block.begin(), block.end());
                ++silenceBlocks_;
                if (silenceBlocks_ >= kSilenceBlocks ||
                    speechBlocks_ >= kMaxSpeechBlocks) {
                    FinishSegment();
                }
            } else {
                // Idle: keep only the pre-roll window.
                segments_.insert(segments_.end(), block.begin(), block.end());
                while (segments_.size() > kPreRollSamples) segments_.pop_front();
            }
        }
    }

    void FinishSegment() {
        const size_t useful = speechBlocks_ * Vad::kWindow;
        const size_t total = segments_.size();
        const size_t tail = std::min(total, useful + kPostRollSamples);
        std::vector<float> pcm(segments_.begin(), segments_.begin() + static_cast<long>(tail));
        segments_.clear();
        inSpeech_ = false;
        speechBlocks_ = 0;
        silenceBlocks_ = 0;
        vad_->ResetState();
        Log("VAD segment: blocks=" + std::to_string(speechBlocks_) +
            " samples=" + std::to_string(pcm.size()));
        if (pcm.size() < kMinSpeechBlocks * Vad::kWindow) return;
        segmentCount_.fetch_add(1);
        {
            std::lock_guard<std::mutex> guard(segmentMutex_);
            if (segmentQueue_.size() >= kMaxQueue) {
                segmentQueue_.pop_front();
                ++dropCount_;
            }
            const auto timestamp = std::chrono::steady_clock::now();
            segmentQueue_.push_back({std::move(pcm), timestamp});
        }
        segmentCv_.notify_all();
    }

    void InferenceLoop() {
        while (true) {
            Segment segment;
            {
                std::unique_lock<std::mutex> lock(segmentMutex_);
                segmentCv_.wait(lock, [this] {
                    return !segmentQueue_.empty() || !threadsRunning_;
                });
                if (!threadsRunning_ && segmentQueue_.empty()) break;
                segment = std::move(segmentQueue_.front());
                segmentQueue_.pop_front();
            }
            const auto start = std::chrono::steady_clock::now();
            std::string text, language;
            double asrMs = 0.0, translateMs = 0.0;
            if (!asr_->Recognize(segment.pcm, text, language, asrMs)) {
                EmitStatus("识别失败，请查看 vokonote.log");
                continue;
            }
            if (text.empty()) continue;
            // This build is English -> Chinese. A ja/ko/yue tag on microphone
            // audio is almost always a misrecognition of short/noisy slices;
            // showing it (or "translating" it) produces nonsense captions.
            if (language == "ja" || language == "ko" || language == "yue") {
                Log("skip non-target language [" + language + "]: " + text);
                continue;
            }
            std::string translated;
            const TextKind kind = ClassifyText(text);
            if (autoTranslate_.load() && kind.english && !kind.otherScript) {
                if (!translator_->Translate(text, translated, translateMs)) {
                    Log("translation failed: " + text);
                }
            }
            // A Chinese (or non-English) utterance has no translation line;
            // leaving it empty prevents the "Chinese shown twice" symptom.
            const double totalMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            EmitSegment(text, translated, totalMs, dropCount_);
        }
    }

    struct Segment {
        std::vector<float> pcm;
        std::chrono::steady_clock::time_point captured;
    };

    std::unique_ptr<Vad> vad_;
    std::unique_ptr<Asr> asr_;
    std::unique_ptr<Translator> translator_;
    std::unique_ptr<AudioSource> audio_;
    bool ready_ = false;
    std::atomic<bool> threadsRunning_{false};
    std::atomic<bool> flush_{false};
    std::atomic<bool> inSpeech_{false};
    std::atomic<double> level_{0.0};
    double agcGain_ = 1.0;  // capture thread only
    std::atomic<int> segmentCount_{0};
    std::atomic<bool> autoTranslate_{true};
    ResultCallback callback_;

    std::mutex audioMutex_;
    std::condition_variable audioCv_;
    std::deque<std::vector<float>> audioQueue_;

    std::mutex segmentMutex_;
    std::condition_variable segmentCv_;
    std::deque<Segment> segmentQueue_;
    int dropCount_ = 0;

    std::deque<float> segments_;
    size_t speechBlocks_ = 0;
    size_t silenceBlocks_ = 0;
    std::thread vadThread_;
    std::thread inferThread_;
    std::thread fileThread_;
};

Engine::Engine() = default;
Engine::~Engine() {
    std::lock_guard<std::mutex> guard(mutex_);
    if (impl_) impl_->Stop();
}

bool Engine::Initialize(const std::string& root) {
    auto candidate = std::make_unique<Impl>();
    if (!candidate->Initialize(root)) return false;
    std::lock_guard<std::mutex> guard(mutex_);
    impl_ = std::move(candidate);
    return true;
}

bool Engine::Ready() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return impl_ && impl_->Ready();
}

bool Engine::Start(AudioSource::Kind kind, const ResultCallback& callback,
                   std::string& error) {
    std::lock_guard<std::mutex> guard(mutex_);
    return impl_ && impl_->Start(kind, callback, error);
}

bool Engine::StartFile(const std::string& path, const ResultCallback& callback,
                       std::string& error) {
    std::lock_guard<std::mutex> guard(mutex_);
    return impl_ && impl_->StartFile(path, callback, error);
}

void Engine::Stop() {
    std::lock_guard<std::mutex> guard(mutex_);
    if (impl_) impl_->Stop();
}
bool Engine::Running() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return impl_ && impl_->IsAudioRunning();
}
double Engine::CurrentLevel() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return impl_ ? impl_->CurrentLevel() : 0.0;
}
bool Engine::InSpeech() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return impl_ && impl_->InSpeech();
}
int Engine::SegmentCount() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return impl_ ? impl_->SegmentCount() : 0;
}
void Engine::SetAutoTranslate(bool enabled) { if (impl_) impl_->SetAutoTranslate(enabled); }
bool Engine::AutoTranslate() const { return impl_ && impl_->AutoTranslate(); }

} // namespace it
