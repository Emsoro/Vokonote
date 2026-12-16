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

// Moonshine's encoder consumes 80-sample frames and pools 4 of them into one
// hidden state (~20 ms), so it is happiest with a little real silence on both
// sides of the words. Aggressive VAD cutting used to chop sentences mid-word
// and lose that context. Use hysteresis and longer padding instead: start on a
// confident speech probability, keep the segment until the probability stays
// low for a while, and let the model see the natural silence around it.
constexpr float kVadStartThreshold = 0.50f;
constexpr float kVadEndThreshold = 0.35f;
constexpr size_t kSilenceBlocks = 6;    // ~0.2 s: commit at natural pauses
constexpr size_t kMinSpeechBlocks = 48; // ~1.5 s; do not cut a sentence into tiny rows
constexpr size_t kMaxSpeechBlocks = 1250; // ~40 s: previews cover latency, finals avoid hard cuts
constexpr size_t kPreRollSamples = 2560;  // 160 ms left context at 16 kHz
constexpr size_t kPostRollSamples = 6400; // 400 ms right context
constexpr size_t kMaxQueue = 3;
// Long final windows keep accuracy; short snapshots give the user early text.
constexpr size_t kPartialBlocks = 32;        // ~1 s of speech between previews
constexpr size_t kMinPartialSamples = 16000; // do not preview anything shorter than 1 s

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

bool IsAsciiSpace(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string TrimAscii(const std::string& text) {
    size_t first = 0;
    while (first < text.size() &&
           IsAsciiSpace(static_cast<unsigned char>(text[first]))) ++first;
    size_t last = text.size();
    while (last > first &&
           IsAsciiSpace(static_cast<unsigned char>(text[last - 1]))) --last;
    return text.substr(first, last - first);
}

std::string AsciiLower(const std::string& text) {
    std::string result = text;
    for (char& c : result) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return result;
}

// Promote only a complete sentence. Cutting an unpunctuated run at a fixed
// character count raced with ASR revisions and produced duplicate rows.
size_t CommitBoundary(const std::string& text) {
    constexpr size_t kMinChars = 20;
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c != '.' && c != '!' && c != '?') continue;
        size_t end = i + 1;
        while (end < text.size() &&
               IsAsciiSpace(static_cast<unsigned char>(text[end]))) ++end;
        if (end >= kMinChars) return end;
    }
    return std::string::npos;
}

// ASR can revise a later sentence. Keep every committed clause separately and
// re-anchor on the newest one that still appears in the transcript, so a
// rewritten clause does not force the whole utterance to be emitted again.
size_t FindCommittedTail(const std::string& text,
                         const std::vector<std::string>& committed) {
    const std::string lowered = AsciiLower(text);
    for (auto it = committed.rbegin(); it != committed.rend(); ++it) {
        const std::string key = AsciiLower(*it);
        if (key.empty()) continue;
        const size_t pos = lowered.rfind(key);
        if (pos != std::string::npos) return pos + it->size();
    }
    return 0;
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
        EmitStatus("正在监听…（等待语音）", Result::StatusPhase::Active);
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
            // The completion status is emitted by the inference thread once
            // the final segments have been recognised and any stranded
            // preview line has been flushed, so the UI does not look finished
            // while captions are still arriving.
        });
        EmitStatus("正在播放测试音频…", Result::StatusPhase::Active);
        return true;
    }

    void ResetState() {
        audioQueue_.clear();
        segmentQueue_.clear();
        partialQueue_.clear();
        vad_->ResetState();
        segments_ = std::deque<float>();
        speechBlocks_ = 0;
        silenceBlocks_ = 0;
        partialBlocks_ = 0;
        committedChunks_.clear();
        lastPending_.clear();
        activePreview_.clear();
        lastPreviewSource_.clear();
        lastPreviewTarget_.clear();
        emittedSources_.clear();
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
        if (callback_) EmitStatus("已停止", Result::StatusPhase::Inactive);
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
    void EmitStatus(const std::string& message,
                    Result::StatusPhase phase = Result::StatusPhase::Info) {
        Result result;
        result.type = Result::Type::Status;
        result.message = message;
        result.phase = phase;
        Emit(std::move(result));
    }
    void EmitPartial(const std::string& text, const std::string& target) {
        Result result;
        result.type = Result::Type::Partial;
        result.source = text;
        result.target = target;
        Emit(std::move(result));
    }
    // Live preview refresh: show the English immediately and re-translate the
    // Chinese whenever that English text actually changed. Previously the
    // translation only refreshed when a new sentence punctuation appeared or
    // the text grew by 100 chars, so the preview Chinese lagged behind.
    void EmitPreview(const std::string& pending) {
        const std::string text = TrimAscii(pending);
        activePreview_ = text;
        if (text != lastPreviewSource_) {
            lastPreviewSource_ = text;
            lastPreviewTarget_.clear();
            if (!text.empty() && autoTranslate_.load()) {
                const TextKind kind = ClassifyText(text);
                if (kind.english && !kind.otherScript) {
                    double translateMs = 0.0;
                    if (!translator_->Translate(text, lastPreviewTarget_, translateMs)) {
                        Log("partial translation failed: " + text);
                        lastPreviewTarget_.clear();
                    }
                }
            }
        }
        EmitPartial(text, lastPreviewTarget_);
    }
    void ClearPartial() {
        activePreview_.clear();
        lastPreviewSource_.clear();
        lastPreviewTarget_.clear();
        Result result;
        result.type = Result::Type::Partial;
        result.clearPreview = true;
        Emit(std::move(result));
    }
    void EmitSegment(const std::string& source, const std::string& target,
                     double latency, int dropped) {
        emittedSources_.push_back(source);
        if (emittedSources_.size() > 8) emittedSources_.pop_front();
        Result result;
        result.type = Result::Type::Segment;
        result.source = source;
        result.target = target;
        result.latencyMs = latency;
        result.dropped = dropped;
        Emit(std::move(result));
    }

    // At shutdown a complete preview sentence may never have been covered by
    // a final VAD segment (the VAD closed on trailing silence). Promote it to
    // a caption row so the last line is not stranded in the preview area.
    void FlushPendingPreview() {
        const std::string preview = TrimAscii(activePreview_);
        Log("flush preview check: active=[" + preview + "] emitted=" +
            std::to_string(emittedSources_.size()));
        if (preview.empty()) return;
        const std::string lowered = AsciiLower(preview);
        for (const std::string& emitted : emittedSources_) {
            const std::string key = AsciiLower(TrimAscii(emitted));
            // Only skip when a caption already contains this whole sentence.
            // A preview that is longer than the emitted fragment (e.g. the
            // "every step..." tail the VAD cut short) must still be promoted.
            if (!key.empty() && key.find(lowered) != std::string::npos) return;
        }
        std::string translated;
        if (autoTranslate_.load()) {
            const TextKind kind = ClassifyText(preview);
            if (kind.english && !kind.otherScript) {
                double translateMs = 0.0;
                if (!translator_->Translate(preview, translated, translateMs)) {
                    Log("final preview translation failed");
                    translated.clear();
                }
            }
        }
        EmitSegment(preview, translated, 0.0, dropCount_);
        activePreview_.clear();
        lastPreviewSource_.clear();
        lastPreviewTarget_.clear();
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
                    // End of stream: wake the inference thread with a flush
                    // marker so a preview line that never got a final VAD
                    // segment is promoted to the caption list, not stranded.
                    {
                        std::lock_guard<std::mutex> guard(segmentMutex_);
                        Segment done;
                        done.flush = true;
                        segmentQueue_.push_back(std::move(done));
                    }
                    segmentCv_.notify_all();
                    break;
                }
                block = std::move(audioQueue_.front());
                audioQueue_.pop_front();
            }
            const float probability = vad_->Process(block.data(), block.size());
            // Hysteresis: once a segment is open, a brief dip below the start
            // threshold must not cut the sentence. Keep the VAD state continuous
            // so the probability is smoothed by the preceding audio.
            const bool speech = inSpeech_.load()
                                    ? probability >= kVadEndThreshold
                                    : probability >= kVadStartThreshold;
            if (speech) {
                if (!inSpeech_.load()) {
                    inSpeech_ = true;
                    speechBlocks_ = 0;
                    silenceBlocks_ = 0;
                    Log("VAD: speech start");
                    // Moonshine pools 4 x 80-sample frames into one hidden state;
                    // give it real left context instead of 100 ms of audio.
                    const size_t keep = std::min(segments_.size(), kPreRollSamples);
                    std::deque<float> fresh(segments_.end() - static_cast<long>(keep),
                                            segments_.end());
                    segments_.swap(fresh);
                }
                segments_.insert(segments_.end(), block.begin(), block.end());
                ++speechBlocks_;
                silenceBlocks_ = 0;
                ++partialBlocks_;
                if (partialBlocks_ >= kPartialBlocks &&
                    segments_.size() >= kMinPartialSamples) {
                    {
                        std::lock_guard<std::mutex> guard(segmentMutex_);
                        // Only the newest preview is useful; older snapshots
                        // would only show stale, shorter text.
                        partialQueue_.clear();
                        partialQueue_.push_back({
                            std::vector<float>(segments_.begin(), segments_.end()),
                            std::chrono::steady_clock::now(), true});
                    }
                    segmentCv_.notify_all();
                    partialBlocks_ = 0;
                }
                if (speechBlocks_ >= kMaxSpeechBlocks) FinishSegment();
            } else if (inSpeech_.load()) {
                segments_.insert(segments_.end(), block.begin(), block.end());
                ++silenceBlocks_;
                if (silenceBlocks_ >= kSilenceBlocks &&
                    speechBlocks_ >= kMinSpeechBlocks) FinishSegment();
            } else {
                // Idle: keep only the pre-roll window.
                segments_.insert(segments_.end(), block.begin(), block.end());
                while (segments_.size() > kPreRollSamples) segments_.pop_front();
            }
        }
    }

    void FinishSegment() {
        // `segments_` already holds pre-roll + speech + the hangover silence.
        // The old code cut at speechBlocks * 512 + 60 ms and discarded most of
        // that right context, which clipped word endings. Feed everything we
        // buffered (bounded by the hard cap) to Moonshine.
        const size_t speechBlocks = speechBlocks_;
        const size_t cap = static_cast<size_t>(kMaxSpeechBlocks) * Vad::kWindow +
                           kPreRollSamples + kPostRollSamples;
        const size_t tail = std::min(segments_.size(), cap);
        std::vector<float> pcm(segments_.begin(), segments_.begin() + static_cast<long>(tail));
        segments_.clear();
        inSpeech_ = false;
        speechBlocks_ = 0;
        silenceBlocks_ = 0;
        partialBlocks_ = 0;
        vad_->ResetState();
        {
            std::lock_guard<std::mutex> guard(segmentMutex_);
            partialQueue_.clear();
        }
        Log("VAD segment: blocks=" + std::to_string(speechBlocks) +
            " samples=" + std::to_string(pcm.size()));
        if (pcm.size() < kMinSpeechBlocks * Vad::kWindow) {
            // Nothing will be emitted for this utterance; do not leave the
            // short-window preview hanging on screen.
            ClearPartial();
            return;
        }
        {
            std::lock_guard<std::mutex> guard(segmentMutex_);
            if (segmentQueue_.size() >= kMaxQueue) {
                segmentQueue_.pop_front();
                ++dropCount_;
            }
            const auto timestamp = std::chrono::steady_clock::now();
            segmentQueue_.push_back({std::move(pcm), timestamp, false});
        }
        segmentCv_.notify_all();
    }

    void InferenceLoop() {
        while (true) {
            Segment segment;
            bool isPartial = false;
            {
                std::unique_lock<std::mutex> lock(segmentMutex_);
                segmentCv_.wait(lock, [this] {
                    return !segmentQueue_.empty() || !partialQueue_.empty() ||
                           !threadsRunning_;
                });
                if (!threadsRunning_ && segmentQueue_.empty() && partialQueue_.empty())
                    break;
                // A finished VAD window is a caption row the user is waiting
                // for; let it land before the next preview so text does not
                // appear stuck in the preview area.
                if (!segmentQueue_.empty()) {
                    segment = std::move(segmentQueue_.front());
                    segmentQueue_.pop_front();
                } else {
                    segment = std::move(partialQueue_.front());
                    partialQueue_.pop_front();
                    isPartial = true;
                }
            }
            const auto start = std::chrono::steady_clock::now();
            if (segment.flush) {
                // Ordered after the final VAD segment: if that segment already
                // covered the tail, activePreview_ is empty and nothing extra
                // is emitted; otherwise the stranded preview becomes a row.
                FlushPendingPreview();
                if (flush_.load()) {
                    EmitStatus("测试音频播放完成", Result::StatusPhase::Inactive);
                }
                continue;
            }
            std::string text, language;
            double asrMs = 0.0, translateMs = 0.0;
            if (!asr_->Recognize(segment.pcm, text, language, asrMs)) {
                // One bad segment is not a session failure: capture and the
                // inference loop keep running for the following sentences.
                Log("recognition failed for one segment; skipped");
                if (!isPartial) {
                    committedChunks_.clear();
                    lastPending_.clear();
                    ClearPartial();
                }
                EmitStatus("识别失败，已跳过该句（继续监听）",
                           Result::StatusPhase::Active);
                continue;
            }
            if (text.empty()) {
                if (!isPartial) {
                    committedChunks_.clear();
                    lastPending_.clear();
                    ClearPartial();
                }
                continue;
            }
            // This build is English -> Chinese. A ja/ko/yue tag on microphone
            // audio is almost always a misrecognition of short/noisy slices;
            // showing it (or "translating" it) produces nonsense captions.
            if (language == "ja" || language == "ko" || language == "yue") {
                Log("skip non-target language [" + language + "]: " + text);
                if (!isPartial) {
                    committedChunks_.clear();
                    lastPending_.clear();
                    ClearPartial();
                }
                continue;
            }
            if (isPartial) {
                const size_t tail = FindCommittedTail(text, committedChunks_);
                if (!committedChunks_.empty() && tail == 0) {
                    // The recogniser rewrote the committed prefix. Keep the
                    // previous preview instead of showing already listed text.
                    continue;
                }
                const std::string pending = text.substr(tail);
                const size_t cut = CommitBoundary(pending);
                if (cut != std::string::npos && cut >= 20) {
                    const std::string chunk = TrimAscii(pending.substr(0, cut));
                    // Only promote a clause that survived the previous preview
                    // snapshot unchanged; freshly emitted text is often revised
                    // one second later.
                    const bool stable = !chunk.empty() &&
                                        lastPending_.size() >= cut &&
                                        TrimAscii(lastPending_.substr(0, cut)) == chunk;
                    if (!stable) {
                        lastPending_ = pending;
                        EmitPreview(pending);
                        continue;
                    }
                    std::string translated;
                    if (autoTranslate_.load()) {
                        const TextKind kind = ClassifyText(chunk);
                        if (kind.english && !kind.otherScript) {
                            if (!translator_->Translate(chunk, translated, translateMs)) {
                                Log("clause translation failed: " + chunk);
                                translated.clear();
                            }
                        }
                    }
                    committedChunks_.push_back(chunk);
                    lastPending_.clear();
                    const double totalMs = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count();
                    segmentCount_.fetch_add(1);
                    EmitSegment(chunk, translated, totalMs, dropCount_);
                    // Keep showing whatever is left after the promoted clause.
                    const std::string rest = TrimAscii(pending.substr(cut));
                    if (rest.empty()) {
                        activePreview_.clear();
                        lastPreviewSource_.clear();
                        lastPreviewTarget_.clear();
                    } else {
                        EmitPreview(rest);
                    }
                    continue;
                }
                // Nothing stable enough to promote yet: keep a live preview.
                lastPending_ = pending;
                EmitPreview(pending);
                continue;
            }
            // The final window is authoritative; emit only text that was not
            // already promoted from a stable clause in the preview.
            const size_t tail = FindCommittedTail(text, committedChunks_);
            const std::string finalSource =
                (committedChunks_.empty() || tail == 0) ? text : text.substr(tail);
            if (!committedChunks_.empty() && tail == 0) {
                Log("final transcript revised committed clauses; emitting full sentence");
            }
            committedChunks_.clear();
            lastPending_.clear();
            if (finalSource.empty()) {
                ClearPartial();
                continue;
            }
            activePreview_.clear();
            lastPreviewSource_.clear();
            lastPreviewTarget_.clear();
            std::string translated;
            const TextKind kind = ClassifyText(finalSource);
            if (autoTranslate_.load() && kind.english && !kind.otherScript) {
                if (!translator_->Translate(finalSource, translated, translateMs)) {
                    Log("translation failed: " + finalSource);
                }
            }
            const double totalMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            segmentCount_.fetch_add(1);
            EmitSegment(finalSource, translated, totalMs, dropCount_);
        }
        // Last preview may hold a complete sentence the VAD never finalised.
        FlushPendingPreview();
    }

    struct Segment {
        std::vector<float> pcm;
        std::chrono::steady_clock::time_point captured;
        bool partial = false;
        bool flush = false;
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
    std::deque<Segment> partialQueue_;
    int dropCount_ = 0;

    std::deque<float> segments_;
    size_t speechBlocks_ = 0;
    size_t silenceBlocks_ = 0;
    size_t partialBlocks_ = 0;
    std::vector<std::string> committedChunks_;
    std::string lastPending_;
    std::string activePreview_;
    std::string lastPreviewSource_;
    std::string lastPreviewTarget_;
    std::deque<std::string> emittedSources_;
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
