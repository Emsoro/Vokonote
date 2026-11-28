// SPDX-License-Identifier: MIT
#include "audio_source.h"

#include "vad.h"
#include "util.h"

#include <windows.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <mmreg.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>

using Microsoft::WRL::ComPtr;

namespace it {
namespace {

constexpr REFERENCE_TIME kBufferDuration = 10000000; // 1 second in 100 ns units
constexpr size_t kBlock = Vad::kWindow;
constexpr int kTargetRate = 16000;

// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, defined locally to avoid a ksmedia.h dependency.
const GUID kSubtypeFloat = {
    0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};

// Streaming 16 kHz resampler. A short moving average suppresses aliasing on
// downsampling; linear interpolation fills the output grid.
class Resampler final {
public:
    void Reset(int inputRate) {
        ratio_ = static_cast<double>(inputRate) / kTargetRate;
        window_ = std::max(1, static_cast<int>(std::ceil(ratio_)));
        history_.clear();
        sum_ = 0.0;
        index_ = 0;
        next_ = 0.0;
        previousIndex_ = -1.0;
        previousValue_ = 0.0f;
    }

    void Process(const float* samples, size_t count, std::vector<float>& output) {
        output.clear();
        for (size_t i = 0; i < count; ++i) {
            history_.push_back(samples[i]);
            sum_ += samples[i];
            if (history_.size() > static_cast<size_t>(window_)) {
                sum_ -= history_.front();
                history_.pop_front();
            }
            const float filtered = static_cast<float>(sum_ / history_.size());
            const double current = static_cast<double>(index_ + i);
            while (next_ <= current) {
                const double span = current - previousIndex_;
                float value = filtered;
                if (span > 0.0)
                    value = previousValue_ +
                            static_cast<float>((filtered - previousValue_) *
                                               ((next_ - previousIndex_) / span));
                output.push_back(value);
                next_ += ratio_;
            }
            previousIndex_ = current;
            previousValue_ = filtered;
        }
        index_ += static_cast<int>(count);
    }

private:
    double ratio_ = 1.0;
    int window_ = 1;
    int index_ = 0;
    double next_ = 0.0;
    double previousIndex_ = -1.0;
    float previousValue_ = 0.0f;
    double sum_ = 0.0;
    std::deque<float> history_;
};

// WASAPI shared-mode must be opened with the device's own mix format; converting
// to the format the models want is our job afterwards.
struct Stream {
    ComPtr<IAudioClient> client;
    ComPtr<IAudioCaptureClient> capture;
    std::unique_ptr<WAVEFORMATEX, void (*)(WAVEFORMATEX*)> mix{
        nullptr, [](WAVEFORMATEX* p) { CoTaskMemFree(p); }};
    int sampleRate = 0;
    int channels = 1;
    bool isFloat = false;
    int bits = 16;
    Resampler resampler;
};

bool CreateStream(bool loopback, Stream& stream, std::string& error) {
    ComPtr<IMMDeviceEnumerator> enumerator;
    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  IID_PPV_ARGS(&enumerator));
    if (FAILED(hr)) { error = "IMMDeviceEnumerator failed"; return false; }

    ComPtr<IMMDevice> device;
    const EDataFlow flow = loopback ? eRender : eCapture;
    hr = enumerator->GetDefaultAudioEndpoint(flow, eMultimedia, &device);
    if (FAILED(hr)) {
        error = loopback ? "没有默认播放设备（系统声音不可用）"
                         : "没有默认录音设备（麦克风不可用）";
        return false;
    }
    hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                          reinterpret_cast<void**>(stream.client.GetAddressOf()));
    if (FAILED(hr)) { error = "IAudioClient activation failed"; return false; }

    WAVEFORMATEX* mix = nullptr;
    hr = stream.client->GetMixFormat(&mix);
    if (FAILED(hr) || mix == nullptr) {
        error = "GetMixFormat failed";
        return false;
    }
    stream.mix.reset(mix);
    stream.sampleRate = static_cast<int>(mix->nSamplesPerSec);
    stream.channels = std::max<int>(1, mix->nChannels);
    stream.isFloat = mix->wFormatTag == WAVE_FORMAT_IEEE_FLOAT;
    stream.bits = mix->wBitsPerSample;
    if (mix->wFormatTag == WAVE_FORMAT_EXTENSIBLE && mix->cbSize >= sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX)) {
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(mix);
        stream.isFloat = InlineIsEqualGUID(ext->SubFormat, kSubtypeFloat);
        stream.bits = ext->Samples.wValidBitsPerSample != 0
                          ? ext->Samples.wValidBitsPerSample
                          : mix->wBitsPerSample;
    }
    if (stream.bits != 16 && stream.bits != 24 && stream.bits != 32 && !stream.isFloat) {
        error = "不支持的采样位深：" + std::to_string(stream.bits);
        return false;
    }
    stream.resampler.Reset(stream.sampleRate);

    // Shared mode requires the exact mix format; pass the pointer we own.
    hr = stream.client->Initialize(AUDCLNT_SHAREMODE_SHARED,
                                   loopback ? AUDCLNT_STREAMFLAGS_LOOPBACK : 0,
                                   kBufferDuration, 0, stream.mix.get(), nullptr);
    if (FAILED(hr)) {
        error = loopback ? "系统声音 loopback 初始化失败 (0x" +
                               std::to_string(static_cast<unsigned>(hr & 0xffffffff)) + ")"
                         : "麦克风初始化失败 (0x" +
                               std::to_string(static_cast<unsigned>(hr & 0xffffffff)) + ")";
        return false;
    }
    hr = stream.client->GetService(__uuidof(IAudioCaptureClient),
                                   reinterpret_cast<void**>(stream.capture.GetAddressOf()));
    if (FAILED(hr)) { error = "IAudioCaptureClient failed"; return false; }
    hr = stream.client->Start();
    if (FAILED(hr)) { error = "IAudioClient::Start failed"; return false; }
    return true;
}

// Decode the device-native packet into 16 kHz mono float samples.
void ConvertPacket(Stream& stream, const BYTE* data, UINT32 frames,
                   std::vector<float>& output) {
    std::vector<float> mono(frames);
    const size_t frameBytes = std::max<size_t>(1, stream.mix->nBlockAlign);
    // WAVEFORMATEXTENSIBLE can report wValidBitsPerSample=24 with a 32-bit
    // container. nBlockAlign then advances 4 bytes per channel while a naive
    // 24-bit read advances 3, so multichannel captures drift out of alignment.
    const size_t containerBytes = std::max<size_t>(1, frameBytes / stream.channels);
    for (UINT32 i = 0; i < frames; ++i) {
        const BYTE* frame = data + static_cast<size_t>(i) * frameBytes;
        float sum = 0.0f;
        for (int channel = 0; channel < stream.channels; ++channel) {
            float value = 0.0f;
            if (stream.isFloat && stream.bits == 32) {
                value = reinterpret_cast<const float*>(frame)[channel];
            } else if (stream.bits == 16) {
                value = reinterpret_cast<const int16_t*>(frame)[channel] / 32768.0f;
            } else if (stream.bits == 24) {
                const BYTE* p = frame + static_cast<size_t>(channel) * containerBytes;
                int32_t raw = static_cast<int32_t>(p[0]) |
                              (static_cast<int32_t>(p[1]) << 8) |
                              (static_cast<int32_t>(p[2]) << 16);
                if (raw & 0x800000) raw |= ~0xFFFFFF;
                value = static_cast<float>(raw) / 8388608.0f;
            } else if (stream.bits == 32) {
                value = reinterpret_cast<const int32_t*>(frame)[channel] / 2147483648.0f;
            }
            sum += value;
        }
        mono[i] = sum / stream.channels;
    }
    stream.resampler.Process(mono.data(), mono.size(), output);
}

} // namespace

class AudioSource::Impl {
public:
    Impl(AudioSource& owner, Kind kind, BlockCallback callback)
        : owner_(owner), kind_(kind), callback_(std::move(callback)) {}

    bool Open(std::string& error) {
        // Device enumeration is COM; match the host's apartment when possible.
        HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        const bool ownsCom = com == S_OK;
        if (com == RPC_E_CHANGED_MODE) {
            com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
            if (com == S_OK) ownsCom_ = true;
        } else if (ownsCom) {
            ownsCom_ = true;
        }
        bool ok = true;
        if (kind_ == Kind::Microphone || kind_ == Kind::Both) {
            Stream microphone;
            ok = CreateStream(false, microphone, error);
            if (ok) streams_.push_back(std::move(microphone));
        }
        if (ok && (kind_ == Kind::System || kind_ == Kind::Both)) {
            Stream system;
            ok = CreateStream(true, system, error);
            if (ok) streams_.push_back(std::move(system));
        }
        if (ownsCom) CoUninitialize();
        if (!ok) {
            for (auto& stream : streams_) if (stream.client) stream.client->Stop();
            streams_.clear();
            return false;
        }
        pending_.assign(kBlock, 0.0f);
        return true;
    }

    void Run() {
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        const float gain = streams_.size() > 1 ? 0.5f : 1.0f;
        std::vector<float> converted;
        while (owner_.running_.load()) {
            bool gotData = false;
            for (auto& stream : streams_) {
                UINT32 packetLength = 0;
                while (SUCCEEDED(stream.capture->GetNextPacketSize(&packetLength)) &&
                       packetLength > 0 && owner_.running_.load()) {
                    BYTE* data = nullptr;
                    UINT32 frames = 0;
                    DWORD flags = 0;
                    UINT64 position = 0, timestamp = 0;
                    if (FAILED(stream.capture->GetBuffer(&data, &frames, &flags,
                                                         &position, &timestamp))) {
                        break;
                    }
                    if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT) && data != nullptr && frames > 0) {
                        ConvertPacket(stream, data, frames, converted);
                        for (float sample : converted) {
                            std::vector<float> block;
                            bool emit = false;
                            {
                                std::lock_guard<std::mutex> guard(mutex_);
                                pending_[pendingPosition_] += sample * gain;
                                ++pendingPosition_;
                                if (pendingPosition_ >= kBlock) {
                                    block = pending_;
                                    std::fill(pending_.begin(), pending_.end(), 0.0f);
                                    pendingPosition_ = 0;
                                    emit = true;
                                }
                            }
                            if (emit) {
                                callback_(block.data(), block.size());
                                gotData = true;
                            }
                        }
                    }
                    stream.capture->ReleaseBuffer(frames);
                }
            }
            if (!gotData) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        for (auto& stream : streams_) stream.client->Stop();
        CoUninitialize();
    }

private:
    AudioSource& owner_;
    Kind kind_;
    BlockCallback callback_;
    std::vector<Stream> streams_;
    std::vector<float> pending_;
    size_t pendingPosition_ = 0;
    std::mutex mutex_;
    bool ownsCom_ = false;
};

AudioSource::AudioSource() = default;
AudioSource::~AudioSource() { Stop(); }

const char* AudioSource::KindName(Kind kind) {
    switch (kind) {
    case Kind::Microphone: return "麦克风";
    case Kind::System: return "系统声音";
    case Kind::Both: return "两者混合";
    }
    return "未知";
}

bool AudioSource::Start(Kind kind, const BlockCallback& callback, std::string& error) {
    Stop();
    impl_ = std::make_unique<Impl>(*this, kind, callback);
    if (!impl_->Open(error)) { impl_.reset(); return false; }
    running_.store(true);
    thread_ = std::thread([this] { impl_->Run(); });
    return true;
}

void AudioSource::Stop() {
    if (!running_.load() && !thread_.joinable()) return;
    running_.store(false);
    if (thread_.joinable()) thread_.join();
    impl_.reset();
}

} // namespace it
