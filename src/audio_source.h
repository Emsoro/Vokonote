// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace it {

// WASAPI capture. Supports the microphone, system audio (render loopback) or
// both mixed together. All paths are delivered as 16 kHz mono float32 blocks
// of Vad::kWindow samples.
class AudioSource final {
public:
    enum class Kind { Microphone = 0, System = 1, Both = 2 };

    using BlockCallback = std::function<void(const float*, size_t)>;

    AudioSource();
    ~AudioSource();

    bool Start(Kind kind, const BlockCallback& callback, std::string& error);
    void Stop();
    bool Running() const { return running_.load(); }
    static const char* KindName(Kind kind);

private:
    class Impl;
    bool StartImpl(Kind kind, const BlockCallback& callback, std::string& error);
    std::unique_ptr<Impl> impl_;
    std::atomic<bool> running_{false};
    std::thread thread_;
};

} // namespace it
