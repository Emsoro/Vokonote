// SPDX-License-Identifier: MIT
#pragma once

#include "audio_source.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>

namespace it {

class Engine final {
public:
    struct Result {
        enum class Type { Segment, Status } type = Type::Status;
        std::string source;   // recognised English (or passthrough Chinese)
        std::string target;   // translated Chinese
        std::string message;  // status text
        double latencyMs = 0.0;
        int dropped = 0;
    };
    using ResultCallback = std::function<void(Result)>;

    Engine();
    ~Engine();

    // Loads all three ONNX models. Called once at startup.
    bool Initialize(const std::string& modelsDirUtf8);
    bool Ready() const;

    bool Start(AudioSource::Kind kind, const ResultCallback& callback, std::string& error);
    // Dev/diagnostic path: feeds a 16 kHz float32 WAV through the exact same
    // VAD + inference threads as live capture, so the UI can be verified without
    // a microphone.
    bool StartFile(const std::string& wavPathUtf8, const ResultCallback& callback,
                   std::string& error);
    void Stop();
    bool Running() const;
    double CurrentLevel() const;
    bool InSpeech() const;
    int SegmentCount() const;

    void SetAutoTranslate(bool enabled);
    bool AutoTranslate() const;

private:
    class Impl;
    mutable std::mutex mutex_;
    std::unique_ptr<Impl> impl_;
};

} // namespace it
