// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include <string>

namespace it {

class Vad final {
public:
    Vad();
    ~Vad();

    bool Initialize(const std::string& modelPathUtf8);
    bool Ready() const;

    // One 512-sample block at 16 kHz. Returns speech probability in [0,1].
    float Process(const float* samples, size_t count);
    void ResetState();

    static constexpr size_t kWindow = 512;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace it
