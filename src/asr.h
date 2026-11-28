// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <vector>

namespace it {

// Common interface for the English ASR backend (Moonshine streaming-medium).
class Asr {
public:
    virtual ~Asr() = default;
    virtual bool Initialize(const std::string& modelDirUtf8) = 0;
    virtual bool Ready() const = 0;
    // pcm must be 16 kHz mono float32.
    virtual bool Recognize(const std::vector<float>& pcm, std::string& text,
                           std::string& language, double& elapsedMs) = 0;
};

} // namespace it
