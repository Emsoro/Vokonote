// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace it {

class SenseVoice final {
public:
    SenseVoice();
    ~SenseVoice();

    // modelDirUtf8 contains model_quant.onnx, tokens.json and am.mvn.
    bool Initialize(const std::string& modelDirUtf8);
    bool Ready() const;

    // pcm must be 16 kHz mono float32. Returns false on inference failure.
    bool Recognize(const std::vector<float>& pcm, std::string& text,
                   std::string& language, double& elapsedMs);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace it
