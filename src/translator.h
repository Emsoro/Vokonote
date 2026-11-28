// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace it {

class Translator final {
public:
    Translator();
    ~Translator();

    // dir contains onnx/encoder_model.onnx, onnx/decoder_model_merged.onnx,
    // source_vocab.tsv and target_vocab.tsv.
    bool Initialize(const std::string& dirUtf8);
    bool Ready() const;

    // English -> Simplified Chinese. Returns false on inference failure.
    bool Translate(const std::string& english, std::string& chinese,
                   double& elapsedMs);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace it
