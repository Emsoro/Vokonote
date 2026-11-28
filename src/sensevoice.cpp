// SPDX-License-Identifier: MIT
#include "sensevoice.h"

#include "fbank.h"
#include "onnx_model.h"
#include "util.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>

namespace it {
namespace {

// The CMVN file is a Kaldi nnet with <AddShift>/<Rescale> vectors of 560
// values (the 80 mel bins repeated 7 times for LFR stacking).
bool LoadCmvn(const std::string& path, std::vector<float>& shift,
              std::vector<float>& scale) {
    std::string text;
    if (!ReadTextFile(path, text)) return false;
    auto parseVector = [&](const std::string& marker, std::vector<float>& out) {
        const size_t markerPos = text.find(marker);
        if (markerPos == std::string::npos) return false;
        const size_t open = text.find('[', markerPos);
        const size_t close = text.find(']', open == std::string::npos ? 0 : open);
        if (open == std::string::npos || close == std::string::npos || close <= open)
            return false;
        const std::string values = text.substr(open + 1, close - open - 1);
        out.clear();
        size_t i = 0;
        while (i < values.size()) {
            while (i < values.size() && (values[i] == ' ' || values[i] == '\n' ||
                                         values[i] == '\r' || values[i] == '\t')) ++i;
            if (i >= values.size()) break;
            const size_t start = i;
            while (i < values.size() && values[i] != ' ' && values[i] != '\n' &&
                   values[i] != '\r' && values[i] != '\t') ++i;
            out.push_back(std::strtof(values.substr(start, i - start).c_str(), nullptr));
        }
        return !out.empty();
    };
    return parseVector("<AddShift>", shift) && parseVector("<Rescale>", scale);
}

// Minimal JSON array-of-strings reader, enough for tokens.json.
bool LoadTokens(const std::string& path, std::vector<std::string>& tokens) {
    std::string text;
    if (!ReadTextFile(path, text)) return false;
    size_t i = text.find('[');
    if (i == std::string::npos) return false;
    ++i;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\n' ||
                                   text[i] == '\r' || text[i] == '\t' || text[i] == ',')) ++i;
        if (i >= text.size() || text[i] == ']') break;
        if (text[i] != '"') return false;
        ++i;
        std::string token;
        while (i < text.size() && text[i] != '"') {
            if (text[i] == '\\' && i + 1 < text.size()) {
                ++i;
                switch (text[i]) {
                case 'n': token.push_back('\n'); break;
                case 't': token.push_back('\t'); break;
                case 'r': token.push_back('\r'); break;
                case 'u': {
                    // Rare in this file; decode the BMP escape when present.
                    if (i + 4 < text.size()) {
                        const unsigned code = static_cast<unsigned>(
                            std::strtoul(text.substr(i + 1, 4).c_str(), nullptr, 16));
                        i += 4;
                        if (code < 0x80) token.push_back(static_cast<char>(code));
                        else if (code < 0x800) {
                            token.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            token.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            token.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            token.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            token.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                    }
                    break;
                }
                default: token.push_back(text[i]); break;
                }
                ++i;
            } else {
                token.push_back(text[i]);
                ++i;
            }
        }
        if (i < text.size()) ++i; // closing quote
        tokens.push_back(std::move(token));
    }
    return !tokens.empty();
}

std::string ReplaceWordMarker(std::string text) {
    const std::string marker = "\xE2\x96\x81"; // U+2581
    size_t pos = 0;
    while ((pos = text.find(marker, pos)) != std::string::npos) {
        text.replace(pos, marker.size(), " ");
        pos += 1;
    }
    std::string collapsed;
    bool previousSpace = false;
    for (char c : text) {
        const bool space = (c == ' ' || c == '\t' || c == '\n');
        if (space && previousSpace) continue;
        collapsed.push_back(space ? ' ' : c);
        previousSpace = space;
    }
    while (!collapsed.empty() && collapsed.front() == ' ') collapsed.erase(0, 1);
    while (!collapsed.empty() && collapsed.back() == ' ') collapsed.pop_back();
    return collapsed;
}

} // namespace

class SenseVoice::Impl {
public:
    bool Initialize(const std::string& dir) {
        if (!LoadTokens(JoinPath(dir, "tokens.json"), tokens_)) {
            Log("SenseVoice: cannot load tokens.json");
            return false;
        }
        if (!LoadCmvn(JoinPath(dir, "am.mvn"), shift_, scale_)) {
            Log("SenseVoice: cannot load am.mvn");
            return false;
        }
        model_ = std::make_unique<OnnxModel>(JoinPath(dir, "model_quant.onnx"), 2);
        fbank_ = std::make_unique<Fbank>(16000, 80, 25.0, 10.0);
        Log("SenseVoice: ONNX ready, tokens=" + std::to_string(tokens_.size()));
        return true;
    }

    bool Recognize(const std::vector<float>& pcm, std::string& text,
                   std::string& language, double& elapsedMs) {
        if (!model_) return false;
        const auto start = std::chrono::steady_clock::now();
        auto melFrames = fbank_->Compute(pcm.data(), pcm.size());
        if (melFrames.empty()) return false;

        // CMVN on 80 mel bins, then LFR: stack 7 consecutive frames with a
        // stride of 6, giving the model's expected 560-dim input.
        constexpr size_t kMel = 80, kStack = 7, kStride = 6;
        for (auto& frame : melFrames) {
            for (size_t i = 0; i < kMel && i < frame.size(); ++i)
                frame[i] = (frame[i] + shift_[i]) * scale_[i];
        }
        const size_t frames = melFrames.size() >= kStack
                                  ? (melFrames.size() - kStack) / kStride + 1 : 0;
        if (frames == 0) return false;
        std::vector<float> features(frames * kStack * kMel);
        for (size_t t = 0; t < frames; ++t) {
            for (size_t s = 0; s < kStack; ++s) {
                const auto& frame = melFrames[t * kStride + s];
                std::copy(frame.begin(), frame.begin() + kMel,
                          features.begin() + (t * kStack + s) * kMel);
            }
        }

        auto& session = model_->Session();
        auto& memory = model_->Memory();
        const int32_t lang = 0;    // auto-detected by this ONNX export
        const int32_t textnorm = 1;
        const int64_t speechShape[] = {1, static_cast<int64_t>(frames), 560};
        const int64_t scalarShape[] = {1};
        auto speech = Ort::Value::CreateTensor<float>(
            memory, features.data(), features.size(), speechShape, 3);
        int32_t lengthValue = static_cast<int32_t>(frames);
        Ort::Value lengths = Ort::Value::CreateTensor<int32_t>(
            memory, &lengthValue, 1, scalarShape, 1);
        int32_t langValue = lang;
        int32_t normValue = textnorm;
        lengths = Ort::Value::CreateTensor<int32_t>(memory, &lengthValue, 1, scalarShape, 1);
        auto languageTensor = Ort::Value::CreateTensor<int32_t>(memory, &langValue, 1,
                                                                scalarShape, 1);
        auto textnormTensor = Ort::Value::CreateTensor<int32_t>(memory, &normValue, 1,
                                                                scalarShape, 1);

        const char* inputNames[] = {"speech", "speech_lengths", "language", "textnorm"};
        const char* outputNames[] = {"ctc_logits", "encoder_out_lens"};
        std::array<Ort::Value, 4> inputs{std::move(speech), std::move(lengths),
                                         std::move(languageTensor),
                                         std::move(textnormTensor)};
        std::vector<Ort::Value> outputs = session.Run(
            Ort::RunOptions{nullptr}, inputNames, inputs.data(), 4, outputNames, 2);

        const float* logits = outputs[0].GetTensorMutableData<float>();
        const auto logitShape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        const int64_t steps = outputs[0].GetTensorTypeAndShapeInfo().GetShape()[1];
        const int64_t vocab = logitShape[2];
        const int32_t* outLens = outputs[1].GetTensorMutableData<int32_t>();
        const int64_t valid = outLens[0] > 0 ? std::min<int64_t>(outLens[0], steps) : steps;

        std::string raw;
        int previous = -1;
        for (int64_t t = 0; t < valid; ++t) {
            const float* row = logits + t * vocab;
            int best = 0;
            float bestValue = row[0];
            for (int64_t i = 1; i < vocab; ++i) {
                if (row[i] > bestValue) { bestValue = row[i]; best = static_cast<int>(i); }
            }
            if (best == 0) { previous = -1; continue; }
            if (best != previous && best < static_cast<int>(tokens_.size()))
                raw += tokens_[static_cast<size_t>(best)];
            previous = best;
        }
        const AsrText parsed = StripAsrTags(raw);
        language = parsed.language;
        text = ReplaceWordMarker(parsed.text);
        elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return true;
    }

private:
    std::vector<std::string> tokens_;
    std::vector<float> shift_;
    std::vector<float> scale_;
    std::unique_ptr<OnnxModel> model_;
    std::unique_ptr<Fbank> fbank_;
};

SenseVoice::SenseVoice() = default;
SenseVoice::~SenseVoice() = default;

bool SenseVoice::Initialize(const std::string& dir) {
    impl_ = std::make_unique<Impl>();
    if (!impl_->Initialize(dir)) { impl_.reset(); return false; }
    return true;
}

bool SenseVoice::Ready() const { return impl_ != nullptr; }

bool SenseVoice::Recognize(const std::vector<float>& pcm, std::string& text,
                           std::string& language, double& elapsedMs) {
    return impl_ && impl_->Recognize(pcm, text, language, elapsedMs);
}

} // namespace it
