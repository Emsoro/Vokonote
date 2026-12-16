// SPDX-License-Identifier: MIT
#include "moonshine.h"

#include "onnx_model.h"
#include "util.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace it {
namespace {

constexpr int kLayers = 14;
constexpr int kHeads = 10;
constexpr int kHeadDim = 64;
constexpr int64_t kBos = 1;
constexpr int64_t kEos = 2;
// A 44 s caption is ~150-180 Moonshine tokens; 128 used to hard-truncate the
// tail ("...their k"). The streaming-medium decoder uses RoPE, so it is not
// bounded to 128 positions. Leave generous headroom for long finals.
constexpr int kMaxTokens = 512;

struct Kv {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

std::string DecodeTokens(const std::vector<int64_t>& ids,
                         const std::unordered_map<int, std::string>& vocab) {
    std::string raw;
    for (int64_t id : ids) {
        auto it = vocab.find(static_cast<int>(id));
        if (it == vocab.end()) continue;
        const std::string& piece = it->second;
        if (piece == "<unk>" || piece == "<s>" || piece == "</s>") continue;
        if (piece.size() > 4 && piece.rfind("<0x", 0) == 0 && piece.back() == '>') {
            try {
                const unsigned long value = std::stoul(piece.substr(3, piece.size() - 4), nullptr, 16);
                raw.push_back(static_cast<char>(value & 0xFF));
            } catch (...) {
                // Ignore malformed byte-fallback tokens.
            }
            continue;
        }
        raw += piece;
    }
    // The tokenizer uses U+2581 (e2 96 81) as a word-boundary marker.
    std::string text;
    for (size_t i = 0; i < raw.size();) {
        if (i + 2 < raw.size() && static_cast<unsigned char>(raw[i]) == 0xE2 &&
            static_cast<unsigned char>(raw[i + 1]) == 0x96 &&
            static_cast<unsigned char>(raw[i + 2]) == 0x81) {
            text.push_back(' ');
            i += 3;
        } else {
            text.push_back(raw[i++]);
        }
    }
    size_t first = 0;
    while (first < text.size() && text[first] == ' ') ++first;
    return text.substr(first);
}

bool LoadVocab(const std::string& path, std::unordered_map<int, std::string>& vocab) {
    std::ifstream file(path);
    if (!file) return false;
    std::string line;
    while (std::getline(file, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        try {
            const int id = std::stoi(line.substr(0, tab));
            vocab[id] = line.substr(tab + 1);
        } catch (...) {
            // Ignore malformed lines.
        }
    }
    return !vocab.empty();
}

} // namespace

class Moonshine::Impl {
public:
    std::unique_ptr<OnnxModel> encoder;
    std::unique_ptr<OnnxModel> decoder;
    std::unordered_map<int, std::string> vocab;
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    std::unordered_map<std::string, size_t> inputIndex;
    std::unordered_map<std::string, size_t> outputIndex;

    bool BuildNameMaps() {
        for (auto* name : decoder->InputNames()) inputNames.emplace_back(name);
        for (auto* name : decoder->OutputNames()) outputNames.emplace_back(name);
        for (size_t i = 0; i < inputNames.size(); ++i) inputIndex[inputNames[i]] = i;
        for (size_t i = 0; i < outputNames.size(); ++i) outputIndex[outputNames[i]] = i;
        return inputNames.size() == 3 + 4 * kLayers && outputNames.size() == 1 + 4 * kLayers;
    }
};

Moonshine::Moonshine() : impl_(std::make_unique<Impl>()) {}
Moonshine::~Moonshine() = default;

bool Moonshine::Initialize(const std::string& modelDirUtf8) {
    try {
        impl_->encoder = std::make_unique<OnnxModel>(
            JoinPath(modelDirUtf8, "encoder_model_quantized.onnx"), 2);
        impl_->decoder = std::make_unique<OnnxModel>(
            JoinPath(modelDirUtf8, "decoder_model_merged_quantized.onnx"), 2);
        if (!impl_->BuildNameMaps()) {
            Log("moonshine: unexpected decoder IO layout");
            return false;
        }
        const std::string exeVocab = JoinPath(ExeDirUtf8(), "moonshine_vocab.tsv");
        const std::string dirVocab = JoinPath(modelDirUtf8, "moonshine_vocab.tsv");
        if (!LoadVocab(exeVocab, impl_->vocab) && !LoadVocab(dirVocab, impl_->vocab)) {
            Log("moonshine: moonshine_vocab.tsv not found");
            return false;
        }
        Log("moonshine: models ready, vocab=" + std::to_string(impl_->vocab.size()));
        return true;
    } catch (const std::exception& e) {
        Log(std::string("moonshine: init failed: ") + e.what());
        return false;
    }
}

bool Moonshine::Ready() const { return impl_->encoder && impl_->decoder && !impl_->vocab.empty(); }

bool Moonshine::Recognize(const std::vector<float>& pcm, std::string& text,
                          std::string& language, double& elapsedMs) {
    const auto started = std::chrono::steady_clock::now();
    try {
        if (!Ready()) return false;

        // The encoder reshapes input_values to [batch, -1, 80], so the sample
        // count must be a multiple of 80.
        std::vector<float> audio = pcm;
        const size_t padding = (80 - (audio.size() % 80)) % 80;
        audio.resize(audio.size() + padding, 0.0f);
        const int64_t samples = static_cast<int64_t>(audio.size());
        const std::vector<int64_t> audioShape{1, samples};
        Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        Ort::Value inputValues = Ort::Value::CreateTensor<float>(
            memory, audio.data(), audio.size(), audioShape.data(), audioShape.size());
        std::vector<int64_t> maskData(static_cast<size_t>(samples), 1);
        Ort::Value attentionMask = Ort::Value::CreateTensor<int64_t>(
            memory, maskData.data(), maskData.size(), audioShape.data(), audioShape.size());
        Ort::Value encoderInputs[] = {std::move(inputValues), std::move(attentionMask)};
        const char* encoderInputNames[] = {"input_values", "attention_mask"};
        const char* encoderOutputNames[] = {"encoder_hidden_states"};
        auto encoderOutputs = impl_->encoder->Session().Run(
            Ort::RunOptions{nullptr}, encoderInputNames, encoderInputs, 2,
            encoderOutputNames, 1);

        const float* hidden = encoderOutputs[0].GetTensorData<float>();
        const auto hiddenShape = encoderOutputs[0].GetTensorTypeAndShapeInfo().GetShape();
        const int64_t encLen = hiddenShape[1];
        const std::vector<float> hiddenVec(hidden, hidden + hiddenShape[1] * hiddenShape[2]);

        // KV caches: decoder starts empty, encoder cache starts as zeros and is
        // replaced by the first decoder pass (use_cache_branch=false).
        const std::vector<int64_t> zeroDecShape{1, kHeads, 0, kHeadDim};
        const std::vector<int64_t> zeroEncShape{1, kHeads, encLen, kHeadDim};
        std::vector<float> dummy(1, 0.0f);
        std::vector<Kv> decK(kLayers), decV(kLayers), encK(kLayers), encV(kLayers);
        for (int layer = 0; layer < kLayers; ++layer) {
            decK[layer].shape = zeroDecShape;
            decV[layer].shape = zeroDecShape;
            encK[layer].shape = zeroEncShape;
            encK[layer].data.assign(static_cast<size_t>(encLen * kHeads * kHeadDim), 0.0f);
            encV[layer] = encK[layer];
        }

        std::vector<int64_t> generated;
        int64_t token = kBos;
        std::vector<Ort::Value> outputs;
        for (int step = 0; step < kMaxTokens; ++step) {
            const bool first = step == 0;
            std::vector<Ort::Value> inputs(impl_->inputNames.size());
            const std::vector<int64_t> tokenShape{1, 1};
            inputs[0] = Ort::Value::CreateTensor<int64_t>(
                memory, &token, 1, tokenShape.data(), tokenShape.size());
            inputs[1] = Ort::Value::CreateTensor<float>(
                memory, const_cast<float*>(hiddenVec.data()), hiddenVec.size(),
                hiddenShape.data(), hiddenShape.size());
            for (int layer = 0; layer < kLayers; ++layer) {
                auto makeTensor = [&](const Kv& kv) {
                    const float* data = kv.data.empty() ? dummy.data() : kv.data.data();
                    return Ort::Value::CreateTensor<float>(
                        memory, const_cast<float*>(data), std::max<size_t>(kv.data.size(), 1),
                        kv.shape.data(), kv.shape.size());
                };
                inputs[impl_->inputIndex["past_key_values." + std::to_string(layer) + ".decoder.key"]] = makeTensor(decK[layer]);
                inputs[impl_->inputIndex["past_key_values." + std::to_string(layer) + ".decoder.value"]] = makeTensor(decV[layer]);
                inputs[impl_->inputIndex["past_key_values." + std::to_string(layer) + ".encoder.key"]] = makeTensor(encK[layer]);
                inputs[impl_->inputIndex["past_key_values." + std::to_string(layer) + ".encoder.value"]] = makeTensor(encV[layer]);
            }
            std::array<bool, 1> useCache{!first};
            const std::vector<int64_t> useCacheShape{1};
            inputs[impl_->inputIndex["use_cache_branch"]] = Ort::Value::CreateTensor<bool>(
                memory, useCache.data(), 1, useCacheShape.data(), useCacheShape.size());

            std::vector<const char*> inNames(impl_->inputNames.size());
            for (size_t i = 0; i < inNames.size(); ++i) inNames[i] = impl_->inputNames[i].c_str();
            std::vector<const char*> outNames(impl_->outputNames.size());
            for (size_t i = 0; i < outNames.size(); ++i) outNames[i] = impl_->outputNames[i].c_str();

            outputs = impl_->decoder->Session().Run(
                Ort::RunOptions{nullptr}, inNames.data(), inputs.data(), inputs.size(),
                outNames.data(), outNames.size());

            const float* logits = outputs[0].GetTensorData<float>();
            const auto logitShape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
            const size_t vocabSize = static_cast<size_t>(logitShape[2]);
            token = static_cast<int64_t>(std::max_element(logits, logits + vocabSize) - logits);
            generated.push_back(token);
            if (token == kEos) break;

            // Copy present KV tensors into stable buffers for the next step.
            auto copyKv = [&](const std::string& name, Kv& slot) {
                auto found = impl_->outputIndex.find(name);
                if (found == impl_->outputIndex.end()) return;
                const Ort::Value& value = outputs[found->second];
                const auto shape = value.GetTensorTypeAndShapeInfo().GetShape();
                size_t count = 1;
                for (int64_t dim : shape) count *= static_cast<size_t>(std::max<int64_t>(dim, 0));
                const float* data = value.GetTensorData<float>();
                slot.shape = shape;
                slot.data.assign(data, data + count);
            };
            for (int layer = 0; layer < kLayers; ++layer) {
                const std::string suffix = std::to_string(layer);
                copyKv("present." + suffix + ".decoder.key", decK[layer]);
                copyKv("present." + suffix + ".decoder.value", decV[layer]);
                copyKv("present." + suffix + ".encoder.key", encK[layer]);
                copyKv("present." + suffix + ".encoder.value", encV[layer]);
            }
        }

        Log("moonshine: generated " + std::to_string(generated.size()) +
            " tokens (cap " + std::to_string(kMaxTokens) + ")");
        text = DecodeTokens(generated, impl_->vocab);
        language = "en";
        elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        return !text.empty();
    } catch (const std::exception& e) {
        Log(std::string("moonshine: recognize failed: ") + e.what());
        return false;
    }
}

} // namespace it
