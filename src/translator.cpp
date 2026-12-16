// SPDX-License-Identifier: MIT
#include "translator.h"

#include "onnx_model.h"
#include "tokenizer.h"
#include "util.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <utility>
#include <vector>

namespace it {
namespace {

constexpr int kLayers = 6;
constexpr int kHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kHidden = 512;
// Final VAD windows can produce long captions. The decoder has 512 position
// slots; 256 generation steps keeps those captions complete without truncating
// the last clause at the former 128-token cap.
constexpr int kMaxLength = 256;
constexpr int kMaxSourceLength = 512;
constexpr int64_t kEos = 0;
constexpr int64_t kDecoderStart = 65000; // Marian's pad token, per config.json

// Greedy decoding can get stuck repeating one phrase instead of emitting EOS
// (e.g. "她们/她们/她们..." for a long clause). Detect a short cycle (up to
// 4 tokens) once it has appeared four times. Requiring four cycles - not
// three - avoids mistaking legitimate short repeats ("very, very") for a
// loop, while still stopping a real degeneracy after only a few tokens.
size_t RepetitionPeriod(const std::vector<int64_t>& generated) {
    const size_t count = generated.size();
    for (size_t period = 1; period <= 4 && period * 4 <= count; ++period) {
        bool repeated = true;
        for (size_t i = count - period * 3; i + period <= count; ++i) {
            if (generated[i] != generated[i - period]) {
                repeated = false;
                break;
            }
        }
        if (repeated) return period;
    }
    return 0;
}

bool IsSpace(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string Trim(const std::string& text) {
    size_t first = 0;
    while (first < text.size() && IsSpace(static_cast<unsigned char>(text[first])))
        ++first;
    size_t last = text.size();
    while (last > first && IsSpace(static_cast<unsigned char>(text[last - 1])))
        --last;
    return text.substr(first, last - first);
}

// Long ASR captions often arrive without punctuation. The translation model
// can emit EOS early on such an input and silently drop the final clause.
// Sentence punctuation and ~40-word windows keep every chunk in the range the
// model translates reliably.
std::vector<std::string> SplitForTranslation(const std::string& text) {
    constexpr size_t kMaxWords = 40;
    constexpr size_t kMaxChars = 240;
    std::vector<std::string> chunks;
    std::string current;
    size_t words = 0;
    auto flush = [&]() {
        const std::string piece = Trim(current);
        if (!piece.empty()) chunks.push_back(piece);
        current.clear();
        words = 0;
    };
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (!IsSpace(c) && (i == 0 || IsSpace(static_cast<unsigned char>(text[i - 1]))))
            ++words;
        current.push_back(text[i]);
        const bool boundary = c == '.' || c == '!' || c == '?' || c == ';';
        if (boundary || words >= kMaxWords || current.size() >= kMaxChars) flush();
    }
    flush();
    return chunks;
}

bool HasSentenceEnding(const std::string& text) {
    if (text.empty()) return false;
    const unsigned char c = static_cast<unsigned char>(text.back());
    if (c == '.' || c == '!' || c == '?' || c == ';') return true;
    const auto endsWith = [&](const char* bytes, size_t size) {
        return text.size() >= size &&
               text.compare(text.size() - size, size, bytes) == 0;
    };
    return endsWith("\xE3\x80\x82", 3) || endsWith("\xEF\xBC\x81", 3) ||
           endsWith("\xEF\xBC\x9F", 3) || endsWith("\xEF\xBC\x9B", 3);
}

std::string JoinTranslations(const std::vector<std::string>& parts) {
    std::string result;
    for (const std::string& part : parts) {
        if (part.empty()) continue;
        if (!result.empty() && !HasSentenceEnding(result)) result += "。";
        result += part;
    }
    return result;
}

} // namespace

class Translator::Impl {
public:
    bool Initialize(const std::string& dir) {
        if (!source_.Load(JoinPath(dir, "source_vocab.tsv")) ||
            !target_.Load(JoinPath(dir, "target_vocab.tsv"))) {
            Log("translator: cannot load vocab TSV");
            return false;
        }
        encoder_ = std::make_unique<OnnxModel>(
            JoinPath(dir, "onnx/encoder_model.onnx"), 2);
        decoder_ = std::make_unique<OnnxModel>(
            JoinPath(dir, "onnx/decoder_model_merged.onnx"), 2);
        Log("translator: ONNX ready");
        return true;
    }

    bool Translate(const std::string& english, std::string& chinese,
                   double& elapsedMs) {
        if (!encoder_ || !decoder_ || english.empty()) return false;
        const auto start = std::chrono::steady_clock::now();
        const std::vector<std::string> chunks = SplitForTranslation(english);
        if (chunks.empty()) return false;
        std::vector<std::string> parts;
        parts.reserve(chunks.size());
        for (const std::string& chunk : chunks) {
            std::string part;
            if (!TranslateChunk(chunk, part)) return false;
            parts.push_back(std::move(part));
        }
        chinese = JoinTranslations(parts);
        elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return true;
    }

    bool TranslateChunk(const std::string& english, std::string& chinese) {
        if (!encoder_ || !decoder_ || english.empty()) return false;
        const std::vector<int64_t> inputIds = source_.Encode(english);
        const int64_t length = static_cast<int64_t>(inputIds.size());
        if (length > kMaxSourceLength) return false;

        const int64_t encoderShape[] = {1, length};
        auto encoderInput = Ort::Value::CreateTensor<int64_t>(
            encoder_->Memory(), const_cast<int64_t*>(inputIds.data()),
            inputIds.size(), encoderShape, 2);
        std::vector<int64_t> mask(static_cast<size_t>(length), 1);
        auto attentionMask = Ort::Value::CreateTensor<int64_t>(
            encoder_->Memory(), mask.data(), mask.size(), encoderShape, 2);
        const char* encoderInputs[] = {"input_ids", "attention_mask"};
        const char* encoderOutputs[] = {"last_hidden_state"};
        std::array<Ort::Value, 2> encoderValues{std::move(encoderInput),
                                                std::move(attentionMask)};
        std::vector<Ort::Value> encoderResult = encoder_->Session().Run(
            Ort::RunOptions{nullptr}, encoderInputs, encoderValues.data(), 2,
            encoderOutputs, 1);
        Ort::Value hidden = std::move(encoderResult[0]);
        const float* hiddenData = hidden.GetTensorMutableData<float>();
        const int64_t hiddenShape[] = {1, length, kHidden};

        // Pre-allocate two sets of past-state buffers and alternate between
        // them. ORT may alias input/output buffers when use_cache_branch=true;
        // copying into a separate set avoids dangling pointers and in-place
        // overlap, and fixed allocations avoid reallocation entirely.
        const size_t decoderCapacity =
            static_cast<size_t>(kLayers * kHeads * kMaxLength * kHeadDim);
        const size_t encoderCapacity =
            static_cast<size_t>(kLayers * kHeads * kMaxSourceLength * kHeadDim);
        std::vector<float> decoderKey[2], decoderValue[2];
        std::vector<float> encoderKey, encoderValue;
        for (int i = 0; i < 2; ++i) {
            decoderKey[i].assign(decoderCapacity, 0.0f);
            decoderValue[i].assign(decoderCapacity, 0.0f);
        }
        // With use_cache_branch=true the graph returns EMPTY present encoder
        // states, so the encoder K/V computed on the first step are reused.
        encoderKey.assign(encoderCapacity, 0.0f);
        encoderValue.assign(encoderCapacity, 0.0f);
        int current = 0;

        std::vector<int64_t> generated;
        int64_t token = kDecoderStart;
        // Translation length is bounded by the source length; a one-word input
        // that misses EOS must not run all the way to the 128-token cap.
        const int maxSteps = std::min<int>(
            kMaxLength, std::max<int>(8, static_cast<int>(length) * 4));
        for (int step = 0; step < maxSteps; ++step) {
            const int64_t pastLength = step;
            const int64_t decoderPastShape[] = {1, kHeads, pastLength, kHeadDim};
            const int64_t encoderPastShape[] = {1, kHeads, length, kHeadDim};
            const int64_t tokenShape[] = {1, 1};
            const int64_t boolShape[] = {1};
            const size_t decoderChunk =
                static_cast<size_t>(kHeads * pastLength * kHeadDim);
            const size_t encoderChunk = static_cast<size_t>(kHeads * length * kHeadDim);
            int64_t tokenValue = token;
            bool useCache = step > 0;

            auto maskTensor = Ort::Value::CreateTensor<int64_t>(
                decoder_->Memory(), mask.data(), mask.size(), encoderShape, 2);
            auto tokenTensor = Ort::Value::CreateTensor<int64_t>(
                decoder_->Memory(), &tokenValue, 1, tokenShape, 2);
            auto hiddenTensor = Ort::Value::CreateTensor<float>(
                decoder_->Memory(), const_cast<float*>(hiddenData),
                static_cast<size_t>(length * kHidden), hiddenShape, 3);
            auto cacheTensor = Ort::Value::CreateTensor<bool>(
                decoder_->Memory(), &useCache, 1, boolShape, 1);

            std::vector<Ort::Value> inputs;
            inputs.reserve(29);
            inputs.push_back(std::move(maskTensor));
            inputs.push_back(std::move(tokenTensor));
            inputs.push_back(std::move(hiddenTensor));
            for (int layer = 0; layer < kLayers; ++layer) {
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    decoder_->Memory(), decoderKey[current].data() + layer * decoderChunk,
                    decoderChunk, decoderPastShape, 4));
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    decoder_->Memory(), decoderValue[current].data() + layer * decoderChunk,
                    decoderChunk, decoderPastShape, 4));
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    decoder_->Memory(), encoderKey.data() + layer * encoderChunk,
                    encoderChunk, encoderPastShape, 4));
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    decoder_->Memory(), encoderValue.data() + layer * encoderChunk,
                    encoderChunk, encoderPastShape, 4));
            }
            inputs.push_back(std::move(cacheTensor));

            auto outputs = decoder_->Session().Run(
                Ort::RunOptions{nullptr}, DecoderInputNames().data(), inputs.data(),
                inputs.size(), DecoderOutputNames().data(), DecoderOutputNames().size());

            const float* logits = outputs[0].GetTensorMutableData<float>();
            const int64_t vocab = outputs[0].GetTensorTypeAndShapeInfo().GetShape()[2];
            int64_t best = 0;
            float bestValue = logits[0];
            for (int64_t i = 1; i < vocab; ++i) {
                if (logits[i] > bestValue) { bestValue = logits[i]; best = i; }
            }
            token = best;
            if (token == kEos) break;
            generated.push_back(token);
            // Stop a decoding loop for any input length. Short prompts used to
            // be the only guarded case, but long chunks can also degenerate
            // into "她们/她们/她们..." and run to the step cap. Requiring four
            // identical cycles keeps genuine short repeats intact; on trigger
            // drop the extra cycles but keep one copy so the phrase is not lost.
            if (const size_t period = RepetitionPeriod(generated); period > 0) {
                generated.resize(generated.size() - period * 3);
                break;
            }

            const size_t nextDecoderChunk =
                static_cast<size_t>(kHeads * (step + 1) * kHeadDim);
            const int next = 1 - current;
            for (int layer = 0; layer < kLayers; ++layer) {
                CopyPresent(outputs[1 + layer * 4 + 0], decoderKey[next].data(),
                            layer, nextDecoderChunk);
                CopyPresent(outputs[1 + layer * 4 + 1], decoderValue[next].data(),
                            layer, nextDecoderChunk);
                if (!useCache) {
                    CopyPresent(outputs[1 + layer * 4 + 2], encoderKey.data(),
                                layer, encoderChunk);
                    CopyPresent(outputs[1 + layer * 4 + 3], encoderValue.data(),
                                layer, encoderChunk);
                }
            }
            current = next;
        }

        chinese = target_.Decode(generated);
        return true;
    }

private:
    static const std::vector<const char*>& DecoderInputNames() {
        static const std::vector<const char*> names = [] {
            std::vector<const char*> result{"encoder_attention_mask", "input_ids",
                                            "encoder_hidden_states"};
            for (int layer = 0; layer < kLayers; ++layer) {
                const std::string prefix = "past_key_values." + std::to_string(layer) + ".";
                result.push_back(_strdup((prefix + "decoder.key").c_str()));
                result.push_back(_strdup((prefix + "decoder.value").c_str()));
                result.push_back(_strdup((prefix + "encoder.key").c_str()));
                result.push_back(_strdup((prefix + "encoder.value").c_str()));
            }
            result.push_back("use_cache_branch");
            return result;
        }();
        return names;
    }

    static const std::vector<const char*>& DecoderOutputNames() {
        static const std::vector<const char*> names = [] {
            std::vector<const char*> result{"logits"};
            for (int layer = 0; layer < kLayers; ++layer) {
                const std::string prefix = "present." + std::to_string(layer) + ".";
                result.push_back(_strdup((prefix + "decoder.key").c_str()));
                result.push_back(_strdup((prefix + "decoder.value").c_str()));
                result.push_back(_strdup((prefix + "encoder.key").c_str()));
                result.push_back(_strdup((prefix + "encoder.value").c_str()));
            }
            return result;
        }();
        return names;
    }

    static void CopyPresent(Ort::Value& value, float* destination, int layer,
                            size_t chunk) {
        const float* source = value.GetTensorMutableData<float>();
        std::copy(source, source + chunk, destination + static_cast<size_t>(layer) * chunk);
    }

    Tokenizer source_;
    Tokenizer target_;
    std::unique_ptr<OnnxModel> encoder_;
    std::unique_ptr<OnnxModel> decoder_;
};

Translator::Translator() = default;
Translator::~Translator() = default;

bool Translator::Initialize(const std::string& dir) {
    impl_ = std::make_unique<Impl>();
    if (!impl_->Initialize(dir)) { impl_.reset(); return false; }
    return true;
}

bool Translator::Ready() const { return impl_ != nullptr; }

bool Translator::Translate(const std::string& english, std::string& chinese,
                           double& elapsedMs) {
    return impl_ && impl_->Translate(english, chinese, elapsedMs);
}

} // namespace it
