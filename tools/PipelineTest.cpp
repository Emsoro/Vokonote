// SPDX-License-Identifier: MIT
// Dev-only console harness: checks the pure-C++ ASR + translation pipeline
// against a 16 kHz mono float32 WAV file.
#include "audio_source.h"
#include "engine.h"
#include "fbank.h"
#include "moonshine.h"
#include "tokenizer.h"
#include "translator.h"
#include "util.h"
#include "vad.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static bool ReadFloatWav(const std::string& path, std::vector<float>& pcm,
                         int& sampleRate) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    char header[12];
    file.read(header, 12);
    if (std::string(header, 4) != "RIFF" || std::string(header + 8, 4) != "WAVE")
        return false;
    sampleRate = 0;
    while (true) {
        char id[4], sizeBytes[4];
        if (!file.read(id, 4) || !file.read(sizeBytes, 4)) break;
        const unsigned size = static_cast<unsigned char>(sizeBytes[0]) |
            (static_cast<unsigned char>(sizeBytes[1]) << 8) |
            (static_cast<unsigned char>(sizeBytes[2]) << 16) |
            (static_cast<unsigned char>(sizeBytes[3]) << 24);
        const std::string chunkId(id, 4);
        if (chunkId == "fmt ") {
            char fmt[16];
            file.read(fmt, 16);
            sampleRate = static_cast<unsigned char>(fmt[4]) |
                (static_cast<unsigned char>(fmt[5]) << 8) |
                (static_cast<unsigned char>(fmt[6]) << 16) |
                (static_cast<unsigned char>(fmt[7]) << 24);
            // Skip any extra format bytes.
            if (size > 16) file.seekg(size - 16, std::ios::cur);
        } else if (chunkId == "data") {
            pcm.resize(size / sizeof(float));
            file.read(reinterpret_cast<char*>(pcm.data()), size);
            return sampleRate == 16000;
        } else {
            file.seekg(size + (size % 2), std::ios::cur);
        }
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--engine-file") {
        it::Engine engine;
        std::string error;
        if (!engine.Initialize("models")) {
            std::printf("engine init failed\n");
            return 1;
        }
        const std::string wavPath = argc > 2 ? argv[2] : "models/test_output.wav";
        const bool started = engine.StartFile(
            wavPath,
            [](it::Engine::Result result) {
                if (result.type == it::Engine::Result::Type::Status) {
                    std::printf("[STATUS] %s\n", result.message.c_str());
                } else if (result.type == it::Engine::Result::Type::Partial) {
                    if (result.clearPreview) {
                        std::printf("[PARTIAL-CLEAR]\n");
                    } else {
                        std::printf("[PARTIAL] %s", result.source.c_str());
                        if (!result.target.empty())
                            std::printf(" | ZH=%s", result.target.c_str());
                        std::printf("\n");
                    }
                } else {
                    std::printf("[SEGMENT] src=%s\n[TRANSLATION] %s\n",
                                result.source.c_str(), result.target.c_str());
                }
                std::fflush(stdout);
            }, error);
        std::printf("StartFile=%d error=[%s]\n", started ? 1 : 0, error.c_str());
        std::fflush(stdout);
        if (started) {
            std::vector<float> pcm;
            int sampleRate = 0;
            double waitSeconds = 36.0;
            if (ReadFloatWav(wavPath, pcm, sampleRate) && sampleRate > 0 &&
                !pcm.empty()) {
                waitSeconds = std::max(
                    36.0, static_cast<double>(pcm.size()) / sampleRate + 8.0);
            }
            std::printf("[INFO] wait=%.1fs\n", waitSeconds);
            std::fflush(stdout);
            const int waitSec = static_cast<int>(waitSeconds + 0.999);
            for (int second = 1; second <= waitSec; ++second) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                if (second <= 14 || second % 10 == 0 || second == waitSec) {
                    std::printf("[INFO] t=%ds level=%.3f segments=%d\n", second,
                                engine.CurrentLevel(), engine.SegmentCount());
                    std::fflush(stdout);
                }
            }
            std::printf("[INFO] segments=%d level=%.3f\n", engine.SegmentCount(),
                        engine.CurrentLevel());
            std::fflush(stdout);
            engine.Stop();
        }
        return started ? 0 : 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--audio-test") {
        it::AudioSource::Kind kind = it::AudioSource::Kind::Microphone;
        if (argc > 2) {
            const std::string name = argv[2];
            if (name == "system") kind = it::AudioSource::Kind::System;
            else if (name == "both") kind = it::AudioSource::Kind::Both;
        }
        it::AudioSource source;
        std::string error;
        size_t blocks = 0;
        const bool started = source.Start(kind,
                                          [&](const float*, size_t) { ++blocks; },
                                          error);
        std::printf("AudioSource(%s) start=%d error=[%s]\n",
                    it::AudioSource::KindName(kind), started ? 1 : 0,
                    error.c_str());
        std::fflush(stdout);
        if (started) {
            std::this_thread::sleep_for(std::chrono::seconds(3));
            source.Stop();
        }
        std::printf("blocks received=%zu\n", blocks);
        std::fflush(stdout);
        return started ? 0 : 1;
    }
    if (argc < 3) {
        std::printf("usage: PipelineTest <models-dir> <16k-float32.wav>\n");
        return 2;
    }
    const std::string root = argv[1];
    std::vector<float> pcm;
    int sampleRate = 0;
    if (!ReadFloatWav(argv[2], pcm, sampleRate)) {
        std::printf("cannot read WAV (need 16 kHz float32)\n");
        return 2;
    }
    std::printf("audio: %zu samples @ %d Hz\n", pcm.size(), sampleRate);
    std::fflush(stdout);
    if (argc > 3) {
        it::Fbank fbank(16000, 80, 25.0, 10.0);
        auto mel = fbank.Compute(pcm.data(), pcm.size());
        std::ofstream dump(argv[3], std::ios::binary);
        for (const auto& frame : mel)
            dump.write(reinterpret_cast<const char*>(frame.data()),
                       frame.size() * sizeof(float));
        std::printf("dumped %zu mel frames\n", mel.size());
        std::fflush(stdout);
    }

    auto loadModels = [&](it::Vad& vad, it::Moonshine& asr) {
        std::printf("initializing VAD...\n");
        std::fflush(stdout);
        vad.Initialize(it::JoinPath(root, "silero-vad-onnx/silero_vad.onnx"));
        std::printf("VAD ready\n");
        std::fflush(stdout);
        std::printf("initializing Moonshine...\n");
        std::fflush(stdout);
        if (!asr.Initialize(it::JoinPath(root, "MoonshineStreamingMedium"))) {
            std::printf("Moonshine init failed\n");
            return false;
        }
        std::printf("Moonshine ready\n");
        std::fflush(stdout);
        return true;
    };

    it::Vad vad;
    it::Moonshine asr;
    if (argc > 4 && std::string(argv[4]) == "--threaded") {
        std::thread worker([&] { loadModels(vad, asr); });
        std::printf("joining worker...\n");
        std::fflush(stdout);
        worker.join();
        std::printf("joined\n");
        std::fflush(stdout);
    } else {
        loadModels(vad, asr);
    }

    vad.ResetState();
    float maxProbability = 0.0f;
    size_t speechBlocks = 0;
    for (size_t offset = 0; offset + it::Vad::kWindow <= pcm.size();
         offset += it::Vad::kWindow) {
        const float probability = vad.Process(pcm.data() + offset, it::Vad::kWindow);
        maxProbability = std::max(maxProbability, probability);
        if (probability >= 0.5f) ++speechBlocks;
    }
    std::printf("VAD: max probability=%.3f, speech blocks=%zu\n", maxProbability,
                speechBlocks);
    std::fflush(stdout);

    std::string text, language;
    double asrMs = 0;
    if (!asr.Recognize(pcm, text, language, asrMs)) {
        std::printf("ASR failed\n");
        return 1;
    }
    std::printf("ASR [%s] %s (%.0f ms)\n", language.c_str(), text.c_str(), asrMs);
    std::fflush(stdout);

    it::Tokenizer tokenizer;
    tokenizer.Load(it::JoinPath(root, "opus-mt-en-zh-onnx/source_vocab.tsv"));
    const auto ids = tokenizer.Encode(text);
    std::printf("tokens (%zu):", ids.size());
    for (auto id : ids) std::printf(" %lld", static_cast<long long>(id));
    std::printf("\n");
    std::fflush(stdout);

    it::Translator translator;
    std::printf("initializing translator...\n");
    std::fflush(stdout);
    if (!translator.Initialize(it::JoinPath(root, "opus-mt-en-zh-onnx"))) {
        std::printf("translator init failed\n");
        return 1;
    }
    std::string translated;
    double translateMs = 0;
    if (!translator.Translate(text, translated, translateMs)) {
        std::printf("translation failed\n");
        return 1;
    }
    std::printf("TRANSLATION [%s] (%.0f ms)\n", translated.c_str(), translateMs);
    std::fflush(stdout);
    return 0;
}
