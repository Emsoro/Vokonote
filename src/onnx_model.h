// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include <string>

#include "onnxruntime_cxx_api.h"

namespace it {

// Thin owner of the ORT environment and one session. Instances are used only
// from the inference thread; the host creates them at startup.
class OnnxModel final {
public:
    explicit OnnxModel(const std::string& pathUtf8, int threads = 2);
    ~OnnxModel();

    Ort::Session& Session() { return *session_; }
    Ort::MemoryInfo& Memory() { return memory_; }

    std::vector<const char*> InputNames() const;
    std::vector<const char*> OutputNames() const;

private:
    Ort::Env env_;
    Ort::SessionOptions options_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_;
};

} // namespace it
