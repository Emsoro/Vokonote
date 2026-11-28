// SPDX-License-Identifier: MIT
#include "onnx_model.h"

#include "util.h"

namespace it {

OnnxModel::OnnxModel(const std::string& pathUtf8, int threads)
    : env_(ORT_LOGGING_LEVEL_WARNING),
      memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    options_.SetIntraOpNumThreads(threads);
    options_.SetInterOpNumThreads(1);
    options_.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(env_, Utf8ToWide(pathUtf8).c_str(),
                                              options_);
}

OnnxModel::~OnnxModel() = default;

std::vector<const char*> OnnxModel::InputNames() const {
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<const char*> names;
    names.reserve(session_->GetInputCount());
    for (size_t i = 0; i < session_->GetInputCount(); ++i) {
        Ort::AllocatedStringPtr name = session_->GetInputNameAllocated(i, allocator);
        // Keep a long-lived copy: the AllocatedStringPtr frees its buffer.
        names.push_back(_strdup(name.get()));
    }
    return names;
}

std::vector<const char*> OnnxModel::OutputNames() const {
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<const char*> names;
    names.reserve(session_->GetOutputCount());
    for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
        Ort::AllocatedStringPtr name = session_->GetOutputNameAllocated(i, allocator);
        names.push_back(_strdup(name.get()));
    }
    return names;
}

} // namespace it
