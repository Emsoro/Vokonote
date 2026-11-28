// SPDX-License-Identifier: MIT
#include "vad.h"

#include "onnx_model.h"
#include "util.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace it {

class Vad::Impl {
public:
    bool Initialize(const std::string& path) {
        model_ = std::make_unique<OnnxModel>(path, 1);
        ResetState();
        Log("Silero VAD: ONNX ready");
        return true;
    }

    void ResetState() {
        std::fill(h_.begin(), h_.end(), 0.0f);
        std::fill(c_.begin(), c_.end(), 0.0f);
        first_ = true;
    }

    float Process(const float* samples, size_t count) {
        if (!model_) return 0.0f;
        if (count > kWindow) samples += count - kWindow;
        const int64_t inputShape[] = {1, static_cast<int64_t>(kWindow)};
        const int64_t stateShape[] = {2, 1, 64};
        auto input = Ort::Value::CreateTensor<float>(
            model_->Memory(), const_cast<float*>(samples), kWindow, inputShape, 2);
        const int64_t sr = 16000;
        auto srTensor = Ort::Value::CreateTensor<int64_t>(
            model_->Memory(), const_cast<int64_t*>(&sr), 1, nullptr, 0);
        auto h = Ort::Value::CreateTensor<float>(model_->Memory(), h_.data(), h_.size(),
                                                 stateShape, 3);
        auto c = Ort::Value::CreateTensor<float>(model_->Memory(), c_.data(), c_.size(),
                                                 stateShape, 3);
        const char* inputNames[] = {"input", "sr", "h", "c"};
        const char* outputNames[] = {"output", "hn", "cn"};
        std::array<Ort::Value, 4> inputs{std::move(input), std::move(srTensor),
                                         std::move(h), std::move(c)};
        auto outputs = model_->Session().Run(Ort::RunOptions{nullptr}, inputNames,
                                             inputs.data(), 4, outputNames, 3);
        const float probability = std::clamp(
            outputs[0].GetTensorMutableData<float>()[0], 0.0f, 1.0f);
        const float* hn = outputs[1].GetTensorMutableData<float>();
        const float* cn = outputs[2].GetTensorMutableData<float>();
        std::copy(hn, hn + h_.size(), h_.begin());
        std::copy(cn, cn + c_.size(), c_.begin());
        first_ = false;
        return probability;
    }

private:
    std::unique_ptr<OnnxModel> model_;
    std::array<float, 128> h_{};
    std::array<float, 128> c_{};
    bool first_ = true;
};

Vad::Vad() = default;
Vad::~Vad() = default;

bool Vad::Initialize(const std::string& path) {
    impl_ = std::make_unique<Impl>();
    if (!impl_->Initialize(path)) { impl_.reset(); return false; }
    return true;
}

bool Vad::Ready() const { return impl_ != nullptr; }

float Vad::Process(const float* samples, size_t count) {
    return impl_ ? impl_->Process(samples, count) : 0.0f;
}

void Vad::ResetState() {
    if (impl_) impl_->ResetState();
}

} // namespace it
