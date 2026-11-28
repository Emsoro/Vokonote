// SPDX-License-Identifier: MIT
// Log-mel filterbank features for SenseVoice: 16 kHz, 25 ms window, 10 ms hop,
// 80 mel bins. Implemented in plain C++ so the runtime has no torch/kaldi/Python
// dependency. Uses a radix-2 FFT with the frame zero-padded to 512 samples.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace it {

class Fbank {
public:
    Fbank(int sampleRate = 16000, int nMel = 80, double frameMs = 25.0,
          double hopMs = 10.0, float inputScale = 32768.0f)
        : sampleRate_(sampleRate), nMel_(nMel), inputScale_(inputScale),
          frameSize_(static_cast<size_t>(sampleRate * frameMs / 1000.0)),
          hopSize_(static_cast<size_t>(sampleRate * hopMs / 1000.0)) {
        fftSize_ = 1;
        while (fftSize_ < frameSize_) fftSize_ <<= 1;
        window_.resize(frameSize_);
        for (size_t i = 0; i < frameSize_; ++i) {
            // Hamming, matching Kaldi's default window for SenseVoice.
            window_[i] = static_cast<float>(
                0.54 - 0.46 * std::cos(2.0 * kPi * static_cast<double>(i) /
                                       (frameSize_ - 1)));
        }
        BuildMelFilters();
    }

    // Returns [numFrames][nMel] natural-log filterbank energies.
    std::vector<std::vector<float>> Compute(const float* pcm, size_t length) const {
        std::vector<std::vector<float>> features;
        if (length == 0 || frameSize_ < 2) return features;
        const size_t frames = length >= frameSize_
                                  ? (length - frameSize_) / hopSize_ + 1
                                  : 1;
        features.reserve(frames);
        std::vector<std::complex<double>> spectrum(fftSize_);
        for (size_t f = 0; f < frames; ++f) {
            std::fill(spectrum.begin(), spectrum.end(), std::complex<double>(0.0, 0.0));
            const size_t start = f * hopSize_;
            // Kaldi-style front end: scale to PCM16 units, remove DC, apply
            // pre-emphasis (0.97) and finally the window, before the FFT.
            std::vector<double> frame(frameSize_);
            double sum = 0.0;
            for (size_t i = 0; i < frameSize_; ++i) {
                const size_t index = start + i;
                frame[i] = (index < length ? pcm[index] : 0.0f) * inputScale_;
                sum += frame[i];
            }
            const double mean = sum / frameSize_;
            for (size_t i = 0; i < frameSize_; ++i) frame[i] -= mean;
            for (size_t i = frameSize_ - 1; i > 0; --i)
                frame[i] -= 0.97 * frame[i - 1];
            for (size_t i = 0; i < frameSize_; ++i)
                spectrum[i] = std::complex<double>(frame[i] * window_[i], 0.0);
            ComplexFFT(spectrum);
            std::vector<float> mel(static_cast<size_t>(nMel_));
            for (int m = 0; m < nMel_; ++m) {
                double energy = 0.0;
                for (const auto& bin : filters_[static_cast<size_t>(m)]) {
                    const auto& value = spectrum[bin.index];
                    energy += (value.real() * value.real() + value.imag() * value.imag()) *
                              bin.weight;
                }
                mel[static_cast<size_t>(m)] =
                    static_cast<float>(std::log(std::max(energy, 1e-10)));
            }
            features.push_back(std::move(mel));
        }
        return features;
    }

    size_t frameSize() const { return frameSize_; }
    size_t hopSize() const { return hopSize_; }

private:
    static constexpr double kPi = 3.14159265358979323846;
    struct MelBin { size_t index; double weight; };

    void BuildMelFilters() {
        const double nyquist = sampleRate_ / 2.0;
        const double melMax = 2595.0 * std::log10(1.0 + nyquist / 700.0);
        std::vector<double> melPoints(static_cast<size_t>(nMel_ + 2));
        for (int i = 0; i < nMel_ + 2; ++i)
            melPoints[static_cast<size_t>(i)] = melMax * i / (nMel_ + 1);
        std::vector<double> hzPoints(static_cast<size_t>(nMel_ + 2));
        for (int i = 0; i < nMel_ + 2; ++i)
            hzPoints[static_cast<size_t>(i)] =
                700.0 * (std::pow(10.0, melPoints[static_cast<size_t>(i)] / 2595.0) - 1.0);
        filters_.resize(static_cast<size_t>(nMel_));
        const size_t bins = fftSize_ / 2 + 1;
        for (int m = 1; m <= nMel_; ++m) {
            const double left = hzPoints[static_cast<size_t>(m - 1)];
            const double center = hzPoints[static_cast<size_t>(m)];
            const double right = hzPoints[static_cast<size_t>(m + 1)];
            const size_t kLeft = static_cast<size_t>(bins * left / nyquist);
            const size_t kCenter = static_cast<size_t>(bins * center / nyquist);
            const size_t kRight = static_cast<size_t>(bins * right / nyquist);
            auto& filter = filters_[static_cast<size_t>(m - 1)];
            for (size_t k = kLeft; k <= kRight && k < bins; ++k) {
                double weight = 0.0;
                if (k < kCenter && kCenter > kLeft)
                    weight = static_cast<double>(k - kLeft) / (kCenter - kLeft);
                else if (k > kCenter && kRight > kCenter)
                    weight = static_cast<double>(kRight - k) / (kRight - kCenter);
                else if (k == kCenter)
                    weight = 1.0;
                if (weight > 0.0) filter.push_back({k, weight});
            }
        }
    }

    static void ComplexFFT(std::vector<std::complex<double>>& a) {
        const size_t n = a.size();
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (size_t length = 2; length <= n; length <<= 1) {
            const double angle = -2.0 * kPi / static_cast<double>(length);
            const std::complex<double> step(std::cos(angle), std::sin(angle));
            for (size_t i = 0; i < n; i += length) {
                std::complex<double> w(1.0, 0.0);
                for (size_t j = 0; j < length / 2; ++j) {
                    const std::complex<double> u = a[i + j];
                    const std::complex<double> v = a[i + j + length / 2] * w;
                    a[i + j] = u + v;
                    a[i + j + length / 2] = u - v;
                    w *= step;
                }
            }
        }
    }

    int sampleRate_;
    int nMel_;
    float inputScale_;
    size_t frameSize_;
    size_t hopSize_;
    size_t fftSize_;
    std::vector<float> window_;
    std::vector<std::vector<MelBin>> filters_;
};

} // namespace it
