#include "audio/resampler.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace audio {

namespace {

constexpr uint32_t kTaps = 96;
constexpr double kBeta = 10;  // Kaiser window, 100 dB

// modified Bessel function of the first kind, order 0
double Bessel(double x) {
    double sum = 1;
    double term = 1;
    for (int k = 1; term > sum * 1e-12; k++) {
        term *= (x / 2 / k) * (x / 2 / k);
        sum += term;
    }
    return sum;
}

// t input frames from the middle, cutoff in cycles a frame
double Filter(double t, double cutoff) {
    double edge = t / (kTaps / 2);
    if (std::abs(edge) >= 1) return 0;
    double x = 2 * std::numbers::pi * cutoff * t;
    double sinc = x == 0 ? 1 : std::sin(x) / x;
    return sinc * Bessel(kBeta * std::sqrt(1 - edge * edge)) / Bessel(kBeta);
}

}  // namespace

Resampler::Resampler(uint32_t from, uint32_t to, uint32_t channels) : channels_(channels) {
    uint32_t common = std::gcd(from, to);
    step_ = from / common;
    places_ = to / common;
    double cutoff = std::min(from, to) / 2.0 / from;  // half the lower rate
    filters_.resize(size_t(places_) * kTaps);
    for (uint32_t p = 0; p < places_; p++) {
        float* f = &filters_[size_t(p) * kTaps];
        double sum = 0;
        for (uint32_t k = 0; k < kTaps; k++) sum += Filter(double(k) - (kTaps / 2 - 1) - double(p) / places_, cutoff);
        for (uint32_t k = 0; k < kTaps; k++)
            f[k] = float(Filter(double(k) - (kTaps / 2 - 1) - double(p) / places_, cutoff) / sum);
    }
    line_.assign(size_t(kTaps - 1) * channels, 0.0f);
}

uint32_t Resampler::Process(const float* in, uint32_t frames, float* out) {
    line_.insert(line_.end(), in, in + size_t(frames) * channels_);
    uint32_t have = uint32_t(line_.size() / channels_);
    uint32_t made = 0;
    for (; at_ + kTaps <= have; made++) {
        const float* f = &filters_[size_t(place_) * kTaps];
        const float* x = &line_[size_t(at_) * channels_];
        float* y = out + size_t(made) * channels_;
        std::fill_n(y, channels_, 0.0f);
        for (uint32_t k = 0; k < kTaps; k++)
            for (uint32_t c = 0; c < channels_; c++) y[c] += x[k * channels_ + c] * f[k];
        place_ += step_;
        at_ += place_ / places_;
        place_ %= places_;
    }
    line_.erase(line_.begin(), line_.begin() + ptrdiff_t(size_t(at_) * channels_));
    at_ = 0;
    return made;
}

}  // namespace audio
