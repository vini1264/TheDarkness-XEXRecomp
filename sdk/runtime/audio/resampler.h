#pragma once
#include <cstdint>
#include <vector>

namespace audio {

// Windowed sinc resampler, interleaved float frames
class Resampler {
public:
    Resampler(uint32_t from, uint32_t to, uint32_t channels);
    // writes at most Most(frames) frames to out
    uint32_t Process(const float* in, uint32_t frames, float* out);
    uint32_t Most(uint32_t frames) const { return uint32_t(uint64_t(frames) * places_ / step_ + 1); }

private:
    uint32_t channels_;
    uint32_t step_;    // input frames an output frame takes, in places
    uint32_t places_;  // between two input frames an output frame can have
    uint32_t at_ = 0;  // the next output frame's first input frame
    uint32_t place_ = 0;
    std::vector<float> filters_;  // one a place
    std::vector<float> line_;     // input the next frames still need
};

}  // namespace audio
