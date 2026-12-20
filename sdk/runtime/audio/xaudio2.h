#pragma once
// Host audio output and XAudio2 reverb
#include <cstdint>
#include <memory>

namespace audio {

constexpr uint32_t kOutputRate = 48000;
// FL FR C LFE BL BR
constexpr uint32_t kChannels = 6;

// false when no device opens
bool OpenOutput();
uint32_t QueuedBuffers();
void Submit(const float* samples, uint32_t frames);
// for titles that fold to stereo themselves
void SubmitStereo(const float* samples, uint32_t frames);

// any thread; applied at the next submit
constexpr uint32_t kOutputAuto = 0;
constexpr uint32_t kOutputStereo = 1;
constexpr uint32_t kOutputSurround = 2;
constexpr uint32_t kOutputMono = 3;
void SetOutputMode(uint32_t mode);
void SetPaused(bool paused);

struct I3dl2 {
    int32_t room;
    int32_t room_hf;
    float rolloff;
    float decay;
    float decay_hf;
    int32_t reflections;
    float reflections_delay;
    int32_t reverb;
    float reverb_delay;
    float diffusion;
    float density;
    float hf_reference;
};

class Reverb {
public:
    virtual ~Reverb() = default;
    virtual uint32_t InChannels() const = 0;
    virtual uint32_t OutChannels() const = 0;
    virtual void Set(const I3dl2& p) = 0;
    virtual void Process(const float* in, float* out, uint32_t frames) = 0;
};

// null when none can be made
std::unique_ptr<Reverb> MakeReverb(uint32_t in, uint32_t out, uint32_t frames);

}  // namespace audio
