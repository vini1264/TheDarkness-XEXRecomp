#pragma once
// The host's audio: an XAudio2 voice the engine's mix plays through
#include <atomic>
#include <cstdint>

namespace audio {

constexpr uint32_t kOutputRate = 48000;
// FL FR C LFE BL BR
constexpr uint32_t kChannels = 6;

// false when no device opens, WaitForRoom retries
bool OpenOutput();
// blocks until the queue has room for a frame
void WaitForRoom();
// sound capture: buffers left, times it ran dry
inline std::atomic<uint32_t> g_queued{0};
inline std::atomic<uint32_t> g_starved{0};
void Submit(const float* samples, uint32_t frames);
// for titles that fold to stereo themselves
void SubmitStereo(const float* samples, uint32_t frames);

// any thread; applied at the next submit
constexpr uint32_t kOutputAuto = 0;  // every speaker the default device has
constexpr uint32_t kOutputStereo = 1;
constexpr uint32_t kOutputSurround = 2;
constexpr uint32_t kOutputMono = 3;
void SetOutputMode(uint32_t mode);
void SetPaused(bool paused);

}  // namespace audio
