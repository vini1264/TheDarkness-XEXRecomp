#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "audio/xaudio2.h"

#include <windows.h>
#include <wrl/client.h>
#include <xaudio2.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#include "audio/device_watch.h"
#include "audio/resampler.h"
#include "audio/sub_filter.h"
#include "core/log.h"

using Microsoft::WRL::ComPtr;

namespace audio {

namespace {

constexpr uint32_t kSub = 3;  // its channel in the mix
constexpr uint32_t kRing = 16;
constexpr uint32_t kMaxPlaces = 4096;  // device rates past this are left to XAudio2
constexpr uint32_t kMaxFrames = 1024;
constexpr uint32_t kQueueMin = 3;  // buffers of the mix kept queued, XAudio2 takes two at a time
constexpr uint32_t kQueueMax = 10;
constexpr auto kSettle = std::chrono::minutes(2);
constexpr auto kApart = std::chrono::milliseconds(2);     // least between two frames of the mix
constexpr auto kRetry = std::chrono::seconds(1);          // between tries to open a device
constexpr auto kCatchUp = std::chrono::milliseconds(50);  // most an unheard mix makes up after a stall

using Clock = std::chrono::steady_clock;

using Slot = std::vector<float>;

struct Device {
    ComPtr<IXAudio2> x2;
    IXAudio2MasteringVoice* master = nullptr;
    IXAudio2SourceVoice* voice = nullptr;
    std::unique_ptr<Resampler> resampler;  // where the device does not run at the mix's rate
    SubFilter sub{kOutputRate};
    std::vector<Slot> ring = std::vector<Slot>(kRing);
    uint32_t next = 0;
    bool fed = false;
    uint32_t target = kQueueMin;  // buffers kept queued
    uint32_t least = kQueueMin;   // fewest that were left since the target last changed
    Clock::time_point changed = Clock::now();

    ~Device() {
        if (voice) voice->DestroyVoice();
        if (master) master->DestroyVoice();
    }
};

std::mutex g_lock;
DeviceWatch g_watch;
Device* g_device = nullptr;
bool g_paused = false;
Clock::time_point g_retry;  // when to look for a device again
Clock::time_point g_due;    // when the next frame is due without one
std::atomic<uint32_t> g_mode{kOutputAuto};
std::atomic<bool> g_mode_changed{false};

// console stereo downmix: C and back pair at -3 dB, no LFE
constexpr float kFold = 0.7071f;
constexpr DWORD kFront = SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT;
constexpr DWORD kBack = SPEAKER_BACK_LEFT | SPEAKER_BACK_RIGHT;
constexpr DWORD kSide = SPEAKER_SIDE_LEFT | SPEAKER_SIDE_RIGHT;

WAVEFORMATEXTENSIBLE FloatFormat(uint32_t channels, uint32_t rate) {
    static const DWORD kMasks[] = {0, SPEAKER_FRONT_CENTER, SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT, 0, 0, 0,
                                   SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT | SPEAKER_FRONT_CENTER |
                                       SPEAKER_LOW_FREQUENCY | SPEAKER_BACK_LEFT | SPEAKER_BACK_RIGHT};
    WAVEFORMATEXTENSIBLE f{};
    f.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
    f.Format.nChannels = WORD(channels);
    f.Format.nSamplesPerSec = rate;
    f.Format.wBitsPerSample = 32;
    f.Format.nBlockAlign = WORD(channels * 4);
    f.Format.nAvgBytesPerSec = rate * channels * 4;
    f.Format.cbSize = sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX);
    f.Samples.wValidBitsPerSample = 32;
    f.dwChannelMask = channels < std::size(kMasks) ? kMasks[channels] : 0;
    f.SubFormat = {0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};
    return f;
}

uint32_t OutputOf(DWORD mask, DWORD speaker) { return uint32_t(std::popcount(mask & (speaker - 1))); }

// speakers the device lacks fold into the front pair
std::vector<float> Matrix(DWORD mask, uint32_t outputs) {
    std::vector<float> m(outputs * kChannels, 0.0f);
    auto set = [&](DWORD speaker, uint32_t channel, float level) {
        m[OutputOf(mask, speaker) * kChannels + channel] = level;
    };
    set(SPEAKER_FRONT_LEFT, 0, 1);
    set(SPEAKER_FRONT_RIGHT, 1, 1);
    if (mask & SPEAKER_FRONT_CENTER) {
        set(SPEAKER_FRONT_CENTER, 2, 1);
    } else {
        set(SPEAKER_FRONT_LEFT, 2, kFold);
        set(SPEAKER_FRONT_RIGHT, 2, kFold);
    }
    if (mask & SPEAKER_LOW_FREQUENCY) set(SPEAKER_LOW_FREQUENCY, 3, 1);
    bool side = (mask & kSide) == kSide;
    bool back = (mask & kBack) == kBack;
    set(side ? SPEAKER_SIDE_LEFT : back ? SPEAKER_BACK_LEFT : SPEAKER_FRONT_LEFT, 4, side || back ? 1 : kFold);
    set(side ? SPEAKER_SIDE_RIGHT : back ? SPEAKER_BACK_RIGHT : SPEAKER_FRONT_RIGHT, 5, side || back ? 1 : kFold);
    return m;
}

void ApplyMatrix(Device& d) {
    XAUDIO2_VOICE_DETAILS details{};
    d.master->GetVoiceDetails(&details);
    uint32_t outputs = details.InputChannels;
    DWORD mask = 0;
    d.master->GetChannelMask(&mask);
    uint32_t mode = g_mode;
    // the front pair is always the first two outputs
    bool named = (mask & kFront) == kFront && uint32_t(std::popcount(mask)) <= outputs;
    if (!named || mode == kOutputStereo || mode == kOutputMono) mask = kFront;
    std::vector<float> m = Matrix(mask, std::max(outputs, 2u));
    // average of the pair, as the console's mono downmix
    if (mode == kOutputMono || outputs == 1) {
        for (uint32_t c = 0; c < kChannels; c++) m[c] = m[kChannels + c] = (m[c] + m[kChannels + c]) * 0.5f;
    }
    d.voice->SetOutputMatrix(d.master, kChannels, outputs, m.data());
    LOGR("audio: output mode %u, %u device channels, speakers %X, %u Hz", mode, outputs, uint32_t(mask),
         details.InputSampleRate);
}

// frames of kChannels
void Queue(Device& d, const float* samples, uint32_t frames) {
    if (g_mode_changed.exchange(false)) ApplyMatrix(d);
    Slot& slot = d.ring[d.next];
    d.next = (d.next + 1) % kRing;
    if (d.resampler) {
        slot.resize(size_t(d.resampler->Most(frames)) * kChannels);
        slot.resize(size_t(d.resampler->Process(samples, frames, slot.data())) * kChannels);
    } else {
        slot.assign(samples, samples + frames * kChannels);
    }
    // the console clips here, Windows would lower a loud mix
    for (float& s : slot) s = std::clamp(s, -1.0f, 1.0f);
    // console 5.1 is Dolby Digital: only bass in the sub
    for (size_t i = kSub; i < slot.size(); i += kChannels) slot[i] = std::clamp(d.sub.Run(slot[i]), -1.0f, 1.0f);
    XAUDIO2_BUFFER b{};
    b.AudioBytes = UINT32(slot.size() * sizeof(float));
    b.pAudioData = reinterpret_cast<const BYTE*>(slot.data());
    d.voice->SubmitSourceBuffer(&b);
    d.fed = true;
}

// one more buffer per starvation, unused ones dropped later
void SetTarget(Device& d, uint32_t queued) {
    d.least = std::min(d.least, queued);
    bool starved = d.fed && !queued && d.target < kQueueMax;
    if (!starved && Clock::now() - d.changed < kSettle) return;
    if (starved) {
        d.target++;
        LOGR("audio: output starved, %u buffers stay queued", d.target);
    } else if (d.least) {
        d.target = std::max(kQueueMin, d.target - (d.least - 1));
    }
    d.least = d.target;
    d.changed = Clock::now();
}

// null when no device opens
Device* Open() {
    g_watch.lost = false;
    auto d = std::make_unique<Device>();
    if (FAILED(XAudio2Create(&d->x2, 0, XAUDIO2_DEFAULT_PROCESSOR))) return nullptr;
    if (FAILED(d->x2->RegisterForCallbacks(&g_watch))) return nullptr;
    if (FAILED(d->x2->CreateMasteringVoice(&d->master))) return nullptr;
    XAUDIO2_VOICE_DETAILS details{};
    d->master->GetVoiceDetails(&details);
    uint32_t rate = details.InputSampleRate;
    if (rate / std::gcd(rate, kOutputRate) > kMaxPlaces) rate = kOutputRate;
    if (rate != kOutputRate) d->resampler = std::make_unique<Resampler>(kOutputRate, rate, kChannels);
    d->sub = SubFilter(rate);
    // a slot must not move while it plays
    uint32_t most = d->resampler ? d->resampler->Most(kMaxFrames) : kMaxFrames;
    for (Slot& slot : d->ring) slot.reserve(size_t(most) * kChannels);
    WAVEFORMATEXTENSIBLE f = FloatFormat(kChannels, rate);
    if (FAILED(d->x2->CreateSourceVoice(&d->voice, &f.Format))) return nullptr;
    if (!g_paused && FAILED(d->voice->Start())) return nullptr;
    g_mode_changed = false;
    ApplyMatrix(*d);
    return d.release();
}

// retries a lost device every second
void Reopen() {
    if (g_device && !g_watch.lost) return;
    if (g_device) LOGR("audio: output device lost, reopening");
    delete std::exchange(g_device, nullptr);
    if (Clock::now() < g_retry) return;
    g_retry = Clock::now() + kRetry;
    g_device = Open();
}

}  // namespace

bool OpenOutput() {
    std::lock_guard lock(g_lock);
    if (!g_device) g_device = Open();
    if (!g_device) LOGE("audio: no host audio device opens, the game runs silent until one does");
    return g_device != nullptr;
}

void WaitForRoom() {
    // a console frame is 5.3 ms, a burst would outrun the title
    static Clock::time_point next;
    std::this_thread::sleep_until(next);
    for (;; std::this_thread::sleep_for(std::chrono::milliseconds(1))) {
        std::lock_guard lock(g_lock);
        Reopen();
        if (!g_device) {
            // no device: the mix keeps its rate so sounds end
            g_due = std::max(g_due, Clock::now() - kCatchUp);
            if (g_paused || Clock::now() < g_due) continue;
            break;
        }
        XAUDIO2_VOICE_STATE st{};
        g_device->voice->GetState(&st, XAUDIO2_VOICE_NOSAMPLESPLAYED);
        SetTarget(*g_device, st.BuffersQueued);
        if (st.BuffersQueued >= g_device->target) continue;
        g_queued = st.BuffersQueued;
        if (g_device->fed && !st.BuffersQueued) g_starved++;
        break;
    }
    next = Clock::now() + kApart;
}

void Submit(const float* samples, uint32_t frames) {
    std::lock_guard lock(g_lock);
    if (!g_device) g_due += std::chrono::microseconds(1000000ull * frames / kOutputRate);
    else if (frames <= kMaxFrames) Queue(*g_device, samples, frames);
}

void SubmitStereo(const float* samples, uint32_t frames) {
    std::vector<float> wide(size_t(frames) * kChannels);
    for (uint32_t i = 0; i < frames; i++) std::copy_n(samples + i * 2, 2, &wide[i * kChannels]);
    Submit(wide.data(), frames);
}

void SetOutputMode(uint32_t mode) {
    if (g_mode.exchange(mode) != mode) g_mode_changed = true;
}

void SetPaused(bool paused) {
    std::lock_guard lock(g_lock);
    g_paused = paused;
    if (!g_device) return;
    if (paused) g_device->voice->Stop();
    else g_device->voice->Start();
}

}  // namespace audio
