#pragma once
#include <xaudio2.h>

#include <atomic>

namespace audio {

// XAudio2 stops for good once its device goes
struct DeviceWatch : IXAudio2EngineCallback {
    std::atomic<bool> lost{false};
    void STDMETHODCALLTYPE OnProcessingPassStart() override {}
    void STDMETHODCALLTYPE OnProcessingPassEnd() override {}
    void STDMETHODCALLTYPE OnCriticalError(HRESULT) override { lost = true; }
};

}  // namespace audio
