#pragma once
// Song files on their own XAudio2 voice, via Media Foundation
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace audio {

// one thread, with COM and MF on it
class SongPlayer {
public:
    SongPlayer();
    ~SongPlayer();
    bool Load(const std::vector<uint8_t>& file, const std::wstring& name);
    void Stop();
    // true once, at the end
    bool Pump();
    void SetPaused(bool paused);
    void SetVolume(float volume);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace audio
