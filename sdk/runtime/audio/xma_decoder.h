#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace audio {

// XMA to PCM via libavcodec
class XmaDecoder {
public:
    static constexpr uint32_t kPacketBytes = 2048;
    static constexpr uint32_t kFrameSamples = 512;
    static constexpr uint32_t kSubframeSamples = 128;
    // samples libavcodec is later than the console
    static constexpr uint32_t kLate = 192;
    // samples the end fades over the start of a loop
    static constexpr uint32_t kTail = 128;

    XmaDecoder(uint32_t rate, uint32_t channels);
    ~XmaDecoder();
    void Packet(const uint8_t* packet, std::vector<int16_t>& pcm);
    // appends the late samples and tail; next may be null
    void Finish(const uint8_t* next, uint32_t bytes, std::vector<int16_t>& pcm);
    // what sounds on over a loop's start, console samples
    static std::vector<int16_t> TailAt(const std::vector<int16_t>& pcm, uint32_t end, uint32_t start,
                                       uint32_t channels);
    // drops the open frame
    void Jump();
    // another sound begins, nothing of the last one is left
    void Restart();
    // frame starting at a bit, in the first stream
    static uint32_t FrameAt(const uint8_t* buffer, uint32_t bytes, uint32_t bit);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// a tail on top of the samples at out
template <typename Samples>
void AddTail(const std::vector<int16_t>& tail, Samples out) {
    for (int16_t t : tail) {
        *out = int16_t(std::clamp(*out + t, -32768, 32767));
        ++out;
    }
}

}  // namespace audio
