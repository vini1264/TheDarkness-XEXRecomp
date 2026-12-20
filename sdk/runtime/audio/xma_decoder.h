#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace audio {

// XMA to PCM via libavcodec
class XmaDecoder {
public:
    static constexpr uint32_t kPacketBytes = 2048;

    XmaDecoder(uint32_t rate, uint32_t channels);
    ~XmaDecoder();
    void Packet(const uint8_t* packet, std::vector<int16_t>& pcm);
    // drops the open frame
    void Jump();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace audio
