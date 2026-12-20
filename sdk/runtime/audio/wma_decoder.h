#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace audio {

// xWMA to PCM via libavcodec
class WmaDecoder {
public:
    struct Format {
        bool pro;
        uint32_t channels;
        uint32_t rate;
        uint32_t bytes_per_second;
        uint32_t packet_bytes;
    };

    explicit WmaDecoder(const Format& format);
    ~WmaDecoder();
    void Packet(const uint8_t* packet, std::vector<int16_t>& pcm);
    void Jump();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace audio
