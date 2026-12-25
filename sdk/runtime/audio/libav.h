#pragma once
// FFmpeg LGPL libraries, loaded at run time
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/mem.h>
}

namespace audio {

#define AV_FUNC(f) decltype(&::f) f = nullptr

struct Av {
    AV_FUNC(avcodec_find_decoder);
    AV_FUNC(avcodec_alloc_context3);
    AV_FUNC(avcodec_open2);
    AV_FUNC(avcodec_free_context);
    AV_FUNC(avcodec_send_packet);
    AV_FUNC(avcodec_receive_frame);
    AV_FUNC(avcodec_flush_buffers);
    AV_FUNC(avcodec_default_get_buffer2);
    AV_FUNC(av_packet_alloc);
    AV_FUNC(av_packet_free);
    AV_FUNC(av_new_packet);
    AV_FUNC(av_packet_unref);
    AV_FUNC(av_frame_alloc);
    AV_FUNC(av_frame_free);
    AV_FUNC(av_frame_ref);
    AV_FUNC(av_frame_unref);
    AV_FUNC(av_channel_layout_default);
    AV_FUNC(av_mallocz);

    bool Load();
};

#undef AV_FUNC

// null when missing
const Av* Libav();

// a decoder's sample as 16 bit
inline int16_t ToInt16(float sample) { return int16_t(std::clamp(std::round(sample * 32768.0f), -32768.0f, 32767.0f)); }

}  // namespace audio
