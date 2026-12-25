// XMA via libavcodec WMA Pro; silence without FFmpeg
#include "audio/xma_decoder.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "audio/libav.h"
#include "core/log.h"

namespace audio {

namespace {

constexpr uint32_t kPacketBits = XmaDecoder::kPacketBytes * 8;
// XMA packet header bit layout
constexpr uint32_t kHeaderBits = 32;
constexpr uint32_t kContinuedAt = 6;
constexpr uint32_t kSkipAt = 24;
constexpr uint32_t kSkipBits = 8;
constexpr uint32_t kLengthBits = 15;
constexpr uint32_t kMaxFrameBits = 1u << kLengthBits;
constexpr uint32_t kWmaHeaderBits = 21;
constexpr uint32_t kSequenceBits = 4;
constexpr int kWmaPacketBytes = 4095;
constexpr int kExtraBytes = 18;
constexpr int kDecodeFlagsAt = 14;
constexpr uint16_t kDecodeFlags = 0x10D6;

// MSB first
uint32_t Bit(const uint8_t* data, uint32_t at) { return data[at >> 3] >> (7 - (at & 7)) & 1; }

uint32_t ReadBits(const uint8_t* data, uint32_t at, uint32_t count) {
    uint32_t value = 0;
    for (uint32_t i = 0; i < count; i++) value = value << 1 | Bit(data, at + i);
    return value;
}

void WriteBit(uint8_t* data, uint32_t at, uint32_t bit) {
    uint8_t mask = uint8_t(0x80 >> (at & 7));
    data[at >> 3] = bit ? uint8_t(data[at >> 3] | mask) : uint8_t(data[at >> 3] & ~mask);
}

void WriteBits(uint8_t* data, uint32_t at, uint32_t value, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) WriteBit(data, at + i, value >> (count - 1 - i) & 1);
}

void CopyBits(uint8_t* dst, uint32_t to, const uint8_t* src, uint32_t from, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) WriteBit(dst, to + i, Bit(src, from + i));
}

struct Stream {
    AVCodecContext* ctx = nullptr;
    AVFrame* whole = nullptr;  // the frame being decoded, before libavcodec trims it
    uint32_t channels = 2;
    uint32_t next = 0;
    uint32_t sequence = 0;
    std::vector<uint8_t> open = std::vector<uint8_t>(kMaxFrameBits / 8);
    uint32_t open_bits = 0;
    std::vector<uint8_t> first, last;  // WMA Pro packets of the first frame ever and the last one
    std::vector<int16_t> pcm;
};

// libavcodec keeps back a first and a last frame's end
int HoldBuffer(AVCodecContext* ctx, AVFrame* frame, int flags) {
    const Av& av = *Libav();
    int result = av.avcodec_default_get_buffer2(ctx, frame, flags);
    if (result < 0) return result;
    for (int c = 0; c < frame->ch_layout.nb_channels; c++)
        std::memset(frame->extended_data[c], 0, size_t(frame->linesize[0]));
    AVFrame* whole = static_cast<Stream*>(ctx->opaque)->whole;
    av.av_frame_unref(whole);
    return av.av_frame_ref(whole, frame);
}

// unsupported rates decode at the next one up
uint32_t DecodeRate(uint32_t rate) {
    if (rate > 44100) return 48000;
    if (rate > 32000) return 44100;
    if (rate > 24000) return 32000;
    return 24000;
}

}  // namespace

struct XmaDecoder::Impl {
    const Av* av = nullptr;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    std::vector<Stream> streams;
    bool peeking = false;  // only one frame is decoded
    bool peeked = false;   // it is
    uint32_t packets = 0;

    Impl(uint32_t rate, uint32_t channels);
    ~Impl() { Close(); }

    bool Open(Stream& s, uint32_t rate);
    void Close();
    Stream& Owner(uint32_t skip);
    void Walk(Stream& s, const uint8_t* data);
    bool Peek(Stream& s, const uint8_t* packets, uint32_t first, uint32_t count);
    void Keep(Stream& s, const uint8_t* data, uint32_t from, uint32_t count);
    void Decode(Stream& s, const uint8_t* bits, uint32_t at, uint32_t length);
    void Feed(Stream& s, const std::vector<uint8_t>& frame_packet);
    void Append(Stream& s) const;
    void Interleave(std::vector<int16_t>& pcm);
};

XmaDecoder::Impl::Impl(uint32_t rate, uint32_t channels) {
    streams.resize((channels + 1) / 2);
    for (uint32_t i = 0; i < streams.size(); i++) {
        streams[i].next = i;
        if (i * 2 + 1 == channels) streams[i].channels = 1;
    }
    av = Libav();
    if (!av) return;
    packet = av->av_packet_alloc();
    frame = av->av_frame_alloc();
    bool ok = packet && frame;
    for (Stream& s : streams) ok = ok && Open(s, DecodeRate(rate));
    if (!ok) Close();
}

bool XmaDecoder::Impl::Open(Stream& s, uint32_t rate) {
    const AVCodec* codec = av->avcodec_find_decoder(AV_CODEC_ID_WMAPRO);
    s.ctx = codec ? av->avcodec_alloc_context3(codec) : nullptr;
    s.whole = av->av_frame_alloc();
    if (!s.ctx || !s.whole) return false;
    s.ctx->opaque = &s;
    s.ctx->get_buffer2 = HoldBuffer;
    s.ctx->sample_rate = int(rate);
    av->av_channel_layout_default(&s.ctx->ch_layout, int(s.channels));
    s.ctx->block_align = kWmaPacketBytes;
    s.ctx->extradata = static_cast<uint8_t*>(av->av_mallocz(kExtraBytes + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!s.ctx->extradata) return false;
    s.ctx->extradata_size = kExtraBytes;
    s.ctx->extradata[0] = 16;
    s.ctx->extradata[kDecodeFlagsAt] = uint8_t(kDecodeFlags & 0xFF);
    s.ctx->extradata[kDecodeFlagsAt + 1] = uint8_t(kDecodeFlags >> 8);
    if (av->avcodec_open2(s.ctx, codec, nullptr) < 0) {
        LOGE("XMA: the WMA Pro decoder takes no %u Hz %u channel stream", rate, s.channels);
        return false;
    }
    return true;
}

void XmaDecoder::Impl::Close() {
    if (!av) return;
    for (Stream& s : streams) {
        av->avcodec_free_context(&s.ctx);
        av->av_frame_free(&s.whole);
    }
    av->av_packet_free(&packet);
    av->av_frame_free(&frame);
    av = nullptr;
}

Stream& XmaDecoder::Impl::Owner(uint32_t skip) {
    auto earliest = [](const Stream& a, const Stream& b) { return a.next < b.next; };
    Stream& s = *std::min_element(streams.begin(), streams.end(), earliest);
    s.next = packets + 1 + skip;
    packets++;
    return s;
}

// the open frame, whole frames, then the one that runs on
void XmaDecoder::Impl::Walk(Stream& s, const uint8_t* data) {
    uint32_t continued = ReadBits(data, kContinuedAt, kLengthBits);
    uint32_t taken = std::min(continued, kPacketBits - kHeaderBits);
    uint32_t at = kHeaderBits + taken;
    bool more = taken == continued;
    if (!continued) s.open_bits = 0;
    if (s.open_bits) Keep(s, data, kHeaderBits, taken);
    // a packet no frame starts in holds the field's maximum
    uint32_t length = s.open_bits ? ReadBits(s.open.data(), 0, kLengthBits) : 0;
    if (length && length <= s.open_bits) Decode(s, s.open.data(), 0, length);
    if (more || length <= s.open_bits) s.open_bits = 0;
    while (more && at < kPacketBits) {
        uint32_t left = kPacketBits - at;
        length = left > kLengthBits ? ReadBits(data, at, kLengthBits) : 0;
        if (length <= kLengthBits || length > left) break;
        Decode(s, data, at, length);
        more = Bit(data, at + length - 1);
        at += length;
    }
    if (more) Keep(s, data, at, kPacketBits - at);
}

// decodes the next frame early; false: none in the packets
bool XmaDecoder::Impl::Peek(Stream& s, const uint8_t* packets, uint32_t first, uint32_t count) {
    auto open = s.open;
    auto last = s.last;
    uint32_t open_bits = s.open_bits;
    peeking = true;
    peeked = false;
    for (uint32_t i = first; packets && !peeked && i < count;) {
        const uint8_t* packet = packets + i * kPacketBytes;
        Walk(s, packet);
        i += 1 + ReadBits(packet, kSkipAt, kSkipBits);
    }
    s.open.swap(open);
    s.last.swap(last);
    s.open_bits = open_bits;
    peeking = false;
    return peeked;
}

void XmaDecoder::Impl::Keep(Stream& s, const uint8_t* data, uint32_t from, uint32_t count) {
    if (s.open_bits + count > kMaxFrameBits) {
        s.open_bits = 0;
        return;
    }
    CopyBits(s.open.data(), s.open_bits, data, from, count);
    s.open_bits += count;
}

// one whole frame in a WMA Pro packet of its own
void XmaDecoder::Impl::Decode(Stream& s, const uint8_t* bits, uint32_t at, uint32_t length) {
    if (peeking && std::exchange(peeked, true)) return;
    s.last.assign(size_t(kWmaPacketBytes), 0);
    if (kWmaHeaderBits + length <= uint32_t(kWmaPacketBytes) * 8)
        CopyBits(s.last.data(), kWmaHeaderBits, bits, at, length - 1);
    if (s.first.empty()) s.first = s.last;
    Feed(s, s.last);
}

// always 512 samples a channel, silence where libavcodec fails
void XmaDecoder::Impl::Feed(Stream& s, const std::vector<uint8_t>& frame_packet) {
    size_t before = s.pcm.size();
    if (av && !frame_packet.empty() && av->av_new_packet(packet, kWmaPacketBytes) == 0) {
        std::copy(frame_packet.begin(), frame_packet.end(), packet->data);
        WriteBits(packet->data, 0, s.sequence++, kSequenceBits);
        if (av->avcodec_send_packet(s.ctx, packet) == 0) {
            while (av->avcodec_receive_frame(s.ctx, frame) == 0) continue;
        }
        if (s.whole->nb_samples) Append(s);
        av->av_frame_unref(s.whole);
        av->av_packet_unref(packet);
    }
    s.pcm.resize(before + size_t(kFrameSamples) * s.channels);
}

void XmaDecoder::Impl::Append(Stream& s) const {
    const AVFrame& whole = *s.whole;
    if (whole.format != AV_SAMPLE_FMT_FLTP) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGE("XMA: the decoder gave sample format %d", whole.format);
        return;
    }
    int planes = whole.ch_layout.nb_channels;
    size_t at = s.pcm.size();
    s.pcm.resize(at + size_t(whole.nb_samples) * s.channels);
    for (int i = 0; i < whole.nb_samples; i++) {
        for (uint32_t c = 0; c < s.channels; c++) {
            const float* plane = reinterpret_cast<const float*>(whole.extended_data[std::min(int(c), planes - 1)]);
            s.pcm[at++] = ToInt16(plane[i]);
        }
    }
}

void XmaDecoder::Impl::Interleave(std::vector<int16_t>& pcm) {
    size_t frames = SIZE_MAX;
    for (const Stream& s : streams) frames = std::min(frames, s.pcm.size() / s.channels);
    for (size_t f = 0; f < frames; f++) {
        for (const Stream& s : streams) {
            auto first = s.pcm.begin() + ptrdiff_t(f * s.channels);
            pcm.insert(pcm.end(), first, first + ptrdiff_t(s.channels));
        }
    }
    for (Stream& s : streams) s.pcm.erase(s.pcm.begin(), s.pcm.begin() + ptrdiff_t(frames * s.channels));
}

XmaDecoder::XmaDecoder(uint32_t rate, uint32_t channels) : impl_(std::make_unique<Impl>(rate, channels)) {}
XmaDecoder::~XmaDecoder() = default;

void XmaDecoder::Packet(const uint8_t* data, std::vector<int16_t>& pcm) {
    Impl& d = *impl_;
    d.Walk(d.Owner(ReadBits(data, kSkipAt, kSkipBits)), data);
    d.Interleave(pcm);
}

// with no next frame the sound's first stands in, it is silent
void XmaDecoder::Finish(const uint8_t* next, uint32_t bytes, std::vector<int16_t>& pcm) {
    Impl& d = *impl_;
    for (uint32_t i = 0; i < d.streams.size(); i++) {
        Stream& s = d.streams[i];
        size_t whole = s.pcm.size() + size_t(kLate + kTail) * s.channels;
        if (!d.Peek(s, next, i, bytes / kPacketBytes)) d.Feed(s, s.first);
        d.Feed(s, s.last);
        s.pcm.resize(whole);
    }
    d.Interleave(pcm);
}

std::vector<int16_t> XmaDecoder::TailAt(const std::vector<int16_t>& pcm, uint32_t end, uint32_t start,
                                        uint32_t channels) {
    size_t from = size_t(end + kLate) * channels;
    size_t count = size_t(kTail) * channels;
    if (start >= kFrameSamples || pcm.size() < from + count) return {};
    return {pcm.begin() + ptrdiff_t(from), pcm.begin() + ptrdiff_t(from + count)};
}

void XmaDecoder::Restart() {
    Impl& d = *impl_;
    for (Stream& s : d.streams) {
        s.next = d.packets + uint32_t(&s - d.streams.data());
        s.open_bits = 0;
        s.first.clear();
        if (d.av) d.av->avcodec_flush_buffers(s.ctx);
    }
}

void XmaDecoder::Jump() {
    for (Stream& s : impl_->streams) s.open_bits = 0;
}

uint32_t XmaDecoder::FrameAt(const uint8_t* buffer, uint32_t bytes, uint32_t bit) {
    uint32_t frames = 0;
    for (uint32_t p = 0; p < bytes / kPacketBytes; p += 1 + ReadBits(buffer + p * kPacketBytes, kSkipAt, kSkipBits)) {
        const uint8_t* packet = buffer + p * kPacketBytes;
        uint32_t at = kHeaderBits + ReadBits(packet, kContinuedAt, kLengthBits);
        for (bool more = true; more && at < kPacketBits; frames++) {
            if (p * kPacketBits + at >= bit) return frames;
            uint32_t left = kPacketBits - at;
            uint32_t length = left > kLengthBits ? ReadBits(packet, at, kLengthBits) : left;
            if (length <= kLengthBits || length > left) length = left;  // it runs on into the next packet
            more = Bit(packet, at + length - 1);
            at += length;
        }
    }
    return frames;
}

}  // namespace audio
