// The XMAPlayback library, on audio/xma
#include "audio/xma.h"
#include "core/log.h"
#include "kernel/memory.h"
#include "xdk/hle.h"

#ifdef SUB_Xma_LatchContextArray
// XMA context array register: no array on the host
PPC_FUNC(GUEST(Xma_LatchContextArray)) {
    (void)ctx;
    (void)base;
}
#endif

#ifdef SUB_XMAPlaybackCreateContexts
namespace {

using ::kernel::R32;
using ::kernel::W32;
namespace xma = ::kernel::xma;

// XMAPLAYBACK, made by the library: {streams, flags, stream array}
constexpr uint32_t kStreams = 0x0;
constexpr uint32_t kStreamArray = 0x8;
// two context words, context, output ring, samples consumed
constexpr uint32_t kStreamBytes = 0x60;
constexpr uint32_t kOutputWord = 0x0;
constexpr uint32_t kFormatWord = 0x4;
constexpr uint32_t kContext = 0x40;
constexpr uint32_t kOutput = 0x44;
constexpr uint32_t kPosition = 0x4C;

constexpr uint32_t kPacketBytes = 2048;
constexpr uint32_t kSampleBytes = 2;
constexpr uint32_t kOutOfMemory = 0x8007000E;
constexpr uint32_t kAccessDenied = 0x80070005;

uint32_t StreamAt(uint32_t playback, uint32_t index) { return R32(playback + kStreamArray) + index * kStreamBytes; }
uint32_t ContextAt(uint32_t playback, uint32_t index) { return R32(StreamAt(playback, index) + kContext); }
uint32_t Channels(uint32_t stream) { return (R32(stream + kFormatWord) >> 29 & 1) + 1; }

void EnableAll(uint32_t playback, bool on) {
    for (uint32_t i = 0; i < R32(playback + kStreams); i++) xma::Enable(ContextAt(playback, i), on);
}

}  // namespace

// (playback), from XMAPlaybackCreate
HLE_FUNC(XMAPlaybackCreateContexts) {
    for (uint32_t i = 0; i < R32(a[0] + kStreams); i++) {
        uint32_t stream = StreamAt(a[0], i);
        uint32_t blocks = R32(stream + kOutputWord) >> 22 & 0x1F;
        uint32_t rate = R32(stream + kFormatWord) >> 27 & 3;
        uint32_t context = xma::Open({R32(stream + kOutput), blocks, Channels(stream), rate});
        if (!context) return kOutOfMemory;
        W32(stream + kContext, context);
    }
    return 0;
}

// (playback), from XMAPlaybackDestroy
#ifdef SUB_XMAPlaybackReleaseContexts
HLE_FUNC(XMAPlaybackReleaseContexts) {
    for (uint32_t i = 0; i < R32(a[0] + kStreams); i++) {
        xma::Close(ContextAt(a[0], i));
        W32(StreamAt(a[0], i) + kContext, 0);
    }
    return 0;
}
#endif

// the decoder only runs in these calls, so it is immediate
#ifdef SUB_XMAPlaybackRequestModifyLock
HLE_FUNC(XMAPlaybackRequestModifyLock) {
    EnableAll(a[0], false);
    return 0;
}
#endif

#ifdef SUB_XMAPlaybackWaitUntilModifyLockObtained
HLE_FUNC(XMAPlaybackWaitUntilModifyLockObtained) { return 0; }
#endif

#ifdef SUB_XMAPlaybackQueryModifyLockObtained
HLE_FUNC(XMAPlaybackQueryModifyLockObtained) { return 1; }
#endif

#ifdef SUB_XMAPlaybackResumePlayback
HLE_FUNC(XMAPlaybackResumePlayback) {
    EnableAll(a[0], true);
    return 0;
}
#endif

// (playback, stream)
#ifdef SUB_XMAPlaybackQueryReadyForMoreData
HLE_FUNC(XMAPlaybackQueryReadyForMoreData) { return xma::TakesInput(ContextAt(a[0], a[1])); }
#endif

#ifdef SUB_XMAPlaybackIsIdle
HLE_FUNC(XMAPlaybackIsIdle) { return xma::Idle(ContextAt(a[0], a[1])); }
#endif

// (playback, stream, data, bytes)
#ifdef SUB_XMAPlaybackSubmitData
HLE_FUNC(XMAPlaybackSubmitData) {
    return xma::Submit(ContextAt(a[0], a[1]), a[2], a[3] / kPacketBytes) ? 0 : kAccessDenied;
}
#endif

// (playback, stream), in samples of all its channels
#ifdef SUB_XMAPlaybackQueryAvailableData
HLE_FUNC(XMAPlaybackQueryAvailableData) {
    uint32_t frame = Channels(StreamAt(a[0], a[1])) * kSampleBytes;
    return xma::Available(ContextAt(a[0], a[1])) / frame;
}
#endif

// (playback, stream, most samples, address out)
#ifdef SUB_XMAPlaybackConsumeDecodedData
HLE_FUNC(XMAPlaybackConsumeDecodedData) {
    uint32_t stream = StreamAt(a[0], a[1]);
    uint32_t frame = Channels(stream) * kSampleBytes;
    uint32_t at = 0;
    uint32_t samples = xma::Consume(R32(stream + kContext), a[2] * frame, at) / frame;
    W32(a[3], at);
    W32(stream + kPosition, R32(stream + kPosition) + samples);
    return samples;
}
#endif

// (playback, stream)
#ifdef SUB_XMAPlaybackFlushData
HLE_FUNC(XMAPlaybackFlushData) {
    xma::Flush(ContextAt(a[0], a[1]));
    W32(StreamAt(a[0], a[1]) + kPosition, 0);
    return 0;
}
#endif

// (playback, stream, bits, subframes to leave out)
#ifdef SUB_XMAPlaybackSetDecodePosition
HLE_FUNC(XMAPlaybackSetDecodePosition) {
    if (a[3]) LOGE("xma: XMAPlaybackSetDecodePosition leaves out no subframes, %u asked", a[3]);
    xma::Seek(ContextAt(a[0], a[1]), a[2]);
    return 0;
}
#endif
#endif
