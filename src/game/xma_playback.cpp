// XMAPlayback HLE: XMA decoder emulation
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "audio/xma_decoder.h"
#include "kernel/memory.h"
#include "xdk/hle.h"

namespace {

using namespace kernel;

constexpr uint32_t kStreamSize = 96;
constexpr uint32_t kStreamContext = 64;
constexpr uint32_t kContextSize = 64;
constexpr uint32_t kContextCopied = 48;

constexpr uint32_t kLockAsked = 0x10000;
constexpr uint32_t kLockHeld = 0x20000;
constexpr uint32_t kAllocated = 0x40000;

// XMA_CONTEXT_DATA layout
constexpr uint32_t kOutputValid = 0x80000000;
constexpr uint32_t kOffsetMask = 0x03FFFFFF;
constexpr uint32_t kPacketBits = audio::XmaDecoder::kPacketBytes * 8;
constexpr uint32_t kBlockBytes = 256;
constexpr uint32_t kSubframeSamples = 128;
constexpr uint32_t kLateSamples = 192;  // FFmpeg's delay over the console's decoder
constexpr uint32_t kLoopForever = 255;
constexpr uint32_t kSampleRates[] = {24000, 32000, 44100, 48000};

struct Hardware {
    std::unique_ptr<audio::XmaDecoder> decoder;
    uint32_t rate = 0;
    uint32_t channels = 0;
    std::vector<int16_t> pcm;
    size_t pcm_at = 0;
    size_t late = 0;  // left to drop, or loops click where they wrap
    uint32_t offset = ~0u;  // last written read offset; a different one means a seek
    bool idle = true;
    bool enabled = false;
};

std::mutex g_lock;
std::unordered_map<uint32_t, Hardware> g_contexts;

uint32_t Virtual(uint32_t address) {
    return address && address < mem::kPhysicalSize ? mem::VirtualFromPhysical(address) : address;
}

uint32_t Stream(uint32_t playback, uint32_t i) { return R32(playback + 8) + i * kStreamSize; }

bool ReadPacket(uint32_t ctx, Hardware& h, uint32_t& d0) {
    uint32_t d1 = R32(ctx + 4);
    uint32_t d4 = R32(ctx + 16);
    uint32_t cur = d4 >> 31;
    if (!(d0 >> (20 + cur) & 1)) {
        h.idle = true;
        return false;
    }
    uint32_t d2 = R32(ctx + 8);
    uint32_t offset = d2 & kOffsetMask;
    if (offset != h.offset || h.idle) {
        h.decoder->Jump();
        if (offset != h.offset && !h.idle) {
            h.pcm.clear();
            h.pcm_at = 0;
        }
        h.idle = false;
    }
    uint32_t packets = (cur ? d1 : d0) & 0xFFF;
    uint32_t input = Virtual(R32(ctx + 20 + cur * 4));
    uint32_t packet = offset / kPacketBits;
    uint32_t next = packet + 1;
    if (packet < packets && input) {
        h.decoder->Packet(static_cast<const uint8_t*>(HostPtr(input + packet * audio::XmaDecoder::kPacketBytes)),
                          h.pcm);
        size_t drop = (std::min)(h.late, h.pcm.size() - h.pcm_at);
        h.pcm.erase(h.pcm.begin() + ptrdiff_t(h.pcm_at), h.pcm.begin() + ptrdiff_t(h.pcm_at + drop));
        h.late -= drop;
        uint32_t loops = (d0 >> 12) & 0xFF;
        uint32_t loop_end = d4 & kOffsetMask;
        if (loops && loop_end && packet == (loop_end - 1) / kPacketBits) {
            next = (R32(ctx + 12) & kOffsetMask) / kPacketBits;
            h.decoder->Jump();
            if (loops != kLoopForever) d0 = (d0 & ~0xFF000u) | ((loops - 1) << 12);
        }
    }
    if (next >= packets) {  // switch to the other input buffer
        d0 &= ~(1u << (20 + cur));
        cur ^= 1;
        next = 0;
        W32(ctx + 16, (d4 & 0x7FFFFFFF) | (cur << 31));
    }
    h.offset = next * kPacketBits + 32;  // past the packet header
    W32(ctx + 8, (d2 & ~kOffsetMask) | h.offset);
    return true;
}

// decode until the input runs dry or the output fills
void Run(uint32_t ctx, Hardware& h) {
    if (!h.enabled) return;
    uint32_t d0 = R32(ctx);
    uint32_t d1 = R32(ctx + 4);
    if (!(d1 & kOutputValid)) return;
    uint32_t channels = (d1 >> 29 & 1) ? 2 : 1;
    uint32_t rate = kSampleRates[(d1 >> 27) & 3];
    if (!h.decoder || h.rate != rate || h.channels != channels) {
        h.decoder = std::make_unique<audio::XmaDecoder>(rate, channels);
        h.rate = rate;
        h.channels = channels;
        h.pcm.clear();
        h.pcm_at = 0;
        h.late = size_t(kLateSamples) * channels;
    }
    uint32_t blocks = (d0 >> 22) & 31;
    uint32_t output = Virtual(R32(ctx + 28));
    if (!blocks || !output) return;
    size_t samples = kSubframeSamples * channels;
    uint32_t step = uint32_t(samples * 2 / kBlockBytes);
    uint32_t bytes = blocks * kBlockBytes;
    for (;;) {
        uint32_t write = d0 >> 27;
        uint32_t read = R32(ctx + 36) & 31;
        uint32_t free = write == read ? blocks : (read + blocks - write) % blocks;
        if (free < step) break;
        bool dry = false;
        while (h.pcm.size() - h.pcm_at < samples) {
            if (!ReadPacket(ctx, h, d0)) {
                dry = true;
                break;
            }
        }
        if (dry) break;
        uint32_t at = write * kBlockBytes;
        for (size_t i = 0; i < samples; i++)
            W16(output + (at + uint32_t(i) * 2) % bytes, uint16_t(h.pcm[h.pcm_at + i]));
        h.pcm_at += samples;
        write = (write + step) % blocks;
        d0 = (d0 & 0x07FFFFFF) | (write << 27);
        if (write == read) {  // output full
            d1 = R32(ctx + 4) & ~kOutputValid;
            W32(ctx + 4, d1);
            break;
        }
    }
    W32(ctx, d0);
    h.pcm.erase(h.pcm.begin(), h.pcm.begin() + ptrdiff_t(h.pcm_at));
    h.pcm_at = 0;
}

// caller holds g_lock
void RunAll(uint32_t playback) {
    uint32_t count = R32(playback);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t ctx = R32(Stream(playback, i) + kStreamContext);
        auto it = g_contexts.find(ctx);
        if (ctx && it != g_contexts.end()) Run(ctx, it->second);
    }
}

void Enable(uint32_t playback, bool on) {
    uint32_t count = R32(playback);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t ctx = R32(Stream(playback, i) + kStreamContext);
        auto it = g_contexts.find(ctx);
        if (ctx && it != g_contexts.end()) it->second.enabled = on;
    }
}

// hardware contexts to the shadows
void TakeLock(uint32_t playback) {
    uint32_t count = R32(playback);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t s = Stream(playback, i);
        uint32_t ctx = R32(s + kStreamContext);
        if (!ctx) continue;
        std::memcpy(HostPtr(s), HostPtr(ctx), kContextCopied);
        uint32_t d0 = R32(s);
        uint32_t valid = (d0 >> 20) & 3;
        if (!(valid & 1)) {
            W32(s, d0 & 0xFFFFF000);
            W32(s + 20, 0);
            W32(s + 84, 0);
        }
        if (!(valid & 2)) {
            W32(s + 4, R32(s + 4) & 0xFFFFF000);
            W32(s + 24, 0);
            W32(s + 88, 0);
        }
        if (!valid) W32(s + 16, R32(s + 16) & 0x7FFFFFFF);
    }
    W32(playback + 4, R32(playback + 4) | kLockHeld);
}

}  // namespace

// latches the XMA context array register
PPC_FUNC(sub_828B0B10) {
    (void)ctx;
    (void)base;
}

// allocate contexts
PPC_FUNC(sub_828B1840) {
    (void)base;
    uint32_t playback = uint32_t(ctx.r[3]);
    std::lock_guard lock(g_lock);
    uint32_t count = R32(playback);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t s = Stream(playback, i);
        if (R32(s + kStreamContext)) continue;
        uint32_t hw = mem::AllocSystem(kContextSize, 128);
        if (!hw) {
            ctx.r[3] = 0x8007000E;  // E_OUTOFMEMORY
            return;
        }
        std::memset(HostPtr(hw), 0, kContextSize);
        g_contexts[hw] = Hardware{};
        W32(s + kStreamContext, hw);
        W16(s + 80, uint16_t(i));
    }
    W32(playback + 4, R32(playback + 4) | kAllocated);
    ctx.r[3] = 0;
}

// release contexts
PPC_FUNC(sub_828B0DE0) {
    (void)base;
    uint32_t playback = uint32_t(ctx.r[3]);
    std::lock_guard lock(g_lock);
    uint32_t count = R32(playback);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t s = Stream(playback, i);
        uint32_t hw = R32(s + kStreamContext);
        if (!hw) continue;
        g_contexts.erase(hw);
        mem::FreeSystem(hw);
        W32(s + kStreamContext, 0);
    }
    W32(playback + 4, R32(playback + 4) & ~kAllocated);
    ctx.r[3] = 0;
}

// hardware settle wait
PPC_FUNC(sub_828B1650) {
    (void)ctx;
    (void)base;
}

// RequestModifyLock
PPC_FUNC(sub_828B1910) {
    (void)base;
    uint32_t playback = uint32_t(ctx.r[3]);
    std::lock_guard lock(g_lock);
    uint32_t flags = R32(playback + 4);
    if (!(flags & (kLockAsked | kLockHeld))) {
        RunAll(playback);
        Enable(playback, false);
    }
    W32(playback + 4, flags | kLockAsked);
    ctx.r[3] = 0;
}

// IsModifyLockObtained
PPC_FUNC(sub_828B1A58) {
    (void)base;
    uint32_t playback = uint32_t(ctx.r[3]);
    std::lock_guard lock(g_lock);
    if (!(R32(playback + 4) & kLockHeld)) TakeLock(playback);
    ctx.r[3] = 1;
}

// WaitUntilModifyLockObtained
PPC_FUNC(sub_828B1990) {
    (void)base;
    uint32_t playback = uint32_t(ctx.r[3]);
    std::lock_guard lock(g_lock);
    if (!(R32(playback + 4) & kLockHeld)) TakeLock(playback);
    ctx.r[3] = 0;
}

// ResumePlayback
PPC_FUNC(sub_828B1BA8) {
    (void)base;
    uint32_t playback = uint32_t(ctx.r[3]);
    std::lock_guard lock(g_lock);
    uint32_t flags = R32(playback + 4);
    uint32_t count = R32(playback);
    if (flags & kLockHeld) {
        for (uint32_t i = 0; i < count; i++) {
            uint32_t s = Stream(playback, i);
            uint32_t hw = R32(s + kStreamContext);
            if (hw) std::memcpy(HostPtr(hw), HostPtr(s), kContextCopied);
        }
    }
    Enable(playback, true);
    W32(playback + 4, flags & ~(kLockAsked | kLockHeld));
    RunAll(playback);
    ctx.r[3] = 0;
}

// Status queries: decode up to now first.
PPC_EXTERN_FUNC(__imp__sub_828B0FA0);
PPC_EXTERN_FUNC(__imp__sub_828B0FF0);
PPC_EXTERN_FUNC(__imp__sub_828B1528);

static void RunUnlocked(uint32_t playback) {
    std::lock_guard lock(g_lock);
    if (!(R32(playback + 4) & kLockHeld)) RunAll(playback);
}

PPC_FUNC(sub_828B0FA0) {
    RunUnlocked(uint32_t(ctx.r[3]));
    __imp__sub_828B0FA0(ctx, base);
}

PPC_FUNC(sub_828B0FF0) {
    RunUnlocked(uint32_t(ctx.r[3]));
    __imp__sub_828B0FF0(ctx, base);
}

PPC_FUNC(sub_828B1528) {
    RunUnlocked(uint32_t(ctx.r[3]));
    __imp__sub_828B1528(ctx, base);
}
