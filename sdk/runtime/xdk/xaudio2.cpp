// XAudio2 on a host mixer: passes of 256 frames at 48 kHz
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <numbers>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "audio/xaudio2.h"
#include "audio/wma_decoder.h"
#include "audio/xma_decoder.h"
#include "core/log.h"
#include "cpu/dispatch.h"
#include "kernel/memory.h"
#include "xdk/hle.h"
#include "xdk/layout.h"
#include "xdk/sound_capture.h"

#ifdef SUB_XAudio2Create

using namespace kernel;

namespace xaudio2 {

// a running capture keeps the guest memory calls read
using sound::GF;
using sound::R16;
using sound::R32;
using sound::R8;
using sound::W32;

namespace {

constexpr uint32_t kRate = audio::kOutputRate;
constexpr uint32_t kPassFrames = sound::kFrame;
constexpr uint32_t kMasterChannels = audio::kChannels;  // FL FR C LFE BL BR
constexpr uint32_t kMasterChannelMask = 0x3F;
XDK_VALUE kRampsByFour = XDK_XAudio2_RampsByFour;
XDK_VALUE kEarly = XDK_XAudio2_Early;
XDK_VALUE kStateNoFlags = XDK_XAudio2_StateNoFlags;
constexpr uint32_t kRampFrames = 48;  // at 48 kHz, a level reaches a new value over a pass's first frames
constexpr uint32_t kMaxChannels = 64;
constexpr int kEnginePriority = 15;  // as XAudio's own thread
constexpr uint32_t kObjectBytes = 0x40;

constexpr uint32_t kOk = 0;
constexpr uint32_t kNoInterface = 0x80004002;
constexpr uint32_t kOutOfMemory = 0x8007000E;
constexpr uint32_t kInvalidCall = 0x88960001;

constexpr uint32_t kCommitNow = 0;
constexpr uint32_t kCommitAll = 0;  // CommitChanges'
constexpr uint32_t kDebugEngine = 0x1;

constexpr uint32_t kNoPitch = 0x2;
constexpr uint32_t kUseFilter = 0x8;
constexpr uint32_t kPlayTails = 0x20;  // Stop's
constexpr uint32_t kMusic = 0x10;

constexpr uint8_t kIidXAudio2[16] = {0x8B, 0xCF, 0x1F, 0x58, 0x9F, 0xE7, 0x45, 0x83,
                                     0x8A, 0xC6, 0xE2, 0xAD, 0xC4, 0x65, 0xC8, 0xBB};
constexpr uint8_t kIidUnknown[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0xC0, 0, 0, 0, 0, 0, 0, 0x46};

constexpr uint32_t kOnPassStart = 0x00;
constexpr uint32_t kOnPassEnd = 0x04;

constexpr uint32_t kOnVoicePassStart = 0x00;
constexpr uint32_t kOnVoicePassEnd = 0x04;
constexpr uint32_t kOnStreamEnd = 0x08;
constexpr uint32_t kOnBufferStart = 0x0C;
constexpr uint32_t kOnBufferEnd = 0x10;
constexpr uint32_t kOnLoopEnd = 0x14;

constexpr uint32_t kDetailsBytes = 0x42C;
constexpr uint32_t kDetailsRole = 0x400;
constexpr uint32_t kDetailsFormat = 0x404;
constexpr uint32_t kGlobalDefaultDevice = 0xF;

constexpr uint32_t kFormatTag = 0x00;
constexpr uint32_t kFormatChannels = 0x02;
constexpr uint32_t kFormatRate = 0x04;
constexpr uint32_t kFormatBytesPerSecond = 0x08;
constexpr uint32_t kFormatBlockAlign = 0x0C;
constexpr uint32_t kFormatBits = 0x0E;
constexpr uint32_t kFormatExtraBytes = 0x10;
constexpr uint32_t kFormatValidBits = 0x12;
constexpr uint32_t kFormatChannelMask = 0x14;
constexpr uint32_t kFormatSubFormat = 0x18;
constexpr uint16_t kTagPcm = 0x0001;
constexpr uint16_t kTagFloat = 0x0003;
constexpr uint16_t kTagXma2 = 0x0166;
constexpr uint16_t kTagWma = 0x0161;
constexpr uint16_t kTagWmaPro = 0x0162;
constexpr uint16_t kTagExtensible = 0xFFFE;
constexpr uint16_t kExtensibleBytes = 22;
constexpr uint8_t kSubFormatFloat[16] = {0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x10,
                                         0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};

// XAUDIO2_VOICE_DETAILS; later builds add active flags
constexpr uint32_t kDetailsFlags = 0x0;
constexpr uint32_t kDetailsActiveFlags = 0x4;

constexpr uint32_t kChainCount = 0x0;
constexpr uint32_t kChainDescriptors = 0x4;
constexpr uint32_t kDescriptorBytes = 12;
constexpr uint32_t kDescriptorEffect = 0x0;
constexpr uint32_t kDescriptorInitialState = 0x4;
constexpr uint32_t kDescriptorOutputChannels = 0x8;

constexpr uint32_t kSendsCount = 0x0;
constexpr uint32_t kSendsList = 0x4;
constexpr uint32_t kSendBytes = 8;
constexpr uint32_t kSendFlags = 0x0;
constexpr uint32_t kSendVoice = 0x4;
constexpr uint32_t kSendUseFilter = 0x80;

constexpr uint32_t kFilterType = 0x0;
constexpr uint32_t kFilterFrequency = 0x4;
constexpr uint32_t kFilterOneOverQ = 0x8;
constexpr uint32_t kLowPass = 0;
constexpr uint32_t kBandPass = 1;
constexpr uint32_t kHighPass = 2;

constexpr uint32_t kBufferFlags = 0x00;
constexpr uint32_t kBufferBytes = 0x04;
constexpr uint32_t kBufferAudio = 0x08;
constexpr uint32_t kBufferPlayBegin = 0x0C;
constexpr uint32_t kBufferPlayLength = 0x10;
constexpr uint32_t kBufferLoopBegin = 0x14;
constexpr uint32_t kBufferLoopLength = 0x18;
constexpr uint32_t kBufferLoopCount = 0x1C;
constexpr uint32_t kBufferContext = 0x20;
constexpr uint32_t kEndOfStream = 0x40;
constexpr uint32_t kLoopInfinite = 255;
constexpr uint32_t kMaxQueued = 64;
constexpr uint32_t kToTheEnd = 0xFFFFFFFF;

// XMA2: whole packets, decoded to 16 bit
constexpr uint32_t kXmaPacketBytes = audio::XmaDecoder::kPacketBytes;
constexpr float kXmaMonoRateLimit = 600000.0f;
constexpr float kXmaRateLimit = 300000.0f;

// a pass at the highest ratio, two rounds and a block
constexpr uint32_t kUnitBlock = audio::XmaDecoder::kSubframeSamples;
constexpr uint32_t kXmaLate = audio::XmaDecoder::kLate;
constexpr uint32_t kXmaTail = audio::XmaDecoder::kTail;
constexpr uint32_t kUnitBlockBytes = kUnitBlock * 2;
constexpr uint32_t kUnitMaxBlocks = 31;
constexpr uint32_t kUnitRound = 4;

constexpr uint32_t kWmaDecodedBytes = 0x0;
constexpr uint32_t kWmaPackets = 0x4;

constexpr uint32_t kStateContext = 0x0;
constexpr uint32_t kStateQueued = 0x4;
constexpr uint32_t kStateSamples = 0x8;
constexpr uint32_t kNoSamplesPlayed = 0x100;

constexpr float kMinFrequencyRatio = 1.0f / 1024.0f;
// rates on 375 Hz steps
constexpr uint32_t kRateStep = 375;
constexpr uint32_t kRateFloor = 32000;
constexpr uint32_t kPerformanceBytes = 0x40;

struct Engine;

enum class Kind { Source, Submix, Master };

struct Effect {
    uint32_t xapo = 0;
    uint32_t in_channels = 0;
    uint32_t out_channels = 0;
    bool in_place = false;
    uint32_t lock = 0;
    uint32_t buffers = 0;
};

struct Chain {
    std::vector<Effect> effects;
    uint32_t out_channels = 0;
    uint32_t frames = 0;  // the most its effects have room for
};

// from the last pass's level to the current one
struct Ramp {
    float from;
    float to;
    uint32_t frames;  // of the pass
    bool uneven = false;  // the first input of a stereo voice is mono
    float At(uint32_t frame) const {
        uint32_t length = frames * kRampFrames / kPassFrames;
        if (kRampsByFour) length = length / 4 * 4;
        if (frame >= length) return to;
        // each pair of the four at the later pair's level
        if (uneven && frame >= 6) frame = (frame + 2) / 4 * 4 + frame % 2;
        return from + (to - from) * (float(frame) / float(length));
    }
};

// linear, one input frame late
struct Line {
    std::vector<float> from;
    std::vector<float> to;
    double at = 0;        // between them
    bool primed = false;  // to is an input frame
};

enum class Sample { Unsigned8, Signed16, Signed24, Signed32, Float32 };

struct Filter {
    uint32_t type = kLowPass;
    float frequency = 1.0f;
    float one_over_q = 1.0f;
};

struct FilterState {
    std::vector<float> low;
    std::vector<float> band;
};

// a voice's output to another; voice 0 is its engine's mastering voice
struct Send {
    uint32_t voice = 0;
    uint64_t id = 0;  // changes wait for this one, not for another to the same voice
    bool use_filter = false;
    Filter filter;
    Filter filter_now;  // the one in force
    FilterState state;
    std::vector<float> matrix;  // destination channel major: matrix[dst * source channels + src]
    std::vector<float> mixed;   // with the volumes, as last changed
    std::vector<float> levels;  // mixed as it was last heard, empty before
    bool changed = false;       // mixed did since the last pass
    bool turned = false;        // so did a volume in it
    bool first = false;         // made before the engine's first pass
};

struct Buffer {
    uint32_t flags = 0;
    uint32_t audio = 0;
    uint32_t play_begin = 0;
    uint32_t play_end = 0;
    uint32_t loop_begin = 0;
    uint32_t loop_end = 0;
    uint32_t loops = 0;
    uint32_t context = 0;
    uint32_t packets = 0;
    uint32_t decoded_bytes = 0;
    bool started = false;
    bool flushed = false;  // it ends as the next pass begins
    // XMA
    bool read = false;  // the unit is through with it
    uint32_t left = 0;  // frames of it in the unit's ring
};

// what an XMA voice reads ahead, a buffer at a time
struct Unit {
    std::deque<int16_t> ring;  // interleaved
    uint32_t blocks = 0;       // it has room for
    uint32_t at = 0;           // the next frame to read
    uint32_t loops = 0;
    uint32_t looped = 0;  // since the last pass
    bool finished = false;  // the buffer's late samples are in as well
    std::vector<int16_t> tail;  // of a loop's end, over the next block
    uint32_t copied = 0;  // frames at its front that the early library has out of it already
};

struct Voice {
    uint32_t object = 0;
    Engine* engine = nullptr;
    Kind kind = Kind::Master;
    uint32_t flags = 0;
    uint32_t channels = 0;
    uint32_t rate = kRate;
    uint32_t stage = 0;
    float volume = 1.0f;
    std::vector<float> channel_volumes;
    std::vector<bool> effects;
    std::shared_ptr<Chain> chain;
    uint32_t out_channels = 0;
    Filter filter;
    FilterState filter_state;
    Filter told_filter;  // what the title is told, as the last pass had it
    std::vector<Send> sends;
    bool cut = false;  // its last sends were refused
    std::vector<float> mix;
    bool fed = false;        // something did
    Line line;               // from its rate to its destination's
    Sample sample = Sample::Signed16;
    uint32_t sample_bytes = 2;
    uint32_t block_align = 2;
    uint32_t callback = 0;
    float ratio = 1.0f;
    float max_ratio = 1.0f;
    float told_ratio = 1.0f;
    bool started = false;
    bool runs = false;   // it was started as the pass began
    bool tails = false;  // stopped, but its effects ring out
    bool fresh = true;  // its next buffer does not follow another
    std::deque<Buffer> buffers;
    uint32_t position = 0;
    uint64_t played = 0;    // since the last end of stream, as the last pass left it
    uint32_t taken = 0;     // more in this pass
    uint32_t context = 0;   // of the buffer the last pass ended in
    bool stream_over = false;
    // XMA and WMA: decoded from its start, kept for loops
    std::unique_ptr<audio::XmaDecoder> xma;
    std::unique_ptr<audio::WmaDecoder> wma;
    audio::WmaDecoder::Format wma_format{};
    uint32_t packet_bytes = 0;
    std::vector<int16_t> pcm;
    uint32_t packet = 0;
    Unit unit;
};

struct Deferred {
    uint32_t opset;
    uint32_t voice;
    std::function<void(Voice&)> apply;
};

struct DeferredParameters {
    uint32_t opset;
    uint32_t voice;
    uint32_t index;
    std::vector<uint8_t> bytes;
};

struct Engine {
    uint32_t object = 0;
    uint32_t refs = 1;
    bool started = true;
    Voice* master = nullptr;
    bool ran = false;           // it had a pass
    std::vector<Voice*> order;  // as they were made, a submix as it got its last sends
    std::vector<uint32_t> callbacks;
    std::vector<Deferred> deferred;
    std::vector<Deferred> next;  // volumes set by a callback within a pass, for the next one
    std::vector<DeferredParameters> deferred_parameters;
};

std::mutex g_lock;
std::unordered_map<uint32_t, std::unique_ptr<Engine>> g_engines;
std::unordered_map<uint32_t, std::shared_ptr<Voice>> g_voices;
uint64_t g_sends = 0;
// taken before g_lock; titles free effects after a drop
std::recursive_mutex g_pass_lock;
std::recursive_mutex g_callback_lock;
std::once_flag g_started;
thread_local bool t_in_pass = false;  // the title's code runs within the mixer's pass

// g_lock is let go around the title's code
struct Pass {
    PPCContext& ctx;
    std::unique_lock<std::mutex>& lock;
    bool mixing = true;  // not a call of the title's that has callbacks of its own
};

void EndFlushed(Pass& pass, Voice& v);

Engine* FindEngine(uint32_t object) {
    auto it = g_engines.find(object);
    return it != g_engines.end() ? it->second.get() : nullptr;
}

Voice* FindVoice(uint32_t object) {
    auto it = g_voices.find(object);
    return it != g_voices.end() ? it->second.get() : nullptr;
}

template <typename F>
uint64_t WithEngine(uint32_t object, F f) {
    std::lock_guard lock(g_lock);
    Engine* e = FindEngine(object);
    return e ? f(*e) : kInvalidCall;
}

template <typename F>
uint64_t WithVoice(uint32_t object, F f) {
    std::lock_guard lock(g_lock);
    Voice* v = FindVoice(object);
    return v ? f(*v) : kInvalidCall;
}

template <typename F>
uint64_t WithSource(uint32_t object, F f) {
    return WithVoice(object, [&](Voice& v) { return v.kind == Kind::Source ? f(v) : kInvalidCall; });
}

void PF(uint32_t va, float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    W32(va, bits);
}

bool Coded(const Voice& v) { return v.xma || v.wma; }

bool IsIid(uint32_t va, const uint8_t (&iid)[16]) { return va && std::memcmp(HostPtr(va), iid, sizeof iid) == 0; }


// through the capture, by name
uint64_t Run(sound::Method method, PPCContext& ctx);

template <sound::Method F>
void Slot(PPCContext& ctx, uint8_t*) {
    ctx.r[3] = Run(F, ctx);
}

template <size_t N>
uint32_t MakeVtable(PPCFunc* const (&slots)[N]) {
    uint32_t vt = mem::AllocSystem(N * 4);
    for (size_t i = 0; i < N; i++) W32(vt + uint32_t(i) * 4, dispatch::HostThunk(slots[i]));
    return vt;
}

template <size_t N>
uint32_t NewObject(PPCFunc* const (&slots)[N]) {
    if (sound::g_remixing) return sound::Made(0);
    static const uint32_t vtable = MakeVtable(slots);
    uint32_t o = mem::AllocSystem(kObjectBytes);
    if (!o) return 0;
    std::memset(HostPtr(o), 0, kObjectBytes);
    W32(o, vtable);
    return sound::Made(o);
}

void FreeObject(uint32_t object) {
    if (!sound::g_remixing) mem::FreeSystem(object);
}

// opset 0 now, else at CommitChanges
void Apply(Voice& v, uint32_t opset, std::function<void(Voice&)> f) {
    if (opset == kCommitNow) f(v);
    else v.engine->deferred.push_back({opset, v.object, std::move(f)});
}

void WriteFloatFormat(uint32_t f, uint32_t channels, uint32_t rate) {
    constexpr uint32_t kBits = 32;
    uint32_t block_align = channels * kBits / 8;
    uint32_t mask = channels == kMasterChannels ? kMasterChannelMask : 0;
    W16(f + kFormatTag, kTagExtensible);
    W16(f + kFormatChannels, uint16_t(channels));
    W32(f + kFormatRate, rate);
    W32(f + kFormatBytesPerSecond, rate * block_align);
    W16(f + kFormatBlockAlign, uint16_t(block_align));
    W16(f + kFormatBits, kBits);
    W16(f + kFormatExtraBytes, kExtensibleBytes);
    W16(f + kFormatValidBits, kBits);
    W32(f + kFormatChannelMask, mask);
    std::memcpy(HostPtr(f + kFormatSubFormat), kSubFormatFloat, sizeof kSubFormatFloat);
}

void WriteDeviceFormat(uint32_t f) { WriteFloatFormat(f, kMasterChannels, kRate); }


constexpr uint32_t kQueryInterfaceSlot = 0x00;
constexpr uint32_t kAddRefSlot = 0x04;
constexpr uint32_t kReleaseSlot = 0x08;
constexpr uint32_t kGetRegistrationSlot = 0x0C;
constexpr uint32_t kLockForProcessSlot = 0x20;
constexpr uint32_t kUnlockForProcessSlot = 0x24;
constexpr uint32_t kProcessSlot = 0x28;
constexpr uint32_t kSetParametersSlot = 0x0C;
constexpr uint32_t kGetParametersSlot = 0x10;
constexpr uint8_t kIidXapoParameters[16] = {0xA9, 0x0B, 0xC0, 0x01, 0xE8, 0x97, 0xE8, 0x97,
                                            0x55, 0xE4, 0x9E, 0x47, 0x00, 0x00, 0x00, 0x01};
constexpr uint32_t kRegistrationFlags = 0x418;
constexpr uint32_t kInPlaceSupported = 0x10;
constexpr uint32_t kInPlaceRequired = 0x20;
constexpr uint32_t kXapoAllocAttributes = 0x20970000;
constexpr uint32_t kLockFormat = 0x0;
constexpr uint32_t kLockMaxFrames = 0x4;
constexpr uint32_t kLockBytes = 8;
constexpr uint32_t kFormatBytes = 0x28;
constexpr uint32_t kProcessBuffer = 0x0;
constexpr uint32_t kProcessFlags = 0x4;
constexpr uint32_t kProcessFrames = 0x8;
constexpr uint32_t kProcessBytes = 12;
constexpr uint32_t kSamplesAt = 32;
constexpr uint32_t kBufferSilent = 0;
constexpr uint32_t kBufferValid = 1;

uint32_t CallMethod(PPCContext& ctx, uint32_t object, uint32_t slot, std::vector<uint32_t> args) {
    args.insert(args.begin(), object);
    return uint32_t(CallGuest(ctx, R32(R32(object) + slot), args.data(), args.size()));
}

uint32_t CallForPointer(PPCContext& ctx, uint32_t object, uint32_t slot, std::vector<uint32_t> args) {
    uint32_t out = mem::AllocSystem(4);
    W32(out, 0);
    args.push_back(out);
    uint32_t hr = CallMethod(ctx, object, slot, std::move(args));
    uint32_t pointer = R32(out);
    mem::FreeSystem(out);
    return hr ? 0 : pointer;
}

uint32_t RegistrationFlags(PPCContext& ctx, uint32_t xapo) {
    uint32_t properties = CallForPointer(ctx, xapo, kGetRegistrationSlot, {});
    if (!properties) return 0;
    uint32_t flags = R32(properties + kRegistrationFlags);
#ifdef SUB_XMemFree
    CallGuest(ctx, SYM(XMemFree), {properties, kXapoAllocAttributes});
#endif
    return flags;
}

// a pass at a rate
uint32_t FramesAt(uint32_t rate) { return uint32_t(uint64_t(kPassFrames) * rate / kRate); }

// largest pass, the rate may change later
uint32_t EffectFrames(uint32_t rate) { return std::max(FramesAt(rate), kPassFrames); }

uint32_t LockEffect(PPCContext& ctx, Effect& fx, uint32_t rate) {
    fx.lock = mem::AllocSystem(2 * kLockBytes + 2 * kFormatBytes);
    uint32_t in = fx.lock;
    uint32_t out = fx.lock + kLockBytes;
    uint32_t in_format = out + kLockBytes;
    uint32_t out_format = in_format + kFormatBytes;
    WriteFloatFormat(in_format, fx.in_channels, rate);
    WriteFloatFormat(out_format, fx.out_channels, rate);
    W32(in + kLockFormat, in_format);
    W32(in + kLockMaxFrames, FramesAt(rate));
    W32(out + kLockFormat, out_format);
    W32(out + kLockMaxFrames, FramesAt(rate));
    return CallMethod(ctx, fx.xapo, kLockForProcessSlot, {1, in, 1, out});
}

void ReleaseEffect(PPCContext& ctx, Effect& fx, bool locked) {
    if (sound::g_remixing) return;
    if (locked) CallMethod(ctx, fx.xapo, kUnlockForProcessSlot, {});
    CallMethod(ctx, fx.xapo, kReleaseSlot, {});
    if (fx.lock) mem::FreeSystem(fx.lock);
    if (fx.buffers) mem::FreeSystem(fx.buffers);
}

void ReleaseChain(PPCContext& ctx, Chain& c) {
    for (Effect& fx : c.effects) ReleaseEffect(ctx, fx, true);
    c.effects.clear();
}

// AddRef'd; in place when the XAPO takes it
uint32_t OpenEffect(PPCContext& ctx, Effect& fx, uint32_t rate) {
    if (sound::g_remixing) return kOk;
    CallMethod(ctx, fx.xapo, kAddRefSlot, {});
    uint32_t flags = RegistrationFlags(ctx, fx.xapo);
    bool same = fx.in_channels == fx.out_channels;
    fx.in_place = (flags & kInPlaceRequired) || ((flags & kInPlaceSupported) && same);
    if (uint32_t hr = LockEffect(ctx, fx, rate)) return hr;
    uint32_t in_bytes = EffectFrames(rate) * fx.in_channels * 4;
    uint32_t out_bytes = fx.in_place ? 0 : EffectFrames(rate) * fx.out_channels * 4;
    fx.buffers = mem::AllocSystem(kSamplesAt + in_bytes + out_bytes, 128);
    uint32_t in = fx.buffers;
    uint32_t out = fx.buffers + kProcessBytes;
    uint32_t samples = fx.buffers + kSamplesAt;
    W32(in + kProcessBuffer, samples);
    W32(out + kProcessBuffer, fx.in_place ? samples : samples + in_bytes);
    return kOk;
}

uint32_t PrepareChain(PPCContext& ctx, uint32_t chain, uint32_t channels, uint32_t rate, std::shared_ptr<Chain>& out) {
    out.reset();
    uint32_t n = chain ? R32(chain + kChainCount) : 0;
    uint32_t list = chain ? R32(chain + kChainDescriptors) : 0;
    if (!n || !list) return kOk;
    auto c = std::make_shared<Chain>();
    uint32_t in = channels;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t d = list + i * kDescriptorBytes;
        Effect fx;
        fx.xapo = R32(d + kDescriptorEffect);
        fx.in_channels = in;
        fx.out_channels = R32(d + kDescriptorOutputChannels) ? R32(d + kDescriptorOutputChannels) : in;
        if (!fx.xapo || fx.out_channels > kMaxChannels) {
            ReleaseChain(ctx, *c);
            return kInvalidCall;
        }
        if (uint32_t hr = OpenEffect(ctx, fx, rate)) {
            ReleaseEffect(ctx, fx, false);
            ReleaseChain(ctx, *c);
            return hr;
        }
        c->effects.push_back(fx);
        in = fx.out_channels;
    }
    c->out_channels = in;
    c->frames = EffectFrames(rate);
    out = std::move(c);
    return kOk;
}

// the chain's initial states with it; the old chain comes back in c
void SetChain(Voice& v, std::shared_ptr<Chain>& c, uint32_t chain) {
    std::swap(v.chain, c);
    v.effects.clear();
    uint32_t list = chain ? R32(chain + kChainDescriptors) : 0;
    for (size_t i = 0; v.chain && i < v.chain->effects.size(); i++)
        v.effects.push_back(R32(list + uint32_t(i) * kDescriptorBytes + kDescriptorInitialState));
    v.out_channels = v.chain ? v.chain->out_channels : v.channels;
    v.channel_volumes.resize(v.out_channels, 1.0f);
}

struct Pending {
    uint32_t voice;
    std::shared_ptr<Chain> chain;
    std::vector<bool> enabled;
    std::vector<float> buf;
    uint32_t channels;
    uint32_t frames;
    bool silent;
};

void RunChain(PPCContext& ctx, Pending& p) {
    const Chain& c = *p.chain;
    for (size_t i = 0; i < c.effects.size(); i++) {
        const Effect& fx = c.effects[i];
        uint32_t in = fx.buffers;
        uint32_t out = fx.buffers + kProcessBytes;
        uint32_t in_samples = kernel::R32(in + kProcessBuffer);
        uint32_t out_samples = kernel::R32(out + kProcessBuffer);
        for (uint32_t k = 0; k < p.frames * fx.in_channels; k++) PF(in_samples + k * 4, p.buf[k]);
        W32(in + kProcessFlags, p.silent ? kBufferSilent : kBufferValid);
        W32(in + kProcessFrames, p.frames);
        W32(out + kProcessFlags, p.silent ? kBufferSilent : kBufferValid);
        W32(out + kProcessFrames, p.frames);
        bool on = i < p.enabled.size() ? bool(p.enabled[i]) : true;
        CallMethod(ctx, fx.xapo, kProcessSlot, {1, in, 1, out, on});
        p.channels = fx.out_channels;
        p.buf.assign(size_t(p.frames) * p.channels, 0.0f);
        p.silent = kernel::R32(out + kProcessFlags) == kBufferSilent;
        if (p.silent) continue;
        for (uint32_t k = 0; k < p.frames * p.channels; k++) p.buf[k] = ::GF(out_samples + k * 4);
    }
}

uint32_t EffectAt(uint32_t voice, uint32_t index) {
    std::lock_guard lock(g_lock);
    Voice* v = FindVoice(voice);
    if (!v || !v->chain || index >= v->chain->effects.size()) return 0;
    return v->chain->effects[index].xapo;
}

uint32_t CallParameters(PPCContext& ctx, uint32_t xapo, uint32_t slot, uint32_t params, uint32_t bytes) {
    if (sound::g_remixing) return kOk;
    static const uint32_t iid = [] {
        uint32_t va = mem::AllocSystem(sizeof kIidXapoParameters);
        std::memcpy(HostPtr(va), kIidXapoParameters, sizeof kIidXapoParameters);
        return va;
    }();
    uint32_t parameters = CallForPointer(ctx, xapo, kQueryInterfaceSlot, {iid});
    if (!parameters) return kInvalidCall;
    CallMethod(ctx, parameters, slot, {params, bytes});
    CallMethod(ctx, parameters, kReleaseSlot, {});
    return kOk;
}

void SetCopiedParameters(PPCContext& ctx, uint32_t xapo, const std::vector<uint8_t>& bytes) {
    if (sound::g_remixing) return;
    uint32_t copy = mem::AllocSystem(uint32_t(bytes.size()));
    std::memcpy(HostPtr(copy), bytes.data(), bytes.size());
    CallParameters(ctx, xapo, kSetParametersSlot, copy, uint32_t(bytes.size()));
    mem::FreeSystem(copy);
}

uint32_t SnapRate(uint32_t rate) {
    if (!rate) return kRate;
    uint32_t snapped = rate - rate % kRateStep;
    if (snapped != rate && snapped < kRateFloor) snapped += kRateStep;
    return snapped;
}

void FreeVoice(Voice& v) {
    Engine& e = *v.engine;
    for (auto* list : {&e.deferred, &e.next})
        std::erase_if(*list, [&](const Deferred& d) { return d.voice == v.object; });
    std::erase(e.order, &v);
    for (Voice* o : e.order) std::erase_if(o->sends, [&](const Send& s) { return s.voice == v.object; });
    if (e.master == &v) e.master = nullptr;
    std::erase_if(e.deferred_parameters, [&](const DeferredParameters& d) { return d.voice == v.object; });
    uint32_t object = v.object;
    g_voices.erase(object);
    FreeObject(object);
}

// the engine's voices go with it, their chains into the list
void FreeEngine(Engine& e, std::vector<std::shared_ptr<Chain>>& chains) {
    while (!e.order.empty()) {
        chains.push_back(e.order.back()->chain);
        FreeVoice(*e.order.back());
    }
    uint32_t object = e.object;
    g_engines.erase(object);
    FreeObject(object);
}


Voice* Destination(const Voice& v, const Send& s) { return s.voice ? FindVoice(s.voice) : v.engine->master; }

// the rate a voice puts out, that of the voices it sends to
uint32_t OutputRate(const Voice& v) {
    const Voice* to = v.sends.empty() ? nullptr : Destination(v, v.sends[0]);
    return to ? to->rate : SnapRate(v.rate);
}

bool ReadSends(Voice& v, uint32_t sends, std::vector<Send>& out) {
    out.clear();
    if (!sends) {
        Send& s = out.emplace_back();
        s.id = ++g_sends;
        s.first = !v.engine->ran;
        return true;
    }
    uint32_t n = R32(sends + kSendsCount);
    uint32_t list = R32(sends + kSendsList);
    for (uint32_t i = 0; i < n && list; i++) {
        uint32_t d = list + i * kSendBytes;
        Voice* to = FindVoice(R32(d + kSendVoice));
        if (!to || to == &v || to->kind == Kind::Source || to->engine != v.engine) return false;
        Send s;
        s.id = ++g_sends;
        s.first = !v.engine->ran;
        s.voice = to == v.engine->master ? 0 : to->object;
        s.use_filter = (R32(d + kSendFlags) & kSendUseFilter) != 0;
        out.push_back(std::move(s));
    }
    return true;
}

// after the rate conversion, at its first send's rate
uint32_t EffectRate(const Voice* to, uint32_t rate) { return to ? to->rate : SnapRate(rate); }

Send* FindSend(Voice& v, uint32_t dest) {
    if (!dest) return v.sends.size() == 1 ? &v.sends[0] : nullptr;
    for (Send& s : v.sends) {
        Voice* to = Destination(v, s);
        if (to && to->object == dest) return &s;
    }
    return nullptr;
}

// Default levels: missing speakers shared at equal power

// degrees clockwise from the front (BS.775, BS.2051)
constexpr int kSub = 999;  // it has no place
constexpr int kRooms[][8] = {
    {0},
    {-30, 30},
    {-30, 30, kSub},
    {-30, 30, -135, 135},
    {-30, 30, kSub, -135, 135},
    {-30, 30, 0, kSub, -135, 135},
    {-30, 30, 0, kSub, 180, -110, 110},
    {-30, 30, 0, kSub, -135, 135, -110, 110},
};

int Clockwise(int from, int to) { return (to - from + 720) % 360; }

// how much of a sound at a place one speaker of a room plays
float ShareOf(int speaker, int place, std::span<const int> room) {
    if (speaker == kSub || place == kSub) return 0;
    // the way from this speaker to the next one, both ways round
    int right = 360;
    int left = 360;
    for (int other : room) {
        if (other == kSub || other == speaker) continue;
        right = std::min(right, Clockwise(speaker, other));
        left = std::min(left, Clockwise(other, speaker));
    }
    if (right == 360) return 1;  // it is alone
    int away = Clockwise(speaker, place);
    float part = 1;
    if (away < right) part = float(away) / float(right);
    else if (360 - away < left) part = float(360 - away) / float(left);
    return part < 1 ? std::cos(part * std::numbers::pi_v<float> / 2) : 0;
}

std::vector<float> DefaultMatrix(uint32_t src, uint32_t dst) {
    std::vector<float> m(size_t(src) * dst, 0.0f);
    if (src == 1 || src == dst || std::max(src, dst) > std::size(kRooms)) {
        for (uint32_t c = 0; c < src && c < dst; c++) m[c * src + c] = 1.0f;
        if (src == 1 && dst > 1) m[1] = 1.0f;  // a mono voice to both fronts
        return m;
    }
    std::span<const int> from(kRooms[src - 1], src);
    std::span<const int> to(kRooms[dst - 1], dst);
    float loudest = 0;
    for (uint32_t d = 0; d < dst; d++) {
        float sum = 0;
        for (uint32_t s = 0; s < src; s++) sum += m[d * src + s] = ShareOf(to[d], from[s], to);
        loudest = std::max(loudest, sum);
    }
    for (float& level : m) level = std::round(level / loudest * 1000) / 1000;  // it keeps three decimals
    auto sub = [](std::span<const int> room) { return uint32_t(std::ranges::find(room, kSub) - room.begin()); };
    uint32_t in = sub(from);
    uint32_t out = sub(to);
    if (in == src) return m;
    if (out < dst) {
        m[out * src + in] = 1.0f;
        return m;
    }
    // no sub there: every output plays a part of it
    float part = 1 / float(src - 1);
    float whole = float(dst) + part;
    for (float& level : m) level *= float(dst) / whole;
    for (uint32_t d = 0; d < dst; d++) m[d * src + in] = part / whole;
    return m;
}

// the default until the title sets them
const std::vector<float>& MatrixOf(Send& s, uint32_t src, uint32_t dst) {
    if (s.matrix.size() != size_t(src) * dst) s.matrix = DefaultMatrix(src, dst);
    return s.matrix;
}

// with the volume of a submix it reaches
std::vector<float> MixedLevels(const Voice& v, Send& s, const Voice& to) {
    std::vector<float> m = MatrixOf(s, v.out_channels, to.channels);
    float volume = (v.kind == Kind::Source ? v.volume : 1.0f) * to.volume;
    for (uint32_t k = 0; k < m.size(); k++) m[k] *= volume * v.channel_volumes[k % v.out_channels];
    return m;
}

// those in force
const std::vector<float>& Levels(const Voice& v, Send& s, const Voice& to) {
    if (s.mixed.size() != size_t(v.out_channels) * to.channels) s.mixed = MixedLevels(v, s, to);
    return s.mixed;
}

// takes the send's levels and filter with it
void SetMixed(Voice& v, Send& s, uint32_t opset, bool in_pass) {
    Voice* to = Destination(v, s);
    if (!to) return;
    if (kEarly && opset == kCommitNow && s.first) {
        // early: a matrix set after a volume waits for the next change
        if (in_pass && s.turned) return;
        s.turned = !in_pass;
    }
    auto apply = [id = s.id, m = MixedLevels(v, s, *to), f = s.filter](Voice& w) {
        auto t = std::find_if(w.sends.begin(), w.sends.end(), [&](const Send& k) { return k.id == id; });
        if (t == w.sends.end()) return;
        t->mixed = m;
        t->changed = true;
        t->filter_now = f;
    };
    if (opset == kCommitNow && t_in_pass && !in_pass) v.engine->next.push_back({opset, v.object, apply});
    else Apply(v, opset, apply);
}


uint64_t GetVoiceDetails(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        W32(out + kDetailsFlags, v.flags);
        if (XDK_XAudio2_VoiceDetailsChannels > kDetailsActiveFlags) W32(out + kDetailsActiveFlags, 0);
        W32(out + XDK_XAudio2_VoiceDetailsChannels, v.channels);
        W32(out + XDK_XAudio2_VoiceDetailsRate, v.rate);
        return kOk;
    });
}

void MixSends(Voice& v) {
    for (Send& s : v.sends)
        if (Voice* to = Destination(v, s)) s.mixed = MixedLevels(v, s, *to);
}

uint64_t SetOutputVoices(PPCContext&, const Args& a) {
    uint32_t sends = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        std::vector<Send> list;
        if (v.kind == Kind::Master || !ReadSends(v, sends, list)) return kInvalidCall;
        uint32_t rate = OutputRate(v);
        v.sends.swap(list);
        if (OutputRate(v) != rate) {
            // wrong rate for its effects: silent until resent
            v.cut = v.kind == Kind::Source && v.chain;
            if (v.cut) return kInvalidCall;
            v.line = {};
            v.filter = {};  // the library loses it
            v.filter_state = {};
        }
        v.cut = false;
        MixSends(v);
        if (v.kind == Kind::Submix) {
            std::erase(v.engine->order, &v);
            v.engine->order.push_back(&v);
        }
        return kOk;
    });
}

// (voice, chain): locked and released outside g_lock
uint64_t SetEffectChain(PPCContext& ctx, const Args& a) {
    uint32_t voice = a[0];
    uint32_t chain = a[1];
    uint32_t channels = 0;
    uint32_t rate = 0;
    uint64_t found = WithVoice(voice, [&](Voice& v) {
        channels = v.channels;
        rate = v.rate;
        if (v.kind == Kind::Source) rate = EffectRate(v.sends.empty() ? nullptr : Destination(v, v.sends[0]), rate);
        return kOk;
    });
    if (found != kOk) return found;
    std::shared_ptr<Chain> c;
    if (uint32_t hr = PrepareChain(ctx, chain, channels, rate, c)) return hr;
    uint64_t hr = WithVoice(voice, [&](Voice& v) {
        SetChain(v, c, chain);
        MixSends(v);
        return kOk;
    });
    if (c) {
        std::lock_guard pass(g_pass_lock);
        ReleaseChain(ctx, *c);
    }
    return hr;
}

uint64_t SetEffectEnabled(const Args& a, bool enabled) {
    uint32_t index = a[1];
    uint32_t opset = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        if (index >= v.effects.size()) return kInvalidCall;
        Apply(v, opset, [=](Voice& w) {
            if (index < w.effects.size()) w.effects[index] = enabled;
        });
        return kOk;
    });
}

uint64_t EnableEffect(PPCContext&, const Args& a) { return SetEffectEnabled(a, true); }
uint64_t DisableEffect(PPCContext&, const Args& a) { return SetEffectEnabled(a, false); }

uint64_t GetEffectState(PPCContext&, const Args& a) {
    uint32_t index = a[1];
    uint32_t out = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        if (index < v.effects.size()) W32(out, v.effects[index]);
        return kOk;
    });
}

uint64_t SetEffectParameters(PPCContext& ctx, const Args& a) {
    uint32_t voice = a[0];
    uint32_t index = a[1];
    uint32_t params = a[2];
    uint32_t bytes = a[3];
    uint32_t opset = a[4];
    uint32_t xapo = EffectAt(voice, index);
    if (!xapo || !params) return kInvalidCall;
    sound::ReadWords(params, bytes);
    if (opset == kCommitNow) return CallParameters(ctx, xapo, kSetParametersSlot, params, bytes);
    auto* from = static_cast<const uint8_t*>(HostPtr(params));
    return WithVoice(voice, [&](Voice& v) {
        v.engine->deferred_parameters.push_back({opset, voice, index, std::vector<uint8_t>(from, from + bytes)});
        return kOk;
    });
}

uint64_t GetEffectParameters(PPCContext& ctx, const Args& a) {
    uint32_t xapo = EffectAt(a[0], a[1]);
    if (!xapo || !a[2]) return kInvalidCall;
    return CallParameters(ctx, xapo, kGetParametersSlot, a[2], a[3]);
}

Filter ReadFilter(uint32_t p) { return {R32(p + kFilterType), GF(p + kFilterFrequency), GF(p + kFilterOneOverQ)}; }

void WriteFilter(uint32_t out, const Filter& f) {
    W32(out + kFilterType, f.type);
    PF(out + kFilterFrequency, f.frequency);
    PF(out + kFilterOneOverQ, f.one_over_q);
}

uint64_t SetFilterParameters(PPCContext&, const Args& a) {
    uint32_t p = a[1];
    uint32_t opset = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        if (v.kind == Kind::Master || !(v.flags & kUseFilter) || !p) return kInvalidCall;
        Filter f = ReadFilter(p);
        Apply(v, opset, [=](Voice& w) { w.filter = f; });
        return kOk;
    });
}

uint64_t GetFilterParameters(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        WriteFilter(out, v.told_filter);
        return kOk;
    });
}

uint64_t SetOutputFilterParameters(PPCContext&, const Args& a) {
    uint32_t dest = a[1];
    uint32_t p = a[2];
    uint32_t opset = a[3];
    return WithVoice(a[0], [&](Voice& v) {
        Send* s = FindSend(v, dest);
        if (!s || !s->use_filter || !p) return kOk;
        s->filter = ReadFilter(p);
        SetMixed(v, *s, opset, true);
        return kOk;
    });
}

uint64_t GetOutputFilterParameters(PPCContext&, const Args& a) {
    uint32_t dest = a[1];
    uint32_t out = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        if (Send* s = FindSend(v, dest)) WriteFilter(out, s->filter);
        return kOk;
    });
}

// (voice, f1 volume, opset): an unchanged value does nothing
uint64_t SetVolume(PPCContext&, const Args& a) {
    float volume = float(a.Float(0));
    uint32_t opset = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        if (std::exchange(v.volume, volume) == volume) return kOk;
        for (Voice* from : v.engine->order)
            for (Send& s : from->sends)
                if (from == &v ? v.kind == Kind::Source : Destination(*from, s) == &v) SetMixed(*from, s, opset, false);
        return kOk;
    });
}

uint64_t GetVolume(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        PF(out, v.volume);
        return kOk;
    });
}

uint64_t SetChannelVolumes(PPCContext&, const Args& a) {
    uint32_t channels = a[1];
    uint32_t volumes = a[2];
    uint32_t opset = a[3];
    return WithVoice(a[0], [&](Voice& v) {
        if (!volumes) return kOk;
        std::vector<float> list = v.channel_volumes;
        for (uint32_t c = 0; c < channels && c < v.out_channels; c++) list[c] = GF(volumes + c * 4);
        if (std::exchange(v.channel_volumes, list) == list || (v.kind == Kind::Source && v.volume == 0)) return kOk;
        for (Send& s : v.sends) SetMixed(v, s, opset, false);
        return kOk;
    });
}

uint64_t GetChannelVolumes(PPCContext&, const Args& a) {
    uint32_t channels = a[1];
    uint32_t out = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        if (channels != v.out_channels) return kOk;
        for (uint32_t c = 0; c < channels; c++) PF(out + c * 4, v.channel_volumes[c]);
        return kOk;
    });
}

// (voice, destination, channels in, out, levels, opset)
uint64_t SetOutputMatrix(PPCContext&, const Args& a) {
    uint32_t dest = a[1];
    uint32_t levels = a[4];
    uint32_t opset = a[5];
    return WithVoice(a[0], [&](Voice& v) {
        Send* s = FindSend(v, dest);
        Voice* to = s ? Destination(v, *s) : nullptr;
        if (!to || !levels) return kOk;
        uint32_t src = v.out_channels;
        uint32_t dst = to->channels;
        std::vector<float> matrix(size_t(src) * dst);
        for (uint32_t i = 0; i < matrix.size(); i++) matrix[i] = GF(levels + i * 4);
        if (MatrixOf(*s, src, dst) == matrix) return kOk;
        s->matrix = matrix;
        SetMixed(v, *s, opset, true);
        return kOk;
    });
}

uint64_t GetOutputMatrix(PPCContext&, const Args& a) {
    uint32_t dest = a[1];
    uint32_t out = a[4];
    return WithVoice(a[0], [&](Voice& v) {
        Send* s = FindSend(v, dest);
        Voice* to = s ? Destination(v, *s) : nullptr;
        if (!to) return kOk;
        const std::vector<float>& m = MatrixOf(*s, v.out_channels, to->channels);
        for (uint32_t i = 0; i < m.size(); i++) PF(out + i * 4, m[i]);
        return kOk;
    });
}

// no effect or callback of the voice runs once it returns
uint64_t DestroyVoice(PPCContext& ctx, const Args& a) {
    std::lock_guard pass(g_pass_lock);
    std::shared_ptr<Chain> c;
    uint64_t hr = WithVoice(a[0], [&](Voice& v) {
        c = v.chain;
        FreeVoice(v);
        return kOk;
    });
    if (c) ReleaseChain(ctx, *c);
    return hr;
}

PPCFunc* const kVoiceSlots[] = {
    Slot<GetVoiceDetails>,     Slot<SetOutputVoices>,           Slot<SetEffectChain>,
    Slot<EnableEffect>,        Slot<DisableEffect>,             Slot<GetEffectState>,
    Slot<SetEffectParameters>, Slot<GetEffectParameters>,       Slot<SetFilterParameters>,
    Slot<GetFilterParameters>, Slot<SetOutputFilterParameters>, Slot<GetOutputFilterParameters>,
    Slot<SetVolume>,           Slot<GetVolume>,                 Slot<SetChannelVolumes>,
    Slot<GetChannelVolumes>,   Slot<SetOutputMatrix>,           Slot<GetOutputMatrix>,
    Slot<DestroyVoice>,
};


// (voice, no flags, opset)
uint64_t Start(PPCContext&, const Args& a) {
    uint32_t opset = a[2];
    return WithSource(a[0], [&](Voice& v) {
        Apply(v, opset, [](Voice& w) {
            w.started = true;
            w.tails = false;
        });
        return kOk;
    });
}

uint64_t Stop(PPCContext&, const Args& a) {
    bool tails = a[1] & kPlayTails;
    uint32_t opset = a[2];
    return WithSource(a[0], [&](Voice& v) {
        Apply(v, opset, [=](Voice& w) {
            w.tails = tails && (w.started || w.tails);
            w.started = false;
        });
        return kOk;
    });
}

uint32_t WmaFrames(const Voice& v, const Buffer& b) {
    return b.packets ? R32(b.decoded_bytes + (b.packets - 1) * 4) / v.block_align : 0;
}

Buffer ReadBuffer(const Voice& v, uint32_t p, uint32_t wma) {
    Buffer b;
    b.flags = R32(p + kBufferFlags);
    b.audio = R32(p + kBufferAudio);
    b.context = R32(p + kBufferContext);
    uint32_t bytes = R32(p + kBufferBytes);
    uint32_t frames = bytes / v.block_align;
    if (v.xma) {
        b.packets = bytes / kXmaPacketBytes;
        frames = kToTheEnd;
    } else if (v.wma) {
        b.packets = R32(wma + kWmaPackets);
        b.decoded_bytes = R32(wma + kWmaDecodedBytes);
        frames = WmaFrames(v, b);
    }
    uint32_t length = R32(p + kBufferPlayLength);
    b.play_begin = R32(p + kBufferPlayBegin);
    b.play_end = length ? b.play_begin + length : frames;
    b.loops = R32(p + kBufferLoopCount);
    uint32_t loop_length = v.wma ? 0 : R32(p + kBufferLoopLength);
    b.loop_begin = v.wma ? b.play_begin : R32(p + kBufferLoopBegin);
    b.loop_end = loop_length ? b.loop_begin + loop_length : b.play_end;
    if (b.loop_end <= b.play_begin) b.loops = 0;
    // the decoder starts and stops at its subframes
    if (v.xma)
        for (uint32_t* at : {&b.play_begin, &b.play_end, &b.loop_begin, &b.loop_end})
            *at -= *at == kToTheEnd ? 0 : *at % audio::XmaDecoder::kSubframeSamples;
    return b;
}

bool WholePackets(const Voice& v, const Buffer& b, uint32_t bytes) {
    if (v.xma) return b.packets && bytes % kXmaPacketBytes == 0;
    if (v.wma) return b.packets && b.decoded_bytes && bytes >= b.packets * v.packet_bytes;
    return true;
}

uint64_t SubmitSourceBuffer(PPCContext&, const Args& a) {
    uint32_t p = a[1];
    uint32_t wma = a[2];
    return WithSource(a[0], [&](Voice& v) {
        if (!p || (v.wma && !wma)) return kInvalidCall;
        if (!kEarly && v.buffers.size() >= kMaxQueued) return kOutOfMemory;
        Buffer b = ReadBuffer(v, p, wma);
        if (!b.audio || !WholePackets(v, b, R32(p + kBufferBytes))) return kInvalidCall;
        if (v.buffers.empty()) v.position = b.play_begin;
        v.buffers.push_back(b);
        return kOk;
    });
}

std::deque<Buffer>::iterator Unread(Voice& v) {
    return std::find_if(v.buffers.begin(), v.buffers.end(), [](const Buffer& b) { return !b.read; });
}

void ResetDecoder(Voice& v) {
    v.pcm.clear();
    v.packet = 0;
    v.unit.finished = false;
    if (v.xma) v.xma->Jump();
    if (v.wma) v.wma->Jump();
}

void BeginQueue(Voice& v) {
    ResetDecoder(v);
    if (v.xma) v.xma->Restart();
    uint32_t blocks = v.unit.blocks;
    v.unit = {};
    v.unit.blocks = blocks;
    if (!v.buffers.empty()) v.position = v.buffers.front().play_begin;
}

// a running voice keeps its buffer and the XMA unit's
uint64_t FlushSourceBuffers(PPCContext& ctx, const Args& a) {
    std::shared_ptr<Voice> now;
    uint64_t hr = WithSource(a[0], [&](Voice& v) {
        for (Buffer& b : v.buffers) {
            bool held = b.started || (v.xma && &b == &v.buffers.front());
            // early: plays on until a pass sees it stopped
            b.flushed = !held || !(kEarly && (!v.xma || b.read) ? v.runs : v.started);
        }
        if (kEarly && v.xma) now = g_voices[v.object];
        return kOk;
    });
    if (now) {
        // the early library ends an XMA voice's in the call
        std::unique_lock lock(g_lock);
        Pass pass{ctx, lock, false};
        EndFlushed(pass, *now);
    }
    return hr;
}

uint64_t Discontinuity(PPCContext&, const Args& a) {
    return WithSource(a[0], [](Voice& v) {
        if (!v.buffers.empty()) v.buffers.back().flags |= kEndOfStream;
        return kOk;
    });
}

// (voice, opset): plays on past the current loop
uint64_t ExitLoop(PPCContext&, const Args& a) {
    uint32_t opset = a[1];
    return WithSource(a[0], [&](Voice& v) {
        Apply(v, opset, [](Voice& w) {
            if (w.buffers.empty() || !w.buffers.front().started) return;
            w.buffers.front().loops = w.unit.loops = 0;
        });
        return kOk;
    });
}

// (voice, state out, flags), no flags in older builds
uint64_t GetState(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    uint32_t flags = kStateNoFlags ? 0 : a[2];
    return WithSource(a[0], [&](Voice& v) {
        // the early library names the buffer its XMA unit reads
        auto now = kEarly ? Unread(v) : v.buffers.begin();
        uint32_t context = now == v.buffers.end() ? 0 : now->context;
        W32(out + kStateContext, kEarly && !v.xma ? v.context : context);
        auto gone = [&](const Buffer& b) { return kEarly && b.flushed && !v.runs; };
        W32(out + kStateQueued, uint32_t(v.buffers.size() - std::count_if(v.buffers.begin(), v.buffers.end(), gone)));
        if (flags & kNoSamplesPlayed) return kOk;
        W32(out + kStateSamples, uint32_t(v.played >> 32));
        W32(out + kStateSamples + 4, uint32_t(v.played));
        return kOk;
    });
}

uint64_t SetFrequencyRatio(PPCContext&, const Args& a) {
    float ratio = float(a.Float(0));
    uint32_t opset = a[2];
    return WithSource(a[0], [&](Voice& v) {
        if (v.flags & kNoPitch) return kOk;
        float kept = std::clamp(ratio, kMinFrequencyRatio, v.max_ratio);
        Apply(v, opset, [=](Voice& w) { w.ratio = kept; });
        if (kEarly && opset == kCommitNow) v.told_ratio = kept;
        return kOk;
    });
}

uint64_t GetFrequencyRatio(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    return WithSource(a[0], [&](Voice& v) {
        PF(out, v.told_ratio);
        return kOk;
    });
}

// (voice, rate): a coded voice only with nothing queued
uint64_t SetSourceSampleRate(PPCContext&, const Args& a) {
    uint32_t rate = a[1];
    return WithSource(a[0], [&](Voice& v) {
        if (!rate || (Coded(v) && !v.buffers.empty())) return kInvalidCall;
        v.rate = rate;
        if (v.xma) v.xma = std::make_unique<audio::XmaDecoder>(rate, v.channels);
        v.wma_format.rate = rate;
        if (v.wma) v.wma = std::make_unique<audio::WmaDecoder>(v.wma_format);
        return kOk;
    });
}

uint64_t SetMusic(PPCContext&, const Args& a) {
    bool on = a[1] != 0;
    return WithSource(a[0], [&](Voice& v) {
        v.flags = on ? v.flags | kMusic : v.flags & ~kMusic;
        return kOk;
    });
}

uint64_t LibraryOnly(PPCContext&, const Args&) { return kInvalidCall; }

PPCFunc* const kSourceSlots[] = {
    Slot<GetVoiceDetails>,     Slot<SetOutputVoices>,           Slot<SetEffectChain>,
    Slot<EnableEffect>,        Slot<DisableEffect>,             Slot<GetEffectState>,
    Slot<SetEffectParameters>, Slot<GetEffectParameters>,       Slot<SetFilterParameters>,
    Slot<GetFilterParameters>, Slot<SetOutputFilterParameters>, Slot<GetOutputFilterParameters>,
    Slot<SetVolume>,           Slot<GetVolume>,                 Slot<SetChannelVolumes>,
    Slot<GetChannelVolumes>,   Slot<SetOutputMatrix>,           Slot<GetOutputMatrix>,
    Slot<DestroyVoice>,        Slot<Start>,                     Slot<Stop>,
    Slot<SubmitSourceBuffer>,  Slot<FlushSourceBuffers>,        Slot<Discontinuity>,
    Slot<ExitLoop>,            Slot<GetState>,                  Slot<SetFrequencyRatio>,
    Slot<GetFrequencyRatio>,   Slot<SetSourceSampleRate>,       Slot<SetMusic>,
    Slot<LibraryOnly>,         Slot<LibraryOnly>,
};

Voice* NewVoice(Engine& e, Kind kind, uint32_t channels, uint32_t rate, uint32_t flags) {
    uint32_t object = kind == Kind::Source ? NewObject(kSourceSlots) : NewObject(kVoiceSlots);
    if (!object) return nullptr;
    auto v = std::make_unique<Voice>();
    v->object = object;
    v->engine = &e;
    v->kind = kind;
    v->flags = flags;
    v->channels = channels;
    v->rate = rate;
    v->out_channels = channels;
    v->channel_volumes.assign(channels, 1.0f);
    if (kind != Kind::Source) v->mix.assign(size_t(FramesAt(rate)) * channels, 0.0f);
    Voice* made = v.get();
    e.order.push_back(made);
    g_voices[object] = std::move(v);
    return made;
}

bool ReadPcmFormat(uint32_t f, uint16_t tag, Voice& v) {
    uint32_t bits = R16(f + kFormatBits);
    if (tag == kTagExtensible) tag = uint16_t(R32(f + kFormatSubFormat));
    if (tag == kTagFloat && bits == 32) v.sample = Sample::Float32;
    else if (tag == kTagPcm && bits == 8) v.sample = Sample::Unsigned8;
    else if (tag == kTagPcm && bits == 16) v.sample = Sample::Signed16;
    else if (tag == kTagPcm && bits == 24) v.sample = Sample::Signed24;
    else if (tag == kTagPcm && bits == 32) v.sample = Sample::Signed32;
    else return false;
    v.sample_bytes = bits / 8;
    v.block_align = v.channels * v.sample_bytes;
    return true;
}


uint64_t QueryInterface(PPCContext&, const Args& a) {
    uint32_t iid = a[1];
    uint32_t out = a[2];
    if (!out) return kInvalidCall;
    return WithEngine(a[0], [&](Engine& e) {
        if (!IsIid(iid, kIidXAudio2) && !IsIid(iid, kIidUnknown)) {
            W32(out, 0);
            return kNoInterface;
        }
        e.refs++;
        W32(out, e.object);
        return kOk;
    });
}

uint64_t AddRef(PPCContext&, const Args& a) {
    std::lock_guard lock(g_lock);
    Engine* e = FindEngine(a[0]);
    return e ? ++e->refs : 0;
}

uint64_t Release(PPCContext& ctx, const Args& a) {
    std::scoped_lock idle(g_pass_lock, g_callback_lock);
    std::vector<std::shared_ptr<Chain>> chains;
    {
        std::lock_guard lock(g_lock);
        Engine* e = FindEngine(a[0]);
        if (!e) return 0;
        if (--e->refs) return e->refs;
        FreeEngine(*e, chains);
    }
    for (auto& c : chains)
        if (c) ReleaseChain(ctx, *c);
    return 0;
}

uint64_t GetDeviceCount(PPCContext&, const Args& a) {
    W32(a[1], 1);
    return kOk;
}

uint64_t GetDeviceDetails(PPCContext&, const Args& a) {
    uint32_t out = a[2];
    if (a[1] != 0 || !out) return kInvalidCall;
    std::memset(HostPtr(out), 0, kDetailsBytes);
    W32(out + kDetailsRole, kGlobalDefaultDevice);
    WriteDeviceFormat(out + kDetailsFormat);
    return kOk;
}

uint64_t Initialize(PPCContext&, const Args&) { return kOk; }

uint64_t RegisterForCallbacks(PPCContext&, const Args& a) {
    uint32_t callback = a[1];
    return WithEngine(a[0], [&](Engine& e) {
        e.callbacks.push_back(callback);
        return kOk;
    });
}

uint64_t UnregisterForCallbacks(PPCContext&, const Args& a) {
    std::lock_guard calling(g_callback_lock);
    uint32_t callback = a[1];
    return WithEngine(a[0], [&](Engine& e) {
        auto it = std::find(e.callbacks.begin(), e.callbacks.end(), callback);
        if (it != e.callbacks.end()) e.callbacks.erase(it);
        return kOk;
    });
}

struct SourceArgs {
    uint32_t out;
    uint32_t format;
    uint32_t flags;
    float max_ratio;
    uint32_t callback;
    uint32_t sends;
    uint32_t chain;
};

bool MakeXma(Voice& v, float max_ratio) {
    float limit = v.channels == 1 ? kXmaMonoRateLimit : kXmaRateLimit;
    if (v.rate * max_ratio > limit) return false;
    v.xma = std::make_unique<audio::XmaDecoder>(v.rate, v.channels);
    v.sample = Sample::Signed16;
    v.sample_bytes = 2;
    v.block_align = v.channels * v.sample_bytes;
    uint32_t pass = uint32_t(kPassFrames * v.rate * max_ratio / kRate) * v.block_align / kUnitBlockBytes;
    uint32_t round = kUnitRound;
    while (pass + 2 * round * v.channels + 1 > kUnitMaxBlocks && round > 1) round /= 2;
    v.unit.blocks = std::min(pass + 2 * round * v.channels + 1, kUnitMaxBlocks);
    return true;
}

bool MakeWma(Voice& v, uint32_t format, uint16_t tag) {
    uint32_t packet_bytes = R16(format + kFormatBlockAlign);
    if (!packet_bytes) return false;
    v.wma_format = {tag == kTagWmaPro, v.channels, v.rate, R32(format + kFormatBytesPerSecond), packet_bytes};
    v.wma = std::make_unique<audio::WmaDecoder>(v.wma_format);
    v.packet_bytes = packet_bytes;
    v.sample = Sample::Signed16;
    v.sample_bytes = 2;
    v.block_align = v.channels * v.sample_bytes;
    return true;
}

uint64_t MakeSource(Engine& e, const SourceArgs& s, std::shared_ptr<Chain>& chain) {
    uint32_t channels = R16(s.format + kFormatChannels);
    uint32_t rate = R32(s.format + kFormatRate);
    uint16_t tag = R16(s.format + kFormatTag);
    Voice* v = NewVoice(e, Kind::Source, channels, rate, s.flags);
    if (!v) return kOutOfMemory;
    bool taken = false;
    if (tag == kTagXma2) taken = MakeXma(*v, s.max_ratio);
    else if (tag == kTagWma || tag == kTagWmaPro) taken = MakeWma(*v, s.format, tag);
    else taken = ReadPcmFormat(s.format, tag, *v);
    if (!taken) {
        LOGE("xaudio2: source format %04X, %u bits at %u Hz not taken", tag, R16(s.format + kFormatBits), rate);
        FreeVoice(*v);
        return kInvalidCall;
    }
    if (!ReadSends(*v, s.sends, v->sends)) {
        FreeVoice(*v);
        return kInvalidCall;
    }
    v->callback = s.callback;
    v->max_ratio = std::max(s.max_ratio, kMinFrequencyRatio);
    SetChain(*v, chain, s.chain);
    MixSends(*v);
    W32(s.out, v->object);
    return kOk;
}

template <typename F>
uint64_t MakeWithChain(PPCContext& ctx, uint32_t engine, uint32_t chain, uint32_t channels, uint32_t rate, F make) {
    std::shared_ptr<Chain> c;
    if (uint32_t hr = PrepareChain(ctx, chain, channels, rate, c)) return hr;
    uint64_t hr = WithEngine(engine, [&](Engine& e) { return make(e, c); });
    if (hr != kOk && c) ReleaseChain(ctx, *c);
    return hr;
}

// the float takes r7's place, so the callback is in r8
uint64_t CreateSourceVoice(PPCContext& ctx, const Args& a) {
    SourceArgs s{a[1], a[2], a[3], float(a.Float(0)), a[5], a[6], a[7]};
    if (!s.out || !s.format) return kInvalidCall;
    uint32_t channels = R16(s.format + kFormatChannels);
    uint32_t rate = R32(s.format + kFormatRate);
    if (!channels || channels > kMaxChannels || !rate) return kInvalidCall;
    uint32_t effect_rate = rate;
    WithEngine(a[0], [&](Engine& e) {
        const Voice* to = e.master;
        if (s.sends) to = R32(s.sends + kSendsCount) ? FindVoice(R32(R32(s.sends + kSendsList) + kSendVoice)) : nullptr;
        effect_rate = EffectRate(to, rate);
        return kOk;
    });
    return MakeWithChain(ctx, a[0], s.chain, channels, effect_rate, [&](Engine& e, std::shared_ptr<Chain>& c) {
        return MakeSource(e, s, c);
    });
}

uint64_t CreateSubmixVoice(PPCContext& ctx, const Args& a) {
    uint32_t out = a[1];
    uint32_t channels = a[2];
    uint32_t rate = SnapRate(a[3]);
    uint32_t flags = a[4];
    uint32_t stage = a[5];
    uint32_t sends = a[6];
    uint32_t chain = a[7];
    if (!out || !channels || channels > kMaxChannels) return kInvalidCall;
    return MakeWithChain(ctx, a[0], chain, channels, rate, [&](Engine& e, std::shared_ptr<Chain>& c) {
        Voice* v = NewVoice(e, Kind::Submix, channels, rate, flags);
        if (!v) return kOutOfMemory;
        if (!ReadSends(*v, sends, v->sends)) {
            FreeVoice(*v);
            return kInvalidCall;
        }
        v->stage = stage;
        SetChain(*v, c, chain);
        MixSends(*v);
        W32(out, v->object);
        return kOk;
    });
}

uint64_t CreateMasteringVoice(PPCContext& ctx, const Args& a) {
    uint32_t out = a[1];
    uint32_t channels = a[2] ? a[2] : kMasterChannels;
    uint32_t rate = SnapRate(a[3]);
    uint32_t flags = a[4];
    uint32_t device = a[5];
    uint32_t chain = a[6];
    if (!out || device != 0 || channels > kMaxChannels) return kInvalidCall;
    return MakeWithChain(ctx, a[0], chain, channels, rate, [&](Engine& e, std::shared_ptr<Chain>& c) {
        Voice* v = NewVoice(e, Kind::Master, channels, rate, flags);
        if (!v) return kOutOfMemory;
        SetChain(*v, c, chain);
        e.master = v;
        W32(out, v->object);
        return kOk;
    });
}

uint64_t StartEngine(PPCContext&, const Args& a) {
    return WithEngine(a[0], [](Engine& e) {
        e.started = true;
        return kOk;
    });
}

uint64_t StopEngine(PPCContext&, const Args& a) {
    return WithEngine(a[0], [](Engine& e) {
        e.started = false;
        return kOk;
    });
}

uint64_t CommitChanges(PPCContext& ctx, const Args& a) {
    uint32_t opset = a[1];
    auto due_now = [&](const auto& d) { return opset == kCommitAll || d.opset == opset; };
    std::vector<DeferredParameters> parameters;
    uint64_t hr = WithEngine(a[0], [&](Engine& e) {
        std::vector<Deferred> due;
        std::erase_if(e.deferred, [&](Deferred& d) {
            if (!due_now(d)) return false;
            due.push_back(std::move(d));
            return true;
        });
        for (Deferred& d : due)
            if (Voice* v = FindVoice(d.voice)) d.apply(*v);
        std::erase_if(e.deferred_parameters, [&](DeferredParameters& d) {
            if (!due_now(d)) return false;
            parameters.push_back(std::move(d));
            return true;
        });
        return kOk;
    });
    for (const DeferredParameters& d : parameters)
        if (uint32_t xapo = EffectAt(d.voice, d.index)) SetCopiedParameters(ctx, xapo, d.bytes);
    return hr;
}

uint64_t GetPerformanceData(PPCContext&, const Args& a) {
    std::memset(HostPtr(a[1]), 0, kPerformanceBytes);
    return kOk;
}

uint64_t SetDebugConfiguration(PPCContext&, const Args&) { return kOk; }

PPCFunc* const kEngineSlots[] = {
    Slot<QueryInterface>,       Slot<AddRef>,                 Slot<Release>,
    Slot<GetDeviceCount>,       Slot<GetDeviceDetails>,       Slot<Initialize>,
    Slot<RegisterForCallbacks>, Slot<UnregisterForCallbacks>, Slot<CreateSourceVoice>,
    Slot<CreateSubmixVoice>,    Slot<CreateMasteringVoice>,   Slot<StartEngine>,
    Slot<StopEngine>,           Slot<CommitChanges>,          Slot<GetPerformanceData>,
    Slot<SetDebugConfiguration>,
};


// the library's state variable filter, in place over interleaved frames
void RunFilter(const Filter& f, FilterState& st, float* buf, uint32_t channels, uint32_t frames) {
    st.low.resize(channels, 0.0f);
    st.band.resize(channels, 0.0f);
    // top frequency high pass: silence, then a fresh start
    if (f.type == kHighPass && f.frequency >= 1) {
        st = {};
        std::fill_n(buf, size_t(frames) * channels, 0.0f);
        return;
    }
    for (uint32_t s = 0; s < frames; s++) {
        for (uint32_t c = 0; c < channels; c++) {
            float& x = buf[s * channels + c];
            float& low = st.low[c];
            float& band = st.band[c];
            float high = x - low - f.one_over_q * band;
            band += f.frequency * high;
            low += f.frequency * band;
            if (f.type == kLowPass) x = low;
            else if (f.type == kBandPass) x = band;
            else if (f.type == kHighPass) x = high;
            else x = low + high;
        }
    }
}

// only 16 bit sounds of few channels keep full precision
bool Coarse(const Voice& v) {
    uint32_t own = v.kind == Kind::Source && v.sample == Sample::Signed16 ? 2 : 1;
    return kEarly ? own == 1 || v.channels > 1 : v.channels > own;
}

// next(frame) gives the next input frame
template <typename F>
void Resample(Voice& v, double step, uint32_t channels, uint32_t frames, float* out, F next) {
    Line& l = v.line;
    l.from.resize(channels, 0.0f);
    l.to.resize(channels, 0.0f);
    auto advance = [&] {
        for (; l.at >= 1; l.at -= 1) {
            l.from.swap(l.to);
            next(l.to.data());
        }
    };
    if (!std::exchange(l.primed, true)) {
        l.at = 0;
        next(l.to.data());
    }
    bool coarse = Coarse(v);
    for (uint32_t s = 0; s < frames; s++, l.at = coarse ? float(l.at + step) : l.at + step) {
        advance();
        for (uint32_t c = 0; c < channels; c++) out[s * channels + c] = l.from[c] + (l.to[c] - l.from[c]) * float(l.at);
    }
}

Pending Take(Voice& v, std::vector<float> buf, uint32_t rate, bool silent) {
    uint32_t frames = FramesAt(rate);
    bool rests = kEarly && v.kind == Kind::Source && !v.runs;  // its effects ring out, the filter's state stays
    if (v.kind != Kind::Master && (v.flags & kUseFilter) && !rests)
        RunFilter(v.filter, v.filter_state, buf.data(), v.channels, frames);
    return {v.object, v.chain, v.effects, std::move(buf), v.channels, frames, silent};
}

void RunEffects(Pass& pass, Pending& p) {
    if (sound::g_remixing) {
        if (sound::LoadEffects(p.voice, p.buf)) p.channels = uint32_t(p.buf.size() / p.frames);
        return;
    }
    if (!p.chain || p.frames > p.chain->frames) return;
    pass.lock.unlock();
    RunChain(pass.ctx, p);
    sound::SaveEffects(p.voice, p.buf);
    pass.lock.lock();
}

std::string_view NameOf(uint32_t slot) {
    if (slot == kOnStreamEnd) return "OnStreamEnd";
    if (slot == kOnBufferStart) return "OnBufferStart";
    if (slot == kOnBufferEnd) return "OnBufferEnd";
    return "OnLoopEnd";
}

// mid pass, buffers submitted here still play in it
void Tell(Pass& pass, const Voice& v, uint32_t slot, uint32_t arg) {
    uint32_t callback = v.callback;
    if (!callback || sound::g_remixing) return;
    if (slot != kOnVoicePassStart && slot != kOnVoicePassEnd) sound::Told(NameOf(slot), callback, {arg});
    pass.lock.unlock();
    bool within = std::exchange(t_in_pass, t_in_pass || pass.mixing);
    CallGuest(pass.ctx, R32(R32(callback) + slot), {callback, arg});
    t_in_pass = within;
    pass.lock.lock();
}

// a submix's or the master's pass at another rate
void Convert(Voice& v, Pending& p, uint32_t rate) {
    if (v.rate == rate) return;
    uint32_t at = 0;
    std::vector<float> out(size_t(FramesAt(rate)) * p.channels);
    auto next = [&](float* frame) {
        std::copy_n(&p.buf[size_t(std::min(at, p.frames - 1)) * p.channels], p.channels, frame);
        at++;
    };
    Resample(v, float(v.rate) / float(rate), p.channels, FramesAt(rate), out.data(), next);
    for (; v.line.at >= 1 && at < p.frames; v.line.at -= 1) {
        v.line.from.swap(v.line.to);
        next(v.line.to.data());
    }
    p.frames = FramesAt(rate);
    p.buf = std::move(out);
}

// its filter and levels start afresh
void Rest(Send& s) {
    s.state = {};
    s.changed = false;
    if (!kEarly) s.levels.clear();
}

// volumes and matrix of a send make one ramp
void Route(Voice& v, const Pending& p) {
    std::vector<float> filtered;
    uint32_t channels = p.channels;
    if (v.cut) return;
    for (Send& s : v.sends) {
        Voice* to = Destination(v, s);
        if (!to) continue;
        if (p.silent) {
            Rest(s);
            continue;
        }
        uint32_t frames = std::min(p.frames, FramesAt(to->rate));  // as they come, whatever the voice's own rate
        const float* in = p.buf.data();
        if (s.use_filter) {
            filtered = p.buf;
            RunFilter(s.filter_now, s.state, filtered.data(), channels, p.frames);
            in = filtered.data();
        }
        bool uneven = kRampsByFour && channels == 1 && to->channels == 2 && !to->fed;
        to->fed = true;
        std::vector<float> levels = Levels(v, s, *to);
        bool changed = std::exchange(s.changed, false);
        if (s.levels.size() != levels.size()) s.levels = levels;
        // early: only a change right before this pass ramps
        const std::vector<float>& from = kEarly && !changed ? levels : s.levels;
        for (uint32_t k = 0; k < levels.size(); k++) {
            Ramp level = {from[k], levels[k], p.frames, uneven};
            uint32_t c = k % channels;
            uint32_t d = k / channels;
            for (uint32_t f = 0; f < frames; f++) to->mix[f * to->channels + d] += in[f * channels + c] * level.At(f);
        }
        if (!kEarly || changed) s.levels = std::move(levels);
    }
}

// skipped when its effects dropped the voice
void Finish(Pass& pass, Pending p) {
    RunEffects(pass, p);
    Voice* v = FindVoice(p.voice);
    if (!v || v->channel_volumes.size() != p.channels) return;
    if (v->kind == Kind::Submix) Convert(*v, p, OutputRate(*v));
    Route(*v, p);
}

// straight from guest memory, KeepAhead tells a running capture
float SampleAt(const Voice& v, const Buffer& b, uint32_t frame, uint32_t channel) {
    if (Coded(v)) return v.pcm[size_t(frame) * v.channels + channel] / 32768.0f;
    uint32_t at = b.audio + frame * v.block_align + channel * v.sample_bytes;
    switch (v.sample) {
    case Sample::Unsigned8:
        return (int(kernel::R8(at)) - 128) / 128.0f;
    case Sample::Signed16:
        return int16_t(kernel::R16(at)) / 32768.0f;
    case Sample::Signed24:
        return int32_t((uint32_t(kernel::R16(at)) << 16 | uint32_t(kernel::R8(at + 2)) << 8)) / 2147483648.0f;
    case Sample::Signed32:
        return int32_t(kernel::R32(at)) / 2147483648.0f;
    case Sample::Float32:
        return ::GF(at);
    }
    return 0.0f;
}

bool Looping(const Buffer& b) { return b.loops != 0 && b.loop_end > b.loop_begin; }

uint32_t EndOf(const Buffer& b) { return Looping(b) ? b.loop_end : b.play_end; }

uint32_t DecodedFrames(const Voice& v) { return uint32_t(v.pcm.size() / v.channels); }

void DecodePacket(Voice& v, const Buffer& b) {
    uint32_t i = v.packet++;
    uint32_t bytes = v.xma ? kXmaPacketBytes : v.packet_bytes;
    uint32_t packet = b.audio + i * bytes;
    sound::Keep(packet, bytes);
    auto* data = static_cast<const uint8_t*>(HostPtr(packet));
    if (v.xma) {
        v.xma->Packet(data, v.pcm);
        // reserved up front, growing copies inside a pass
        if (i == 0) v.pcm.reserve(v.pcm.size() * b.packets * 2);
        return;
    }
    v.wma->Packet(data, v.pcm);
    size_t samples = R32(b.decoded_bytes + i * 4) / v.sample_bytes;
    if (v.pcm.size() < samples) v.pcm.resize(samples);
}

// the current coded buffer decoded up to frame f; false past its end
bool Decode(Voice& v, const Buffer& b, uint32_t f) {
    while (DecodedFrames(v) <= f + (v.xma ? kXmaLate + kXmaTail : 0)) {
        if (v.packet < b.packets) {
            DecodePacket(v, b);
            continue;
        }
        if (!v.xma || std::exchange(v.unit.finished, true)) return false;
        auto here = std::find_if(v.buffers.begin(), v.buffers.end(), [&](const Buffer& k) { return &k == &b; });
        const Buffer* next = std::next(here) == v.buffers.end() ? nullptr : &*std::next(here);
        if (next) sound::Keep(next->audio, kXmaPacketBytes);
        auto* follows = next ? static_cast<const uint8_t*>(HostPtr(next->audio)) : nullptr;
        v.xma->Finish(follows, next ? next->packets * kXmaPacketBytes : 0, v.pcm);
    }
    return true;
}

bool FrameReady(Voice& v, const Buffer& b, uint32_t f) { return f < EndOf(b) && (!Coded(v) || Decode(v, b, f)); }

void EndBuffer(Pass& pass, Voice& v) {
    Buffer b = v.buffers.front();
    v.buffers.pop_front();
    if (!v.xma) BeginQueue(v);
    Tell(pass, v, kOnBufferEnd, b.context);
    if (!(b.flags & kEndOfStream)) return;
    v.taken = 0;
    v.stream_over = true;
    Tell(pass, v, kOnStreamEnd, 0);
}

// its loop start, or the next buffer
void NextBuffer(Pass& pass, Voice& v) {
    Buffer& b = v.buffers.front();
    if (!Looping(b)) return EndBuffer(pass, v);
    if (b.loops != kLoopInfinite) b.loops--;
    v.position = b.loop_begin;
    Tell(pass, v, kOnLoopEnd, b.context);
}

void Save(Voice& v, const Buffer& b) {
    using Kind = sound::SoundFormat::Kind;
    Kind kind = v.sample == Sample::Float32 ? Kind::Float : Kind::Pcm;
    uint32_t bytes = std::max(b.play_end, b.loop_end) * v.block_align;
    if (Coded(v)) {
        kind = v.xma ? Kind::Xma : Kind::Wma;
        bytes = b.packets * (v.xma ? kXmaPacketBytes : v.packet_bytes);
    }
    sound::SoundFormat format = {kind, v.channels, v.rate, v.sample_bytes * 8, v.wma_format};
    sound::SavePacket(v.object, format, b.audio, bytes, std::exchange(v.fresh, false));
}

void BeginBuffer(Pass& pass, Voice& v, Buffer& b) {
    if (std::exchange(b.started, true)) return;
    Save(v, b);
    Tell(pass, v, kOnBufferStart, b.context);
}

// what the unit did since the last pass, then its next buffer
void WatchUnit(Pass& pass, Voice& v) {
    auto last = std::find_if(v.buffers.rbegin(), v.buffers.rend(), [](const Buffer& b) { return b.started; });
    uint32_t context = last == v.buffers.rend() ? 0 : last->context;
    for (uint32_t loops = std::exchange(v.unit.looped, 0); loops; loops--) Tell(pass, v, kOnLoopEnd, context);
    auto b = Unread(v);
    if (b == v.buffers.end() || b->started) return;
    v.unit.at = b->play_begin;
    v.unit.loops = Looping(*b) ? b->loops : 0;
    BeginBuffer(pass, v, *b);
}

// until the ring is full or the buffer is through
void ReadAhead(Voice& v) {
    Unit& u = v.unit;
    auto b = Unread(v);
    if (b == v.buffers.end() || !b->started) return;
    auto full = [&] {
        size_t copied = std::min(size_t(u.copied) * v.channels, u.ring.size());
        return u.ring.size() - copied + kUnitBlock * v.channels > u.blocks * kUnitBlock;
    };
    while (!b->read) {
        uint32_t end = u.loops ? b->loop_end : b->play_end;
        if (u.at < end && Decode(v, *b, u.at)) {
            if (full()) return;
            Decode(v, *b, u.at + kUnitBlock - 1);
            v.pcm.resize(std::max(v.pcm.size(), size_t(u.at + kXmaLate + kUnitBlock) * v.channels));
            auto block = v.pcm.begin() + ptrdiff_t((u.at + kXmaLate) * v.channels);
            u.ring.insert(u.ring.end(), block, block + ptrdiff_t(kUnitBlock * v.channels));
            audio::AddTail(std::exchange(u.tail, {}), u.ring.end() - ptrdiff_t(kUnitBlock * v.channels));
            u.at += kUnitBlock;
            b->left += kUnitBlock;
        }
        bool over = u.at >= end || !Decode(v, *b, u.at);
        if (u.loops && over && u.at > b->loop_begin) {
            if (u.loops != kLoopInfinite) u.loops--;
            u.looped++;
            u.tail = audio::XmaDecoder::TailAt(v.pcm, u.at, b->loop_begin, v.channels);
            u.at = b->loop_begin;
        } else if (over) {
            if (b->play_end != kToTheEnd && full()) return;  // the library waits until the unit is past a region
            b->read = true;
            ResetDecoder(v);
        }
    }
}

// the source's next input frame, silence once it has no buffers
void NextInput(Pass& pass, Voice& v, float* frame) {
    constexpr uint32_t kMaxTurns = 64;  // loops or buffers that play nothing
    for (uint32_t turns = 0; turns < kMaxTurns && !v.buffers.empty(); turns++) {
        BeginBuffer(pass, v, v.buffers.front());
        if (v.buffers.empty()) break;
        const Buffer& b = v.buffers.front();
        if (FrameReady(v, b, v.position)) {
            for (uint32_t c = 0; c < v.channels; c++) frame[c] = SampleAt(v, b, v.position, c);
            v.position++;
            v.taken++;
            if (!FrameReady(v, b, v.position)) NextBuffer(pass, v);
            return;
        }
        NextBuffer(pass, v);
    }
    std::fill_n(frame, v.channels, 0.0f);
}

// the buffers an XMA voice has played to their end
void EndRead(Pass& pass, Voice& v) {
    while (!v.buffers.empty() && v.buffers.front().read && !v.buffers.front().left) EndBuffer(pass, v);
}

// an XMA source's, silence where the unit has read nothing
void NextRead(Pass& pass, Voice& v, float* frame) {
    std::fill_n(frame, v.channels, 0.0f);
    Unit& u = v.unit;
    if (u.ring.empty()) return;
    for (uint32_t c = 0; c < v.channels; c++) {
        frame[c] = u.ring.front() / 32768.0f;
        u.ring.pop_front();
    }
    v.taken++;
    std::find_if(v.buffers.begin(), v.buffers.end(), [](const Buffer& b) { return b.left != 0; })->left--;
    if (u.copied) u.copied--;
    if (!kEarly || u.ring.empty()) EndRead(pass, v);
}

// single precision, as the library's
double StepOf(const Voice& v) { return float(v.rate) / float(OutputRate(v)) * v.ratio; }

// none ahead at the destination's own rate
uint32_t InputFrames(const Voice& v) {
    double step = StepOf(v);
    uint32_t frames = FramesAt(OutputRate(v));
    if (step == 1) return frames;
    return uint32_t((v.line.primed ? v.line.at : 1) + float(frames * step));
}

// PCM the pass can read, for a running capture
void KeepAhead(const Voice& v) {
    if (!sound::g_on || Coded(v)) return;
    uint32_t left = InputFrames(v) + 1;
    uint32_t from = v.position;
    for (const Buffer& b : v.buffers) {
        if (&b != &v.buffers.front()) from = b.play_begin;
        uint32_t end = std::min(EndOf(b), from + left);
        if (from < end) sound::Keep(b.audio + from * v.block_align, (end - from) * v.block_align);
        // a loop's turn reads from its start on
        uint32_t again = std::min(left, b.play_end - b.loop_begin);
        if (Looping(b)) sound::Keep(b.audio + b.loop_begin * v.block_align, again * v.block_align);
    }
}

// a pass of the source at its destination's rate
void RenderSource(Pass& pass, Voice& v, std::vector<float>& out) {
    double step = StepOf(v);
    uint32_t frames = FramesAt(OutputRate(v));
    KeepAhead(v);
    // early: copied a pass at a time, ends seen only then
    if (kEarly && v.xma && v.unit.copied < InputFrames(v)) {
        EndRead(pass, v);
        uint32_t most = std::max(InputFrames(v), uint32_t(kPassFrames * v.rate * v.max_ratio / kRate) + 1);
        v.unit.copied = std::min(most, uint32_t(v.unit.ring.size() / v.channels));
    }
    uint32_t taken = 0;
    auto next = [&](float* frame) {
        taken++;
        v.xma ? NextRead(pass, v, frame) : NextInput(pass, v, frame);
    };
    if (step == 1) {
        for (uint32_t s = 0; s < frames; s++) next(&out[size_t(s) * v.channels]);
        v.line.from.assign(out.end() - v.channels, out.end());
        v.line.primed = false;
    } else {
        uint32_t ahead = InputFrames(v);
        Resample(v, step, v.channels, frames, out.data(), next);
        // the library loses a frame where its rounding asks for more
        while (v.line.at >= 1 || taken < ahead) {
            v.line.from.swap(v.line.to);
            next(v.line.to.data());
            if (v.line.at >= 1) v.line.at -= 1;
        }
    }
}

uint32_t BytesRequired(const Voice& v) {
    if (v.xma) return 0;
    uint64_t need = InputFrames(v);
    uint64_t have = 0;
    for (const Buffer& b : v.buffers) {
        if (b.loops == kLoopInfinite && Looping(b)) return 0;
        uint32_t from = &b == &v.buffers.front() ? v.position : b.play_begin;
        have += b.play_end - from;
        if (Looping(b)) have += uint64_t(b.loops) * (b.loop_end - b.loop_begin);
    }
    return have >= need ? 0 : uint32_t(need - have) * v.block_align;
}

// by stage, the last made or resent first
std::vector<uint32_t> SubmixOrder(const Engine& e) {
    std::vector<const Voice*> submixes;
    for (auto v = e.order.rbegin(); v != e.order.rend(); ++v)
        if ((*v)->kind == Kind::Submix) submixes.push_back(*v);
    std::stable_sort(submixes.begin(), submixes.end(), [](auto* a, auto* b) { return a->stage < b->stage; });
    std::vector<uint32_t> objects;
    for (const Voice* v : submixes) objects.push_back(v->object);
    return objects;
}

// no input: only its effects run on
bool Rests(Voice& v) {
    v.fresh = true;
    if (!kEarly) v.line = {};
    for (auto* frame : {&v.line.from, &v.line.to}) std::fill(frame->begin(), frame->end(), 0.0f);  // its place stays
    if (v.runs || v.kind != Kind::Source || !kEarly) v.filter_state = {};
    if (v.chain || sound::HasEffects(v.object)) return false;
    for (Send& s : v.sends) Rest(s);
    return true;
}

// what flushed buffers' callbacks submit goes too
void EndFlushed(Pass& pass, Voice& v) {
    auto flushed = [](const Buffer& b) { return b.flushed; };
    bool all = !v.buffers.empty() && (v.buffers.front().flushed || v.buffers.back().flushed) && !v.xma;
    for (;;) {
        // the XMA unit's go last, not in the early library
        auto b = std::find_if(v.buffers.begin(), v.buffers.end(), [](const Buffer& k) { return k.flushed && !k.read; });
        if (kEarly || b == v.buffers.end()) b = std::find_if(v.buffers.begin(), v.buffers.end(), flushed);
        if (b == v.buffers.end()) return;
        bool first = b == v.buffers.begin();
        uint32_t context = b->context;
        if (!first && b->started) {
            v.unit.ring.resize(v.unit.ring.size() - size_t(b->left) * v.channels);
            v.unit.tail.clear();
            ResetDecoder(v);
        }
        v.buffers.erase(b);
        if (first) BeginQueue(v);
        v.fresh |= first;
        size_t queued = v.buffers.size();
        Tell(pass, v, kOnBufferEnd, context);
        for (size_t k = queued; all && k < v.buffers.size(); k++) v.buffers[k].flushed = true;
    }
}

// a stopped one with ringing effects: last callback only
void RunSource(Pass& pass, Voice& v) {
    if (v.runs) Tell(pass, v, kOnVoicePassStart, BytesRequired(v));
    if (v.runs && v.xma) WatchUnit(pass, v);
    bool silent = !v.runs || v.buffers.empty() || (v.xma && v.unit.ring.empty());
    uint32_t rate = OutputRate(v);
    std::vector<float> buf(size_t(FramesAt(rate)) * v.channels, 0.0f);
    if (!silent) RenderSource(pass, v, buf);
    if (v.runs && v.xma) ReadAhead(v);
    if (std::exchange(v.stream_over, false)) {
        v.played = 0;
        if (v.xma) v.taken = 0;  // what followed in this pass does not count
    }
    v.played += std::exchange(v.taken, 0);
    if (v.runs) v.context = v.buffers.empty() || !v.buffers.front().started ? 0 : v.buffers.front().context;
    Tell(pass, v, kOnVoicePassEnd, 0);
    if (silent && Rests(v)) return;
    Finish(pass, Take(v, std::move(buf), rate, silent));
}

// newest sources first; title code may drop voices
void ProcessEngine(Pass& pass, uint32_t engine) {
    Engine* e = FindEngine(engine);
    if (!e) return;
    e->ran = true;
    std::vector<std::shared_ptr<Voice>> sources;
    for (Voice* v : e->order) {
        // what reaches a submix after it ran, from a later stage, is not heard
        std::fill(v->mix.begin(), v->mix.end(), 0.0f);
        v->fed = false;
        v->runs = v->started;
        v->told_ratio = v->ratio;
        v->told_filter = v->filter;
        for (Send& s : v->sends) s.turned = false;
        if (v->kind == Kind::Source) sources.insert(sources.begin(), g_voices[v->object]);
    }
    for (const auto& v : sources) EndFlushed(pass, *v);
    for (const auto& v : sources)
        if ((v->runs || v->tails) && FindVoice(v->object) == v.get()) RunSource(pass, *v);
    e = FindEngine(engine);
    if (!e) return;
    for (uint32_t object : SubmixOrder(*e)) {
        Voice* v = FindVoice(object);
        if (!v || (!v->fed && Rests(*v))) continue;
        sound::SaveSubmix(object, v->channels, v->rate, v->mix);
        Finish(pass, Take(*v, v->mix, v->rate, !v->fed));
    }
    e = FindEngine(engine);
    if (!e) return;
    for (Deferred& d : std::exchange(e->next, {}))
        if (Voice* v = FindVoice(d.voice)) d.apply(*v);
}

// the mastering voice's channel volumes are not applied
void MixMaster(Pass& pass, uint32_t engine, float* out) {
    Engine* e = FindEngine(engine);
    if (!e || !e->master) return;
    Voice& m = *e->master;
    sound::SaveSubmix(m.object, m.channels, m.rate, m.mix);
    Pending p = Take(m, m.mix, m.rate, false);
    RunEffects(pass, p);
    Voice* still = FindVoice(p.voice);
    if (!still || still->channel_volumes.size() != p.channels) return;
    Convert(*still, p, kRate);
    uint32_t channels = std::min(p.channels, kMasterChannels);
    for (uint32_t s = 0; s < kPassFrames; s++)
        for (uint32_t c = 0; c < channels; c++) out[s * kMasterChannels + c] += p.buf[s * p.channels + c];
}

std::vector<uint32_t> StartedEngines() {
    std::vector<uint32_t> list;
    for (auto& [object, e] : g_engines)
        if (e->started) list.push_back(object);
    return list;
}

void Notify(PPCContext& ctx, const std::vector<uint32_t>& callbacks, uint32_t slot) {
    if (sound::g_remixing) return;
    for (uint32_t cb : callbacks) CallGuest(ctx, R32(R32(cb) + slot), {cb});
}

void NotifyEngines(PPCContext& ctx, uint32_t slot) {
    std::lock_guard calling(g_callback_lock);
    std::vector<uint32_t> callbacks;
    {
        std::lock_guard lock(g_lock);
        for (auto& [object, e] : g_engines)
            if (e->started) callbacks.insert(callbacks.end(), e->callbacks.begin(), e->callbacks.end());
    }
    Notify(ctx, callbacks, slot);
}

// voices.txt

std::string_view StateOf(const Voice& v) {
    if (v.kind == Kind::Master) return "master";
    if (v.kind == Kind::Submix) return "submix";
    if (!v.started) return sound::kStopped;
    if (v.buffers.empty()) return "out of buffers";
    return v.volume == 0 ? "plays, silent" : "plays";
}

const char* TypeName(const Voice& v) {
    if (v.xma) return "xma";
    if (v.wma) return "wma";
    switch (v.sample) {
    case Sample::Unsigned8:
        return "8 bit";
    case Sample::Signed16:
        return "16 bit";
    case Sample::Signed24:
        return "24 bit";
    case Sample::Signed32:
        return "32 bit";
    case Sample::Float32:
        return "float";
    }
    return "";
}

void ListSource(const Voice& v) {
    sound::List(", %s channels %u rate %u ratio %g", TypeName(v), v.channels, v.rate, v.ratio);
    if (v.buffers.empty()) return;
    const Buffer& b = v.buffers.front();
    sound::List("\n     buffer %08X, 1 of %u, at sample %u, plays %u to %u", b.audio, uint32_t(v.buffers.size()),
                v.xma ? v.unit.at : v.position, b.play_begin, b.play_end);
    if (Looping(b)) sound::List(" loops %u from %u to %u", b.loops, b.loop_begin, b.loop_end);
}

// the cutoff its frequency stands for at the rate it runs at
void ListFilter(const Filter& f, uint32_t rate) {
    static constexpr const char* kTypes[] = {"low pass", "band pass", "high pass", "notch"};
    double hz = rate / std::numbers::pi * std::asin(std::min(f.frequency / 2.0, 1.0));
    sound::List(" %s %.0f Hz q %g", kTypes[std::min(f.type, 3u)], hz, 1 / f.one_over_q);
}

// where it goes and how loud
void ListSends(Voice& v) {
    for (Send& s : v.sends) {
        const Voice* to = Destination(v, s);
        if (!to) continue;
        sound::List("\n     to %08X", to->object);
        if (s.use_filter) ListFilter(s.filter, to->rate);
        const std::vector<float>& matrix = MatrixOf(s, v.out_channels, to->channels);
        for (uint32_t k = 0; k < matrix.size(); k++) {
            if (matrix[k] == 0) continue;
            sound::List(" %u>%u %.1f", k % v.out_channels, k / v.out_channels, sound::Db(matrix[k]));
        }
    }
}

void ListVoice(Voice& v) {
    if (v.kind == Kind::Source) ListSource(v);
    else sound::List(", stage %u channels %u rate %u", v.stage, v.channels, v.rate);
    sound::List("\n     volume %.1f channels", sound::Db(v.volume));
    for (float volume : v.channel_volumes) sound::List(" %.1f", sound::Db(volume));
    if (v.kind != Kind::Master && (v.flags & kUseFilter)) ListFilter(v.filter, OutputRate(v));
    for (size_t i = 0; v.chain && i < v.chain->effects.size(); i++) {
        bool on = i >= v.effects.size() || v.effects[i];
        sound::List(" effect %08X%s", kernel::R32(v.chain->effects[i].xapo), on ? "" : " off");
    }
    ListSends(v);
}

void ListVoices() {
    for (auto& [object, e] : g_engines) {
        for (Voice* v : e->order) {
            uint32_t buffer = v->buffers.empty() ? 0 : v->buffers.front().audio;
            if (sound::HasNews(v->object, StateOf(*v), buffer)) ListVoice(*v);
        }
    }
}

void MixVoices(PPCContext& ctx, float* out) {
    std::lock_guard idle(g_pass_lock);
    std::unique_lock lock(g_lock);
    Pass pass{ctx, lock};
    sound::BeginFrame();
    std::fill(out, out + kPassFrames * kMasterChannels, 0.0f);
    for (uint32_t engine : StartedEngines()) {
        ProcessEngine(pass, engine);
        MixMaster(pass, engine, out);
    }
    if (sound::AddFrame(out)) ListVoices();
}

// callbacks and effects run without g_lock
void MixPass(PPCContext& ctx, float* out) {
    NotifyEngines(ctx, kOnPassStart);
    MixVoices(ctx, out);
    NotifyEngines(ctx, kOnPassEnd);
}

// a pass at a time into the host's voice, keeping a few queued
void StartMixer() {
    StartHostThread("xaudio2", [](PPCContext& ctx) {
        SetPriority(*Current(), kEnginePriority);
        audio::OpenOutput();
        std::vector<float> pass(size_t(kPassFrames) * kMasterChannels);
        for (;;) {
            audio::WaitForRoom();
            MixPass(ctx, pass.data());
            audio::Submit(pass.data(), kPassFrames);
        }
    });
}

uint64_t Create(PPCContext&, const Args& a) {
    XDK_REQUIRE("xaudio2", XDK_KEY(XAudio2_VoiceDetailsChannels), XDK_KEY(XAudio2_VoiceDetailsRate));
    uint32_t out = a[0];
    uint32_t flags = a[1];
    if (!out || (flags & ~kDebugEngine)) return kInvalidCall;
    std::lock_guard lock(g_lock);
    uint32_t object = NewObject(kEngineSlots);
    if (!object) return kOutOfMemory;
    auto e = std::make_unique<Engine>();
    e->object = object;
    g_engines[object] = std::move(e);
    if (!sound::g_remixing) std::call_once(g_started, StartMixer);
    W32(out, object);
    return kOk;
}

// Capture

constexpr sound::Call kCalls[] = {
    {"Create", Create, 3},
    {"AddRef", AddRef, 1},
    {"Release", Release, 1},
    {"RegisterForCallbacks", RegisterForCallbacks, 2},
    {"UnregisterForCallbacks", UnregisterForCallbacks, 2},
    {"CreateSourceVoice", CreateSourceVoice, 8, true},
    {"CreateSubmixVoice", CreateSubmixVoice, 8},
    {"CreateMasteringVoice", CreateMasteringVoice, 7},
    {"StartEngine", StartEngine, 1},
    {"StopEngine", StopEngine, 1},
    {"CommitChanges", CommitChanges, 2},
    {"SetOutputVoices", SetOutputVoices, 2},
    {"SetEffectChain", SetEffectChain, 2},
    {"EnableEffect", EnableEffect, 3},
    {"DisableEffect", DisableEffect, 3},
    {"SetEffectParameters", SetEffectParameters, 5},
    {"SetFilterParameters", SetFilterParameters, 3},
    {"SetOutputFilterParameters", SetOutputFilterParameters, 4},
    {"SetVolume", SetVolume, 3, true},
    {"SetChannelVolumes", SetChannelVolumes, 4},
    {"SetOutputMatrix", SetOutputMatrix, 6},
    {"DestroyVoice", DestroyVoice, 1},
    {"Start", Start, 3},
    {"Stop", Stop, 3},
    {"SubmitSourceBuffer", SubmitSourceBuffer, 3},
    {"FlushSourceBuffers", FlushSourceBuffers, 1},
    {"Discontinuity", Discontinuity, 1},
    {"ExitLoop", ExitLoop, 2},
    {"SetFrequencyRatio", SetFrequencyRatio, 3, true},
    {"SetSourceSampleRate", SetSourceSampleRate, 2},
    {"SetMusic", SetMusic, 2},
    {"GetVoiceDetails", GetVoiceDetails, 2, false, true},
    {"GetEffectState", GetEffectState, 3, false, true},
    {"GetEffectParameters", GetEffectParameters, 4, false, true},
    {"GetFilterParameters", GetFilterParameters, 2, false, true},
    {"GetOutputFilterParameters", GetOutputFilterParameters, 3, false, true},
    {"GetVolume", GetVolume, 2, false, true},
    {"GetChannelVolumes", GetChannelVolumes, 3, false, true},
    {"GetOutputMatrix", GetOutputMatrix, 5, false, true},
    {"GetState", GetState, 3, false, true},
    {"GetFrequencyRatio", GetFrequencyRatio, 2, false, true},
    {"GetDeviceCount", GetDeviceCount, 2, false, true},
    {"GetDeviceDetails", GetDeviceDetails, 3, false, true},
};

uint64_t Run(sound::Method method, PPCContext& ctx) {
    if (sound::g_on)
        for (const sound::Call& c : kCalls)
            if (c.run == method) return sound::Run(c, ctx);
    return method(ctx, Args{ctx});
}

// empty until the capture's own comes
Engine& PlaceEngine(uint32_t object) {
    std::unique_ptr<Engine>& e = g_engines[object];
    if (!e) e = std::make_unique<Engine>();
    e->object = object;
    return *e;
}

Voice& PlaceVoice(uint32_t object) {
    std::shared_ptr<Voice>& v = g_voices[object];
    if (!v) v = std::make_shared<Voice>();
    v->object = object;
    return *v;
}

void Fields(sound::State& s, FilterState& f) { s(f.low, f.band); }
void Fields(sound::State& s, Line& l) { s(l.from, l.to, l.at, l.primed); }
void Fields(sound::State& s, Unit& u) { s(u.ring, u.blocks, u.at, u.loops, u.looped, u.tail, u.copied); }
void Fields(sound::State& s, Send& o) {
    s(o.voice, o.id, o.use_filter, o.filter, o.filter_now, o.state, o.matrix, o.mixed, o.levels);
    if (s.Reading() && o.voice) PlaceVoice(o.voice);
}
void Fields(sound::State& s, Voice& v) {
    s(v.kind, v.flags, v.channels, v.rate, v.stage, v.volume, v.channel_volumes, v.out_channels, v.filter,
      v.filter_state, v.sends, v.line, v.sample, v.sample_bytes, v.block_align, v.ratio, v.max_ratio, v.started,
      v.tails, v.buffers, v.position, v.played, v.wma_format, v.packet_bytes, v.unit);
}

enum class Coding : uint8_t { None, Xma, Wma };

// changes waiting for CommitChanges are not saved
void StartCapture() {
    std::lock_guard pass(g_pass_lock);
    std::lock_guard lock(g_lock);
    if (!sound::Start()) return;
    for (auto& [object, e] : g_engines) {
        uint32_t none = 0;
        sound::State engine;
        engine(none, e->started);
        sound::SaveVoice(object, engine);
        for (Voice* v : e->order) {
            for (const Buffer& b : v->buffers)
                if (Coded(*v)) sound::Keep(b.audio, b.packets * (v->xma ? kXmaPacketBytes : v->packet_bytes));
            Coding coding = v->xma ? Coding::Xma : v->wma ? Coding::Wma : Coding::None;
            sound::State state;
            state(e->object, coding);
            Fields(state, *v);
            sound::SaveVoice(v->object, state);
            for (const Buffer& b : v->buffers)
                if (b.started) Save(*v, b);
        }
    }
}

void Load(uint32_t object, sound::State& state) {
    uint32_t engine = 0;
    state(engine);
    if (!engine) return state(PlaceEngine(object).started);
    Voice& v = PlaceVoice(object);
    Coding coding = Coding::None;
    state(coding);
    Fields(state, v);
    v.engine = &PlaceEngine(engine);
    v.engine->order.push_back(&v);
    if (v.kind == Kind::Master) v.engine->master = &v;
    if (v.kind != Kind::Source) v.mix.assign(size_t(FramesAt(v.rate)) * v.channels, 0.0f);
    if (coding == Coding::Xma) v.xma = std::make_unique<audio::XmaDecoder>(v.rate, v.channels);
    if (coding == Coding::Wma) v.wma = std::make_unique<audio::WmaDecoder>(v.wma_format);
    for (const Buffer& b : v.buffers)
        if (b.started) Save(v, b);
    auto b = Unread(v);
    if (Coded(v) && b != v.buffers.end() && b->started) Decode(v, *b, v.xma ? v.unit.at : v.position);
}

constexpr sound::Engine kCapture = {kCalls, StartCapture, Load, MixPass};
[[maybe_unused]] const bool g_captured = [] {
    sound::g_engine = &kCapture;
    return true;
}();

}  // namespace

HLE_FUNC(XAudio2Create) { return Run(Create, ctx); }

}  // namespace xaudio2

#endif
