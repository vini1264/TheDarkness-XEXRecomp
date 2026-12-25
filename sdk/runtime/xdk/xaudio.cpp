// XAudio on a host mixer: 256 sample frames at 48 kHz
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "audio/xaudio2.h"
#include "audio/xma_decoder.h"
#include "core/log.h"
#include "cpu/dispatch.h"
#include "kernel/memory.h"
#include "xdk/hle.h"
#include "xdk/layout.h"
#include "xdk/sound_capture.h"

#ifdef SUB_XAudioInitialize

using namespace kernel;

namespace xaudio {

// a running capture keeps the guest memory calls read
using sound::GF;
using sound::R16;
using sound::R32;
using sound::R8;
using sound::W16;
using sound::W32;
using sound::W8;

namespace {

constexpr uint32_t kRate = audio::kOutputRate;
constexpr uint32_t kFrame = sound::kFrame;
constexpr uint32_t kMasterChannels = 6;  // FL FR C LFE BL BR
constexpr uint32_t kMaxChannels = 8;
constexpr uint32_t kHandleBytes = 0x100;
constexpr uint32_t kSourcePartAt = 0x80;
constexpr uint32_t kVtableBytes = 0x80;
constexpr uint32_t kOk = 0;
constexpr uint32_t kFail = 0x80004005;
constexpr uint32_t kNotImplemented = 0x80004001;  // E_NOTIMPL
constexpr uint32_t kFull = 0x8007000E;        // E_OUTOFMEMORY
constexpr uint32_t kUnexpected = 0x8000FFFF;  // E_UNEXPECTED
constexpr uint32_t kInvalidArg = 0x80070057;
constexpr int kEnginePriority = 15;  // the library's own thread sets it
constexpr uint32_t kXmaPacketBytes = audio::XmaDecoder::kPacketBytes;
// XMA unit ring: blocks of 128 samples, read ahead
constexpr uint32_t kUnitBlock = audio::XmaDecoder::kSubframeSamples;
constexpr uint32_t kXmaLate = audio::XmaDecoder::kLate;
constexpr uint32_t kXmaTail = audio::XmaDecoder::kTail;
constexpr uint32_t kUnitBlocks = 31;
constexpr uint32_t kUnitPackets = 2;
constexpr uint32_t kUnitSpare = 16;

// {u8 count, {u8 id, GetSize, Create}[]}; vtable from 8
constexpr uint32_t kTableEntryBytes = 12;
constexpr uint32_t kTableCreate = 0x08;
constexpr uint32_t kInitTable = 0x04;  // in XAudioInitialize's init
constexpr uint32_t kEffectRelease = 0x04;
constexpr uint32_t kEffectInfo = 0x08;
constexpr uint32_t kEffectGetParam = 0x0C;
constexpr uint32_t kEffectSetParam = 0x10;
constexpr uint32_t kEffectProcess = 0x18;
constexpr uint32_t kInfoBytes = 8;
constexpr uint32_t kInfoTail = 2;
// GetInfo's flags; unset: output goes to another buffer
constexpr uint8_t kWorksInPlace = 0x1;
constexpr uint8_t kTakesInput = 0x2;
constexpr uint8_t kGivesOutput = 0x4;
constexpr uint32_t kBufferContext = 0x08;
constexpr uint32_t kBufferRefs = 0x04;
constexpr uint32_t kBufferFormatChannels = 0x0D;
constexpr uint32_t kBufferFormatRate = 0x10;
constexpr uint32_t kBufferChannels = 0x15;
constexpr uint32_t kBufferRate = 0x18;
constexpr uint32_t kBufferSamples = 0x1C;
constexpr uint32_t kBufferHeader = 0x80;

constexpr uint32_t kSourceType = 0x00;
constexpr uint32_t kPcmChannels = 0x04;
constexpr uint32_t kPcmRate = 0x08;
constexpr uint32_t kXmaStreams = 0x04;
constexpr uint32_t kXmaStream = 0x08;
constexpr uint32_t kXmaStreamBytes = 8;
constexpr uint32_t kXmaStreamChannels = 0x04;
constexpr uint32_t kSourceMapEntries = 0x3A;  // the most a channel map of its may have, 6 when zero
constexpr uint32_t kSourcePackets = 0x3B;     // how many it can hold
constexpr uint32_t kSourceMaxPitch = 0x3C;    // octaves, nothing holds a title to it
constexpr uint32_t kSourceEffects = 0x44;
constexpr uint32_t kSourceOutput = 0x48;
// fn({context, packet context, status})
constexpr uint32_t kSourceDone = 0x50;
constexpr uint32_t kSourceLooped = 0x54;
constexpr uint32_t kSourceContext = 0x58;
constexpr uint32_t kTellBytes = 12;
constexpr uint32_t kAborted = 0x80004004;
constexpr uint32_t kTypePcm = 1;
XDK_VALUE kTypePcm8 = XDK_XAudio_SourcePcm8;
XDK_VALUE kTypeFloat = XDK_XAudio_SourceFloat;
XDK_VALUE kTypeXma = XDK_XAudio_SourceXma;
// {u8 type, u8 channels, u32 rate}
constexpr uint32_t kSubmixChannels = 0x01;
constexpr uint32_t kSubmixMapEntries = 0x09;
constexpr uint32_t kSubmixEffects = 0x0C;
constexpr uint32_t kSubmixOutput = 0x10;
constexpr uint32_t kPacketBuffer = 0x00;
constexpr uint32_t kPacketBytes = 0x04;
constexpr uint32_t kPacketLoops = 0x08;
constexpr uint32_t kPacketLoopStart = 0x0C;
constexpr uint32_t kPacketLoopLength = 0x10;
// {start, end in bits, u8 last subframe, u8 first}, 12 bytes
constexpr uint32_t kPacketXmaLoopEnd = 0x10;
constexpr uint32_t kPacketXmaLastSubframe = 0x14;
constexpr uint32_t kPacketXmaFirstSubframe = 0x15;
constexpr uint32_t kPacketContext = 0x54;
constexpr uint32_t kMapEntries = 6;  // the most unless the init says so
XDK_VALUE kStoppedLevelsGlide = XDK_XAudio_StoppedLevelsGlide;
XDK_VALUE kPlaceBeforeStart = XDK_XAudio_PlaceBeforeStart;
constexpr uint32_t kBufferLoopEnd = 0x10;
constexpr uint32_t kBufferPlayBegin = 0x14;
constexpr uint32_t kBufferPlayEnd = 0x18;
constexpr uint32_t kBufferPacketContext = 0x1C;
constexpr uint32_t kLoopForever = 0xFFFFFFFF;
constexpr uint32_t kMaxLoops = 0xFF;
constexpr uint32_t kSubmixStage = 0x0A;
// GetVoiceState
constexpr uint8_t kStateRoom = 0x20;      // it takes another packet
constexpr uint8_t kStatePlaying = 0x01;
constexpr uint8_t kStateStarting = 0x02;  // until its first frame
constexpr uint8_t kStateStopping = 0x04;
constexpr uint8_t kStateLast = 0x08;      // no packets follow the queued ones
constexpr uint8_t kStateDry = 0x10;       // it played all it had
constexpr uint8_t kStateDeferred = 0x40;
constexpr uint32_t kStopNow = 0x1;     // Stop without its fade
constexpr uint32_t kStopFrames = 10;   // a fade halves the volume each frame, the last one ends at zero
constexpr uint32_t kStartDeferred = 0x1;
constexpr uint32_t kSubmitLast = 0x1;

struct Voice;

// a ramp over the rest of the frame
struct Level {
    float now = 1;
    float to = 1;
    uint32_t from = 0;  // the sample it is now at
    float At(uint32_t s) const { return now + (to - now) * (float(s - from) / float(kFrame - from)); }
    void Set(float level, uint32_t s) { *this = {At(s), level, s}; }
    void EndFrame() { *this = {to, to}; }
};

struct MapEntry {
    uint8_t in;
    uint8_t out;
    Level level;
};

struct Output {
    Voice* dest = nullptr;  // null: the master. It has a reference of the output's
    std::vector<MapEntry> map;
};

struct Packet {
    uint32_t buffer = 0;
    uint32_t bytes = 0;
    uint32_t loops = 0;
    uint32_t loop_start = 0;
    uint32_t loop_end = 0;
    uint32_t play_begin = 0;
    uint32_t play_end = 0;
    uint32_t context = 0;
    bool begun = false;  // PCM that plays, XMA the unit has
    bool read = false;   // XMA the unit is through with
};

void FreeAllocator(uint32_t object);

// made by its Create and run by its Process on the mixer thread
struct Effect {
    uint8_t id = 0;
    uint32_t object = 0;  // zero when it could not be made and once released
    uint8_t flags = 0;
    std::atomic<bool> enabled = true;
};

// a voice's effects, each fed by the one before
struct Chain {
    std::deque<Effect> effects;
    uint32_t buffer = 0;  // the voice's frame, a library buffer
    uint32_t tail = 0;    // frames they run on after the voice's input ends
    uint32_t allocator = 0;
    ~Chain() {
        if (buffer) mem::FreeSystem(buffer);
        FreeAllocator(allocator);
    }
};

// two neighbouring samples, kept across packets
struct Line {
    std::vector<float> from;
    std::vector<float> to;
    uint32_t place = 0;  // of 2^32
    uint32_t due = 2;    // samples it takes before it plays on
};

// what an XMA voice reads ahead
struct Unit {
    std::vector<int16_t> ring;    // interleaved, the voice's place in it is its frame
    std::vector<int16_t> buffer;  // the packet being read, decoded as far as it was needed
    uint32_t decoded = 0;         // XMA packets of it
    uint32_t at = 0;              // its next sample to read
    uint32_t loops = 0;
    uint32_t loop_start = 0;
    uint32_t loop_end = 0;
    bool finished = false;  // the packet's late samples are in as well
    std::vector<int16_t> tail;  // of a loop's end, over the next block
    bool sought = false;  // it reads on from a place the title set
    uint32_t place_bit = 0;
    uint32_t place_subframe = 0;
};

// how an XMA voice gets its sound, one way only until a flush
enum class Submitted : uint8_t { Nothing, Packets, Buffers };

struct Voice {
    uint32_t handle = 0;
    uint32_t refs = 1;
    bool source = false;
    uint8_t type = 0;
    uint32_t channels = 1;
    uint32_t rate = kRate;
    float volume = 1;  // as the title set it
    Level level;       // as it plays, moved by the volume and a stop's fade
    float pitch = 0;
    float max_pitch = 0;
    uint64_t step = 0;  // input samples per output sample, of 2^32
    uint32_t at = 0;    // the sample played, for packet callbacks
    std::vector<Output> outputs;
    uint32_t map_entries = kMapEntries;  // the most an output's map may have
    uint32_t stage = 0;      // submixes mix in stage order
    std::vector<float> mix;  // a submix's input since it last ran
    bool started = false;    // it runs, a submix while started voices go to it
    int32_t feeders = 0;     // how many those are
    bool ringing = false;    // on its way to a stop, with its effects running on
    uint32_t left = 0;       // frames they still do
    std::shared_ptr<Chain> chain;  // null without effects
    std::deque<Packet> packets;
    uint32_t frame = 0;   // the next one in the current packet, or in the unit's ring
    uint32_t taken = 0;   // since the packet began or looped
    uint32_t played = 0;  // source frames since the voice was made or flushed
    Line line;
    bool fresh = true;  // its next packet does not follow another
    uint32_t room = 0;      // packets it can hold
    bool playing = false;   // its packets play, a started voice may run on without
    bool starting = false;  // no frame since its Start
    bool pending = false;
    bool ending = false;
    bool dry = false;       // it plays without packets
    uint32_t fade = 0;      // frames left of a stop's fade
    uint32_t done = 0;      // its callbacks and their context
    uint32_t looped = 0;
    uint32_t context = 0;
    std::unique_ptr<audio::XmaDecoder> xma;
    Unit unit;
    Submitted submitted = Submitted::Nothing;
};

struct Callback {
    uint32_t when;  // 0 before the frame mixes, 1 after, never at another
    uint32_t fn;
    uint32_t context;
};

// what a packet's callback tells the title
struct Note {
    uint32_t voice;
    uint32_t fn;
    uint32_t context;
    uint32_t packet;
    uint32_t status;
};

std::recursive_mutex g_lock;
std::unordered_map<uint32_t, std::shared_ptr<Voice>> g_voices;
std::vector<Voice*> g_order;  // they mix in the order they started
Voice* g_master = nullptr;
std::map<uint32_t, Callback> g_callbacks;
uint32_t g_next_callback = 1;
uint32_t g_engine_refs = 0;
uint32_t g_next_effect = 0x80;
std::unordered_map<uint8_t, uint32_t> g_effect_create;
std::mutex g_effect_lock;
std::once_flag g_started;

Voice* Find(uint32_t handle) {
    auto it = g_voices.find(handle);
    if (it == g_voices.end()) it = g_voices.find(handle - kSourcePartAt);
    return it != g_voices.end() ? it->second.get() : nullptr;
}


std::vector<MapEntry> ReadMap(uint32_t map) {
    std::vector<MapEntry> v;
    if (!map) return v;
    uint32_t n = R8(map);
    uint32_t e = R32(map + 4);
    for (uint32_t i = 0; i < n && e; i++) {
        float level = GF(e + i * 8 + 4);
        v.push_back({R8(e + i * 8), R8(e + i * 8 + 1), {level, level}});
    }
    return v;
}

// the library's default channel maps
std::vector<MapEntry> DefaultMap(uint32_t in, uint32_t out) {
    std::vector<MapEntry> map;
    bool even = out == 2 || out == 4 || out == kMasterChannels;
    bool to_backs = in == 4 && out == kMasterChannels;
    if (in == 1 && even) return {{0, 0, {}}, {0, 1, {}}};
    if (in > kMasterChannels || !(in == out || out == 1 || to_backs || (in == 2 && even))) return map;
    for (uint8_t i = 0; i < in; i++) {
        uint8_t to = to_backs && i >= 2 ? i + 2 : i;
        map.push_back({i, out == 1 ? uint8_t(0) : to, {}});
    }
    return map;
}

uint32_t ChannelsOf(const Voice* dest) { return dest ? dest->channels : kMasterChannels; }

// {u8 count, {voice, channel map}[]}; null: the master
std::vector<Output> ReadOutputs(uint32_t output, uint32_t channels) {
    if (!output) return {{nullptr, DefaultMap(channels, kMasterChannels)}};
    std::vector<Output> v;
    uint32_t n = R8(output);
    uint32_t e = R32(output + 4);
    for (uint32_t i = 0; i < n && e; i++) {
        uint32_t handle = R32(e + i * 8);
        uint32_t map = R32(e + i * 8 + 4);
        Voice* to = handle ? Find(handle) : nullptr;
        if (handle && !to) continue;
        if (to == g_master) to = nullptr;
        v.push_back({to, map ? ReadMap(map) : DefaultMap(channels, ChannelsOf(to))});
    }
    return v;
}

using Chains = std::vector<std::shared_ptr<Chain>>;

void Drop(Voice& v, Chains& gone);
void Rest(Voice& v);

void Connect(Voice& v, std::vector<Output> outputs, Chains& gone) {
    for (Output& o : outputs)
        if (o.dest) o.dest->refs++;
    std::swap(v.outputs, outputs);
    for (Output& o : outputs)
        if (o.dest) Drop(*o.dest, gone);
}

// effects of voices gone are released outside g_lock
void Drop(Voice& v, Chains& gone) {
    if (--v.refs) return;
    Rest(v);
    Connect(v, {}, gone);
    if (v.chain) gone.push_back(v.chain);
    if (&v == g_master) g_master = nullptr;
    std::erase(g_order, &v);
    uint32_t h = v.handle;
    g_voices.erase(h);
    if (!sound::g_remixing) mem::FreeSystem(h);
}

// a map larger than the voice was made for leaves it without outputs
uint32_t SetOutputs(Voice& v, uint32_t output, Chains& gone) {
    std::vector<Output> outputs = ReadOutputs(output, v.channels);
    bool fits = std::all_of(outputs.begin(), outputs.end(),
                            [&](const Output& o) { return o.map.size() <= v.map_entries; });
    if (!fits) outputs.clear();
    Connect(v, std::move(outputs), gone);
    return fits ? kOk : kInvalidArg;
}

void PF(uint32_t va, float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    W32(va, v);
}

// Create's allocator: alloc(this, bytes) at 0x14
std::mutex g_block_lock;
std::unordered_map<uint32_t, std::vector<uint32_t>> g_blocks;  // by their allocator

void AllocatorAlloc(PPCContext& ctx, uint8_t*) {
    uint32_t block = mem::AllocSystem(uint32_t(ctx.r[4]), 128);
    std::lock_guard lock(g_block_lock);
    if (block) g_blocks[uint32_t(ctx.r[3])].push_back(block);
    ctx.r[3] = block;
}
void AllocatorNothing(PPCContext& ctx, uint8_t*) { ctx.r[3] = 0; }

uint32_t NewAllocator() {
    static const uint32_t vtable = [] {
        constexpr uint32_t kSlots = 8;
        constexpr uint32_t kAllocSlot = 0x14 / 4;
        uint32_t vt = mem::AllocSystem(kSlots * 4);
        for (uint32_t i = 0; i < kSlots; i++)
            W32(vt + i * 4, dispatch::HostThunk(i == kAllocSlot ? AllocatorAlloc : AllocatorNothing));
        return vt;
    }();
    uint32_t object = mem::AllocSystem(4);
    W32(object, vtable);
    return object;
}

void FreeAllocator(uint32_t object) {
    if (!object) return;
    std::lock_guard lock(g_block_lock);
    for (uint32_t block : g_blocks[object]) mem::FreeSystem(block);
    g_blocks.erase(object);
    mem::FreeSystem(object);
}

uint32_t NewEffectBuffer(uint32_t channels) {
    uint32_t b = mem::AllocSystem(kBufferHeader + kMaxChannels * kFrame * 4, 128);
    std::memset(HostPtr(b), 0, kBufferHeader);
    W32(b + kBufferRefs, 1);
    W8(b + kBufferFormatChannels, uint8_t(channels));
    W32(b + kBufferFormatRate, kRate);
    W8(b + kBufferChannels, uint8_t(channels));
    W32(b + kBufferRate, kRate);
    W32(b + kBufferSamples, b + kBufferHeader);
    return b;
}

// a guest method of an effect's object
uint32_t CallEffect(PPCContext& ctx, uint32_t object, uint32_t slot, std::initializer_list<uint32_t> args) {
    std::vector<uint32_t> list = {object};
    list.insert(list.end(), args);
    return uint32_t(CallGuest(ctx, kernel::R32(kernel::R32(object) + slot), list.data(), list.size()));
}

void MakeEffect(PPCContext& ctx, Chain& c, Effect& e, uint32_t create, uint32_t init) {
    uint32_t out = mem::AllocSystem(kInfoBytes);
    W32(out, 0);
    uint32_t hr = uint32_t(CallGuest(ctx, create, {init, c.allocator, out}));
    uint32_t object = kernel::R32(out);
    if (!hr && object) hr = CallEffect(ctx, object, kEffectInfo, {out});
    e.flags = kernel::R8(out);
    if (!hr) c.tail = std::max<uint32_t>(c.tail, kernel::R16(out + kInfoTail));
    mem::FreeSystem(out);
    if (hr) LOGR("xaudio: effect %u failed to create (%08X), the voice plays without it", kernel::R8(init), hr);
    else e.object = object;
}

uint32_t CreateOf(uint8_t id) {
    std::lock_guard lock(g_lock);
    auto it = g_effect_create.find(id);
    return it != g_effect_create.end() ? it->second : 0;
}

// {u8 count, {u8 effect id, init}*[]}; without g_lock
std::shared_ptr<Chain> MakeChain(PPCContext& ctx, uint32_t chain, uint32_t format_channels) {
    if (!chain || sound::g_remixing) return nullptr;
    uint32_t n = R8(chain);
    uint32_t list = R32(chain + 4);
    if (!n || !list) return nullptr;
    auto c = std::make_shared<Chain>();
    c->buffer = NewEffectBuffer(format_channels);
    c->allocator = NewAllocator();
    for (uint32_t i = 0; i < n; i++) {
        uint32_t init = R32(list + i * 4);
        uint8_t id = R8(init);
        uint32_t create = CreateOf(id);
        Effect& e = c->effects.emplace_back();
        e.id = id;
        if (create) {
            MakeEffect(ctx, *c, e, create, init);
        } else {
            static std::atomic<bool> logged = false;
            if (!logged.exchange(true)) LOGR("xaudio: effect %u is in no table, the voice plays without it", id);
        }
    }
    return c;
}

// a buffer's frame, planar in the guest and interleaved here
void WriteBuffer(uint32_t buffer, const std::vector<float>& samples) {
    uint32_t channels = uint32_t(samples.size() / kFrame);
    W8(buffer + kBufferChannels, uint8_t(channels));
    for (uint32_t c = 0; c < channels; c++)
        for (uint32_t s = 0; s < kFrame; s++)
            PF(buffer + kBufferHeader + (c * kFrame + s) * 4, samples[s * channels + c]);
}

void ReadBuffer(uint32_t buffer, std::vector<float>& samples) {
    uint32_t channels = std::min<uint32_t>(kernel::R8(buffer + kBufferChannels), kMaxChannels);
    samples.resize(size_t(kFrame) * channels);
    for (uint32_t c = 0; c < channels; c++)
        for (uint32_t s = 0; s < kFrame; s++)
            samples[s * channels + c] = ::GF(buffer + kBufferHeader + (c * kFrame + s) * 4);
}

// with g_effect_lock held; may change the channels
void RunChain(PPCContext& ctx, Chain& chain, std::vector<float>& samples) {
    // for effects that don't work in place
    static const uint32_t spare[2] = {NewEffectBuffer(kMasterChannels), NewEffectBuffer(kMasterChannels)};
    uint32_t current = chain.buffer;
    WriteBuffer(current, samples);
    for (Effect& e : chain.effects) {
        if (!e.enabled || !e.object) continue;
        bool reads = (e.flags & (kWorksInPlace | kTakesInput)) != 0;
        bool gives = (e.flags & kGivesOutput) != 0;
        bool moves = gives && (e.flags & kTakesInput);
        if (!reads && !gives) continue;
        uint32_t from = current;
        if (moves) current = spare[current == spare[0]];
        CallEffect(ctx, e.object, kEffectProcess,
                   {reads ? from + kBufferContext : 0, moves || !reads ? current + kBufferContext : 0});
    }
    ReadBuffer(current, samples);
}

void ReleaseChain(PPCContext& ctx, Chain& chain) {
    std::lock_guard lock(g_effect_lock);
    for (Effect& e : chain.effects)
        if (uint32_t object = std::exchange(e.object, 0)) CallEffect(ctx, object, kEffectRelease, {});
}


uint32_t BlockAlign(const Voice& v) {
    if (v.type == kTypePcm8) return v.channels;
    if (v.type == kTypeFloat) return v.channels * 4;
    return v.channels * 2;
}

void Tell(PPCContext& ctx, const Note& n) {
    if (!n.fn || sound::g_remixing) return;
    sound::Told("Packet", n.voice, {n.context, n.packet, n.status});
    uint32_t info = mem::AllocSystem(kTellBytes);
    W32(info, n.context);
    W32(info + 4, n.packet);
    W32(info + 8, n.status);
    CallGuest(ctx, n.fn, {info});
    mem::FreeSystem(info);
}

// mid frame, with g_lock held once
void TellNow(PPCContext& ctx, const Note& n) {
    g_lock.unlock();
    Tell(ctx, n);
    g_lock.lock();
}

// samples the line took past the place it plays
uint32_t Ahead(const Voice& v) { return v.line.due > 2 ? 0 : std::min(v.taken, 2 - v.line.due); }

uint32_t PacketPosition(const Voice& v) { return v.frame - Ahead(v); }
uint32_t StreamPosition(const Voice& v) {
    // an XMA voice with nothing left has played it all
    bool all = v.type == kTypeXma && size_t(v.frame) * v.channels >= v.unit.ring.size();
    return v.played - (all ? 0 : Ahead(v));
}

bool NextPacket(PPCContext& ctx, Voice& v) {
    Packet& p = v.packets.front();
    uint32_t context = p.context;
    v.taken = 0;
    if (p.loops) {
        if (p.loops != kLoopForever) p.loops--;
        v.frame = p.loop_start;
        TellNow(ctx, {v.handle, v.looped, v.context, context, kOk});
        return !v.packets.empty();
    }
    v.packets.pop_front();
    v.frame = v.packets.empty() ? 0 : v.packets.front().play_begin;
    TellNow(ctx, {v.handle, v.done, v.context, context, kOk});
    return !v.packets.empty();
}

// frame f, channel c; PCM or XMA
float SourceSample(Voice& v, uint32_t f, uint32_t c) {
    if (v.type == kTypeXma) return v.unit.ring[size_t(f) * v.channels + c] / 32768.0f;
    const Packet& p = v.packets.front();
    if (v.type == kTypePcm8) return (int(kernel::R8(p.buffer + f * BlockAlign(v) + c)) - 128) / 128.0f;
    if (v.type == kTypeFloat) return ::GF(p.buffer + f * BlockAlign(v) + c * 4);
    return int16_t(kernel::R16(p.buffer + f * BlockAlign(v) + c * 2)) / 32768.0f;
}

// the frames the current PCM packet plays to
uint32_t PacketEnd(Voice& v) {
    const Packet& p = v.packets.front();
    uint32_t end = p.bytes / BlockAlign(v);
    if (p.play_end) end = std::min(end, p.play_end);
    return p.loops && p.loop_end ? std::min(p.loop_end, end) : end;
}

// PCM the voice may read this frame, for a running capture
void KeepAhead(Voice& v, uint32_t samples) {
    if (v.type == kTypeXma || v.packets.empty()) return;
    uint32_t end = std::min(PacketEnd(v), v.frame + samples);
    if (v.frame < end) sound::Keep(v.packets.front().buffer + v.frame * BlockAlign(v), (end - v.frame) * BlockAlign(v));
}

void Save(Voice& v, const Packet& p) {
    using Kind = sound::SoundFormat::Kind;
    Kind kind = Kind::Pcm;
    if (v.type == kTypeXma) kind = Kind::Xma;
    if (v.type == kTypeFloat) kind = Kind::Float;
    uint32_t bits = BlockAlign(v) / v.channels * 8;
    sound::SavePacket(v.handle, {kind, v.channels, v.rate, bits}, p.buffer, p.bytes, std::exchange(v.fresh, false));
}

// later builds ignore a place set before
void BeginPacket(Voice& v) {
    Packet& p = v.packets.front();
    if (std::exchange(p.begun, true)) return;
    if (!kPlaceBeforeStart) v.frame = p.play_begin;
    Save(v, p);
}

// false when none is left to play
bool SampleReady(PPCContext& ctx, Voice& v, uint32_t samples_a_frame) {
    if (v.type == kTypeXma) return v.frame < v.unit.ring.size() / v.channels;
    constexpr uint32_t kMaxTurns = 64;
    for (uint32_t turns = 0; !v.packets.empty() && turns < kMaxTurns; turns++) {
        BeginPacket(v);
        if (v.frame < PacketEnd(v)) return true;
        NextPacket(ctx, v);
        KeepAhead(v, samples_a_frame);
    }
    return false;
}

// the source's next sample into its line; false when it has none now
bool TakeSample(PPCContext& ctx, Voice& v, uint32_t samples_a_frame) {
    if (!SampleReady(ctx, v, samples_a_frame)) return false;
    std::swap(v.line.from, v.line.to);
    v.line.to.resize(v.channels);
    for (uint32_t c = 0; c < v.channels; c++) v.line.to[c] = SourceSample(v, v.frame, c);
    v.frame++;
    v.taken++;
    v.played++;
    return true;
}

// of 2^32; the library plays at whole Hz
uint64_t StepOf(const Voice& v) {
    constexpr uint32_t kMaxRate = kRate * 1024;  // a wild pitch must not stall the mixer
    float rate = float(v.rate) * float(std::exp2(double(v.pitch)));
    uint32_t whole = rate < kMaxRate ? uint32_t(rate) : kMaxRate;
    return uint64_t(double(float(whole) / float(kRate)) * 0x1p32);
}

// channels interleaved; false when cut short
bool RenderSource(PPCContext& ctx, Voice& v, float* out) {
    Line& l = v.line;
    // a loop count set past the loop's end takes it back into the loop
    if (v.type != kTypeXma && v.taken && PacketPosition(v) >= PacketEnd(v)) {
        v.played = StreamPosition(v);
        NextPacket(ctx, v);
        l.due = 2;
    }
    uint32_t samples = l.due + uint32_t((v.step * kFrame) >> 32) + 1;
    KeepAhead(v, samples);
    uint32_t& s = v.at;
    for (s = 0; s < kFrame; s++) {
        for (; l.due; l.due--)
            if (!TakeSample(ctx, v, samples)) break;
        if (l.due) break;
        float t = float(l.place) * 0x1p-32f;
        for (uint32_t c = 0; c < v.channels; c++)
            out[s * v.channels + c] = (l.from[c] + (l.to[c] - l.from[c]) * t) * v.level.At(s);
        uint64_t next = l.place + v.step;
        l.place = uint32_t(next);
        l.due = uint32_t(next >> 32);
    }
    // a packet ends, or loops, in the frame that plays past its last sample
    if (l.due > 1 && !v.packets.empty() && v.type != kTypeXma && v.frame >= PacketEnd(v)) NextPacket(ctx, v);
    return std::exchange(s, 0) == kFrame;
}

// The XMA unit

// by subframe, in the XMA frame at bit
uint32_t XmaSample(const Packet& p, uint32_t bit, uint32_t subframe) {
    sound::Keep(p.buffer, p.bytes);
    uint32_t frame = audio::XmaDecoder::FrameAt(static_cast<const uint8_t*>(HostPtr(p.buffer)), p.bytes, bit);
    return frame * audio::XmaDecoder::kFrameSamples + subframe * audio::XmaDecoder::kSubframeSamples;
}

// false past its end; next may be null
bool Decode(Voice& v, const Packet& p, const Packet* next, uint32_t f) {
    Unit& u = v.unit;
    uint32_t packets = p.bytes / kXmaPacketBytes;
    if (p.play_end && f >= p.play_end) return false;
    while (u.buffer.size() / v.channels <= f + kXmaLate + kXmaTail) {
        if (u.decoded < packets) {
            uint32_t packet = p.buffer + u.decoded++ * kXmaPacketBytes;
            sound::Keep(packet, kXmaPacketBytes);
            v.xma->Packet(static_cast<const uint8_t*>(HostPtr(packet)), u.buffer);
            // reserved up front, growing copies inside a frame
            if (u.decoded == 1) u.buffer.reserve(u.buffer.size() * packets * 2);
            continue;
        }
        if (std::exchange(u.finished, true)) return false;
        if (next) sound::Keep(next->buffer, kXmaPacketBytes);
        auto* follows = next ? static_cast<const uint8_t*>(HostPtr(next->buffer)) : nullptr;
        v.xma->Finish(follows, next ? next->bytes : 0, u.buffer);
    }
    return true;
}

// with the loop where the packet ends
void ReadBlock(Voice& v, std::deque<Packet>::iterator at) {
    Unit& u = v.unit;
    Packet& p = *at;
    const Packet* next = std::next(at) == v.packets.end() ? nullptr : &*std::next(at);
    if (!u.decoded) u.at = p.play_begin;
    if (std::exchange(u.sought, false)) u.at = XmaSample(p, u.place_bit, u.place_subframe);
    if (Decode(v, p, next, u.at)) {
        Decode(v, p, next, u.at + kUnitBlock - 1);
        u.buffer.resize(std::max(u.buffer.size(), size_t(u.at + kXmaLate + kUnitBlock) * v.channels));
        auto block = u.buffer.begin() + ptrdiff_t((u.at + kXmaLate) * v.channels);
        u.ring.insert(u.ring.end(), block, block + ptrdiff_t(kUnitBlock * v.channels));
        audio::AddTail(std::exchange(u.tail, {}), u.ring.end() - ptrdiff_t(kUnitBlock * v.channels));
        u.at += kUnitBlock;
        // the end of a region is seen with the next block there is room for
        if (p.play_end && u.at >= p.play_end && !(u.loops && u.at == u.loop_end)) return;
    }
    bool over = !Decode(v, p, next, u.at);
    if (u.loops && (u.loop_end ? u.at == u.loop_end : over && u.at > u.loop_start)) {
        if (u.loops != kLoopForever) u.loops--;
        u.tail = audio::XmaDecoder::TailAt(u.buffer, u.at, u.loop_start, v.channels);
        u.at = u.loop_start;
    } else if (over) {
        p.read = true;
        u.buffer.clear();
        u.decoded = u.at = 0;
        u.finished = false;
    }
}

// what waits is low: the unit fills its ring
void ReadAhead(Voice& v) {
    Unit& u = v.unit;
    uint32_t block = kUnitBlock / std::min(v.channels, 2u);  // what the voice plays frees whole ones
    uint32_t most = kUnitBlocks * block / kUnitBlock * kUnitBlock;
    uint32_t place = v.frame + v.line.due;  // two past the next sample heard
    uint32_t played = (place - std::min(place, 2u)) / block * block;
    uint32_t low = kFrame * uint32_t(std::ceil(std::exp2(v.max_pitch))) * v.rate / kRate + kUnitSpare;
    if (u.ring.size() / v.channels + 2 > place + low) return;
    for (;;) {
        auto p = std::find_if(v.packets.begin(), v.packets.end(), [](const Packet& k) { return !k.read; });
        if (p == v.packets.end() || !p->begun || u.ring.size() / v.channels + kUnitBlock > played + most) break;
        ReadBlock(v, p);
    }
    // a restart goes back over the samples taken ahead
    uint32_t spent = (v.frame - std::min(v.frame, 2u)) / kUnitBlock * kUnitBlock;
    u.ring.erase(u.ring.begin(), u.ring.begin() + ptrdiff_t(spent * v.channels));
    v.frame -= spent;
}

// the last one only once the voice played it
void GiveBack(PPCContext& ctx, Voice& v, bool last) {
    while (!v.packets.empty() && v.packets.front().read && (last || v.packets.size() > 1)) {
        uint32_t context = v.packets.front().context;
        v.packets.pop_front();
        TellNow(ctx, {v.handle, v.done, v.context, context, kOk});
    }
}

// the unit gets the packets it has room for
void Give(Voice& v) {
    uint32_t held = 0;
    for (Packet& p : v.packets) {
        if (p.read) continue;
        if (held++ == kUnitPackets) break;
        if (std::exchange(p.begun, true)) continue;
        Save(v, p);
        if (!p.loops) continue;
        v.unit.loops = p.loops;
        v.unit.loop_start = p.loop_start;
        v.unit.loop_end = p.loop_end;
    }
}


float* Destination(Voice* dest, std::vector<float>& master, uint32_t& channels) {
    if (!dest) {
        channels = kMasterChannels;
        return master.data();
    }
    channels = dest->channels;
    return dest->mix.data();
}

// map entries past either's channels are dropped
void Route(Voice& v, const std::vector<float>& in, std::vector<float>& master) {
    uint32_t in_channels = uint32_t(in.size() / kFrame);
    for (Output& o : v.outputs) {
        uint32_t channels = 0;
        float* dst = Destination(o.dest, master, channels);
        for (uint32_t c = 0; o.map.empty() && c < std::min(in_channels, channels); c++)
            for (uint32_t s = 0; s < kFrame; s++) dst[s * channels + c] += in[s * in_channels + c];
        for (MapEntry& m : o.map) {
            if (m.in >= in_channels || m.out >= channels) continue;
            for (uint32_t s = 0; s < kFrame; s++)
                dst[s * channels + m.out] += in[s * in_channels + m.in] * m.level.At(s);
            m.level.EndFrame();
        }
    }
}

// effects run outside g_lock, their code takes title locks
struct Rendered {
    uint32_t handle;
    std::shared_ptr<Chain> chain;
    std::vector<float> samples;
};

uint32_t TailOf(const Voice& v) { return v.chain ? v.chain->tail : 0; }

// frames a voice runs on once it stops
uint32_t StopFrames(const Voice& v) { return v.source ? std::max(kStopFrames, TailOf(v)) : TailOf(v); }

// a voice starts, and with it what it goes to
void Wake(Voice& v) {
    v.ringing = false;
    if (std::exchange(v.started, true)) return;
    std::erase(g_order, &v);
    g_order.push_back(&v);
    for (Output& o : v.outputs) {
        if (!o.dest) continue;
        o.dest->feeders++;
        Wake(*o.dest);
    }
}

void Ring(Voice& v) {
    if (!v.started) return;
    v.ringing = true;
    v.left = StopFrames(v);
}

// a voice stops, a submix it was the last one of rings out
void Rest(Voice& v) {
    v.ringing = false;
    if (!std::exchange(v.started, false)) return;
    for (Output& o : v.outputs)
        if (o.dest && !--o.dest->feeders) Ring(*o.dest);
}

// its packets stop, the voice may run on
void Pause(Voice& v) {
    v.playing = v.starting = v.pending = v.dry = false;
    v.fade = 0;
}

void Halt(Voice& v) {
    Rest(v);
    Pause(v);
}

// frames a stopping voice still runs; false: stopped
bool Goes(Voice& v) {
    if (v.ringing && !v.left) {
        Rest(v);
        std::fill(v.mix.begin(), v.mix.end(), 0.0f);  // what reaches a submix in the frame it stops is not heard
    }
    if (v.ringing) v.left--;
    return v.started;
}

// the source's frame of its packets, silence where they run out
void PlayPackets(PPCContext& ctx, Voice& v, float* out) {
    if (!v.playing || v.dry) return;
    if (std::exchange(v.starting, false)) {
        v.level.EndFrame();  // it plays at its volume from the first frame
        uint32_t ahead = Ahead(v);
        v.frame -= ahead;
        v.played -= ahead;
        v.taken = 0;
        v.line = {};
    }
    bool last = v.fade == 1;
    if (v.fade) v.level.to = --v.fade ? v.level.to / 2 : 0;
    bool whole = RenderSource(ctx, v, out);
    v.level.EndFrame();
    bool xma = v.type == kTypeXma;
    if (xma) {
        GiveBack(ctx, v, false);
        Give(v);
    }
    bool dry = !whole && std::all_of(v.packets.begin(), v.packets.end(), [](const Packet& p) { return p.read; });
    if (dry) v.fresh = true;
    if (last || (dry && (v.ending || v.fade))) Pause(v);
    else v.dry = dry;
    if (!xma) return;
    if (!v.playing || v.dry) GiveBack(ctx, v, true);
    ReadAhead(v);
}

std::vector<Rendered> RenderSources(PPCContext& ctx) {
    std::vector<Rendered> list;
    std::lock_guard lock(g_lock);
    sound::BeginFrame();
    // a callback may make voices and release them
    std::vector<std::shared_ptr<Voice>> sources;
    for (Voice* v : g_order)
        if (v->source) sources.push_back(g_voices[v->handle]);
    for (const auto& v : sources) {
        if (!Goes(*v) && !sound::HasEffects(v->handle)) continue;
        list.push_back({v->handle, v->chain, std::vector<float>(size_t(kFrame) * v->channels, 0.0f)});
        PlayPackets(ctx, *v, list.back().samples.data());
        if (v->started && !v->playing && !v->ringing) Ring(*v);
    }
    return list;
}

void RunEffects(PPCContext& ctx, Rendered& r) {
    sound::LoadEffects(r.handle, r.samples);
    if (!r.chain) return;
    std::lock_guard lock(g_effect_lock);
    RunChain(ctx, *r.chain, r.samples);
    sound::SaveEffects(r.handle, r.samples);
}

// the submixes by stage, the ones of a stage together
std::map<uint32_t, std::vector<uint32_t>> Stages() {
    std::lock_guard lock(g_lock);
    std::map<uint32_t, std::vector<uint32_t>> stages;
    for (Voice* v : g_order)
        if (!v->source) stages[v->stage].push_back(v->handle);
    return stages;
}

// sends to its own or an earlier stage wait a frame
std::vector<Rendered> TakeStage(const std::vector<uint32_t>& submixes) {
    std::lock_guard lock(g_lock);
    std::vector<Rendered> list;
    for (uint32_t handle : submixes) {
        Voice* v = Find(handle);
        if (!v || !(Goes(*v) || sound::HasEffects(handle))) continue;
        list.push_back({handle, v->chain, v->mix});
        for (float& x : list.back().samples) x *= v->volume;
        sound::SaveSubmix(handle, v->channels, kRate, list.back().samples);
        std::fill(v->mix.begin(), v->mix.end(), 0.0f);
    }
    return list;
}

// voices.txt

bool Silent(const Voice& v) {
    if (v.level.to == 0) return true;
    for (const Output& o : v.outputs)
        for (const MapEntry& m : o.map)
            if (m.level.to != 0) return false;
    return true;
}

std::string_view StateOf(const Voice& v) {
    if (&v == g_master) return "master";
    if (!v.source) return "submix";
    if (v.pending) return "waits for XAudioStartDeferredVoices";
    if (!v.started) return sound::kStopped;
    if (v.ringing) return "fades out";
    if (v.packets.empty()) return "out of packets";
    return Silent(v) ? "plays, silent" : "plays";
}

const char* TypeName(const Voice& v) {
    if (v.type == kTypeXma) return "xma";
    if (v.type == kTypePcm8) return "8 bit";
    return v.type == kTypeFloat ? "float" : "16 bit";
}

void ListSource(const Voice& v) {
    double heard = double(v.step) * 0x1p-32 * kRate;
    sound::List(", %s channels %u rate %u pitch %g octaves heard at %.0f Hz", TypeName(v), v.channels, v.rate, v.pitch,
                heard);
    if (v.packets.empty()) return;
    const Packet& p = v.packets.front();
    sound::List("\n     packet %08X bytes %u, 1 of %u, at sample %u", p.buffer, p.bytes, uint32_t(v.packets.size()),
                PacketPosition(v));
    if (p.play_begin || p.play_end) sound::List(" plays %u to %u", p.play_begin, p.play_end);
    if (p.loops) sound::List(" loops %d from %u to %u", int32_t(p.loops), p.loop_start, p.loop_end);
}

// where it goes and how loud
void ListOutputs(const Voice& v) {
    for (const Output& o : v.outputs) {
        if (o.dest) sound::List("\n     to %08X", o.dest->handle);
        else sound::List("\n     to the master");
        for (const MapEntry& m : o.map) sound::List(" %u>%u %.1f", m.in, m.out, sound::Db(m.level.to));
    }
}

void ListVoice(const Voice& v) {
    if (v.source) ListSource(v);
    else if (&v != g_master) sound::List(", stage %u channels %u", v.stage, v.channels);
    sound::List("\n     volume %.1f", sound::Db(v.volume));
    if (v.chain)
        for (const Effect& e : v.chain->effects)
            sound::List(" effect %u %08X%s", e.id, e.object ? kernel::R32(e.object) : 0, e.enabled ? "" : " off");
    ListOutputs(v);
}

void ListVoices() {
    auto list = [](const Voice& v) {
        uint32_t packet = v.packets.empty() ? 0 : v.packets.front().buffer;
        if (sound::HasNews(v.handle, StateOf(v), packet)) ListVoice(v);
    };
    for (const Voice* v : g_order) list(*v);
    if (g_master) list(*g_master);
}

// a frame of the whole graph into the 5.1 master
void MixFrame(PPCContext& ctx, float* out) {
    std::vector<float> master(size_t(kFrame) * kMasterChannels, 0.0f);
    auto finish = [&](std::vector<Rendered> list) {
        for (Rendered& r : list) RunEffects(ctx, r);
        std::lock_guard lock(g_lock);
        for (const Rendered& r : list)
            if (Voice* v = Find(r.handle)) Route(*v, r.samples, master);
    };
    finish(RenderSources(ctx));
    for (const auto& [stage, submixes] : Stages()) finish(TakeStage(submixes));
    std::lock_guard lock(g_lock);
    if (g_master)
        for (float& x : master) x *= g_master->volume;
    std::copy(master.begin(), master.end(), out);
    if (sound::AddFrame(out)) ListVoices();
}

void RunCallbacks(PPCContext& ctx, uint32_t when) {
    std::vector<Callback> list;
    {
        std::lock_guard lock(g_lock);
        for (auto& [h, c] : g_callbacks)
            if (c.when == when) list.push_back(c);
    }
    for (const Callback& c : list) CallGuest(ctx, c.fn, {c.context});
}

// a few frames stay queued in the host's voice
void StartMixer() {
    StartHostThread("xaudio", [](PPCContext& ctx) {
        SetPriority(*Current(), kEnginePriority);
        audio::OpenOutput();
        static_assert(kMasterChannels == audio::kChannels);
        std::vector<float> frame(size_t(kFrame) * kMasterChannels);
        for (;;) {
            audio::WaitForRoom();
            RunCallbacks(ctx, 0);
            MixFrame(ctx, frame.data());
            RunCallbacks(ctx, 1);
            audio::Submit(frame.data(), kFrame);
        }
    });
}

uint32_t XmaChannels(uint32_t init) {
    uint32_t streams = R8(init + kXmaStreams);
    uint32_t total = 0;
    for (uint32_t i = 0; i < streams; i++) {
        uint32_t channels = R8(init + kXmaStream + i * kXmaStreamBytes + kXmaStreamChannels);
        if (channels == 1 && i + 1 < streams) LOGR("xaudio: XMA voice with a mono stream before its last one");
        total += channels;
    }
    return total;
}

// a source's format, which its init starts with
uint32_t ReadFormat(Voice& v, uint32_t format) {
    uint8_t type = R8(format + kSourceType);
    bool xma = type == kTypeXma;
    if (!xma && type != kTypePcm && type != kTypePcm8 && type != kTypeFloat) {
        LOGE("xaudio: source voice type %u not understood", type);
        return kInvalidArg;
    }
    uint32_t channels = xma ? XmaChannels(format) : R8(format + kPcmChannels);
    uint32_t rate = R32(format + (xma ? kXmaStream : kPcmRate));
    if (!channels || channels > kMaxChannels || !rate) return kInvalidArg;
    v.type = type;
    v.channels = channels;
    v.rate = rate;
    v.step = StepOf(v);
    v.xma = xma ? std::make_unique<audio::XmaDecoder>(rate, channels) : nullptr;
    return kOk;
}

template <typename F>
uint64_t WithVoice(uint32_t handle, F f) {
    std::lock_guard lock(g_lock);
    Voice* v = Find(handle);
    return v ? f(*v) : kInvalidArg;
}


// new ones numbered from 0x80
void AddTable(uint32_t table, bool number) {
    uint32_t n = R8(table);
    uint32_t e = R32(table + 4);
    for (uint32_t i = 0; i < n && e; i++, e += kTableEntryBytes) {
        if (number) W8(e, uint8_t(g_next_effect++));
        g_effect_create[number ? kernel::R8(e) : R8(e)] = R32(e + kTableCreate);
    }
}

#if HAS_XAudio_Engine
void EngineRegisterEffects(PPCContext& ctx, uint8_t*);
void EngineOther(PPCContext& ctx, uint8_t*) { ctx.r[3] = kFail; }

// for titles that inline XAudioRegisterEffects
void MakeEngine() {
    constexpr uint32_t kEngineBytes = 0x80;
    constexpr uint32_t kEffectsAt = 0x3C;
    constexpr uint32_t kIntoObject = 8;
    constexpr uint32_t kRegisterSlot = 0x1C;
    uint32_t engine = mem::AllocSystem(kEngineBytes + kIntoObject + kVtableBytes);
    uint32_t effects = engine + kEngineBytes;
    uint32_t vtable = effects + kIntoObject;
    for (uint32_t slot = 0; slot < kVtableBytes; slot += 4)
        W32(vtable + slot, dispatch::HostThunk(slot == kRegisterSlot ? EngineRegisterEffects : EngineOther));
    W32(engine, vtable);
    W32(effects, vtable);
    W32(engine + kEffectsAt, effects + kIntoObject);
    W32(SYM(XAudio_Engine), engine);
}
#endif

// (init, flags): init names the effect table
uint64_t Initialize(PPCContext&, const Args& a) {
    std::lock_guard lock(g_lock);
    if (!g_engine_refs++ && a[0]) {
        if (uint32_t table = R32(a[0] + kInitTable)) AddTable(table, false);
#if HAS_XAudio_Engine
        if (!sound::g_remixing) MakeEngine();
#endif
    }
    if (!sound::g_remixing) std::call_once(g_started, StartMixer);
    return kOk;
}

uint64_t ShutDown(PPCContext&, const Args&) {
    std::lock_guard lock(g_lock);
    if (g_engine_refs) g_engine_refs--;
    return kOk;
}

uint32_t NewHandle();

uint64_t GetMasteringVoice(PPCContext&, const Args& a) {
    std::lock_guard lock(g_lock);
    if (!g_engine_refs) return kFail;
    if (!g_master) {
        auto v = std::make_unique<Voice>();
        v->channels = kMasterChannels;
        v->handle = NewHandle();
        if (!v->handle) return kFail;
        g_master = v.get();
        g_voices[v->handle] = std::move(v);
    }
    W32(a[0], g_master->handle);
    return kOk;
}

void Begin(Voice& v) {
    Wake(v);
    v.pending = false;
    if (v.playing && !v.fade) return;
    v.fade = 0;
    v.playing = v.starting = true;
    v.level.Set(v.volume, v.at);
}

uint64_t StartDeferredVoices(PPCContext&, const Args&) {
    std::lock_guard lock(g_lock);
    std::vector<Voice*> voices = g_order;
    for (Voice* v : voices)
        if (v->pending) Begin(*v);
    return kOk;
}

uint64_t RegisterRenderCallback(PPCContext&, const Args& a) {
    std::lock_guard lock(g_lock);
    uint32_t h = g_next_callback++;
    g_callbacks[h] = {a[0], a[1], a[2]};
    if (a[3]) W32(a[3], h);
    return kOk;
}

uint64_t UnregisterRenderCallback(PPCContext&, const Args& a) {
    std::lock_guard lock(g_lock);
    g_callbacks.erase(a[0]);
    return kOk;
}

// (effect table, the ids written to it)
uint64_t RegisterEffects(PPCContext&, const Args& a) {
    std::lock_guard lock(g_lock);
    AddTable(a[0], true);
    return kOk;
}

#if HAS_XAudio_Engine
// (object, effect table)
void EngineRegisterEffects(PPCContext& ctx, uint8_t*) {
    std::lock_guard lock(g_lock);
    AddTable(uint32_t(ctx.r[4]), true);
    ctx.r[3] = kOk;
}
#endif

uint64_t UnregisterEffects(PPCContext&, const Args&) { return kOk; }


// a new voice's, as its init gives them
uint32_t FirstOutputs(Voice& v, uint32_t map_entries, uint32_t output) {
    std::lock_guard lock(g_lock);
    if (map_entries) v.map_entries = map_entries;
    Chains none;
    return SetOutputs(v, output, none);
}

uint32_t CreateSource(PPCContext& ctx, uint32_t init, uint32_t voice_out) {
    auto v = std::make_unique<Voice>();
    v->source = true;
    if (uint32_t hr = ReadFormat(*v, init)) return hr;
    if (uint32_t hr = FirstOutputs(*v, R8(init + kSourceMapEntries), R32(init + kSourceOutput))) return hr;
    v->chain = MakeChain(ctx, R32(init + kSourceEffects), kMasterChannels);
    v->room = R8(init + kSourcePackets);
    v->max_pitch = GF(init + kSourceMaxPitch);
    v->done = R32(init + kSourceDone);
    v->looped = R32(init + kSourceLooped);
    v->context = R32(init + kSourceContext);
    std::lock_guard lock(g_lock);
    uint32_t h = NewHandle();
    if (!h) return kFail;
    v->handle = h;
    g_order.push_back(v.get());
    g_voices[h] = std::move(v);
    W32(voice_out, h);
    return kOk;
}

uint64_t CreateSourceVoice(PPCContext& ctx, const Args& a) { return CreateSource(ctx, a[0], a[1]); }
// (init, 0, voice out): body of CreateSourceVoice
uint64_t CreateSourceVoiceInner(PPCContext& ctx, const Args& a) { return CreateSource(ctx, a[0], a[2]); }

uint32_t CreateSubmix(PPCContext& ctx, uint32_t init, uint32_t voice_out) {
    auto v = std::make_unique<Voice>();
    v->channels = std::clamp<uint32_t>(R8(init + kSubmixChannels), 1, kMaxChannels);
    v->stage = R8(init + kSubmixStage);
    v->mix.assign(size_t(kFrame) * v->channels, 0.0f);
    if (uint32_t hr = FirstOutputs(*v, R8(init + kSubmixMapEntries), R32(init + kSubmixOutput))) return hr;
    v->chain = MakeChain(ctx, R32(init + kSubmixEffects), v->channels);
    std::lock_guard lock(g_lock);
    uint32_t h = NewHandle();
    if (!h) return kFail;
    v->handle = h;
    g_order.push_back(v.get());
    g_voices[h] = std::move(v);
    W32(voice_out, h);
    return kOk;
}

uint64_t CreateSubmixVoice(PPCContext& ctx, const Args& a) { return CreateSubmix(ctx, a[0], a[1]); }
// (init, 0, voice out): body of CreateSubmixVoice
uint64_t CreateSubmixVoiceInner(PPCContext& ctx, const Args& a) { return CreateSubmix(ctx, a[0], a[2]); }

uint64_t AddRef(PPCContext&, const Args& a) {
    std::lock_guard lock(g_lock);
    Voice* v = Find(a[0]);
    return v ? ++v->refs : 0;
}

// stops the voice; callbacks run in the caller
uint64_t FlushPackets(PPCContext& ctx, const Args& a) {
    WithVoice(a[0], [](Voice& v) {
        if (!v.packets.empty()) v.frame = 0;
        Halt(v);
        return kOk;
    });
    Note note = {};
    auto drop = [&](Voice& v) {
        if (v.packets.empty()) return kFail;
        note = {v.handle, v.done, v.context, v.packets.front().context, kAborted};
        v.packets.pop_front();
        return kOk;
    };
    while (WithVoice(a[0], drop) == kOk) Tell(ctx, note);
    return WithVoice(a[0], [](Voice& v) {
        v.ending = false;
        v.fresh = true;
        v.taken = v.played = 0;
        v.line = {};
        v.unit = {};
        if (v.xma) v.xma->Restart();
        v.submitted = Submitted::Nothing;
        return kOk;
    });
}

uint64_t Release(PPCContext& ctx, const Args& a) {
    uint64_t left = WithVoice(a[0], [](Voice& v) { return v.refs - 1; });
    if (left == kInvalidArg) return 0;
    if (!left) FlushPackets(ctx, a);
    Chains gone;
    WithVoice(a[0], [&](Voice& v) {
        Drop(v, gone);
        return kOk;
    });
    for (const auto& chain : gone) ReleaseChain(ctx, *chain);
    return left;
}

// the effects of the voice, null without any or when index is past them
std::shared_ptr<Chain> ChainOf(uint32_t handle, uint32_t index) {
    std::lock_guard lock(g_lock);
    Voice* v = Find(handle);
    return v && v->chain && index < v->chain->effects.size() ? v->chain : nullptr;
}

// (voice, u8 effect, u8 state out)
uint64_t GetEffectState(PPCContext&, const Args& a) {
    uint32_t index = uint8_t(a[1]);
    std::shared_ptr<Chain> chain = ChainOf(a[0], index);
    if (!chain) return kInvalidArg;
    W8(a[2], chain->effects[index].enabled);
    return kOk;
}

// (voice, u8 effect, u8 state): bit 0 clear bypasses it
uint64_t SetEffectState(PPCContext&, const Args& a) {
    uint32_t index = uint8_t(a[1]);
    std::shared_ptr<Chain> chain = ChainOf(a[0], index);
    if (!chain) return kInvalidArg;
    chain->effects[index].enabled = a[2] & 1;
    return kOk;
}

// (voice, u8 effect, param, type, value)
uint64_t EffectParam(PPCContext& ctx, const Args& a, uint32_t slot) {
    uint32_t index = uint8_t(a[1]);
    std::shared_ptr<Chain> chain = ChainOf(a[0], index);
    if (!chain) return kInvalidArg;
    std::lock_guard lock(g_effect_lock);
    Effect& e = chain->effects[index];
    return e.object ? CallEffect(ctx, e.object, slot, {a[2], a[3], a[4]}) : kOk;
}

uint64_t GetEffectParam(PPCContext& ctx, const Args& a) { return EffectParam(ctx, a, kEffectGetParam); }
uint64_t SetEffectParam(PPCContext& ctx, const Args& a) {
    constexpr uint32_t kData = 3;  // a type whose value points at {data, bytes}, the others' at a word
    uint32_t value = a[4];
    sound::ReadWords(value, a[3] == kData ? 8 : 4);
    if (sound::g_on && a[3] == kData) sound::ReadWords(kernel::R32(value), kernel::R32(value + 4));
    return EffectParam(ctx, a, kEffectSetParam);
}

uint64_t SetVoiceOutput(PPCContext& ctx, const Args& a) {
    uint32_t output = a[1];
    Chains gone;
    uint64_t hr = WithVoice(a[0], [&](Voice& v) { return SetOutputs(v, output, gone); });
    for (const auto& chain : gone) ReleaseChain(ctx, *chain);
    return hr;
}

// {u8 count, {u8 map entry, f32 volume}[]}, playing ones glide
uint32_t SetLevels(Output& o, uint32_t levels, bool glide) {
    uint32_t n = R8(levels);
    uint32_t e = R32(levels + 4);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t entry = R8(e + i * 8);
        if (entry >= o.map.size()) return kInvalidArg;
        Level& level = o.map[entry].level;
        level.to = GF(e + i * 8 + 4);
        if (!glide) level.EndFrame();
    }
    return kOk;
}

// (voice, {u8 count, entries of {u8 output, levels}})
uint64_t SetVoiceOutputVolume(PPCContext&, const Args& a) {
    uint32_t list = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        uint32_t n = R8(list);
        uint32_t e = R32(list + 4);
        uint32_t hr = kOk;
        for (uint32_t i = 0; i < n && hr == kOk; i++) {
            uint32_t out = R8(e + i * 8);
            if (out >= v.outputs.size()) return kInvalidArg;
            hr = SetLevels(v.outputs[out], R32(e + i * 8 + 4), kStoppedLevelsGlide || v.started);
        }
        return hr;
    });
}

// (voice, u8 state out)
uint64_t GetVoiceState(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        uint8_t state = 0;
        if (v.started || v.playing) state |= kStatePlaying;
        if (v.starting) state |= kStateStarting;
        if (v.ringing || v.fade) state |= kStateStopping;
        if (v.ending) state |= kStateLast;
        if (v.dry) state |= kStateDry;
        if (v.source && (v.packets.size() < v.room || !v.room)) state |= kStateRoom;
        if (v.pending) state |= kStateDeferred;
        W8(out, state);
        return kOk;
    });
}

uint64_t GetFormat(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        W8(out, v.type);
        W8(out + 1, uint8_t(v.channels));
        W16(out + 2, 0);
        W32(out + 4, v.rate);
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

uint64_t SetVolume(PPCContext&, const Args& a) {
    float volume = float(a.Float(0));
    return WithVoice(a[0], [&](Voice& v) {
        v.volume = volume;
        v.level.Set(volume, v.at);
        return kOk;
    });
}

// (voice, flags): fades out, the position stays
uint64_t Stop(PPCContext&, const Args& a) {
    uint32_t flags = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        if (std::exchange(v.pending, false)) return kOk;
        if ((flags & kStopNow) || v.starting || v.dry) Pause(v);
        else if (v.playing && !v.fade) v.fade = kStopFrames;
        if (v.playing) Ring(v);
        else Rest(v);
        return kOk;
    });
}

// Source voices

// (voice, flags): playing ones stay as they are
uint64_t Start(PPCContext&, const Args& a) {
    uint32_t flags = a[1];
#ifndef SUB_XAudioStartDeferredVoices
    flags &= ~kStartDeferred;
#endif
    return WithVoice(a[0], [&](Voice& v) {
        if (!(flags & kStartDeferred)) Begin(v);
        else if (v.started) return kUnexpected;
        else if (!std::exchange(v.pending, true)) {
            // they start in the order they were asked to
            std::erase(g_order, &v);
            g_order.push_back(&v);
        }
        return kOk;
    });
}

uint64_t Discontinuity(PPCContext&, const Args& a) {
    return WithVoice(a[0], [](Voice& v) {
        if (!v.packets.empty()) v.ending = true;
        return kOk;
    });
}

uint32_t QueuePacket(Voice& v, const Packet& k, Submitted way, uint32_t flags) {
    bool xma = v.type == kTypeXma;
    if (!k.buffer || !k.bytes) return kInvalidArg;
    if (v.packets.size() >= v.room) return kFull;
    if (xma && v.submitted == Submitted::Nothing) v.submitted = way;
    if (xma && v.submitted != way) return kNotImplemented;
    if (v.packets.empty() && !xma && way == Submitted::Buffers) v.frame = k.play_begin;
    v.packets.push_back(k);
    v.dry = false;
    v.ending = (flags & kSubmitLast) != 0;
    return kOk;
}

// the first stream's; no end: the whole buffer
void ReadXmaLoop(Packet& k, uint32_t p) {
    uint32_t end = R32(p + kPacketXmaLoopEnd);
    if (!end || !k.buffer) return;
    k.loop_start = XmaSample(k, R32(p + kPacketLoopStart), R8(p + kPacketXmaFirstSubframe));
    k.loop_end = XmaSample(k, end, R8(p + kPacketXmaLastSubframe) + 1);
}

uint64_t SubmitPacket(PPCContext&, const Args& a) {
    uint32_t p = a[1];
    uint32_t flags = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        Packet k;
        k.buffer = R32(p + kPacketBuffer);
        k.bytes = R32(p + kPacketBytes);
        k.loops = R32(p + kPacketLoops);
        if (k.loops > kMaxLoops) k.loops = kLoopForever;
        if (v.type == kTypeXma) {
            if (k.loops) ReadXmaLoop(k, p);
        } else {
            k.loop_start = R32(p + kPacketLoopStart) / BlockAlign(v);
            uint32_t length = R32(p + kPacketLoopLength) / BlockAlign(v);
            k.loop_end = length ? k.loop_start + length : 0;
        }
        k.context = R32(p + kPacketContext);
        return QueuePacket(v, k, Submitted::Packets, flags);
    });
}

uint64_t SubmitBuffer(PPCContext&, const Args& a) {
    uint32_t p = a[1];
    uint32_t flags = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        Packet k;
        k.buffer = R32(p + kPacketBuffer);
        k.bytes = R32(p + kPacketBytes);
        k.loops = R32(p + kPacketLoops);
        if (k.loops > kMaxLoops) k.loops = kLoopForever;
        k.loop_start = R32(p + kPacketLoopStart);
        k.loop_end = R32(p + kBufferLoopEnd);
        k.play_begin = R32(p + kBufferPlayBegin);
        k.play_end = R32(p + kBufferPlayEnd);
        // the XMA unit starts, loops and ends at its blocks
        if (v.type == kTypeXma)
            for (uint32_t* at : {&k.loop_start, &k.loop_end, &k.play_begin, &k.play_end}) *at -= *at % kUnitBlock;
        k.context = R32(p + kBufferPacketContext);
        return QueuePacket(v, k, Submitted::Buffers, flags);
    });
}

// (voice, format, output, 0); null: the default output
uint64_t SetFormat(PPCContext& ctx, const Args& a) {
    uint32_t format = a[1];
    uint32_t output = a[2];
    Chains gone;
    uint64_t hr = WithVoice(a[0], [&](Voice& v) {
        if (uint32_t hr = ReadFormat(v, format)) return hr;
        v.frame = v.taken = 0;
        v.unit = {};
        return SetOutputs(v, output, gone);
    });
    for (const auto& chain : gone) ReleaseChain(ctx, *chain);
    return hr;
}

uint64_t GetPacketPosition(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        // XMA: the unit's bit, to the nearest 2048 bytes
        W32(out, v.xma ? v.unit.decoded * kXmaPacketBytes * 8 : PacketPosition(v) * BlockAlign(v));
        return kOk;
    });
}

// (voice, place in): bytes; XMA {frame bit, u16 samples}
uint64_t SetPacketPosition(PPCContext&, const Args& a) {
    uint32_t place = R32(a[1]);
    return WithVoice(a[0], [&](Voice& v) {
        if (v.type == kTypeXma) {
            auto held = [](const Packet& p) { return p.begun && !p.read; };
            if (std::count_if(v.packets.begin(), v.packets.end(), held) == kUnitPackets) return kOk;
            v.unit.sought = true;
            v.unit.place_bit = place;
            v.unit.place_subframe = R16(a[1] + 4) / audio::XmaDecoder::kSubframeSamples;
            return kOk;
        }
        v.played = StreamPosition(v);
        v.frame = place / BlockAlign(v);
        // the last sample of a packet that ended still leads into it
        if (v.taken) v.line.due = 2;
        v.taken = 0;
        return kOk;
    });
}

// (voice, count): one the XMA unit has keeps its own
uint64_t SetPacketLoopCount(PPCContext&, const Args& a) {
    uint32_t count = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        if (v.packets.empty()) return kFail;
        Packet& p = v.packets.front();
        if (v.type != kTypeXma || !p.begun) p.loops = count > kMaxLoops ? kLoopForever : count;
        return kOk;
    });
}

// (voice, samples out): since the voice was made or flushed
uint64_t GetStreamPosition(PPCContext&, const Args& a) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        W32(out, StreamPosition(v));
        return kOk;
    });
}

uint64_t SetPitch(PPCContext&, const Args& a) {
    float pitch = float(a.Float(0));
    return WithVoice(a[0], [&](Voice& v) {
        v.pitch = pitch;
        v.step = StepOf(v);
        return kOk;
    });
}

// Every call by the name a capture has it under
constexpr sound::Call kCalls[] = {
    {"Initialize", Initialize, 1},
    {"ShutDown", ShutDown, 0},
    {"GetMasteringVoice", GetMasteringVoice, 1},
    {"StartDeferredVoices", StartDeferredVoices, 0},
    {"RegisterRenderCallback", RegisterRenderCallback, 4},
    {"UnregisterRenderCallback", UnregisterRenderCallback, 1},
    {"RegisterEffects", RegisterEffects, 1},
    {"UnregisterEffects", UnregisterEffects, 1},
    {"CreateSourceVoice", CreateSourceVoice, 2},
    {"CreateSourceVoiceInner", CreateSourceVoiceInner, 3},
    {"CreateSubmixVoice", CreateSubmixVoice, 2},
    {"CreateSubmixVoiceInner", CreateSubmixVoiceInner, 3},
    {"AddRef", AddRef, 1},
    {"Release", Release, 1},
    {"SetEffectState", SetEffectState, 3},
    {"SetEffectParam", SetEffectParam, 5},
    {"SetVoiceOutput", SetVoiceOutput, 2},
    {"SetVoiceOutputVolume", SetVoiceOutputVolume, 2},
    {"SetVolume", SetVolume, 1, true},
    {"Stop", Stop, 2},
    {"Start", Start, 2},
    {"Discontinuity", Discontinuity, 1},
    {"SubmitPacket", SubmitPacket, 3},
    {"SubmitBuffer", SubmitBuffer, 3},
    {"SetFormat", SetFormat, 3},
    {"FlushPackets", FlushPackets, 1},
    {"SetPacketPosition", SetPacketPosition, 2},
    {"SetPacketLoopCount", SetPacketLoopCount, 2},
    {"SetPitch", SetPitch, 1, true},
    {"GetEffectState", GetEffectState, 3, false, true},
    {"GetEffectParam", GetEffectParam, 5, false, true},
    {"GetVoiceState", GetVoiceState, 2, false, true},
    {"GetFormat", GetFormat, 2, false, true},
    {"GetVolume", GetVolume, 2, false, true},
    {"GetPacketPosition", GetPacketPosition, 2, false, true},
    {"GetStreamPosition", GetStreamPosition, 2, false, true},
};

// a call of the title's, by its wrapper or through a voice's vtable
template <sound::Method F>
uint64_t Run(PPCContext& ctx) {
    static const auto call =
        std::find_if(std::begin(kCalls), std::end(kCalls), [](const sound::Call& c) { return c.run == F; });
    return call != std::end(kCalls) ? sound::Run(*call, ctx) : F(ctx, Args{ctx});
}

template <sound::Method F>
uint32_t Method() {
    return dispatch::HostThunk([](PPCContext& ctx, uint8_t*) { ctx.r[3] = Run<F>(ctx); });
}

// Guest objects shaped like the library's, for inlined wrappers

struct Slot {
    uint32_t offset;  // past the vtable in a build that does not name it
    uint32_t fn;
};

// a method that is missing here, or whose place a build does not name
void OtherMethod(PPCContext& ctx, uint8_t*) {
    static std::once_flag told;
    std::call_once(told, [&] {
        LOGR("xaudio: a voice method the SDK does not have, called from %08X", uint32_t(ctx.lr));
    });
    ctx.r[3] = kFail;
}

uint32_t MakeVtable(std::initializer_list<Slot> slots) {
    uint32_t vt = mem::AllocSystem(kVtableBytes);
    for (uint32_t offset = 0; offset < kVtableBytes; offset += 4) W32(vt + offset, dispatch::HostThunk(OtherMethod));
    for (const Slot& s : slots)
        if (s.offset < kVtableBytes) W32(vt + s.offset, s.fn);
    return vt;
}

// the same in every build seen
constexpr uint32_t kGetEffectStateSlot = 0x14;
constexpr uint32_t kSetEffectStateSlot = 0x18;
constexpr uint32_t kGetEffectParamSlot = 0x1C;

uint32_t VoiceVtable() {
    return MakeVtable({
        {XDK_XAudioVoiceSlot_AddRef, Method<AddRef>()},
        {XDK_XAudioVoiceSlot_Release, Method<Release>()},
        {kGetEffectStateSlot, Method<GetEffectState>()},
        {kSetEffectStateSlot, Method<SetEffectState>()},
        {kGetEffectParamSlot, Method<GetEffectParam>()},
        {XDK_XAudioVoiceSlot_SetEffectParam, Method<SetEffectParam>()},
        {XDK_XAudioVoiceSlot_SetVoiceOutput, Method<SetVoiceOutput>()},
        {XDK_XAudioVoiceSlot_SetVoiceOutputVolume, Method<SetVoiceOutputVolume>()},
        {XDK_XAudioVoiceSlot_GetVoiceState, Method<GetVoiceState>()},
        {XDK_XAudioVoiceSlot_Stop, Method<Stop>()},
        {XDK_XAudioVoiceSlot_GetFormat, Method<GetFormat>()},
        {XDK_XAudioVoiceSlot_SetVolume, Method<SetVolume>()},
    });
}

uint32_t SourceVtable() {
    return MakeVtable({
        {XDK_XAudioSourceSlot_SubmitPacket, Method<SubmitPacket>()},
        {XDK_XAudioSourceSlot_SubmitBuffer, Method<SubmitBuffer>()},
        {XDK_XAudioSourceSlot_Discontinuity, Method<Discontinuity>()},
        {XDK_XAudioSourceSlot_GetPacketPosition, Method<GetPacketPosition>()},
        {XDK_XAudioSourceSlot_SetPacketPosition, Method<SetPacketPosition>()},
        {XDK_XAudioSourceSlot_SetPacketLoopCount, Method<SetPacketLoopCount>()},
        {XDK_XAudioSourceSlot_GetStreamPosition, Method<GetStreamPosition>()},
        {XDK_XAudioSourceSlot_SetPitch, Method<SetPitch>()},
    });
}

void ShapeVoice(uint32_t h) {
    XDK_VALUE kSourcePart = XDK_XAudio_VoiceSourcePart;
    if (kSourcePart == xdk::kUnknown) return;
    static const uint32_t voice_vtable = VoiceVtable();
    static const uint32_t source_vtable = SourceVtable();
    W32(h, voice_vtable);
    W32(h + kSourcePart, h + kSourcePartAt);
    W32(h + kSourcePartAt, source_vtable);
}

uint32_t NewHandle() {
    if (sound::g_remixing) return sound::Made(0);
    uint32_t h = mem::AllocSystem(kHandleBytes);
    if (!h) return 0;
    std::memset(HostPtr(h), 0, kHandleBytes);
    ShapeVoice(h);
    return sound::Made(h);
}

// Capture

// empty until the capture's own comes
Voice& Place(uint32_t handle) {
    std::shared_ptr<Voice>& v = g_voices[handle];
    if (!v) v = std::make_shared<Voice>();
    v->handle = handle;
    return *v;
}

void Fields(sound::State& s, Output& o) {
    uint32_t dest = o.dest ? o.dest->handle : 0;
    s(dest, o.map);
    if (s.Reading()) o.dest = dest ? &Place(dest) : nullptr;
}

void Fields(sound::State& s, Line& l) { s(l.from, l.to, l.place, l.due); }

void Fields(sound::State& s, Unit& u) {
    s(u.ring, u.at, u.loops, u.loop_start, u.loop_end, u.tail, u.sought, u.place_bit, u.place_subframe);
}

void Fields(sound::State& s, Voice& v) {
    s(v.refs, v.source, v.type, v.channels, v.rate, v.volume, v.level, v.pitch, v.max_pitch, v.step, v.outputs,
      v.map_entries, v.stage, v.mix, v.packets, v.frame, v.taken, v.played, v.line, v.started, v.feeders, v.ringing,
      v.left, v.room, v.playing, v.starting, v.pending, v.ending, v.dry, v.fade, v.unit);
}

// what every voice is set to and plays as a capture starts
void StartCapture() {
    std::lock_guard lock(g_lock);
    if (!sound::Start()) return;
    std::vector<Voice*> voices = g_order;
    if (g_master) voices.push_back(g_master);
    for (Voice* v : voices) {
        for (const Packet& p : v->packets) sound::Keep(p.buffer, p.bytes);
        bool master = v == g_master;
        sound::State state;
        state(master);
        Fields(state, *v);
        sound::SaveVoice(v->handle, state);
        if (!v->packets.empty() && v->packets.front().begun) Save(*v, v->packets.front());
    }
}

void LoadVoice(uint32_t handle, sound::State& state) {
    Voice& v = Place(handle);
    bool master = false;
    state(master);
    Fields(state, v);
    g_engine_refs = 1;
    if (master) g_master = &v;
    else g_order.push_back(&v);
    if (!v.packets.empty() && v.packets.front().begun) Save(v, v.packets.front());
    if (!v.source || v.type != kTypeXma) return;
    v.xma = std::make_unique<audio::XmaDecoder>(v.rate, v.channels);
    auto p = std::find_if(v.packets.begin(), v.packets.end(), [](const Packet& k) { return !k.read; });
    if (p != v.packets.end() && p->begun) Decode(v, *p, nullptr, v.unit.at);
}

constexpr sound::Engine kCapture = {kCalls, StartCapture, LoadVoice, MixFrame};
[[maybe_unused]] const bool g_captured = [] {
    sound::g_engine = &kCapture;
    return true;
}();

}  // namespace

// The title's wrappers

HLE_FUNC(XAudioInitialize) { return Run<Initialize>(ctx); }
#ifdef SUB_XAudioShutDown
HLE_FUNC(XAudioShutDown) { return Run<ShutDown>(ctx); }
#endif
#ifdef SUB_XAudioGetMasteringVoice
HLE_FUNC(XAudioGetMasteringVoice) { return Run<GetMasteringVoice>(ctx); }
#endif
#ifdef SUB_XAudioStartDeferredVoices
HLE_FUNC(XAudioStartDeferredVoices) { return Run<StartDeferredVoices>(ctx); }
#endif
#ifdef SUB_XAudioRegisterRenderCallback
HLE_FUNC(XAudioRegisterRenderCallback) { return Run<RegisterRenderCallback>(ctx); }
#endif
#ifdef SUB_XAudioUnregisterRenderCallback
HLE_FUNC(XAudioUnregisterRenderCallback) { return Run<UnregisterRenderCallback>(ctx); }
#endif
#ifdef SUB_XAudioRegisterEffects
HLE_FUNC(XAudioRegisterEffects) { return Run<RegisterEffects>(ctx); }
#endif
#ifdef SUB_XAudioUnregisterEffects
HLE_FUNC(XAudioUnregisterEffects) { return Run<UnregisterEffects>(ctx); }
#endif
#ifdef SUB_XAudioCreateSourceVoice
HLE_FUNC(XAudioCreateSourceVoice) { return Run<CreateSourceVoice>(ctx); }
#endif
#ifdef SUB_XAudioCreateSourceVoiceInner
HLE_FUNC(XAudioCreateSourceVoiceInner) { return Run<CreateSourceVoiceInner>(ctx); }
#endif
#ifdef SUB_XAudioCreateSubmixVoice
HLE_FUNC(XAudioCreateSubmixVoice) { return Run<CreateSubmixVoice>(ctx); }
#endif
#ifdef SUB_XAudioCreateSubmixVoiceInner
HLE_FUNC(XAudioCreateSubmixVoiceInner) { return Run<CreateSubmixVoiceInner>(ctx); }
#endif
#ifdef SUB_XAudioVoice_AddRef
HLE_FUNC(XAudioVoice_AddRef) { return Run<AddRef>(ctx); }
#endif
#ifdef SUB_XAudioVoice_Release
HLE_FUNC(XAudioVoice_Release) { return Run<Release>(ctx); }
#endif
#ifdef SUB_XAudioVoice_SetEffectState
HLE_FUNC(XAudioVoice_SetEffectState) { return Run<SetEffectState>(ctx); }
#endif
#ifdef SUB_XAudioVoice_SetEffectParam
HLE_FUNC(XAudioVoice_SetEffectParam) { return Run<SetEffectParam>(ctx); }
#endif
#ifdef SUB_XAudioVoice_SetVoiceOutput
HLE_FUNC(XAudioVoice_SetVoiceOutput) { return Run<SetVoiceOutput>(ctx); }
#endif
#ifdef SUB_XAudioVoice_SetVoiceOutputVolume
HLE_FUNC(XAudioVoice_SetVoiceOutputVolume) { return Run<SetVoiceOutputVolume>(ctx); }
#endif
#ifdef SUB_XAudioVoice_GetVoiceState
HLE_FUNC(XAudioVoice_GetVoiceState) { return Run<GetVoiceState>(ctx); }
#endif
#ifdef SUB_XAudioVoice_GetVolume
HLE_FUNC(XAudioVoice_GetVolume) { return Run<GetVolume>(ctx); }
#endif
#ifdef SUB_XAudioVoice_SetVolume
HLE_FUNC(XAudioVoice_SetVolume) { return Run<SetVolume>(ctx); }
#endif
#ifdef SUB_XAudioVoice_Stop
HLE_FUNC(XAudioVoice_Stop) { return Run<Stop>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_Start
HLE_FUNC(XAudioSourceVoice_Start) { return Run<Start>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_StartInner
HLE_FUNC(XAudioSourceVoice_StartInner) { return Run<Start>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_Discontinuity
HLE_FUNC(XAudioSourceVoice_Discontinuity) { return Run<Discontinuity>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_SubmitPacket
HLE_FUNC(XAudioSourceVoice_SubmitPacket) { return Run<SubmitPacket>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_SetFormat
HLE_FUNC(XAudioSourceVoice_SetFormat) { return Run<SetFormat>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_FlushPackets
HLE_FUNC(XAudioSourceVoice_FlushPackets) { return Run<FlushPackets>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_GetPacketPosition
HLE_FUNC(XAudioSourceVoice_GetPacketPosition) { return Run<GetPacketPosition>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_SetPacketPosition
HLE_FUNC(XAudioSourceVoice_SetPacketPosition) { return Run<SetPacketPosition>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_SetPacketLoopCount
HLE_FUNC(XAudioSourceVoice_SetPacketLoopCount) { return Run<SetPacketLoopCount>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_GetStreamPosition
HLE_FUNC(XAudioSourceVoice_GetStreamPosition) { return Run<GetStreamPosition>(ctx); }
#endif
#ifdef SUB_XAudioSourceVoice_SetPitch
HLE_FUNC(XAudioSourceVoice_SetPitch) { return Run<SetPitch>(ctx); }
#endif

}  // namespace xaudio

#endif
