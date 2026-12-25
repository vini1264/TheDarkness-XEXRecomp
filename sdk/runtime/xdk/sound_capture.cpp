#include "xdk/sound_capture.h"

#include <xmmintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>

#include "audio/xaudio2.h"
#include "audio/xma_decoder.h"
#include "core/log.h"
#include "gpu/capture.h"
#include "kernel/memory.h"

namespace sound {

namespace {

// sound.capture is this header, then records with their bytes
struct FileHead {
    char magic[8];
    uint32_t version;
};
constexpr FileHead kHead = {{'X', 'E', 'X', 'S', 'O', 'U', 'N', 'D'}, 9};
enum class Kind : uint32_t { Memory, Voice, Call, Effects, Frame };
struct RecordHead {
    Kind kind;
    uint32_t at;  // Memory: guest address, else the voice, for a Call the one it made
    uint32_t bytes;
};
// a call's record, its name after it
struct CallRecord {
    std::array<uint32_t, Call::kMaxArgs> args;
    double real;
};

struct WavHead {
    char riff[4];
    uint32_t riff_bytes;
    char wave[4];
    char format[4];
    uint32_t format_bytes;
    uint16_t tag;
    uint16_t channels;
    uint32_t rate;
    uint32_t bytes_per_second;
    uint16_t align;
    uint16_t bits;
    uint16_t extra_bytes;
    uint16_t valid_bits;
    uint32_t speakers;
    uint8_t sub_format[16];
    char data[4];
    uint32_t data_bytes;
};
static_assert(sizeof(WavHead) == 68);

constexpr size_t kBuffer = 1 << 20;  // the mixer writes too, a large one keeps it off the disk
struct CloseFile {
    void operator()(std::FILE* f) const { std::fclose(f); }
};
using File = std::unique_ptr<std::FILE, CloseFile>;

WavHead HeadOf(uint32_t channels, uint32_t rate, uint32_t bits, bool real, uint32_t speakers, uint32_t data_bytes) {
    constexpr uint8_t kPcm = 1;
    constexpr uint8_t kFloat = 3;
    uint16_t align = uint16_t(channels * bits / 8);
    WavHead h = {{'R', 'I', 'F', 'F'}, uint32_t(sizeof(h)) - 8 + data_bytes, {'W', 'A', 'V', 'E'}, {'f', 'm', 't', ' '},
                 40, 0xFFFE, uint16_t(channels), rate, rate * align, align, uint16_t(bits), 22, uint16_t(bits),
                 speakers,
                 {kPcm, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71},
                 {'d', 'a', 't', 'a'}, data_bytes};
    if (real) h.sub_format[0] = kFloat;
    return h;
}

// float samples
class WavFile {
public:
    ~WavFile() { Close(); }
    bool Open(const std::filesystem::path& file, uint32_t channels, uint32_t rate) {
        out_.reset(_wfopen(file.c_str(), L"wb"));
        channels_ = channels;
        rate_ = rate;
        frames_ = 0;
        if (out_) std::setvbuf(out_.get(), nullptr, _IOFBF, 1 << 16);
        if (out_) WriteHeader();
        return out_ != nullptr;
    }
    uint32_t Channels() const { return channels_; }
    void Add(const float* samples, size_t frames) {
        if (out_) frames_ += uint32_t(std::fwrite(samples, sizeof(float) * channels_, frames, out_.get()));
    }
    // silence up to a frame
    void AddSilence(uint64_t frame) {
        if (frame <= frames_) return;
        size_t missing = size_t(frame - frames_);
        Add(std::vector<float>(missing * channels_).data(), missing);
    }
    void Close() {
        if (!out_) return;
        std::fseek(out_.get(), 0, SEEK_SET);
        WriteHeader();
        out_.reset();
    }

private:
    void WriteHeader() {
        uint32_t speakers = channels_ == audio::kChannels ? 0x3F : 0;
        uint32_t bytes = frames_ * channels_ * uint32_t(sizeof(float));
        WavHead h = HeadOf(channels_, rate_, 32, true, speakers, bytes);
        std::fwrite(&h, sizeof(h), 1, out_.get());
    }
    File out_;
    uint32_t channels_ = 0;
    uint32_t rate_ = 0;
    uint32_t frames_ = 0;
};

// untyped: whole number, address, float, else hex
std::string Text(uint32_t value) {
    constexpr int32_t kWhole = 1000000;
    constexpr float kLargest = 1e9f;
    constexpr float kSmallest = 1e-6f;
    char text[24];
    int32_t whole = int32_t(value);
    float real = std::bit_cast<float>(value);
    bool address = value % 4 == 0 && mem::IsCommitted(value);
    bool plain = std::fabs(real) >= kSmallest && std::fabs(real) <= kLargest && !address;
    if (whole > -kWhole && whole < kWhole) std::snprintf(text, sizeof(text), " %d", whole);
    else if (plain) std::snprintf(text, sizeof(text), " %g", real);
    else std::snprintf(text, sizeof(text), " %08X", value);
    return text;
}

// the running capture, g_lock around all of it
struct Capture {
    File file;
    File calls;
    std::filesystem::path dir;
    std::chrono::steady_clock::time_point start;
    // guest memory as it was last kept
    static constexpr uint32_t kBlock = 256;
    std::unordered_map<uint32_t, std::array<uint8_t, kBlock>> blocks;

    double Seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    void Write(Kind kind, uint32_t at, const void* bytes, size_t count, std::string_view more = {}) {
        RecordHead head = {kind, at, uint32_t(count + more.size())};
        std::fwrite(&head, sizeof(head), 1, file.get());
        std::fwrite(bytes, 1, count, file.get());
        std::fwrite(more.data(), 1, more.size(), file.get());
    }
};
// packets a voice played one after the other
struct SavedSound {
    SoundFormat format;
    std::vector<size_t> packets;  // their hashes
    std::vector<uint8_t> bytes;
    uint32_t plays = 0;
};
using SavedSounds = std::map<std::string, SavedSound>;  // by file

struct Meter {
    float peak = 0;
    uint32_t past = 0;  // samples at full scale or over it

    void Add(float x) {
        peak = std::max(peak, std::fabs(x));
        past += std::fabs(x) >= 1;
    }
};
// a line of levels.txt
struct Second {
    std::map<uint32_t, Meter> submixes;
    std::map<uint32_t, Meter> speakers;
    uint32_t frames = 0;
    uint32_t least_queued = UINT32_MAX;
    uint32_t starved = audio::g_starved;  // before it
    double longest_mix = 0;               // ms
};

void PrintMeters(std::FILE* out, const char* name, const char* format, const std::map<uint32_t, Meter>& meters) {
    std::fputs(name, out);
    for (const auto& [at, meter] : meters) {
        if (meter.peak == 0) continue;
        std::fprintf(out, format, at);
        std::fprintf(out, " at %.1f", Db(meter.peak));
        if (meter.past) std::fprintf(out, " past %u", meter.past);
    }
}

// what a capture and a mix again write as they play
struct Output {
    // what voices.txt last said of a voice
    struct Shown {
        std::string_view state;
        uint32_t packet = 0;
    };
    WavFile wav;
    File voices;
    uint64_t frames = 0;  // of the WAV
    std::unordered_map<uint32_t, Shown> shown;
    std::unordered_set<uint32_t> called;  // by the title since their last line
    // a voice's sound and how many of its packets it began
    struct Track {
        std::string file;
        size_t packets = 0;
    };
    std::unordered_map<uint32_t, Track> tracks;
    SavedSounds sounds;
    std::unordered_map<size_t, std::string> files;  // by the hash of their first packet
    std::filesystem::path folder;
    std::map<uint32_t, WavFile> submixes;  // each once it has sound
    File levels;
    Second second;

    bool Open(const std::filesystem::path& mix, const std::filesystem::path& list, const std::filesystem::path& subs) {
        folder = subs;
        std::error_code ec;
        std::filesystem::create_directories(folder, ec);
        levels.reset(_wfopen((folder / "levels.txt").c_str(), L"w"));
        voices.reset(_wfopen(list.c_str(), L"w"));
        if (!voices || !levels || !wav.Open(mix, audio::kChannels, audio::kOutputRate)) return false;
        std::setvbuf(voices.get(), nullptr, _IOFBF, kBuffer);
        std::fputs("seconds into the WAV, voice, how it plays, again when that changes. Levels are in dB, to a voice "
                   "as channel>its channel. An effect is named by its vtable",
                   voices.get());
        std::fputs("seconds into the WAV, the peak of what reached each submix, then of each speaker, in dB\n"
                   "past: samples at full scale or over it. queue: the fewest buffers of 5.3 ms the output had left\n",
                   levels.get());
        return true;
    }
    void EndSecond() {
        std::FILE* out = levels.get();
        std::fprintf(out, "%8.1f", double(frames - second.frames) / audio::kOutputRate);
        PrintMeters(out, " submixes", " %08X", second.submixes);
        PrintMeters(out, " | speakers", " %u", second.speakers);
        if (!g_remixing) {
            std::fprintf(out, " | queue %u starved %u longest mix %.2f ms", second.least_queued,
                         audio::g_starved - second.starved, second.longest_mix);
        }
        std::fputc('\n', out);
        second = {};
    }
    ~Output() {
        if (levels && second.frames) EndSecond();
    }
    // of the frame last mixed
    double Seconds() const { return double(frames - kFrame) / audio::kOutputRate; }
};
std::mutex g_lock;
Capture g_capture;
std::unique_ptr<Output> g_out;
bool g_in_frame = false;  // the mixer's frame is the capture's from its start
std::chrono::steady_clock::time_point g_frame_start;

// a call on its way
struct OpenCall {
    const Call& call;
    CallRecord record;
    std::string read;
    std::string filled;
    uint32_t made = 0;
    bool written = false;

    // to sound.capture, before a call its own callbacks make
    void Write() {
        std::lock_guard lock(g_lock);
        if (call.query || std::exchange(written, true) || !g_capture.file) return;
        g_capture.Write(Kind::Call, made, &record, sizeof(record), call.name);
    }
    // to calls.txt, once it is over
    void Print(uint32_t result) {
        std::lock_guard lock(g_lock);
        std::FILE* out = g_capture.calls.get();
        if (!out) return;
        std::string text(call.name);
        // the line names the voice already, but what made it is not one
        for (uint32_t i = made ? 0 : 1; i < call.args; i++) text += Text(record.args[i]);
        if (call.real) text += " f1 " + std::to_string(record.real);
        if (!read.empty()) text += " {" + read + " }";
        text += " =" + Text(result);
        if (!filled.empty()) text += " {" + filled + " }";
        std::fprintf(out, "%10.4f %08X %s", g_capture.Seconds(), made ? made : record.args[0], text.c_str());
        gpu::PrintCallers(out);
        std::fputc('\n', out);
    }
};
thread_local OpenCall* t_call = nullptr;

// guest memory, zeros where pages are gone
std::vector<uint8_t> ReadGuest(uint32_t va, uint32_t bytes) {
    std::vector<uint8_t> out(bytes);
    for (uint32_t done = 0; done < bytes;) {
        uint32_t part = std::min(uint32_t(mem::kPage - (va + done) % mem::kPage), bytes - done);
        if (mem::IsCommitted(va + done)) std::memcpy(&out[done], kernel::HostPtr(va + done), part);
        done += part;
    }
    return out;
}

// whether a packet is the next one of the sound the voice plays
bool GoesOn(Output::Track& track, const SoundFormat& f, size_t hash, const std::vector<uint8_t>& bytes) {
    if (track.file.empty()) return false;
    SavedSound& s = g_out->sounds[track.file];
    if (s.format.kind != f.kind || s.format.channels != f.channels || s.format.rate != f.rate) return false;
    if (track.packets < s.packets.size()) {
        if (s.packets[track.packets] != hash) return false;
    } else {
        // a longer take of another voice stays
        if (s.plays > 1) return false;
        s.packets.push_back(hash);
        s.bytes.insert(s.bytes.end(), bytes.begin(), bytes.end());
    }
    track.packets++;
    return true;
}

std::string NewFile(uint32_t at) {
    char base[24];
    std::snprintf(base, sizeof(base), "sound_%08X", at);
    std::string file = std::string(base) + ".wav";
    for (int n = 2; g_out->sounds.contains(file); n++) file = std::string(base) + "_" + std::to_string(n) + ".wav";
    return file;
}

std::vector<int16_t> Decode(const SavedSound& s) {
    std::vector<int16_t> pcm;
    if (s.format.kind == SoundFormat::Kind::Xma) {
        constexpr size_t kBytes = audio::XmaDecoder::kPacketBytes;
        audio::XmaDecoder xma(s.format.rate, s.format.channels);
        for (size_t at = 0; at + kBytes <= s.bytes.size(); at += kBytes) xma.Packet(&s.bytes[at], pcm);
        return pcm;
    }
    size_t packet = s.format.wma.packet_bytes;
    audio::WmaDecoder wma(s.format.wma);
    for (size_t at = 0; at + packet <= s.bytes.size(); at += packet) wma.Packet(&s.bytes[at], pcm);
    return pcm;
}

void WriteSound(const std::filesystem::path& file, const SavedSound& s) {
    File out(_wfopen(file.c_str(), L"wb"));
    if (!out) return;
    const SoundFormat& f = s.format;
    bool real = f.kind == SoundFormat::Kind::Float;
    if (!real && f.kind != SoundFormat::Kind::Pcm) {
        std::vector<int16_t> pcm = Decode(s);
        WavHead h = HeadOf(f.channels, f.rate, 16, false, 0, uint32_t(pcm.size() * sizeof(int16_t)));
        std::fwrite(&h, sizeof(h), 1, out.get());
        std::fwrite(pcm.data(), sizeof(int16_t), pcm.size(), out.get());
        return;
    }
    std::vector<uint8_t> pcm = s.bytes;
    size_t width = f.bits / 8;
    for (size_t at = 0; at + width <= pcm.size(); at += width) std::reverse(&pcm[at], &pcm[at] + width);
    WavHead h = HeadOf(f.channels, f.rate, f.bits, real, 0, uint32_t(pcm.size()));
    std::fwrite(&h, sizeof(h), 1, out.get());
    std::fwrite(pcm.data(), 1, pcm.size(), out.get());
}

void WriteSounds(const SavedSounds& sounds, const std::filesystem::path& folder) {
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    for (const auto& [file, s] : sounds) WriteSound(folder / file, s);
}

void Stop() {
    std::unique_ptr<Output> out;
    {
        std::lock_guard lock(g_lock);
        g_on = false;
        g_in_frame = false;
        g_capture.file.reset();
        g_capture.calls.reset();
        g_capture.blocks.clear();
        out = std::move(g_out);
    }
    // the mix goes on while they are written
    if (out) WriteSounds(out->sounds, g_capture.dir / "sounds");
    LOGR("sound capture: saved in %s", g_capture.dir.string().c_str());
}

struct Record {
    RecordHead head;
    std::vector<uint8_t> bytes;
};

bool Next(std::FILE* in, Record& r) {
    constexpr uint32_t kMostBytes = 64u << 20;  // more is a damaged file
    if (std::fread(&r.head, sizeof(r.head), 1, in) != 1 || r.head.bytes > kMostBytes) return false;
    r.bytes.resize(r.head.bytes);
    return std::fread(r.bytes.data(), 1, r.bytes.size(), in) == r.bytes.size();
}

// what a mix again takes from the capture
uint32_t g_made = 0;
std::unordered_map<uint32_t, std::vector<float>> g_effects;

void Called(uint32_t voice) {
    std::lock_guard lock(g_lock);
    if (g_out) g_out->called.insert(voice);
}

void Repeat(PPCContext& ctx, const Record& r) {
    CallRecord c;
    if (r.bytes.size() < sizeof(c)) return;
    std::memcpy(&c, r.bytes.data(), sizeof(c));
    std::string_view name(reinterpret_cast<const char*>(r.bytes.data()) + sizeof(c), r.bytes.size() - sizeof(c));
    auto named = [&](const Call& k) { return k.name == name; };
    auto call = std::find_if(g_engine->calls.begin(), g_engine->calls.end(), named);
    if (call == g_engine->calls.end()) return;
    constexpr uint32_t kMostWritten = mem::kPage;  // by a call through one of its arguments
    for (uint32_t i = 0; i < Call::kMaxArgs; i++) {
        ctx.r[3 + i] = c.args[i];
        if (i < call->args && c.args[i] >= mem::kVirtualBase) mem::Commit(c.args[i], kMostWritten);
    }
    ctx.f[1] = c.real;
    g_made = r.head.at;
    call->run(ctx, kernel::Args{ctx});
    Called(g_made ? g_made : c.args[0]);
}

}  // namespace

std::filesystem::path Folder() {
    std::lock_guard lock(g_lock);
    return g_capture.dir;
}

void Toggle() {
    if (g_on) Stop();
    else if (g_engine) g_engine->start();
}

bool Start() {
    std::time_t now = std::time(nullptr);
    char name[32];
    std::strftime(name, sizeof(name), "sound_%H.%M.%S", std::localtime(&now));
    std::lock_guard lock(g_lock);
    g_capture.dir = gpu::CaptureFolder(0).parent_path() / name;
    std::error_code ec;
    std::filesystem::create_directories(g_capture.dir, ec);
    g_capture.file.reset(_wfopen((g_capture.dir / L"sound.capture").c_str(), L"wb"));
    g_capture.calls.reset(_wfopen((g_capture.dir / L"calls.txt").c_str(), L"w"));
    g_out = std::make_unique<Output>();
    const std::filesystem::path& dir = g_capture.dir;
    bool open = g_out->Open(dir / "mix.wav", dir / "voices.txt", dir / "submixes");
    if (!g_capture.file || !g_capture.calls || !open) {
        LOGE("sound capture: %s cannot be written", g_capture.dir.string().c_str());
        g_capture.file.reset();
        g_out.reset();
        return false;
    }
    std::setvbuf(g_capture.file.get(), nullptr, _IOFBF, kBuffer);
    std::setvbuf(g_capture.calls.get(), nullptr, _IOFBF, kBuffer);
    std::fwrite(&kHead, sizeof(kHead), 1, g_capture.file.get());
    std::fputs("seconds, voice, call, its arguments, { what it read through them } = its answer, { what it filled in } "
               "| thread, return addresses on its stack\n"
               "Packet and On lines are callbacks to the title, the On ones with their object as the voice\n",
               g_capture.calls.get());
    g_capture.start = std::chrono::steady_clock::now();
    g_on = true;
    LOGR("sound capture: started");
    return true;
}

uint64_t Run(const Call& call, PPCContext& ctx) {
    if (!g_on.load(std::memory_order_relaxed)) return call.run(ctx, kernel::Args{ctx});
    if (t_call) t_call->Write();
    OpenCall open{call, {}, {}, {}};
    for (uint32_t i = 0; i < Call::kMaxArgs; i++) open.record.args[i] = uint32_t(ctx.r[3 + i]);
    open.record.real = ctx.f[1];
    OpenCall* outer = std::exchange(t_call, &open);
    uint64_t result = call.run(ctx, kernel::Args{ctx});
    t_call = outer;
    open.Write();
    open.Print(uint32_t(result));
    if (!call.query) Called(open.made ? open.made : open.record.args[0]);
    return result;
}

void Keep(uint32_t va, uint32_t bytes) {
    if (!g_on.load(std::memory_order_relaxed)) return;
    std::lock_guard lock(g_lock);
    if (!g_capture.file) return;
    uint64_t end = uint64_t(va) + bytes;
    for (uint64_t at = va & ~(Capture::kBlock - 1); at < end; at += Capture::kBlock) {
        if (!mem::IsCommitted(uint32_t(at))) continue;
        const void* now = kernel::HostPtr(uint32_t(at));
        auto [kept, fresh] = g_capture.blocks.try_emplace(uint32_t(at));
        if (!fresh && !std::memcmp(kept->second.data(), now, Capture::kBlock)) continue;
        std::memcpy(kept->second.data(), now, Capture::kBlock);
        g_capture.Write(Kind::Memory, uint32_t(at), kept->second.data(), Capture::kBlock);
    }
}

void Read(uint32_t va, uint32_t bytes) {
    Keep(va, bytes);
    if (t_call) t_call->read += Text(bytes == 1 ? kernel::R8(va) : bytes == 2 ? kernel::R16(va) : kernel::R32(va));
}

void ReadWords(uint32_t va, uint32_t bytes) {
    if (!g_on.load(std::memory_order_relaxed) || !bytes) return;
    if (!mem::IsCommitted(va) || !mem::IsCommitted(va + bytes - 1)) return;
    for (uint32_t at = 0; at + 4 <= bytes; at += 4) Read(va + at, 4);
}

void Filled(uint32_t value) {
    if (t_call && t_call->call.query) t_call->filled += Text(value);
}

void Told(std::string_view callback, uint32_t about, std::initializer_list<uint32_t> args) {
    if (!g_on.load(std::memory_order_relaxed)) return;
    std::string text(callback);
    for (uint32_t value : args) text += Text(value);
    std::lock_guard lock(g_lock);
    if (!g_capture.calls) return;
    std::fprintf(g_capture.calls.get(), "%10.4f %08X %s\n", g_capture.Seconds(), about, text.c_str());
}

uint32_t Made(uint32_t voice) {
    if (g_remixing) return g_made;
    if (t_call) t_call->made = voice;
    return voice;
}

void SaveVoice(uint32_t voice, const State& state) {
    std::lock_guard lock(g_lock);
    if (g_capture.file) g_capture.Write(Kind::Voice, voice, state.Bytes().data(), state.Bytes().size());
}

void BeginFrame() {
    std::lock_guard lock(g_lock);
    g_in_frame = g_capture.file != nullptr;
    g_frame_start = std::chrono::steady_clock::now();
}

void SaveEffects(uint32_t voice, const std::vector<float>& samples) {
    if (!g_on.load(std::memory_order_relaxed)) return;
    std::lock_guard lock(g_lock);
    if (g_in_frame) g_capture.Write(Kind::Effects, voice, samples.data(), samples.size() * sizeof(float));
}

bool HasEffects(uint32_t voice) { return g_effects.contains(voice); }

bool LoadEffects(uint32_t voice, std::vector<float>& samples) {
    auto it = g_effects.find(voice);
    if (it == g_effects.end()) return false;
    samples = std::move(it->second);
    g_effects.erase(it);
    return true;
}

void SaveSubmix(uint32_t submix, uint32_t channels, uint32_t rate, const std::vector<float>& samples) {
    if (!g_on.load(std::memory_order_relaxed) && !g_remixing) return;
    std::lock_guard lock(g_lock);
    if (!g_out || (!g_in_frame && !g_remixing)) return;
    bool sound = std::any_of(samples.begin(), samples.end(), [](float x) { return x != 0; });
    if (!sound && !g_out->submixes.contains(submix)) return;
    auto [entry, added] = g_out->submixes.try_emplace(submix);
    WavFile& file = entry->second;
    if (added) {
        char name[24];
        std::snprintf(name, sizeof(name), "submix_%08X.wav", submix);
        file.Open(g_out->folder / name, channels, rate);
    }
    if (file.Channels() != channels) return;  // another voice at its address
    file.AddSilence(g_out->frames * rate / audio::kOutputRate);
    file.Add(samples.data(), samples.size() / channels);
    for (float x : samples) g_out->second.submixes[submix].Add(x);
}

bool AddFrame(const float* mix) {
    if (!g_on.load(std::memory_order_relaxed) && !g_remixing) return false;
    std::lock_guard lock(g_lock);
    if (g_in_frame) g_capture.Write(Kind::Frame, 0, nullptr, 0);
    else if (!g_remixing) return false;
    g_out->wav.Add(mix, kFrame);
    g_out->frames += kFrame;
    Second& s = g_out->second;
    for (uint32_t i = 0; i < kFrame * audio::kChannels; i++) s.speakers[i % audio::kChannels].Add(mix[i]);
    std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - g_frame_start;
    s.longest_mix = std::max(s.longest_mix, took.count());
    s.least_queued = std::min<uint32_t>(s.least_queued, audio::g_queued);
    s.frames += kFrame;
    if (s.frames >= audio::kOutputRate) g_out->EndSecond();
    return true;
}

void SavePacket(uint32_t voice, const SoundFormat& format, uint32_t at, uint32_t bytes, bool fresh) {
    if (!g_on.load(std::memory_order_relaxed) && !g_remixing) return;
    std::lock_guard lock(g_lock);
    if (!g_out) return;
    std::vector<uint8_t> samples = ReadGuest(at, bytes);
    size_t hash = std::hash<std::string_view>{}({reinterpret_cast<const char*>(samples.data()), samples.size()});
    Output::Track& track = g_out->tracks[voice];
    if (fresh) track = {};
    if (GoesOn(track, format, hash, samples)) return;
    std::string& file = g_out->files[hash ^ format.rate];
    if (file.empty()) {
        file = NewFile(at);
        g_out->sounds[file] = {format, {hash}, std::move(samples)};
    }
    g_out->sounds[file].plays++;
    track = {file, 1};
    double seconds = double(g_out->frames) / audio::kOutputRate;
    const char* how = fresh ? "starts" : "goes on with";
    std::fprintf(g_out->voices.get(), "\n%10.4f %08X %s %s", seconds, voice, how, file.c_str());
}

bool HasNews(uint32_t voice, std::string_view state, uint32_t packet) {
    std::lock_guard lock(g_lock);
    if (!g_out) return false;
    Output::Shown last = std::exchange(g_out->shown[voice], {state, packet});
    bool news = state != last.state;
    // what the title sets on a stopped one waits for its start
    if (state != kStopped) news |= packet != last.packet || g_out->called.contains(voice);
    if (!news) return false;
    g_out->called.erase(voice);
    std::fprintf(g_out->voices.get(), "\n%10.4f %08X %s", g_out->Seconds(), voice, state.data());
    return true;
}

void List(const char* fmt, ...) {
    std::lock_guard lock(g_lock);
    if (!g_out) return;
    va_list args;
    va_start(args, fmt);
    std::vfprintf(g_out->voices.get(), fmt, args);
    va_end(args);
}

std::filesystem::path Remix(const std::filesystem::path& capture) {
    File in(_wfopen(capture.c_str(), L"rb"));
    FileHead head = {};
    bool good = in && std::fread(&head, sizeof(head), 1, in.get()) == 1 && !std::memcmp(&head, &kHead, sizeof(head));
    // sounds are in physical memory, which is committed by allocating it
    if (!good || !g_engine || !mem::Init() || !mem::AllocPhysical(mem::kPhysicalSize - mem::kLargePage, 0, 0, ~0u, 0)) {
        LOGE("sound capture: %s is damaged or from a build with another format", capture.string().c_str());
        return {};
    }
    kernel::g_base = mem::Base();
    g_remixing = true;
    constexpr uint32_t kFlushDenormals = 0x8040;  // as on the mixer's thread
    _mm_setcsr(_mm_getcsr() | kFlushDenormals);
    std::filesystem::path file;
    for (int n = 2; file.empty() || std::filesystem::exists(file); n++)
        file = capture.parent_path() / ("mix " + std::to_string(n) + ".wav");
    g_out = std::make_unique<Output>();
    std::string name = file.stem().string();
    std::filesystem::path folder = file.parent_path();
    if (!g_out->Open(file, folder / (name + ".txt"), folder / (name + " submixes"))) return {};
    auto ctx = std::make_unique<PPCContext>();
    std::vector<float> mix(size_t(kFrame) * audio::kChannels);
    for (Record r; Next(in.get(), r);) {
        switch (r.head.kind) {
        case Kind::Memory:
            if (mem::Commit(r.head.at, r.head.bytes))
                std::memcpy(kernel::HostPtr(r.head.at), r.bytes.data(), r.bytes.size());
            break;
        case Kind::Voice: {
            State state(r.bytes);
            g_engine->load(r.head.at, state);
            break;
        }
        case Kind::Call:
            Repeat(*ctx, r);
            break;
        case Kind::Effects: {
            std::vector<float>& samples = g_effects[r.head.at];
            samples.resize(r.bytes.size() / sizeof(float));
            std::memcpy(samples.data(), r.bytes.data(), samples.size() * sizeof(float));
            break;
        }
        case Kind::Frame:
            g_engine->mix(*ctx, mix.data());
            g_effects.clear();
            break;
        }
    }
    std::filesystem::path sounds = capture.parent_path() / "sounds";
    if (!std::filesystem::exists(sounds)) WriteSounds(g_out->sounds, sounds);
    g_out.reset();
    LOGR("sound capture: mixed again to %s", file.string().c_str());
    return file;
}

}  // namespace sound
