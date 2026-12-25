#pragma once
// F4 sound capture: calls, voices, sounds and mix
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "audio/wma_decoder.h"
#include "kernel/kernel.h"

namespace sound {

inline constexpr wchar_t kCaptureExtension[] = L".capture";

using Method = uint64_t (*)(PPCContext& ctx, const kernel::Args& a);
struct Call {
    static constexpr uint32_t kMaxArgs = kernel::kRegisterArgs;
    std::string_view name;
    Method run;
    uint32_t args;      // from r3
    bool real = false;   // f1 too
    bool query = false;  // it changes nothing, so a mix again does without it
};

// written and read by one list of fields
class State {
public:
    State() = default;
    explicit State(std::span<const uint8_t> from) : from_(from), reading_(true) {}
    bool Reading() const { return reading_; }
    std::span<const uint8_t> Bytes() const { return written_; }

    template <typename... T>
    void operator()(T&... fields) {
        (Field(fields), ...);
    }

private:
    template <typename T>
    void Field(T& v) {
        if constexpr (requires { v.resize(1); }) {
            uint32_t count = uint32_t(v.size());
            Raw(&count, sizeof(count));
            if (reading_) v.resize(std::min<size_t>(count, from_.size()));
            for (auto& e : v) Field(e);
        } else if constexpr (std::is_trivially_copyable_v<T>) {
            Raw(&v, sizeof(v));
        } else {
            Fields(*this, v);
        }
    }
    void Raw(void* at, size_t bytes) {
        auto* b = static_cast<uint8_t*>(at);
        if (!reading_) {
            written_.insert(written_.end(), b, b + bytes);
        } else if (bytes <= from_.size()) {
            std::memcpy(b, from_.data(), bytes);
            from_ = from_.subspan(bytes);
        }
    }
    std::vector<uint8_t> written_;
    std::span<const uint8_t> from_;
    bool reading_ = false;
};

// set by the audio library the title uses
struct Engine {
    std::span<const Call> calls;
    void (*start)();  // starts a capture under the engine's lock and saves every voice
    void (*load)(uint32_t voice, State& state);
    void (*mix)(PPCContext& ctx, float* mix);  // kFrame frames of 5.1
};
inline const Engine* g_engine = nullptr;
constexpr uint32_t kFrame = 256;

inline std::atomic<bool> g_on{false};
inline bool g_remixing = false;  // a capture plays instead of a title: no guest code, no callbacks

void Toggle();  // any thread
std::filesystem::path Folder();  // the last capture's
// the new WAV beside the capture, empty when it cannot be mixed
std::filesystem::path Remix(const std::filesystem::path& capture);

// for the engine
uint64_t Run(const Call& call, PPCContext& ctx);  // the title's call, written down by a running capture
bool Start();
void SaveVoice(uint32_t voice, const State& state);
void Keep(uint32_t va, uint32_t bytes);  // guest memory the mixer reads
uint32_t Made(uint32_t voice);           // a call's new voice; a mix again gets the captured one back
// about: the voice, or XAudio2's callback object
void Told(std::string_view callback, uint32_t about, std::initializer_list<uint32_t> args);
void BeginFrame();                       // under the engine's lock
void SaveEffects(uint32_t voice, const std::vector<float>& samples);
bool HasEffects(uint32_t voice);  // a mix again's, this frame
bool LoadEffects(uint32_t voice, std::vector<float>& samples);
void SaveSubmix(uint32_t submix, uint32_t channels, uint32_t rate, const std::vector<float>& samples);  // a frame of it
bool AddFrame(const float* mix);  // true when the engine lists its voices next

// a sound's samples as the title has them, PCM big endian
struct SoundFormat {
    enum class Kind : uint32_t { Pcm, Float, Xma, Wma } kind;
    uint32_t channels;
    uint32_t rate;
    uint32_t bits;
    audio::WmaDecoder::Format wma = {};
};
// fresh: it does not follow another
void SavePacket(uint32_t voice, const SoundFormat& format, uint32_t at, uint32_t bytes, bool fresh);

// voices.txt: a line starts when the way it plays changes
constexpr std::string_view kStopped = "stopped";
bool HasNews(uint32_t voice, std::string_view state, uint32_t packet);
void List(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline float Db(float level) { return 20 * std::log10(std::fabs(level)); }

// guest memory a call reads, kept with it
void Read(uint32_t va, uint32_t bytes);
void ReadWords(uint32_t va, uint32_t bytes);
// a value a query gives the title
void Filled(uint32_t value);
inline uint8_t R8(uint32_t va) {
    if (g_on.load(std::memory_order_relaxed)) Read(va, 1);
    return kernel::R8(va);
}
inline uint16_t R16(uint32_t va) {
    if (g_on.load(std::memory_order_relaxed)) Read(va, 2);
    return kernel::R16(va);
}
inline uint32_t R32(uint32_t va) {
    if (g_on.load(std::memory_order_relaxed)) Read(va, 4);
    return kernel::R32(va);
}
inline void W8(uint32_t va, uint8_t value) {
    if (g_on.load(std::memory_order_relaxed)) Filled(value);
    kernel::W8(va, value);
}
inline void W16(uint32_t va, uint16_t value) {
    if (g_on.load(std::memory_order_relaxed)) Filled(value);
    kernel::W16(va, value);
}
inline void W32(uint32_t va, uint32_t value) {
    if (g_on.load(std::memory_order_relaxed)) Filled(value);
    kernel::W32(va, value);
}
inline float GF(uint32_t va) {
    uint32_t bits = R32(va);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace sound
