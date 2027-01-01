#pragma once
#include <chrono>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace input {
struct Pad;
}

namespace gpu {
struct State;
struct DrawArgs;
struct VolumeSpace;
}

namespace app {

enum class DisplayMode : uint32_t { Fullscreen, Borderless, Windowed };
enum class Renderer : uint32_t { D3D11, D3D12, Vulkan };
inline const char* RendererName(Renderer r) {
    if (r == Renderer::D3D11) return "Direct3D 11";
    return r == Renderer::Vulkan ? "Vulkan" : "Direct3D 12";
}
bool OnWine();  // or Proton
Renderer DefaultRenderer();  // Vulkan on Wine/Proton, else D3D12, else D3D11
inline constexpr uint32_t kFpsCapRefresh = 1;
// just under the refresh rate, for G-Sync/FreeSync
inline constexpr uint32_t kFpsCapVrr = 2;
inline constexpr int kPorts = 4;
enum Language : uint32_t {
    kEnglish = 1, kJapanese, kGerman, kFrench, kSpanish, kItalian, kKorean, kChineseTraditional, kPortuguese,
    kChineseSimplified, kPolish, kRussian
};

struct Port {
    bool keyboard = false;
    int pad = -1;  // -1 none
};

struct Settings {
    std::string monitor;  // a Monitor::device, empty for the primary
    DisplayMode display_mode = DisplayMode::Borderless;
    uint32_t width = 0, height = 0;  // 0 = desktop
    uint32_t render_percent = 100;
    uint32_t fps_cap = kFpsCapRefresh;  // 0 unlimited
    uint32_t colour_blind = 0;       // 0 off, 1 protanopia, 2 deuteranopia, 3 tritanopia
    bool vsync = true;
    bool hdr_output = false;         // HDR10 on a display with Windows HDR on
    Renderer renderer = DefaultRenderer();  // falls back to the others on failure
    uint32_t aniso = 16;             // 0 off
    uint32_t msaa = 0;               // 0 off
    bool async_shaders = true;       // settings file only
    bool frame_log = false;  // logs/frametimes.csv, settings file only
    bool custom_textures = true;
    bool dump_textures = false;
    uint32_t texture_dump_format = 0;  // 0 PNG, 1 DDS
    uint32_t audio_output = 0;
    bool pause_on_focus_loss = true;
    bool achievement_popup = true;
    uint32_t language = 0;             // 0 = Windows language
    std::string join_ip;                   // system link host outside the LAN
    std::string microphone;                // empty = default
    bool push_to_talk = false;
    Port players[kPorts] = {{true, 0}, {false, 1}, {false, 2}, {false, 3}};
};

Settings& Get();
void Load();
void Save();
void LogSettings();
void LogSystem();
void ApplyDisplay();
struct Mode {
    uint32_t width, height;
};
Mode Desktop();
// progressive, 640x480 and up, smallest first
std::vector<Mode> Resolutions();
Mode Output();
Mode CachedOutput();
struct Monitor {
    std::string device;  // \\.\DISPLAY1
    int number;          // Windows' own number for it
    Mode desktop;
    bool primary;
};
std::vector<Monitor> Monitors();               // the connected ones in number order, never empty
void* FindMonitor(const std::string& device);  // HMONITOR, the primary for empty or an unplugged one
void DisplayChanged();  // drops the monitor and mode lists
int MonitorIndex(const std::vector<Monitor>& list);  // of the monitor setting
std::string MonitorName(const Monitor& m);
float RenderScale(uint32_t guest_height);
struct GameLanguage {
    uint32_t id;
    const char* name;
    const char* folder;  // its files in the game
};
// the Language ids the player's copy has
const std::vector<uint32_t>& Languages();
// GameInfo::language_files of Languages()
std::vector<GameLanguage> LanguageFiles();
// falls back to English, else the first language shipped
uint32_t ResolveLanguage(uint32_t setting);
// resolved at startup
uint32_t BootLanguage();
// 3:2 or wider reports a widescreen TV
bool Widescreen();
// any thread
float FrameAspect();

std::filesystem::path ExeDir();
// the game found in assets, mounted as game:
struct GameFiles {
    std::filesystem::path dir;
    std::vector<uint8_t> xex;
    std::vector<uint8_t> update;
    const char* config = nullptr;
};
bool FindGame(GameFiles& game);
void FindLanguages(const GameFiles& game);
std::string Sha1(const std::vector<uint8_t>& data);
// builds <exe>.dll from the game when missing or stale
bool PrepareGameCode(const GameFiles& game);
// prebuilds GameInfo::shader_files for every renderer
void PrepareShaders(const GameFiles& game);
// -1 when closed
int Choose(const wchar_t* heading, const std::vector<std::wstring>& choices);
int Instance();  // second instance for system link tests
void* Window();
bool OpenSplash();
void SplashFirstFrame();
void CloseSplash();
void OpenGameWindow(bool apply = true);
// image switch: old window stays up until the new one draws
[[noreturn]] void HandOver(const std::filesystem::path& exe);
void HoldHandedFrame();
bool HandingOver();
void HandoverSwap();

std::recursive_mutex& UiLock();
void PrepareUiAtlas();
void DrawAchievementPopup();

// 0xFFRRGGBB; 0 = default
struct WindowColours {
    uint32_t background = 0;
    uint32_t text = 0;
    uint32_t dim = 0;
    uint32_t bar_empty = 0;
    uint32_t bar_full = 0;
    uint32_t lit_text = 0;
};
struct Option {
    const char* key;
    bool* flag;
    uint32_t* value;
};
// another release of the game this executable can run
struct Release {
    const char* xex;
    const char* sha1;
    const char* config;
    const wchar_t* name;
    const char* folder;
    std::vector<uint32_t> languages;  // the Language ids it ships, empty for GameInfo::languages
};
struct GameInfo {
    const wchar_t* title;
    const wchar_t* short_title;
    const wchar_t* name;
    const char* log;
    const char* settings;
    const wchar_t* splash;
    const wchar_t* missing;
    std::vector<std::pair<const char*, const char*>> images;
    std::vector<Release> releases;
    std::vector<Option> options;
    void (*load)(const void* table);
    void (*save)(void* table);
    void (*init)();
    void (*loaded)();
    void (*window)(void* hwnd);
    // true returns result
    bool (*message)(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);
    void (*ui)(double fps);
    void (*pad)(int port, input::Pad& pad);
    void (*rumble)(int port, uint16_t& left, uint16_t& right);
    bool (*talk_key)();
    WindowColours compiler_colours{};
    // shader archives prebuilt on first start
    std::vector<const char*> shader_files;
    std::vector<uint32_t> languages;  // the Language ids the game ships, English alone when empty
    std::vector<GameLanguage> language_files;  // in place of languages: only those the player's copy has
    float (*frame_aspect)();  // any thread; null or 0: the console's
    // render thread; 3x3 on linear colour, null: colour blind setting
    bool (*frame_colour)(float m[9]);
    // title draws half a pixel up and left, as D3D9 on PC
    bool half_pixel_offset;
    bool title_depth;  // the title keeps far at 0 itself: its depth is held as it is
    bool no_gamma_textures;  // the title samples none, so its shaders skip the check at each fetch
    // refresh rate cap follows the title's present interval
    bool title_frame_rate;
    // any thread; a shadow volume's place, false: none
    bool (*volume)(const gpu::State& s, const gpu::DrawArgs& a, gpu::VolumeSpace& out);
};
extern const GameInfo kGame;
const Release* FoundRelease();  // null: the game this executable was made from

// fps cap, on the render thread before Present
void Pace();
void Presented();  // after Present, for the frame log
void NoteSwap();  // title swap, for the frame log
// GPU time since the last call, -1 when Windows doesn't tell
double TakeGpuMs();
// for the frame log, reset each present
struct FrameCost {
    std::atomic<int64_t> idle_ns{0};       // render thread without work
    std::atomic<int64_t> gpu_wait_ns{0};   // render thread waiting for the GPU
    std::atomic<int64_t> game_wait_ns{0};  // title waiting for the render thread
    std::atomic<uint32_t> draws{0};
};
inline FrameCost g_cost;
class CostTimer {
public:
    explicit CostTimer(std::atomic<int64_t>& to) : to_(to) {}
    ~CostTimer() { to_ += std::chrono::nanoseconds(std::chrono::steady_clock::now() - from_).count(); }

private:
    std::atomic<int64_t>& to_;
    std::chrono::steady_clock::time_point from_ = std::chrono::steady_clock::now();
};
void SetTitleRate(uint32_t rate);  // the rate the title asks Direct3D for
uint32_t TitleRate();  // that rate, 0 without GameInfo::title_frame_rate
// focus pause
void WaitWhileUnfocused();

}  // namespace app
