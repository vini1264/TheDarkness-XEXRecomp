// settings.toml
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cwchar>
#include <cwctype>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "audio/xaudio2.h"
#include "core/log.h"
#include "gpu/backend.h"

namespace app {

namespace {

const char* kModes[] = {"fullscreen", "borderless", "windowed"};
const char* kRenderers[] = {"d3d11", "d3d12", "vulkan"};

std::filesystem::path File() { return ExeDir() / kGame.settings; }

bool OnWine() { return GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version") != nullptr; }

// "keyboard", "controllerN", joined by '+', or "none"
std::string PortName(const Port& p) {
    std::string name = p.keyboard ? "keyboard" : "";
    if (p.pad >= 0) name += (name.empty() ? "controller" : "+controller") + std::to_string(p.pad + 1);
    return name.empty() ? "none" : name;
}

// English when unsupported
uint32_t SystemLanguage() {
    LANGID id = GetUserDefaultUILanguage();
    switch (PRIMARYLANGID(id)) {
        case LANG_JAPANESE: return kJapanese;
        case LANG_GERMAN: return kGerman;
        case LANG_FRENCH: return kFrench;
        case LANG_SPANISH: return kSpanish;
        case LANG_ITALIAN: return kItalian;
        case LANG_KOREAN: return kKorean;
        case LANG_PORTUGUESE: return kPortuguese;
        case LANG_POLISH: return kPolish;
        case LANG_RUSSIAN: return kRussian;
        case LANG_CHINESE: {
            WORD sub = SUBLANGID(id);
            bool simplified = sub == SUBLANG_CHINESE_SIMPLIFIED || sub == SUBLANG_CHINESE_SINGAPORE;
            return simplified ? kChineseSimplified : kChineseTraditional;
        }
        default: return kEnglish;
    }
}

Port ParsePort(const std::string& name, Port fallback) {
    Port p;
    p.keyboard = name.find("keyboard") != std::string::npos;
    if (size_t at = name.find("controller"); at != std::string::npos && at + 10 < name.size()) {
        int n = name[at + 10] - '0';
        if (n >= 1 && n <= kPorts) p.pad = n - 1;
    }
    return p.keyboard || p.pad >= 0 || name == "none" ? p : fallback;
}

std::string PlayerKey(int port) { return "player" + std::to_string(port + 1); }

// one port per device; port 1 never empty
void LoadPlayers(const toml::table& t, Settings& s) {
    Port read[kPorts];
    for (int i = 0; i < kPorts; i++) {
        std::string name = t[PlayerKey(i)].value_or(PortName(s.players[i]));
        read[i] = ParsePort(name, s.players[i]);
    }
    for (int i = 0; i < kPorts; i++) {
        for (int j = 0; j < i; j++) {
            if (read[j].keyboard) read[i].keyboard = false;
            if (read[j].pad == read[i].pad) read[i].pad = -1;
        }
    }
    for (int i = 1; i < kPorts && !read[0].keyboard && read[0].pad < 0; i++) std::swap(read[0], read[i]);
    std::copy(std::begin(read), std::end(read), s.players);
}

}  // namespace

Settings& Get() {
    static Settings s;
    return s;
}

Renderer DefaultRenderer() {
    if (OnWine() && gpu::Supported(Renderer::Vulkan)) return Renderer::Vulkan;
    return gpu::Supported(Renderer::D3D12) ? Renderer::D3D12 : Renderer::D3D11;
}

void Load() {
    Settings& s = Get();
    toml::table t;
    try {
        t = toml::parse_file(File().string());
    } catch (...) {
        return;
    }
    std::string mode = t["display_mode"].value_or(std::string(kModes[uint32_t(s.display_mode)]));
    for (uint32_t i = 0; i < 3; i++)
        if (mode == kModes[i]) s.display_mode = DisplayMode(i);
    s.monitor = t["monitor"].value_or(s.monitor);
    s.width = t["width"].value_or(s.width);
    s.height = t["height"].value_or(s.height);
    s.render_percent = t["render_percent"].value_or(s.render_percent);
    s.fps_cap = t["fps_cap"].value_or(s.fps_cap);
    s.vsync = t["vsync"].value_or(s.vsync);
    std::string renderer = t["renderer"].value_or(std::string(kRenderers[uint32_t(s.renderer)]));
    for (uint32_t i = 0; i < 3; i++)
        if (renderer == kRenderers[i]) s.renderer = Renderer(i);
    s.aniso = t["anisotropic_filtering"].value_or(s.aniso);
    s.msaa = t["msaa"].value_or(s.msaa);
    s.async_shaders = t["async_shaders"].value_or(s.async_shaders);
    s.frame_log = t["frame_log"].value_or(s.frame_log);
    s.custom_textures = t["custom_textures"].value_or(s.custom_textures);
    s.dump_textures = t["dump_textures"].value_or(s.dump_textures);
    s.texture_dump_format = std::min(t["texture_dump_format"].value_or(s.texture_dump_format), 1u);
    s.join_ip = t["join_ip"].value_or(s.join_ip);
    s.microphone = t["microphone"].value_or(s.microphone);
    s.push_to_talk = t["push_to_talk"].value_or(s.push_to_talk);
    LoadPlayers(t, s);
    s.audio_output = std::min(t["audio_output"].value_or(s.audio_output), audio::kOutputMono);
    s.pause_on_focus_loss = t["pause_on_focus_loss"].value_or(s.pause_on_focus_loss);
    s.achievement_popup = t["achievement_popup"].value_or(s.achievement_popup);
    s.language = std::min(t["language"].value_or(s.language), uint32_t(kRussian));
    for (const Option& o : kGame.options) {
        if (o.flag) *o.flag = t[o.key].value_or(*o.flag);
        else *o.value = t[o.key].value_or(*o.value);
    }
    if (kGame.load) kGame.load(&t);
    audio::SetOutputMode(s.audio_output);
}

namespace {

toml::table Table() {
    const Settings& s = Get();
    toml::table t{{"display_mode", kModes[uint32_t(s.display_mode)]},
                  {"monitor", int64_t(s.monitor)},
                  {"width", int64_t(s.width)},
                  {"height", int64_t(s.height)},
                  {"render_percent", int64_t(s.render_percent)},
                  {"fps_cap", int64_t(s.fps_cap)},
                  {"vsync", s.vsync},
                  {"renderer", kRenderers[uint32_t(s.renderer)]},
                  {"anisotropic_filtering", int64_t(s.aniso)},
                  {"msaa", int64_t(s.msaa)},
                  {"async_shaders", s.async_shaders},
                  {"frame_log", s.frame_log},
                  {"custom_textures", s.custom_textures},
                  {"dump_textures", s.dump_textures},
                  {"texture_dump_format", int64_t(s.texture_dump_format)},
                  {"join_ip", s.join_ip},
                  {"microphone", s.microphone},
                  {"push_to_talk", s.push_to_talk},
                  {"audio_output", int64_t(s.audio_output)},
                  {"pause_on_focus_loss", s.pause_on_focus_loss},
                  {"achievement_popup", s.achievement_popup},
                  {"language", int64_t(s.language)}};
    for (int i = 0; i < kPorts; i++) t.insert(PlayerKey(i), PortName(s.players[i]));
    for (const Option& o : kGame.options) {
        if (o.flag) t.insert(o.key, *o.flag);
        else t.insert(o.key, int64_t(*o.value));
    }
    if (kGame.save) kGame.save(&t);
    return t;
}

}  // namespace

void Save() {
    std::ofstream f(File());
    f << Table() << "\n";
}

void LogSettings() {
    std::ostringstream text;
    text << Table();
    std::istringstream lines(text.str());
    LOGR("Settings:");
    for (std::string line; std::getline(lines, line);)
        if (!line.empty()) LOGR("  %s", line.c_str());
}

namespace {

uint32_t DisplayNumber(const wchar_t* device) {
    const wchar_t* p = device + wcslen(device);
    while (p > device && iswdigit(p[-1])) p--;
    return *p ? uint32_t(wcstoul(p, nullptr, 10)) : 0;
}

struct Found {
    std::vector<std::pair<HMONITOR, Monitor>> monitors;
};

BOOL CALLBACK AddMonitor(HMONITOR mon, HDC, LPRECT, LPARAM data) {
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(mon, &mi)) return TRUE;
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    Monitor m{DisplayNumber(mi.szDevice), uint32_t(mi.rcMonitor.right - mi.rcMonitor.left),
              uint32_t(mi.rcMonitor.bottom - mi.rcMonitor.top), (mi.dwFlags & MONITORINFOF_PRIMARY) != 0};
    if (EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm)) m.width = dm.dmPelsWidth, m.height = dm.dmPelsHeight;
    reinterpret_cast<Found*>(data)->monitors.push_back({mon, m});
    return TRUE;
}

Found FindMonitors() {
    Found found;
    EnumDisplayMonitors(nullptr, nullptr, AddMonitor, LPARAM(&found));
    std::sort(found.monitors.begin(), found.monitors.end(),
              [](const auto& a, const auto& b) { return a.second.number < b.second.number; });
    return found;
}

}  // namespace

std::atomic<uint32_t> g_display_gen{1};

void DisplayChanged() { g_display_gen++; }

// cached until the displays change: the menus read it every frame
std::vector<Monitor> Monitors() {
    static std::mutex lock;
    static std::vector<Monitor> list;
    static uint32_t read = 0;
    std::lock_guard<std::mutex> guard(lock);
    if (uint32_t gen = g_display_gen; list.empty() || gen != read) {
        list.clear();
        for (const auto& [mon, m] : FindMonitors().monitors) list.push_back(m);
        read = gen;
    }
    return list;
}

int MonitorIndex(const std::vector<Monitor>& list) {
    for (size_t i = 0; i < list.size(); i++)
        if (list[i].number == Get().monitor) return int(i);
    for (size_t i = 0; i < list.size(); i++)
        if (list[i].primary) return int(i);
    return list.empty() ? -1 : 0;
}

std::string MonitorName(const Monitor& m) {
    return std::to_string(m.number) + ": " + std::to_string(m.width) + "x" + std::to_string(m.height) +
           (m.primary ? " (Primary)" : "");
}

void* GameMonitor() {
    uint32_t number = Get().monitor;
    if (number)
        for (const auto& [mon, m] : FindMonitors().monitors)
            if (m.number == number) return mon;
    return MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
}

Mode Desktop() {
    HMONITOR mon = static_cast<HMONITOR>(GameMonitor());
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (GetMonitorInfoW(mon, &mi) && EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm))
        return {dm.dmPelsWidth, dm.dmPelsHeight};
    return {uint32_t(GetSystemMetrics(SM_CXSCREEN)), uint32_t(GetSystemMetrics(SM_CYSCREEN))};
}

// cached until the displays or the chosen monitor change
std::vector<Mode> Resolutions() {
    static std::mutex lock;
    static std::vector<Mode> list;
    static uint32_t read = 0;
    static uint32_t read_monitor = 0;
    const uint32_t monitor = Get().monitor;
    std::lock_guard<std::mutex> guard(lock);
    if (uint32_t gen = g_display_gen; list.empty() || monitor != read_monitor || gen != read) {
        list.clear();
        HMONITOR mon = static_cast<HMONITOR>(GameMonitor());
        MONITORINFOEXW mi{};
        mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(mon, &mi)) {
            DEVMODEW dm{};
            dm.dmSize = sizeof(dm);
            for (DWORD i = 0; EnumDisplaySettingsW(mi.szDevice, i, &dm); i++) {
                if ((dm.dmFields & DM_DISPLAYFLAGS) && (dm.dmDisplayFlags & DM_INTERLACED)) continue;
                if (dm.dmPelsWidth < 640 || dm.dmPelsHeight < 480) continue;
                list.push_back({dm.dmPelsWidth, dm.dmPelsHeight});
            }
        }
        std::sort(list.begin(), list.end(), [](const Mode& a, const Mode& b) {
            return a.width != b.width ? a.width < b.width : a.height < b.height;
        });
        list.erase(std::unique(list.begin(), list.end(),
                               [](const Mode& a, const Mode& b) { return a.width == b.width && a.height == b.height; }),
                   list.end());
        read = gen;
        read_monitor = monitor;
    }
    return list;
}

Mode Output() {
    const Settings& s = Get();
    if (s.width && s.height) return {s.width, s.height};
    return Desktop();
}

bool Widescreen() {
    static std::atomic<uint64_t> key{~0ull};
    static std::atomic<bool> wide{true};
    const Settings& s = Get();
    uint64_t k = uint64_t(s.width) << 32 | s.height;
    if (key.exchange(k) != k) {
        Mode m = Output();
        wide = m.width * 2 >= m.height * 3;
    }
    return wide;
}

float DisplayAspect() {
    if (kGame.display_aspect)
        if (float aspect = kGame.display_aspect(); aspect > 0) return aspect;
    return Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
}

// cached until resolution or monitor changes
Mode CachedOutput() {
    struct Key {
        uint32_t width;
        uint32_t height;
        uint32_t setting;
        HMONITOR monitor;
        bool operator==(const Key&) const = default;
    };
    static std::mutex lock;
    static Key key{};
    static Mode mode{};
    const Settings& s = Get();
    Key now{s.width, s.height, s.monitor, MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY)};
    std::lock_guard<std::mutex> guard(lock);
    if (!(now == key) || !mode.height) {
        key = now;
        mode = Output();
    }
    return mode;
}

float RenderScale(uint32_t guest_height) {
    float h = CachedOutput().height * (Get().render_percent / 100.0f);
    if (!guest_height) return 1.0f;
    float scale = h / guest_height;
    // whole numbers over 1: fractional scales broke lookup textures
    if (scale >= 0.99f || Get().render_percent >= 100) return std::max(1.0f, std::floor(scale + 0.01f));
    // 1/80 steps keep 1280x720 whole
    return std::floor(std::max(scale, 0.25f) * 80) / 80;
}

uint32_t ResolveLanguage(uint32_t setting) {
    uint32_t language = setting ? setting : SystemLanguage();
    for (const GameLanguage& l : Languages())
        if (l.id == language) return language;
    return kEnglish;
}

uint32_t BootLanguage() {
    static const uint32_t language = ResolveLanguage(Get().language);
    return language;
}

}  // namespace app
