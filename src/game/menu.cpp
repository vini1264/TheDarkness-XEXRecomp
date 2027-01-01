// F10 menu

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "app/app.h"
#include "audio/xaudio2.h"
#include "core/input.h"
#include "gpu/backend.h"
#include "game/menu.h"
#include "game/menu_panel.h"
#include "game/options.h"

namespace menu {

namespace {

std::atomic<bool> g_open{false};
std::atomic<int> g_capture{-1};  // the action waiting for its key, -1 none
std::atomic<uint32_t> g_captured{0};  // 0xFFFF = Esc
std::atomic<bool> g_capture_held{false};  // the picked key is still down

// scan code of a key/button press, 0 otherwise
uint32_t KeyOf(uint32_t msg, uintptr_t wp, intptr_t lp) {
    switch (msg) {
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN:
            if (wp == VK_ESCAPE) return 0xFFFF;
            if (wp == VK_PAUSE) return 0x145;
            return uint32_t((lp >> 16) & 0xFF) | (lp & (1 << 24) ? 0x100 : 0);
        case WM_LBUTTONDOWN: return 0xF0;
        case WM_RBUTTONDOWN: return 0xF1;
        case WM_MBUTTONDOWN: return 0xF2;
        case WM_XBUTTONDOWN: return HIWORD(wp) == XBUTTON1 ? 0xF3 : 0xF4;
        case WM_MOUSEWHEEL: return GET_WHEEL_DELTA_WPARAM(wp) > 0 ? 0xF8 : 0xF9;
    }
    return 0;
}

bool Releases(uint32_t msg) {
    return msg == WM_KEYUP || msg == WM_SYSKEYUP || msg == WM_LBUTTONUP || msg == WM_RBUTTONUP ||
           msg == WM_MBUTTONUP || msg == WM_XBUTTONUP || msg == WM_KILLFOCUS;
}

// Display settings wait for Apply, closing drops them
struct Display {
    std::string monitor;
    app::DisplayMode mode;
    uint32_t width, height;
    app::Renderer renderer;
    bool operator==(const Display&) const = default;
};
Display g_held;
bool g_holding = false;

Display CurrentDisplay() {
    const app::Settings& s = app::Get();
    return {s.monitor, s.display_mode, s.width, s.height, s.renderer};
}

void ApplyDisplay() {
    app::Settings& s = app::Get();
    Display before = CurrentDisplay();
    s.renderer = g_held.renderer;
    bool moved = !(CurrentDisplay() == g_held);
    s.monitor = g_held.monitor;
    s.display_mode = g_held.mode;
    s.width = g_held.width;
    s.height = g_held.height;
    g_holding = false;
    if (moved) app::ApplyDisplay();
    if (!(before == g_held)) app::Save();
}

// saved before the settings file is read
const struct {
    bool motion_blur = options::motion_blur;
    uint32_t fov = options::fov;
    bool fps_counter = options::fps_counter;
    bool skip_intro = options::skip_intro;
    uint32_t mouse_sensitivity = options::mouse_sensitivity;
    uint32_t aspect_ratio = options::aspect_ratio;
    uint32_t button_icons = options::button_icons;
    uint32_t subtitle_size = options::subtitle_size;
    bool subtitle_center = options::subtitle_center;
    bool fast_walking = options::fast_walking;
} g_defaults;

void RestoreSettings() {
    app::Settings& s = app::Get();
    app::Settings fresh;
    // no row here
    fresh.join_ip = s.join_ip;
    fresh.microphone = s.microphone;
    fresh.push_to_talk = s.push_to_talk;
    fresh.frame_log = s.frame_log;
    std::copy(std::begin(s.players), std::end(s.players), fresh.players);
    s = fresh;
    options::motion_blur = g_defaults.motion_blur;
    options::fov = g_defaults.fov;
    options::fps_counter = g_defaults.fps_counter;
    options::skip_intro = g_defaults.skip_intro;
    options::aspect_ratio = g_defaults.aspect_ratio;
    options::subtitle_size = g_defaults.subtitle_size;
    options::subtitle_center = g_defaults.subtitle_center;
    options::fast_walking = g_defaults.fast_walking;
    g_holding = false;
    audio::SetOutputMode(s.audio_output);
    aspect::Apply();
    app::ApplyDisplay();
    app::Save();
}

void RestoreControls() {
    options::mouse_sensitivity = g_defaults.mouse_sensitivity;
    options::button_icons = g_defaults.button_icons;
    if (key_binds::Ready()) key_binds::ResetAll();
    app::Save();
}

// Rows, true when changed

int Wrap(int index, int step, int count) { return (index + step + count) % count; }

bool Toggle(const char* label, bool& value, const char* hint, bool enabled = true) {
    if (!panel::OptionRow(label, value ? "ON" : "OFF", hint, enabled)) return false;
    value = !value;
    return true;
}

// a value only the settings file has shows as other
template <int N>
bool Choice(const char* label, uint32_t& value, const uint32_t (&values)[N], const char* const (&names)[N],
            const char* hint, const char* other = "CUSTOM", bool enabled = true) {
    int index = int(std::find(values, values + N, value) - values);
    int step = panel::OptionRow(label, index < N ? names[index] : other, hint, enabled);
    if (!step) return false;
    value = values[index < N ? Wrap(index, step, N) : 0];
    return true;
}

template <int N>
bool Pick(const char* label, uint32_t& value, const char* const (&names)[N], const char* hint) {
    uint32_t index = std::min(value, uint32_t(N - 1));
    int step = panel::OptionRow(label, names[index], hint);
    if (step) value = uint32_t(Wrap(int(index), step, N));
    return step != 0;
}

// to the next multiple of inc, stopping at the ends
bool Range(const char* label, uint32_t& value, uint32_t lo, uint32_t hi, uint32_t inc, const std::string& text,
           const char* hint) {
    int step = panel::OptionRow(label, text.c_str(), hint);
    if (!step) return false;
    uint32_t next = step > 0 ? (value / inc + 1) * inc : ((value + inc - 1) / inc - (value > 0)) * inc;
    next = std::clamp(next, lo, hi);
    return std::exchange(value, next) != next;
}

std::string ModeText(app::Mode m) { return std::to_string(m.width) + "x" + std::to_string(m.height); }

void DisplayRows() {
    Display now = CurrentDisplay();
    if (!g_holding) g_held = now;
    std::vector<app::Monitor> monitors = app::Monitors();
    app::Monitor monitor{};
    int index = 0;
    for (int i = 0; i < int(monitors.size()); i++)
        if (g_held.monitor.empty() ? monitors[i].primary : monitors[i].device == g_held.monitor) index = i;
    if (!monitors.empty()) monitor = monitors[index];
    std::string name = std::to_string(monitor.number) + ": " + ModeText(monitor.desktop);
    if (monitor.primary) name += " (PRIMARY)";
    if (int step = panel::OptionRow("MONITOR", name.c_str(), "The monitor the game shows on, by its Windows number",
                                    monitors.size() > 1)) {
        const app::Monitor& next = monitors[Wrap(index, step, int(monitors.size()))];
        g_held.monitor = next.primary ? "" : next.device;
        g_held.width = g_held.height = 0;
    }
    static const char* const kModes[] = {"FULLSCREEN", "BORDERLESS", "WINDOWED"};
    uint32_t mode = uint32_t(g_held.mode);
    if (Pick("DISPLAY MODE", mode, kModes, "")) g_held.mode = app::DisplayMode(mode);

    app::Mode shown = g_held.width && g_held.height ? app::Mode{g_held.width, g_held.height} : monitor.desktop;
    // the modes are the monitor's in use
    bool listed = g_held.monitor == now.monitor;
    if (int step = panel::OptionRow("RESOLUTION", ModeText(shown).c_str(),
                                    listed ? "" : "Apply the monitor first to pick another resolution", listed)) {
        std::vector<app::Mode> modes = app::Resolutions();
        int at = 0;
        for (int i = 0; i < int(modes.size()); i++)
            if (modes[i].width == shown.width && modes[i].height == shown.height) at = i;
        if (!modes.empty()) {
            app::Mode m = modes[Wrap(at, step, int(modes.size()))];
            // 0 follows the desktop
            bool desktop = m.width == monitor.desktop.width && m.height == monitor.desktop.height;
            g_held.width = desktop ? 0 : m.width;
            g_held.height = desktop ? 0 : m.height;
        }
    }
    g_holding = !(g_held == now);
}

std::string RenderText(uint32_t percent) {
    app::Mode out = app::CachedOutput();
    float aspect = app::FrameAspect();
    float w = float(out.width), h = float(out.height);
    // a shape within a pixel of the screen's fills it
    if (aspect > 0 && std::abs(w - h * aspect) >= 2) {
        w = std::min(w, float(out.height) * aspect);
        h = std::min(h, float(out.width) / aspect);
    }
    auto scaled = [&](float size) { return uint32_t(size * float(percent) / 100 + 0.5f); };
    return std::to_string(percent) + "% (" + ModeText({scaled(w), scaled(h)}) + ")";
}

bool RendererRow() {
    static const char* const kNames[] = {"DIRECTX 11", "DIRECTX 12", "VULKAN"};
    int count = 0;
    for (uint32_t r = 0; r < 3; r++) count += gpu::Supported(app::Renderer(r));
    int step = panel::OptionRow("RENDERER", kNames[uint32_t(g_held.renderer) % 3], "", count > 1);
    if (!step) return false;
    int r = int(g_held.renderer);
    do r = Wrap(r, step, 3);
    while (!gpu::Supported(app::Renderer(r)));
    g_held.renderer = app::Renderer(r);
    g_holding = !(g_held == CurrentDisplay());
    return true;
}

bool LanguageRow() {
    uint32_t& language = app::Get().language;
    std::vector<app::GameLanguage> list = app::LanguageFiles();
    int at = 0;
    for (int i = 0; i < int(list.size()); i++)
        if (list[i].id == language) at = i + 1;
    std::string name = at ? list[at - 1].name : "System";
    std::transform(name.begin(), name.end(), name.begin(), [](char c) { return char(std::toupper(c)); });
    if (app::ResolveLanguage(language) != app::BootLanguage()) name += " (RESTART)";
    int step = panel::OptionRow("LANGUAGE", name.c_str(), "Texts and subtitles, from the next start",
                                list.size() > 1);
    if (!step) return false;
    at = Wrap(at, step, int(list.size()) + 1);
    language = at ? list[at - 1].id : 0;
    return true;
}

void SettingsPage() {
    app::Settings& s = app::Get();  // caller holds UiLock
    bool changed = false;

    panel::Section("DISPLAY");
    DisplayRows();
    changed |= Range("RENDER RESOLUTION", s.render_percent, 50, 400, 5, RenderText(s.render_percent),
                     "Above 100% smooths the edges and costs video memory");
    static const char* const kAspects[] = {"AUTO", "16:9", "16:10", "21:9"};
    if (Pick("ASPECT RATIO", options::aspect_ratio, kAspects, "Auto takes the resolution's. The HUD stays 16:9")) {
        aspect::Apply();
        changed = true;
    }
    changed |= Toggle("VERTICAL SYNC", s.vsync, "");
    if (gpu::HdrOn()) {
        changed |= Toggle("HDR OUTPUT", s.hdr_output, "Brighter highlights, up to the monitor's peak");
    } else {
        panel::OptionRow("HDR OUTPUT", "NOT SUPPORTED", "Needs an HDR monitor with HDR turned on in Windows", false);
    }
    static const uint32_t kCaps[] = {30, 60, 120, 144, app::kFpsCapRefresh, app::kFpsCapVrr, 0};
    static const char* const kCapNames[] = {"30", "60", "120", "144", "REFRESH RATE", "UNDER REFRESH RATE (VRR)",
                                            "UNLIMITED"};
    changed |= Choice("MAX FRAME RATE", s.fps_cap, kCaps, kCapNames,
                      s.fps_cap == app::kFpsCapVrr ? "For G-Sync and FreeSync monitors" : "",
                      std::to_string(s.fps_cap).c_str());
    changed |= Toggle("FPS COUNTER", options::fps_counter, "");

    panel::Section("GRAPHICS");
    RendererRow();
    static const uint32_t kMsaa[] = {0, 2, 4, 8};
    static const char* const kMsaaNames[] = {"OFF", "2x", "4x", "8x"};
    changed |= Choice("MSAA", s.msaa, kMsaa, kMsaaNames, "");
    static const uint32_t kAniso[] = {0, 2, 4, 8, 16};
    static const char* const kAnisoNames[] = {"OFF", "2x", "4x", "8x", "16x"};
    changed |= Choice("ANISOTROPIC FILTERING", s.aniso, kAniso, kAnisoNames, "");
    changed |= Toggle("MOTION BLUR", options::motion_blur, "");
    {
        constexpr uint32_t kGameFov = 70;
        uint32_t fov = options::fov ? options::fov : kGameFov;
        std::string text = std::to_string(fov) + (fov == kGameFov ? " (DEFAULT)" : "");
        if (Range("FIELD OF VIEW", fov, 50, 110, 1, text, "In degrees across a 4:3 screen: 70 is 86 across 16:9")) {
            options::fov = fov == kGameFov ? 0 : fov;
            changed = true;
        }
    }
    changed |= Toggle("BACKGROUND SHADERS", s.async_shaders,
                      "Skips what a shader still being built draws, instead of waiting");

    panel::Section("GENERAL");
    changed |= LanguageRow();
    static const uint32_t kOutputs[] = {audio::kOutputAuto, audio::kOutputStereo, audio::kOutputSurround,
                                        audio::kOutputMono};
    static const char* const kOutputNames[] = {"AUTOMATIC", "STEREO", "SURROUND", "MONO"};
    if (Choice("AUDIO OUTPUT", s.audio_output, kOutputs, kOutputNames, "")) {
        audio::SetOutputMode(s.audio_output);
        changed = true;
    }
    changed |= Toggle("PAUSE ON FOCUS LOSS", s.pause_on_focus_loss, "");
    changed |= Toggle("ACHIEVEMENT POP-UP", s.achievement_popup, "");
    changed |= Toggle("SKIP INTRO", options::skip_intro, "Starts straight at the main menu");
    changed |= Toggle("FAST WALKING", options::fast_walking,
                      "Straight as fast as diagonally, 41% faster. Campaign only");

    panel::Section("SUBTITLES");
    changed |= Range("SUBTITLE SIZE", options::subtitle_size, 50, 200, 5,
                     std::to_string(options::subtitle_size) + "%", "");
    changed |= Toggle("CENTERED SUBTITLES", options::subtitle_center, "Off keeps the dialogue on the left");

    panel::Section("ACCESSIBILITY");
    static const char* const kColorBlind[] = {"OFF", "PROTANOPIA (RED)", "DEUTERANOPIA (GREEN)", "TRITANOPIA (BLUE)"};
    changed |= Pick("COLOR BLIND MODE", s.colour_blind, kColorBlind,
                    "Moves the colors that are hard to tell apart to others");

    panel::Section("SYSTEM LINK");
    static char host[128] = {};
    if (!panel::EditingText()) host[s.join_ip.copy(host, sizeof(host) - 1)] = 0;
    if (panel::TextRow("HOST ADDRESS", host, sizeof(host), "IP or name, empty on the LAN",
                       "To join over the internet or a VPN. Hosts open UDP 1000, 1001 and 28000")) {
        s.join_ip = host;
        changed = true;
    }

    panel::Section("TEXTURES");
    changed |= Toggle("TEXTURE REPLACEMENT", s.custom_textures, "From the folder textures\\replacement");
    changed |= Toggle("TEXTURE DUMPING", s.dump_textures, "To the folder textures\\dumps");
    static const uint32_t kFormats[] = {0, 1};
    static const char* const kFormatNames[] = {"PNG", "DDS"};
    changed |= Choice("DUMP FORMAT", s.texture_dump_format, kFormats, kFormatNames, "", "", s.dump_textures);

    if (changed) app::Save();
}

void TakeCapturedKey() {
    uint32_t key = g_captured.exchange(0);
    if (panel::Pressed(input::kB)) key = 0xFFFF;
    if (g_capture < 0 || !key) return;
    if (key != 0xFFFF) {
        key_binds::Set(g_capture, uint16_t(key));
        app::Save();
    }
    g_capture = -1;
}

void ControlsPage() {
    panel::Section("MOUSE AND CONTROLLER");
    uint32_t& sensitivity = options::mouse_sensitivity;
    char text[16];
    std::snprintf(text, sizeof(text), "%.2f", sensitivity / 100.0);
    uint32_t inc = sensitivity < 200 ? 5 : sensitivity < 500 ? 10 : 25;
    bool changed = Range("MOUSE SENSITIVITY", sensitivity, 10, 1000, inc, text,
                         "1.00 turns 0.022 degrees a count, as most PC shooters");
    static const char* const kIcons[] = {"AUTO", "XBOX", "PLAYSTATION", "KEYBOARD"};
    changed |= Pick("BUTTON ICONS", options::button_icons, kIcons,
                    "Auto follows the device in use, the others stay as picked");
    if (changed) app::Save();

    panel::Section("KEYBOARD AND MOUSE");
    if (!key_binds::Ready()) {
        panel::Note("The keys show here once the game has started");
        return;
    }
    TakeCapturedKey();
    int waiting = g_capture;
    for (int i = 0; i < key_binds::kCount; i++) {
        std::string label = key_binds::kActions[i].label;
        std::transform(label.begin(), label.end(), label.begin(), [](char c) { return char(std::toupper(c)); });
        uint16_t key = key_binds::Key(i);
        std::string value = i == waiting ? "PRESS A KEY..." : key_binds::Name(key);
        if (key != key_binds::DefaultKey(i) && i != waiting) value += " *";
        const char* hint = i == waiting ? "A key or mouse button. Esc keeps the one it had"
                                        : "Click or Enter to change it. * is not the default";
        if (panel::KeyRow(label.c_str(), value.c_str(), hint, i == waiting)) {
            g_captured = 0;
            g_capture = i;
        }
    }
}

constexpr panel::Page kPages[] = {
    {"RECOMP SETTINGS", SettingsPage, RestoreSettings},
    {"CONTROLS", ControlsPage, RestoreControls},
};

void Show(bool open) {
    std::lock_guard lock(app::UiLock());
    if (open) panel::Open();
    else panel::Close();
    g_capture = -1;
    g_holding = false;
    g_open = open;
    input::FreeMouse(open);
}

}  // namespace

bool Message(void*, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result) {
    static bool escape = false;
    const bool down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
    const bool up = msg == WM_KEYUP || msg == WM_SYSKEYUP;
    const bool repeat = down && (lp & (1 << 30));
    panel::NoteMessage(msg, lp);
    if (Releases(msg)) g_capture_held = false;
    if (g_capture >= 0 && !repeat && !(down && wp == VK_F10)) {
        if (uint32_t key = KeyOf(msg, wp, lp)) {
            g_captured = key;
            g_capture_held = msg != WM_MOUSEWHEEL;
            *result = 0;
            return true;
        }
    }
    // closes on release: the game drops keys pressed while it is open
    if (wp == VK_ESCAPE && (down || up)) {
        if (down && !repeat) escape = g_open && g_capture < 0 && !panel::EditingText();
        if (up && std::exchange(escape, false) && g_open) {
            std::lock_guard lock(app::UiLock());
            if (!panel::Back()) Show(false);
        }
        return false;
    }
    // Take F10 so Windows skips its window menu
    if (wp != VK_F10 || !(down || up)) return false;
    if (down && !repeat) Show(!g_open);
    *result = 0;
    return true;
}

bool Open() { return g_open; }

void Pad(int port, input::Pad& pad) {
    // buttons that closed the menu stay from the game until released
    static std::atomic<bool> kept[app::kPorts];
    key_glyphs::NotePad(pad);
    if (port < 0 || port >= app::kPorts) return;
    if (g_open) kept[port] = true;
    else if (!pad.buttons) kept[port] = false;
    if (kept[port]) pad = input::Pad{.connected = pad.connected};
}

void Ui(double fps) {
    fps_counter::SetFps(fps);
    if (key_binds::TakeSettingsSave()) app::Save();
    if (!g_open) return;
    // a few frames more, for what ImGui still has queued
    static int settle = 0;
    if (g_capture >= 0 || g_capture_held) settle = 3;
    else if (settle) settle--;
    if (!panel::Draw({kPages, g_holding ? ApplyDisplay : nullptr, settle > 0})) Show(false);
}

}  // namespace menu
