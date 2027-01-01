// Options > Recomp Settings, synced with settings
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include "app/app.h"
#include "audio/xaudio2.h"
#include "core/log.h"
#include "game/guest_registry.h"
#include "game/options.h"
#include "gpu/backend.h"

namespace recomp_menu {
namespace {

using namespace guest_reg;

// a setting as a list of choices (-1 = none matches)
struct Item {
    const char* id;
    const char* label;
    int count;  // 2 with no names = on/off
    int (*get)();
    void (*set)(int);
    std::string (*name)(int);
    int (*counter)() = nullptr;  // for a variable count (monitors)
};

int Count(const Item& item) { return item.counter ? std::max(item.counter(), 1) : item.count; }

template <typename T, size_t N>
int IndexOf(const T (&values)[N], T value) {
    for (size_t i = 0; i < N; i++)
        if (values[i] == value) return int(i);
    return -1;
}

template <size_t N>
int Nearest(const uint32_t (&values)[N], uint32_t value) {
    int best = 0;
    for (size_t i = 1; i < N; i++)
        if (std::abs(int64_t(values[i]) - value) < std::abs(int64_t(values[best]) - value)) best = int(i);
    return best;
}

app::Settings& S() { return app::Get(); }

// desktop (0, 0), then the monitor's modes
std::vector<app::Mode> ResolutionChoices() {
    std::vector<app::Mode> list{{0, 0}};
    for (const app::Mode& m : app::Resolutions()) list.push_back(m);
    return list;
}
constexpr uint32_t kCaps[] = {30, 60, 120, 144, app::kFpsCapRefresh, app::kFpsCapVrr, 0};
constexpr const char* kCapNames[] = {"30", "60", "120", "144", "Monitor rate", "VRR (G-Sync)", "Unlimited"};
constexpr uint32_t kPercents[] = {50, 75, 100, 150, 200, 250, 300, 400};
constexpr uint32_t kMsaa[] = {0, 2, 4, 8};
constexpr uint32_t kAniso[] = {0, 2, 4, 8, 16};
constexpr uint32_t kFovs[] = {0, 50, 55, 60, 65, 75, 80, 85, 90, 95, 100, 105, 110};
constexpr uint32_t kSens[] = {10, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 750, 1000};
constexpr uint32_t kSubtitleSizes[] = {50, 75, 100, 125, 150, 175, 200};
constexpr const char* kModeNames[] = {"Fullscreen", "Borderless", "Windowed"};
constexpr const char* kAspectNames[] = {"Auto", "16:9", "16:10", "21:9"};
constexpr const char* kIconNames[] = {"Auto", "Xbox", "PlayStation", "Keyboard"};
constexpr const char* kColorBlindNames[] = {"Off", "Protanopia", "Deuteranopia", "Tritanopia"};
constexpr const char* kRendererNames[] = {"Direct3D 11", "Direct3D 12", "Vulkan"};
constexpr const char* kOutputNames[] = {"Automatic", "Stereo", "Surround", "Mono"};
constexpr uint32_t kOutputs[] = {audio::kOutputAuto, audio::kOutputStereo, audio::kOutputSurround, audio::kOutputMono};

const Item kDisplay[] = {
    {"MONITOR", "Monitor", 1,
     [] { return app::MonitorIndex(app::Monitors()); },
     [](int i) {
         std::vector<app::Monitor> monitors = app::Monitors();
         if (i < 0 || i >= int(monitors.size())) return;
         S().monitor = monitors[i].device;
         app::ApplyDisplay();
     },
     [](int i) -> std::string {
         std::vector<app::Monitor> monitors = app::Monitors();
         if (i < 0 || i >= int(monitors.size())) return "";
         // no "(Primary)": too wide for the column
         const app::Monitor& m = monitors[i];
         return std::to_string(m.number) + ": " + std::to_string(m.desktop.width) + "x" + std::to_string(m.desktop.height);
     },
     [] { return int(app::Monitors().size()); }},
    {"DISPLAYMODE", "Display mode", 3, [] { return int(S().display_mode); },
     [](int i) {
         S().display_mode = app::DisplayMode(i);
         app::ApplyDisplay();
     },
     [](int i) -> std::string { return kModeNames[i]; }},
    {"RESOLUTION", "Resolution", 1,
     [] {
         std::vector<app::Mode> list = ResolutionChoices();
         for (size_t i = 0; i < list.size(); i++)
             if (S().width == list[i].width && S().height == list[i].height) return int(i);
         return -1;
     },
     [](int i) {
         std::vector<app::Mode> list = ResolutionChoices();
         if (i < 0 || i >= int(list.size())) return;
         S().width = list[i].width;
         S().height = list[i].height;
         app::ApplyDisplay();
     },
     [](int i) -> std::string {
         std::vector<app::Mode> list = ResolutionChoices();
         if (i < 0 || i >= int(list.size())) return "";
         if (!list[i].width) return "Desktop";
         return std::to_string(list[i].width) + " x " + std::to_string(list[i].height);
     },
     [] { return int(ResolutionChoices().size()); }},
    {"ASPECT", "Aspect ratio", 4, [] { return int(std::min<uint32_t>(options::aspect_ratio, 3)); },
     [](int i) {
         options::aspect_ratio = uint32_t(i);
         aspect::Apply();
     },
     [](int i) -> std::string { return kAspectNames[i]; }},
    {"VSYNC", "VSync", 2, [] { return int(S().vsync); }, [](int i) { S().vsync = i != 0; }, nullptr},
    {"HDR", "HDR", 2, [] { return int(S().hdr_output); },
     [](int i) {
         if (gpu::HdrOn()) S().hdr_output = i != 0;
     },
     [](int i) -> std::string { return !gpu::HdrOn() ? "Unavailable" : i ? "On" : "Off"; }},
    {"FPSCAP", "Frame rate limit", 7, [] { return IndexOf(kCaps, S().fps_cap); },
     [](int i) { S().fps_cap = kCaps[i]; }, [](int i) -> std::string { return kCapNames[i]; }},
    {"FPSCOUNTER", "FPS counter", 2, [] { return int(options::fps_counter); },
     [](int i) { options::fps_counter = i != 0; }, nullptr},
};

const Item kGraphics[] = {
    {"RENDERER", "Renderer", 3, [] { return int(S().renderer); },
     [](int i) {
         if (gpu::Supported(app::Renderer(i))) S().renderer = app::Renderer(i);
     },
     [](int i) -> std::string { return kRendererNames[i]; }},
    {"RENDERSCALE", "Render resolution", 8, [] { return Nearest(kPercents, S().render_percent); },
     [](int i) { S().render_percent = kPercents[i]; },
     [](int i) -> std::string { return std::to_string(kPercents[i]) + "%"; }},
    {"MSAA", "MSAA", 4, [] { return IndexOf(kMsaa, S().msaa); }, [](int i) { S().msaa = kMsaa[i]; },
     [](int i) -> std::string { return i ? std::to_string(kMsaa[i]) + "x" : "Off"; }},
    {"ANISO", "Anisotropy", 5, [] { return IndexOf(kAniso, S().aniso); },
     [](int i) { S().aniso = kAniso[i]; },
     [](int i) -> std::string { return i ? std::to_string(kAniso[i]) + "x" : "Off"; }},
    {"ASYNCSHADERS", "Background shaders", 2, [] { return int(S().async_shaders); },
     [](int i) { S().async_shaders = i != 0; }, nullptr},
    {"MOTIONBLUR", "Motion blur", 2, [] { return int(options::motion_blur); },
     [](int i) { options::motion_blur = i != 0; }, nullptr},
    {"FOV", "Field of view", 13, [] { return Nearest(kFovs, options::fov); }, [](int i) { options::fov = kFovs[i]; },
     [](int i) -> std::string { return i ? std::to_string(kFovs[i]) : "Game's (70)"; }},
    {"CUSTOMTEX", "Custom textures", 2, [] { return int(S().custom_textures); },
     [](int i) { S().custom_textures = i != 0; }, nullptr},
};

const Item kGame[] = {
    {"LANGUAGE", "Language (restart)", 1,
     [] {
         std::vector<app::GameLanguage> list = app::LanguageFiles();
         for (size_t i = 0; i < list.size(); i++)
             if (list[i].id == S().language) return int(i) + 1;
         return S().language ? -1 : 0;
     },
     [](int i) { S().language = i ? app::LanguageFiles()[i - 1].id : 0; },
     [](int i) -> std::string { return i ? app::LanguageFiles()[i - 1].name : "System"; },
     [] { return int(app::LanguageFiles().size()) + 1; }},
    {"MOUSESENS", "Mouse sensitivity", 14, [] { return Nearest(kSens, options::mouse_sensitivity); },
     [](int i) { options::mouse_sensitivity = kSens[i]; },
     [](int i) -> std::string {
         char s[16];
         std::snprintf(s, sizeof(s), "%.2f", kSens[i] / 100.0);
         return s;
     }},
    {"FASTWALK", "Fast walking", 2, [] { return int(options::fast_walking); },
     [](int i) { options::fast_walking = i != 0; }, nullptr},
    {"BUTTONICONS", "Button icons", 4, [] { return int(std::min<uint32_t>(options::button_icons, 3)); },
     [](int i) { options::button_icons = uint32_t(i); }, [](int i) -> std::string { return kIconNames[i]; }},
    {"SKIPINTRO", "Skip intro", 2, [] { return int(options::skip_intro); },
     [](int i) { options::skip_intro = i != 0; }, nullptr},
    {"AUDIOOUT", "Audio output", 4, [] { return IndexOf(kOutputs, S().audio_output); },
     [](int i) {
         S().audio_output = kOutputs[i];
         audio::SetOutputMode(kOutputs[i]);
     },
     [](int i) -> std::string { return kOutputNames[i]; }},
    {"FOCUSPAUSE", "Pause in background", 2, [] { return int(S().pause_on_focus_loss); },
     [](int i) { S().pause_on_focus_loss = i != 0; }, nullptr},
    {"ACHPOPUP", "Achievement pop-up", 2, [] { return int(S().achievement_popup); },
     [](int i) { S().achievement_popup = i != 0; }, nullptr},
};

const Item kSubtitles[] = {
    {"SUBSIZE", "Size", 7, [] { return Nearest(kSubtitleSizes, options::subtitle_size); },
     [](int i) { options::subtitle_size = kSubtitleSizes[i]; },
     [](int i) -> std::string { return std::to_string(kSubtitleSizes[i]) + "%"; }},
    {"SUBCENTER", "Centered", 2, [] { return int(options::subtitle_center); },
     [](int i) { options::subtitle_center = i != 0; }, nullptr},
};

const Item kAccessibility[] = {
    {"COLORBLIND", "Color blind mode", 4, [] { return int(std::min<uint32_t>(S().colour_blind, 3)); },
     [](int i) { S().colour_blind = uint32_t(i); }, [](int i) -> std::string { return kColorBlindNames[i]; }},
};

struct Page {
    const char* window;
    const char* heading;
    const Item* items;
    int count;
};
const Page kPages[] = {
    {"recomp_display", "DISPLAY", kDisplay, int(std::size(kDisplay))},
    {"recomp_graphics", "GRAPHICS", kGraphics, int(std::size(kGraphics))},
    {"recomp_game", "GAME", kGame, int(std::size(kGame))},
    {"recomp_subtitles", "SUBTITLES", kSubtitles, int(std::size(kSubtitles))},
    {"recomp_accessibility", "ACCESSIBILITY", kAccessibility, int(std::size(kAccessibility))},
};

// last value written or read per page/item, -2 none yet
struct State {
    int written = -2;
};
State g_state[std::size(kPages)][8];
uint32_t g_opt = 0;
bool g_hdr_on = false;

void Add(Guest& g, uint32_t parent, std::initializer_list<std::pair<const char*, std::string>> values) {
    uint32_t window = NewChild(g, parent, "WINDOW", nullptr);
    if (!window)
        return;
    for (const auto& [key, value] : values) NewChild(g, window, key, value.c_str());
}

std::string Rgn(int x, int y, int w, int h) {
    return std::to_string(x) + ", " + std::to_string(y) + ", " + std::to_string(w) + ", " + std::to_string(h);
}

// a screen built like options_game
uint32_t NewScreen(Guest& g, uint32_t root, uint32_t like, const char* name, const char* heading) {
    uint32_t screen = NewChild(g, root, "WINDOW", name);
    if (!screen) return 0;
    uint32_t count = g.Virtual(like, kRegChildCount);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t child = g.Virtual(like, kRegChild, i);
        std::string key = g.Value(child, kRegGetName);
        if (key == "WINDOW" || key == "SCRIPT_CREATE" || key.rfind("ACCELLERATOR_", 0) == 0) continue;
        Copy(g, child, screen);
    }
    NewChild(g, screen, "ACCELLERATOR_1", "gui_cancel,,cg_prevmenu()");
    NewChild(g, screen, "ACCELLERATOR_2", "gui_back,,cg_prevmenu()");
    Add(g, screen, {{"CLASSNAME", "CubeText"}, {"TEXT", std::string("nc, ") + heading}, {"RGN", Rgn(0, 2, 20, 2)}});
    return screen;
}

uint32_t FindWindow(Guest& g, uint32_t root, const char* name, uint32_t* index = nullptr) {
    uint32_t count = g.Virtual(root, kRegChildCount);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t window = g.Virtual(root, kRegChild, i);
        if (g.Value(window) == name) {
            if (index) *index = i;
            return window;
        }
    }
    return 0;
}

}  // namespace

void AddMenus(Guest& g, uint32_t root) {
    // Main menu: adds EXIT, using the PC version's leftover quit_ask.
    for (const char* name : {"MainMenu_GotCheckpoint", "MainMenu_NoCheckpoint"}) {
        uint32_t index = 0;
        uint32_t menu = FindWindow(g, root, name, &index);
        if (!menu) continue;
        int last = -1;
        uint32_t count = g.Virtual(menu, kRegChildCount);
        for (uint32_t i = 0; i < count; i++) {
            uint32_t child = g.Virtual(menu, kRegChild, i);
            if (g.Value(child, kRegGetName) != "WINDOW") continue;
            uint32_t fields = g.Virtual(child, kRegChildCount);
            for (uint32_t f = 0; f < fields; f++) {
                uint32_t field = g.Virtual(child, kRegChild, f);
                if (g.Value(field, kRegGetName) == "RGN") last = std::max(last, std::atoi(g.Value(field).c_str() + 3));
            }
        }
        uint32_t copy = last < 0 ? 0 : NewChild(g, root, "WINDOW", name);
        if (!copy) continue;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t child = g.Virtual(menu, kRegChild, i);
            if (g.Value(child, kRegGetName) == "SCRIPT_CREATE") {
                NewChild(g, copy, ("CELLROW" + std::to_string(last + 1)).c_str(), "0 0 0 0 7 9 9 9 9 9 9 9 9 9 9 12 0 0 0 0");
                Add(g, copy, {{"CLASSNAME", "CubeButton"},
                              {"TEXT", "nc, EXIT"},
                              {"SCRIPT_PRESSED", "cg_submenu('quit_ask')"},
                              {"RGN", Rgn(0, last + 2, 20, 1)}});
            }
            Copy(g, child, copy);
        }
        g.Virtual(root, kRegDeleteChild, index);
    }

    // Options > Game: drops Select Storage Device.
    uint32_t game_index = 0;
    if (uint32_t game = FindWindow(g, root, "options_game", &game_index)) {
        if (uint32_t copy = NewChild(g, root, "WINDOW", "options_game")) {
            uint32_t count = g.Virtual(game, kRegChildCount);
            for (uint32_t i = 0; i < count; i++) {
                uint32_t child = g.Virtual(game, kRegChild, i);
                bool storage = g.Value(child, kRegGetName) == "WINDOW" &&
                               HasText(g, child, "LMENU_SELECT_STORAGE_DEVICE");
                if (!storage) Copy(g, child, copy);
            }
            g.Virtual(root, kRegDeleteChild, game_index);
        }
    }

    uint32_t main_index = 0;
    uint32_t main = FindWindow(g, root, "options_main", &main_index);
    uint32_t like = FindWindow(g, root, "options_game");
    if (!main || !like) {
        LOGR("recomp menu: no options_main or options_game to make the screens from");
        return;
    }
    // Options: adds RECOMP SETTINGS after GAME
    uint32_t copy = NewChild(g, root, "WINDOW", "options_main");
    if (!copy) return;
    uint32_t count = g.Virtual(main, kRegChildCount);
    int row = 4;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t child = g.Virtual(main, kRegChild, i);
        bool button = g.Value(child, kRegGetName) == "WINDOW" && !HasText(g, child, "MENU_OPTIONS_HEADING");
        if (!button) {
            Copy(g, child, copy);
            continue;
        }
        uint32_t made = NewChild(g, copy, "WINDOW", nullptr);
        uint32_t fields = g.Virtual(child, kRegChildCount);
        for (uint32_t f = 0; f < fields; f++) {
            uint32_t field = g.Virtual(child, kRegChild, f);
            if (g.Value(field, kRegGetName) == "RGN")
                NewChild(g, made, "RGN", Rgn(0, row, 20, 1).c_str());
            else
                Copy(g, field, made);
        }
        row += 2;
        if (HasText(g, child, "LMENU_GAME")) {
            Add(g, copy, {{"CLASSNAME", "CubeButton"},
                          {"ACCELLERATOR_3", "GUI_LEFT,,noop()"},
                          {"ACCELLERATOR_4", "GUI_RIGHT,,noop()"},
                          {"TEXT", "nc, RECOMP SETTINGS"},
                          {"SCRIPT_PRESSED", "cg_submenu('options_recomp')"},
                          {"RGN", Rgn(0, row, 20, 1)}});
            row += 2;
        }
    }
    g.Virtual(root, kRegDeleteChild, main_index);

    uint32_t hub = NewScreen(g, root, like, "options_recomp", "RECOMP SETTINGS");
    for (int p = 0; p < int(std::size(kPages)) && hub; p++) {
        std::string heading = kPages[p].heading;
        Add(g, hub, {{"CLASSNAME", "CubeButton"},
                     {"ACCELLERATOR_3", "GUI_LEFT,,noop()"},
                     {"ACCELLERATOR_4", "GUI_RIGHT,,noop()"},
                     {"TEXT", "nc, " + heading},
                     {"SCRIPT_PRESSED", std::string("cg_submenu('") + kPages[p].window + "')"},
                     {"RGN", Rgn(0, 5 + 2 * p, 20, 1)}});
    }
    for (const Page& page : kPages) {
        uint32_t screen = NewScreen(g, root, like, page.window, page.heading);
        if (!screen) continue;
        for (int i = 0; i < page.count; i++) {
            const Item& item = page.items[i];
            int y = 5 + 2 * i;
            std::string option = std::string("OPT\\RECOMP_") + item.id, group = item.id;
            std::string label = item.label;
            for (char& c : label) c = char(std::toupper(uint8_t(c)));
            Add(g, screen, {{"CLASSNAME", "CubeText"}, {"TEXT", "sc, " + label}, {"RGN", Rgn(1, y, 10, 1)}});
            Add(g, screen, {{"GROUP", group},
                            {"CLASSNAME", "CubeOptionButton"},
                            {"MIN", "0"},
                            {"MAX", std::to_string(Count(item) - 1)},
                            {"STEPS", std::to_string(std::max(Count(item) - 1, 1))},
                            {"RGN", Rgn(11, y, 8, 1)},
                            {"OPTION", option}});
            if (item.name) {
                Add(g, screen, {{"GROUP", group},
                                {"CLASSNAME", "CubeText"},
                                {"TEXT", "sc, \xA7R" + option + "_TEXT"},
                                {"ALWAYSPAINT", "true"},
                                {"RGN", Rgn(11, y, 8, 1)}});
            } else {
                Add(g, screen, {{"GROUP", group}, {"CLASSNAME", "CubeOptionMeter"}, {"RGN", Rgn(13, y, 4, 1)}, {"OPTION", option}});
                Add(g, screen, {{"GROUP", group}, {"CLASSNAME", "CubeText"}, {"TEXT", "sc, \xA7LMENU_OFF"}, {"RGN", Rgn(11, y, 2, 1)}});
                Add(g, screen, {{"GROUP", group}, {"CLASSNAME", "CubeText"}, {"TEXT", "sc, \xA7LMENU_ON"}, {"RGN", Rgn(17, y, 2, 1)}});
            }
        }
    }
    LOGR("recomp menu: Options has Recomp settings");
}

void ProfileLoaded() {
    for (auto& page : g_state)
        for (State& s : page) s.written = -2;  // profile values are older: settings win
}

void Sync(PPCContext& ctx, uint8_t* base, uint32_t opt) {
    if (!opt) return;
    std::unique_lock lock(app::UiLock(), std::try_to_lock);  // retried next update if busy
    if (!lock.owns_lock()) return;
    if (opt != g_opt) {
        g_opt = opt;
        ProfileLoaded();
    }
    if (g_hdr_on != gpu::HdrOn()) {  // its text changes with Windows' HDR
        g_hdr_on = !g_hdr_on;
        ProfileLoaded();
    }
    Guest g(ctx, base);
    bool changed = false;
    for (int p = 0; p < int(std::size(kPages)); p++) {
        const Page& page = kPages[p];
        for (int i = 0; i < page.count; i++) {
            const Item& item = page.items[i];
            State& state = g_state[p][i];
            std::string name = std::string("RECOMP_") + item.id;
            uint32_t node = g.Find(opt, name.c_str());
            if (!node) {
                node = NewChild(g, opt, name.c_str(), "0");
                state.written = -2;
                if (!node) continue;
            }
            int shown = int(std::lround(g.GetFloat(node)));
            int current = item.get();
            if (state.written != -2 && shown != state.written && shown >= 0 && shown < Count(item)) {
                item.set(shown);
                changed = true;
                current = item.get();
            }
            int value = current < 0 ? 0 : current;
            if (state.written == value && shown == value) continue;
            g.SetFloat(node, value);
            state.written = value;
            if (item.name) {
                std::string text_name = name + "_TEXT";
                uint32_t text = g.Find(opt, text_name.c_str());
                if (!text) text = NewChild(g, opt, text_name.c_str(), nullptr);
                std::string shown_text = current < 0 ? std::string("Custom") : item.name(current);
                if (text) {
                    g.Virtual(text, kRegSetValue, g.Str(shown_text.c_str()));
                    g.Release();
                }
            }
        }
    }
    if (changed) app::Save();
}

}  // namespace recomp_menu
