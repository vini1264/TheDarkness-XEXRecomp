// F10 menu

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <atomic>
#include <cmath>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/app.h"
#include "core/input.h"
#include "audio/xaudio2.h"
#include "gpu/backend.h"
#include "game/menu.h"
#include "game/options.h"

namespace menu {

namespace {

std::atomic<bool> g_open{false};
std::atomic<int> g_capture{-1};  // -1 none
std::atomic<uint32_t> g_captured{0};  // 0xFFFF = Esc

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

// Key bindings window (Esc cancels)
bool KeyWindow(bool& shown) {
    static int cooldown = 0;  // ignore the capturing click
    bool changed = false;
    int waiting = g_capture;
    if (waiting >= 0) {
        uint32_t key = g_captured.exchange(0);
        if (key) {
            if (key != 0xFFFF) {
                key_binds::Set(waiting, uint16_t(key));
                changed = true;
            }
            g_capture = -1;
            waiting = -1;
            cooldown = 10;
        }
    }
    if (!shown) return changed;
    ImGui::SetNextWindowPos(ImVec2(440, 24), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Keyboard and mouse###keys", &shown, ImGuiWindowFlags_AlwaysAutoResize)) {
        if (!key_binds::Ready()) {
            ImGui::TextDisabled("The game makes its binds once it has started");
        } else {
            ImGui::TextDisabled("Click an action, then press its key or mouse button");
            ImGui::TextDisabled("Esc keeps the key it had; * a key moved from the default");
            ImGui::TextDisabled("The same keys as Options > Controls > Keyboard, kept in the profile");
            ImGui::BeginDisabled(waiting >= 0 || cooldown > 0);
            if (cooldown > 0) cooldown--;
            if (ImGui::BeginTable("keys", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
                ImGui::TableSetupColumn("action", ImGuiTableColumnFlags_WidthFixed, 330);
                ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthFixed, 150);
                for (int i = 0; i < key_binds::kCount; i++) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted(key_binds::kActions[i].label);
                    ImGui::TableNextColumn();
                    uint16_t key = key_binds::Key(i);
                    std::string text = i == waiting ? "Press a key..." : key_binds::Name(key);
                    if (key != key_binds::DefaultKey(i) && i != waiting) text += " *";
                    ImGui::PushID(i);
                    if (ImGui::Button(text.c_str(), ImVec2(-FLT_MIN, 0))) {
                        g_captured = 0;
                        g_capture = i;
                    }
                    ImGui::PopID();
                }
                ImGui::EndTable();
            }
            if (ImGui::Button("Default bindings")) {
                key_binds::ResetAll();
                changed = true;
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::TextDisabled("Esc (the pause menu) stays as it is");
        }
    }
    ImGui::End();
    if (!shown) g_capture = -1;
    return changed;
}

// last index is "Custom" (a value only in settings.toml)
template <typename T, int N>
bool ValueCombo(const char* label, T& setting, const T (&values)[N], const char* const (&names)[N], bool custom) {
    int index = custom ? N : 0;
    for (int i = 0; i < N; i++)
        if (setting == values[i]) index = i;
    const char* shown[N + 1];
    for (int i = 0; i < N; i++) shown[i] = names[i];
    shown[N] = "Custom (settings file)";
    if (!ImGui::Combo(label, &index, shown, custom ? N + 1 : N) || index >= N) return false;
    setting = values[index];
    return true;
}

bool RuntimeSettings() {
    app::Settings& s = app::Get();  // caller holds UiLock
    bool changed = false;

    ImGui::SeparatorText("Display");
    {
        std::vector<app::Monitor> monitors = app::Monitors();
        int current = app::MonitorIndex(monitors);
        if (ImGui::BeginCombo("Monitor", current >= 0 ? app::MonitorName(monitors[current]).c_str() : "")) {
            for (int i = 0; i < int(monitors.size()); i++) {
                if (ImGui::Selectable(app::MonitorName(monitors[i]).c_str(), i == current) && i != current) {
                    s.monitor = monitors[i].device;
                    app::ApplyDisplay();
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SetItemTooltip("The monitor the game shows on, by its Windows number and desktop resolution");
        static const char* const kModes[] = {"Fullscreen", "Borderless", "Windowed"};
        int mode = int(s.display_mode);
        if (ImGui::Combo("Display mode", &mode, kModes, 3)) {
            s.display_mode = app::DisplayMode(mode);
            app::ApplyDisplay();
            changed = true;
        }
        std::vector<app::Mode> sizes = app::Resolutions();
        auto name = [](const app::Mode& m) { return std::to_string(m.width) + " x " + std::to_string(m.height); };
        std::string shown = s.width && s.height ? name({s.width, s.height}) : "Desktop";
        bool listed = !(s.width && s.height);
        for (const app::Mode& m : sizes) listed |= m.width == s.width && m.height == s.height;
        if (!listed) shown += " (custom)";
        if (ImGui::BeginCombo("Resolution", shown.c_str())) {
            for (int i = -1; i < int(sizes.size()); i++) {
                app::Mode m = i < 0 ? app::Mode{0, 0} : sizes[i];
                bool current = m.width == s.width && m.height == s.height;
                if (ImGui::Selectable(i < 0 ? "Desktop" : name(m).c_str(), current) && !current) {
                    s.width = m.width;
                    s.height = m.height;
                    app::ApplyDisplay();
                    changed = true;
                }
                if (current) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::SetItemTooltip("Desktop is the monitor's own; the others are the sizes it has display modes for");
        changed |= ImGui::Checkbox("VSync", &s.vsync);
        const bool hdr = gpu::HdrOn();
        ImGui::BeginDisabled(!hdr);
        changed |= ImGui::Checkbox("HDR", &s.hdr_output);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_ForTooltip))
            ImGui::SetTooltip("%s", hdr ? "Brighter highlights, up to the monitor's peak"
                                        : "Needs an HDR monitor with HDR turned on in Windows' display settings");
        static const uint32_t kCaps[] = {30, 60, 120, 144, app::kFpsCapRefresh, app::kFpsCapVrr, 0};
        static const char* const kCapNames[] = {"30", "60", "120", "144", "Monitor refresh rate",
                                                "Under monitor refresh rate (G-Sync, FreeSync)", "Unlimited"};
        changed |= ValueCombo("Frame rate limit", s.fps_cap, kCaps, kCapNames, true);
    }

    ImGui::SeparatorText("Graphics");
    {
        static const char* const kRenderers[] = {"Direct3D 11", "Direct3D 12", "Vulkan"};
        if (ImGui::BeginCombo("Renderer", kRenderers[uint32_t(s.renderer) % 3])) {
            for (uint32_t r = 0; r < 3; r++) {
                if (!gpu::Supported(app::Renderer(r))) continue;
                if (ImGui::Selectable(kRenderers[r], uint32_t(s.renderer) == r) && uint32_t(s.renderer) != r) {
                    s.renderer = app::Renderer(r);
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }
        int percent = int(s.render_percent);
        if (ImGui::SliderInt("Render resolution", &percent, 50, 400, "%d%%")) s.render_percent = uint32_t(percent);
        changed |= ImGui::IsItemDeactivatedAfterEdit();
        static const uint32_t kMsaa[] = {0, 2, 4, 8};
        static const char* const kMsaaNames[] = {"Off", "2x", "4x", "8x"};
        changed |= ValueCombo("MSAA", s.msaa, kMsaa, kMsaaNames, false);
        static const uint32_t kAniso[] = {0, 2, 4, 8, 16};
        static const char* const kAnisoNames[] = {"As the game asks", "2x", "4x", "8x", "16x"};
        changed |= ValueCombo("Anisotropic filtering", s.aniso, kAniso, kAnisoNames, false);
        changed |= ImGui::Checkbox("Build shaders in the background", &s.async_shaders);
        ImGui::SetItemTooltip("A draw whose shaders are still being built is skipped instead of waited for");
    }

    ImGui::SeparatorText("Audio");
    {
        static const uint32_t kOutputs[] = {audio::kOutputAuto, audio::kOutputStereo, audio::kOutputSurround,
                                            audio::kOutputMono};
        static const char* const kOutputNames[] = {"Automatic", "Stereo", "Surround", "Mono"};
        if (ValueCombo("Output", s.audio_output, kOutputs, kOutputNames, false)) {
            audio::SetOutputMode(s.audio_output);
            changed = true;
        }
        changed |= ImGui::Checkbox("Pause when the window is in the background", &s.pause_on_focus_loss);
    }

    ImGui::SeparatorText("Textures");
    {
        changed |= ImGui::Checkbox("Custom textures (textures\\replacement)", &s.custom_textures);
        changed |= ImGui::Checkbox("Dump textures (textures\\dumps)", &s.dump_textures);
        static const uint32_t kFormats[] = {0, 1};
        static const char* const kFormatNames[] = {"PNG", "DDS"};
        changed |= ValueCombo("Dump format", s.texture_dump_format, kFormats, kFormatNames, false);
    }
    return changed;
}

}  // namespace

bool Message(void*, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result) {
    if (g_capture >= 0 && wp != VK_F10) {
        if (uint32_t key = KeyOf(msg, wp, lp)) {
            g_captured = key;
            *result = 0;
            return true;
        }
    }
    // Take F10 so Windows skips its window menu
    if (wp != VK_F10) return false;
    switch (msg) {
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN:
            if (!(lp & (1 << 30))) g_open = !g_open;  // skip repeats
            if (!g_open) g_capture = -1;
            input::FreeMouse(g_open);
            *result = 0;
            return true;
        case WM_KEYUP:
        case WM_SYSKEYUP:
            *result = 0;
            return true;
    }
    return false;
}

bool Open() { return g_open; }

void Pad(int, input::Pad& pad) {
    key_glyphs::NotePad(pad);
    if (!g_open) return;
    const bool connected = pad.connected;
    pad = input::Pad{};
    pad.connected = connected;
}

void Ui(double fps) {
    fps_counter::SetFps(fps);
    if (key_binds::TakeSettingsSave()) app::Save();
    if (!g_open) return;
    ImGui::SetNextWindowPos(ImVec2(24, 24), ImGuiCond_FirstUseEver);
    bool open = true;
    static const std::string title = [] {
        char utf8[256] = {};
        WideCharToMultiByte(CP_UTF8, 0, app::kGame.title, -1, utf8, sizeof(utf8) - 1, nullptr, nullptr);
        return std::string(utf8) + "###menu";
    }();
    if (ImGui::Begin(title.c_str(), &open, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("%.1f FPS", fps);
        ImGui::TextDisabled("F10 closes this menu");

        bool changed = RuntimeSettings();
        ImGui::SeparatorText("Port options");
        changed |= ImGui::Checkbox("Motion blur", &options::motion_blur);
        {
            static const char* const kAspects[] = {"Auto", "16:9", "16:10", "21:9"};
            int aspect_ratio = int(std::min<uint32_t>(options::aspect_ratio, 3));
            if (ImGui::Combo("Aspect ratio", &aspect_ratio, kAspects, 4)) {
                options::aspect_ratio = uint32_t(aspect_ratio);
                aspect::Apply();
                changed = true;
            }
            ImGui::SetItemTooltip("The screen's shape the game draws: Auto takes the resolution's, or one of these with bars "
                                  "around it. Wider sees more to the sides; the menus and the HUD stay 16:9");
        }
        {
            bool custom = options::fov != 0;
            if (ImGui::Checkbox("Custom field of view", &custom)) {
                options::fov = custom ? 70 : 0;
                changed = true;
            }
            ImGui::SetItemTooltip("Off keeps the game's own 70 degrees");
            if (custom) {
                int fov = int(options::fov);
                if (ImGui::SliderInt("Field of view", &fov, 50, 110, "%d degrees")) options::fov = uint32_t(fov);
                changed |= ImGui::IsItemDeactivatedAfterEdit();
                ImGui::SetItemTooltip("Measured across a 4:3 screen, as the game does: 70 is 86 across 16:9");
            }
        }
        changed |= ImGui::Checkbox("FPS counter", &options::fps_counter);
        ImGui::SetItemTooltip("The frame rate in the top left corner, drawn by the game's engine");
        {
            float sens = options::mouse_sensitivity / 100.0f;
            if (ImGui::SliderFloat("Mouse sensitivity", &sens, 0.1f, 10.0f, "%.2f", ImGuiSliderFlags_Logarithmic))
                options::mouse_sensitivity = uint32_t(std::lround(sens * 100.0f));
            changed |= ImGui::IsItemDeactivatedAfterEdit();
            ImGui::SetItemTooltip("Raw mouse input, no acceleration: 0.022 degrees a count at 1.00 (as most PC "
                                  "shooters). The game's own look inversion applies");
        }
        {
            static const char* const kIcons[] = {"Auto", "Xbox", "PlayStation"};
            int icons = int(std::min<uint32_t>(options::button_icons, 2));
            if (ImGui::Combo("Button icons", &icons, kIcons, 3)) {
                options::button_icons = uint32_t(icons);
                changed = true;
            }
            ImGui::SetItemTooltip("The controller buttons shown by the game: Auto follows the controller in use");
        }
        {
            int size = int(options::subtitle_size);
            if (ImGui::SliderInt("Subtitle size", &size, 50, 200, "%d%%", ImGuiSliderFlags_AlwaysClamp))
                options::subtitle_size = uint32_t(size);
            changed |= ImGui::IsItemDeactivatedAfterEdit();
        }
        changed |= ImGui::Checkbox("Centered subtitles", &options::subtitle_center);
        ImGui::SetItemTooltip("Off keeps the dialogue on the left, as the game has it; cutscenes are always centered");
        {
            uint32_t& language = app::Get().language;
            const char* shown = "System language";
            for (const app::GameLanguage& l : app::LanguageFiles())
                if (l.id == language) shown = l.name;
            if (ImGui::BeginCombo("Language", shown)) {
                if (ImGui::Selectable("System language", language == 0)) {
                    language = 0;
                    changed = true;
                }
                for (const app::GameLanguage& l : app::LanguageFiles()) {
                    if (ImGui::Selectable(l.name, l.id == language)) {
                        language = l.id;
                        changed = true;
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::SetItemTooltip("The game's text and subtitles, from the next start. English when the game doesn't "
                                  "have the system language");
        }
        changed |= ImGui::Checkbox("Fast walking", &options::fast_walking);
        ImGui::SetItemTooltip("Walking straight is as fast as walking diagonally, 41%% faster than the game's. "
                              "Campaign only");
        changed |= ImGui::Checkbox("Skip intro", &options::skip_intro);
        ImGui::SetItemTooltip("Next boot goes straight to the main menu: no legal screen, warnings or logo videos");
        changed |= ImGui::Checkbox("Achievement pop-up", &app::Get().achievement_popup);
        ImGui::SetItemTooltip("An unlocked achievement shows its picture and name at the bottom of the screen");

        ImGui::SeparatorText("System link");
        {
            std::string& join = app::Get().join_ip;
            char text[128] = {};
            join.copy(text, sizeof(text) - 1);
            if (ImGui::InputTextWithHint("Host address", "IP or name, empty on the LAN", text, sizeof(text)))
                join = text;
            changed |= ImGui::IsItemDeactivatedAfterEdit();
            ImGui::SetItemTooltip("To join a host on another network (internet or a VPN): its IP address, then "
                                  "Multiplayer > System Link > Join Game. The host leaves this empty and lets UDP "
                                  "ports 1000, 1001 and 28000 in (a forward on its router, for the internet)");
            ImGui::SameLine();
            if (ImGui::SmallButton("Clear") && !join.empty()) {
                join.clear();
                changed = true;
            }
        }

        static bool keys = false;
        if (ImGui::Button(keys ? "Keyboard and mouse (open)" : "Keyboard and mouse...")) keys = !keys;
        ImGui::SetItemTooltip("Picks the PC keys and mouse buttons of the game's actions");
        changed |= KeyWindow(keys);

        if (changed) app::Save();  // caller holds UiLock

        ImGui::Separator();
        if (ImGui::Button("Close")) open = false;
    }
    ImGui::End();
    if (!open) {
        g_capture = -1;
        g_open = false;
        input::FreeMouse(false);
    }
}

}  // namespace menu
