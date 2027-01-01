// Port-only options, saved in settings.toml and shown in the F10 menu
#pragma once

#include <cstdint>
#include <string>

struct PPCContext;

namespace options {

extern bool motion_blur;
extern uint32_t fov;  // degrees across 4:3, 0 = game default (70)
extern bool fps_counter;
extern bool skip_intro;
extern uint32_t mouse_sensitivity;  // hundredths of 0.022 degrees per count
extern uint32_t aspect_ratio;  // 0 auto, 1 16:9, 2 16:10, 3 21:9
extern uint32_t button_icons;  // 0 auto, 1 Xbox, 2 PlayStation, 3 keyboard
extern uint32_t subtitle_size;  // percent, 50 to 200
extern bool subtitle_center;
extern bool fast_walking;

}  // namespace options

namespace aspect {

float DisplayAspect();  // 0 when 16:9
void Apply();
float FrameAspect();
void WindowToFrame(float& x, float& y);  // window 0..1 to frame 0..1
void FrameToBox(float& x, float& y);     // frame to the centered 16:9 box
float ViewWidening();  // FOV tangent scale for frames narrower than 16:9

}  // namespace aspect

namespace pc_controls {

void Start(void* hwnd);

}  // namespace pc_controls

namespace menu_options {

uint32_t At(uint32_t window, double x, double y);  // the option under a menu point, 0 none
bool Focused(uint32_t window);
bool Aim(uint8_t* base, uint32_t window, uint32_t option, double x);  // for the next click, true when it changed
bool Drags(uint8_t* base, uint32_t window, uint32_t option);  // a slider

}  // namespace menu_options

namespace lifts {

uint32_t PlayerNumber();  // its object in the world, ~0 before the first view

}  // namespace lifts

namespace frame_time {

// host time of the frame for the mouse look, once a frame, else 0
double TakeLook();

}  // namespace frame_time

namespace fps_counter {

void SetFps(double fps);

}  // namespace fps_counter

namespace key_binds {

struct Action {
    const char* name;
    const char* label;
    uint16_t key;
};
constexpr int kCount = 25;
extern const Action kActions[kCount];

// Scan codes; F0-F4 mouse buttons, F8/F9 wheel
bool Ready();
uint16_t Key(int action);
uint16_t DefaultKey(int action);
void Set(int action, uint16_t key);  // swaps with an action already on the key
void ResetAll();
std::string Name(uint16_t key);
void Load(const void* table);  // migrates the old [keys] settings table to the profile
bool TakeSettingsSave();
void ApplyPending(PPCContext& ctx, uint8_t* base);
uint32_t Options();  // OPT registry, 0 before the profile loads

}  // namespace key_binds

namespace input {
struct Pad;
}

namespace guest_reg {
struct Guest;
}

namespace recomp_menu {

void AddMenus(guest_reg::Guest& g, uint32_t root);
void Sync(PPCContext& ctx, uint8_t* base, uint32_t opt);
void ProfileLoaded();

}  // namespace recomp_menu

namespace key_glyphs {

bool Keyboard();  // last input was keyboard or mouse
void NoteKeyboard();
void NotePad(const input::Pad& pad);
bool TakeTextsStale();
extern thread_local bool g_binding;  // the game is writing a binding's texts
extern thread_local bool g_legend;   // the game is drawing a menu's legend
uint16_t LegendButton(uint16_t key);  // the X or Y it presses while shown, or 0
void Start();
void BindingRead(PPCContext& ctx, uint8_t* base, const std::string& name, uint32_t table, uint16_t key);

}  // namespace key_glyphs
