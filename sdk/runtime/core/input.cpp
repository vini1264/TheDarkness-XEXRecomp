// Controllers via SDL
#include "core/input.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <mutex>
#include <utility>

#include <SDL3/SDL.h>

#include "app/app.h"
#include "core/log.h"

namespace input {

namespace {

// lowest free port, kept until unplugged
std::mutex g_lock;
bool g_sdl = false;
SDL_Gamepad* g_pads[4] = {};

void AddPad(SDL_JoystickID id) {
    for (SDL_Gamepad* pad : g_pads)
        if (pad && SDL_GetGamepadID(pad) == id) return;
    SDL_Gamepad** slot = std::find(std::begin(g_pads), std::end(g_pads), nullptr);
    if (slot == std::end(g_pads)) return;
    *slot = SDL_OpenGamepad(id);
    const char* name = *slot ? SDL_GetGamepadName(*slot) : SDL_GetError();
    LOGR("input: controller %d %s: %s", int(slot - g_pads) + 1, *slot ? "plugged in" : "failed to open", name ? name : "");
}

void RemovePad(SDL_JoystickID id) {
    for (int i = 0; i < 4; i++) {
        if (!g_pads[i] || SDL_GetGamepadID(g_pads[i]) != id) continue;
        SDL_CloseGamepad(g_pads[i]);
        g_pads[i] = nullptr;
        LOGR("input: controller %d unplugged", i + 1);
    }
}

// at most once per ms
void UpdatePads() {
    static uint64_t last = 0;
    uint64_t now = SDL_GetTicks();
    if (!g_sdl || now == last) return;
    last = now;
    SDL_PumpEvents();
    SDL_Event e;
    while (SDL_PeepEvents(&e, 1, SDL_GETEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST) == 1) {
        if (e.type == SDL_EVENT_GAMEPAD_ADDED) AddPad(e.gdevice.which);
        else if (e.type == SDL_EVENT_GAMEPAD_REMOVED) RemovePad(e.gdevice.which);
    }
}

bool PlayStation(SDL_Gamepad* pad) {
    SDL_GamepadType type = SDL_GetGamepadType(pad);
    return type == SDL_GAMEPAD_TYPE_PS3 || type == SDL_GAMEPAD_TYPE_PS4 || type == SDL_GAMEPAD_TYPE_PS5;
}

SDL_Gamepad* PadOn(int port) {
    int slot = port >= 0 && port < app::kPorts ? app::Get().players[port].pad : -1;
    return slot >= 0 ? g_pads[slot] : nullptr;
}

// square gate corners onto the 360 pad's round one
void Round(int16_t& x, int16_t& y) {
    float fx = x;
    float fy = y;
    float length = std::sqrt(fx * fx + fy * fy);
    if (length <= 32767.0f) return;
    float scale = 32767.0f / length;
    x = int16_t(std::lround(fx * scale));
    y = int16_t(std::lround(fy * scale));
}

Pad Read(SDL_Gamepad* pad) {
    Pad p;
    p.playstation = PlayStation(pad);
    p.connected = true;
    constexpr std::pair<SDL_GamepadButton, uint16_t> kButtons[] = {
        {SDL_GAMEPAD_BUTTON_DPAD_UP, kDpadUp},
        {SDL_GAMEPAD_BUTTON_DPAD_DOWN, kDpadDown},
        {SDL_GAMEPAD_BUTTON_DPAD_LEFT, kDpadLeft},
        {SDL_GAMEPAD_BUTTON_DPAD_RIGHT, kDpadRight},
        {SDL_GAMEPAD_BUTTON_START, kStart},
        {SDL_GAMEPAD_BUTTON_BACK, kBack},
        {SDL_GAMEPAD_BUTTON_LEFT_STICK, kLeftThumb},
        {SDL_GAMEPAD_BUTTON_RIGHT_STICK, kRightThumb},
        {SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, kLeftShoulder},
        {SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, kRightShoulder},
        {SDL_GAMEPAD_BUTTON_SOUTH, kA},
        {SDL_GAMEPAD_BUTTON_EAST, kB},
        {SDL_GAMEPAD_BUTTON_WEST, kX},
        {SDL_GAMEPAD_BUTTON_NORTH, kY}};
    for (auto [button, mask] : kButtons)
        if (SDL_GetGamepadButton(pad, button)) p.buttons |= mask;
    auto axis = [&](SDL_GamepadAxis a) { return int(SDL_GetGamepadAxis(pad, a)); };
    p.left_trigger = uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER), 0) >> 7);
    p.right_trigger = uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), 0) >> 7);
    // y is down; -32768 has no positive
    p.lx = int16_t(axis(SDL_GAMEPAD_AXIS_LEFTX));
    p.ly = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_LEFTY));
    p.rx = int16_t(axis(SDL_GAMEPAD_AXIS_RIGHTX));
    p.ry = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_RIGHTY));
    Round(p.lx, p.ly);
    Round(p.rx, p.ry);
    return p;
}

}  // namespace

void Init() {
    if (g_sdl) return;
    // HIDAPI for PlayStation/Switch; SDL's own thread for device events
    SDL_SetHint(SDL_HINT_JOYSTICK_THREAD, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_WGI, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "0");
    SDL_SetHint(SDL_HINT_XINPUT_ENABLED, "0");
    SDL_SetHint(SDL_HINT_JOYSTICK_DIRECTINPUT, "0");
    if (!SDL_Init(SDL_INIT_GAMEPAD)) {
        LOGE("input: SDL failed to start, no controllers: %s", SDL_GetError());
        return;
    }
    int v = SDL_GetVersion();
    LOGR("input: SDL %d.%d.%d", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v), SDL_VERSIONNUM_MICRO(v));
    std::lock_guard lock(g_lock);
    g_sdl = true;
    int count = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
        for (int i = 0; i < count; i++) AddPad(ids[i]);
        SDL_free(ids);
    }
}

Pad Poll(int port) {
    Pad p;
    {
        std::lock_guard lock(g_lock);
        UpdatePads();
        if (SDL_Gamepad* pad = PadOn(port)) {
            p = Read(pad);
        }
    }
    // keyboard port never reads as unplugged
    if (port == KeyboardPort()) p.connected = true;
    if (app::kGame.pad) app::kGame.pad(port, p);
    return p;
}

uint16_t HeldOnAnyController() {
    constexpr std::pair<SDL_GamepadButton, uint16_t> kFaceButtons[] = {
        {SDL_GAMEPAD_BUTTON_SOUTH, kA},
        {SDL_GAMEPAD_BUTTON_EAST, kB},
        {SDL_GAMEPAD_BUTTON_WEST, kX},
        {SDL_GAMEPAD_BUTTON_NORTH, kY}};
    std::lock_guard lock(g_lock);
    UpdatePads();
    uint16_t held = 0;
    for (SDL_Gamepad* pad : g_pads)
        for (auto [button, mask] : kFaceButtons)
            if (pad && SDL_GetGamepadButton(pad, button)) held |= mask;
    return held;
}

Pad HeldOnAnyControllerPad() {
    std::lock_guard lock(g_lock);
    UpdatePads();
    Pad held;
    for (SDL_Gamepad* pad : g_pads) {
        if (!pad) continue;
        Pad p = Read(pad);
        held.connected = true;
        held.buttons |= p.buttons;
        held.left_trigger = std::max(held.left_trigger, p.left_trigger);
        held.right_trigger = std::max(held.right_trigger, p.right_trigger);
    }
    return held;
}

bool AnyConnected() {
    std::lock_guard lock(g_lock);
    UpdatePads();
    return std::any_of(std::begin(g_pads), std::end(g_pads), [](SDL_Gamepad* pad) { return pad != nullptr; });
}

bool PadConnected(int slot) {
    std::lock_guard lock(g_lock);
    UpdatePads();
    return slot >= 0 && slot < 4 && g_pads[slot];
}

void Rumble(int port, uint16_t left, uint16_t right) {
    if (app::kGame.rumble) app::kGame.rumble(port, left, right);
    std::lock_guard lock(g_lock);
    if (SDL_Gamepad* pad = PadOn(port)) SDL_RumbleGamepad(pad, left, right, 0);
}

int KeyboardPort() {
    for (int port = 0; port < app::kPorts; port++)
        if (app::Get().players[port].keyboard) return port;
    return -1;
}

int ControllerSlot(uint32_t sdl_id) {
    std::lock_guard lock(g_lock);
    for (int i = 0; i < 4; i++)
        if (g_pads[i] && SDL_GetGamepadID(g_pads[i]) == sdl_id) return i;
    return -1;
}

}  // namespace input
