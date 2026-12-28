#pragma once
#include <cstdint>

namespace input {

// XINPUT_GAMEPAD report, triggers 0-255, sticks y up
struct Pad {
    bool connected = false;
    bool playstation = false;
    uint16_t buttons = 0;
    uint8_t left_trigger = 0;
    uint8_t right_trigger = 0;
    int16_t lx = 0;
    int16_t ly = 0;
    int16_t rx = 0;
    int16_t ry = 0;
};

enum Button : uint16_t {
    kDpadUp = 0x0001,
    kDpadDown = 0x0002,
    kDpadLeft = 0x0004,
    kDpadRight = 0x0008,
    kStart = 0x0010,
    kBack = 0x0020,
    kLeftThumb = 0x0040,
    kRightThumb = 0x0080,
    kLeftShoulder = 0x0100,
    kRightShoulder = 0x0200,
    kA = 0x1000,
    kB = 0x2000,
    kX = 0x4000,
    kY = 0x8000,
};

void Init();  // before boot
uint16_t HeldOnAnyController();
Pad HeldOnAnyControllerPad();
bool AnyConnected();
bool PadConnected(int slot);  // slot 0-3
Pad Poll(int port);
int KeyboardPort();  // -1 none
int ControllerSlot(uint32_t sdl_id);  // the slot an SDL joystick id holds, -1 for none
void Rumble(int port, uint16_t left, uint16_t right);

enum KeyFlag : uint16_t { kKeyDown = 0x1, kKeyUp = 0x2, kKeyRepeat = 0x4 };

struct Keystroke {
    uint16_t vk = 0;
    uint16_t unicode = 0;
    uint16_t flags = 0;
};

void NoteKey(uint32_t msg, uintptr_t wp, intptr_t lp);
bool TakeKeystroke(Keystroke& out);  // false when empty

// Native PC keyboard/mouse: set 1 scan codes and raw mouse counts
enum PcKey : uint16_t {
    kExtended = 0x100,
    kMouseLeft = 0x1000,
    kMouseRight,
    kMouseMiddle,
    kMouse4,
    kMouse5,
    kWheelUp,
    kWheelDown,
};
struct PcEvent {
    uint16_t key = 0;
    bool down = false;
    uint16_t unicode = 0;  // 0 none
};
void UsePcControls(bool on);
void FreeMouse(bool free);
bool MouseHeld();
// cursor shown and free, input still to the game
void ShowCursor(bool show);
bool CursorShown();
void CenterCursor();
// 0..1 in the client area
bool CursorInWindow(float& x, float& y);
float WindowAspect();  // 0 without a window
bool TakePcEvent(PcEvent& out);  // keys released on focus loss
// host clock in seconds, as the time of mouse packets
double HostTime();
// the motion up to a host time, spread evenly between packets; right and down positive
void TakeMouseMotion(double until, double& dx, double& dy);
bool DropMouseMotion();  // false if there was none
// true when handled
bool PcMessage(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);
void AttachWindow(void* hwnd);

}  // namespace input
