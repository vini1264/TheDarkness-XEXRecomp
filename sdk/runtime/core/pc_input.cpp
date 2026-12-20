// Native keyboard/mouse: scan codes and raw input
#include "core/input.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <atomic>
#include <bitset>
#include <deque>
#include <mutex>

#include "core/log.h"

namespace input {

namespace {

constexpr size_t kMaxEvents = 256;
constexpr UINT kHoldChanged = WM_APP + 0x4D;

std::atomic<bool> g_on = false;
std::atomic<bool> g_free = false;
std::atomic<bool> g_held = false;
std::atomic<bool> g_shown = false;
std::atomic<HWND> g_hwnd = nullptr;

std::mutex g_lock;
std::deque<PcEvent> g_events;
std::bitset<0x1100> g_down;
int64_t g_dx = 0, g_dy = 0;

void Push(uint16_t key, bool down, uint16_t unicode = 0) {
    if (key < g_down.size()) {
        if (g_down[key] == down && key < kWheelUp) return;
        g_down[key] = down;
    }
    if (g_events.size() == kMaxEvents) g_events.pop_front();
    g_events.push_back({key, down, unicode});
}

// under g_lock: release everything (focus lost)
void ReleaseAll() {
    for (uint16_t k = 0; k < g_down.size(); k++)
        if (g_down[k]) Push(k, false);
    g_dx = g_dy = 0;
}

uint16_t Unicode(UINT vk, UINT scan) {
    BYTE state[256];
    if (!GetKeyboardState(state)) return 0;
    wchar_t c[2] = {};
    return ToUnicode(vk, scan, state, c, 2, 0x4) == 1 ? uint16_t(c[0]) : 0;
}

void ApplyHold(HWND hwnd) {
    bool hold = g_on && !g_free && GetForegroundWindow() == hwnd && !IsIconic(hwnd);
    if (hold && g_shown) {
        ClipCursor(nullptr);
        SetCursor(LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)));
    } else if (hold) {
        RECT r;
        GetClientRect(hwnd, &r);
        MapWindowPoints(hwnd, nullptr, reinterpret_cast<POINT*>(&r), 2);
        ClipCursor(&r);
        SetCursor(nullptr);
    } else if (g_held) {
        ClipCursor(nullptr);
        SetCursor(LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)));
        POINT p;
        GetCursorPos(&p);
        SetCursorPos(p.x, p.y);
    }
    if (g_held != hold) {
        std::lock_guard lock(g_lock);
        if (!hold) ReleaseAll();
        g_held = hold;
    }
}

void PostHold() {
    if (HWND hwnd = g_hwnd) PostMessageW(hwnd, kHoldChanged, 0, 0);
}

void RawMouse(const RAWMOUSE& m) {
    std::lock_guard lock(g_lock);
    if (!(m.usFlags & MOUSE_MOVE_ABSOLUTE)) {  // ignore absolute positions (tablets, RDP)
        g_dx += m.lLastX;
        g_dy += m.lLastY;
    }
    constexpr std::pair<USHORT, USHORT> kButtons[] = {
        {RI_MOUSE_LEFT_BUTTON_DOWN, RI_MOUSE_LEFT_BUTTON_UP},     {RI_MOUSE_RIGHT_BUTTON_DOWN, RI_MOUSE_RIGHT_BUTTON_UP},
        {RI_MOUSE_MIDDLE_BUTTON_DOWN, RI_MOUSE_MIDDLE_BUTTON_UP}, {RI_MOUSE_BUTTON_4_DOWN, RI_MOUSE_BUTTON_4_UP},
        {RI_MOUSE_BUTTON_5_DOWN, RI_MOUSE_BUTTON_5_UP}};
    for (uint16_t i = 0; i < 5; i++) {
        if (m.usButtonFlags & kButtons[i].first) Push(uint16_t(kMouseLeft + i), true);
        if (m.usButtonFlags & kButtons[i].second) Push(uint16_t(kMouseLeft + i), false);
    }
    if (m.usButtonFlags & RI_MOUSE_WHEEL) {
        int notches = SHORT(m.usButtonData) / WHEEL_DELTA;
        for (; notches > 0; notches--) Push(kWheelUp, true);
        for (; notches < 0; notches++) Push(kWheelDown, true);
    }
}

}  // namespace

void UsePcControls(bool on) {
    if (g_on.exchange(on) != on) {
        LOGR("input: PC keyboard and mouse %s", on ? "on" : "off");
        PostHold();
    }
}

void FreeMouse(bool free) {
    if (g_free.exchange(free) != free) PostHold();
}

bool MouseHeld() { return g_held; }

void ShowCursor(bool show) {
    if (g_shown.exchange(show) != show) PostHold();
}

float WindowAspect() {
    HWND hwnd = g_hwnd;
    RECT r;
    if (!hwnd || !GetClientRect(hwnd, &r) || r.bottom <= 0) return 0;
    return float(r.right) / float(r.bottom);
}

bool CursorShown() { return g_shown; }

bool CursorInWindow(float& x, float& y) {
    HWND hwnd = g_hwnd;
    if (!hwnd) return false;
    POINT p;
    RECT r;
    if (!GetCursorPos(&p) || !ScreenToClient(hwnd, &p) || !GetClientRect(hwnd, &r) || r.right <= 0 || r.bottom <= 0)
        return false;
    x = float(p.x) / float(r.right);
    y = float(p.y) / float(r.bottom);
    return true;
}

bool TakePcEvent(PcEvent& out) {
    std::lock_guard lock(g_lock);
    if (g_events.empty()) return false;
    out = g_events.front();
    g_events.pop_front();
    return true;
}

void TakeMouseMotion(int32_t& dx, int32_t& dy) {
    std::lock_guard lock(g_lock);
    dx = int32_t(g_dx);
    dy = int32_t(g_dy);
    g_dx = g_dy = 0;
}

void AttachWindow(void* window) {
    HWND hwnd = static_cast<HWND>(window);
    g_hwnd = hwnd;
    RAWINPUTDEVICE mouse{0x01, 0x02, 0, hwnd};
    if (!RegisterRawInputDevices(&mouse, 1, sizeof(mouse)))
        LOGE("input: raw mouse input refused (%lu)", GetLastError());
}

bool PcMessage(void* window, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result) {
    HWND hwnd = static_cast<HWND>(window);
    switch (msg) {
        case WM_INPUT: {
            if (!g_held) break;
            RAWINPUT raw;
            UINT size = sizeof(raw);
            if (GetRawInputData(reinterpret_cast<HRAWINPUT>(lp), RID_INPUT, &raw, &size, sizeof(RAWINPUTHEADER)) !=
                    UINT(-1) && raw.header.dwType == RIM_TYPEMOUSE)
                RawMouse(raw.data.mouse);
            break;
        }
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN:
        case WM_KEYUP:
        case WM_SYSKEYUP: {
            if (!g_on) break;
            bool down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
            UINT scan = UINT(lp >> 16) & 0xFF;
            if (!scan) scan = MapVirtualKeyW(UINT(wp), MAPVK_VK_TO_VSC);
            uint16_t key = uint16_t(scan | (lp & (1 << 24) ? kExtended : 0));
            if (wp == VK_PAUSE) key = 0x145;
            std::lock_guard lock(g_lock);
            if (g_held || !down) Push(key, down, down ? Unicode(UINT(wp), scan) : 0);
            break;
        }
        case WM_SETCURSOR:
            if (g_held && LOWORD(lp) == HTCLIENT) {
                SetCursor(g_shown ? LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)) : nullptr);
                *result = TRUE;
                return true;
            }
            break;
        case WM_ACTIVATE:
        case WM_SIZE:
        case WM_MOVE:
        case WM_KILLFOCUS:
        case WM_SETFOCUS:
        case WM_DISPLAYCHANGE:
            if (g_on || g_held) PostHold();
            break;
        case kHoldChanged:
            ApplyHold(hwnd);
            *result = 0;
            return true;
    }
    return false;
}

}  // namespace input
