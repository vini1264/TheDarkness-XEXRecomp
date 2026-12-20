// PC keyboard and mouse support re-enabled from the game code
#include "game/menu.h"
#include "game/options.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

#include "core/input.h"
#include "core/log.h"
#include "cpu/dispatch.h"
#include "gpu/screenshot.h"
#include "xdk/hle.h"

namespace options {

uint32_t mouse_sensitivity = 250;

}  // namespace options

namespace {

constexpr uint32_t kKeyDown = 0x30;  // (time f1, context, scan, char, ..., data r8/r9, device r10)
constexpr uint32_t kKeyUp = 0x34;  // (time f1, context, scan, data r6/r7, device r8)
constexpr uint32_t kMouseMove = 0xFB;
constexpr uint32_t kMouseButton = 0xF0;  // MOUSE1..5
constexpr uint32_t kWheelUp = 0xF8;
constexpr uint32_t kEsc = 0x01;
constexpr double kDegreesPerCount = 0.022;  // at sensitivity 1, as most PC shooters
constexpr double kUnitsPerDegree = 65536.0 / 360.0;

// Menu cursor
constexpr uint32_t kMenuWindow = 0x10;
std::atomic<uint32_t> g_front_end{0};

// Menu cube face: 0.783 of height, from 0.117
void MenuPoint(float x, float y, double& mx, double& my) {
    constexpr double kHeight = 0.783, kTop = 0.117;
    aspect::WindowToFrame(x, y);
    float aspect = aspect::FrameAspect();
    double width = kHeight * (640.0 / 480.0) / (aspect > 0 ? aspect : 16.0 / 9.0);
    mx = std::clamp(320.0 + (x - 0.5) / width * 640.0, 0.0, 640.0);
    my = std::clamp((y - kTop) / kHeight * 480.0, 0.0, 480.0);
}
float g_cursor_x = -1, g_cursor_y = -1;  // 0..1, last position sent

// cursor in the 16:9 box
void LegendPoint(float& x, float& y) {
    x = g_cursor_x, y = g_cursor_y;
    aspect::WindowToFrame(x, y);
    aspect::FrameToBox(x, y);
}

// Journal: clicks become tab or Up/Down presses
enum Tab { kNoTab = -1, kInventory, kMap, kDarkness };
constexpr uint32_t kUp = 0x148, kDown = 0x150, kLeft = 0x14B, kRight = 0x14D;
int g_tab_target = kNoTab, g_tab_from = kNoTab;  // a tab two away takes two steps

int TabOf(uint32_t window) {
    if (!window) return kNoTab;
    uint32_t vtable = kernel::R32(window);
    if (vtable == SYM_Window_Inventory) return kInventory;
    if (vtable == SYM_Window_Map) return kMap;
    if (vtable == SYM_Window_Darkness) return kDarkness;
    return kNoTab;
}

std::mutex g_look_lock;
double g_look_x = 0, g_look_y = 0;  // right and down positive

float LoadFloat(uint32_t va) {
    uint32_t u = kernel::R32(va);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

double Time() {
    uint64_t t = (uint64_t(kernel::R32(SYM_Input_ZeroTime)) << 32) | kernel::R32(SYM_Input_ZeroTime + 4);
    double d;
    std::memcpy(&d, &t, 8);
    return d;
}

void CallContext(PPCContext& ctx, uint8_t* base, uint32_t context, uint32_t slot) {
    ctx.r[3] = context;
    ctx.f[1] = Time();
    if (PPCFunc* f = dispatch::Find(kernel::R32(kernel::R32(context) + slot))) f(ctx, base);
}

void KeyDown(PPCContext& ctx, uint8_t* base, uint32_t context, uint32_t device, uint32_t scan, uint32_t character) {
    ctx.r[4] = scan;
    ctx.r[5] = character;
    ctx.r[6] = ctx.r[7] = ctx.r[8] = ctx.r[9] = 0;
    ctx.r[10] = device & 0xFFFF;
    CallContext(ctx, base, context, kKeyDown);
}

// KeyUp device in r8 (unset, it corrupted memory)
void KeyUp(PPCContext& ctx, uint8_t* base, uint32_t context, uint32_t device, uint32_t scan) {
    ctx.r[4] = scan;
    ctx.r[6] = ctx.r[7] = 0;
    ctx.r[8] = device & 0xFFFF;
    CallContext(ctx, base, context, kKeyUp);
}

void Press(PPCContext& ctx, uint8_t* base, uint32_t context, uint32_t device, uint32_t scan, int times = 1) {
    for (int i = 0; i < times; i++) {
        KeyDown(ctx, base, context, device, scan, 0);
        KeyUp(ctx, base, context, device, scan);
    }
}

// true when the click was handled by the journal
bool JournalClick(PPCContext& ctx, uint8_t* base, uint32_t context, uint32_t device, int tab, double mx, double my) {
    float x, y;
    LegendPoint(x, y);
    if (y > 0.82f) {  // corner arrows
        if (x > 0.8f) Press(ctx, base, context, device, kRight);
        else if (x < 0.2f) Press(ctx, base, context, device, tab == kInventory ? kEsc : kLeft);
        else if (x > 0.28f && x < 0.5f && tab != kInventory) Press(ctx, base, context, device, kEsc);
        else return false;
        return true;
    }
    if (my < 75) {  // tabs
        g_tab_target = mx < 190 ? kInventory : mx < 450 ? kMap : kDarkness;
        g_tab_from = kNoTab;
        return true;
    }
    if (tab == kMap || mx > 250) return false;
    int line = int(std::lround((my - 267.0) / 24.0));
    if (line < -4 || line > 4) return false;
    line = std::clamp(line, -3, 3);
    Press(ctx, base, context, device, line < 0 ? kUp : kDown, std::abs(line));
    return true;
}

// Lists: hovered row chosen with Up/Down first
constexpr uint32_t kListRows = 0x10E0, kListChosen = 0x10F4, kListFirst = 0x10F8, kListSaves = 0x1174;
constexpr uint32_t kListOwner = 0x1158;
constexpr uint32_t kWindowHidden = 0x54, kWindowRect = 0x80;  // flags (8 hidden); rect
int g_list_target = -1;  // pending target of the Ups/Downs
int g_list_wait = 0;

bool IsList(uint32_t window) {
    uint32_t vtable = window ? kernel::R32(window) : 0;
    return vtable && (vtable == SYM_Window_SaveGames || vtable == SYM_Window_Extras);
}

int ListItems(uint32_t window) {
    uint32_t list = 0;
    if (kernel::R32(window) == SYM_Window_SaveGames) {
        list = kernel::R32(window + kListSaves);
    } else if (uint32_t owner = kernel::R32(window + kListOwner)) {
        list = kernel::R32(owner + SYM_Extras_List);
    }
    return list ? int(kernel::R32(list + 4)) : 0;
}

struct ListPlace {
    int item = -1;  // -1 none
    int arrows = 0;  // -1 up arrow, 1 down arrow
};

ListPlace ListAt(uint32_t window, double mx, double my) {
    ListPlace at;
    uint32_t rows = kernel::R32(window + kListRows);
    int count = rows ? int(kernel::R32(rows + 4)) : 0, items = ListItems(window);
    int first = int32_t(kernel::R32(window + kListFirst));
    int shown = 0;
    while (shown < count && shown < 32) {
        uint32_t row = kernel::R32(kernel::R32(rows + 0x18) + shown * 4);
        if (!row || (kernel::R32(row + kWindowHidden) & 8)) break;
        shown++;
    }
    for (int i = 0; i < shown; i++) {
        uint32_t row = kernel::R32(kernel::R32(rows + 0x18) + i * 4);
        int32_t x0 = int32_t(kernel::R32(row + kWindowRect)), y0 = int32_t(kernel::R32(row + kWindowRect + 4));
        int32_t x1 = int32_t(kernel::R32(row + kWindowRect + 8)), y1 = int32_t(kernel::R32(row + kWindowRect + 12));
        if (mx < x0 || mx >= x1 || my < y0 || my >= y1) continue;
        if (first + i < items) at.item = first + i;
        at.arrows = i == 0 && first > 0 ? -1 : i == shown - 1 && first + shown < items ? 1 : 0;
        break;
    }
    return at;
}

int ListChosen(uint32_t window) {
    return g_list_target >= 0 && g_list_wait > 0 ? g_list_target : int32_t(kernel::R32(window + kListChosen));
}

void ListChoose(PPCContext& ctx, uint8_t* base, uint32_t context, uint32_t device, uint32_t window, int target) {
    int chosen = ListChosen(window);
    if (target < 0 || target == chosen) return;
    Press(ctx, base, context, device, target < chosen ? kUp : kDown, std::abs(target - chosen));
    g_list_target = target;
    g_list_wait = 10;
}

// Unused "Take screenshot" key
uint16_t ScreenshotKey() {
    static const int action = [] {
        for (int i = 0; i < key_binds::kCount; i++)
            if (!std::strcmp(key_binds::kActions[i].name, "SCREENSHOT")) return i;
        return -1;
    }();
    if (action < 0) return 0;
    return key_binds::Ready() ? key_binds::Key(action) : key_binds::DefaultKey(action);
}

uint32_t ScanOf(uint16_t key) {
    if (key >= input::kMouseLeft && key <= input::kMouse5) return kMouseButton + (key - input::kMouseLeft);
    if (key == input::kWheelUp || key == input::kWheelDown) return kWheelUp + (key - input::kWheelUp);
    return key < 0x200 ? key : 0;  // extended codes from 0x100
}

}  // namespace

// Input update: PC events, under the context lock
PPC_EXTERN_FUNC(__imp__sub_82795078);
PPC_EXTERN_FUNC(__imp__sub_820C85A8);
PPC_EXTERN_FUNC(__imp__sub_820C88B0);
PPC_FUNC(sub_82795078) {
    uint32_t context = uint32_t(ctx.r[3]);
    __imp__sub_82795078(ctx, base);
    recomp_menu::Sync(ctx, base, key_binds::Options());
    int port = input::KeyboardPort();
    if (port < 0) return;
    const PPCContext saved = ctx;
    ctx.r[3] = context + 0x14;
    __imp__sub_820C85A8(ctx, base);
    key_binds::ApplyPending(ctx, base);
    uint32_t id = uint32_t(port);
    int32_t dx, dy;
    input::TakeMouseMotion(dx, dy);
    // menus: cursor drives the front end, no look
    uint32_t front_end = g_front_end;
    bool menu = front_end && kernel::R32(front_end + kMenuWindow) && input::MouseHeld();
    if (menu) {
        float x, y;
        uint32_t w = kernel::R32(front_end + SYM_FrontEnd_ScreenW), h = kernel::R32(front_end + SYM_FrontEnd_ScreenH);
        bool in = input::CursorInWindow(x, y);
        // keep controller focus until the mouse moves
        if (in && g_cursor_x < 0 && !key_glyphs::Keyboard()) {
            g_cursor_x = x;
            g_cursor_y = y;
        }
        if (in && w && h && (x != g_cursor_x || y != g_cursor_y)) {
            if (g_cursor_x >= 0) key_glyphs::NoteKeyboard();
            g_cursor_x = x;
            g_cursor_y = y;
            double mx, my;
            MenuPoint(x, y, mx, my);
            mx *= double(h) / 768.0;  // to the menus' units (measured at 720)
            my *= double(h) / 576.0;
            kernel::W32(front_end + SYM_FrontEnd_CursorX, uint32_t(std::lround(std::min(mx, double(w)))));
            kernel::W32(front_end + SYM_FrontEnd_CursorY, uint32_t(std::lround(std::min(my, double(h)))));
            KeyDown(ctx, base, context, id, kMouseMove, 0);  // hover only
            uint32_t window = kernel::R32(front_end + kMenuWindow);
            if (IsList(window)) {
                MenuPoint(x, y, mx, my);
                ListPlace at = ListAt(window, mx, my);
                if (!at.arrows) ListChoose(ctx, base, context, id, window, at.item);
            }
        }
    } else {
        g_cursor_x = g_cursor_y = -1;
    }
    int tab = menu ? TabOf(kernel::R32(front_end + kMenuWindow)) : kNoTab;
    uint32_t list = menu && IsList(kernel::R32(front_end + kMenuWindow)) ? kernel::R32(front_end + kMenuWindow) : 0;
    if (!list || (g_list_wait > 0 && --g_list_wait == 0)) g_list_target = -1;
    if (tab == kNoTab || tab == g_tab_target) {
        g_tab_target = kNoTab;
    } else if (g_tab_target != kNoTab && tab != g_tab_from) {
        Press(ctx, base, context, id, g_tab_target < tab ? kLeft : kRight);
        g_tab_from = tab;
    }
    if (menu && (dx || dy)) key_glyphs::NoteKeyboard();
    input::ShowCursor(menu && key_glyphs::Keyboard());
    if (menu) dx = dy = 0;
    input::PcEvent e;
    while (input::TakePcEvent(e)) {
        uint32_t scan = ScanOf(e.key);
        if (!scan) continue;
        if (e.down && menu::Open()) continue;  // eaten by the F10 menu; releases still pass
        if (scan == ScreenshotKey()) {
            static bool held = false;  // once per press
            if (e.down && !held) gpu::g_screenshot = true;
            held = e.down && scan < kWheelUp;
            continue;
        }
        if (e.down) key_glyphs::NoteKeyboard();
        if (tab != kNoTab && e.down && e.key == input::kMouseLeft) {
            double mx, my;
            MenuPoint(g_cursor_x, g_cursor_y, mx, my);
            if (JournalClick(ctx, base, context, id, tab, mx, my)) continue;
        }
        if (list && e.down && e.key == input::kMouseLeft && g_cursor_x >= 0) {
            double mx, my;
            MenuPoint(g_cursor_x, g_cursor_y, mx, my);
            ListPlace at = ListAt(list, mx, my);
            if (at.arrows) {
                // on an arrow: scroll one row
                int chosen = ListChosen(list);
                int target = at.arrows > 0 ? std::max(chosen + 1, at.item) : std::min(chosen - 1, at.item);
                ListChoose(ctx, base, context, id, list, target);
                continue;
            }
            ListChoose(ctx, base, context, id, list, at.item);
        }
        if (list && (e.key == input::kWheelUp || e.key == input::kWheelDown)) {
            if (e.down) Press(ctx, base, context, id, e.key == input::kWheelUp ? kUp : kDown);
            continue;
        }
        if (tab != kNoTab && tab != kMap && (e.key == input::kWheelUp || e.key == input::kWheelDown)) {
            if (e.down) Press(ctx, base, context, id, e.key == input::kWheelUp ? kUp : kDown);
            continue;
        }
        // right button, or a click on the "(Esc) Back" legend, backs out
        float lx, ly;
        LegendPoint(lx, ly);
        if (menu && e.down &&
            (e.key == input::kMouseRight || (e.key == input::kMouseLeft && lx < 0.25f && ly > 0.82f))) {
            KeyDown(ctx, base, context, id, kEsc, 0);
            KeyUp(ctx, base, context, id, kEsc);
            continue;
        }
        if (e.down) KeyDown(ctx, base, context, id, scan, e.unicode);
        if (!e.down || scan >= kWheelUp) KeyUp(ctx, base, context, id, scan);  // wheel notches release at once
    }
    if (dx || dy) {
        key_glyphs::NoteKeyboard();
        double scale = kDegreesPerCount * options::mouse_sensitivity / 100.0 * kUnitsPerDegree;
        {
            std::lock_guard lock(g_look_lock);
            g_look_x += dx * scale;
            g_look_y += dy * scale;
        }
        KeyDown(ctx, base, context, id, kMouseMove, 0);
    }
    ctx.r[3] = context + 0x14;
    __imp__sub_820C88B0(ctx, base);
    ctx = saved;
}

PPC_EXTERN_FUNC(__imp__sub_82367F98);
PPC_FUNC(sub_82367F98) {
    g_front_end = uint32_t(ctx.r[3]);
    __imp__sub_82367F98(ctx, base);
}

// Player look: pending mouse turn added
PPC_EXTERN_FUNC(__imp__sub_823FCF68);
PPC_FUNC(sub_823FCF68) {
    uint32_t player = uint32_t(ctx.r[3]);
    float sx = std::fabs(LoadFloat(player + SYM_Player_LookScaleX)), sy = std::fabs(LoadFloat(player + SYM_Player_LookScaleY));
    {
        std::lock_guard lock(g_look_lock);
        double x = std::trunc(g_look_x), y = std::trunc(g_look_y);
        if ((x || y) && sx > 0 && sy > 0) {
            g_look_x -= x;
            g_look_y -= y;
            // slightly over, so the float product doesn't truncate
            ctx.f[1] += x / (32.0 * sx) * (1 + 1e-6);
            ctx.f[2] += y / (32.0 * sy) * (1 + 1e-6);
        }
    }
    __imp__sub_823FCF68(ctx, base);
}

namespace pc_controls {

void Start(void*) {
    input::UsePcControls(input::KeyboardPort() >= 0);
    key_glyphs::Start();
}

}  // namespace pc_controls
