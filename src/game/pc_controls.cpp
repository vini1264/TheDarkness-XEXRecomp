// PC keyboard and mouse as CInputContext events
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
// the cube's face is a square, 640 by 480 of its units
double FaceX(double mx) { return std::clamp(320.0 + (mx - 320.0) * 4 / 3, 0.0, 640.0); }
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

struct Arrow {
    uint32_t scan, gui;  // the menus' own code follows the key
};

// WASD in the menus, 0 for other keys
Arrow ArrowOf(uint32_t scan) {
    switch (scan) {
        case 0x11: return {kUp, 0xE0};
        case 0x1E: return {kLeft, 0xE2};
        case 0x1F: return {kDown, 0xE1};
        case 0x20: return {kRight, 0xE3};
    }
    return {};
}

bool TakesKeys(uint32_t window) {
    constexpr uint32_t kPicking = 0x1160;  // "Press any key"
    uint32_t vtable = kernel::R32(window);
    return vtable == SYM_Window_TextInput || (vtable == SYM_Window_ButtonConfig && kernel::R32(window + kPicking));
}

constexpr double kMenuGap = 0.5;  // seconds, more than between two screens
double g_menu_seen = 0;
uint32_t g_drag = 0;  // the slider held
uint32_t g_drag_window = 0;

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
    uint32_t id = uint32_t(port);
    // menus: cursor drives the front end, no look
    uint32_t front_end = g_front_end;
    uint32_t window = front_end ? kernel::R32(front_end + kMenuWindow) : 0;
    bool menu = window && input::MouseHeld();
    if (window) {
        double now = input::HostTime();
        bool opened = now - g_menu_seen > kMenuGap;
        if (menu || !opened) g_menu_seen = now;
        if (menu && opened && key_glyphs::Keyboard()) {
            input::CenterCursor();
            input::CursorInWindow(g_cursor_x, g_cursor_y);  // the first row keeps the focus until the mouse moves
        }
    }
    if (window != g_drag_window) g_drag = 0;
    uint32_t w = menu ? kernel::R32(front_end + SYM_FrontEnd_ScreenW) : 0;
    uint32_t h = menu ? kernel::R32(front_end + SYM_FrontEnd_ScreenH) : 0;
    int tab = menu ? TabOf(window) : kNoTab;
    uint32_t list = menu && IsList(window) ? window : 0;
    bool face = tab == kNoTab && !list;
    auto hover = [&](double mx, double my) {
        if (face) mx = FaceX(mx);
        mx *= double(h) / 768.0;  // to the menus' units (measured at 720)
        my *= double(h) / 576.0;
        kernel::W32(front_end + SYM_FrontEnd_CursorX, uint32_t(std::lround(std::min(mx, double(w)))));
        kernel::W32(front_end + SYM_FrontEnd_CursorY, uint32_t(std::lround(std::min(my, double(h)))));
        KeyDown(ctx, base, context, id, kMouseMove, 0);
    };
    if (menu) {
        float x, y;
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
            if (!g_drag) hover(mx, my);
            else if (menu_options::Aim(base, window, g_drag, FaceX(mx))) Press(ctx, base, context, id, kMouseButton);
            if (list) {
                ListPlace at = ListAt(window, mx, my);
                if (!at.arrows) ListChoose(ctx, base, context, id, window, at.item);
            }
        }
    } else {
        g_cursor_x = g_cursor_y = -1;
    }
    if (!list || (g_list_wait > 0 && --g_list_wait == 0)) g_list_target = -1;
    if (tab == kNoTab || tab == g_tab_target) {
        g_tab_target = kNoTab;
    } else if (g_tab_target != kNoTab && tab != g_tab_from) {
        Press(ctx, base, context, id, g_tab_target < tab ? kLeft : kRight);
        g_tab_from = tab;
    }
    if (menu && input::DropMouseMotion()) key_glyphs::NoteKeyboard();
    input::ShowCursor(menu && key_glyphs::Keyboard());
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
        if (e.key == input::kMouseLeft && !e.down) g_drag = 0;
        if (menu && e.down && face) {
            double mx, my;
            MenuPoint(g_cursor_x, g_cursor_y, mx, my);
            double face_x = FaceX(mx);
            uint32_t option = menu_options::At(window, face_x, my);
            if (option && (e.key == input::kWheelUp || e.key == input::kWheelDown)) {
                Press(ctx, base, context, id, e.key == input::kWheelUp ? kRight : kLeft);
                continue;
            }
            if (option && e.key == input::kMouseLeft) {
                menu_options::Aim(base, window, option, face_x);
                hover(mx, my);
                Press(ctx, base, context, id, kMouseButton);
                g_drag = menu_options::Drags(base, window, option) ? option : 0;
                g_drag_window = window;
                continue;
            }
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
        // beside the options: not a click on the last one lit
        if (menu && e.down && e.key == input::kMouseLeft && menu_options::Focused(window)) continue;
        if (e.down) KeyDown(ctx, base, context, id, scan, e.unicode);
        if (!e.down || scan >= kWheelUp) KeyUp(ctx, base, context, id, scan);  // wheel notches release at once
    }
    double dx = 0, dy = 0;
    if (double at = frame_time::TakeLook(); at && !menu) input::TakeMouseMotion(at, dx, dy);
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

// Menus: Space is Enter, R and F the legend's X and Y; changed before the game notes who pressed OK
PPC_EXTERN_FUNC(__imp__sub_820F9218);
PPC_FUNC(sub_820F9218) {
    constexpr uint32_t kKey = 0x1FF, kReleased = 0x8000, kCharacter = 0x18, kSpace = 0x39, kEnter = 0x1C;
    static uint32_t held[0x40] = {};  // what it was pressed as, released as that too
    uint32_t event = uint32_t(ctx.r[4]);
    uint32_t key = kernel::R32(event + 4), character = kernel::R32(event + kCharacter);
    uint32_t window = g_front_end ? kernel::R32(g_front_end + kMenuWindow) : 0;
    bool down = !(key & kReleased);
    uint32_t scan = key & kKey, as = 0;
    if (scan < std::size(held)) {
        as = held[scan];
        if (down && !as && window && !TakesKeys(window))
            as = scan == kSpace ? kEnter : key_glyphs::LegendButton(uint16_t(scan));
        held[scan] = down ? as : 0;
    }
    if (!as) {
        __imp__sub_820F9218(ctx, base);
        return;
    }
    kernel::W32(event + 4, (key & ~kKey) | as);
    kernel::W32(event + kCharacter, (down && as == kEnter ? 0xD0000 : 0) | (character & 0xFFFF));  // the player in the low half
    __imp__sub_820F9218(ctx, base);
    kernel::W32(event + 4, key);
    kernel::W32(event + kCharacter, character);
}

PPC_EXTERN_FUNC(__imp__sub_82367F98);
PPC_FUNC(sub_82367F98) {
    constexpr uint32_t kKey = 0x1FF, kReleased = 0x8000, kCharacter = 0x18;
    static uint32_t arrows = 0;  // keys pressed as arrows, released as them too
    uint32_t front_end = uint32_t(ctx.r[3]), event = uint32_t(ctx.r[4]);
    g_front_end = front_end;
    uint32_t key = kernel::R32(event + 4), character = kernel::R32(event + kCharacter);
    uint32_t bit = 1u << (key & 31);
    Arrow arrow = ArrowOf(key & kKey);
    uint32_t window = kernel::R32(front_end + kMenuWindow);
    bool down = !(key & kReleased);
    if (arrow.scan && down && window && !TakesKeys(window)) arrows |= bit;
    if (!arrow.scan || !(arrows & bit)) {
        __imp__sub_82367F98(ctx, base);
        return;
    }
    if (!down) arrows &= ~bit;
    PPCContext saved = ctx;
    auto send = [&](uint32_t as) {
        ctx = saved;
        kernel::W32(event + 4, (key & ~kKey) | as);
        kernel::W32(event + kCharacter, 0);
        __imp__sub_82367F98(ctx, base);
        return ctx.r[3];
    };
    uint64_t handled = send(arrow.scan);
    if (down) handled |= send(arrow.gui);
    ctx.r[3] = handled;
    kernel::W32(event + 4, key);
    kernel::W32(event + kCharacter, character);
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
