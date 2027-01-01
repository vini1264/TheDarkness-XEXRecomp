// Key names in place of controller icons and texts
#include "game/options.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/input.h"
#include "core/log.h"
#include "cpu/dispatch.h"
#include "game/guest_registry.h"
#include "xdk/hle.h"

namespace options {
uint32_t button_icons = 0;
}

namespace key_glyphs {

thread_local bool g_binding = false;
thread_local bool g_legend = false;

namespace {

constexpr uint32_t kSlots = 0x200;  // incl. extended
constexpr uint32_t kSlotSize = 16;
constexpr uint32_t kBlocks = 3;
constexpr uint32_t kScaleX = 0x150, kTextScale = 0x158;  // in the painter
enum Align : uint8_t { kLabelAfter, kGrowRight, kGrowLeft };

std::atomic<bool> g_kbm{true};  // last input was keyboard or mouse
std::atomic<bool> g_ps_pad{false};    // last controller used
std::atomic<int> g_texts_style{1};    // Style() the texts were written in
std::atomic<bool> g_ps_layout{false};  // style the controller screen was built in
uint32_t g_block = 0;

uint16_t g_next = 0;  // key whose name the texture lookup just took
uint8_t g_next_align = kLabelAfter;
struct Painter {
    uint32_t painter;
    uint16_t key;
    uint8_t align;
};
// Text after a wide key shifts along
struct Shift {
    uint64_t until;  // GetTickCount64
    uint32_t clip;
    float x0, y0, y1, by;
    float scale;  // the legend's icons have another than its texts, else 0
};
std::vector<Shift> g_shifts;
std::vector<Painter> g_painters;

// two-key prompt ("[LT] or [RT]"): each name's extra width
struct Pair {
    uint64_t until = 0;
    float wider[2] = {};
};
Pair g_pair;

// the two-key prompt spreads from its middle
float PairShift() {
    if (g_pair.until < GetTickCount64()) return 0;
    return (g_pair.wider[0] - g_pair.wider[1]) / 2;
}

// last text call's arguments, preferring one on the key's row
struct TextCall {
    bool have = false;
    uint32_t font = 0;
    uint64_t r9 = 0x4000;
    uint32_t stack[12] = {};
    uint32_t clip = 0;
    float y = 0;
};
TextCall g_text;
TextCall g_recent[16];
uint32_t g_recent_next = 0;

const TextCall& TextFor(uint32_t clip, float y0, float y1) {
    float h = y1 - y0;
    for (uint32_t i = 1; i <= 16; i++) {
        const TextCall& t = g_recent[(g_recent_next - i) % 16];
        if (t.have && t.clip == clip && t.y >= y0 - h && t.y <= y1 + h) return t;
    }
    return g_text;
}
bool g_drawing = false;

std::unordered_map<std::string, uint16_t> g_scans;

bool IsKey(uint16_t key) { return key && (key < 0x80 || (key >= 0xC0 && key < 0x200 && key != 0xFA && key != 0xFB)); }
bool PlayStation() { return options::button_icons == 2 || (options::button_icons != 1 && g_ps_pad); }
bool ShowsKeys() { return options::button_icons == 3 || (options::button_icons == 0 && g_kbm); }
int Style() { return int(ShowsKeys()) | int(PlayStation()) << 1; }

// the PS3 version's icons, left in the 360's GUI.xtc
constexpr std::pair<const char*, const char*> kIcons[] = {
    {"GUI_Button_A", "GUI_Button_PS3_1"},          {"GUI_Button_B", "GUI_Button_PS3_2"},
    {"GUI_Button_X", "GUI_Button_PS3_3"},          {"GUI_Button_Y", "GUI_Button_PS3_4"},
    {"GUI_Button_Back", "GUI_Button_PS3_Select"},  {"GUI_Button_Start", "GUI_Button_PS3_Start"},
    {"GUI_Button_LB", "GUI_Button_PS3_LB"},        {"GUI_Button_RB", "GUI_Button_PS3_RB"},
    {"GUI_Button_LT", "GUI_Button_PS3_LT"},        {"GUI_Button_RT", "GUI_Button_PS3_RT"},
    {"GUI_Button_LC", "GUI_Button_PS3_LC"},        {"GUI_Button_RC", "GUI_Button_PS3_RC"},
    {"GUI_Button_L", "GUI_Button_PS3_L"},          {"GUI_Button_R", "GUI_Button_PS3_R"},
    {"GUI_Button_L_LR", "GUI_Button_PS3_L_LR"},    {"GUI_Button_R_LR", "GUI_Button_PS3_R_LR"},
    {"GUI_Button_L_UD", "GUI_Button_PS3_L_UD"},    {"GUI_Button_R_UD", "GUI_Button_PS3_R_UD"},
    {"GUI_Button_DUp", "GUI_Button_PS3_DUp"},      {"GUI_Button_DDown", "GUI_Button_PS3_DDown"},
    {"GUI_Button_DLeft", "GUI_Button_PS3_DLeft"},  {"GUI_Button_DRight", "GUI_Button_PS3_DRight"},
    {"GUI_Button_DUD", "GUI_Button_PS3_DUD"},      {"GUI_Button_DRL", "GUI_Button_PS3_DRL"},
    {"GUI_Button_360_C", "GUI_Button_PS3_C"},      {"GUI_Button_360_S", "GUI_Button_PS3_S"},
    {"GUI_Button_360_SLR", "GUI_Button_PS3_SLR"},  {"GUI_Button_360_SUD", "GUI_Button_PS3_SUD"},
    {"GUI_Button_B_32", "GUI_Button_PS3_2"},       {"GUI_Controller_360", "GUI_Controller_PS3"},
};
constexpr uint32_t kIconSize = 32;
constexpr uint32_t kController = uint32_t(std::size(kIcons)) - 1;

bool IsPad(uint16_t key) { return key >= 0x80 && key < 0xC0; }

float F32(uint32_t a) {
    uint32_t v = kernel::R32(a);
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

std::string Latin1(const std::string& utf8) {
    wchar_t w[128];
    int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), int(utf8.size()), w, 127);
    std::string out;
    for (int i = 0; i < n; i++) out += w[i] < 0x100 ? char(w[i]) : '?';
    return out;
}

std::string Upper(std::string s) {
    for (char& c : s) c = char(uintptr_t(CharUpperA(reinterpret_cast<LPSTR>(uintptr_t(uint8_t(c))))));
    return s;
}

// short form for icons
std::string Short(uint16_t key) {
    switch (key) {
        case 0x01: return "ESC";
        case 0x0E: return "BKSP";
        case 0x0F: return "TAB";
        case 0x1C: return "ENTER";
        case 0x1D: return "CTRL";
        case 0x11D: return "RCTRL";
        case 0x2A: return "SHIFT";
        case 0x36: return "RSHIFT";
        case 0x38: return "ALT";
        case 0x138: return "RALT";
        case 0x39: return "SPACE";
        case 0x3A: return "CAPS";
        case 0xF0: return "LMB";
        case 0xF1: return "RMB";
        case 0xF2: return "MMB";
        case 0xF3: return "M4";
        case 0xF4: return "M5";
        case 0xF8: return "WH+";
        case 0xF9: return "WH-";
    }
    std::string s = Upper(Latin1(key_binds::Name(key)));
    return s.size() > 6 ? s.substr(0, 6) : s;
}

// long form for sentences
std::string Spoken(uint16_t key) {
    if (key >= 0xF0 && key <= 0xF4) return "\xA7LMOUSE_BUTTON " + std::to_string(key - 0xF0 + 1);
    return Latin1(key_binds::Name(key));
}

struct Guest {
    PPCContext& ctx;
    uint8_t* base;
    const PPCContext saved;
    uint32_t scratch, used = 0;
    Guest(PPCContext& c, uint8_t* b) : ctx(c), base(b), saved(c) {
        ctx.r[1] = (ctx.r[1] - 0x600) & ~0xFull;
        scratch = uint32_t(ctx.r[1]) + 0x200;
    }
    ~Guest() { ctx = saved; }
    uint32_t Str(const std::string& s) {
        uint32_t at = scratch + used;
        std::memcpy(base + at, s.c_str(), s.size() + 1);
        used += uint32_t(s.size() + 8) & ~7u;
        return at;
    }
    void Call(uint32_t address) {
        if (PPCFunc* f = dispatch::Find(address)) f(ctx, base);
    }
};

uint32_t Block(PPCContext& ctx, uint8_t* base) {
    if (g_block) return g_block;
    Guest g(ctx, base);
    g.ctx.r[3] = kernel::R32(SYM_Engine_Allocator);
    g.ctx.r[4] = kBlocks * kSlots * kSlotSize;
    g.ctx.r[5] = 16;
    g.Call(SYM_Engine_Alloc);
    uint32_t block = uint32_t(g.ctx.r[3]);
    if (!block) return 0;
    for (uint32_t i = 0; i < kBlocks * kSlots; i++) std::memcpy(base + block + i * kSlotSize, "GUI_Button_A", 13);
    LOGR("glyphs: key icons at %08X", block);
    return g_block = block;
}

// guest address of the PS3 icon's name, 0 for other textures
uint32_t PsIcon(PPCContext& ctx, uint8_t* base, uint32_t name) {
    const char* text = reinterpret_cast<const char*>(base + name);
    if (_strnicmp(text, "GUI_", 4)) return 0;
    uint32_t i = 0;
    while (i < std::size(kIcons) && _stricmp(text, kIcons[i].first)) i++;
    if (i == std::size(kIcons)) return 0;
    if (!(i == kController ? g_ps_layout.load() : PlayStation())) return 0;
    static const uint32_t names = [&] {
        Guest g(ctx, base);
        g.ctx.r[3] = kernel::R32(SYM_Engine_Allocator);
        g.ctx.r[4] = std::size(kIcons) * kIconSize;
        g.ctx.r[5] = 16;
        g.Call(SYM_Engine_Alloc);
        uint32_t block = uint32_t(g.ctx.r[3]);
        for (uint32_t n = 0; block && n < std::size(kIcons); n++)
            std::strcpy(reinterpret_cast<char*>(base + block + n * kIconSize), kIcons[n].second);
        return block;
    }();
    return names ? names + i * kIconSize : 0;
}

uint16_t SlotKey(uint32_t name, uint8_t* align) {
    if (!g_block || name < g_block || name >= g_block + kBlocks * kSlots * kSlotSize) return 0;
    uint32_t slot = (name - g_block) / kSlotSize;
    *align = uint8_t(slot / kSlots);
    return uint16_t(slot % kSlots);
}

// the keyboard binding that stands in for a controller one
std::string KeyboardTwin(std::string name) {
    if (name == "GUNNER") return "USE";
    if (name == "KAMIKAZE") return "RELOAD";
    if (name == "BERSERKER") return "CYCLEWEAPON";
    if (name == "LIGHTKILLER") return "JUMP";
    if (!name.empty() && name.back() == '2') name.pop_back();
    return name;
}

// darkling wheel: its bindings hold keyboard keys, the controller uses A B X Y
uint16_t WheelButton(const std::string& name) {
    static const char* const kNames[] = {"GUNNER", "KAMIKAZE", "BERSERKER", "LIGHTKILLER"};
    for (uint16_t i = 0; i < 4; i++)
        if (name == kNames[i]) return 0xA0 + i;
    return 0;
}

uint16_t ScanOf(const std::string& name) {
    auto it = g_scans.find(name);
    return it == g_scans.end() ? 0 : it->second;
}

// X and Y have no key in the original: Ready, Refresh, Kick Player...
struct LegendKey {
    const char* icon;
    uint16_t key, button;
    std::atomic<uint64_t> seen{0};  // GetTickCount64
};
LegendKey g_legend_keys[] = {{"GUI_Button_X", 0x13, 0xA2}, {"GUI_Button_Y", 0x21, 0xA3}};

// menu legends: A = Enter, B = Esc, X = R, Y = F
uint16_t MenuKey(const char* name) {
    if (!std::strcmp(name, "GUI_Button_A")) {
        uint16_t key = ScanOf("GUI_OK2");
        return IsKey(key) ? key : 0x1C;
    }
    if (!std::strcmp(name, "GUI_Button_B") || !std::strcmp(name, "GUI_Button_B_32")) return 0x01;
    for (const LegendKey& k : g_legend_keys)
        if (g_legend && !std::strcmp(name, k.icon)) return k.key;
    return 0;
}

std::string PsText(std::string text) {
    static constexpr char kXbox[] = "LCONTROLLER_XBOX_";
    for (size_t at = 0; (at = text.find(kXbox, at)) != std::string::npos;) text.replace(at, sizeof(kXbox) - 1, "LCONTROLLER_PS3_");
    return text;
}

// left stick and D-pad labels trade places on the PS3's controller
std::string PsLabel(const std::string& value) {
    int x = 0, y = 0, used = 0;
    if (std::sscanf(value.c_str(), "%d,%d,%n", &x, &y, &used) != 2 || !used) return value;
    // Select is as wide as Start, Back is square
    size_t back = value.find("GUI_Button_Back,1,-10");
    if (back != std::string::npos) return value.substr(0, back) + "GUI_Button_Back,1,0,0,44,22";
    std::string rest = value.substr(used);
    static int down = 54;  // some layouts have a third row, at 238
    if (x == 140) {
        static int above = 0;
        if (y == 238 || (y == 265 && above != 238)) down = 319 - y;
        above = y;
        x = 260;
        y += down;
    } else if ((x == 260 || x == 215) && y > 300) {
        // 215: the label grows right, now it grows left as at 260
        size_t place = rest.find(",0,33,0,");
        if (x == 215 && place != std::string::npos) rest.replace(place, 8, ",1,0,0,");
        y += x == 215 ? -49 : -54;
        x = 140;
    } else {
        return value;
    }
    return std::to_string(x) + "," + std::to_string(y) + "," + rest;
}

const char* PadCategory(uint16_t key) {
    if (key < 0xA4) return "\xA7LCONTROLLER_XBOX_BUTTON_1";
    if (key < 0xA6) return "\xA7LCONTROLLER_XBOX_BUTTON_3";
    if (key < 0xA8) return "\xA7LCONTROLLER_XBOX_THUMBSTICK_CLICK";
    if (key < 0xAA) return "\xA7LCONTROLLER_XBOX_BUTTON_3";
    if (key < 0xAC) return "\xA7LCONTROLLER_XBOX_TRIGGER";
    return "\xA7LCONTROLLER_XBOX_DPAD";
}

// writes CONTROLLER_<name>_A.._C2 texts for a key
void WriteTexts(PPCContext& ctx, uint8_t* base, uint32_t table, const std::string& name, uint16_t key) {
    static const char* const kForms[6] = {"_A", "_B", "_C", "_A2", "_B2", "_C2"};
    for (int i = 0; i < 6; i++) {
        std::string value;
        if (IsPad(key)) {
            char pad[32];
            std::snprintf(pad, sizeof(pad), "\xA7LCONTROLLER_XBOX_%.2x", key - 0xA0);
            value = std::string(PadCategory(key)) + (i == 3 ? "_A" : kForms[i]) + "\xA7p0" + pad + "\xA7pq";
            if (PlayStation()) value = PsText(value);
        } else {
            // "Press E"; holding uses the controller's wording
            const char* category = i < 3 ? "\xA7LCONTROLLER_PC_BUTTON" : "\xA7LCONTROLLER_PS3_BUTTON_3";
            value = std::string(category) + kForms[i] + "\xA7p0" + Spoken(key) + "\xA7pq";
        }
        Guest g(ctx, base);
        g.ctx.r[3] = table;
        g.ctx.r[4] = g.Str("CONTROLLER_" + name + kForms[i]);
        g.ctx.r[5] = g.Str(value);
        g.Call(SYM_StringTable_Set);
    }
}

void DrawKey(PPCContext& ctx, uint8_t* base, uint32_t painter, uint32_t clip, uint32_t rect, uint32_t colour,
             uint16_t key, uint8_t align, uint32_t caller) {
    float x0 = F32(rect), y0 = F32(rect + 4), x1 = F32(rect + 8), y1 = F32(rect + 12);
    const TextCall& like = TextFor(clip, y0, y1);
    if (!like.have) return;
    std::string name = Short(key), text = "(" + name + ")";
    float w = x1 - x0, h = y1 - y0;
    if (w <= 1 || h <= 1) return;
    uint32_t cw = kernel::R32(clip + 16) - kernel::R32(clip + 8), ch = kernel::R32(clip + 20) - kernel::R32(clip + 12);
    Guest g(ctx, base);
    g.ctx.r[3] = like.font;
    g.Call(kernel::R32(kernel::R32(like.font) + 0x14));
    double font_h = g.ctx.f[1];
    if (!(font_h > 0)) return;
    // approximate width: capitals/digits 0.8 of the height, brackets 0.4
    double th = h * 0.55, tw = th * (0.8 * double(name.size()) + 0.8);
    double x = align == kGrowLeft ? x1 - tw - th * 0.3 : x0;
    double gap = th * (g_legend ? 0.4 : 0.9);
    int pair = caller == SYM_KeyPair_FirstReturn ? 0 : caller == SYM_KeyPair_SecondReturn ? 1 : -1;
    if (pair >= 0) {
        g_pair.wider[pair] = float((std::max)(0.0, tw + th * 0.3 - w));
        g_pair.until = GetTickCount64() + 200;
        x = x0 + PairShift() - (pair == 0 ? g_pair.wider[0] : 0);
    } else if (align == kLabelAfter && tw + gap > w) {
        Shift shift{GetTickCount64() + 200, clip, x0, y0, y1, float(tw + gap - w), g_legend ? F32(painter + kScaleX) : 0};
        bool found = false;
        for (Shift& old : g_shifts)
            if (old.clip == clip && std::abs(old.x0 - x0) < 1 && std::abs(old.y0 - y0) < 1) old = shift, found = true;
        if (!found && g_shifts.size() < 16) g_shifts.push_back(shift);
    }
    // left by the legend's previous text
    const uint32_t text_w = kernel::R32(painter + kTextScale), text_h = kernel::R32(painter + kTextScale + 4);
    if (g_legend) {
        kernel::W32(painter + kTextScale, 0x3F800000);  // 1.0
        kernel::W32(painter + kTextScale + 4, 0x3F800000);
    }
    uint32_t sp = uint32_t(g.ctx.r[1]);
    for (int i = 0; i < 12; i++) kernel::W32(sp + 0x54 + 4 * i, like.stack[i]);
    kernel::W32(sp + 0x64, cw);
    kernel::W32(sp + 0x6C, ch);
    g.ctx.r[3] = painter;
    g.ctx.r[4] = clip;
    g.ctx.r[5] = like.font;
    g.ctx.r[6] = g.Str(text);
    g.ctx.r[7] = cw;
    g.ctx.r[8] = ch;
    g.ctx.r[9] = like.r9;
    g.ctx.r[10] = kernel::R32(colour);  // keeps the icon's fade
    g.ctx.f[1] = x;
    g.ctx.f[2] = y0 + (h - th) / 2 - th * 0.08;
    g.ctx.f[3] = th / font_h;
    g_drawing = true;
    g.Call(SYM_Text_Draw);
    g_drawing = false;
    kernel::W32(painter + kTextScale, text_w);
    kernel::W32(painter + kTextScale + 4, text_h);
}

// both used at once: the one shown stays until left alone
void Note(bool keyboard) {
    constexpr uint64_t kIdle = 500;  // ms
    static std::atomic<uint64_t> used[2];
    uint64_t now = GetTickCount64();
    used[keyboard] = now;
    if (g_kbm == keyboard || now - used[!keyboard] < kIdle) return;
    g_kbm = keyboard;
}

}  // namespace

bool Keyboard() { return g_kbm; }

void NoteKeyboard() { Note(true); }

uint16_t LegendButton(uint16_t key) {
    constexpr uint64_t kShown = 250;  // ms, drawn every frame
    for (const LegendKey& k : g_legend_keys)
        if (k.key == key) return GetTickCount64() - k.seen < kShown ? k.button : 0;
    return 0;
}

void NotePad(const input::Pad& pad) {
    if (!pad.connected) return;
    bool used = pad.buttons || pad.left_trigger > 60 || pad.right_trigger > 60 || std::abs(pad.lx) > 16000 ||
                std::abs(pad.ly) > 16000 || std::abs(pad.rx) > 16000 || std::abs(pad.ry) > 16000;
    if (!used) return;
    g_ps_pad = pad.playstation;
    Note(false);
}

bool TakeTextsStale() {
    int style = Style();
    return g_texts_style.exchange(style) != style;
}

void Start() { g_kbm = input::KeyboardPort() >= 0 && !input::AnyConnected(); }

// a binding was read (name without ACTION_)
void BindingRead(PPCContext& ctx, uint8_t* base, const std::string& name, uint32_t table, uint16_t key) {
    g_scans[name] = key;
    if (!table) return;
    if (ShowsKeys()) {
        uint16_t own = ScanOf(KeyboardTwin(name));
        if (IsKey(own)) WriteTexts(ctx, base, table, name, own);
    } else if (uint16_t button = WheelButton(name)) {
        WriteTexts(ctx, base, table, name, button);
    } else if (!name.empty() && name.back() == '2') {
        std::string twin = name.substr(0, name.size() - 1);
        if (IsPad(key) && IsKey(ScanOf(twin))) WriteTexts(ctx, base, table, twin, key);
    }
}

}  // namespace key_glyphs

// icon texture name for a binding
PPC_EXTERN_FUNC(sub_82310F50);
PPC_EXTERN_FUNC(__imp__sub_82311100);
PPC_FUNC(sub_82311100) {
    uint32_t out = uint32_t(ctx.r[4]);
    __imp__sub_82311100(ctx, base);
    const char* action = reinterpret_cast<const char*>(base + out + 4);
    if (!key_glyphs::ShowsKeys()) {
        uint16_t button = std::strncmp(action, "ACTION_", 7) ? 0 : key_glyphs::WheelButton(action + 7);
        if (ctx.r[3] || !button) return;
        ctx.r[3] = button - 0x80;
        sub_82310F50(ctx, base);
        return;
    }
    if (std::strncmp(action, "ACTION_", 7)) return;
    uint16_t key = key_glyphs::ScanOf(key_glyphs::KeyboardTwin(action + 7));
    if (!key_glyphs::IsKey(key) || key >= key_glyphs::kSlots) return;
    // darkling wheel: grow away from the label
    uint32_t lr = uint32_t(ctx.lr), slot = key;
    if (lr >= SYM_Wheel_IconsFrom && lr < SYM_Wheel_IconsTo) {
        bool right = !std::strcmp(action + 7, "GUNNER") || !std::strcmp(action + 7, "KAMIKAZE");
        slot += (right ? key_glyphs::kGrowLeft : key_glyphs::kGrowRight) * key_glyphs::kSlots;
    }
    if (uint32_t block = key_glyphs::Block(ctx, base)) ctx.r[3] = block + slot * key_glyphs::kSlotSize;
}

// texture lookup by name
PPC_EXTERN_FUNC(__imp__sub_8277CBD0);
PPC_FUNC(sub_8277CBD0) {
    uint8_t align = key_glyphs::kLabelAfter;
    uint16_t key = key_glyphs::SlotKey(uint32_t(ctx.r[4]), &align);
    if (key_glyphs::g_legend && ctx.r[4])
        for (auto& k : key_glyphs::g_legend_keys)
            if (!std::strcmp(reinterpret_cast<const char*>(base + uint32_t(ctx.r[4])), k.icon)) k.seen = GetTickCount64();
    if (key)
        ctx.r[4] = SYM_Str_ButtonA;  // for its size
    else if (key_glyphs::ShowsKeys() && ctx.r[4] && uint32_t(ctx.lr) != SYM_Legend_PreloadReturn)  // not during preload
        key = key_glyphs::MenuKey(reinterpret_cast<const char*>(base + uint32_t(ctx.r[4])));
    // HUD's B (skip conversation) is reload in play, not Esc
    if (key == 0x01 && uint32_t(ctx.lr) == SYM_Wheel_EscReturn) {
        uint16_t reload = key_glyphs::ScanOf("RELOAD");
        key = key_glyphs::IsKey(reload) ? reload : 0x13;
    }
    if (!key && ctx.r[4])
        if (uint32_t icon = key_glyphs::PsIcon(ctx, base, uint32_t(ctx.r[4]))) ctx.r[4] = icon;
    __imp__sub_8277CBD0(ctx, base);
    key_glyphs::g_next = key;
    key_glyphs::g_next_align = align;
}

// painter's texture
PPC_EXTERN_FUNC(__imp__sub_82347448);
PPC_FUNC(sub_82347448) {
    uint32_t painter = uint32_t(ctx.r[3]);
    uint16_t key = std::exchange(key_glyphs::g_next, uint16_t(0));
    __imp__sub_82347448(ctx, base);
    auto& list = key_glyphs::g_painters;
    for (size_t i = 0; i < list.size(); i++)
        if (list[i].painter == painter) {
            list.erase(list.begin() + i);
            break;
        }
    if (key) list.push_back({painter, key, key_glyphs::g_next_align});
}

// quad draw: skipped for keys, the name drawn instead
PPC_EXTERN_FUNC(__imp__sub_82347838);
PPC_FUNC(sub_82347838) {
    uint32_t painter = uint32_t(ctx.r[3]);
    auto& list = key_glyphs::g_painters;
    uint16_t key = 0;
    uint8_t align = key_glyphs::kLabelAfter;
    for (size_t i = 0; i < list.size(); i++)
        if (list[i].painter == painter) {
            key = list[i].key;
            align = list[i].align;
            list.erase(list.begin() + i);
            break;
        }
    if (!key) {
        __imp__sub_82347838(ctx, base);
        return;
    }
    uint32_t clip = uint32_t(ctx.r[4]), rect = uint32_t(ctx.r[5]), colour = uint32_t(ctx.r[6]);
    key_glyphs::DrawKey(ctx, base, painter, clip, rect, colour, key, align, uint32_t(ctx.lr));
}

// (table, name, string) with the string freed: a binding's texts, written with the Xbox button names
PPC_EXTERN_FUNC(__imp__sub_8275D418);
PPC_FUNC(sub_8275D418) {
    if (key_glyphs::g_binding && key_glyphs::PlayStation()) {
        uint32_t string = uint32_t(ctx.r[5]);
        std::string text = guest_reg::Text(base, string), ps = key_glyphs::PsText(text);
        if (ps != text) {
            guest_reg::Guest g(ctx, base);
            g.Call(SYM_String_Destroy, string);
            g.Call(SYM_String_Make, string, g.Str(ps.c_str()));
        }
    }
    __imp__sub_8275D418(ctx, base);
}

// the controller screen's attributes: (window, , name, value)
PPC_EXTERN_FUNC(__imp__sub_823B1AB0);
PPC_FUNC(sub_823B1AB0) {
    std::string name = guest_reg::Text(base, uint32_t(ctx.r[5]));
    if (name == "BUTTON" || name == "MP_BUTTON") {
        key_glyphs::g_ps_layout = key_glyphs::PlayStation();
        std::string value = guest_reg::Text(base, uint32_t(ctx.r[6]));
        std::string label = key_glyphs::g_ps_layout ? key_glyphs::PsLabel(value) : value;
        if (label != value) {
            const uint64_t r3 = ctx.r[3], r4 = ctx.r[4], r5 = ctx.r[5];
            guest_reg::Guest g(ctx, base);
            uint32_t holder = uint32_t(g.ctx.r[1]) + 0x80;
            g.Call(SYM_String_Make, holder, g.Str(label.c_str()));
            ctx.r[3] = r3;
            ctx.r[4] = r4;
            ctx.r[5] = r5;
            ctx.r[6] = holder;
            __imp__sub_823B1AB0(ctx, base);
            g.Call(SYM_String_Destroy, holder);
            return;
        }
    }
    __imp__sub_823B1AB0(ctx, base);
}

// text calls: remember font and arguments
static void NoteText(PPCContext& ctx) {
    if (key_glyphs::g_drawing || !ctx.r[5]) return;
    auto& shifts = key_glyphs::g_shifts;
    if (!shifts.empty()) {
        uint64_t now = GetTickCount64();
        float x = float(ctx.f[1]), y = float(ctx.f[2]);
        for (size_t i = 0; i < shifts.size();) {
            const auto& shift = shifts[i];
            if (shift.until < now) {
                shifts.erase(shifts.begin() + i);
                continue;
            }
            float h = shift.y1 - shift.y0;
            // from the text's units to the icon's
            float unit = shift.scale > 0 ? key_glyphs::F32(uint32_t(ctx.r[3]) + key_glyphs::kScaleX) / shift.scale : 1;
            if (unit > 0 && uint32_t(ctx.r[4]) == shift.clip && x * unit > shift.x0 && x * unit <= shift.x0 + 5 * h &&
                y >= shift.y0 - h && y <= shift.y1) {
                ctx.f[1] = x + shift.by / unit;
                break;
            }
            i++;
        }
    }
    auto& t = key_glyphs::g_text;
    t.font = uint32_t(ctx.r[5]);
    t.r9 = ctx.r[9];
    uint32_t sp = uint32_t(ctx.r[1]);
    for (int i = 0; i < 12; i++) t.stack[i] = kernel::R32(sp + 0x54 + 4 * i);
    t.clip = uint32_t(ctx.r[4]);
    t.y = float(ctx.f[2]);
    t.have = true;
    key_glyphs::g_recent[key_glyphs::g_recent_next++ % 16] = t;
}

PPC_EXTERN_FUNC(__imp__sub_8234C680);
PPC_FUNC(sub_8234C680) {
    NoteText(ctx);
    __imp__sub_8234C680(ctx, base);
}

// two-key prompt's "or"
PPC_EXTERN_FUNC(__imp__sub_8234B410);
PPC_FUNC(sub_8234B410) {
    if (key_glyphs::ShowsKeys() && uint32_t(ctx.lr) == SYM_KeyPair_OrReturn) ctx.f[1] += key_glyphs::PairShift();
    __imp__sub_8234B410(ctx, base);
}

PPC_EXTERN_FUNC(__imp__sub_8234C7E0);
PPC_FUNC(sub_8234C7E0) {
    NoteText(ctx);
    __imp__sub_8234C7E0(ctx, base);
}
