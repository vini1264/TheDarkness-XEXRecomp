// F10 menu panel: one centred window with tabs, rows and a footer
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <string>
#include <utility>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/app.h"
#include "game/menu_panel.h"

namespace menu::panel {

namespace {

constexpr ImVec4 kBackground{0.0f, 0.0f, 0.0f, 0.94f};
constexpr ImVec4 kBorder{0.58f, 0.58f, 0.60f, 0.90f};
constexpr ImVec4 kLine{0.58f, 0.58f, 0.60f, 0.45f};
constexpr ImVec4 kText{0.90f, 0.91f, 0.91f, 1.0f};
constexpr ImVec4 kHeading{0.55f, 0.78f, 0.25f, 1.0f};
constexpr ImVec4 kSelected{0.23f, 0.35f, 0.08f, 1.0f};
constexpr ImVec4 kTab{0.12f, 0.12f, 0.13f, 1.0f};
constexpr ImVec4 kTabHovered{0.18f, 0.28f, 0.06f, 1.0f};
constexpr ImVec4 kButton{0.17f, 0.17f, 0.18f, 1.0f};
constexpr ImVec4 kButtonHovered{0.29f, 0.45f, 0.10f, 1.0f};

constexpr float kFontPixels = 13;  // ImGui's own, on a screen 720 high
constexpr float kValueEms = 16;    // width of the value column

int g_page = 0;
bool g_focus_first = true;  // the page's first row takes the focus
bool g_confirming = false;
bool g_editing = false;
bool g_on_option = false;  // the focused row is an option
const char* g_hint = "";

uint16_t g_held_buttons = 0;
uint16_t g_sent_buttons = 0;  // to ImGui as keys
uint16_t g_pressed_buttons = 0;
bool g_fresh = true;                    // first frame open
std::atomic<bool> g_controller{false};  // used last, not the keyboard or mouse
std::atomic<bool> g_show_focus{false};  // keys or controller pick the row, not the mouse
bool g_hidden_focus = false;            // a row in view has the focus and nothing shows it
bool g_first_arrow = false;             // this key only shows the focus

// The controller: ImGui's own support only knows the first XInput one

void SendKeys(uint16_t buttons) {
    constexpr std::pair<input::Button, ImGuiKey> kKeys[] = {
        {input::kDpadUp, ImGuiKey_UpArrow},
        {input::kDpadDown, ImGuiKey_DownArrow},
        {input::kDpadLeft, ImGuiKey_LeftArrow},
        {input::kDpadRight, ImGuiKey_RightArrow},
        {input::kA, ImGuiKey_Space},
    };
    // changes only, or an idle controller lets go of the keyboard's keys
    for (auto [button, key] : kKeys)
        if ((buttons ^ g_sent_buttons) & button) ImGui::GetIO().AddKeyEvent(key, buttons & button);
    g_sent_buttons = buttons;
}

// up and down only: sideways would step options
uint16_t StickAsDpad(const input::Pad& pad) {
    constexpr int kFar = 0x4000;
    int x = std::abs(int(pad.lx)), y = std::abs(int(pad.ly));
    if (y < kFar || x > y) return 0;
    return pad.ly > 0 ? input::kDpadUp : input::kDpadDown;
}

void ReadController(bool typing) {
    bool front = GetForegroundWindow() == static_cast<HWND>(app::Window());
    input::Pad pad = front ? input::HeldOnAnyControllerPad() : input::Pad{};
    uint16_t held = pad.buttons | StickAsDpad(pad);
    // buttons held since before it opened do nothing
    g_pressed_buttons = g_fresh ? 0 : held & ~g_held_buttons;
    g_held_buttons = held;
    g_fresh = false;
    if (g_pressed_buttons) g_controller = g_show_focus = true;
    SendKeys(typing ? 0 : held & (g_sent_buttons | g_pressed_buttons));
}

void UpdateCursor() {
    static bool was_hidden = false;
    ImGuiIO& io = ImGui::GetIO();
    bool hide = g_controller;
    if (hide) {
        io.ConfigFlags |= ImGuiConfigFlags_NoMouse;
        ImGui::SetMouseCursor(ImGuiMouseCursor_None);
    } else {
        io.ConfigFlags &= ~ImGuiConfigFlags_NoMouse;
    }
    // Windows only asks for the cursor once the mouse moves
    HWND hwnd = static_cast<HWND>(app::Window());
    if (hide != was_hidden) PostMessageW(hwnd, WM_SETCURSOR, WPARAM(hwnd), MAKELPARAM(HTCLIENT, WM_MOUSEMOVE));
    was_hidden = hide;
}

// an arrow key with no row lit only shows the one it starts from
void UpdateFocus() {
    bool arrow = false;
    for (ImGuiKey key : {ImGuiKey_UpArrow, ImGuiKey_DownArrow, ImGuiKey_LeftArrow, ImGuiKey_RightArrow})
        arrow |= ImGui::IsKeyPressed(key);
    g_first_arrow = arrow && !g_show_focus && g_hidden_focus;
    if (g_first_arrow) ImGui::NavMoveRequestCancel();
    if (arrow) g_show_focus = true;
    ImGui::GetCurrentContext()->NavDisableHighlight = !g_show_focus;
}

// false while the mouse is used
bool ItemFocused() {
    // the arrow keys start from the row under the mouse
    bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenOverlappedByItem);
    if (hovered && !g_show_focus) ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
    if (!ImGui::IsItemFocused()) return false;
    g_hidden_focus = ImGui::IsItemVisible() && !hovered;
    return g_show_focus;
}

// Rows

struct RowBox {
    float x, y, w, h;
    float value_x, value_w;
    float block_x, block_w;  // the value and its arrows
};

RowBox MeasureRow() {
    float gap = ImGui::GetStyle().ItemSpacing.x;
    RowBox box;
    box.x = ImGui::GetCursorPosX();
    box.y = ImGui::GetCursorPosY();
    box.w = ImGui::GetContentRegionAvail().x;
    box.h = ImGui::GetFrameHeight();
    box.value_w = ImGui::GetFontSize() * kValueEms;
    box.block_w = box.h * 2 + box.value_w + gap * 2;
    box.block_x = box.x + box.w - box.block_w;
    box.value_x = box.block_x + box.h + gap;
    return box;
}

void RowLabel(const RowBox& box, const char* label) {
    ImGui::SetCursorPos(ImVec2(box.x + ImGui::GetStyle().ItemInnerSpacing.x, box.y));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
}

void RowValue(const RowBox& box, const char* value) {
    float pad = (box.value_w - ImGui::CalcTextSize(value).x) * 0.5f;
    ImGui::SetCursorPos(ImVec2(box.value_x + std::max(pad, 0.0f), box.y));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(value);
}

void EndRow(const RowBox& box) {
    ImGui::SetCursorPos(ImVec2(box.x, box.y));
    ImGui::Dummy(ImVec2(box.w, box.h));
}

// lights the last item when it has the focus
bool LightRow(const char* hint) {
    bool focused = ItemFocused();
    if (focused || ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenOverlappedByItem)) g_hint = hint;
    if (focused)
        ImGui::GetWindowDrawList()->AddRectFilled(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                                                  ImGui::GetColorU32(ImGuiCol_Header));
    return focused;
}

bool Arrow(const char* id, ImGuiDir dir, bool lit) {
    ImGui::PushStyleColor(ImGuiCol_Button, lit ? kButtonHovered : kButton);
    bool clicked = ImGui::ArrowButton(id, dir);
    ImGui::PopStyleColor();
    return clicked;
}

int Arrows(const RowBox& box, bool focused) {
    int step = 0;
    if (focused && !g_first_arrow)
        step = int(ImGui::IsKeyPressed(ImGuiKey_RightArrow)) - int(ImGui::IsKeyPressed(ImGuiKey_LeftArrow));
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav | ImGuiItemFlags_ButtonRepeat, true);
    ImGui::SetCursorPos(ImVec2(box.block_x, box.y));
    if (Arrow("##dec", ImGuiDir_Left, focused && ImGui::IsKeyDown(ImGuiKey_LeftArrow))) step = -1;
    ImGui::SetCursorPos(ImVec2(box.x + box.w - box.h, box.y));
    if (Arrow("##inc", ImGuiDir_Right, focused && ImGui::IsKeyDown(ImGuiKey_RightArrow))) step = 1;
    ImGui::PopItemFlag();
    return step;
}

// Window

void DrawTitle(bool tabs) {
    const char* title = "SETTINGS";
    float left = ImGui::GetCursorPosX();
    float room = ImGui::GetContentRegionAvail().x;
    float y = ImGui::GetCursorPosY();
    if (tabs && g_controller) {
        ImGui::TextUnformatted("LB");
        ImGui::SetCursorPos(ImVec2(left + room - ImGui::CalcTextSize("RB").x, y));
        ImGui::TextUnformatted("RB");
    }
    ImGui::SetCursorPos(ImVec2(left + std::floor((room - ImGui::CalcTextSize(title).x) * 0.5f), y));
    ImGui::TextUnformatted(title);
}

void DrawTabs(std::span<const Page> pages, bool typing) {
    int count = int(pages.size());
    int step = int(Pressed(input::kRightShoulder)) - int(Pressed(input::kLeftShoulder));
    if (g_confirming || typing) step = 0;
    if (step) {
        g_page = (g_page + step + count) % count;
        g_focus_first = true;
    }
    ImGui::PushStyleColor(ImGuiCol_Tab, kTab);
    ImGui::PushStyleColor(ImGuiCol_TabHovered, kTabHovered);
    ImGui::PushStyleColor(ImGuiCol_TabSelected, kSelected);
    ImGui::PushStyleColor(ImGuiCol_TabSelectedOverline, kBorder);
    ImGui::PushStyleVar(ImGuiStyleVar_TabRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_TabBarBorderSize, 0.0f);
    if (ImGui::BeginTabBar("##pages")) {
        float gaps = ImGui::GetStyle().ItemInnerSpacing.x * float(count - 1);
        float width = (ImGui::GetContentRegionAvail().x - gaps) / float(count);
        for (int i = 0; i < count; i++) {
            ImGui::SetNextItemWidth(width);
            ImGui::PushStyleColor(ImGuiCol_Text, i == g_page ? kHeading : kText);
            ImGuiTabItemFlags select = step && i == g_page ? ImGuiTabItemFlags_SetSelected : 0;
            if (ImGui::BeginTabItem(pages[i].title, nullptr, select)) {
                if (!step) g_page = i;
                ImGui::EndTabItem();
            }
            ImGui::PopStyleColor();
        }
        ImGui::EndTabBar();
    }
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(4);
}

void DrawRows(const Page& page) {
    float footer = ImGui::GetFrameHeightWithSpacing() + ImGui::GetFontSize();
    ImGui::BeginChild("##rows", ImVec2(0, -footer), ImGuiChildFlags_NavFlattened);
    // the controller has its own buttons for the tabs and the footer
    bool off_rows = g_controller && !g_confirming && !ImGui::IsWindowFocused();
    if (g_focus_first || off_rows) ImGui::SetKeyboardFocusHere();
    static const char* shown = nullptr;
    if (g_focus_first || shown != page.title) ImGui::SetScrollY(0);
    shown = page.title;
    g_focus_first = false;
    g_hint = "";
    g_on_option = false;
    g_hidden_focus = false;
    page.draw();
    const ImGuiWindow* rows = ImGui::GetCurrentWindow();
    ImGui::NavMoveRequestTryWrapping(ImGui::GetCurrentWindow(), ImGuiNavMoveFlags_LoopY);
    // the first row brings the heading above it into view
    bool moved = ImGui::GetCurrentContext()->NavJustMovedToId && ImGui::IsWindowFocused();
    if (moved && rows->NavRectRel[ImGuiNavLayer_Main].Min.y < ImGui::GetFontSize() * 3) ImGui::SetScrollY(0);
    ImGui::EndChild();
    ImGui::Separator();
}

bool FooterButton(const char* label, const char* button, float width) {
    std::string text = label;
    if (g_controller) text += std::string(" (") + button + ")";
    return ImGui::Button((text + "###" + label).c_str(), ImVec2(width, 0));
}

// false when backed out
bool DrawFooter(const Frame& frame) {
    float width = ImGui::GetFontSize() * 8;
    float gap = ImGui::GetStyle().ItemSpacing.x;
    ImVec2 at = ImGui::GetCursorPos();
    float room = ImGui::GetContentRegionAvail().x - (width + gap) * 3;
    // drawn by hand: a second line would make the window scroll
    ImVec2 hint = ImGui::GetCursorScreenPos();
    hint.y += ImGui::GetStyle().FramePadding.y;
    ImGui::GetWindowDrawList()->AddText(nullptr, 0, hint, ImGui::GetColorU32(ImGuiCol_TextDisabled), g_hint, nullptr,
                                        room);
    ImGui::SetCursorPos(ImVec2(at.x + room + gap, at.y));
    bool ready = !g_confirming && !frame.typing;
    bool back = FooterButton("Back", "B", width);
    if (Pressed(input::kB) && ready) {
        if (g_editing) ImGui::ClearActiveID();
        else back = true;
    }
    ImGui::SameLine();
    if (FooterButton("Defaults", "X", width) || (Pressed(input::kX) && ready)) g_confirming = true;
    ImGui::SameLine();
    ImGui::BeginDisabled(!frame.apply);
    bool apply = FooterButton("Apply", "A", width);
    ImGui::EndDisabled();
    if (Pressed(input::kA) && g_on_option && ready) apply = true;
    if (apply && frame.apply) frame.apply();
    return !back;
}

void DrawConfirm(const Page& page) {
    constexpr const char* kPopup = "##confirm";
    if (g_confirming && !ImGui::IsPopupOpen(kPopup)) ImGui::OpenPopup(kPopup);
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize;
    if (!ImGui::BeginPopupModal(kPopup, nullptr, kFlags)) return;
    float em = ImGui::GetFontSize();
    std::string question = std::string("Reset ") + page.title + " to default?";
    ImVec2 size(em * 10, 0);
    float spare = ImGui::CalcTextSize(question.c_str()).x - size.x * 2 - ImGui::GetStyle().ItemSpacing.x;
    float left = ImGui::GetCursorPosX();
    ImGui::SetCursorPosX(left + std::max(std::floor(-spare / 2), 0.0f));
    ImGui::TextUnformatted(question.c_str());
    ImGui::Dummy(ImVec2(0, em * 0.5f));
    ImGui::SetCursorPosX(left + std::max(std::floor(spare / 2), 0.0f));
    bool reset = ImGui::Button("Reset", size);
    ImGui::SetItemDefaultFocus();
    ImGui::SameLine();
    bool cancel = ImGui::Button("Cancel", size) || Pressed(input::kB);
    bool key = ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_Space, false);
    reset |= key && !g_show_focus;
    if (reset) page.restore();
    if (reset || cancel) g_confirming = false;
    if (!g_confirming) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

int PushColors() {
    constexpr std::pair<ImGuiCol, ImVec4> kColors[] = {
        {ImGuiCol_WindowBg, kBackground},
        {ImGuiCol_PopupBg, kBackground},
        {ImGuiCol_ModalWindowDimBg, ImVec4(0, 0, 0, 0.5f)},
        {ImGuiCol_Border, kBorder},
        {ImGuiCol_Text, kText},
        {ImGuiCol_Header, kSelected},
        {ImGuiCol_HeaderHovered, kSelected},
        {ImGuiCol_HeaderActive, kSelected},
        {ImGuiCol_Button, kButton},
        {ImGuiCol_ButtonHovered, kButtonHovered},
        {ImGuiCol_ButtonActive, kButtonHovered},
        {ImGuiCol_FrameBg, kTab},
        {ImGuiCol_FrameBgHovered, kTabHovered},
        {ImGuiCol_FrameBgActive, kSelected},
        {ImGuiCol_ScrollbarBg, ImVec4(0, 0, 0, 0)},
        {ImGuiCol_ScrollbarGrab, kSelected},
        {ImGuiCol_ScrollbarGrabHovered, kButtonHovered},
        {ImGuiCol_ScrollbarGrabActive, kBorder},
        {ImGuiCol_Separator, kLine},
        {ImGuiCol_NavHighlight, kBorder},
        {ImGuiCol_TextSelectedBg, kButtonHovered},
    };
    for (const auto& [slot, color] : kColors) ImGui::PushStyleColor(slot, color);
    return int(std::size(kColors));
}

}  // namespace

bool Pressed(input::Button button) { return g_pressed_buttons & button; }

bool EditingText() { return g_editing; }

void Open() {
    g_focus_first = g_fresh = true;
    g_confirming = false;
    g_show_focus = g_controller.load();
}

void Close() {
    SendKeys(0);
    g_editing = false;
    ImGui::GetIO().ConfigFlags &= ~ImGuiConfigFlags_NoMouse;
}

bool Back() { return std::exchange(g_confirming, false); }

void NoteMessage(uint32_t msg, intptr_t lp) {
    constexpr int kNudge = 4;  // pixels; a rumbling controller moves the mouse
    static int rest_x = 0, rest_y = 0;
    switch (msg) {
        case WM_MOUSEMOVE: {
            int x = int16_t(lp), y = int16_t(lp >> 16);
            if (g_show_focus && std::abs(x - rest_x) + std::abs(y - rest_y) <= kNudge) return;
            g_controller = g_show_focus = false;
            rest_x = x;
            rest_y = y;
            break;
        }
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN: g_controller = false; break;
        case WM_LBUTTONDOWN:
        case WM_RBUTTONDOWN:
        case WM_MBUTTONDOWN:
        case WM_MOUSEWHEEL: g_controller = g_show_focus = false; break;
    }
}

bool Draw(const Frame& frame) {
    ImGuiIO& io = ImGui::GetIO();
    io.KeyRepeatRate = 0.1f;  // held arrows step ten times a second
    // whole pixels, or the end of the list is never reached
    io.FontGlobalScale =
        std::round(kFontPixels * std::max(1.0f, io.DisplaySize.y / 720.0f)) / ImGui::GetFont()->FontSize;
    io.ConfigFlags &= ~ImGuiConfigFlags_NavEnableGamepad;
    if (frame.typing) io.ConfigFlags &= ~ImGuiConfigFlags_NavEnableKeyboard;
    else io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ReadController(frame.typing);
    UpdateCursor();
    if (!frame.typing) UpdateFocus();

    float em = std::round(kFontPixels * std::max(1.0f, io.DisplaySize.y / 720.0f));
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(em * 50, em * 32), ImGuiCond_Always);
    int colors = PushColors();
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(em * 1.6f, em * 1.2f));
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                                        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoTitleBar;
    bool open = true;
    if (ImGui::Begin("##settings", nullptr, kFlags)) {
        ImGui::BeginDisabled(frame.typing);
        DrawTitle(frame.pages.size() > 1);
        ImGui::PushItemFlag(ImGuiItemFlags_NoNav, g_controller);
        DrawTabs(frame.pages, frame.typing);
        ImGui::PopItemFlag();
        const Page& page = frame.pages[size_t(g_page)];
        DrawRows(page);
        ImGui::PushItemFlag(ImGuiItemFlags_NoNav, g_controller);
        open = DrawFooter(frame);
        ImGui::PopItemFlag();
        ImGui::EndDisabled();
        DrawConfirm(page);
    }
    ImGui::End();
    ImGui::PopStyleVar(4);
    ImGui::PopStyleColor(colors);
    g_editing = io.WantTextInput;
    return open;
}

void Section(const char* title) {
    float em = ImGui::GetFontSize();
    ImGui::Dummy(ImVec2(0, std::round(em * 0.5f)));
    ImGui::TextColored(kHeading, "%s", title);
    ImGui::Separator();
    ImGui::Dummy(ImVec2(0, std::round(em * 0.2f)));
}

void Note(const char* text) {
    ImGui::TextDisabled("%s", text);
}

int OptionRow(const char* label, const char* value, const char* hint, bool enabled) {
    RowBox box = MeasureRow();
    // only dimmed: ImGui jumps over a disabled row
    const ImGuiStyle& style = ImGui::GetStyle();
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, enabled ? style.Alpha : style.Alpha * style.DisabledAlpha);
    ImGui::PushID(label);
    ImGui::Selectable("##row", false, ImGuiSelectableFlags_AllowOverlap, ImVec2(box.w, box.h));
    bool focused = LightRow(hint);
    g_on_option |= focused;
    RowLabel(box, label);
    RowValue(box, value);
    int step = Arrows(box, focused);
    ImGui::PopID();
    ImGui::PopStyleVar();
    EndRow(box);
    return enabled ? step : 0;
}

bool KeyRow(const char* label, const char* value, const char* hint, bool picking) {
    RowBox box = MeasureRow();
    ImGui::PushID(label);
    bool picked = ImGui::Selectable("##row", false, ImGuiSelectableFlags_None, ImVec2(box.w, box.h));
    LightRow(hint);
    if (picking) g_hint = hint;
    RowLabel(box, label);
    if (picking) ImGui::PushStyleColor(ImGuiCol_Text, kHeading);
    RowValue(box, value);
    if (picking) ImGui::PopStyleColor();
    ImGui::PopID();
    EndRow(box);
    return picked;
}

bool TextRow(const char* label, char* text, size_t size, const char* empty, const char* hint) {
    RowBox box = MeasureRow();
    RowLabel(box, label);
    ImGui::SetCursorPos(ImVec2(box.block_x, box.y));
    ImGui::SetNextItemWidth(box.block_w);
    ImGui::PushID(label);
    ImGui::InputTextWithHint("##text", empty, text, size);
    bool done = ImGui::IsItemDeactivatedAfterEdit();
    if (ItemFocused() || ImGui::IsItemHovered() || ImGui::IsItemActive()) g_hint = hint;
    ImGui::PopID();
    EndRow(box);
    return done;
}

}  // namespace menu::panel
