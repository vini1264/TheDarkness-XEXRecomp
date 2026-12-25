#pragma once
#include <cstdint>

#include <imgui.h>

namespace input {
struct Pad;
}

// Settings panel on F10, enabled through GameInfo
namespace app::panel {

void Draw(double fps);
bool Message(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);  // F10 toggles, Escape closes
void Pad(int port, input::Pad& pad);  // the game gets no buttons while the panel is open

bool IsOpen();
void Toggle();

// the 2005 Xbox 360 logo's green, silver and grey on black
struct Colors {
    ImVec4 background{0.0f, 0.0f, 0.0f, 0.94f};
    ImVec4 border{0.58f, 0.58f, 0.60f, 0.90f};
    ImVec4 line{0.58f, 0.58f, 0.60f, 0.45f};
    ImVec4 text{0.90f, 0.91f, 0.91f, 1.0f};
    ImVec4 heading{0.55f, 0.78f, 0.25f, 1.0f};  // section titles and the open tab
    ImVec4 selected{0.23f, 0.35f, 0.08f, 1.0f};
    ImVec4 tab{0.12f, 0.12f, 0.13f, 1.0f};
    ImVec4 tab_hovered{0.18f, 0.28f, 0.06f, 1.0f};
    ImVec4 button{0.17f, 0.17f, 0.18f, 1.0f};
    ImVec4 button_hovered{0.29f, 0.45f, 0.10f, 1.0f};
};
void SetColors(const Colors& colors);
const Colors& GetColors();

// a page beside RECOMP SETTINGS
struct Tab {
    const char* title;
    void (*draw)();
    void (*restore)();  // the Defaults button; null leaves out Defaults and Apply
};
void AddTab(const Tab& tab);

// What a tab draws with

void Section(const char* title);
int OptionRow(const char* label, const char* value);  // -1 or 1 when stepped, else 0
bool ButtonRow(const char* label);                    // true when picked
void SetHint(const char* text);                       // beside the buttons, for this frame

// label on the left, value and arrows on the right
struct RowBox {
    float row_w;
    float row_h;
    float value_w;
    float block_w;
    float row_x;
    float row_y;
};
RowBox MeasureRow();
void RowLabel(const RowBox& box, const char* label);
void EndRow(const RowBox& box);  // moves the cursor past the row

int Wrap(int index, int step, int count);
// value clamped to lo to hi, stepped by inc and wrapping around
int StepRange(int value, int lo, int hi, int inc, int step);

}  // namespace app::panel
