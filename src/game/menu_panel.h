// Look and controls of the F10 menu, after the SDK's settings panel
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "core/input.h"

namespace menu::panel {

struct Page {
    const char* title;
    void (*draw)();
    void (*restore)();  // the Defaults button
};

struct Frame {
    std::span<const Page> pages;
    void (*apply)();  // null when nothing waits for it
    bool typing;      // a key is being picked: nothing else reacts
};

void Open();
void Close();
bool Draw(const Frame& frame);  // false when backed out
bool Back();                    // takes back a question, false when there is none
bool EditingText();
bool Pressed(input::Button button);  // on any controller, this frame
void NoteMessage(uint32_t msg, intptr_t lp);  // window thread

// rows of a page; the hint shows beside the buttons
void Section(const char* title);
int OptionRow(const char* label, const char* value, const char* hint, bool enabled = true);  // -1 or 1 when stepped
bool KeyRow(const char* label, const char* value, const char* hint, bool picking);           // true when picked
bool TextRow(const char* label, char* text, size_t size, const char* empty, const char* hint);  // true when done
void Note(const char* text);

}  // namespace menu::panel
