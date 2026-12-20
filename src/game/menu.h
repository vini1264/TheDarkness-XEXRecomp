// F10 menu
#pragma once

#include <cstdint>

#include "core/input.h"

namespace menu {

bool Message(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);
void Ui(double fps);
void Pad(int port, input::Pad& pad);  // pads neutral while open
bool Open();

}  // namespace menu
