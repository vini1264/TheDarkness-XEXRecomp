#pragma once

#include <cstdint>

#include "xdk/hle.h"

namespace console {

// as typed in the console, false when it is no command
bool Type(PPCContext& ctx, uint8_t* base, uint32_t console, const char* line);

}  // namespace console
