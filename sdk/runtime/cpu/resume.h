#pragma once
#include "cpu/ppc_context.h"

// Unwinds the host and enters the function again; nth 1: outermost
[[noreturn]] void ppc_enter_again(PPCContext& ctx, const PPCContext& regs, const PPCResumePoint& point, int nth);
