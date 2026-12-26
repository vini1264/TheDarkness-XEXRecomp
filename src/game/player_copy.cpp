// What the player holds jumped for a frame while walking
#include "xdk/hle.h"

namespace {

// The view shows the last of the player's predicted copies. The game knows one by the
// copy after it (r11), but the newest has none: it took the world's clock and place
void Link(PPCContext& ctx, uint64_t object) {
    if (!ctx.r[11]) ctx.r[11] = kernel::R32(uint32_t(object) + SYM_Object_PreviousCopy);
}

}  // namespace

void DrawnCopy(PPCContext& ctx, uint8_t* base) {
    (void)base;
    Link(ctx, ctx.r[17]);
}

void PlacedCopy(PPCContext& ctx, uint8_t* base) {
    (void)base;
    Link(ctx, ctx.r[31]);
}

// what is tied to the player asks for their place
void AttachedCopy(PPCContext& ctx, uint8_t* base) {
    (void)base;
    Link(ctx, ctx.r[27]);
}
