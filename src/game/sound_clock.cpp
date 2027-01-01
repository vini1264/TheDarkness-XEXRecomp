// The sound's clock put right at once after a stall: the game sped every sound up for seconds to make up for it
#include "xdk/hle.h"

// f13 = the lag in seconds the mixer catches up with by pitch, 2 in the game
void SoundLag(PPCContext& ctx, uint8_t* base) {
    (void)base;
    ctx.f[13] = 0.1;
}
