// The Darkness' heads at any frame rate as at 30 FPS: above it they came in front of the camera on turns
#include <cstring>

#include "xdk/hle.h"

namespace {

constexpr double kTick = 1 / 30.0;
constexpr uint32_t kFrameSeconds = 228;  // on 8272F7C8's stack

// The part of the way made in a frame, the game's is rate * seconds: the same lag as at 30 FPS
double Part(double part, double seconds) {
    if (seconds <= 0 || seconds >= kTick || part <= 0) return part;
    double lag = seconds / part - kTick;
    return lag > 0 ? float(seconds / (lag + seconds)) : part;
}

}  // namespace

// f0 = 1 - the cosine of the frame's turn, which pushes a head aside: it grows with the turn's square
void HeadPush(PPCContext& ctx, uint8_t* base) {
    (void)base;
    uint32_t bits = kernel::R32(uint32_t(ctx.r[1]) + kFrameSeconds);
    float seconds;
    std::memcpy(&seconds, &bits, 4);
    if (seconds > 0 && seconds < kTick) ctx.f[0] = float(ctx.f[0] * kTick / seconds);
}

// the push fading, and the head following its place
void HeadFollow(PPCContext& ctx, uint8_t* base) {
    (void)base;
    ctx.f[13] = Part(ctx.f[13], ctx.f[20]);
}

// the slower follow, after state 3 and during it
void HeadReturn(PPCContext& ctx, uint8_t* base) {
    (void)base;
    ctx.f[0] = Part(ctx.f[0], ctx.f[5]);
}

void HeadReach(PPCContext& ctx, uint8_t* base) {
    (void)base;
    ctx.f[0] = Part(ctx.f[0], ctx.f[20]);
}
