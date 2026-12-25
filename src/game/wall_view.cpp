// The view jumped after leaving a wall, and when the body switched its pose
#include <algorithm>
#include <cmath>
#include <cstring>

#include "xdk/hle.h"

namespace {

constexpr double kEase = 0.15;     // seconds
constexpr double kPoseSpeed = 30;  // units a second, faster is a switch of pose

double g_slack = 0;  // how far over its limit the eye may still be

double LoadFloat(uint32_t at) {
    uint32_t bits = kernel::R32(at);
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

}  // namespace

// Every frame: the eye's place f20 f21, the body r16, now f14
void EyePlace(PPCContext& ctx, uint8_t* base) {
    (void)base;
    static double seen = 0, last[2] = {};
    uint32_t body = uint32_t(ctx.r[16]);
    double now = ctx.f[14], x = ctx.f[20] - LoadFloat(body + 128), y = ctx.f[21] - LoadFloat(body + 132);
    double place[2];  // along the body's own axes: turning is no jump
    for (uint32_t i = 0; i < 2; i++) place[i] = x * LoadFloat(body + 80 + i * 16) + y * LoadFloat(body + 84 + i * 16);
    double passed = now - seen, jump = std::hypot(place[0] - last[0], place[1] - last[1]);
    if (passed > 0 && passed < 0.1) {
        g_slack *= std::exp(-passed / kEase);
        g_slack += (std::max)(0.0, jump - kPoseSpeed * passed);
    } else if (passed != 0) {
        g_slack = 0;
    }
    seen = now;
    std::copy(place, place + 2, last);
}

// How far the eye may be from its place (f0 now, f9 at most), f13 seconds after a wall held it
void EyeOffWall(PPCContext& ctx, uint8_t* base) {
    (void)base;
    static double held = 0;
    double now = ctx.f[14], since = ctx.f[13], over = ctx.f[0] - ctx.f[9];
    // the game lets go of the limit for 0.5 s: it comes back little by little instead
    if (now - since != held) {
        held = now - since;
        g_slack = over * std::exp(-since / kEase);
    }
    g_slack = (std::min)(over, g_slack);
    ctx.f[9] += g_slack;
    ctx.f[13] = 1;
}
