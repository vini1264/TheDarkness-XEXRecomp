// Field of view option and a smooth aim zoom.
#include "game/options.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "xdk/hle.h"

namespace options {

uint32_t fov = 0;

}  // namespace options

namespace {

constexpr float kGameFov = 70.0f;  // across 4:3
constexpr float kRadians = 3.14159265f / 180.0f;

float LoadFloat(uint32_t va) {
    uint32_t u = kernel::R32(va);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void StoreFloat(uint32_t va, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    kernel::W32(va, u);
}

}  // namespace

// Smooth, clock-timed aim zoom
namespace {

constexpr float kAimDegrees = 30.0f;
constexpr double kAimSeconds = 0.1;

uint32_t g_aim_player = 0;
double g_aim = -1;  // 0..1, -1 unknown
int64_t g_aim_time = 0;
bool g_aimed = false;  // the player walks at the aim's speed

int64_t Now(int64_t* frequency) {
    LARGE_INTEGER q, f;
    QueryPerformanceCounter(&q);
    QueryPerformanceFrequency(&f);
    *frequency = f.QuadPart;
    return q.QuadPart;
}

// aim state: 0 aimed, 1 aiming, 2 not aimed, 3 letting go
bool Aim(uint8_t* base, uint32_t player, uint32_t world, float& game) {
    uint8_t state = base[player + SYM_Player_AimState];
    if (state > 3) return false;
    float x = (float(int32_t(kernel::R32(world + 408))) + LoadFloat(player + SYM_Player_TickFraction) - float(kernel::R32(player + SYM_Player_AimStart))) *
              LoadFloat(world + 412) * 10.0f;
    float s = std::sin(std::clamp(x, 0.0f, 1.0f) * 0.785398163f);
    float unaimed = state == 1 ? game + kAimDegrees * s
                    : state == 3 ? game + kAimDegrees * (1.0f - s)
                    : state == 0 ? game + kAimDegrees
                                 : game;
    bool in = state == 0 || state == 1;
    int64_t frequency, now = Now(&frequency);
    if (g_aim < 0) g_aim = state == 0 ? 1.0 : state == 2 ? 0.0 : (state == 1 ? s / 0.70710678 : 1.0 - s / 0.70710678);
    else g_aim = std::clamp(g_aim + (in ? 1 : -1) * double(now - g_aim_time) / double(frequency) / kAimSeconds, 0.0, 1.0);
    g_aim_time = now;
    float eased = float((1.0 - std::cos(g_aim * 3.14159265358979)) * 0.5);
    game = unaimed - kAimDegrees * eased;
    return true;
}

}  // namespace

// View setup message (36/416); others must not be touched
PPC_EXTERN_FUNC(__imp__sub_821570E8);
PPC_FUNC(sub_821570E8) {
    uint32_t message = uint32_t(ctx.r[5]);
    bool view = kernel::R32(message) == 36 && kernel::R32(message + 44) == 416;
    uint32_t viewport = view ? kernel::R32(message + 40) : 0;
    uint32_t world = uint32_t(ctx.r[4]);
    g_aim_player = 0;
    __imp__sub_821570E8(ctx, base);
    if (!viewport) return;
    uint32_t player = std::exchange(g_aim_player, 0u);
    if (!player) g_aim = -1;
    else g_aimed = !(base[player + SYM_Player_AimState] & 2);
    float aimed = LoadFloat(viewport + 260);
    if (player && Aim(base, player, world, aimed)) {
        StoreFloat(viewport + 260, aimed);
        kernel::W8(viewport + 336, 1);
    }
    static uint32_t last_viewport = 0, last_fov = 0, last_option = 0;
    static float last_game = 0, last_widening = 1;
    float widening = aspect::ViewWidening();
    if (!options::fov && !last_option && widening == 1 && last_widening == 1) return;
    // Unchanged: rescale the game value, not ours
    uint32_t now = kernel::R32(viewport + 260);
    bool same = viewport == last_viewport && now == last_fov;
    if (same && options::fov == last_option && widening == last_widening) return;
    float game = same ? last_game : LoadFloat(viewport + 260);
    float scale = widening;
    if (options::fov) scale *= std::tan(float(options::fov) * 0.5f * kRadians) / std::tan(kGameFov * 0.5f * kRadians);
    float wanted = 2.0f * std::atan(std::tan(game * 0.5f * kRadians) * scale) / kRadians;
    StoreFloat(viewport + 260, wanted);
    kernel::W8(viewport + 336, 1);
    last_viewport = viewport;
    last_fov = kernel::R32(viewport + 260);
    last_option = options::fov;
    last_game = game;
    last_widening = widening;
}

// asked about the aiming player during the view handler
PPC_EXTERN_FUNC(__imp__sub_82128560);
PPC_FUNC(sub_82128560) {
    uint32_t player = uint32_t(ctx.r[3]) - SYM_Player_AimQuery;
    if (base[player + SYM_Player_AimState] <= 3) g_aim_player = player;
    __imp__sub_82128560(ctx, base);
}

// A move keeps the speed it had when sent: sent again when the aim changes
PPC_EXTERN_FUNC(sub_823FCB20);
PPC_EXTERN_FUNC(__imp__sub_823FC650);
PPC_FUNC(sub_823FC650) {  // the client's stick look, every frame
    static bool sent = false;
    if (g_aimed != sent) {
        sent = g_aimed;
        PPCContext call = ctx;
        sub_823FCB20(call, base);
    }
    __imp__sub_823FC650(ctx, base);
}
