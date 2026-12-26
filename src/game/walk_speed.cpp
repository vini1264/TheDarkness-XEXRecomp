// Fast walking: straight as fast as the game's diagonal, 41% more
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "game/options.h"
#include "xdk/hle.h"

namespace options {

bool fast_walking = false;

}  // namespace options

namespace {

constexpr float kDiagonal = 1.41421356f;

std::atomic<uint32_t> g_campaign{0};  // its game object, 0 in multiplayer

float LoadFloat(uint32_t at) {
    uint32_t bits = kernel::R32(at);
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

void StoreFloat(uint32_t at, float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    kernel::W32(at, bits);
}

// what the speeds are multiplied by: full keys and sticks reach 1 on the larger axis, at any angle
float Faster(uint8_t* base, uint32_t object, uint32_t move) {
    if (!options::fast_walking || !g_campaign) return 1;
    if (lifts::PlayerNumber() != (base[object + 368] << 8 | base[object + 369])) return 1;
    float forward = std::abs(LoadFloat(move));
    float side = std::abs(LoadFloat(move + 4));
    float pushed = std::hypot(forward, side);
    return pushed > 0 ? kDiagonal * (std::max)(forward, side) / pushed : 1;
}

}  // namespace

// the campaign's game object made
PPC_EXTERN_FUNC(__imp__sub_822BE360);
PPC_FUNC(sub_822BE360) {
    __imp__sub_822BE360(ctx, base);
    g_campaign = uint32_t(ctx.r[3]);
}

// and destroyed
PPC_EXTERN_FUNC(__imp__sub_8229E528);
PPC_FUNC(sub_8229E528) {
    uint32_t object = uint32_t(ctx.r[3]);
    g_campaign.compare_exchange_strong(object, 0);
    __imp__sub_8229E528(ctx, base);
}

// a walking step: the object r5, its move r8 (forward, side), on the server and in the view's replay
PPC_EXTERN_FUNC(__imp__sub_82133DD8);
PPC_FUNC(sub_82133DD8) {
    uint32_t player = kernel::R32(uint32_t(ctx.r[5]) + 396);
    float faster = player ? Faster(base, uint32_t(ctx.r[5]), uint32_t(ctx.r[8])) : 1;
    if (faster == 1) {
        __imp__sub_82133DD8(ctx, base);
        return;
    }
    const uint32_t speeds[] = {player + SYM_Player_SpeedSlow, player + SYM_Player_SpeedForward,
                               player + SYM_Player_SpeedSide};
    uint32_t kept[3];
    for (int i = 0; i < 3; i++) {
        kept[i] = kernel::R32(speeds[i]);
        StoreFloat(speeds[i], LoadFloat(speeds[i]) * faster);
    }
    __imp__sub_82133DD8(ctx, base);
    for (int i = 0; i < 3; i++) kernel::W32(speeds[i], kept[i]);
}
