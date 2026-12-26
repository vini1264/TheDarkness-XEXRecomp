// Walking on a moving lift: the view stuck, sank and jumped
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <utility>

#include "game/options.h"
#include "xdk/hle.h"

namespace {

// world units, the player is 56 tall: rounding, then a tick of falling
constexpr float kNudges[] = {0.01f, 0.5f};
constexpr float kLeastRide = 0.05f;  // a tick, less is rounding
constexpr float kMostRide = 32;      // more is a teleport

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

thread_local bool g_view_moves = false;
std::atomic<uint32_t> g_number{~0u};

struct {
    uint32_t object;  // the player as last replayed
    uint32_t tick;    // the last seen
    uint32_t left;    // the last with all its commands run
    float height;     // where they left the player
    float from;       // the same, before this tick
    bool next;        // that was the tick just before
    float ride;       // what the lift adds each tick
} g_ride;

PPC_EXTERN_FUNC(sub_8249D618);  // the world's object by its number
PPC_EXTERN_FUNC(sub_824A5CB0);  // does an object fit along a move?

// The lift pushes the player exactly to its floor: rounding puts them inside it
void LeaveFloor(PPCContext& ctx, uint8_t* base) {
    const PPCContext saved = ctx;
    uint32_t place = (uint32_t(saved.r[1]) - 0x400) & ~0xFu;
    ctx.r[1] = place - 0x100;
    ctx.r[4] = saved.r[5];
    sub_8249D618(ctx, base);
    uint32_t object = uint32_t(ctx.r[3]);
    auto fits = [&] {
        ctx.r[3] = saved.r[3];
        ctx.r[4] = saved.r[4];
        ctx.r[5] = saved.r[5];
        ctx.r[6] = ctx.r[7] = place;
        ctx.r[8] = 0;
        sub_824A5CB0(ctx, base);
        return uint8_t(ctx.r[3]) != 0;
    };
    if (object) {
        std::memcpy(base + place, base + object + 16, 64);  // its matrix, the height at 56
        float height = LoadFloat(place + 56);
        bool fit = fits();
        for (float nudge : kNudges) {
            if (fit) break;
            StoreFloat(place + 56, height + nudge);
            fit = fits();
            if (fit) StoreFloat(object + 72, height + nudge);
        }
    }
    ctx = saved;
}

}  // namespace

uint32_t lifts::PlayerNumber() { return g_number; }

// the player's commands replayed for the view: the world r4, the object r5, r7 the whole tick
PPC_EXTERN_FUNC(__imp__sub_821C9100);
PPC_FUNC(sub_821C9100) {
    uint32_t object = uint32_t(ctx.r[5]), tick = kernel::R32(uint32_t(ctx.r[4]) + 408);
    bool whole = uint8_t(ctx.r[7]) != 0;
    if (tick != g_ride.tick) {
        uint32_t ticks = tick - g_ride.left;
        float ride = ticks ? (LoadFloat(object + 136) - g_ride.height) / float(ticks) : 0;
        bool close = ticks <= 3 && std::abs(ride) < kMostRide;
        // going down, the player falls after the floor: not all of the ride shows
        bool falls = close && g_ride.ride < 0 && LoadFloat(object + 232) < 0;
        if (!falls) g_ride.ride = close && std::abs(ride) > kLeastRide ? ride : 0;
        g_ride.from = g_ride.height;
        g_ride.next = ticks == 1;
        g_ride.tick = tick;
    }
    g_ride.object = object;
    g_number = base[object + 368] << 8 | base[object + 369];
    g_view_moves = true;
    __imp__sub_821C9100(ctx, base);
    g_view_moves = false;
    if (whole) {
        g_ride.height = LoadFloat(object + 136);
        g_ride.left = tick;
    }
}

// one step of an object: the world r3, its number r5
PPC_EXTERN_FUNC(__imp__sub_82434820);
PPC_FUNC(sub_82434820) {
    bool view = std::exchange(g_view_moves, false);
    if (view) LeaveFloor(ctx, base);
    __imp__sub_82434820(ctx, base);
    g_view_moves = view;
}

// The eye follows the body from where it last was: that place rides too
void EyeOnLift(PPCContext& ctx, uint8_t* base) {
    (void)base;
    constexpr double kTicks = 30;  // a second
    double ticks = ctx.f[19] * kTicks;
    if (g_ride.ride == 0 || !(ticks > 0 && ticks < 3)) return;
    uint32_t height = uint32_t(ctx.r[18]) + SYM_Player_EyeHeight;
    StoreFloat(height, LoadFloat(height) + float(g_ride.ride * ticks));
}

// A tick's ride is spread over its frames, as the game does with a prediction error:
// it leaves out the first step up and half of every other step down
void SpreadRide(PPCContext& ctx, uint8_t* base) {
    (void)base;
    uint32_t object = uint32_t(ctx.r[22]), place = uint32_t(ctx.r[25]), world = uint32_t(ctx.r[27]);
    if (uint8_t(ctx.r[23]) || g_ride.ride == 0 || object != g_ride.object) return;
    if (kernel::R32(world + 408) != g_ride.tick) return;
    float height = LoadFloat(object + 136);
    // further away is not a ride: the body placed by an animation
    if (std::abs(LoadFloat(place + 8) - height) > 2 * std::abs(g_ride.ride)) return;
    float left = 1 - std::clamp(LoadFloat(world + 464), 0.0f, 1.0f);
    float ride = g_ride.ride < 0 && g_ride.next ? height - g_ride.from : g_ride.ride;
    StoreFloat(place + 8, height - ride * left);
}
