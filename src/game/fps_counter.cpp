// FPS counter drawn through the engine's unused overlay message line.
#include <atomic>
#include <cmath>
#include <cstdio>

#include "game/options.h"
#include "kernel/memory.h"
#include "xdk/hle.h"

namespace options {

bool fps_counter = false;

}  // namespace options

namespace fps_counter {
namespace {

std::atomic<float> g_fps{0.0f};

constexpr float kX = 14.0f, kY = 10.0f;  // in the overlay's 640x480

uint32_t g_block = 0;
bool g_ready = false;  // drawing text before the menus load ends in a disc error

}  // namespace

void SetFps(double fps) { g_fps.store(float(fps), std::memory_order_relaxed); }

}  // namespace fps_counter

// font lookup by the menus
PPC_EXTERN_FUNC(__imp__sub_82343F28);
PPC_FUNC(sub_82343F28) {
    if (uint32_t(ctx.lr) == SYM_Fps_MenuFontReturn) fps_counter::g_ready = true;
    __imp__sub_82343F28(ctx, base);
}

// overlay's "is the message line empty" test
PPC_EXTERN_FUNC(__imp__sub_821F35F8);
PPC_FUNC(sub_821F35F8) {
    if (options::fps_counter && fps_counter::g_ready && uint32_t(ctx.lr) == SYM_Fps_OverlayEmptyReturn) {
        ctx.r[3] = 1;
        return;
    }
    __imp__sub_821F35F8(ctx, base);
}

// text draw: r8 text, r9 colour, f1/f2 position, f3 size
PPC_EXTERN_FUNC(__imp__sub_8234AFD8);
PPC_FUNC(sub_8234AFD8) {
    if (uint32_t(ctx.lr) == SYM_Fps_OverlayTextReturn && options::fps_counter && fps_counter::g_ready) {
        using namespace fps_counter;
        if (!g_block) g_block = mem::AllocSystem(32);
        if (!g_block) return;
        char line[24];
        std::snprintf(line, sizeof(line), "%d FPS", int(std::lround(g_fps.load(std::memory_order_relaxed))));
        for (uint32_t i = 0;; i++) {
            kernel::W8(g_block + i, uint8_t(line[i]));
            if (!line[i]) break;
        }
        kernel::W32(g_block + 24, 0xFFFFFFFFu);
        ctx.r[8] = g_block;
        ctx.r[9] = g_block + 24;
        ctx.f[1] = kX;
        ctx.f[2] = kY;
        ctx.f[3] = -1.0;
    }
    __imp__sub_8234AFD8(ctx, base);
}
