// Even game time per frame, or the camera judders above 60 FPS
#include <algorithm>
#include <cmath>
#include <cstring>

#include "xdk/hle.h"

namespace {

constexpr int kFrames = 20;
constexpr double kPull = 0.1;  // per frame, towards the real clock

double g_steps[kFrames];
int g_count = 0;
double g_real = 0;
double g_even = 0;

// mean of the steps near the median: a hitch doesn't count
double Step() {
    int n = (std::min)(g_count, kFrames);
    double sorted[kFrames];
    std::copy(g_steps, g_steps + n, sorted);
    std::nth_element(sorted, sorted + n / 2, sorted + n);
    double median = sorted[n / 2], sum = 0;
    int used = 0;
    for (int i = 0; i < n; i++) {
        if (std::abs(g_steps[i] - median) > median * 0.5) continue;
        sum += g_steps[i];
        used++;
    }
    return used ? sum / used : median;
}

double Even(double now) {
    double real_step = now - g_real;
    g_real = now;
    if (real_step <= 0 || real_step > 0.25) {
        g_count = 0;
        return g_even = now;
    }
    g_steps[g_count++ % kFrames] = real_step;
    double step = Step();
    double off = now - (g_even + step);
    if (std::abs(off) > step * 0.75) return g_even = now;  // hitch or new frame rate
    return g_even += step + off * kPull;
}

float LoadFloat(uint32_t va) {
    uint32_t u = kernel::R32(va);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

double LoadDouble(uint32_t va) {
    uint64_t bits = uint64_t(kernel::R32(va)) << 32 | kernel::R32(va + 4);
    double d;
    std::memcpy(&d, &bits, 8);
    return d;
}

void StoreDouble(uint32_t va, double d) {
    uint64_t bits;
    std::memcpy(&bits, &d, 8);
    kernel::W32(va, uint32_t(bits >> 32));
    kernel::W32(va + 4, uint32_t(bits));
}

constexpr double kAhead = 0.001;  // seconds, or it falls in the tick before

// Commands last whole ms: the view's last one ends at the exact time
double CommandEnd(PPCContext& ctx, uint8_t* base, uint32_t end) {
    double plain = end / 128.0;
    if (uint8_t(ctx.r[SYM_Command_FullReg])) return plain;
    uint32_t client = uint32_t(ctx.r[SYM_Command_ClientReg]), packet = uint32_t(ctx.r[SYM_Command_PacketReg]);
    uint32_t last = 0;
    for (uint32_t i = SYM_Command_First; i < base[packet + 1]; i += base[packet + 3 + i] + SYM_Command_Header)
        last = base[packet + 4 + i];
    double raw = last / 128.0, period = LoadFloat(client + 412);
    double used = LoadFloat(kernel::R32(client + SYM_Client_Commands) + 36) / period;
    double since = g_even + kAhead - LoadDouble(client + SYM_Client_CommandTime);
    double exact = used + std::round(raw - used) + since * LoadFloat(client + 424) / period;
    if (!(std::abs(exact - raw) < 0.15)) return plain;
    exact = (std::max)(exact, 1 / 128.0);
    return end == last ? exact : (std::min)(plain, exact - 1 / 1024.0);
}

}  // namespace

// a command about to move the player: its part of the tick
void CommandStep(PPCContext& ctx, uint8_t* base) {
    uint32_t from = uint8_t(ctx.r[24]);
    double start = from ? CommandEnd(ctx, base, from) : 0;
    ctx.f[SYM_Command_StepReg] = float(CommandEnd(ctx, base, uint8_t(ctx.r[26])) - start);
}

// the command done: f0 = the player's fraction of the tick
void CommandDone(PPCContext& ctx, uint8_t* base) {
    ctx.f[0] = float(CommandEnd(ctx, base, uint8_t(ctx.r[26])));
}

// the stick's look: its clock at r1 + 88, f30 the least time between turns
void StickTime(PPCContext& ctx, uint8_t* base) {
    (void)base;
    StoreDouble(uint32_t(ctx.r[1]) + 88, g_even);
    ctx.f[30] = 0;  // 1/120 s, which skipped frames at 120 FPS
}

// time in seconds, a double at r3
PPC_EXTERN_FUNC(__imp__sub_820C86A8);
PPC_FUNC(sub_820C86A8) {
    bool frame = uint32_t(ctx.lr) == SYM_Client_FrameTimeReturn;
    uint32_t out = uint32_t(ctx.r[3]);
    __imp__sub_820C86A8(ctx, base);
    if (!frame) return;
    StoreDouble(out, Even(LoadDouble(out)));
}
