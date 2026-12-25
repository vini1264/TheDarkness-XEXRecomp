// Subtitle size and centering
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "cpu/dispatch.h"
#include "game/options.h"
#include "kernel/memory.h"
#include "xdk/hle.h"

namespace options {

uint32_t subtitle_size = 75;
bool subtitle_center = true;

}  // namespace options

namespace {

constexpr uint32_t kUtilScale = 336, kUtilFontScale = 344;  // CRC_Util2D, x and y
constexpr uint32_t kFontSize = 20, kFontWidth = 28;         // font vtable slots
constexpr uint32_t kWidthArg = 108, kGapArg = 132;          // on the stack
constexpr uint32_t kStyleWrap = 0x2000, kStyleCenter = 0x800;
constexpr uint32_t kMaxLines = 31, kLineBytes = 1024;
constexpr uint32_t kClipAt = kMaxLines * 4, kLinesAt = kClipAt + 28;
constexpr float kBottom = 456.0f;  // of 480, enlarged text stays above it

thread_local uint32_t g_caller_sp = 0;  // of the subtitle function running

float LoadFloat(uint32_t va) {
    uint32_t v = kernel::R32(va);
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

void StoreFloat(uint32_t va, float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    kernel::W32(va, v);
}

void DrawSubtitles(PPCFunc* draw, PPCContext& ctx, uint8_t* base) {
    const uint32_t outer = std::exchange(g_caller_sp, uint32_t(ctx.r[1]));
    draw(ctx, base);
    g_caller_sp = outer;
}

// the dialogue also draws the HUD (Skip, prompts): only its own text counts
bool IsSubtitle(uint32_t sp) { return g_caller_sp && kernel::R32(kernel::R32(sp)) == g_caller_sp; }

}  // namespace

// Dialogue in the game
PPC_EXTERN_FUNC(__imp__sub_8230CFC8);
PPC_FUNC(sub_8230CFC8) { DrawSubtitles(__imp__sub_8230CFC8, ctx, base); }

// Cutscenes
PPC_EXTERN_FUNC(__imp__sub_8235ED68);
PPC_FUNC(sub_8235ED68) { DrawSubtitles(__imp__sub_8235ED68, ctx, base); }

// Videos
PPC_EXTERN_FUNC(__imp__sub_823A0490);
PPC_FUNC(sub_823A0490) { DrawSubtitles(__imp__sub_823A0490, ctx, base); }

// Text layout: r3 util, r4 clip, r5 font, r7 text, r10 style, f1/f2 position, f3 size
PPC_EXTERN_FUNC(__imp__sub_8234C900);
PPC_EXTERN_FUNC(sub_8234C4C0);  // wraps the text into lines
PPC_EXTERN_FUNC(sub_8234A0C8);  // line height
PPC_FUNC(sub_8234C900) {
    const uint32_t util = uint32_t(ctx.r[3]), font = uint32_t(ctx.r[5]), text = uint32_t(ctx.r[7]);
    const uint32_t style = uint32_t(ctx.r[10]), sp = uint32_t(ctx.r[1]);
    const float zoom = std::clamp(options::subtitle_size, 50u, 200u) / 100.0f;
    const bool original = zoom == 1 && !options::subtitle_center && !aspect::DisplayAspect();
    if (original || !text || !(style & kStyleWrap) || !IsSubtitle(sp))
        return __imp__sub_8234C900(ctx, base);
    static thread_local uint32_t block = 0;  // line pointers, clip rect, lines
    if (!block) block = mem::AllocSystem(kLinesAt + kMaxLines * kLineBytes);
    if (!block) return __imp__sub_8234C900(ctx, base);
    const uint32_t lines = block + kLinesAt;
    for (uint32_t i = 0; i < kMaxLines; i++) kernel::W32(block + 4 * i, lines + i * kLineBytes);

    // the game's clip rect scales with the text and would cut it
    const uint32_t clip = block + kClipAt, from = uint32_t(ctx.r[4]);
    const uint32_t rect[] = {kernel::R32(from), kernel::R32(from + 4), 0, 0, 4096, 4096};
    for (uint32_t i = 0; i < 6; i++) kernel::W32(clip + 4 * i, rect[i]);

    const PPCContext saved = ctx;
    const float x = float(saved.f[1]), y = float(saved.f[2]);
    const float width = float(int32_t(kernel::R32(sp + kWidthArg)));
    const float gap = float(int32_t(kernel::R32(sp + kGapArg)));
    uint32_t length = 0;
    while (kernel::R16(text + length * 2)) length++;
    ctx.r[4] = font;
    ctx.r[5] = uint32_t(width / zoom);
    ctx.r[6] = text;
    ctx.r[7] = length;
    ctx.r[8] = block;
    ctx.r[9] = kMaxLines;
    ctx.f[1] = saved.f[3];
    sub_8234C4C0(ctx, base);
    const uint32_t count = uint32_t(ctx.r[3]);

    auto measure = [&](uint32_t line) {
        ctx = saved;
        ctx.r[3] = font;
        PPCFunc* size = dispatch::Find(kernel::R32(kernel::R32(font) + kFontSize));
        PPCFunc* measured = dispatch::Find(kernel::R32(kernel::R32(font) + kFontWidth));
        if (!size || !measured) return 0.0f;
        size(ctx, base);
        ctx.f[1] *= saved.f[3];
        ctx.r[3] = font;
        ctx.r[5] = line;
        measured(ctx, base);
        return float(ctx.f[1]);
    };
    auto height = [&](uint32_t line) {
        ctx = saved;
        ctx.r[3] = font;
        ctx.r[4] = line;
        ctx.f[1] = saved.f[3];
        sub_8234A0C8(ctx, base);
        return (float(int32_t(ctx.r[3])) + gap) * zoom;
    };
    float total = 0;
    for (uint32_t i = 0; i < count; i++) total += height(lines + i * kLineBytes);

    const float font_x = LoadFloat(util + kUtilFontScale), font_y = LoadFloat(util + kUtilFontScale + 4);
    const float ratio = LoadFloat(util + kUtilScale + 4) / LoadFloat(util + kUtilScale);
    float zoom_x = font_x * zoom, zoom_y = font_y * zoom;
    // the game sizes the text by the whole frame, not its 16:9 part
    if (aspect::DisplayAspect()) {
        zoom_x = (font_x == 1 ? 1.0f : 1.5f) * zoom;
        zoom_y = zoom_x / ratio;
    }
    const float middle = 480.0f * 8 / 9 * ratio;  // of the 16:9 part, 480 high
    const bool center = options::subtitle_center || (style & kStyleCenter);
    float at = zoom > 1 ? (std::min)(y, kBottom - total + gap * zoom) : y;
    StoreFloat(util + kUtilFontScale, zoom_x);
    StoreFloat(util + kUtilFontScale + 4, zoom_y);
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t line = lines + i * kLineBytes;
        const float left = center ? middle - measure(line) * zoom_x / 2 : x;
        ctx = saved;
        ctx.r[4] = clip;
        ctx.r[6] = 0;
        ctx.r[7] = line;
        ctx.r[10] = style & ~(kStyleWrap | kStyleCenter);
        ctx.f[1] = left;
        ctx.f[2] = at;
        __imp__sub_8234C900(ctx, base);
        at += height(line);
    }
    StoreFloat(util + kUtilFontScale, font_x);
    StoreFloat(util + kUtilFontScale + 4, font_y);
    ctx = saved;
    ctx.r[3] = count;
}
