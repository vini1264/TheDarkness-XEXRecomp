// Non-16:9 aspect ratios; 2D kept in a 16:9 box
#include "game/options.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "app/app.h"
#include "core/input.h"
#include "core/log.h"
#include "xdk/hle.h"

namespace options {

uint32_t aspect_ratio = 0;

}  // namespace options

namespace aspect {
namespace {

constexpr uint32_t kTitleW = 1280, kTitleH = 720;
constexpr uint32_t kModeW = 64, kModeH = 68, kRendererModes = 24, kRendererMode = 304, kRendererReset = 3956;
constexpr uint32_t kUtilScale = 336, kUtilRect = 668;  // CRC_Util2D

std::atomic<uint32_t> g_frame{0};     // width << 16 | height, 0 before
std::atomic<uint32_t> g_renderer{0};
uint32_t g_mode = 0;                  // the 1280x720 mode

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

// 0 for the console's
float Wanted() {
    if (!app::Widescreen()) return 0;
    switch (options::aspect_ratio) {
        case 1: return 16.0f / 9.0f;
        case 2: return 16.0f / 10.0f;
        case 3: return 64.0f / 27.0f;
        default: {
            app::Mode m = app::CachedOutput();
            return m.height ? float(m.width) / float(m.height) : 0;
        }
    }
}

// Steps of 16, clamped to 3:2..2.4:1 (EDRAM)
uint32_t FrameFor(float aspect) {
    constexpr float kWide = 16.0f / 9.0f;
    if (!(aspect > 0) || std::abs(aspect - kWide) < 0.02f) return kTitleW << 16 | kTitleH;
    aspect = std::clamp(aspect, 1.5f, 2.4f);
    if (aspect > kWide) return uint32_t(std::lround(kTitleH * aspect / 16.0f) * 16) << 16 | kTitleH;
    return kTitleW << 16 | uint32_t(std::lround(kTitleW / aspect / 16.0f) * 16);
}

// false when the frame is already 16:9
bool Box(int w, int h, int& x0, int& y0, int& x1, int& y1) {
    if (w <= 0 || h <= 0) return false;
    int bw = std::min(w, (h * 16 + 4) / 9), bh = std::min(h, (w * 9 + 8) / 16);
    if (bw >= w - 1 && bh >= h - 1) return false;
    x0 = (w - bw) / 2, y0 = (h - bh) / 2, x1 = x0 + bw, y1 = y0 + bh;
    return true;
}

bool BoxedFrame(int x0, int y0, int x1, int y1, int& w, int& h) {
    uint32_t frame = g_frame;
    w = int(frame >> 16), h = int(frame & 0xFFFF);
    int bx0, by0, bx1, by1;
    return frame && Box(w, h, bx0, by0, bx1, by1) && x0 == bx0 && y0 == by0 && x1 == bx1 && y1 == by1;
}

// 640x480 layout scale, frame to box
bool ToBox(float& s, int w, int h, int bw, int bh) {
    const float from[3] = {w / 640.0f, h / 480.0f, h / 640.0f}, to[3] = {bw / 640.0f, bh / 480.0f, bh / 640.0f};
    for (int i = 0; i < 3; i++)
        if (std::abs(s - from[i]) < 0.005f) {
            s = to[i];
            return true;
        }
    return false;
}

bool ScaleToBox(uint32_t va, int w, int h, int x0, int y0, int x1, int y1) {
    float sx = LoadFloat(va), sy = LoadFloat(va + 4);
    if (!ToBox(sx, w, h, x1 - x0, y1 - y0) || !ToBox(sy, w, h, x1 - x0, y1 - y0)) return false;
    StoreFloat(va, sx);
    StoreFloat(va + 4, sy);
    return true;
}

}  // namespace

float DisplayAspect() {
    uint32_t frame = g_frame;
    if (!frame || frame == (kTitleW << 16 | kTitleH)) return 0;
    return float(frame >> 16) / float(frame & 0xFFFF);
}

float ViewWidening() {
    uint32_t frame = g_frame;
    uint32_t w = frame >> 16, h = frame & 0xFFFF;
    if (!frame || w * 9 >= h * 16) return 1.0f;
    return (16.0f / 9.0f) / (float(w) / float(h));
}

void Apply() {
    uint32_t renderer = g_renderer;
    if (!renderer || FrameFor(Wanted()) == g_frame) return;
    kernel::W32(renderer + kRendererReset, 1);  // rebuilt after the next present
}

}  // namespace aspect

// Renderer setup: resize the 1280x720 mode to the wanted frame.
PPC_EXTERN_FUNC(__imp__sub_8223E268);
PPC_FUNC(sub_8223E268) {
    uint32_t renderer = uint32_t(ctx.r[3]);
    uint32_t modes = kernel::R32(renderer + aspect::kRendererModes);
    uint32_t list = modes ? kernel::R32(modes + 24) : 0;
    int index = int(kernel::R32(renderer + aspect::kRendererMode));
    uint32_t mode = list && index >= 0 ? kernel::R32(list + 4 * uint32_t(index)) : 0;
    if (mode && kernel::R32(mode + aspect::kModeW) == aspect::kTitleW &&
        kernel::R32(mode + aspect::kModeH) == aspect::kTitleH)
        aspect::g_mode = mode;
    if (mode && mode == aspect::g_mode) {
        uint32_t frame = aspect::FrameFor(aspect::Wanted());
        kernel::W32(mode + aspect::kModeW, frame >> 16);
        kernel::W32(mode + aspect::kModeH, frame & 0xFFFF);
        if (frame != aspect::g_frame) LOGR("aspect: frame %u x %u", frame >> 16, frame & 0xFFFF);
        aspect::g_frame = frame;
    } else if (mode) {
        aspect::g_frame = 0;
    }
    aspect::g_renderer = renderer;
    __imp__sub_8223E268(ctx, base);
}

// 2D projection
PPC_EXTERN_FUNC(__imp__sub_823471F8);
PPC_FUNC(sub_823471F8) {
    uint32_t util = uint32_t(ctx.r[3]);
    uint32_t rect = util + aspect::kUtilRect;
    int x0 = int(kernel::R32(rect)), y0 = int(kernel::R32(rect + 4));
    int x1 = int(kernel::R32(rect + 8)), y1 = int(kernel::R32(rect + 12));
    int w, h;
    uint32_t scale = util + aspect::kUtilScale;
    if (aspect::BoxedFrame(x0, y0, x1, y1, w, h)) aspect::ScaleToBox(scale, w, h, x0, y0, x1, y1);
    __imp__sub_823471F8(ctx, base);
}

// CRC_Util2D begin: full-frame clip rect becomes the box
PPC_EXTERN_FUNC(__imp__sub_82347380);
PPC_FUNC(sub_82347380) {
    uint32_t util = uint32_t(ctx.r[3]);
    uint32_t caller = uint32_t(ctx.lr);
    __imp__sub_82347380(ctx, base);
    if (caller == SYM_Aspect_FadeBeginReturn || caller == SYM_Aspect_LevelFadeBeginReturn) return;  // fades cover the whole frame
    uint32_t frame = aspect::g_frame;
    uint32_t rect = util + aspect::kUtilRect;
    int x0 = int(kernel::R32(rect)), y0 = int(kernel::R32(rect + 4));
    int x1 = int(kernel::R32(rect + 8)), y1 = int(kernel::R32(rect + 12));
    if (!frame || x0 || y0 || x1 != int(frame >> 16) || y1 != int(frame & 0xFFFF)) return;
    if (!aspect::Box(x1, y1, x0, y0, x1, y1)) return;
    kernel::W32(rect, uint32_t(x0));
    kernel::W32(rect + 4, uint32_t(y0));
    kernel::W32(rect + 8, uint32_t(x1));
    kernel::W32(rect + 12, uint32_t(y1));
    ctx.r[3] = util;
    sub_823471F8(ctx, base);
}

// Menu legend ("B Back"), boxed for the call
PPC_EXTERN_FUNC(__imp__sub_8236D930);
PPC_FUNC(sub_8236D930) {
    uint32_t util = uint32_t(ctx.r[5]), scale = uint32_t(ctx.r[9]);
    uint32_t rect = util + aspect::kUtilRect;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0, w = 0, h = 0;
    if (util) {
        x0 = int(kernel::R32(rect)), y0 = int(kernel::R32(rect + 4));
        x1 = int(kernel::R32(rect + 8)), y1 = int(kernel::R32(rect + 12));
    }
    bool framed = util && aspect::BoxedFrame(x0, y0, x1, y1, w, h);
    float sx = scale ? aspect::LoadFloat(scale) : 0, sy = scale ? aspect::LoadFloat(scale + 4) : 0;
    bool boxed = framed && scale && aspect::ScaleToBox(scale, w, h, x0, y0, x1, y1);
    key_glyphs::g_legend = true;
    __imp__sub_8236D930(ctx, base);
    key_glyphs::g_legend = false;
    if (boxed) {
        aspect::StoreFloat(scale, sx);
        aspect::StoreFloat(scale + 4, sy);
    }
}

// Cube menus 2D: viewport rect to the box size
void BoxCubeLayout(PPCContext& ctx, uint8_t* base) {
    (void)base;
    uint32_t sp = uint32_t(ctx.r[1]);
    uint32_t rect = sp + 192 + aspect::kUtilRect;
    int x0 = int(kernel::R32(rect)), y0 = int(kernel::R32(rect + 4));
    int x1 = int(kernel::R32(rect + 8)), y1 = int(kernel::R32(rect + 12));
    int w, h;
    if (!aspect::BoxedFrame(x0, y0, x1, y1, w, h)) return;
    kernel::W32(sp + 160, 0);
    kernel::W32(sp + 164, 0);
    kernel::W32(sp + 168, uint32_t(x1 - x0));
    kernel::W32(sp + 172, uint32_t(y1 - y0));
}

namespace aspect {

float FrameAspect() { return app::FrameAspect(); }

void WindowToFrame(float& x, float& y) {
    float window = input::WindowAspect(), frame = FrameAspect();
    if (!(window > 0) || !(frame > 0)) return;
    if (window > frame) {  // pillarbox
        float part = frame / window;
        x = (x - (1 - part) / 2) / part;
    } else {  // letterbox
        float part = window / frame;
        y = (y - (1 - part) / 2) / part;
    }
}

void FrameToBox(float& x, float& y) {
    constexpr float kWide = 16.0f / 9.0f;
    float frame = FrameAspect();
    if (frame > kWide) {
        float part = kWide / frame;
        x = (x - (1 - part) / 2) / part;
    } else if (frame < kWide) {
        float part = frame / kWide;
        y = (y - (1 - part) / 2) / part;
    }
}

}  // namespace aspect
