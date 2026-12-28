#pragma once
#include <dxgiformat.h>

#include <cstdint>

#include "gpu/state.h"

namespace gpu {

struct Picture;  // gpu/render_hooks.h

// where the title's Direct3D put a render target in EDRAM
struct Edram {
    uint32_t base = 0;    // EDRAM tile
    uint32_t format = 0;  // RB_COLOR_INFO or RB_DEPTH_INFO format
    uint32_t samples = 1;
    uint32_t pitch = 0;  // title pixels
};

Edram ColorSurface(const State& s, uint32_t i);
Edram DepthSurface(const State& s);

// what every renderer keeps of a console render target
struct TargetBase {
    bool depth = false;
    Edram surface;
    uint32_t samples = 1;  // host samples
    uint32_t width = 0;    // title pixels, wider than the pitch when tiles are drawn as one
    uint32_t height = 0;
    uint32_t w = 0;  // host pixels
    uint32_t h = 0;
    float scale = 1;  // host pixels per title pixel
    DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM;  // as draws write it
    uint64_t key = 0;       // the copy RenderHooks::TargetKey picked
    float range = 1;        // colour is held divided by it
    uint64_t tag = ~0ull;   // the hooks'
    uint64_t used = 0;      // present it was last used in
    Picture* copy = nullptr;     // RenderContext::CopyTarget's
    Picture* stencil = nullptr;  // RenderContext::ReadStencil's
};

}  // namespace gpu
