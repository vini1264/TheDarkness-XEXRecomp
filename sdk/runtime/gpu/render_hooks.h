#pragma once
// A game's hooks into the renderer, same on every backend
#include <dxgiformat.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "app/app.h"
#include "gpu/shaders.h"
#include "gpu/state.h"
#include "gpu/target.h"
#include "gpu/xenos_format.h"

struct tagRECT;

namespace gpu {

// an image a pass reads or draws, in the renderer's own form
struct Picture {
    uint32_t w = 0;
    uint32_t h = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
};

// all but None keep the target's alpha
enum class PassBlend : uint8_t {
    None,
    Over,      // premultiplied colour
    Alpha,     // weighed by the source's alpha
    Multiply,  // the target times the source
    Add,
};

// SM5 full screen pass: b1, t0 to t3, s0 linear, s1 point
struct PassInfo {
    const char* hlsl = nullptr;
    const char* vs = "vs";
    const char* ps = "psmain";
    const Picture* in[4] = {};
    const void* constants = nullptr;
    size_t bytes = 0;  // of constants, up to kPassBytes
    PassBlend blend = PassBlend::None;
    int32_t rect[4] = {};  // left, top, right, bottom; right 0: all
};
constexpr size_t kPassBytes = 256;

// a draw's fixed function states as the console's registers hold them
struct DrawStates {
    uint32_t blend[4] = {};      // RB_BLENDCONTROL of each colour target
    uint32_t color_mask = 0;     // RB_COLOR_MASK, four bits a target
    uint32_t color_control = 0;  // RB_COLORCONTROL's alpha to coverage, bit 4
    uint32_t depth_control = 0;  // RB_DEPTHCONTROL
    uint32_t stencil = 0;        // the read mask, the write mask from bit 8
    uint32_t stencil_ref = 0;
    uint32_t su_mode = 0;       // PA_SU_SC_MODE_CNTL
    float poly_offset[2] = {};  // slope per host pixel, then constant
};

// the targets a draw has bound, null for none
struct BoundTargets {
    TargetBase* color[4] = {};
    TargetBase* depth = nullptr;
};

// what the renderer lends the hooks, on the render thread
class RenderContext {
public:
    virtual app::Renderer Api() const = 0;
    // black without pixels; null on failure
    virtual Picture* MakePicture(uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* pixels = nullptr,
                                 uint32_t pitch = 0) = 0;
    virtual void ReleasePicture(Picture* p) = 0;
    // resolved, linear colour, depth 1 near; null on failure
    virtual Picture* ReadTarget(TargetBase& t) = 0;
    // valid until the next call for it
    virtual Picture* CopyTarget(TargetBase& t) = 0;
    // R8, 1 is 255; null on failure
    virtual Picture* ReadStencil(TargetBase& t) = 0;
    // the target a surface was drawn into, null when nothing drew there
    virtual TargetBase* FindTarget(const Edram& e, bool depth) = 0;
    // level 0 of a resolve; key: its target's; null for a cube
    virtual Picture* FindResolve(uint32_t address, uint64_t key = 0) = 0;
    // into a picture or a colour target; false when its shaders failed
    virtual bool RunPass(const PassInfo& p, Picture& out) = 0;
    virtual bool RunPass(const PassInfo& p, TargetBase& out) = 0;
    // from Drawn, before any pass; empty when depth only
    virtual std::string PixelHlsl() = 0;
    // from Drawn, before any pass; false: failed or building
    virtual bool Redraw(const std::string& pixel_hlsl, Picture& out) = 0;
    // true once a texel asked for frames ago arrived
    virtual bool ReadTexel(Picture& p, uint32_t x, uint32_t y, void* texel) = 0;
    virtual void Capture(TargetBase& t, const char* tag) = 0;    // F3: saves t as NNNN_tag_base
    virtual float Scale() const = 0;                             // render scale
    virtual void GuestSize(uint32_t& w, uint32_t& h) const = 0;  // the title's back buffer
    virtual uint64_t Presents() const = 0;

protected:
    ~RenderContext() = default;
};

// all on the render thread
class RenderHooks {
public:
    virtual ~RenderHooks() = default;
    virtual const ShaderHooks* Shaders() const { return nullptr; }
    // settings at init and each present; true remakes every target
    virtual bool Settings() { return false; }
    // every Picture is gone
    virtual void Reset(RenderContext&) {}
    // false leaves it unbound, key picks a copy
    virtual bool TargetKey(const Edram&, bool /*depth*/, uint64_t& /*key*/) { return true; }
    // size in title pixels
    virtual void MakeTarget(const Edram&, bool /*depth*/, uint32_t /*width*/, uint32_t /*height*/, float& /*scale*/,
                            uint32_t& /*samples*/, DXGI_FORMAT& /*fmt*/) {}
    virtual void BeginDraw(const State&) {}
    virtual void EndDraw() {}
    // false leaves the draw out; own copies clear fenced
    virtual bool Geometry(const State&, DrawArgs&) { return true; }
    // true when it used the context, which rebinds
    virtual bool Bound(RenderContext&, const State&, const BoundTargets&) { return false; }
    // key: that of the target it was resolved from
    virtual void Sample(uint32_t /*address*/, ShaderStage, uint32_t /*slot*/, uint64_t& /*key*/) {}
    // flags go to ShaderHooks::Fetched
    virtual void Sampled(const xenos::TextureFetch&, bool /*resolve*/, uint8_t /*decoded*/, uint8_t& /*flags*/) {}
    // a texture level decoded for upload
    virtual void Decoded(const xenos::TextureFetch&, uint32_t /*face*/, uint32_t /*level*/,
                         const std::vector<uint8_t>& /*px*/, uint32_t /*pitch*/, uint8_t& /*flags*/) {}
    virtual void Pipeline(const State&, DrawStates&) {}
    // host order; src_blend 1 without blending
    virtual void Constants(float (*/*vs*/)[4], float (*/*ps*/)[4], DrawConstants&, const TargetBase* /*rt*/,
                           uint32_t /*src_blend*/) {}
    // x, y, width, height in target pixels
    virtual void Viewport(const State&, const TargetBase&, float /*view*/[4], tagRECT& /*scissor*/) {}
    // a draw is done
    virtual void Drawn(RenderContext&, const State&) {}
    // the rect a clear covers within the scissor, null for all of it
    virtual const Rect* Clear(const State&, const Rect* rect) { return rect; }
    // false skips the copy, not the clear; tiles come twice
    virtual bool Resolving(RenderContext&, const State&, TargetBase&, const ResolveArgs&) { return true; }
    // it is copied, and not cleared yet: FindResolve has the texture
    virtual void Resolved(RenderContext&, const State&, TargetBase&, const ResolveArgs&) {}
    // from d3d::Post, in order with the draws
    virtual void Command(RenderContext&, const State&, uint32_t /*id*/, const float* /*p*/, uint32_t /*n*/) {}
    // null shows front, itself null for a CPU drawn frame
    virtual Picture* Frame(RenderContext&, Picture* /*front*/) { return nullptr; }
};

inline std::unique_ptr<RenderHooks> g_render_hooks;

// from GameInfo::init
inline void SetRenderHooks(std::unique_ptr<RenderHooks> h) {
    g_render_hooks = std::move(h);
    g_shader_hooks = g_render_hooks ? g_render_hooks->Shaders() : nullptr;
}

}  // namespace gpu
