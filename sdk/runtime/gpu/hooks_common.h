#pragma once
// What the renderers share to run a game's render hooks
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>

#include "gpu/compiler.h"
#include "gpu/render_hooks.h"

namespace gpu {

// EndDraw on every way out of a draw
struct DrawEnd {
    RenderHooks* hooks;
    ~DrawEnd() {
        if (hooks) hooks->EndDraw();
    }
};

inline void PickVariants(const State& s, ShaderOptions& vs, ShaderOptions& ps) {
    if (!g_shader_hooks) return;
    vs.variant = g_shader_hooks->VertexVariant(s);
    ps.variant = g_shader_hooks->PixelVariant(s);
}

constexpr uint32_t kNoBlend = 0x00010001;  // RB_BLENDCONTROL's one, zero, add on colour and alpha

// RenderContext::FindTarget over a renderer's targets, a map
template <class M>
TargetBase* FindTargetIn(M& targets, RenderHooks& hooks, const Edram& e, bool depth) {
    uint64_t key = 0;
    if (!hooks.TargetKey(e, depth, key)) return nullptr;
    for (auto& [map_key, t] : targets) {
        const Edram& at = t.surface;
        bool same = at.base == e.base && at.format == e.format && at.samples == e.samples && at.pitch == e.pitch;
        if (same && t.depth == depth && t.key == key) return &t;
    }
    return nullptr;
}

// b: a renderer's Bound
template <class B>
BoundTargets TargetsOf(const B& b) {
    BoundTargets t;
    std::copy(std::begin(b.color), std::end(b.color), t.color);
    t.depth = b.ds;
    return t;
}

// k: a renderer's key, which names its states as DrawStates does
template <class K>
void EditStates(RenderHooks& hooks, const State& s, K& k, uint32_t& stencil_ref) {
    DrawStates d;
    std::copy(std::begin(k.blend), std::end(k.blend), d.blend);
    d.color_mask = k.color_mask;
    d.color_control = k.color_control;
    d.depth_control = k.depth_control;
    d.stencil = k.stencil;
    d.stencil_ref = stencil_ref;
    d.su_mode = k.su_mode;
    std::copy(std::begin(k.poly_offset), std::end(k.poly_offset), d.poly_offset);
    hooks.Pipeline(s, d);
    std::copy(std::begin(d.blend), std::end(d.blend), k.blend);
    k.color_mask = d.color_mask;
    k.color_control = d.color_control;
    k.depth_control = d.depth_control;
    k.stencil = d.stencil;
    stencil_ref = d.stencil_ref;
    k.su_mode = d.su_mode;
    std::copy(std::begin(d.poly_offset), std::end(d.poly_offset), k.poly_offset);
}

// float constants to host order for the hooks and back
class HookedConstants {
public:
    // valid until the next call; blend: RB_BLENDCONTROL
    const uint8_t* Edit(RenderHooks& hooks, const State& s, DrawConstants& c, const TargetBase* rt, uint32_t blend) {
        constexpr uint32_t kStageRegs = 256;
        const uint8_t* own = reinterpret_cast<const uint8_t*>(regs_);
        Swap(s.consts);
        bool blends = (blend & 0x1FFF1FFF) != kNoBlend;
        hooks.Constants(regs_, regs_ + kStageRegs, c, rt, blends ? blend & 0x1F : 1);
        Swap(own);
        return own;
    }

private:
    void Swap(const uint8_t* from) {
        uint8_t* to = reinterpret_cast<uint8_t*>(regs_);
        for (size_t i = 0; i < sizeof(regs_); i += 4) {
            uint32_t v;
            std::memcpy(&v, from + i, 4);
            v = __builtin_bswap32(v);
            std::memcpy(to + i, &v, 4);
        }
    }

    float regs_[512][4];
};

// by the source's text, which a game may build as it runs
inline uint64_t PassSourceHash(const PassInfo& p) {
    uint64_t h = Hash64(p.hlsl, std::strlen(p.hlsl));
    h = Hash64(p.vs, std::strlen(p.vs), h);
    return Hash64(p.ps, std::strlen(p.ps), h);
}

// hlsl with entry as the main the compilers look for
inline std::string PassSource(const char* hlsl, const char* entry) {
    return std::string("#define ") + entry + " main\n" + hlsl;
}

// of the uncompressed formats a picture can be made in
inline uint32_t PictureTexelBytes(DXGI_FORMAT f) {
    switch (f) {
        case DXGI_FORMAT_R8_UNORM: return 1;
        case DXGI_FORMAT_R8G8_UNORM:
        case DXGI_FORMAT_R16_UNORM:
        case DXGI_FORMAT_R16_FLOAT: return 2;
        case DXGI_FORMAT_R16G16B16A16_UNORM:
        case DXGI_FORMAT_R16G16B16A16_FLOAT:
        case DXGI_FORMAT_R32G32_FLOAT: return 8;
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return 16;
        default: return 4;
    }
}

// PLANE 0 colour averaged, 1 depth, 2 stencil of sample 0
inline constexpr const char* kPlaneHlsl = R"(
cbuffer P : register(b1) { uint samples; };
#if PLANE == 2
#define TEXEL uint2
#else
#define TEXEL float4
#endif
#if MS
Texture2DMS<TEXEL> img : register(t0);
#define LOAD(s) img.Load(int2(p.xy), s)
#else
Texture2D<TEXEL> img : register(t0);
#define LOAD(s) img.Load(int3(p.xy, 0))
#endif
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 t = float2((id << 1) & 2, id & 2);
    return float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 psmain(float4 p : SV_Position) : SV_Target {
#if PLANE == 2
    return LOAD(0).g / 255.0;
#else
    float4 c = LOAD(0);
#if MS && PLANE == 0
    for (uint i = 1; i < samples; i++) c += LOAD(i);
    c /= samples;
#endif
    return c;
#endif
}
)";

// the parts of RenderContext that are passes on every renderer
class PassContext : public RenderContext {
public:
    Picture* ReadTarget(TargetBase& t) override { return t.samples > 1 ? CopyTarget(t) : Lend(t, false); }
    Picture* CopyTarget(TargetBase& t) override {
        return CopyPlane(t, t.copy, t.depth ? DXGI_FORMAT_R32_FLOAT : t.fmt, false);
    }
    Picture* ReadStencil(TargetBase& t) override {
        return t.depth ? CopyPlane(t, t.stencil, DXGI_FORMAT_R8_UNORM, true) : nullptr;
    }

protected:
    // by sample when multisampled, until the present
    virtual Picture* Lend(TargetBase& t, bool stencil) = 0;

private:
    static const char* PlaneHlsl(const TargetBase& t, bool stencil) {
        static const std::array<std::string, 6> kSources = [] {
            std::array<std::string, 6> s;
            for (uint32_t i = 0; i < s.size(); i++) {
                s[i] = "#define MS " + std::to_string(i & 1) + "\n#define PLANE " + std::to_string(i >> 1) + "\n" +
                       kPlaneHlsl;
            }
            return s;
        }();
        uint32_t plane = stencil ? 2 : uint32_t(t.depth);
        return kSources[plane << 1 | uint32_t(t.samples > 1)].c_str();
    }

    Picture* CopyPlane(TargetBase& t, Picture*& copy, DXGI_FORMAT fmt, bool stencil) {
        if (!copy) copy = MakePicture(t.w, t.h, fmt);
        Picture* from = copy ? Lend(t, stencil) : nullptr;
        if (!from) return nullptr;
        PassInfo p;
        p.hlsl = PlaneHlsl(t, stencil);
        p.in[0] = from;
        p.constants = &t.samples;
        p.bytes = sizeof(t.samples);
        return RunPass(p, *copy) ? copy : nullptr;
    }
};

}  // namespace gpu
