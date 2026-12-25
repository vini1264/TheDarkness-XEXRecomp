#pragma once
// A game's D3D12 renderer extension: hooks at fixed points
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "gpu/shaders.h"
#include "gpu/state.h"
#include "gpu/xenos_format.h"

namespace gpu {

struct Surface {
    uint32_t base = 0;
    uint32_t format = 0;
    uint32_t samples = 1;
    uint32_t pitch = 0;
};

struct Target {
    Microsoft::WRL::ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    bool depth = false;
    Surface surface;
    uint32_t samples = 1;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    float scale = 1;
    uint32_t view = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    uint64_t key = 0;
    Microsoft::WRL::ComPtr<ID3D12Resource> fb;
    D3D12_RESOURCE_STATES fb_state = D3D12_RESOURCE_STATE_COPY_DEST;
    float range = 1;
    uint64_t tag = ~0ull;
    uint32_t draws = 0;       // since its last resolve
    uint32_t soft_draws = 0;  // of those, passes that shrank or blurred an upscaled resolve
    bool drawn = false;   // since its last resolve
    bool waited = false;  // a draw into it was left out since then, its shaders still building
};

class Context {
public:
    virtual ID3D12Device* Device() = 0;
    virtual ID3D12GraphicsCommandList* List() = 0;
    virtual void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) = 0;
    virtual void Release(Microsoft::WRL::ComPtr<ID3D12Resource> r) = 0;
    virtual D3D12_CPU_DESCRIPTOR_HANDLE View(const Target& t) = 0;
    virtual void Unbind() = 0;
    virtual ID3D12Resource* Feedback(Target& t) = 0;
    // taps per axis, colour times mul, gamma encodes sRGB
    virtual void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], bool gamma, bool alpha,
                      uint32_t taps, float mul, DXGI_FORMAT rtv) = 0;
    // full screen pass: t0-t2, b1, s0 linear, s1 point
    virtual void Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh,
                      uint32_t w, uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3], const float p[8],
                      float blend) = 0;
    virtual void Capture(Target& t, const char* tag, float mul) = 0;
    virtual float Scale() const = 0;
    virtual void GuestSize(uint32_t& w, uint32_t& h) const = 0;
    virtual uint64_t Presents() const = 0;
};

class Extension {
public:
    virtual ~Extension() = default;
    virtual const ShaderHooks* Shaders() const { return nullptr; }
    // true remakes every target
    virtual bool Settings() { return false; }
    virtual void Reset(Context&) {}
    // false leaves it unbound
    virtual bool TargetKey(const Surface&, bool /*depth*/, uint64_t& /*key*/) { return true; }
    virtual void MakeTarget(const Surface&, bool /*depth*/, uint32_t /*gw*/, uint32_t /*gh*/, float& /*scale*/,
                            DXGI_FORMAT& /*fmt*/) {}
    virtual void BeginDraw(const State&) {}
    virtual void EndDraw() {}
    virtual bool Bound(Context&, const State&, Target* /*rt*/, Target* /*ds*/) { return false; }
    virtual void Sample(uint32_t /*address*/, ShaderStage, uint32_t /*slot*/, uint64_t& /*key*/) {}
    virtual void Sampled(const xenos::TextureFetch&, bool /*resolve*/, uint8_t /*decoded*/, uint8_t& /*flags*/) {}
    virtual void Decoded(const xenos::TextureFetch&, uint32_t /*face*/, uint32_t /*level*/,
                         const std::vector<uint8_t>& /*px*/, uint32_t /*pitch*/, uint8_t& /*flags*/) {}
    virtual void Constants(float (*/*vsc*/)[4], float* /*ext*/, const Target* /*rt*/, uint32_t /*src_blend*/) {}
    virtual void Resolve(Context&, Target&) {}
    virtual void Presenting(Context&) {}
};

inline std::unique_ptr<Extension> g_extension;

inline void SetExtension(std::unique_ptr<Extension> e) {
    g_extension = std::move(e);
    g_shader_hooks = g_extension ? g_extension->Shaders() : nullptr;
}

}  // namespace gpu
